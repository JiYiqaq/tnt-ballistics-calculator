//! Pure-touch Android ADB driver with direct smart-socket (`127.0.0.1:5037`) transport,
//! raw framebuffer decoding, transparent `adb.exe` fallback, and background frame grabber.

use std::collections::{HashMap, HashSet};
use std::io::{Cursor, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

#[cfg(windows)]
use std::os::windows::process::CommandExt;

use crate::frame::RgbFrame;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

const COMMON_EMULATOR_ADB_PORTS: &[&str] = &[
    "127.0.0.1:5555",
    "127.0.0.1:5557",
    "127.0.0.1:16384",
    "127.0.0.1:7555",
    "127.0.0.1:62001",
    "127.0.0.1:21503",
];

const EMULATOR_PROC_KEYWORDS: &[&str] = &[
    "dnplayer",
    "ldplayer",
    "ld9box",
    "mumu",
    "nemu",
    "bluestacks",
    "hd-player",
    "nox",
    "memu",
    "adb",
];

/// One detected Android ADB device / emulator instance.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdbDevice {
    pub serial: String,
    pub state: String,
    pub model: String,
    pub width: u32,
    pub height: u32,
}

impl AdbDevice {
    pub fn display_label(&self) -> String {
        let mut parts = vec![self.serial.clone()];
        if !self.model.is_empty() {
            parts.push(self.model.clone());
        }
        if self.width > 0 && self.height > 0 {
            parts.push(format!("{}×{}", self.width, self.height));
        }
        parts.join(" · ")
    }
}

/// Read-only Win32 process snapshot locating directories of running emulators/adb (<5 ms).
pub fn iter_running_emulator_dirs() -> Vec<PathBuf> {
    #[cfg(windows)]
    {
        use std::mem::size_of;
        use windows::core::PWSTR;
        use windows::Win32::Foundation::CloseHandle;
        use windows::Win32::System::Diagnostics::ToolHelp::{
            CreateToolhelp32Snapshot, Process32FirstW, Process32NextW, PROCESSENTRY32W,
            TH32CS_SNAPPROCESS,
        };
        use windows::Win32::System::Threading::{
            OpenProcess, QueryFullProcessImageNameW, PROCESS_NAME_WIN32,
            PROCESS_QUERY_LIMITED_INFORMATION,
        };

        let mut dirs = Vec::new();
        let mut seen = HashSet::new();

        let Ok(snap) = (unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0) }) else {
            return dirs;
        };
        if snap.is_invalid() {
            return dirs;
        }

        let mut pe = PROCESSENTRY32W {
            dwSize: size_of::<PROCESSENTRY32W>() as u32,
            ..Default::default()
        };

        let mut ok = unsafe { Process32FirstW(snap, &mut pe) }.is_ok();
        while ok {
            let nul = pe
                .szExeFile
                .iter()
                .position(|&c| c == 0)
                .unwrap_or(pe.szExeFile.len());
            let exe_low = String::from_utf16_lossy(&pe.szExeFile[..nul]).to_lowercase();
            if EMULATOR_PROC_KEYWORDS.iter().any(|k| exe_low.contains(k)) {
                if let Ok(hproc) = unsafe {
                    OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pe.th32ProcessID)
                } {
                    let mut buf = [0u16; 1024];
                    let mut sz = buf.len() as u32;
                    if unsafe {
                        QueryFullProcessImageNameW(
                            hproc,
                            PROCESS_NAME_WIN32,
                            PWSTR(buf.as_mut_ptr()),
                            &mut sz,
                        )
                    }
                    .is_ok()
                    {
                        let full = String::from_utf16_lossy(&buf[..sz as usize]);
                        let low_str = full.to_lowercase();
                        if !low_str.contains("\\windows\\system32\\") {
                            if let Some(parent) = Path::new(&full).parent() {
                                let key = parent.to_string_lossy().to_lowercase();
                                if seen.insert(key) {
                                    dirs.push(parent.to_path_buf());
                                }
                            }
                        }
                    }
                    unsafe {
                        let _ = CloseHandle(hproc);
                    }
                }
            }
            ok = unsafe { Process32NextW(snap, &mut pe) }.is_ok();
        }
        unsafe {
            let _ = CloseHandle(snap);
        }
        dirs
    }
    #[cfg(not(windows))]
    {
        Vec::new()
    }
}

fn find_matching_subdirs(root: &Path, prefix_lower: &str, rel_tail: &[&str]) -> Vec<PathBuf> {
    let mut hits = Vec::new();
    let Ok(entries) = std::fs::read_dir(root) else {
        return hits;
    };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_lowercase();
        if name.starts_with(prefix_lower) {
            let mut p = entry.path();
            for seg in rel_tail {
                p = p.join(seg);
            }
            if p.is_file() {
                hits.push(p);
            }
        }
    }
    hits.sort();
    hits.reverse();
    hits
}

/// Locate the best matching `adb.exe`, prioritizing running emulator installations over System32.
pub fn discover_adb_executable(preferred: &str) -> Option<PathBuf> {
    if !preferred.trim().is_empty() {
        let p = PathBuf::from(preferred.trim());
        if p.is_file() {
            return Some(p);
        }
    }

    for d in iter_running_emulator_dirs() {
        for name in ["adb.exe", "HD-Adb.exe", "nox_adb.exe", "adb_server.exe"] {
            let cand = d.join(name);
            if cand.is_file() {
                return Some(cand);
            }
            let cand_shell = d.join("shell").join(name);
            if cand_shell.is_file() {
                return Some(cand_shell);
            }
        }
    }

    for drv in ["C:", "D:", "E:", "F:", "G:"] {
        for (sub, prefix, tail) in [
            ("leidian", "ldplayer", &["adb.exe"][..]),
            ("LDPlayer", "ldplayer", &["adb.exe"][..]),
            ("Program Files\\Netease", "mumuplayer", &["shell", "adb.exe"][..]),
            ("Program Files", "bluestacks", &["HD-Adb.exe"][..]),
        ] {
            let root = PathBuf::from(format!("{drv}\\{sub}"));
            if let Some(found) = find_matching_subdirs(&root, prefix, tail).into_iter().next() {
                return Some(found);
            }
        }
    }

    for fixed in [
        r"C:\Program Files (x86)\Nox\bin\nox_adb.exe",
        r"D:\Program Files\Nox\bin\nox_adb.exe",
        r"D:\Microvirt\MEmu\adb.exe",
    ] {
        let p = PathBuf::from(fixed);
        if p.is_file() {
            return Some(p);
        }
    }

    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            for name in ["adb.exe", "adb"] {
                let cand = dir.join(name);
                if cand.is_file() {
                    return Some(cand);
                }
            }
        }
    }

    None
}

/// Escape arbitrary ASCII account/password text for `adb shell input text <arg>`.
pub fn escape_adb_input_text(text: &str) -> String {
    if text.is_empty() {
        return "''".to_string();
    }
    let safe = text.replace(' ', "%s").replace('\'', "'\\''");
    format!("'{safe}'")
}

/// Parse stdout of `adb devices -l` into structured [`AdbDevice`] entries.
pub fn parse_adb_devices_output(text: &str) -> Vec<AdbDevice> {
    let mut out = Vec::new();
    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty()
            || line.to_lowercase().starts_with("list of devices")
            || line.starts_with('*')
        {
            continue;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() < 2 {
            continue;
        }
        let serial = parts[0].to_string();
        let state = parts[1].to_string();
        let mut model = String::new();
        for tok in &parts[2..] {
            if let Some(m) = tok.strip_prefix("model:") {
                model = m.replace('_', " ");
                break;
            }
        }
        out.push(AdbDevice {
            serial,
            state,
            model,
            width: 0,
            height: 0,
        });
    }
    out
}

/// Map equivalent Android emulator ADB aliases of the same VM instance to one canonical key.
pub fn canonical_emulator_key(serial: &str) -> String {
    let s = serial.trim();
    if let Some(port_s) = s.strip_prefix("emulator-") {
        if let Ok(port) = port_s.parse::<u16>() {
            if port >= 5554 && port % 2 == 0 {
                return format!("emu:{port}");
            }
        }
    }
    let low = s.to_lowercase();
    if let Some(port_s) = low
        .strip_prefix("127.0.0.1:")
        .or_else(|| low.strip_prefix("localhost:"))
    {
        if let Ok(port) = port_s.parse::<u16>() {
            if (5555..=5681).contains(&port) && port % 2 == 1 {
                return format!("emu:{}", port - 1);
            }
            return format!("tcp:{port}");
        }
    }
    s.to_string()
}

/// Collapse duplicate ADB transport aliases pointing to the same local emulator instance.
pub fn deduplicate_adb_devices(devices: Vec<AdbDevice>) -> Vec<AdbDevice> {
    let mut by_key: HashMap<String, AdbDevice> = HashMap::new();
    let mut order: Vec<String> = Vec::new();

    for mut dev in devices {
        let key = canonical_emulator_key(&dev.serial);
        if let Some(existing) = by_key.get_mut(&key) {
            let prefer_new =
                dev.serial.starts_with("emulator-") && !existing.serial.starts_with("emulator-");
            if prefer_new {
                if dev.model.is_empty() && !existing.model.is_empty() {
                    dev.model = existing.model.clone();
                }
                if (dev.width == 0 || dev.height == 0) && existing.width > 0 && existing.height > 0
                {
                    dev.width = existing.width;
                    dev.height = existing.height;
                }
                *existing = dev;
            } else {
                if existing.model.is_empty() && !dev.model.is_empty() {
                    existing.model = dev.model;
                }
                if (existing.width == 0 || existing.height == 0) && dev.width > 0 && dev.height > 0
                {
                    existing.width = dev.width;
                    existing.height = dev.height;
                }
            }
        } else {
            order.push(key.clone());
            by_key.insert(key, dev);
        }
    }

    order
        .into_iter()
        .filter_map(|k| by_key.remove(&k))
        .collect()
}

/// Decode Android ADB `framebuffer:` v1 (52-byte header) or v2 (56-byte header) binary dump
/// directly into a contiguous RGB888 [`RgbFrame`] (zero `screencap` process fork overhead).
pub fn decode_adb_framebuffer(raw: &[u8]) -> Option<RgbFrame> {
    if raw.len() < 52 {
        return None;
    }
    let u32_at = |off: usize| -> Option<u32> {
        Some(u32::from_le_bytes(raw.get(off..off + 4)?.try_into().ok()?))
    };
    let ver = u32_at(0)?;
    let (hdr_len, bpp, size, w, h, r_off, r_len, b_off, b_len, g_off, g_len) = match ver {
        1 => (
            52usize,
            u32_at(4)?,
            u32_at(8)? as usize,
            u32_at(12)?,
            u32_at(16)?,
            u32_at(20)?,
            u32_at(24)?,
            u32_at(28)?,
            u32_at(32)?,
            u32_at(36)?,
            u32_at(40)?,
        ),
        2 => {
            if raw.len() < 56 {
                return None;
            }
            (
                56usize,
                u32_at(4)?,
                u32_at(12)? as usize,
                u32_at(16)?,
                u32_at(20)?,
                u32_at(24)?,
                u32_at(28)?,
                u32_at(32)?,
                u32_at(36)?,
                u32_at(40)?,
                u32_at(44)?,
            )
        }
        _ => return None,
    };
    if !(120..=8192).contains(&w) || !(120..=8192).contains(&h) {
        return None;
    }
    if !(bpp == 32 || bpp == 24) || r_len != 8 || g_len != 8 || b_len != 8 {
        return None;
    }
    if r_off % 8 != 0 || g_off % 8 != 0 || b_off % 8 != 0 {
        return None;
    }
    let bytes_per_px = (bpp / 8) as usize;
    let ri = (r_off / 8) as usize;
    let gi = (g_off / 8) as usize;
    let bi = (b_off / 8) as usize;
    if ri >= bytes_per_px || gi >= bytes_per_px || bi >= bytes_per_px {
        return None;
    }
    let expected_payload = (w as usize).checked_mul(h as usize)?.checked_mul(bytes_per_px)?;
    if size < expected_payload || raw.len() < hdr_len + expected_payload {
        return None;
    }

    let payload = &raw[hdr_len..hdr_len + expected_payload];
    let n_px = (w as usize) * (h as usize);
    let mut rgb = Vec::with_capacity(n_px * 3);
    if bytes_per_px == 4 {
        if ri == 0 && gi == 1 && bi == 2 {
            for px in payload.as_chunks::<4>().0 {
                rgb.push(px[0]);
                rgb.push(px[1]);
                rgb.push(px[2]);
            }
        } else if ri == 2 && gi == 1 && bi == 0 {
            for px in payload.as_chunks::<4>().0 {
                rgb.push(px[2]);
                rgb.push(px[1]);
                rgb.push(px[0]);
            }
        } else {
            for px in payload.as_chunks::<4>().0 {
                rgb.push(px[ri]);
                rgb.push(px[gi]);
                rgb.push(px[bi]);
            }
        }
    } else if ri == 0 && gi == 1 && bi == 2 {
        rgb.extend_from_slice(payload);
    } else {
        for px in payload.as_chunks::<3>().0 {
            rgb.push(px[ri]);
            rgb.push(px[gi]);
            rgb.push(px[bi]);
        }
    }
    RgbFrame::new(w, h, rgb)
}

/// Decode Android raw `screencap` RGBA/RGBX/BGRA framebuffer bytes into contiguous RGB888 [`RgbFrame`].
pub fn decode_raw_screencap(raw: &[u8]) -> Option<RgbFrame> {
    if raw.len() < 20 {
        return None;
    }
    let w = u32::from_le_bytes(raw[0..4].try_into().ok()?);
    let h = u32::from_le_bytes(raw[4..8].try_into().ok()?);
    let fmt = u32::from_le_bytes(raw[8..12].try_into().ok()?);
    if !(120..=8192).contains(&w) || !(120..=8192).contains(&h) {
        return None;
    }
    if !matches!(fmt, 1 | 2 | 5) {
        return None;
    }
    let payload_bytes = (w as usize).checked_mul(h as usize)?.checked_mul(4)?;
    let header_len = raw.len().checked_sub(payload_bytes)?;
    if !matches!(header_len, 12 | 16 | 20) {
        return None;
    }

    let payload = &raw[header_len..];
    let mut rgb = Vec::with_capacity((w as usize) * (h as usize) * 3);
    if fmt == 5 {
        for px in payload.as_chunks::<4>().0 {
            rgb.push(px[2]);
            rgb.push(px[1]);
            rgb.push(px[0]);
        }
    } else {
        for px in payload.as_chunks::<4>().0 {
            rgb.push(px[0]);
            rgb.push(px[1]);
            rgb.push(px[2]);
        }
    }
    RgbFrame::new(w, h, rgb)
}

/// Fallback decoder for `adb exec-out screencap -p` PNG bytes (with Windows CRLF guard).
pub fn decode_png_screencap(png_bytes: &[u8]) -> Option<RgbFrame> {
    if png_bytes.len() < 64 {
        return None;
    }
    const PNG_SIG: &[u8; 8] = b"\x89PNG\r\n\x1a\n";
    let owned_fixed: Vec<u8>;
    let data = if &png_bytes[..8] != PNG_SIG
        && png_bytes[..png_bytes.len().min(32)]
            .windows(3)
            .any(|w| w == b"\r\r\n")
    {
        owned_fixed = replace_crlf(png_bytes);
        &owned_fixed
    } else {
        png_bytes
    };

    let mut decoder = png::Decoder::new(Cursor::new(data));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info().ok()?;
    let mut buf = vec![0u8; reader.output_buffer_size()];
    let info = reader.next_frame(&mut buf).ok()?;
    if info.width < 120 || info.height < 120 {
        return None;
    }
    let bytes = &buf[..info.buffer_size()];
    let rgb = match info.color_type {
        png::ColorType::Rgb => bytes.to_vec(),
        png::ColorType::Rgba => {
            let mut out = Vec::with_capacity((info.width as usize) * (info.height as usize) * 3);
            for px in bytes.as_chunks::<4>().0 {
                out.extend_from_slice(&px[..3]);
            }
            out
        }
        png::ColorType::Grayscale => {
            let mut out = Vec::with_capacity(bytes.len() * 3);
            for &g in bytes {
                out.extend_from_slice(&[g, g, g]);
            }
            out
        }
        png::ColorType::GrayscaleAlpha => {
            let mut out = Vec::with_capacity((info.width as usize) * (info.height as usize) * 3);
            for px in bytes.as_chunks::<2>().0 {
                out.extend_from_slice(&[px[0], px[0], px[0]]);
            }
            out
        }
        png::ColorType::Indexed => return None,
    };
    RgbFrame::new(info.width, info.height, rgb)
}

fn replace_crlf(bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if i + 1 < bytes.len() && bytes[i] == b'\r' && bytes[i + 1] == b'\n' {
            out.push(b'\n');
            i += 2;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    out
}

/// Output of a raw ADB command execution.
#[derive(Debug, Clone)]
pub struct AdbExecOutput {
    pub code: i32,
    pub stdout: Vec<u8>,
    pub stderr: String,
}

/// Thread-safe pure-touch ADB controller for one Android emulator/device.
pub struct AdbDriver {
    pub adb_path: String,
    pub serial: String,
    pub screen_width: u32,
    pub screen_height: u32,
    pub last_error: String,
    use_direct_socket: bool,
    adb_host: String,
    adb_port: u16,
    shell_v2_supported: bool,
    framebuffer_supported: bool,
}

impl AdbDriver {
    pub fn new(adb_path: &str, serial: &str) -> Self {
        let resolved = discover_adb_executable(adb_path)
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|| adb_path.to_string());
        Self {
            adb_path: resolved,
            serial: serial.trim().to_string(),
            screen_width: 0,
            screen_height: 0,
            last_error: String::new(),
            use_direct_socket: true,
            adb_host: "127.0.0.1".to_string(),
            adb_port: 5037,
            shell_v2_supported: true,
            framebuffer_supported: true,
        }
    }

    fn expected_capture_bytes(&self) -> usize {
        if self.screen_width > 0 && self.screen_height > 0 {
            (self.screen_width as usize)
                .saturating_mul(self.screen_height as usize)
                .saturating_mul(4)
                .saturating_add(128)
        } else {
            8_300_000
        }
    }

    fn capture_via_framebuffer_socket(&mut self, timeout_s: f64) -> Option<RgbFrame> {
        if !self.use_direct_socket || !self.framebuffer_supported || self.serial.is_empty() {
            return None;
        }
        let mut stream = self.open_adb_socket(timeout_s).ok()?;
        if Self::adb_send_req(&mut stream, &format!("host:transport:{}", self.serial))
            .ok()?
            .is_err()
        {
            return None;
        }
        match Self::adb_send_req(&mut stream, "framebuffer:") {
            Ok(Ok(())) => {}
            Ok(Err(_)) => {
                self.framebuffer_supported = false;
                return None;
            }
            Err(_) => return None,
        }
        let mut raw = Vec::with_capacity(self.expected_capture_bytes());
        if stream.read_to_end(&mut raw).is_err() || raw.len() < 52 {
            return None;
        }
        let Some(frame) = decode_adb_framebuffer(&raw) else {
            self.framebuffer_supported = false;
            return None;
        };
        self.screen_width = frame.width;
        self.screen_height = frame.height;
        Some(frame)
    }

    pub fn with_socket_endpoint(mut self, host: &str, port: u16, enabled: bool) -> Self {
        self.adb_host = host.to_string();
        self.adb_port = port;
        self.use_direct_socket = enabled;
        self
    }

    pub fn ensure_adb_path(&mut self) -> Option<String> {
        if !self.adb_path.is_empty() && Path::new(&self.adb_path).is_file() {
            return Some(self.adb_path.clone());
        }
        if let Some(found) = discover_adb_executable("") {
            self.adb_path = found.to_string_lossy().into_owned();
            return Some(self.adb_path.clone());
        }
        None
    }

    fn open_adb_socket(&self, timeout_s: f64) -> std::io::Result<TcpStream> {
        let addr_str = format!("{}:{}", self.adb_host, self.adb_port);
        let addr: SocketAddr = addr_str.parse().map_err(|e| {
            std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("{e}"))
        })?;
        let conn_t = Duration::from_secs_f64(timeout_s.clamp(0.08, 0.35));
        let stream = TcpStream::connect_timeout(&addr, conn_t)?;
        let _ = stream.set_nodelay(true);
        let io_t = Some(Duration::from_secs_f64(timeout_s.max(0.25)));
        let _ = stream.set_read_timeout(io_t);
        let _ = stream.set_write_timeout(io_t);
        Ok(stream)
    }

    fn adb_send_req(stream: &mut TcpStream, req: &str) -> std::io::Result<Result<(), String>> {
        let payload = req.as_bytes();
        let header = format!("{:04x}", payload.len());
        stream.write_all(header.as_bytes())?;
        stream.write_all(payload)?;
        let mut status = [0u8; 4];
        stream.read_exact(&mut status)?;
        if &status == b"OKAY" {
            return Ok(Ok(()));
        }
        if &status == b"FAIL" {
            let msg = Self::adb_read_len_str(stream)?;
            return Ok(Err(msg));
        }
        Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("Unexpected ADB status: {status:?}"),
        ))
    }

    fn adb_read_len_str(stream: &mut TcpStream) -> std::io::Result<String> {
        let mut len_hex = [0u8; 4];
        stream.read_exact(&mut len_hex)?;
        let hex_str = std::str::from_utf8(&len_hex).map_err(|_| {
            std::io::Error::new(std::io::ErrorKind::InvalidData, "invalid ADB hex length")
        })?;
        let n = usize::from_str_radix(hex_str, 16).map_err(|_| {
            std::io::Error::new(std::io::ErrorKind::InvalidData, "invalid ADB hex number")
        })?;
        let mut buf = vec![0u8; n];
        stream.read_exact(&mut buf)?;
        Ok(String::from_utf8_lossy(&buf).into_owned())
    }

    fn run_via_socket(&mut self, args: &[&str], timeout_s: f64, text: bool) -> Option<AdbExecOutput> {
        if !self.use_direct_socket || args.is_empty() {
            return None;
        }

        if args == ["devices", "-l"] {
            let mut stream = self.open_adb_socket(timeout_s).ok()?;
            if Self::adb_send_req(&mut stream, "host:devices-l").ok()?.is_err() {
                return None;
            }
            let body = Self::adb_read_len_str(&mut stream).ok()?;
            let out_s = format!("List of devices attached\n{body}");
            return Some(AdbExecOutput {
                code: 0,
                stdout: out_s.into_bytes(),
                stderr: String::new(),
            });
        }

        if args.len() == 2 && args[0] == "connect" {
            let mut stream = self.open_adb_socket(timeout_s).ok()?;
            let req = format!("host:connect:{}", args[1]);
            if Self::adb_send_req(&mut stream, &req).ok()?.is_err() {
                return None;
            }
            let reply = Self::adb_read_len_str(&mut stream).ok()?;
            return Some(AdbExecOutput {
                code: 0,
                stdout: reply.into_bytes(),
                stderr: String::new(),
            });
        }

        if args.len() >= 4 && args[0] == "-s" {
            let serial = args[1];
            let sub = args[2];
            let cmd_str = args[3..].join(" ");

            if sub == "exec-out" {
                let mut stream = self.open_adb_socket(timeout_s).ok()?;
                if Self::adb_send_req(&mut stream, &format!("host:transport:{serial}"))
                    .ok()?
                    .is_err()
                {
                    return None;
                }
                if Self::adb_send_req(&mut stream, &format!("exec:{cmd_str}"))
                    .ok()?
                    .is_err()
                {
                    return None;
                }
                let cap = if cmd_str.starts_with("screencap") {
                    self.expected_capture_bytes()
                } else {
                    4096
                };
                let mut raw = Vec::with_capacity(cap);
                if let Err(err) = stream.read_to_end(&mut raw) {
                    if err.kind() == std::io::ErrorKind::TimedOut
                        || err.kind() == std::io::ErrorKind::WouldBlock
                    {
                        self.last_error = format!("ADB 命令超时 ({timeout_s:.1}s)");
                        return Some(AdbExecOutput {
                            code: -2,
                            stdout: Vec::new(),
                            stderr: self.last_error.clone(),
                        });
                    }
                    return None;
                }
                return Some(AdbExecOutput {
                    code: 0,
                    stdout: raw,
                    stderr: String::new(),
                });
            }

            if sub == "shell" {
                if self.shell_v2_supported {
                    let mut stream = self.open_adb_socket(timeout_s).ok()?;
                    if Self::adb_send_req(&mut stream, &format!("host:transport:{serial}"))
                        .ok()?
                        .is_err()
                    {
                        return None;
                    }
                    match Self::adb_send_req(&mut stream, &format!("shell,v2,raw:{cmd_str}")) {
                        Ok(Ok(())) => {
                            let mut out_bytes = Vec::new();
                            let mut err_bytes = Vec::new();
                            let mut exit_code: i32 = 0;
                            let mut hdr = [0u8; 5];
                            loop {
                                match stream.read_exact(&mut hdr) {
                                    Ok(()) => {}
                                    Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
                                    Err(e)
                                        if e.kind() == std::io::ErrorKind::TimedOut
                                            || e.kind() == std::io::ErrorKind::WouldBlock =>
                                    {
                                        self.last_error = format!("ADB 命令超时 ({timeout_s:.1}s)");
                                        return Some(AdbExecOutput {
                                            code: -2,
                                            stdout: Vec::new(),
                                            stderr: self.last_error.clone(),
                                        });
                                    }
                                    Err(_) => return None,
                                }
                                let pkt_id = hdr[0];
                                let pkt_len = u32::from_le_bytes(hdr[1..5].try_into().unwrap()) as usize;
                                let mut payload = vec![0u8; pkt_len];
                                if pkt_len > 0 && stream.read_exact(&mut payload).is_err() {
                                    return None;
                                }
                                match pkt_id {
                                    1 => out_bytes.extend_from_slice(&payload),
                                    2 => err_bytes.extend_from_slice(&payload),
                                    3 => {
                                        if let Some(&rc) = payload.first() {
                                            exit_code = i32::from(rc);
                                        }
                                        break;
                                    }
                                    _ => {}
                                }
                            }
                            let err_str = String::from_utf8_lossy(&err_bytes).trim().to_string();
                            if exit_code != 0 && !err_str.is_empty() {
                                self.last_error = err_str.clone();
                            }
                            return Some(AdbExecOutput {
                                code: exit_code,
                                stdout: out_bytes,
                                stderr: err_str,
                            });
                        }
                        Ok(Err(_)) => {
                            self.shell_v2_supported = false;
                        }
                        Err(_) => return None,
                    }
                }

                if text {
                    const MARKER: &str = "__TNT_RC__";
                    let mut stream = self.open_adb_socket(timeout_s).ok()?;
                    if Self::adb_send_req(&mut stream, &format!("host:transport:{serial}"))
                        .ok()?
                        .is_err()
                    {
                        return None;
                    }
                    if Self::adb_send_req(&mut stream, &format!("shell:{cmd_str}; echo {MARKER}$?"))
                        .ok()?
                        .is_err()
                    {
                        return None;
                    }
                    let mut raw = Vec::new();
                    if stream.read_to_end(&mut raw).is_err() {
                        return None;
                    }
                    let raw_txt = String::from_utf8_lossy(&raw);
                    let idx_m = raw_txt.rfind(MARKER)?;
                    let rc_val = raw_txt[idx_m + MARKER.len()..]
                        .trim()
                        .lines()
                        .next()
                        .and_then(|s| s.trim().parse::<i32>().ok())
                        .unwrap_or(0);
                    let body_txt = raw_txt[..idx_m].replace("\r\n", "\n");
                    return Some(AdbExecOutput {
                        code: rc_val,
                        stdout: body_txt.into_bytes(),
                        stderr: String::new(),
                    });
                }
            }
        }

        None
    }

    pub fn run(&mut self, args: &[&str], timeout_s: f64, text: bool) -> AdbExecOutput {
        if let Some(fast) = self.run_via_socket(args, timeout_s, text) {
            return fast;
        }
        let Some(adb) = self.ensure_adb_path() else {
            self.last_error = "未找到 adb.exe（请确认雷电/MuMu等模拟器已安装）".to_string();
            return AdbExecOutput {
                code: -1,
                stdout: Vec::new(),
                stderr: self.last_error.clone(),
            };
        };

        let mut cmd = Command::new(&adb);
        cmd.args(args).stdout(Stdio::piped()).stderr(Stdio::piped());
        #[cfg(windows)]
        cmd.creation_flags(CREATE_NO_WINDOW);

        let Ok(mut child) = cmd.spawn() else {
            self.last_error = format!("ADB 启动失败: {adb}");
            return AdbExecOutput {
                code: -3,
                stdout: Vec::new(),
                stderr: self.last_error.clone(),
            };
        };

        // Drain stdout/stderr on worker threads to avoid pipe deadlock on large screencap output
        let mut out_pipe = child.stdout.take();
        let mut err_pipe = child.stderr.take();
        let out_handle = thread::spawn(move || {
            let mut buf = Vec::new();
            if let Some(mut p) = out_pipe.take() {
                let _ = p.read_to_end(&mut buf);
            }
            buf
        });
        let err_handle = thread::spawn(move || {
            let mut buf = Vec::new();
            if let Some(mut p) = err_pipe.take() {
                let _ = p.read_to_end(&mut buf);
            }
            buf
        });

        let deadline = Instant::now() + Duration::from_secs_f64(timeout_s.max(0.5));
        let exit_code = loop {
            match child.try_wait() {
                Ok(Some(status)) => break status.code().unwrap_or(-1),
                Ok(None) => {
                    if Instant::now() >= deadline {
                        let _ = child.kill();
                        let _ = child.wait();
                        self.last_error = format!("ADB 命令超时 ({timeout_s:.1}s)");
                        return AdbExecOutput {
                            code: -2,
                            stdout: Vec::new(),
                            stderr: self.last_error.clone(),
                        };
                    }
                    thread::sleep(Duration::from_millis(10));
                }
                Err(err) => {
                    self.last_error = format!("ADB 等待异常: {err}");
                    return AdbExecOutput {
                        code: -3,
                        stdout: Vec::new(),
                        stderr: self.last_error.clone(),
                    };
                }
            }
        };

        let stdout = out_handle.join().unwrap_or_default();
        let stderr = String::from_utf8_lossy(&err_handle.join().unwrap_or_default())
            .trim()
            .to_string();
        if exit_code != 0 && !stderr.is_empty() {
            self.last_error = stderr.clone();
        }
        AdbExecOutput {
            code: exit_code,
            stdout,
            stderr,
        }
    }

    fn is_tcp_endpoint_open(addr: &str, timeout_s: f64) -> bool {
        let Ok(sock_addr) = addr.parse::<SocketAddr>() else {
            return false;
        };
        TcpStream::connect_timeout(&sock_addr, Duration::from_secs_f64(timeout_s)).is_ok()
    }

    fn discover_ldplayer_ports(&mut self) -> Vec<String> {
        let Some(adb) = self.ensure_adb_path() else {
            return Vec::new();
        };
        let Some(ldconsole) = Path::new(&adb)
            .parent()
            .map(|p| p.join("ldconsole.exe"))
            .filter(|p| p.is_file())
        else {
            return Vec::new();
        };
        let mut cmd = Command::new(&ldconsole);
        cmd.arg("list2")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(windows)]
        cmd.creation_flags(CREATE_NO_WINDOW);
        let Ok(out) = cmd.output() else {
            return Vec::new();
        };
        let txt = String::from_utf8_lossy(&out.stdout);
        let mut ports = Vec::new();
        for line in txt.lines() {
            let cols: Vec<&str> = line.split(',').map(str::trim).collect();
            if cols.len() >= 7 {
                if let (Ok(idx), Ok(running_flag), Ok(pid)) = (
                    cols[0].parse::<u32>(),
                    cols[4].parse::<i32>(),
                    cols[5].parse::<i32>(),
                ) {
                    if running_flag == 1 || pid > 0 {
                        ports.push(format!("127.0.0.1:{}", 5555 + idx * 2));
                    }
                }
            }
        }
        ports
    }

    pub fn list_devices(&mut self, auto_connect: bool) -> Vec<AdbDevice> {
        let res = self.run(&["devices", "-l"], 6.0, true);
        let mut devs: Vec<AdbDevice> = if res.code == 0 {
            parse_adb_devices_output(&String::from_utf8_lossy(&res.stdout))
                .into_iter()
                .filter(|d| d.state == "device")
                .collect()
        } else {
            Vec::new()
        };

        if devs.is_empty() && auto_connect {
            let saved_err = if res.code != 0 {
                self.last_error.clone()
            } else {
                String::new()
            };
            let ld_ports = self.discover_ldplayer_ports();
            let mut probe_ports: Vec<String> = Vec::new();
            for p in &ld_ports {
                if !probe_ports.contains(p) {
                    probe_ports.push(p.clone());
                }
            }
            for &addr in COMMON_EMULATOR_ADB_PORTS {
                let s = addr.to_string();
                if !probe_ports.contains(&s) && Self::is_tcp_endpoint_open(addr, 0.16) {
                    probe_ports.push(s);
                }
            }
            let mut connected_any = false;
            for addr in &probe_ports {
                let c = self.run(&["connect", addr.as_str()], 1.8, true);
                let out_low = String::from_utf8_lossy(&c.stdout).to_lowercase();
                if c.code == 0 && (out_low.contains("connected") || out_low.contains("already")) {
                    connected_any = true;
                    break;
                }
            }
            if connected_any {
                let res2 = self.run(&["devices", "-l"], 5.0, true);
                if res2.code == 0 {
                    devs = parse_adb_devices_output(&String::from_utf8_lossy(&res2.stdout))
                        .into_iter()
                        .filter(|d| d.state == "device")
                        .collect();
                }
            }
            if devs.is_empty() {
                self.last_error = if saved_err.is_empty() {
                    "未检测到运行中的模拟器".to_string()
                } else {
                    saved_err
                };
            }
        }

        deduplicate_adb_devices(devs)
    }

    pub fn connect_first_available(&mut self, preferred_serial: &str) -> Option<AdbDevice> {
        let devs = self.list_devices(true);
        if devs.is_empty() {
            self.last_error =
                "未检测到在线模拟器（请先启动模拟器并在设置中开启 ADB 调试）".to_string();
            return None;
        }
        let mut chosen = devs[0].clone();
        if !preferred_serial.trim().is_empty() {
            let pref_key = canonical_emulator_key(preferred_serial);
            if let Some(found) = devs
                .iter()
                .find(|d| d.serial == preferred_serial || canonical_emulator_key(&d.serial) == pref_key)
            {
                chosen = found.clone();
            }
        }
        self.serial = chosen.serial.clone();
        if let Some(frame) = self.capture_frame() {
            chosen.width = frame.width;
            chosen.height = frame.height;
            self.screen_width = frame.width;
            self.screen_height = frame.height;
        } else {
            let (w, h) = self.query_wm_size();
            chosen.width = w;
            chosen.height = h;
        }
        Some(chosen)
    }

    pub fn query_wm_size(&mut self) -> (u32, u32) {
        if self.serial.is_empty() {
            return (0, 0);
        }
        let serial = self.serial.clone();
        let res = self.run(&["-s", &serial, "shell", "wm", "size"], 3.0, true);
        if res.code != 0 {
            return (0, 0);
        }
        let out = String::from_utf8_lossy(&res.stdout);
        let mut last_wh = (0u32, 0u32);
        for tok in out.split_whitespace() {
            if let Some((ws, hs)) = tok.split_once('x') {
                if let (Ok(w), Ok(h)) = (ws.parse::<u32>(), hs.parse::<u32>()) {
                    last_wh = (w, h);
                }
            }
        }
        if last_wh.0 > 0 && last_wh.1 > 0 {
            self.screen_width = last_wh.0;
            self.screen_height = last_wh.1;
        }
        last_wh
    }

    pub fn capture_frame(&mut self) -> Option<RgbFrame> {
        if self.serial.is_empty() {
            self.last_error = "未选择 ADB 设备".to_string();
            return None;
        }
        if let Some(frame) = self.capture_via_framebuffer_socket(4.0) {
            return Some(frame);
        }

        let serial = self.serial.clone();
        let res = self.run(&["-s", &serial, "exec-out", "screencap"], 4.0, false);
        if res.code == 0 && !res.stdout.is_empty() {
            if let Some(frame) = decode_raw_screencap(&res.stdout) {
                self.screen_width = frame.width;
                self.screen_height = frame.height;
                return Some(frame);
            }
        }

        let res2 = self.run(&["-s", &serial, "exec-out", "screencap", "-p"], 5.0, false);
        if res2.code == 0 && !res2.stdout.is_empty() {
            if let Some(frame) = decode_png_screencap(&res2.stdout) {
                self.screen_width = frame.width;
                self.screen_height = frame.height;
                return Some(frame);
            }
        }

        if self.last_error.is_empty() {
            self.last_error = "ADB 截屏失败".to_string();
        }
        None
    }

    pub fn norm_to_px(&self, rx: f64, ry: f64) -> (i32, i32) {
        let w = if self.screen_width > 0 {
            self.screen_width
        } else {
            1600
        };
        let h = if self.screen_height > 0 {
            self.screen_height
        } else {
            900
        };
        let px = (rx.clamp(0.0, 0.999) * f64::from(w)).round() as i32;
        let py = (ry.clamp(0.0, 0.999) * f64::from(h)).round() as i32;
        (px, py)
    }

    pub fn tap(&mut self, x: i32, y: i32) -> bool {
        if self.serial.is_empty() {
            self.last_error = "未选择 ADB 设备".to_string();
            return false;
        }
        let serial = self.serial.clone();
        let xs = x.to_string();
        let ys = y.to_string();
        self.run(&["-s", &serial, "shell", "input", "tap", &xs, &ys], 3.0, true)
            .code
            == 0
    }

    pub fn touch_hold(&mut self, x: i32, y: i32, duration_ms: i32) -> bool {
        if self.serial.is_empty() {
            self.last_error = "未选择 ADB 设备".to_string();
            return false;
        }
        let dur = duration_ms.clamp(20, 5600);
        let serial = self.serial.clone();
        let xs = x.to_string();
        let ys = y.to_string();
        let ds = dur.to_string();
        let timeout_s = (f64::from(dur) / 1000.0 + 2.5).max(3.0);
        self.run(
            &[
                "-s", &serial, "shell", "input", "swipe", &xs, &ys, &xs, &ys, &ds,
            ],
            timeout_s,
            true,
        )
        .code
            == 0
    }

    pub fn tap_norm(&mut self, rx: f64, ry: f64) -> (bool, (i32, i32)) {
        let (px, py) = self.norm_to_px(rx, ry);
        (self.tap(px, py), (px, py))
    }

    pub fn touch_hold_norm(&mut self, rx: f64, ry: f64, duration_ms: i32) -> (bool, (i32, i32)) {
        let (px, py) = self.norm_to_px(rx, ry);
        (self.touch_hold(px, py, duration_ms), (px, py))
    }

    pub fn is_boot_completed(&mut self) -> bool {
        if self.serial.is_empty() {
            return false;
        }
        let serial = self.serial.clone();
        let res = self.run(
            &["-s", &serial, "shell", "getprop", "sys.boot_completed"],
            3.0,
            true,
        );
        res.code == 0 && String::from_utf8_lossy(&res.stdout).trim() == "1"
    }

    pub fn list_third_party_packages(&mut self) -> Vec<String> {
        if self.serial.is_empty() {
            self.last_error = "未选择 ADB 设备".to_string();
            return Vec::new();
        }
        let serial = self.serial.clone();
        let res = self.run(
            &["-s", &serial, "shell", "pm", "list", "packages", "-3"],
            5.0,
            true,
        );
        if res.code != 0 {
            return Vec::new();
        }
        String::from_utf8_lossy(&res.stdout)
            .lines()
            .filter_map(|ln| {
                ln.trim()
                    .strip_prefix("package:")
                    .map(|p| p.trim().to_string())
                    .filter(|p| !p.is_empty())
            })
            .collect()
    }

    pub fn resolve_launcher_component(&mut self, package_name: &str) -> String {
        let pkg = package_name.trim();
        if self.serial.is_empty() || pkg.is_empty() {
            return String::new();
        }
        let serial = self.serial.clone();
        let res = self.run(
            &[
                "-s",
                &serial,
                "shell",
                "cmd",
                "package",
                "resolve-activity",
                "--brief",
                pkg,
            ],
            4.5,
            true,
        );
        if res.code != 0 {
            return String::new();
        }
        String::from_utf8_lossy(&res.stdout)
            .lines()
            .map(str::trim)
            .rfind(|ln| ln.contains('/') && !ln.starts_with("priority="))
            .unwrap_or("")
            .to_string()
    }

    pub fn start_package(&mut self, package_name: &str, launcher_component: &str) -> bool {
        let pkg = package_name.trim();
        if self.serial.is_empty() || pkg.is_empty() {
            self.last_error = "未选择 ADB 设备或目标包名为空".to_string();
            return false;
        }
        let serial = self.serial.clone();
        let comp = if launcher_component.trim().is_empty() {
            self.resolve_launcher_component(pkg)
        } else {
            launcher_component.trim().to_string()
        };
        if !comp.is_empty() {
            let res = self.run(
                &["-s", &serial, "shell", "am", "start", "-n", &comp],
                6.0,
                true,
            );
            let out_low = String::from_utf8_lossy(&res.stdout).to_lowercase();
            if res.code == 0 && !out_low.contains("error:") {
                return true;
            }
        }
        let res2 = self.run(
            &[
                "-s",
                &serial,
                "shell",
                "am",
                "start",
                "-a",
                "android.intent.action.MAIN",
                "-c",
                "android.intent.category.LAUNCHER",
                "-p",
                pkg,
            ],
            6.0,
            true,
        );
        let out2_low = String::from_utf8_lossy(&res2.stdout).to_lowercase();
        res2.code == 0 && !out2_low.contains("error:")
    }

    pub fn force_stop_package(&mut self, package_name: &str) -> bool {
        let pkg = package_name.trim();
        if self.serial.is_empty() || pkg.is_empty() {
            return false;
        }
        let serial = self.serial.clone();
        self.run(
            &["-s", &serial, "shell", "am", "force-stop", pkg],
            4.5,
            true,
        )
        .code
            == 0
    }

    pub fn get_top_package(&mut self) -> String {
        if self.serial.is_empty() {
            return String::new();
        }
        let serial = self.serial.clone();
        let res = self.run(
            &["-s", &serial, "shell", "dumpsys", "activity", "activities"],
            4.5,
            true,
        );
        if res.code != 0 {
            return String::new();
        }
        parse_top_package_from_dumpsys(&String::from_utf8_lossy(&res.stdout))
    }

    pub fn keyevents(&mut self, keycodes: &[u32]) -> bool {
        if self.serial.is_empty() || keycodes.is_empty() {
            return false;
        }
        let serial = self.serial.clone();
        let kc_strs: Vec<String> = keycodes.iter().map(u32::to_string).collect();
        let mut args: Vec<&str> = vec!["-s", &serial, "shell", "input", "keyevent"];
        args.extend(kc_strs.iter().map(String::as_str));
        let timeout_s = (0.08 * (keycodes.len() as f64) + 2.5).max(3.5);
        self.run(&args, timeout_s, true).code == 0
    }

    pub fn input_text(&mut self, text: &str) -> bool {
        if self.serial.is_empty() {
            self.last_error = "未选择 ADB 设备".to_string();
            return false;
        }
        if text.is_empty() {
            return true;
        }
        let serial = self.serial.clone();
        let cmd = format!("input text {}", escape_adb_input_text(text));
        self.run(&["-s", &serial, "shell", &cmd], 4.5, true).code == 0
    }

    pub fn clear_and_input_text_norm(
        &mut self,
        rx: f64,
        ry: f64,
        text: &str,
        clear_count: usize,
        focus_delay_s: f64,
    ) -> bool {
        let (ok, _) = self.tap_norm(rx, ry);
        if !ok {
            return false;
        }
        if focus_delay_s > 0.0 {
            thread::sleep(Duration::from_secs_f64(focus_delay_s));
        }
        if clear_count > 0 {
            let mut codes = Vec::with_capacity(clear_count + 1);
            codes.push(123); // KEYCODE_MOVE_END
            codes.resize(clear_count + 1, 67); // KEYCODE_DEL
            let _ = self.keyevents(&codes);
            thread::sleep(Duration::from_millis(180));
        }
        self.input_text(text)
    }
}

/// Extract foreground resumed Android package name from `dumpsys activity activities`.
pub fn parse_top_package_from_dumpsys(output: &str) -> String {
    for line in output.lines() {
        if line.contains("topResumedActivity")
            || line.contains("mResumedActivity")
            || line.contains("ResumedActivity")
        {
            for tok in line.split_whitespace() {
                if let Some((pkg, _)) = tok.split_once('/') {
                    let cleaned = pkg.trim_start_matches('{');
                    if cleaned.contains('.')
                        && cleaned
                            .bytes()
                            .all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'_')
                    {
                        return cleaned.to_string();
                    }
                }
            }
        }
    }
    String::new()
}

/// Snapshot returned in O(1) by [`AdbFrameGrabber::latest_frame`].
#[derive(Debug, Clone)]
pub struct GrabberSnapshot {
    pub frame: Option<Arc<RgbFrame>>,
    pub seq: u64,
    pub device_label: String,
    pub status: String,
    pub connected: bool,
}

struct GrabberShared {
    frame: Option<Arc<RgbFrame>>,
    seq: u64,
    device_label: String,
    status: String,
    connected: bool,
    poll_interval: Duration,
}

/// Strictly read-only background Android framebuffer grabber for live assistance.
pub struct AdbFrameGrabber {
    adb_path: String,
    preferred_serial: String,
    shared: Arc<(Mutex<GrabberShared>, Condvar)>,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl AdbFrameGrabber {
    pub fn new(adb_path: &str, preferred_serial: &str, poll_interval_s: f64) -> Self {
        Self {
            adb_path: adb_path.trim().to_string(),
            preferred_serial: preferred_serial.trim().to_string(),
            shared: Arc::new((
                Mutex::new(GrabberShared {
                    frame: None,
                    seq: 0,
                    device_label: String::new(),
                    status: "未启动".to_string(),
                    connected: false,
                    poll_interval: Duration::from_secs_f64(poll_interval_s.clamp(0.05, 2.0)),
                }),
                Condvar::new(),
            )),
            stop: Arc::new(AtomicBool::new(false)),
            handle: None,
        }
    }

    pub fn set_poll_interval(&self, interval_s: f64) {
        let clamped = Duration::from_secs_f64(interval_s.clamp(0.05, 2.0));
        let (lock, cvar) = &*self.shared;
        if let Ok(mut guard) = lock.lock() {
            let wake = clamped < guard.poll_interval;
            guard.poll_interval = clamped;
            if wake {
                cvar.notify_all();
            }
        }
    }

    pub fn start(&mut self) {
        if self.handle.is_some() {
            return;
        }
        self.stop.store(false, Ordering::SeqCst);
        {
            let (lock, _) = &*self.shared;
            if let Ok(mut g) = lock.lock() {
                g.frame = None;
                g.seq = 0;
                g.connected = false;
                g.status = "正在连接 ADB 模拟器...".to_string();
            }
        }

        let adb_path = self.adb_path.clone();
        let preferred = self.preferred_serial.clone();
        let shared = Arc::clone(&self.shared);
        let stop = Arc::clone(&self.stop);

        self.handle = Some(thread::spawn(move || {
            let mut driver = AdbDriver::new(&adb_path, &preferred);
            let mut fail_streak = 0u32;
            let (lock, cvar) = &*shared;

            while !stop.load(Ordering::Relaxed) {
                let is_connected = lock.lock().map(|g| g.connected).unwrap_or(false);
                if !is_connected {
                    match driver.connect_first_available(&preferred) {
                        None => {
                            let err = if driver.last_error.is_empty() {
                                "未发现在线模拟器（请开启 ADB 调试）".to_string()
                            } else {
                                driver.last_error.clone()
                            };
                            if let Ok(mut g) = lock.lock() {
                                g.connected = false;
                                g.device_label.clear();
                                g.status = err;
                                let _ = cvar.wait_timeout(g, Duration::from_millis(1600));
                            }
                            continue;
                        }
                        Some(dev) => {
                            if let Ok(mut g) = lock.lock() {
                                g.connected = true;
                                g.device_label = dev.display_label();
                                g.status = format!("已连接 {}", g.device_label);
                            }
                            fail_streak = 0;
                        }
                    }
                }

                let t0 = Instant::now();
                match driver.capture_frame() {
                    Some(frame) => {
                        fail_streak = 0;
                        let w = frame.width;
                        let h = frame.height;
                        let arc_frame = Arc::new(frame);
                        if let Ok(mut g) = lock.lock() {
                            g.frame = Some(arc_frame);
                            g.seq += 1;
                            if g.device_label.is_empty() {
                                g.device_label = format!("{} · {w}×{h}", driver.serial);
                            }
                            g.status = format!("ADB原生 {w}×{h}");
                        }
                    }
                    None => {
                        fail_streak += 1;
                        let err = if driver.last_error.is_empty() {
                            "ADB 截屏失败".to_string()
                        } else {
                            driver.last_error.clone()
                        };
                        if let Ok(mut g) = lock.lock() {
                            g.status = format!("ADB 重试中 ({fail_streak}/5): {err}");
                            if fail_streak >= 5 {
                                g.connected = false;
                                let _ = cvar.wait_timeout(g, Duration::from_millis(1200));
                                continue;
                            }
                        }
                    }
                }

                if let Ok(g) = lock.lock() {
                    let target = g.poll_interval;
                    let rem = target
                        .saturating_sub(t0.elapsed())
                        .max(Duration::from_millis(15));
                    let _ = cvar.wait_timeout(g, rem);
                }
            }
        }));
    }

    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        let (lock, cvar) = &*self.shared;
        cvar.notify_all();
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        if let Ok(mut g) = lock.lock() {
            g.connected = false;
            g.status = "已停止".to_string();
        }
    }

    pub fn latest_frame(&self) -> GrabberSnapshot {
        let (lock, _) = &*self.shared;
        let g = lock.lock().expect("grabber mutex poisoned");
        GrabberSnapshot {
            frame: g.frame.clone(),
            seq: g.seq,
            device_label: g.device_label.clone(),
            status: g.status.clone(),
            connected: g.connected,
        }
    }
}

impl Drop for AdbFrameGrabber {
    fn drop(&mut self) {
        self.stop();
    }
}
