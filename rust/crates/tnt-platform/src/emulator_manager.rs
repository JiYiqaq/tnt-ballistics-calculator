//! Multi-instance Android emulator lifecycle manager (LDPlayer 9/14 `ldconsole.exe`).

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

#[cfg(windows)]
use std::os::windows::process::CommandExt;

use encoding_rs::GBK;

use crate::adb_driver::{discover_adb_executable, iter_running_emulator_dirs, AdbDriver};

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// One discovered emulator VM instance (e.g. LDPlayer index 0, 1, 2...).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmulatorInstance {
    pub index: u32,
    pub name: String,
    /// `0` = stopped, `2` = booting, `1` = android started.
    pub android_state: i32,
    pub top_hwnd: isize,
    pub bind_hwnd: isize,
    pub player_pid: i32,
    pub vbox_pid: i32,
    pub width: u32,
    pub height: u32,
    pub dpi: u32,
    pub backend: String,
}

impl EmulatorInstance {
    pub fn instance_key(&self) -> String {
        format!("{}:{}", self.backend, self.index)
    }

    pub fn is_running(&self) -> bool {
        self.android_state == 1
    }

    pub fn is_booting(&self) -> bool {
        self.android_state == 2 || (self.android_state == 0 && self.player_pid > 0)
    }

    pub fn preferred_serial(&self) -> String {
        format!("emulator-{}", 5554 + self.index * 2)
    }

    pub fn tcp_serial(&self) -> String {
        format!("127.0.0.1:{}", 5555 + self.index * 2)
    }

    pub fn display_label(&self) -> String {
        let st = if self.is_running() {
            "运行中"
        } else if self.is_booting() {
            "启动中"
        } else {
            "未启动"
        };
        let res = if self.width > 0 && self.height > 0 {
            format!(" · {}×{}", self.width, self.height)
        } else {
            String::new()
        };
        format!("[{}] {} ({st}{res})", self.index, self.name)
    }
}

/// Parse `ldconsole.exe list2` CSV output into structured [`EmulatorInstance`] objects.
pub fn parse_ldconsole_list2(output: &str) -> Vec<EmulatorInstance> {
    let mut instances = Vec::new();
    for raw_line in output.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split(',').map(str::trim).collect();
        if cols.len() < 7 {
            continue;
        }
        let Ok(index) = cols[0].parse::<u32>() else {
            continue;
        };
        let Ok(top_hwnd) = cols[2].parse::<isize>() else {
            continue;
        };
        let Ok(bind_hwnd) = cols[3].parse::<isize>() else {
            continue;
        };
        let Ok(android_state) = cols[4].parse::<i32>() else {
            continue;
        };
        let Ok(player_pid) = cols[5].parse::<i32>() else {
            continue;
        };
        let Ok(vbox_pid) = cols[6].parse::<i32>() else {
            continue;
        };
        let width = cols.get(7).and_then(|s| s.parse::<u32>().ok()).unwrap_or(0);
        let height = cols.get(8).and_then(|s| s.parse::<u32>().ok()).unwrap_or(0);
        let dpi = cols.get(9).and_then(|s| s.parse::<u32>().ok()).unwrap_or(0);
        let name = if cols[1].is_empty() {
            format!("雷电模拟器-{index}")
        } else {
            cols[1].to_string()
        };
        instances.push(EmulatorInstance {
            index,
            name,
            android_state,
            top_hwnd,
            bind_hwnd,
            player_pid,
            vbox_pid,
            width,
            height,
            dpi,
            backend: "ldplayer".to_string(),
        });
    }
    instances
}

/// Locate `ldconsole.exe` or `dnconsole.exe` matching the user's LDPlayer installation.
pub fn discover_ldconsole_executable(preferred_adb_or_dir: &str) -> Option<PathBuf> {
    if !preferred_adb_or_dir.trim().is_empty() {
        let p = Path::new(preferred_adb_or_dir.trim());
        let base = if p.is_dir() {
            p
        } else {
            p.parent().unwrap_or(p)
        };
        for exe in ["ldconsole.exe", "dnconsole.exe"] {
            let cand = base.join(exe);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }

    for d in iter_running_emulator_dirs() {
        for exe in ["ldconsole.exe", "dnconsole.exe"] {
            let cand = d.join(exe);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }

    for drv in ["C:", "D:", "E:", "F:", "G:"] {
        for sub in ["leidian", "LDPlayer"] {
            let root = PathBuf::from(format!("{drv}\\{sub}"));
            let Ok(entries) = std::fs::read_dir(&root) else {
                continue;
            };
            let mut dirs: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.to_lowercase().starts_with("ldplayer"))
                })
                .collect();
            dirs.sort();
            dirs.reverse();
            for d in dirs {
                for exe in ["ldconsole.exe", "dnconsole.exe"] {
                    let cand = d.join(exe);
                    if cand.is_file() {
                        return Some(cand);
                    }
                }
            }
        }
    }

    if let Some(adb) = discover_adb_executable("") {
        if let Some(base) = adb.parent() {
            for exe in ["ldconsole.exe", "dnconsole.exe"] {
                let cand = base.join(exe);
                if cand.is_file() {
                    return Some(cand);
                }
            }
        }
    }

    None
}

fn decode_console_bytes(raw: &[u8]) -> String {
    let (decoded, _, had_errors) = GBK.decode(raw);
    if !had_errors {
        decoded.into_owned()
    } else {
        String::from_utf8_lossy(raw).into_owned()
    }
}

/// Controller for discovering, cold-booting, binding ADB, and shutting down emulator instances.
pub struct EmulatorManager {
    pub console_path: String,
    pub adb_path: String,
    pub last_error: String,
}

impl EmulatorManager {
    pub fn new(adb_path: &str, console_path: &str) -> Self {
        let resolved_console = if !console_path.trim().is_empty() {
            console_path.trim().to_string()
        } else {
            discover_ldconsole_executable(adb_path)
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_default()
        };

        let resolved_adb = if !adb_path.trim().is_empty() && Path::new(adb_path.trim()).is_file() {
            adb_path.trim().to_string()
        } else if !resolved_console.is_empty() {
            let sib = Path::new(&resolved_console)
                .parent()
                .map(|p| p.join("adb.exe"));
            if let Some(s) = sib.filter(|p| p.is_file()) {
                s.to_string_lossy().into_owned()
            } else {
                discover_adb_executable("")
                    .map(|p| p.to_string_lossy().into_owned())
                    .unwrap_or_default()
            }
        } else {
            discover_adb_executable("")
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_default()
        };

        Self {
            console_path: resolved_console,
            adb_path: resolved_adb,
            last_error: String::new(),
        }
    }

    pub fn ensure_console_path(&mut self) -> Option<String> {
        if !self.console_path.is_empty() && Path::new(&self.console_path).is_file() {
            return Some(self.console_path.clone());
        }
        if let Some(found) = discover_ldconsole_executable(&self.adb_path) {
            self.console_path = found.to_string_lossy().into_owned();
            if self.adb_path.is_empty() || !Path::new(&self.adb_path).is_file() {
                if let Some(sib) = found.parent().map(|p| p.join("adb.exe")).filter(|p| p.is_file())
                {
                    self.adb_path = sib.to_string_lossy().into_owned();
                }
            }
            return Some(self.console_path.clone());
        }
        None
    }

    fn run_console(&mut self, args: &[&str]) -> (i32, String) {
        let Some(exe) = self.ensure_console_path() else {
            self.last_error =
                "未找到雷电 ldconsole.exe（请确认已安装雷电模拟器或手动指定 ADB 目录）".to_string();
            return (-1, String::new());
        };
        let mut cmd = Command::new(&exe);
        cmd.args(args).stdout(Stdio::piped()).stderr(Stdio::piped());
        #[cfg(windows)]
        cmd.creation_flags(CREATE_NO_WINDOW);

        match cmd.output() {
            Ok(out) => {
                let code = out.status.code().unwrap_or(-1);
                let txt = decode_console_bytes(&out.stdout);
                if code != 0 {
                    let err = decode_console_bytes(&out.stderr).trim().to_string();
                    if !err.is_empty() {
                        self.last_error = err;
                    }
                }
                (code, txt)
            }
            Err(err) => {
                self.last_error = format!("模拟器控制异常: {err}");
                (-3, String::new())
            }
        }
    }

    pub fn list_instances(&mut self) -> Vec<EmulatorInstance> {
        let (rc, txt) = self.run_console(&["list2"]);
        if rc != 0 {
            return Vec::new();
        }
        parse_ldconsole_list2(&txt)
    }

    pub fn get_instance(&mut self, index: u32) -> Option<EmulatorInstance> {
        self.list_instances()
            .into_iter()
            .find(|inst| inst.index == index)
    }

    pub fn launch_instance(&mut self, index: u32) -> bool {
        let idx = index.to_string();
        self.run_console(&["launch", "--index", &idx]).0 == 0
    }

    pub fn quit_instance(&mut self, index: u32) -> bool {
        let idx = index.to_string();
        self.run_console(&["quit", "--index", &idx]).0 == 0
    }

    pub fn reboot_instance(&mut self, index: u32) -> bool {
        let idx = index.to_string();
        self.run_console(&["reboot", "--index", &idx]).0 == 0
    }

    pub fn bind_driver_for_instance(&mut self, inst: &EmulatorInstance) -> Option<AdbDriver> {
        let mut drv = AdbDriver::new(&self.adb_path, "");
        let devs = drv.list_devices(true);
        let pref = inst.preferred_serial();
        let tcp = inst.tcp_serial();
        if let Some(d) = devs.iter().find(|d| d.serial == pref || d.serial == tcp) {
            drv.serial = d.serial.clone();
            return Some(drv);
        }
        let c = drv.run(&["connect", &tcp], 2.0, true);
        let c_out = String::from_utf8_lossy(&c.stdout).to_lowercase();
        if c.code == 0 && (c_out.contains("connected") || c_out.contains("already")) {
            let devs2 = drv.list_devices(false);
            if let Some(d) = devs2.iter().find(|d| d.serial == pref || d.serial == tcp) {
                drv.serial = d.serial.clone();
                return Some(drv);
            }
        }
        if inst.index == 0 && devs.len() == 1 {
            drv.serial = devs[0].serial.clone();
            return Some(drv);
        }
        self.last_error = format!(
            "未能绑定实例 [{}] {} 的 ADB 端口 ({pref})",
            inst.index, inst.name
        );
        None
    }

    pub fn ensure_instance_ready<F>(
        &mut self,
        index: u32,
        timeout_s: f64,
        stop_flag: Option<&AtomicBool>,
        mut on_progress: Option<F>,
    ) -> Option<AdbDriver>
    where
        F: FnMut(&str),
    {
        let inst = match self.get_instance(index) {
            Some(i) => i,
            None => {
                let mut drv = AdbDriver::new(&self.adb_path, "");
                if drv.connect_first_available("").is_some() {
                    return Some(drv);
                }
                self.last_error = format!("未找到索引为 {index} 的雷电模拟器实例");
                return None;
            }
        };

        if !inst.is_running() && !inst.is_booting() {
            if let Some(cb) = on_progress.as_mut() {
                cb(&format!("正在冷启动模拟器 [{}] {}...", inst.index, inst.name));
            }
            if !self.launch_instance(index) {
                return None;
            }
        }

        let total_dur = Duration::from_secs_f64(timeout_s.max(15.0));
        let start = Instant::now();
        let deadline = start + total_dur;

        while Instant::now() < deadline {
            if stop_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
                self.last_error = "用户已取消启动等待".to_string();
                return None;
            }

            if let Some(cur) = self.get_instance(index) {
                if cur.is_running() {
                    if let Some(mut drv) = self.bind_driver_for_instance(&cur) {
                        if drv.is_boot_completed() && drv.capture_frame().is_some() {
                            if let Some(cb) = on_progress.as_mut() {
                                cb(&format!(
                                    "模拟器 [{}] {} 已就绪 ({} · {}×{})",
                                    cur.index, cur.name, drv.serial, drv.screen_width, drv.screen_height
                                ));
                            }
                            return Some(drv);
                        }
                    }
                }
            }

            if let Some(cb) = on_progress.as_mut() {
                cb(&format!(
                    "等待模拟器 [{}] {} 系统与 ADB 就绪 ({}s)...",
                    inst.index,
                    inst.name,
                    start.elapsed().as_secs()
                ));
            }
            thread::sleep(Duration::from_millis(1800));
        }

        self.last_error = format!(
            "等待模拟器 [{}] {} 开机超时 ({:.0}s)",
            inst.index, inst.name, timeout_s
        );
        None
    }
}
