//! Passive read-only Windows game & Android emulator viewport auto-detection and GDI capture.
//!
//! Uses only standard Win32 window-geometry queries (`EnumWindows`, `EnumChildWindows`,
//! `GetClientRect`, `ClientToScreen`, `DwmGetWindowAttribute`) and reusable `BitBlt` GDI capture.

/// Physical screen rectangle `(x, y, width, height)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WindowRect {
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
}

/// Auto-detected game/emulator viewport in physical screen coordinates.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrackedWindow {
    /// Top-level window HWND.
    pub hwnd: isize,
    /// Inner render child HWND (or same as `hwnd` for single-HWND clients).
    pub render_hwnd: isize,
    /// Friendly short name (e.g. `"雷电模拟器"`).
    pub label: String,
    /// Full top-level window title.
    pub title: String,
    /// Physical pixel viewport rect `(x, y, w, h)`.
    pub rect: WindowRect,
    /// Detection priority (`>= 50` known emulator/TNT client, `< 50` generic).
    pub priority: i32,
}

struct EmulatorSignature {
    priority: i32,
    label: &'static str,
    title_keywords: &'static [&'static str],
    class_keywords: &'static [&'static str],
}

const EMULATOR_SIGNATURES: &[EmulatorSignature] = &[
    EmulatorSignature {
        priority: 100,
        label: "雷电模拟器",
        title_keywords: &["雷电模拟器", "ldplayer"],
        class_keywords: &["ldplayermainframe"],
    },
    EmulatorSignature {
        priority: 98,
        label: "MuMu模拟器",
        title_keywords: &["mumu模拟器", "网易mumu", "mumu player", "nemuplayer"],
        class_keywords: &["nemuplayer"],
    },
    EmulatorSignature {
        priority: 96,
        label: "蓝叠模拟器",
        title_keywords: &["bluestacks", "蓝叠"],
        class_keywords: &["bluestacks"],
    },
    EmulatorSignature {
        priority: 95,
        label: "夜神模拟器",
        title_keywords: &["夜神模拟器", "noxplayer"],
        class_keywords: &["nox"],
    },
    EmulatorSignature {
        priority: 94,
        label: "逍遥模拟器",
        title_keywords: &["逍遥模拟器", "memu"],
        class_keywords: &["memu"],
    },
    EmulatorSignature {
        priority: 92,
        label: "腾讯手游助手",
        title_keywords: &["腾讯手游助手", "gameloop"],
        class_keywords: &[],
    },
    EmulatorSignature {
        priority: 90,
        label: "手机投屏",
        title_keywords: &["qtscrcpy", "scrcpy", "雷电云"],
        class_keywords: &[],
    },
    EmulatorSignature {
        priority: 88,
        label: "TNT游戏窗口",
        title_keywords: &["这不是tnt", "tnt-qseven", "tnt弹道", "tnt 弹道", "弹道轨迹"],
        class_keywords: &[],
    },
];

const RENDER_CHILD_KEYWORDS: &[&str] = &[
    "renderwindow",
    "therender",
    "nemuwin",
    "nemurender",
    "screenboardclasswindow",
    "aenginerenderwindow",
    "bluestacks android plugin",
    "hd-player",
    "subwin",
    "opengl",
    "d3d",
];

const IGNORED_CLASSES: &[&str] = &[
    "progman",
    "workerw",
    "shell_traywnd",
    "shell_secondarytraywnd",
    "windows.ui.core.corewindow",
    "applicationframewindow",
];

const NON_GAME_TITLE_KEYWORDS: &[&str] = &[
    "弹道计算器",
    "antigravity",
    "visual studio code",
    "vscode",
    "cursor",
    "pycharm",
    "google chrome",
    "microsoft edge",
    "mozilla firefox",
    "notepad",
    "记事本",
];

/// Pure helper matching a top-level window's title/class against known emulators or TNT clients.
pub fn classify_window_signature(title: &str, class_name: &str) -> Option<(i32, &'static str)> {
    let t_low = title.trim().to_lowercase();
    let c_low = class_name.trim().to_lowercase();
    if t_low.is_empty() && c_low.is_empty() {
        return None;
    }
    if t_low.contains("弹道计算器") {
        return None;
    }
    let is_non_game_app = NON_GAME_TITLE_KEYWORDS.iter().any(|k| t_low.contains(k));
    for sig in EMULATOR_SIGNATURES {
        if sig.priority <= 88 && is_non_game_app {
            continue;
        }
        let class_hit = sig.class_keywords.iter().any(|k| c_low.contains(k));
        let title_hit = sig.title_keywords.iter().any(|k| t_low.contains(k));
        if class_hit || title_hit {
            return Some((sig.priority, sig.label));
        }
    }
    None
}

fn is_render_child_name(title: &str, class_name: &str) -> bool {
    let t_low = title.trim().to_lowercase();
    let c_low = class_name.trim().to_lowercase();
    RENDER_CHILD_KEYWORDS
        .iter()
        .any(|k| c_low.contains(k) || t_low.contains(k))
}

#[cfg(windows)]
mod win32 {
    use std::ffi::c_void;
    use std::mem::size_of;

    use windows::Win32::Foundation::{BOOL, HWND, LPARAM, POINT, RECT};
    use windows::Win32::Graphics::Dwm::{DwmGetWindowAttribute, DWMWA_CLOAKED};
    use windows::Win32::Graphics::Gdi::{
        BitBlt, ClientToScreen, CreateCompatibleBitmap, CreateCompatibleDC, DeleteDC, DeleteObject,
        GetDC, GetDIBits, ReleaseDC, SelectObject, BITMAPINFO, BITMAPINFOHEADER, BI_RGB,
        DIB_RGB_COLORS, HBITMAP, HDC, HGDIOBJ, SRCCOPY,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        EnumChildWindows, EnumWindows, GetClassNameW, GetClientRect, GetWindowTextLengthW,
        GetWindowTextW, GetWindowThreadProcessId, IsIconic, IsWindow, IsWindowVisible,
    };

    use super::{
        classify_window_signature, is_render_child_name, TrackedWindow, WindowRect,
        IGNORED_CLASSES,
    };
    use crate::frame::RgbFrame;

    fn hwnd_from_raw(raw: isize) -> HWND {
        HWND(raw as *mut c_void)
    }

    fn get_window_text(hwnd: HWND) -> String {
        let len = unsafe { GetWindowTextLengthW(hwnd) };
        if len <= 0 {
            return String::new();
        }
        let mut buf = vec![0u16; (len as usize) + 1];
        let got = unsafe { GetWindowTextW(hwnd, &mut buf) };
        if got <= 0 {
            return String::new();
        }
        String::from_utf16_lossy(&buf[..got as usize])
    }

    fn get_class_name(hwnd: HWND) -> String {
        let mut buf = [0u16; 256];
        let got = unsafe { GetClassNameW(hwnd, &mut buf) };
        if got <= 0 {
            return String::new();
        }
        String::from_utf16_lossy(&buf[..got as usize])
    }

    fn is_window_cloaked(hwnd: HWND) -> bool {
        let mut cloaked: u32 = 0;
        let hr = unsafe {
            DwmGetWindowAttribute(
                hwnd,
                DWMWA_CLOAKED,
                (&mut cloaked as *mut u32).cast::<c_void>(),
                size_of::<u32>() as u32,
            )
        };
        hr.is_ok() && cloaked != 0
    }

    pub fn get_client_physical_rect(hwnd: HWND) -> Option<WindowRect> {
        unsafe {
            if !IsWindow(hwnd).as_bool()
                || !IsWindowVisible(hwnd).as_bool()
                || IsIconic(hwnd).as_bool()
            {
                return None;
            }
            let mut cr = RECT::default();
            if GetClientRect(hwnd, &mut cr).is_err() {
                return None;
            }
            let w = cr.right - cr.left;
            let h = cr.bottom - cr.top;
            if w < 200 || h < 120 {
                return None;
            }
            let mut pt = POINT { x: 0, y: 0 };
            if !ClientToScreen(hwnd, &mut pt).as_bool() {
                return None;
            }
            Some(WindowRect {
                x: pt.x,
                y: pt.y,
                width: w,
                height: h,
            })
        }
    }

    struct ChildScanState {
        parent_w: i32,
        parent_h: i32,
        parent_area: f64,
        named_hits: Vec<(i64, isize, WindowRect)>,
        large_hits: Vec<(i64, isize, WindowRect)>,
    }

    unsafe extern "system" fn enum_child_proc(ch: HWND, lparam: LPARAM) -> BOOL {
        let state = &mut *(lparam.0 as *mut ChildScanState);
        let Some(crect) = get_client_physical_rect(ch) else {
            return BOOL(1);
        };
        if crect.width < 300 || crect.height < 180 {
            return BOOL(1);
        }
        let area = i64::from(crect.width) * i64::from(crect.height);
        let cname = get_class_name(ch);
        let ctitle = get_window_text(ch);
        if is_render_child_name(&ctitle, &cname) {
            state.named_hits.push((area, ch.0 as isize, crect));
        } else if (area as f64) >= state.parent_area * 0.52
            && (crect.width < state.parent_w - 4 || crect.height < state.parent_h - 4)
        {
            let ar = f64::from(crect.width) / f64::from(crect.height).max(1.0);
            if (1.05..=2.5).contains(&ar) {
                state.large_hits.push((area, ch.0 as isize, crect));
            }
        }
        BOOL(1)
    }

    pub fn find_best_render_child(parent_hwnd: HWND, parent_phys: WindowRect) -> (isize, WindowRect) {
        let mut state = ChildScanState {
            parent_w: parent_phys.width,
            parent_h: parent_phys.height,
            parent_area: f64::from((parent_phys.width * parent_phys.height).max(1)),
            named_hits: Vec::new(),
            large_hits: Vec::new(),
        };
        let _ = unsafe {
            EnumChildWindows(
                parent_hwnd,
                Some(enum_child_proc),
                LPARAM(&mut state as *mut ChildScanState as isize),
            )
        };
        if !state.named_hits.is_empty() {
            state.named_hits.sort_by_key(|a| std::cmp::Reverse(a.0));
            let (_, ch, rect) = state.named_hits[0];
            return (ch, rect);
        }
        if !state.large_hits.is_empty() {
            state.large_hits.sort_by_key(|a| std::cmp::Reverse(a.0));
            let (_, ch, rect) = state.large_hits[0];
            return (ch, rect);
        }
        (parent_hwnd.0 as isize, parent_phys)
    }

    pub fn query_tracked_physical_rect(tracked: &mut TrackedWindow) -> Option<WindowRect> {
        let parent = hwnd_from_raw(tracked.hwnd);
        unsafe {
            if !IsWindow(parent).as_bool()
                || !IsWindowVisible(parent).as_bool()
                || IsIconic(parent).as_bool()
            {
                return None;
            }
        }
        let phys = match get_client_physical_rect(hwnd_from_raw(tracked.render_hwnd)) {
            Some(r) => r,
            None => {
                let p_phys = get_client_physical_rect(parent)?;
                let (new_child, r) = find_best_render_child(parent, p_phys);
                tracked.render_hwnd = new_child;
                r
            }
        };
        tracked.rect = phys;
        Some(phys)
    }

    struct TopScanState {
        own_pid: u32,
        known: Vec<TrackedWindow>,
        generic: Vec<TrackedWindow>,
    }

    unsafe extern "system" fn enum_top_proc(hwnd: HWND, lparam: LPARAM) -> BOOL {
        let state = &mut *(lparam.0 as *mut TopScanState);
        if !IsWindowVisible(hwnd).as_bool() || IsIconic(hwnd).as_bool() || is_window_cloaked(hwnd) {
            return BOOL(1);
        }
        let mut pid = 0u32;
        let _ = GetWindowThreadProcessId(hwnd, Some(&mut pid));
        if pid == state.own_pid {
            return BOOL(1);
        }
        let title = get_window_text(hwnd);
        let cname = get_class_name(hwnd);
        if IGNORED_CLASSES.contains(&cname.to_lowercase().as_str()) {
            return BOOL(1);
        }
        let Some(p_phys) = get_client_physical_rect(hwnd) else {
            return BOOL(1);
        };
        if p_phys.width < 420 || p_phys.height < 260 {
            return BOOL(1);
        }

        if let Some((prio, label)) = classify_window_signature(&title, &cname) {
            let (r_hwnd, r_phys) = find_best_render_child(hwnd, p_phys);
            state.known.push(TrackedWindow {
                hwnd: hwnd.0 as isize,
                render_hwnd: r_hwnd,
                label: label.to_string(),
                title: if title.is_empty() {
                    label.to_string()
                } else {
                    title
                },
                rect: r_phys,
                priority: prio,
            });
        } else if !title.is_empty() && p_phys.width >= 560 && p_phys.height >= 340 {
            let ar = f64::from(p_phys.width) / f64::from(p_phys.height).max(1.0);
            if (1.1..=2.4).contains(&ar) {
                let short_label: String = title.chars().take(14).collect();
                state.generic.push(TrackedWindow {
                    hwnd: hwnd.0 as isize,
                    render_hwnd: hwnd.0 as isize,
                    label: short_label,
                    title,
                    rect: p_phys,
                    priority: 10,
                });
            }
        }
        BOOL(1)
    }

    pub fn list_candidate_windows(exclude_pid: Option<u32>) -> Vec<TrackedWindow> {
        let mut state = TopScanState {
            own_pid: exclude_pid.unwrap_or_else(std::process::id),
            known: Vec::new(),
            generic: Vec::new(),
        };
        let _ = unsafe {
            EnumWindows(
                Some(enum_top_proc),
                LPARAM(&mut state as *mut TopScanState as isize),
            )
        };
        state.known.sort_by_key(|a| std::cmp::Reverse(a.priority));
        state.known.extend(state.generic.into_iter().take(6));
        state.known
    }

    /// Reusable thread-safe Win32 GDI `BitBlt` screen-region capturer (zero object churn).
    pub struct Win32ScreenCapturer {
        hdc_mem: HDC,
        hbmp: HBITMAP,
        old_obj: HGDIOBJ,
        w: i32,
        h: i32,
        bgra_buf: Vec<u8>,
    }

    // SAFETY: Internal GDI handles are owned exclusively by `&mut self` calls.
    unsafe impl Send for Win32ScreenCapturer {}

    impl Default for Win32ScreenCapturer {
        fn default() -> Self {
            Self::new()
        }
    }

    impl Win32ScreenCapturer {
        pub fn new() -> Self {
            Self {
                hdc_mem: HDC::default(),
                hbmp: HBITMAP::default(),
                old_obj: HGDIOBJ::default(),
                w: 0,
                h: 0,
                bgra_buf: Vec::new(),
            }
        }

        fn release_target(&mut self) {
            unsafe {
                if !self.hdc_mem.is_invalid() && !self.old_obj.is_invalid() {
                    let _ = SelectObject(self.hdc_mem, self.old_obj);
                    self.old_obj = HGDIOBJ::default();
                }
                if !self.hbmp.is_invalid() {
                    let _ = DeleteObject(HGDIOBJ(self.hbmp.0));
                    self.hbmp = HBITMAP::default();
                }
                if !self.hdc_mem.is_invalid() {
                    let _ = DeleteDC(self.hdc_mem);
                    self.hdc_mem = HDC::default();
                }
            }
            self.w = 0;
            self.h = 0;
            self.bgra_buf.clear();
        }

        /// Capture physical screen rectangle into contiguous RGB888 [`RgbFrame`].
        pub fn grab_physical(&mut self, rect: WindowRect) -> Option<RgbFrame> {
            let pw = rect.width;
            let ph = rect.height;
            if pw < 32 || ph < 32 {
                return None;
            }
            let hdc_scr = unsafe { GetDC(HWND::default()) };
            if hdc_scr.is_invalid() {
                return None;
            }

            let result = (|| -> Option<RgbFrame> {
                if self.w != pw
                    || self.h != ph
                    || self.hdc_mem.is_invalid()
                    || self.hbmp.is_invalid()
                {
                    self.release_target();
                    let hdc_mem = unsafe { CreateCompatibleDC(hdc_scr) };
                    if hdc_mem.is_invalid() {
                        return None;
                    }
                    let hbmp = unsafe { CreateCompatibleBitmap(hdc_scr, pw, ph) };
                    if hbmp.is_invalid() {
                        unsafe {
                            let _ = DeleteDC(hdc_mem);
                        }
                        return None;
                    }
                    let old_obj = unsafe { SelectObject(hdc_mem, HGDIOBJ(hbmp.0)) };
                    self.hdc_mem = hdc_mem;
                    self.hbmp = hbmp;
                    self.old_obj = old_obj;
                    self.w = pw;
                    self.h = ph;
                    self.bgra_buf.resize((pw as usize) * (ph as usize) * 4, 0);
                }

                unsafe {
                    BitBlt(self.hdc_mem, 0, 0, pw, ph, hdc_scr, rect.x, rect.y, SRCCOPY).ok()?;
                }

                let mut bmi = BITMAPINFO {
                    bmiHeader: BITMAPINFOHEADER {
                        biSize: size_of::<BITMAPINFOHEADER>() as u32,
                        biWidth: pw,
                        biHeight: -ph, // top-down DIB
                        biPlanes: 1,
                        biBitCount: 32,
                        biCompression: BI_RGB.0,
                        ..Default::default()
                    },
                    ..Default::default()
                };

                let rows = unsafe {
                    GetDIBits(
                        self.hdc_mem,
                        self.hbmp,
                        0,
                        ph as u32,
                        Some(self.bgra_buf.as_mut_ptr().cast::<c_void>()),
                        &mut bmi,
                        DIB_RGB_COLORS,
                    )
                };
                if rows != ph {
                    return None;
                }

                let pixels = (pw as usize) * (ph as usize);
                let mut rgb = Vec::with_capacity(pixels * 3);
                for px in self.bgra_buf.as_chunks::<4>().0 {
                    rgb.push(px[2]);
                    rgb.push(px[1]);
                    rgb.push(px[0]);
                }
                RgbFrame::new(pw as u32, ph as u32, rgb)
            })();

            unsafe {
                let _ = ReleaseDC(HWND::default(), hdc_scr);
            }
            if result.is_none() {
                self.release_target();
            }
            result
        }
    }

    impl Drop for Win32ScreenCapturer {
        fn drop(&mut self) {
            self.release_target();
        }
    }
}

#[cfg(not(windows))]
mod win32 {
    use super::{TrackedWindow, WindowRect};
    use crate::frame::RgbFrame;

    pub fn query_tracked_physical_rect(tracked: &mut TrackedWindow) -> Option<WindowRect> {
        Some(tracked.rect)
    }

    pub fn list_candidate_windows(_exclude_pid: Option<u32>) -> Vec<TrackedWindow> {
        Vec::new()
    }

    #[derive(Default)]
    pub struct Win32ScreenCapturer;

    impl Win32ScreenCapturer {
        pub fn new() -> Self {
            Self
        }
        pub fn grab_physical(&mut self, _rect: WindowRect) -> Option<RgbFrame> {
            None
        }
    }
}

pub use win32::{list_candidate_windows, query_tracked_physical_rect, Win32ScreenCapturer};

/// Auto-detect the active TNT game or emulator window (Tier-1 signature + optional Tier-2 visual probe).
pub fn auto_discover_game_window<F>(
    visual_probe: Option<F>,
    exclude_pid: Option<u32>,
) -> Option<TrackedWindow>
where
    F: Fn(WindowRect) -> bool,
{
    let cands = list_candidate_windows(exclude_pid);
    if cands.is_empty() {
        return None;
    }

    let (known, generic): (Vec<_>, Vec<_>) = cands.into_iter().partition(|c| c.priority >= 50);

    if let Some(probe) = visual_probe {
        for c in &known {
            if probe(c.rect) {
                return Some(c.clone());
            }
        }
        for c in &generic {
            if probe(c.rect) {
                return Some(c.clone());
            }
        }
    }

    known.into_iter().next()
}
