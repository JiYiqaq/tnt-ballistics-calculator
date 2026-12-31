//! Passive, strictly viewport-scoped gameplay input observer for match recording.
//!
//! Uses read-only Win32 polling (`GetAsyncKeyState` / `GetCursorPos` / `WindowFromPoint` /
//! `GetForegroundWindow`) — zero global hooks, zero DLL injection, zero input simulation.

use std::collections::HashMap;
use std::time::Instant;

use serde::{Deserialize, Serialize};

pub const VK_LBUTTON: u16 = 0x01;
pub const VK_RBUTTON: u16 = 0x02;

/// Whitelisted gameplay keys only (never captures arbitrary text typing).
pub const GAMEPLAY_KEY_VKS: &[(u16, &str)] = &[
    (0x20, "Space"),
    (0x0D, "Enter"),
    (0x1B, "Esc"),
    (0x09, "Tab"),
    (0x25, "Left"),
    (0x26, "Up"),
    (0x27, "Right"),
    (0x28, "Down"),
    (0x31, "1"),
    (0x32, "2"),
    (0x33, "3"),
    (0x34, "4"),
    (0x35, "5"),
    (0x36, "6"),
    (0x57, "W"),
    (0x41, "A"),
    (0x53, "S"),
    (0x44, "D"),
    (0x51, "Q"),
    (0x45, "E"),
    (0x52, "R"),
    (0x46, "F"),
    (0x54, "T"),
    (0x47, "G"),
    (0x5A, "Z"),
    (0x58, "X"),
    (0x43, "C"),
    (0x56, "V"),
    (0x42, "B"),
    (0x50, "P"),
];

const MOUSE_BUTTONS: &[(u16, &str)] = &[(VK_LBUTTON, "left"), (VK_RBUTTON, "right")];

/// One passive in-game input event normalized to the tracked game viewport.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ObservedInputEvent {
    pub input_type: String,
    pub timestamp: f64,
    pub button: Option<String>,
    pub key: Option<String>,
    pub rx: Option<f64>,
    pub ry: Option<f64>,
    pub end_rx: Option<f64>,
    pub end_ry: Option<f64>,
    pub hold_ms: Option<u64>,
    pub drag_dist: Option<f64>,
}

/// Injectable backend trait for deterministic headless unit tests vs native Win32 polling.
pub trait InputBackend {
    fn is_vk_down(&self, vk: u16) -> bool;
    fn cursor_pos(&self) -> Option<(i32, i32)>;
    fn cursor_hits_target(&self, tracked_hwnd: Option<isize>, own_pid: u32) -> bool;
    fn foreground_matches(&self, tracked_hwnd: Option<isize>, own_pid: u32) -> bool;
}

/// Read-only Win32 polling backend.
#[derive(Debug, Default, Clone, Copy)]
pub struct Win32InputBackend;

#[cfg(windows)]
mod win32_impl {
    use windows::Win32::Foundation::{HWND, POINT};
    use windows::Win32::UI::Input::KeyboardAndMouse::GetAsyncKeyState;
    use windows::Win32::UI::WindowsAndMessaging::{
        GetAncestor, GetCursorPos, GetForegroundWindow, GetWindowThreadProcessId, WindowFromPoint,
        GA_ROOT,
    };

    fn window_pid(hwnd: HWND) -> u32 {
        if hwnd.0.is_null() {
            return 0;
        }
        let mut pid = 0u32;
        // SAFETY: Standard Win32 query on an arbitrary HWND.
        unsafe {
            let _ = GetWindowThreadProcessId(hwnd, Some(&mut pid));
        }
        pid
    }

    fn root_hwnd(hwnd: HWND) -> isize {
        if hwnd.0.is_null() {
            return 0;
        }
        // SAFETY: Standard Win32 ancestor query.
        let root = unsafe { GetAncestor(hwnd, GA_ROOT) };
        if root.0.is_null() {
            hwnd.0 as isize
        } else {
            root.0 as isize
        }
    }

    pub fn is_vk_down(vk: u16) -> bool {
        // SAFETY: Read-only Win32 async key state query.
        let state = unsafe { GetAsyncKeyState(i32::from(vk)) };
        (state as u16 & 0x8000) != 0
    }

    pub fn cursor_pos() -> Option<(i32, i32)> {
        let mut pt = POINT::default();
        // SAFETY: Valid mutable pointer to `POINT`.
        unsafe { GetCursorPos(&mut pt) }.ok()?;
        Some((pt.x, pt.y))
    }

    pub fn cursor_hits_target(tracked_hwnd: Option<isize>, own_pid: u32) -> bool {
        let mut pt = POINT::default();
        if unsafe { GetCursorPos(&mut pt) }.is_err() {
            return false;
        }
        let hit = unsafe { WindowFromPoint(pt) };
        if hit.0.is_null() || window_pid(hit) == own_pid {
            return false;
        }
        if let Some(target) = tracked_hwnd.filter(|&h| h != 0) {
            let hit_raw = hit.0 as isize;
            if root_hwnd(hit) != target && hit_raw != target {
                return false;
            }
        }
        true
    }

    pub fn foreground_matches(tracked_hwnd: Option<isize>, own_pid: u32) -> bool {
        let fg = unsafe { GetForegroundWindow() };
        if fg.0.is_null() || window_pid(fg) == own_pid {
            return false;
        }
        if let Some(target) = tracked_hwnd.filter(|&h| h != 0) {
            let fg_raw = fg.0 as isize;
            return root_hwnd(fg) == target || fg_raw == target;
        }
        true
    }
}

impl InputBackend for Win32InputBackend {
    fn is_vk_down(&self, vk: u16) -> bool {
        #[cfg(windows)]
        {
            win32_impl::is_vk_down(vk)
        }
        #[cfg(not(windows))]
        {
            let _ = vk;
            false
        }
    }

    fn cursor_pos(&self) -> Option<(i32, i32)> {
        #[cfg(windows)]
        {
            win32_impl::cursor_pos()
        }
        #[cfg(not(windows))]
        {
            None
        }
    }

    fn cursor_hits_target(&self, tracked_hwnd: Option<isize>, own_pid: u32) -> bool {
        #[cfg(windows)]
        {
            win32_impl::cursor_hits_target(tracked_hwnd, own_pid)
        }
        #[cfg(not(windows))]
        {
            let _ = (tracked_hwnd, own_pid);
            false
        }
    }

    fn foreground_matches(&self, tracked_hwnd: Option<isize>, own_pid: u32) -> bool {
        #[cfg(windows)]
        {
            win32_impl::foreground_matches(tracked_hwnd, own_pid)
        }
        #[cfg(not(windows))]
        {
            let _ = (tracked_hwnd, own_pid);
            false
        }
    }
}

/// Pure-polling passive observer for in-game clicks, drags, and whitelisted gameplay keys.
pub struct GameInputObserver<B: InputBackend = Win32InputBackend> {
    backend: B,
    own_pid: u32,
    origin: Instant,
    running: bool,
    prev_down: HashMap<u16, bool>,
    active_mouse: HashMap<&'static str, (f64, f64, f64)>,
    active_keys: HashMap<&'static str, f64>,
}

impl Default for GameInputObserver<Win32InputBackend> {
    fn default() -> Self {
        Self::new(Win32InputBackend, std::process::id())
    }
}

impl<B: InputBackend> GameInputObserver<B> {
    /// >=2.5% viewport travel counts as drag instead of click.
    pub const DRAG_THRESHOLD_NORM: f64 = 0.025;

    pub fn new(backend: B, own_pid: u32) -> Self {
        Self {
            backend,
            own_pid,
            origin: Instant::now(),
            running: false,
            prev_down: HashMap::new(),
            active_mouse: HashMap::new(),
            active_keys: HashMap::new(),
        }
    }

    pub fn is_running(&self) -> bool {
        self.running
    }

    pub fn backend(&self) -> &B {
        &self.backend
    }

    pub fn start(&mut self) {
        self.running = true;
        self.active_mouse.clear();
        self.active_keys.clear();
        self.prev_down.clear();
        for &(vk, _) in MOUSE_BUTTONS {
            self.prev_down.insert(vk, self.backend.is_vk_down(vk));
        }
        for &(vk, _) in GAMEPLAY_KEY_VKS {
            self.prev_down.insert(vk, self.backend.is_vk_down(vk));
        }
    }

    pub fn stop(&mut self) {
        self.running = false;
        self.active_mouse.clear();
        self.active_keys.clear();
        self.prev_down.clear();
    }

    fn point_to_norm(
        pos: Option<(i32, i32)>,
        region: Option<(i32, i32, i32, i32)>,
        clamp: bool,
    ) -> Option<(f64, f64)> {
        let (cx, cy) = pos?;
        let (gx, gy, gw, gh) = region?;
        if gw < 32 || gh < 32 {
            return None;
        }
        let rx = f64::from(cx - gx) / f64::from(gw);
        let ry = f64::from(cy - gy) / f64::from(gh);
        if clamp {
            return Some((rx.clamp(0.0, 1.0), ry.clamp(0.0, 1.0)));
        }
        if (0.0..=1.0).contains(&rx) && (0.0..=1.0).contains(&ry) {
            Some((rx, ry))
        } else {
            None
        }
    }

    #[inline]
    fn round4(v: f64) -> f64 {
        (v * 10_000.0).round() / 10_000.0
    }

    /// Poll one step and return newly observed viewport-scoped gameplay input events.
    pub fn poll(
        &mut self,
        region: Option<(i32, i32, i32, i32)>,
        tracked_hwnd: Option<isize>,
        now_override: Option<f64>,
    ) -> Vec<ObservedInputEvent> {
        if !self.running {
            return Vec::new();
        }
        let t_now = now_override.unwrap_or_else(|| self.origin.elapsed().as_secs_f64());
        let cursor_pos = self.backend.cursor_pos();
        let mut events = Vec::new();

        // 1. Mouse buttons inside tracked viewport
        for &(vk, btn) in MOUSE_BUTTONS {
            let down = self.backend.is_vk_down(vk);
            let was_down = self.prev_down.insert(vk, down).unwrap_or(false);

            if down && !was_down {
                if let Some((rx, ry)) = Self::point_to_norm(cursor_pos, region, false) {
                    if self.backend.cursor_hits_target(tracked_hwnd, self.own_pid) {
                        self.active_mouse.insert(btn, (t_now, rx, ry));
                        events.push(ObservedInputEvent {
                            input_type: "mouse_down".to_string(),
                            timestamp: t_now,
                            button: Some(btn.to_string()),
                            key: None,
                            rx: Some(Self::round4(rx)),
                            ry: Some(Self::round4(ry)),
                            end_rx: None,
                            end_ry: None,
                            hold_ms: None,
                            drag_dist: None,
                        });
                    }
                }
            } else if !down && was_down {
                if let Some((down_ts, srx, sry)) = self.active_mouse.remove(btn) {
                    let hold_ms = ((t_now - down_ts) * 1000.0).round().max(0.0) as u64;
                    let (erx, ery) = Self::point_to_norm(cursor_pos, region, true)
                        .unwrap_or((srx, sry));
                    let dist = ((erx - srx).powi(2) + (ery - sry).powi(2)).sqrt();
                    let is_drag = dist >= Self::DRAG_THRESHOLD_NORM;
                    events.push(ObservedInputEvent {
                        input_type: if is_drag {
                            "mouse_drag".to_string()
                        } else {
                            "mouse_click".to_string()
                        },
                        timestamp: t_now,
                        button: Some(btn.to_string()),
                        key: None,
                        rx: Some(Self::round4(srx)),
                        ry: Some(Self::round4(sry)),
                        end_rx: Some(Self::round4(erx)),
                        end_ry: Some(Self::round4(ery)),
                        hold_ms: Some(hold_ms),
                        drag_dist: Some(Self::round4(dist)),
                    });
                }
            }
        }

        // 2. Whitelisted gameplay keys only when tracked game window is foreground
        let mut fg_ok: Option<bool> = None;
        let mut cursor_in_region: Option<bool> = None;

        for &(vk, key_name) in GAMEPLAY_KEY_VKS {
            let down = self.backend.is_vk_down(vk);
            let was_down = self.prev_down.insert(vk, down).unwrap_or(false);

            if down && !was_down {
                if region.is_some() {
                    let fg = *fg_ok.get_or_insert_with(|| {
                        self.backend.foreground_matches(tracked_hwnd, self.own_pid)
                    });
                    let allow = if !fg {
                        false
                    } else if tracked_hwnd.unwrap_or(0) == 0 {
                        *cursor_in_region.get_or_insert_with(|| {
                            Self::point_to_norm(cursor_pos, region, false).is_some()
                        })
                    } else {
                        true
                    };
                    if allow {
                        self.active_keys.insert(key_name, t_now);
                        events.push(ObservedInputEvent {
                            input_type: "key_down".to_string(),
                            timestamp: t_now,
                            button: None,
                            key: Some(key_name.to_string()),
                            rx: None,
                            ry: None,
                            end_rx: None,
                            end_ry: None,
                            hold_ms: None,
                            drag_dist: None,
                        });
                    }
                }
            } else if !down && was_down {
                if let Some(down_ts) = self.active_keys.remove(key_name) {
                    let hold_ms = ((t_now - down_ts) * 1000.0).round().max(0.0) as u64;
                    events.push(ObservedInputEvent {
                        input_type: "key_press".to_string(),
                        timestamp: t_now,
                        button: None,
                        key: Some(key_name.to_string()),
                        rx: None,
                        ry: None,
                        end_rx: None,
                        end_ry: None,
                        hold_ms: Some(hold_ms),
                        drag_dist: None,
                    });
                }
            }
        }

        events
    }
}
