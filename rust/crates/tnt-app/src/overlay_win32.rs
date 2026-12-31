//! Native Win32 overlay helpers for non-activating topmost mini HUD, virtual desktop geometry,
//! and Explorer directory reveal.

use std::path::Path;

/// Virtual screen bounds `(x, y, width, height)` in physical pixels across all connected monitors.
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct VirtualScreenRect {
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
}

/// Apply Win32 `WS_EX_TOOLWINDOW | WS_EX_TOPMOST` to the floating HUD HWND so it stays
/// above game windows without appearing in Alt+Tab/taskbar, while keeping WebView2 button
/// clicks (`×`, `展开`, `蓝/红`) and dragging 100% responsive on Windows.
pub fn apply_noactivate_hud_styles(hwnd_raw: isize) {
    #[cfg(windows)]
    {
        use windows::Win32::Foundation::HWND;
        use windows::Win32::UI::WindowsAndMessaging::{
            GetWindowLongPtrW, SetWindowLongPtrW, SetWindowPos, GWL_EXSTYLE, HWND_TOPMOST,
            SWP_FRAMECHANGED, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOSIZE, WS_EX_APPWINDOW,
            WS_EX_TOOLWINDOW, WS_EX_TOPMOST,
        };

        if hwnd_raw == 0 {
            return;
        }
        let hwnd = HWND(hwnd_raw as *mut std::ffi::c_void);
        unsafe {
            let ex = GetWindowLongPtrW(hwnd, GWL_EXSTYLE);
            let next = (ex & !(WS_EX_APPWINDOW.0 as isize))
                | (WS_EX_TOOLWINDOW.0 as isize)
                | (WS_EX_TOPMOST.0 as isize);
            let _ = SetWindowLongPtrW(hwnd, GWL_EXSTYLE, next);
            let _ = SetWindowPos(
                hwnd,
                HWND_TOPMOST,
                0,
                0,
                0,
                0,
                SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_FRAMECHANGED,
            );
        }
    }
    #[cfg(not(windows))]
    {
        let _ = hwnd_raw;
    }
}

/// Apply Win32 `WS_EX_TOOLWINDOW | WS_EX_TOPMOST` to the fullscreen region picker overlay.
pub fn apply_picker_window_styles(hwnd_raw: isize) {
    #[cfg(windows)]
    {
        use windows::Win32::Foundation::HWND;
        use windows::Win32::UI::WindowsAndMessaging::{
            GetWindowLongPtrW, SetWindowLongPtrW, SetWindowPos, GWL_EXSTYLE, HWND_TOPMOST,
            SWP_FRAMECHANGED, SWP_NOMOVE, SWP_NOSIZE, WS_EX_APPWINDOW, WS_EX_TOOLWINDOW,
            WS_EX_TOPMOST,
        };

        if hwnd_raw == 0 {
            return;
        }
        let hwnd = HWND(hwnd_raw as *mut std::ffi::c_void);
        unsafe {
            let ex = GetWindowLongPtrW(hwnd, GWL_EXSTYLE);
            let next = (ex & !(WS_EX_APPWINDOW.0 as isize))
                | (WS_EX_TOOLWINDOW.0 as isize)
                | (WS_EX_TOPMOST.0 as isize);
            let _ = SetWindowLongPtrW(hwnd, GWL_EXSTYLE, next);
            let _ = SetWindowPos(
                hwnd,
                HWND_TOPMOST,
                0,
                0,
                0,
                0,
                SWP_NOMOVE | SWP_NOSIZE | SWP_FRAMECHANGED,
            );
        }
    }
    #[cfg(not(windows))]
    {
        let _ = hwnd_raw;
    }
}

/// Query full virtual desktop geometry `(x, y, width, height)` in physical pixels.
pub fn virtual_screen_rect() -> VirtualScreenRect {
    #[cfg(windows)]
    {
        use windows::Win32::UI::WindowsAndMessaging::{
            GetSystemMetrics, SM_CXVIRTUALSCREEN, SM_CYVIRTUALSCREEN, SM_XVIRTUALSCREEN,
            SM_YVIRTUALSCREEN,
        };
        unsafe {
            let x = GetSystemMetrics(SM_XVIRTUALSCREEN);
            let y = GetSystemMetrics(SM_YVIRTUALSCREEN);
            let w = GetSystemMetrics(SM_CXVIRTUALSCREEN).max(640);
            let h = GetSystemMetrics(SM_CYVIRTUALSCREEN).max(480);
            VirtualScreenRect {
                x,
                y,
                width: w,
                height: h,
            }
        }
    }
    #[cfg(not(windows))]
    {
        VirtualScreenRect {
            x: 0,
            y: 0,
            width: 1920,
            height: 1080,
        }
    }
}

/// Apply native Windows 11 rounded corners (`DWMWCP_ROUND`) and subtle DWM frame shadow
/// to the frameless main window (safely ignored on Windows 10 where the attribute is absent).
pub fn apply_fluent_main_window_styles(hwnd_raw: isize) {
    #[cfg(windows)]
    {
        use windows::Win32::Foundation::HWND;
        use windows::Win32::Graphics::Dwm::{
            DwmSetWindowAttribute, DWMWA_WINDOW_CORNER_PREFERENCE, DWMWCP_ROUND,
        };

        if hwnd_raw == 0 {
            return;
        }
        let hwnd = HWND(hwnd_raw as *mut std::ffi::c_void);
        let pref = DWMWCP_ROUND;
        unsafe {
            let _ = DwmSetWindowAttribute(
                hwnd,
                DWMWA_WINDOW_CORNER_PREFERENCE,
                &pref as *const _ as *const std::ffi::c_void,
                std::mem::size_of_val(&pref) as u32,
            );
        }
    }
    #[cfg(not(windows))]
    {
        let _ = hwnd_raw;
    }
}

/// Open a local directory in Windows Explorer cleanly.
pub fn open_directory_in_explorer(dir: &Path) -> bool {
    #[cfg(windows)]
    {
        let _ = std::fs::create_dir_all(dir);
        std::process::Command::new("explorer.exe")
            .arg(dir)
            .spawn()
            .is_ok()
    }
    #[cfg(not(windows))]
    {
        let _ = dir;
        false
    }
}
