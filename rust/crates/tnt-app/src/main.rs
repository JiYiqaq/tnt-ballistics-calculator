//! Pure-Rust Tauri v2 entry point for TNT Ballistics Calculator (`TNT 弹道计算器`).

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod commands;
mod live_worker;
mod overlay_win32;
mod state;

use tauri::{Emitter, Manager, WindowEvent};
use tauri_plugin_global_shortcut::{Code, GlobalShortcutExt, Shortcut, ShortcutState};
use tnt_platform::crash_guard::install_crash_handlers;

use crate::commands::dispatch_global_hotkey;
use crate::state::AppState;

fn main() {
    // Install panic hook & version-stamped crash.log inside isolated Rust data directory FIRST.
    let _ = install_crash_handlers(None, true);

    let app_state = AppState::load_default();
    let init_always_on_top = app_state.config.lock().unwrap().always_on_top;

    let f2 = Shortcut::new(None, Code::F2);
    let f3 = Shortcut::new(None, Code::F3);
    let f4 = Shortcut::new(None, Code::F4);
    let f6 = Shortcut::new(None, Code::F6);

    tauri::Builder::default()
        .manage(app_state)
        .plugin(
            tauri_plugin_global_shortcut::Builder::new()
                .with_handler(move |app, shortcut, event| {
                    if event.state() != ShortcutState::Pressed {
                        return;
                    }
                    if shortcut == &f2 {
                        dispatch_global_hotkey(app, "F2");
                    } else if shortcut == &f3 {
                        dispatch_global_hotkey(app, "F3");
                    } else if shortcut == &f4 {
                        dispatch_global_hotkey(app, "F4");
                    } else if shortcut == &f6 {
                        dispatch_global_hotkey(app, "F6");
                    }
                })
                .build(),
        )
        .setup(move |app| {
            if let Some(main_win) = app.get_webview_window("main") {
                let _ = main_win.set_always_on_top(init_always_on_top);
                #[cfg(windows)]
                if let Ok(h) = main_win.hwnd() {
                    overlay_win32::apply_fluent_main_window_styles(h.0 as isize);
                }
            }
            let gs = app.global_shortcut();
            for sc in [f2, f3, f4, f6] {
                let _ = gs.register(sc);
            }
            // Pre-warm both ONNX segmentation engines in a background thread so the main UI
            // window and `get_bootstrap_state` become interactive immediately (<10ms).
            let app_onnx = app.handle().clone();
            let _ = std::thread::Builder::new()
                .name("tnt-onnx-warmup".to_string())
                .spawn(move || {
                    let dto = commands::probe_onnx_status_blocking();
                    {
                        let st = app_onnx.state::<AppState>();
                        *st.onnx_status.lock().unwrap() = dto.clone();
                    }
                    let _ = app_onnx.emit("onnx-status", &dto);
                });
            Ok(())
        })
        .on_window_event(|window, event| {
            if window.label() == "main" {
                if let WindowEvent::CloseRequested { .. } = event {
                    let app = window.app_handle();
                    app.state::<AppState>().shutdown_all();
                    if let Some(hud) = app.get_webview_window("live-hud") {
                        let _ = hud.close();
                    }
                    if let Some(picker) = app.get_webview_window("region-picker") {
                        let _ = picker.close();
                    }
                }
            } else if window.label() == "live-hud" {
                if let WindowEvent::CloseRequested { api, .. } = event {
                    api.prevent_close();
                    let _ = window.hide();
                    let _ = window.app_handle().emit("hud-visibility", false);
                }
            }
        })
        .invoke_handler(tauri::generate_handler![
            commands::get_bootstrap_state,
            commands::save_app_config,
            commands::set_active_tab,
            commands::get_onnx_status,
            commands::open_data_dir,
            commands::compute_manual_ballistics,
            commands::evaluate_active_reference_table,
            commands::run_calibration,
            commands::upsert_profile,
            commands::delete_profile,
            commands::toggle_live_assist,
            commands::get_live_snapshot,
            commands::set_live_team,
            commands::cycle_live_enemy,
            commands::discover_game_windows,
            commands::toggle_mini_hud,
            commands::show_main_window,
            commands::main_win_minimize,
            commands::main_win_toggle_maximize,
            commands::main_win_close,
            commands::save_hud_position,
            commands::open_region_picker,
            commands::get_picker_capture,
            commands::commit_game_region,
            commands::cancel_region_picker,
            commands::list_emulator_instances,
            commands::list_adb_devices,
            commands::scan_emulator_packages,
            commands::start_battle_ai,
            commands::stop_battle_ai,
            commands::get_battle_ai_status,
            commands::clear_battle_ai_logs,
            commands::start_afk_orchestrator,
            commands::stop_afk_orchestrator,
            commands::get_afk_status,
            commands::clear_afk_logs,
            commands::start_city_utility,
            commands::stop_city_utility,
            commands::get_city_utility_status,
            commands::clear_city_utility_logs,
            commands::list_servers,
            commands::upsert_server,
            commands::delete_server,
            commands::import_server_equip_template,
            commands::list_accounts,
            commands::upsert_account,
            commands::delete_account,
            commands::reset_account_today,
            commands::export_feedback_zip,
        ])
        .run(tauri::generate_context!())
        .expect("error while running TNT Ballistics Calculator (Pure Rust)");
}
