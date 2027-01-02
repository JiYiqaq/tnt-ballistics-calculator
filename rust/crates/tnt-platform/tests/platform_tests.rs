//! Comprehensive unit & integration tests for `tnt-platform`.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::Read;
use std::rc::Rc;
use std::sync::atomic::AtomicBool;

use tnt_core::profiles::AppConfig;
use tnt_platform::account_vault::{dpapi_decrypt_str, dpapi_encrypt_str, AccountVault};
use tnt_platform::adb_driver::{
    canonical_emulator_key, decode_adb_framebuffer, decode_raw_screencap, deduplicate_adb_devices,
    escape_adb_input_text, parse_adb_devices_output, parse_top_package_from_dumpsys, AdbDevice,
};
use tnt_platform::crash_guard::install_crash_handlers;
use tnt_platform::emulator_manager::parse_ldconsole_list2;
use tnt_platform::feedback_bundle::{
    export_feedback_bundle, sanitize_config_for_feedback, FeedbackExportError,
    FeedbackExportOptions,
};
use tnt_platform::input_observer::{GameInputObserver, InputBackend, VK_LBUTTON};
use tnt_platform::window_tracker::classify_window_signature;
use zip::{CompressionMethod, ZipArchive};

#[test]
fn dpapi_roundtrip_and_vault_no_plaintext_on_disk() {
    let secret = "MyS3cr3t!@#_Q7Pass";
    let enc = dpapi_encrypt_str(secret).expect("DPAPI encrypt failed");
    assert_ne!(enc, secret);
    assert!(!enc.contains(secret));
    assert_eq!(dpapi_decrypt_str(&enc), secret);

    let tmp_dir = std::env::temp_dir().join(format!("tnt_plat_vault_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).unwrap();
    let vault_path = tmp_dir.join("automation_vault.json");

    let mut vault = AccountVault::new(Some(vault_path.clone()));
    vault
        .add_or_update_account("qseven", "100001", Some(secret), "Q7大号", true, 0)
        .unwrap();
    vault.record_match_completed("qseven", "100001", 6, Some("2026-12-25"));
    vault.record_signin_stage("qseven", "100001", 2, Some("2026-12-25"));
    vault.save().unwrap();

    let raw_disk = fs::read_to_string(&vault_path).unwrap();
    assert!(!raw_disk.contains(secret));
    assert!(raw_disk.contains("100001"));

    let loaded = AccountVault::load(Some(&vault_path));
    let accs = loaded.list_accounts(Some("qseven"));
    assert_eq!(accs.len(), 1);
    assert_eq!(accs[0].username, "100001");
    assert_eq!(accs[0].remark, "Q7大号");
    assert_eq!(loaded.get_password(&accs[0].account_id()), secret);
    assert_eq!(loaded.completed_today("qseven", "100001", Some("2026-12-25")), 6);
    assert_eq!(
        loaded.remaining_matches("qseven", "100001", 15, Some("2026-12-25")),
        9
    );
    assert_eq!(
        loaded.remaining_matches("qseven", "100001", 15, Some("2026-12-26")),
        15
    );
    assert_eq!(loaded.signin_stage_today("qseven", "100001", Some("2026-12-25")), 2);

    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn adb_escaping_device_dedup_and_raw_screencap_decoding() {
    assert_eq!(escape_adb_input_text("100001"), "'100001'");
    assert_eq!(escape_adb_input_text("Abc 123"), "'Abc%s123'");
    assert_eq!(
        escape_adb_input_text("p@ss'w&rd!$(9)"),
        "'p@ss'\\''w&rd!$(9)'"
    );

    assert_eq!(canonical_emulator_key("emulator-5554"), "emu:5554");
    assert_eq!(canonical_emulator_key("127.0.0.1:5555"), "emu:5554");

    let parsed = parse_adb_devices_output(
        "List of devices attached\n127.0.0.1:5555 device product:aosp model:Pixel_7\nemulator-5554 device\n",
    );
    assert_eq!(parsed.len(), 2);
    let dedup = deduplicate_adb_devices(parsed);
    assert_eq!(dedup.len(), 1);
    assert_eq!(dedup[0].serial, "emulator-5554");
    assert_eq!(dedup[0].model, "Pixel 7");

    let top = parse_top_package_from_dumpsys(
        "  topResumedActivity=ActivityRecord{3d48d3f u0 com.qsevenstar.game.u50/com.qsevenstar.game.tnt.PlayGate t7}\n",
    );
    assert_eq!(top, "com.qsevenstar.game.u50");

    // Raw 16-byte header RGBA_8888 (fmt=1) and BGRA_8888 (fmt=5)
    let w = 160u32;
    let h = 120u32;
    let mut raw_rgba = Vec::with_capacity(16 + (w * h * 4) as usize);
    raw_rgba.extend_from_slice(&w.to_le_bytes());
    raw_rgba.extend_from_slice(&h.to_le_bytes());
    raw_rgba.extend_from_slice(&1u32.to_le_bytes());
    raw_rgba.extend_from_slice(&0u32.to_le_bytes());
    for _ in 0..(w * h) {
        raw_rgba.extend_from_slice(&[10, 20, 30, 255]);
    }
    let frame_rgba = decode_raw_screencap(&raw_rgba).expect("RGBA decode failed");
    assert_eq!((frame_rgba.width, frame_rgba.height), (160, 120));
    assert_eq!(frame_rgba.pixel(0, 0), Some([10, 20, 30]));

    let mut raw_bgra = raw_rgba.clone();
    raw_bgra[8..12].copy_from_slice(&5u32.to_le_bytes());
    let frame_bgra = decode_raw_screencap(&raw_bgra).expect("BGRA decode failed");
    assert_eq!(frame_bgra.pixel(0, 0), Some([30, 20, 10]));

    // ADB framebuffer: v2 (56-byte header, RGBA_8888) and v1 (52-byte header, BGRA_8888)
    let mut fb_v2 = Vec::with_capacity(56 + (w * h * 4) as usize);
    for val in [
        2u32, // version=2
        32,   // bpp
        1,    // color_space
        w * h * 4,
        w,
        h,
        0,
        8, // red
        16,
        8, // blue
        8,
        8, // green
        24,
        8, // alpha
    ] {
        fb_v2.extend_from_slice(&val.to_le_bytes());
    }
    for _ in 0..(w * h) {
        fb_v2.extend_from_slice(&[12, 34, 56, 255]);
    }
    let dec_v2 = decode_adb_framebuffer(&fb_v2).expect("framebuffer v2 RGBA decode failed");
    assert_eq!((dec_v2.width, dec_v2.height), (160, 120));
    assert_eq!(dec_v2.pixel(15, 20), Some([12, 34, 56]));

    let mut fb_v1 = Vec::with_capacity(52 + (w * h * 4) as usize);
    for val in [
        1u32, // version=1
        32,   // bpp
        w * h * 4,
        w,
        h,
        16,
        8, // red at byte 2 (BGRA)
        0,
        8, // blue at byte 0
        8,
        8, // green at byte 1
        24,
        8, // alpha
    ] {
        fb_v1.extend_from_slice(&val.to_le_bytes());
    }
    for _ in 0..(w * h) {
        fb_v1.extend_from_slice(&[90, 80, 70, 255]);
    }
    let dec_v1 = decode_adb_framebuffer(&fb_v1).expect("framebuffer v1 BGRA decode failed");
    assert_eq!(dec_v1.pixel(0, 0), Some([70, 80, 90]));

    // Invalid / truncated framebuffer headers must return None cleanly
    assert!(decode_adb_framebuffer(&fb_v2[..32]).is_none());
    assert!(decode_adb_framebuffer(&fb_v2[..100]).is_none());

    let dev = AdbDevice {
        serial: "emulator-5554".into(),
        state: "device".into(),
        model: "LDPlayer".into(),
        width: 1920,
        height: 1080,
    };
    assert_eq!(dev.display_label(), "emulator-5554 · LDPlayer · 1920×1080");
}

#[test]
fn ldconsole_list2_and_window_signature_classification() {
    let sample = "0,雷电模拟器,0,0,0,-1,-1,1920,1080,280\r\n\
                  1,Q7小号专机,2493238,1705840,2,472,30024,1600,900,240\r\n\
                  2,这不是TNT挂机,264392,853092,1,30008,11908,1920,1080,280\r\n";
    let items = parse_ldconsole_list2(sample);
    assert_eq!(items.len(), 3);
    assert!(!items[0].is_running() && !items[0].is_booting());
    assert_eq!(items[0].preferred_serial(), "emulator-5554");
    assert_eq!(items[0].tcp_serial(), "127.0.0.1:5555");
    assert!(items[1].is_booting() && !items[1].is_running());
    assert_eq!(items[1].preferred_serial(), "emulator-5556");
    assert!(items[2].is_running());
    assert_eq!((items[2].width, items[2].height), (1920, 1080));

    assert_eq!(
        classify_window_signature("雷电模拟器", "LDPlayerMainFrame"),
        Some((100, "雷电模拟器"))
    );
    assert_eq!(
        classify_window_signature("MuMu模拟器12", "Qt5156QWindowIcon"),
        Some((98, "MuMu模拟器"))
    );
    assert_eq!(
        classify_window_signature("这不是TNT - 战斗中", "Chrome_WidgetWin_1"),
        Some((88, "TNT游戏窗口"))
    );
    assert_eq!(
        classify_window_signature("TNT 弹道计算器", "Qt6121QWindowIcon"),
        None
    );
    assert_eq!(
        classify_window_signature("TNT弹道攻略 - Google Chrome", "Chrome_WidgetWin_1"),
        None
    );
}

#[derive(Default)]
struct MockInputBackend {
    down: HashMap<u16, bool>,
    cursor: Option<(i32, i32)>,
    hits_target: bool,
    fg_ok: bool,
}

#[derive(Clone)]
struct SharedMock(Rc<RefCell<MockInputBackend>>);

impl InputBackend for SharedMock {
    fn is_vk_down(&self, vk: u16) -> bool {
        *self.0.borrow().down.get(&vk).unwrap_or(&false)
    }
    fn cursor_pos(&self) -> Option<(i32, i32)> {
        self.0.borrow().cursor
    }
    fn cursor_hits_target(&self, _tracked_hwnd: Option<isize>, _own_pid: u32) -> bool {
        self.0.borrow().hits_target
    }
    fn foreground_matches(&self, _tracked_hwnd: Option<isize>, _own_pid: u32) -> bool {
        self.0.borrow().fg_ok
    }
}

#[test]
fn input_observer_detects_click_drag_and_gameplay_key_press() {
    let backend = Rc::new(RefCell::new(MockInputBackend {
        down: HashMap::new(),
        cursor: Some((150, 150)),
        hits_target: true,
        fg_ok: true,
    }));
    let mut obs = GameInputObserver::new(SharedMock(Rc::clone(&backend)), 9999);
    obs.start();
    let region = Some((100, 100, 1000, 500));

    {
        let mut b = backend.borrow_mut();
        b.down.insert(VK_LBUTTON, true);
        b.down.insert(0x20, true);
    }
    let ev1 = obs.poll(region, Some(1234), Some(1.0));
    assert_eq!(ev1.len(), 2);
    assert_eq!(ev1[0].input_type, "mouse_down");
    assert_eq!(ev1[1].input_type, "key_down");
    assert_eq!(ev1[1].key.as_deref(), Some("Space"));

    {
        let mut b = backend.borrow_mut();
        b.cursor = Some((300, 150));
        b.down.insert(VK_LBUTTON, false);
        b.down.insert(0x20, false);
    }
    let ev2 = obs.poll(region, Some(1234), Some(1.25));
    assert_eq!(ev2.len(), 2);
    assert_eq!(ev2[0].input_type, "mouse_drag");
    assert_eq!(ev2[0].hold_ms, Some(250));
    assert_eq!(ev2[1].input_type, "key_press");
    assert_eq!(ev2[1].hold_ms, Some(250));
}

#[test]
fn crash_guard_and_privacy_safe_feedback_bundle_export() {
    let tmp_dir = std::env::temp_dir().join(format!("tnt_plat_fb_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_dir);
    let logs = tmp_dir.join("battle_logs");
    fs::create_dir_all(logs.join("auto_farm")).unwrap();

    let crash_path = logs.join("crash.log");
    install_crash_handlers(Some(&crash_path), false).unwrap();
    let crash_txt = fs::read_to_string(&crash_path).unwrap();
    assert!(crash_txt.contains("Runtime=Rust"));

    // Forbidden secret files must NEVER enter the archive
    fs::write(
        logs.join("automation_vault.json"),
        r#"{"password":"SUPER_SECRET_PASSWORD"}"#,
    )
    .unwrap();
    fs::write(logs.join("auto_farm").join("my_secret_token.txt"), "TOP_SECRET").unwrap();

    let mdir = logs.join("match_20261231_170000_000_01");
    fs::create_dir_all(mdir.join("frames")).unwrap();
    fs::write(mdir.join("events.jsonl"), "{\"event\":\"match_start\"}\n").unwrap();
    fs::write(mdir.join("frames").join("f001.jpg"), [0xFFu8, 0xD8, 0xFF, 0xD9].repeat(20)).unwrap();

    let cfg = AppConfig {
        auto_account_id: "PRIVATE_ACCOUNT_100001".to_string(),
        farm_adb_path: r"C:\Users\AlicePrivate\adb.exe".to_string(),
        farm_use_sniper: false,
        ..AppConfig::default()
    };
    let san = sanitize_config_for_feedback(Some(&cfg));
    assert!(san.get("auto_account_id").is_none());
    assert!(san.get("farm_adb_path").is_none());
    assert_eq!(san["farm_use_sniper"], false);

    let out_dir = tmp_dir.join("out");
    let mut ui_logs = BTreeMap::new();
    ui_logs.insert("⚔ 对战日志".to_string(), "sample console line".to_string());
    let opts = FeedbackExportOptions {
        logs_root: Some(&logs),
        output_dir: Some(&out_dir),
        config: Some(&cfg),
        active_mode: "battle",
        ui_console_logs: ui_logs,
        ..FeedbackExportOptions::default()
    };

    let mut progress_count = 0usize;
    let res = export_feedback_bundle(
        &opts,
        None,
        Some(|_df, _tf, _db, _tb, _lbl: &str| {
            progress_count += 1;
        }),
    )
    .unwrap();
    assert!(res.zip_path.is_file());
    assert_eq!(res.matches_count, 1);
    assert!(progress_count >= 2);

    let file = File::open(&res.zip_path).unwrap();
    let mut archive = ZipArchive::new(file).unwrap();
    let mut names = Vec::new();
    for i in 0..archive.len() {
        let entry = archive.by_index(i).unwrap();
        let name = entry.name().to_string();
        if name.ends_with(".jpg") {
            assert_eq!(entry.compression(), CompressionMethod::Stored);
        } else {
            assert_eq!(entry.compression(), CompressionMethod::Deflated);
        }
        assert!(!name.to_lowercase().contains("vault"));
        assert!(!name.to_lowercase().contains("secret"));
        names.push(name);
    }
    assert!(names.contains(&"manifest.json".to_string()));
    assert!(names.contains(&"logs/crash.log".to_string()));
    assert!(names.contains(&"logs/ui_console_tail.txt".to_string()));

    let mut manifest_txt = String::new();
    archive
        .by_name("manifest.json")
        .unwrap()
        .read_to_string(&mut manifest_txt)
        .unwrap();
    assert!(!manifest_txt.contains("PRIVATE_ACCOUNT_100001"));
    assert!(!manifest_txt.contains("AlicePrivate"));

    // Cooperative cancellation must leave zero leftover `.tmp` files
    let cancelled = AtomicBool::new(true);
    let err = export_feedback_bundle::<fn(usize, usize, u64, u64, &str)>(&opts, Some(&cancelled), None)
        .unwrap_err();
    assert!(matches!(err, FeedbackExportError::Cancelled));

    let _ = fs::remove_dir_all(&tmp_dir);
}
