//! One-click privacy-safe diagnostic feedback bundle exporter.
//!
//! Privacy invariants:
//! - NEVER reads or includes `automation_vault.json` or any `*vault*` / `*password*` / `*secret*` /
//!   `*credential*` / `*token*` files.
//! - NEVER includes account usernames, account IDs, passwords, remarks, or raw `C:\Users\<name>` paths.
//!
//! Performance invariants:
//! - Already-compressed media (`.jpg`, `.png`, `.webp`, etc.) use `CompressionMethod::Stored`.
//! - Text/JSON/Log files use `CompressionMethod::Deflated`.
//! - Atomic `.tmp` -> `.zip` write with cooperative cancellation and exact progress reporting.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use chrono::Local;
use serde_json::{json, Value};
use thiserror::Error;
use tnt_core::profiles::{get_rust_user_data_dir, AppConfig};
use tnt_core::version::{APP_DISPLAY_NAME, APP_VERSION, PYTHON_PARITY_BASELINE};
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipWriter};

const FORBIDDEN_NAME_TOKENS: &[&str] = &["vault", "password", "secret", "credential", "token"];
const NO_RECOMPRESS_EXTS: &[&str] = &[
    "jpg", "jpeg", "png", "webp", "gif", "zip", "7z", "gz", "mp4", "avi",
];

#[derive(Debug, Error)]
pub enum FeedbackExportError {
    #[error("用户取消了反馈包导出")]
    Cancelled,
    #[error("读写反馈包失败: {0}")]
    Io(#[from] io::Error),
    #[error("压缩 ZIP 失败: {0}")]
    Zip(#[from] zip::result::ZipError),
    #[error("序列化清单失败: {0}")]
    Json(#[from] serde_json::Error),
}

#[derive(Debug, Clone)]
pub struct FeedbackBundleResult {
    pub zip_path: PathBuf,
    pub size_bytes: u64,
    pub app_version: String,
    pub included_files: Vec<String>,
    pub matches_count: usize,
    pub auto_matches_count: usize,
    pub sessions_count: usize,
    pub farm_images_count: usize,
}

#[derive(Debug, Clone, Default)]
pub struct FeedbackExportOptions<'a> {
    pub logs_root: Option<&'a Path>,
    pub output_dir: Option<&'a Path>,
    pub config: Option<&'a AppConfig>,
    pub active_mode: &'a str,
    pub ui_console_logs: BTreeMap<String, String>,
    pub extra_meta: Option<Value>,
    pub max_matches: Option<usize>,
    pub max_auto_matches: Option<usize>,
    pub max_sessions: Option<usize>,
    pub max_session_screens: Option<usize>,
    pub max_farm_images: Option<usize>,
}

/// Return a strict whitelist of non-PII technical configuration fields (zero accounts/paths).
pub fn sanitize_config_for_feedback(config: Option<&AppConfig>) -> Value {
    let Some(c) = config else {
        return json!({});
    };
    json!({
        "active_profile": c.active_profile,
        "capture_mode": c.capture_mode,
        "wind_mode": c.wind_mode,
        "self_team": c.self_team,
        "angle_min": c.angle_min,
        "angle_max": c.angle_max,
        "record_matches": c.record_matches,
        "farm_use_sniper": c.farm_use_sniper,
        "farm_afk_turn_action": c.farm_afk_turn_action,
        "farm_self_buff_taps": c.farm_self_buff_taps,
        "farm_self_move_ms": c.farm_self_move_ms,
        "farm_self_fire_hold_ms": c.farm_self_fire_hold_ms,
        "farm_max_matches": c.farm_max_matches,
        "auto_server_id": c.auto_server_id,
        "auto_daily_signin": c.auto_daily_signin,
        "auto_verify_loadout": c.auto_verify_loadout,
        "auto_respect_quota": c.auto_respect_quota,
        "auto_post_action": c.auto_post_action,
        "pvp_tactic": c.pvp_tactic,
        "pvp_allow_slope_walk": c.pvp_allow_slope_walk,
        "pvp_allow_flight_escape": c.pvp_allow_flight_escape,
        "pvp_use_props": c.pvp_use_props,
        "pvp_use_ult": c.pvp_use_ult,
        "pvp_ult_pierces_terrain": c.pvp_ult_pierces_terrain,
        "pvp_max_matches": c.pvp_max_matches,
    })
}

fn is_forbidden_path(p: &Path) -> bool {
    let low = p
        .file_name()
        .map(|n| n.to_string_lossy().to_lowercase())
        .unwrap_or_default();
    FORBIDDEN_NAME_TOKENS.iter().any(|tok| low.contains(tok))
}

fn compression_for_name(arcname: &str) -> CompressionMethod {
    let ext = Path::new(arcname)
        .extension()
        .map(|e| e.to_string_lossy().to_lowercase())
        .unwrap_or_default();
    if NO_RECOMPRESS_EXTS.contains(&ext.as_str()) {
        CompressionMethod::Stored
    } else {
        CompressionMethod::Deflated
    }
}

fn slice_latest(mut items: Vec<PathBuf>, limit: Option<usize>) -> Vec<PathBuf> {
    match limit {
        None => items,
        Some(0) => Vec::new(),
        Some(n) if items.len() > n => items.split_off(items.len() - n),
        Some(_) => items,
    }
}

fn collect_files_recursive(root: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(root) else {
        return;
    };
    let mut children: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    children.sort();
    for p in children {
        if p.is_dir() {
            collect_files_recursive(&p, out);
        } else if p.is_file() {
            out.push(p);
        }
    }
}

/// Resolve user Desktop directory (fallback to isolated Rust user data dir).
pub fn default_feedback_output_dir() -> PathBuf {
    if let Ok(profile) = std::env::var("USERPROFILE") {
        let desk = PathBuf::from(profile).join("Desktop");
        if desk.is_dir() {
            return desk;
        }
    }
    get_rust_user_data_dir()
}

/// Create a privacy-safe `.zip` diagnostic bundle atomically.
pub fn export_feedback_bundle<P>(
    opts: &FeedbackExportOptions<'_>,
    cancel_flag: Option<&AtomicBool>,
    mut progress_cb: Option<P>,
) -> Result<FeedbackBundleResult, FeedbackExportError>
where
    P: FnMut(usize, usize, u64, u64, &str),
{
    let check_cancel = || -> Result<(), FeedbackExportError> {
        if cancel_flag.is_some_and(|c| c.load(Ordering::Relaxed)) {
            Err(FeedbackExportError::Cancelled)
        } else {
            Ok(())
        }
    };

    let base_logs = opts
        .logs_root
        .map(Path::to_path_buf)
        .unwrap_or_else(|| get_rust_user_data_dir().join("battle_logs"));
    let out_dir = opts
        .output_dir
        .map(Path::to_path_buf)
        .unwrap_or_else(default_feedback_output_dir);
    fs::create_dir_all(&out_dir)?;

    let ts_tag = Local::now().format("%Y%m%d_%H%M%S").to_string();
    let zip_path = out_dir.join(format!("TNT问题反馈_rust_v{APP_VERSION}_{ts_tag}.zip"));
    let tmp_zip_path = out_dir.join(format!(".TNT_feedback_{ts_tag}.tmp"));

    let mut disk_entries: Vec<(PathBuf, String, u64, CompressionMethod)> = Vec::new();
    let mut included_matches: Vec<String> = Vec::new();
    let mut included_auto_matches: Vec<String> = Vec::new();
    let mut included_sessions: Vec<String> = Vec::new();
    let mut farm_img_cnt = 0usize;

    let mut plan_file = |src: PathBuf, arcname: String| -> bool {
        if !src.is_file() || is_forbidden_path(&src) {
            return false;
        }
        let Ok(meta) = fs::metadata(&src) else {
            return false;
        };
        let comp = compression_for_name(&arcname);
        disk_entries.push((src, arcname, meta.len(), comp));
        true
    };

    check_cancel()?;
    // Include non-sensitive tactical memory (map indestructible zones & weapon crater profile)
    let root_mem = get_rust_user_data_dir().join("battle_memory.json");
    if !plan_file(root_mem, "logs/battle_memory.json".to_string()) {
        plan_file(
            base_logs.join("battle_memory.json"),
            "logs/battle_memory.json".to_string(),
        );
    }
    if base_logs.is_dir() {
        plan_file(base_logs.join("crash.log"), "logs/crash.log".to_string());
        plan_file(base_logs.join("index.jsonl"), "logs/index.jsonl".to_string());
        plan_file(
            base_logs.join("sessions").join("index.jsonl"),
            "logs/sessions_index.jsonl".to_string(),
        );
        plan_file(
            base_logs.join("auto_matches").join("index.jsonl"),
            "logs/auto_matches_index.jsonl".to_string(),
        );
        plan_file(
            base_logs.join("auto_farm").join("auto_farm.log"),
            "logs/auto_farm.log".to_string(),
        );
        plan_file(
            base_logs.join("auto_farm").join("prebattle_events.jsonl"),
            "logs/prebattle_events.jsonl".to_string(),
        );

        // Assist matches
        if let Ok(entries) = fs::read_dir(&base_logs) {
            let mut match_dirs: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    p.is_dir()
                        && p.file_name()
                            .and_then(|n| n.to_str())
                            .is_some_and(|n| n.starts_with("match_"))
                })
                .collect();
            match_dirs.sort();
            for mdir in slice_latest(match_dirs, opts.max_matches) {
                check_cancel()?;
                let mname = mdir.file_name().unwrap().to_string_lossy().into_owned();
                included_matches.push(mname.clone());
                let mut files = Vec::new();
                collect_files_recursive(&mdir, &mut files);
                for f in files {
                    if !is_forbidden_path(&f) {
                        if let Ok(rel) = f.strip_prefix(&mdir) {
                            let rel_s = rel.to_string_lossy().replace('\\', "/");
                            plan_file(f, format!("matches/{mname}/{rel_s}"));
                        }
                    }
                }
            }
        }

        // Auto matches
        let am_root = base_logs.join("auto_matches");
        if am_root.is_dir() {
            if let Ok(entries) = fs::read_dir(&am_root) {
                let mut am_dirs: Vec<PathBuf> = entries
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| {
                        p.is_dir()
                            && p.file_name()
                                .and_then(|n| n.to_str())
                                .is_some_and(|n| n.starts_with("auto_match_"))
                    })
                    .collect();
                am_dirs.sort();
                for adir in slice_latest(am_dirs, opts.max_auto_matches) {
                    check_cancel()?;
                    let aname = adir.file_name().unwrap().to_string_lossy().into_owned();
                    included_auto_matches.push(aname.clone());
                    let mut files = Vec::new();
                    collect_files_recursive(&adir, &mut files);
                    for f in files {
                        if !is_forbidden_path(&f) {
                            if let Ok(rel) = f.strip_prefix(&adir) {
                                let rel_s = rel.to_string_lossy().replace('\\', "/");
                                plan_file(f, format!("auto_matches/{aname}/{rel_s}"));
                            }
                        }
                    }
                }
            }
        }

        // Sessions
        let sessions_dir = base_logs.join("sessions");
        if sessions_dir.is_dir() {
            if let Ok(entries) = fs::read_dir(&sessions_dir) {
                let mut sess_dirs: Vec<PathBuf> = entries
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| {
                        p.is_dir()
                            && p.file_name()
                                .and_then(|n| n.to_str())
                                .is_some_and(|n| n.starts_with("session_"))
                    })
                    .collect();
                sess_dirs.sort();
                for sdir in slice_latest(sess_dirs, opts.max_sessions) {
                    check_cancel()?;
                    let sname = sdir.file_name().unwrap().to_string_lossy().into_owned();
                    included_sessions.push(sname.clone());
                    if let Ok(s_entries) = fs::read_dir(&sdir) {
                        let mut s_files: Vec<PathBuf> = s_entries
                            .flatten()
                            .map(|e| e.path())
                            .filter(|p| p.is_file())
                            .collect();
                        s_files.sort();
                        for f in s_files {
                            if !is_forbidden_path(&f) {
                                let fname = f.file_name().unwrap().to_string_lossy().into_owned();
                                plan_file(f, format!("sessions/{sname}/{fname}"));
                            }
                        }
                    }
                    let sc_dir = sdir.join("screens");
                    if sc_dir.is_dir() {
                        if let Ok(sc_entries) = fs::read_dir(&sc_dir) {
                            let mut jpgs: Vec<PathBuf> = sc_entries
                                .flatten()
                                .map(|e| e.path())
                                .filter(|p| {
                                    p.is_file()
                                        && p.extension()
                                            .and_then(|e| e.to_str())
                                            .is_some_and(|e| e.eq_ignore_ascii_case("jpg"))
                                })
                                .collect();
                            jpgs.sort();
                            for jpg in slice_latest(jpgs, opts.max_session_screens) {
                                let fname = jpg.file_name().unwrap().to_string_lossy().into_owned();
                                plan_file(jpg, format!("sessions/{sname}/screens/{fname}"));
                            }
                        }
                    }
                }
            }
        }

        // Auto-farm diagnostic screenshots
        let af_dir = base_logs.join("auto_farm");
        if af_dir.is_dir() {
            if let Ok(af_entries) = fs::read_dir(&af_dir) {
                let mut jpgs: Vec<PathBuf> = af_entries
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| {
                        p.is_file()
                            && p.extension()
                                .and_then(|e| e.to_str())
                                .is_some_and(|e| e.eq_ignore_ascii_case("jpg"))
                    })
                    .collect();
                jpgs.sort();
                for jpg in slice_latest(jpgs, opts.max_farm_images) {
                    let fname = jpg.file_name().unwrap().to_string_lossy().into_owned();
                    if plan_file(jpg, format!("auto_farm_screens/{fname}")) {
                        farm_img_cnt += 1;
                    }
                }
            }
        }
    }

    let mut virtual_entries: Vec<(String, Vec<u8>, CompressionMethod)> = Vec::new();
    if !opts.ui_console_logs.is_empty() {
        let mut blocks = Vec::new();
        for (tab_name, text) in &opts.ui_console_logs {
            let cleaned = text.trim();
            if !cleaned.is_empty() {
                blocks.push(format!("===== {tab_name} =====\n{cleaned}\n"));
            }
        }
        if !blocks.is_empty() {
            virtual_entries.push((
                "logs/ui_console_tail.txt".to_string(),
                blocks.join("\n").into_bytes(),
                CompressionMethod::Deflated,
            ));
        }
    }

    let mut manifest = json!({
        "app_name": APP_DISPLAY_NAME,
        "app_version": APP_VERSION,
        "python_parity_baseline": PYTHON_PARITY_BASELINE,
        "runtime": "rust",
        "exported_at": Local::now().format("%Y-%m-%dT%H:%M:%S").to_string(),
        "os": std::env::consts::OS,
        "arch": std::env::consts::ARCH,
        "active_mode": if opts.active_mode.is_empty() { "assist" } else { opts.active_mode },
        "sanitized_config": sanitize_config_for_feedback(opts.config),
        "matches_included": included_matches,
        "auto_matches_included": included_auto_matches,
        "sessions_included": included_sessions,
        "auto_farm_images_included": farm_img_cnt,
        "included_file_count": disk_entries.len() + virtual_entries.len() + 1,
    });
    if let Some(extra) = &opts.extra_meta {
        if let Some(obj) = manifest.as_object_mut() {
            obj.insert("runtime_summary".to_string(), extra.clone());
        }
    }
    let manifest_bytes = serde_json::to_vec_pretty(&manifest)?;
    virtual_entries.push((
        "manifest.json".to_string(),
        manifest_bytes,
        CompressionMethod::Deflated,
    ));

    let total_files = disk_entries.len() + virtual_entries.len();
    let total_bytes: u64 = disk_entries.iter().map(|e| e.2).sum::<u64>()
        + virtual_entries.iter().map(|e| e.1.len() as u64).sum::<u64>();

    let mut last_cb = Instant::now() - std::time::Duration::from_secs(1);
    let mut emit = |done_f: usize, done_b: u64, label: &str, force: bool| {
        if let Some(cb) = progress_cb.as_mut() {
            if force || total_files <= 120 || last_cb.elapsed().as_millis() >= 50 {
                last_cb = Instant::now();
                cb(done_f, total_files, done_b, total_bytes, label);
            }
        }
    };

    check_cancel()?;
    emit(0, 0, "开始打包...", true);

    let mut included = Vec::with_capacity(total_files);
    let mut done_files = 0usize;
    let mut done_bytes = 0u64;

    let write_res: Result<(), FeedbackExportError> = (|| {
        let f = File::create(&tmp_zip_path)?;
        let mut zw = ZipWriter::new(f);

        for (src, arcname, sz, comp) in &disk_entries {
            check_cancel()?;
            let file_opts = SimpleFileOptions::default()
                .compression_method(*comp)
                .large_file(*sz >= 0xFFFF_FFFF);
            if let Ok(mut src_file) = File::open(src) {
                zw.start_file(arcname, file_opts)?;
                io::copy(&mut src_file, &mut zw)?;
                included.push(arcname.clone());
            }
            done_files += 1;
            done_bytes += *sz;
            emit(done_files, done_bytes, arcname, false);
        }

        for (arcname, raw_bytes, comp) in &virtual_entries {
            check_cancel()?;
            let file_opts = SimpleFileOptions::default().compression_method(*comp);
            zw.start_file(arcname, file_opts)?;
            zw.write_all(raw_bytes)?;
            included.push(arcname.clone());
            done_files += 1;
            done_bytes += raw_bytes.len() as u64;
            emit(done_files, done_bytes, arcname, false);
        }

        zw.finish()?;
        check_cancel()?;
        fs::rename(&tmp_zip_path, &zip_path)?;
        Ok(())
    })();

    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_zip_path);
        return Err(err);
    }

    emit(total_files, total_bytes, "打包完成", true);
    let size_bytes = fs::metadata(&zip_path).map(|m| m.len()).unwrap_or(0);

    Ok(FeedbackBundleResult {
        zip_path,
        size_bytes,
        app_version: APP_VERSION.to_string(),
        included_files: included,
        matches_count: included_matches.len(),
        auto_matches_count: included_auto_matches.len(),
        sessions_count: included_sessions.len(),
        farm_images_count: farm_img_cnt,
    })
}

/// Open Windows File Explorer highlighting the generated feedback `.zip`.
pub fn reveal_file_in_explorer(path: &Path) -> bool {
    #[cfg(windows)]
    {
        if let Ok(abs) = fs::canonicalize(path) {
            let clean = abs.to_string_lossy();
            let clean = clean.strip_prefix(r"\\?\").unwrap_or(&clean);
            return Command::new("explorer.exe")
                .arg(format!("/select,{clean}"))
                .spawn()
                .is_ok();
        }
        false
    }
    #[cfg(not(windows))]
    {
        let _ = path;
        false
    }
}
