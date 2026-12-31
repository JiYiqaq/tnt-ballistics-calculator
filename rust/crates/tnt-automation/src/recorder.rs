//! Disk-budgeted battle & session recorder (pure-Rust JPEG/PNG encoding, zero Qt).
//!
//! Strictly writes under Rust's isolated `battle_logs/` directory and enforces:
//! - Unified 100-match rolling retention across Assist (`match_*`) & Auto (`auto_matches/auto_match_*`)
//! - Global 1.0 GB hard disk-budget circuit breaker (`enforce_logs_disk_budget`)
//! - 720p JPEG quality-80 viewport archiving (`save_full_screen_jpg`)
//! - Bounded append-only `.jsonl` indices (`trim_log_file_if_needed`)

use std::collections::{BTreeMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use chrono::{Duration as ChronoDuration, Local, NaiveDateTime};
use image::codecs::jpeg::JpegEncoder;
use image::imageops::FilterType;
use image::{ImageBuffer, Rgb};
use serde_json::{json, Map, Value};
use tnt_core::version::APP_VERSION;
use tnt_platform::frame::RgbFrame;
use tnt_vision::{FrameDetection, RgbF32};

pub const RECORDER_SCHEMA_VERSION: &str = "2.1";
pub const AUTO_MATCH_SCHEMA_VERSION: &str = "1.0";

pub const DEFAULT_UNIFIED_MAX_MATCHES: usize = 100;
pub const DEFAULT_MAX_FRAMES_PER_AUTO_MATCH: usize = 120;
pub const DEFAULT_MAX_TOTAL_LOG_MB: f64 = 1024.0;
pub const ARCHIVE_SCREEN_MAX_WIDTH: u32 = 1280;
pub const ARCHIVE_SCREEN_MAX_HEIGHT: u32 = 720;
pub const ARCHIVE_SCREEN_JPG_QUALITY: u8 = 80;

const MAX_EVENTS_PER_AUTO_MATCH: usize = 2000;
const MAX_PREBATTLE_IMAGES: usize = 100;

fn wall_iso_ms() -> String {
    Local::now().format("%Y-%m-%dT%H:%M:%S%.3f").to_string()
}

fn wall_iso_sec() -> String {
    Local::now().format("%Y-%m-%dT%H:%M:%S").to_string()
}

fn sanitize_tag(tag: &str, max_len: usize, fallback: &str) -> String {
    let s: String = tag
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .take(max_len)
        .collect();
    if s.is_empty() {
        fallback.to_string()
    } else {
        s
    }
}

/// Save RGB888 viewport frame as a crisp JPEG (downscaled to `<= max_width × max_height` keeping aspect ratio).
pub fn save_full_screen_jpg(
    out_path: &Path,
    frame: &RgbFrame,
    quality: u8,
    max_width: Option<u32>,
    max_height: Option<u32>,
) -> bool {
    if frame.width < 30 || frame.height < 20 {
        return false;
    }
    let expected = (frame.width as usize) * (frame.height as usize) * 3;
    if frame.data.len() < expected {
        return false;
    }
    let Some(img) = ImageBuffer::<Rgb<u8>, _>::from_raw(
        frame.width,
        frame.height,
        frame.data[..expected].to_vec(),
    ) else {
        return false;
    };

    let mw = max_width.filter(|&v| v > 0);
    let mh = max_height.filter(|&v| v > 0);
    let final_img = if mw.is_some_and(|w| frame.width > w) || mh.is_some_and(|h| frame.height > h) {
        let tw = mw.unwrap_or(frame.width) as f64;
        let th = mh.unwrap_or(frame.height) as f64;
        let scale = (tw / frame.width as f64).min(th / frame.height as f64);
        let nw = ((frame.width as f64 * scale).round() as u32).max(1);
        let nh = ((frame.height as f64 * scale).round() as u32).max(1);
        image::imageops::resize(&img, nw, nh, FilterType::Triangle)
    } else {
        img
    };

    if let Some(parent) = out_path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let Ok(file) = fs::File::create(out_path) else {
        return false;
    };
    let mut writer = BufWriter::new(file);
    let mut enc = JpegEncoder::new_with_quality(&mut writer, quality.clamp(50, 100));
    enc.encode(
        final_img.as_raw(),
        final_img.width(),
        final_img.height(),
        image::ExtendedColorType::Rgb8,
    )
    .is_ok()
}

/// Save lossless 1:1 RGB888 composite PNG of raw (un-annotated) ROIs and return exact slice rects.
pub fn pack_raw_rois_png(
    out_path: &Path,
    mm_rgb: &RgbF32,
    wind_rgb: &RgbF32,
    pass_rgb: Option<&RgbF32>,
) -> Option<Value> {
    let (mh, mw) = (mm_rgb.height, mm_rgb.width);
    let (wh, ww) = (wind_rgb.height, wind_rgb.width);
    if mh == 0 || mw == 0 || wh == 0 || ww == 0 {
        return None;
    }
    let (ph, pw) = pass_rgb.map_or((0, 0), |p| (p.height, p.width));
    let right_w = ww.max(pw);
    let right_h = wh + if ph > 0 && pw > 0 { ph + 2 } else { 0 };
    let cw = mw + 2 + right_w;
    let ch = mh.max(right_h);

    let mut buf = vec![0u8; ch * cw * 3];
    let blit = |dst: &mut [u8], src: &RgbF32, ox: usize, oy: usize| {
        for y in 0..src.height {
            for x in 0..src.width {
                let sp = (y * src.width + x) * 3;
                let (r, g, b) = (src.data[sp], src.data[sp + 1], src.data[sp + 2]);
                let p = ((oy + y) * cw + (ox + x)) * 3;
                dst[p] = (r * 255.0).round().clamp(0.0, 255.0) as u8;
                dst[p + 1] = (g * 255.0).round().clamp(0.0, 255.0) as u8;
                dst[p + 2] = (b * 255.0).round().clamp(0.0, 255.0) as u8;
            }
        }
    };
    blit(&mut buf, mm_rgb, 0, 0);
    blit(&mut buf, wind_rgb, mw + 2, 0);
    let pass_rect = if let Some(pr) = pass_rgb.filter(|p| p.height > 0 && p.width > 0) {
        let px0 = mw + 2;
        let py0 = wh + 2;
        blit(&mut buf, pr, px0, py0);
        Some(json!([px0, py0, pw, ph]))
    } else {
        None
    };

    if let Some(parent) = out_path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let img = ImageBuffer::<Rgb<u8>, _>::from_raw(cw as u32, ch as u32, buf)?;
    img.save(out_path).ok()?;
    Some(json!({
        "mm": [0, 0, mw, mh],
        "wind": [mw + 2, 0, ww, wh],
        "pass": pass_rect,
    }))
}

fn extract_match_ts_key(dir_name: &str) -> &str {
    for pref in ["auto_match_", "match_"] {
        if let Some(rest) = dir_name.strip_prefix(pref) {
            return rest;
        }
    }
    dir_name
}

fn extract_auto_farm_img_ts(file_name: &str) -> Option<&str> {
    let stem = file_name.strip_prefix("prebattle_").unwrap_or(file_name);
    if stem.len() >= 15
        && stem.as_bytes()[..8].iter().all(u8::is_ascii_digit)
        && stem.as_bytes()[8] == b'_'
        && stem.as_bytes()[9..15].iter().all(u8::is_ascii_digit)
    {
        Some(&stem[..15])
    } else {
        None
    }
}

/// Keep append-only `.jsonl` / `.log` files strictly bounded on clean newline boundaries.
pub fn trim_log_file_if_needed(path: &Path, max_bytes: u64, keep_bytes: usize) {
    let Ok(meta) = fs::metadata(path) else {
        return;
    };
    if meta.len() <= max_bytes {
        return;
    }
    let Ok(bytes) = fs::read(path) else {
        return;
    };
    let start = bytes.len().saturating_sub(keep_bytes);
    let tail = &bytes[start..];
    let clean = match tail.iter().position(|&b| b == b'\n') {
        Some(nl) => &tail[nl + 1..],
        None => tail,
    };
    let _ = fs::write(path, clean);
}

fn dir_size_bytes(dir: &Path) -> u64 {
    let mut total = 0u64;
    let Ok(entries) = fs::read_dir(dir) else {
        return 0;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if let Ok(md) = entry.metadata() {
            if md.is_file() {
                total = total.saturating_add(md.len());
            } else if md.is_dir() {
                total = total.saturating_add(dir_size_bytes(&p));
            }
        }
    }
    total
}

/// Hard physical disk-budget circuit breaker across the entire `battle_logs/` tree.
pub fn enforce_logs_disk_budget(
    logs_root: &Path,
    max_total_mb: Option<f64>,
    active_dirs: &[&Path],
) -> usize {
    let Some(mb) = max_total_mb.filter(|&v| v > 0.0) else {
        return 0;
    };
    if !logs_root.is_dir() {
        return 0;
    }
    let max_bytes = (mb * 1024.0 * 1024.0) as u64;
    let protected: HashSet<PathBuf> = active_dirs
        .iter()
        .map(|p| fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf()))
        .collect();

    let mut candidates: Vec<PathBuf> = Vec::new();
    let collect_prefixed = |root: &Path, prefix: &str, out: &mut Vec<PathBuf>| {
        if let Ok(entries) = fs::read_dir(root) {
            for e in entries.flatten() {
                let p = e.path();
                if p.is_dir() {
                    if let Some(nm) = p.file_name().and_then(|n| n.to_str()) {
                        if nm.starts_with(prefix) {
                            let canon = fs::canonicalize(&p).unwrap_or_else(|_| p.clone());
                            if !protected.contains(&canon) {
                                out.push(p);
                            }
                        }
                    }
                }
            }
        }
    };
    collect_prefixed(logs_root, "match_", &mut candidates);
    collect_prefixed(&logs_root.join("auto_matches"), "auto_match_", &mut candidates);
    collect_prefixed(&logs_root.join("sessions"), "session_", &mut candidates);

    let mut total = dir_size_bytes(logs_root);
    if total <= max_bytes {
        return 0;
    }

    candidates.sort_by(|a, b| {
        let key_of = |p: &Path| -> (String, String) {
            let nm = p
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("")
                .to_string();
            for pref in ["auto_match_", "session_", "match_"] {
                if let Some(rest) = nm.strip_prefix(pref) {
                    return (rest.to_string(), nm);
                }
            }
            (nm.clone(), nm)
        };
        key_of(a).cmp(&key_of(b))
    });

    let mut removed = 0usize;
    for oldest in candidates {
        if total <= max_bytes {
            break;
        }
        let sz = dir_size_bytes(&oldest);
        let _ = fs::remove_dir_all(&oldest);
        total = total.saturating_sub(sz);
        removed += 1;
    }

    if total > max_bytes {
        let af_dir = logs_root.join("auto_farm");
        if af_dir.is_dir() {
            let mut jpgs: Vec<PathBuf> = fs::read_dir(&af_dir)
                .into_iter()
                .flatten()
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    p.extension()
                        .and_then(|s| s.to_str())
                        .is_some_and(|s| s.eq_ignore_ascii_case("jpg"))
                })
                .collect();
            jpgs.sort_by(|a, b| a.file_name().cmp(&b.file_name()));
            while total > max_bytes && jpgs.len() > 10 {
                let old_j = jpgs.remove(0);
                let sz_j = fs::metadata(&old_j).map(|m| m.len()).unwrap_or(0);
                let _ = fs::remove_file(&old_j);
                total = total.saturating_sub(sz_j);
                removed += 1;
            }
        }
    }

    removed
}

/// Enforce ONE unified chronological match cap across Assist (`match_*`) & Auto (`auto_matches/auto_match_*`).
pub fn prune_unified_matches(
    logs_root: &Path,
    max_matches: Option<usize>,
    active_match_dir: Option<&Path>,
    keep_slots_for_new: usize,
) -> usize {
    let Some(cap) = max_matches.filter(|&c| c > 0) else {
        return 0;
    };
    if !logs_root.is_dir() {
        return 0;
    }
    let active_resolved =
        active_match_dir.map(|p| fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf()));

    let mut candidates: Vec<PathBuf> = Vec::new();
    let mut active_exists = false;
    let mut scan = |root: &Path, prefix: &str| {
        if let Ok(entries) = fs::read_dir(root) {
            for e in entries.flatten() {
                let p = e.path();
                if p.is_dir()
                    && p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.starts_with(prefix))
                {
                    let canon = fs::canonicalize(&p).unwrap_or_else(|_| p.clone());
                    if active_resolved.as_ref().is_some_and(|a| a == &canon) {
                        active_exists = true;
                    } else {
                        candidates.push(p);
                    }
                }
            }
        }
    };
    scan(logs_root, "match_");
    scan(&logs_root.join("auto_matches"), "auto_match_");

    candidates.sort_by(|a, b| {
        let ka = a.file_name().and_then(|n| n.to_str()).unwrap_or("");
        let kb = b.file_name().and_then(|n| n.to_str()).unwrap_or("");
        (extract_match_ts_key(ka), ka).cmp(&(extract_match_ts_key(kb), kb))
    });

    let target_existing = cap
        .saturating_sub(keep_slots_for_new)
        .saturating_sub(usize::from(active_exists));
    let mut removed = 0usize;
    while candidates.len() > target_existing {
        let oldest = candidates.remove(0);
        let _ = fs::remove_dir_all(&oldest);
        removed += 1;
    }

    if removed > 0 || (candidates.len() + usize::from(active_exists)) >= cap {
        let af_dir = logs_root.join("auto_farm");
        if af_dir.is_dir() {
            if let Some(first_c) = candidates.first() {
                let fname = first_c.file_name().and_then(|n| n.to_str()).unwrap_or("");
                let ts_key = extract_match_ts_key(fname);
                if ts_key.len() >= 15 {
                    if let Ok(dt) = NaiveDateTime::parse_from_str(&ts_key[..15], "%Y%m%d_%H%M%S") {
                        let cutoff_str = (dt - ChronoDuration::minutes(10))
                            .format("%Y%m%d_%H%M%S")
                            .to_string();
                        if let Ok(entries) = fs::read_dir(&af_dir) {
                            for e in entries.flatten() {
                                let p = e.path();
                                if p.extension()
                                    .and_then(|s| s.to_str())
                                    .is_some_and(|s| s.eq_ignore_ascii_case("jpg"))
                                {
                                    if let Some(nm) = p.file_name().and_then(|n| n.to_str()) {
                                        if let Some(img_ts) = extract_auto_farm_img_ts(nm) {
                                            if img_ts < cutoff_str.as_str() {
                                                let _ = fs::remove_file(&p);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    removed
}

/// Record a pre-battle loadout/sign-in anomaly event + snapshot under `battle_logs/auto_farm/`.
pub fn record_prebattle_event(
    debug_dir: Option<&Path>,
    tag: &str,
    detail: &str,
    frame: Option<&RgbFrame>,
    extra: Option<&Map<String, Value>>,
) -> Option<PathBuf> {
    let dir = debug_dir?;
    let _ = fs::create_dir_all(dir);
    let mut saved_path: Option<PathBuf> = None;

    if let Some(fr) = frame {
        let ts = Local::now().format("%Y%m%d_%H%M%S_%3f");
        let safe = sanitize_tag(tag, 36, "prebattle");
        let out = dir.join(format!("prebattle_{ts}_{safe}.jpg"));
        if save_full_screen_jpg(
            &out,
            fr,
            ARCHIVE_SCREEN_JPG_QUALITY,
            Some(ARCHIVE_SCREEN_MAX_WIDTH),
            Some(ARCHIVE_SCREEN_MAX_HEIGHT),
        ) {
            saved_path = Some(out);
        }
        let mut pb_jpgs: Vec<PathBuf> = fs::read_dir(dir)
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("prebattle_") && n.ends_with(".jpg"))
            })
            .collect();
        pb_jpgs.sort_by(|a, b| a.file_name().cmp(&b.file_name()));
        while pb_jpgs.len() > MAX_PREBATTLE_IMAGES {
            let old = pb_jpgs.remove(0);
            let _ = fs::remove_file(old);
        }
    }

    let log_path = dir.join("prebattle_events.jsonl");
    trim_log_file_if_needed(&log_path, 524_288, 262_144);
    let mut row = Map::new();
    row.insert("app_version".to_string(), json!(APP_VERSION));
    row.insert("wall_ts".to_string(), json!(wall_iso_ms()));
    row.insert("tag".to_string(), json!(tag));
    row.insert("detail".to_string(), json!(detail));
    row.insert(
        "frame".to_string(),
        match saved_path.as_ref().and_then(|p| p.file_name()).and_then(|n| n.to_str()) {
            Some(name) => json!(name),
            None => Value::Null,
        },
    );
    if let Some(ex) = extra {
        for (k, v) in ex {
            row.insert(k.clone(), v.clone());
        }
    }
    if let Ok(mut fh) = OpenOptions::new().create(true).append(true).open(&log_path) {
        let _ = writeln!(fh, "{}", Value::Object(row));
    }

    saved_path
}

/// Per-match structured JSONL + full-screen JPEG archive for Battle AI & Auto Farm.
pub struct AutoBattleMatchRecorder {
    pub base_dir: Option<PathBuf>,
    pub enabled: bool,
    pub max_matches: Option<usize>,
    pub max_frames_per_match: usize,
    pub max_total_mb: Option<f64>,

    seq: usize,
    active: bool,
    match_id: String,
    match_dir: Option<PathBuf>,
    frames_dir: Option<PathBuf>,
    events_path: Option<PathBuf>,
    start_instant: Option<Instant>,
    started_iso: String,
    combat_mode: String,
    team: String,
    turn_seq: usize,
    frame_seq: usize,
    event_seq: usize,
    counts: BTreeMap<String, usize>,
}

impl AutoBattleMatchRecorder {
    pub fn new(
        base_dir: Option<PathBuf>,
        enabled: bool,
        max_matches: Option<usize>,
        max_frames_per_match: usize,
        max_total_mb: Option<f64>,
    ) -> Self {
        let active_enabled = enabled && base_dir.is_some();
        Self {
            base_dir,
            enabled: active_enabled,
            max_matches: max_matches.filter(|&m| m > 0),
            max_frames_per_match,
            max_total_mb: max_total_mb.filter(|&m| m > 0.0),
            seq: 0,
            active: false,
            match_id: String::new(),
            match_dir: None,
            frames_dir: None,
            events_path: None,
            start_instant: None,
            started_iso: String::new(),
            combat_mode: "sniper_farm".to_string(),
            team: String::new(),
            turn_seq: 0,
            frame_seq: 0,
            event_seq: 0,
            counts: BTreeMap::new(),
        }
    }

    pub fn is_active(&self) -> bool {
        self.active
    }

    pub fn current_match_dir(&self) -> Option<&Path> {
        self.match_dir.as_deref()
    }

    fn elapsed_s(&self) -> f64 {
        self.start_instant
            .map(|t| (t.elapsed().as_secs_f64() * 100.0).round() / 100.0)
            .unwrap_or(0.0)
    }

    fn write_event(&mut self, payload: &Value) {
        if !self.enabled || !self.active {
            return;
        }
        let is_end = payload.get("event").and_then(Value::as_str) == Some("match_end");
        if self.event_seq >= MAX_EVENTS_PER_AUTO_MATCH && !is_end {
            return;
        }
        let Some(ref path) = self.events_path else {
            return;
        };
        if let Ok(mut fh) = OpenOptions::new().create(true).append(true).open(path) {
            if writeln!(fh, "{payload}").is_ok() {
                self.event_seq += 1;
            }
        }
    }

    fn prune_old_matches(&self) {
        if !self.enabled {
            return;
        }
        let Some(ref base) = self.base_dir else {
            return;
        };
        if !base.is_dir() {
            return;
        }
        let is_auto_matches = base.file_name().and_then(|n| n.to_str()) == Some("auto_matches");
        if let Some(cap) = self.max_matches {
            if is_auto_matches {
                if let Some(parent) = base.parent() {
                    prune_unified_matches(parent, Some(cap), self.match_dir.as_deref(), 1);
                }
            } else {
                let mut dirs: Vec<PathBuf> = fs::read_dir(base)
                    .into_iter()
                    .flatten()
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| {
                        p.is_dir()
                            && p.file_name()
                                .and_then(|n| n.to_str())
                                .is_some_and(|n| n.starts_with("auto_match_"))
                            && self.match_dir.as_ref().is_none_or(|md| md != p)
                    })
                    .collect();
                dirs.sort_by(|a, b| a.file_name().cmp(&b.file_name()));
                while dirs.len() >= cap {
                    let oldest = dirs.remove(0);
                    let _ = fs::remove_dir_all(oldest);
                }
            }
        }
        if let Some(mb) = self.max_total_mb {
            let logs_root = if is_auto_matches {
                base.parent().unwrap_or(base)
            } else {
                base.as_path()
            };
            let active_slice: Vec<&Path> = self.match_dir.as_deref().into_iter().collect();
            enforce_logs_disk_budget(logs_root, Some(mb), &active_slice);
        }
    }

    pub fn begin_match(
        &mut self,
        combat_mode: &str,
        device_label: &str,
        config_summary: Value,
        first_frame: Option<&RgbFrame>,
    ) -> Option<PathBuf> {
        if !self.enabled {
            return None;
        }
        if self.active {
            self.end_match("interrupted_by_new_match", None);
        }
        self.prune_old_matches();
        let base = self.base_dir.clone()?;
        self.seq += 1;
        let dt = Local::now();
        let base_id = format!(
            "auto_match_{}_{:02}",
            dt.format("%Y%m%d_%H%M%S_%3f"),
            self.seq
        );
        let mut match_id = base_id.clone();
        let mut suffix = 1usize;
        while base.join(&match_id).exists() {
            match_id = format!("{base_id}_{suffix}");
            suffix += 1;
        }

        let mdir = base.join(&match_id);
        let fdir = mdir.join("frames");
        if fs::create_dir_all(&fdir).is_err() {
            return None;
        }

        self.active = true;
        self.match_id = match_id.clone();
        self.match_dir = Some(mdir.clone());
        self.frames_dir = Some(fdir);
        self.events_path = Some(mdir.join("events.jsonl"));
        self.start_instant = Some(Instant::now());
        self.started_iso = dt.format("%Y-%m-%dT%H:%M:%S").to_string();
        self.combat_mode = if combat_mode.is_empty() {
            "sniper_farm".to_string()
        } else {
            combat_mode.to_string()
        };
        self.team.clear();
        self.turn_seq = 0;
        self.frame_seq = 0;
        self.event_seq = 0;
        self.counts = BTreeMap::from([
            ("ballistic_turns".to_string(), 0),
            ("sniper_turns".to_string(), 0),
            ("self_damage_turns".to_string(), 0),
            ("dig_bury_turns".to_string(), 0),
            ("pass_turns".to_string(), 0),
            ("popups".to_string(), 0),
            ("anomalies".to_string(), 0),
        ]);

        let open_frame_rel = first_frame.and_then(|f| self.save_frame(f, "match_open"));
        let start_ev = json!({
            "event": "match_start",
            "schema": AUTO_MATCH_SCHEMA_VERSION,
            "app_version": APP_VERSION,
            "match_id": match_id,
            "started_at": self.started_iso,
            "wall_ts": wall_iso_ms(),
            "combat_mode": self.combat_mode,
            "device_label": device_label,
            "config": config_summary,
            "open_frame": open_frame_rel,
        });
        self.write_event(&start_ev);
        Some(mdir)
    }

    pub fn save_frame(&mut self, frame: &RgbFrame, tag: &str) -> Option<String> {
        if !self.enabled || !self.active {
            return None;
        }
        if self.max_frames_per_match > 0 && self.frame_seq >= self.max_frames_per_match {
            return None;
        }
        let fdir = self.frames_dir.as_ref()?;
        self.frame_seq += 1;
        let safe = sanitize_tag(tag, 40, "frame");
        let fname = format!("f{:03}_{safe}.jpg", self.frame_seq);
        let out = fdir.join(&fname);
        if save_full_screen_jpg(
            &out,
            frame,
            ARCHIVE_SCREEN_JPG_QUALITY,
            Some(ARCHIVE_SCREEN_MAX_WIDTH),
            Some(ARCHIVE_SCREEN_MAX_HEIGHT),
        ) {
            Some(format!("frames/{fname}"))
        } else {
            None
        }
    }

    pub fn record_team_locked(&mut self, team: &str, confidence: u8, source: &str) {
        if !self.active {
            return;
        }
        self.team = team.to_string();
        let ev = json!({
            "event": "team_locked",
            "t": self.elapsed_s(),
            "wall_ts": wall_iso_ms(),
            "team": team,
            "confidence": confidence,
            "source": source,
        });
        self.write_event(&ev);
    }

    pub fn record_ballistic_turn(
        &mut self,
        telemetry: &Value,
        start_frame: Option<&RgbFrame>,
        pre_fire_frame: Option<&RgbFrame>,
        post_shot_frame: Option<&RgbFrame>,
    ) {
        if !self.active {
            return;
        }
        self.turn_seq += 1;
        *self
            .counts
            .entry("ballistic_turns".to_string())
            .or_insert(0) += 1;
        let t_idx = self.turn_seq;
        let mut frames = Map::new();
        if let Some(f) = start_frame {
            if let Some(rel) = self.save_frame(f, &format!("t{t_idx:02}_pvp_start")) {
                frames.insert("turn_start".to_string(), json!(rel));
            }
        }
        if let Some(f) = pre_fire_frame {
            if let Some(rel) = self.save_frame(f, &format!("t{t_idx:02}_pvp_pre_fire")) {
                frames.insert("pre_fire".to_string(), json!(rel));
            }
        }
        if let Some(f) = post_shot_frame {
            if let Some(rel) = self.save_frame(f, &format!("t{t_idx:02}_pvp_post_shot")) {
                frames.insert("post_shot".to_string(), json!(rel));
            }
        }

        let mut row = Map::new();
        row.insert("event".to_string(), json!("ballistic_turn"));
        row.insert("app_version".to_string(), json!(APP_VERSION));
        row.insert("turn_idx".to_string(), json!(t_idx));
        row.insert("t".to_string(), json!(self.elapsed_s()));
        row.insert("wall_ts".to_string(), json!(wall_iso_ms()));
        row.insert("frames".to_string(), Value::Object(frames));
        if let Some(obj) = telemetry.as_object() {
            for (k, v) in obj {
                row.insert(k.clone(), v.clone());
            }
        }
        self.write_event(&Value::Object(row));
    }

    pub fn record_afk_turn(
        &mut self,
        kind: &str,
        telemetry: &Value,
        key_frame: Option<&RgbFrame>,
        post_frame: Option<&RgbFrame>,
    ) {
        if !self.active {
            return;
        }
        self.turn_seq += 1;
        let cnt_key = match kind {
            "sniper" => "sniper_turns",
            "self_damage" => "self_damage_turns",
            "dig_bury" => "dig_bury_turns",
            "pass_turn" => "pass_turns",
            _ => "self_damage_turns",
        };
        *self.counts.entry(cnt_key.to_string()).or_insert(0) += 1;
        let t_idx = self.turn_seq;
        let mut frames = Map::new();
        if let Some(f) = key_frame {
            if let Some(rel) = self.save_frame(f, &format!("t{t_idx:02}_{kind}_key")) {
                frames.insert("key".to_string(), json!(rel));
            }
        }
        if let Some(f) = post_frame {
            if let Some(rel) = self.save_frame(f, &format!("t{t_idx:02}_{kind}_post")) {
                frames.insert("post_shot".to_string(), json!(rel));
            }
        }

        let mut row = Map::new();
        row.insert(
            "event".to_string(),
            json!(if kind == "sniper" { "sniper_turn" } else { "afk_turn" }),
        );
        row.insert("app_version".to_string(), json!(APP_VERSION));
        row.insert("turn_idx".to_string(), json!(t_idx));
        row.insert("kind".to_string(), json!(kind));
        row.insert("t".to_string(), json!(self.elapsed_s()));
        row.insert("wall_ts".to_string(), json!(wall_iso_ms()));
        row.insert("frames".to_string(), Value::Object(frames));
        if let Some(obj) = telemetry.as_object() {
            for (k, v) in obj {
                row.insert(k.clone(), v.clone());
            }
        }
        self.write_event(&Value::Object(row));
    }

    pub fn record_anomaly(
        &mut self,
        tag: &str,
        detail: &str,
        frame: Option<&RgbFrame>,
        is_popup: bool,
        extra: Option<&Map<String, Value>>,
    ) {
        if !self.active {
            return;
        }
        let k = if is_popup { "popups" } else { "anomalies" };
        *self.counts.entry(k.to_string()).or_insert(0) += 1;
        let rel = frame.and_then(|f| self.save_frame(f, tag));
        let mut row = Map::new();
        row.insert(
            "event".to_string(),
            json!(if is_popup { "popup" } else { "anomaly" }),
        );
        row.insert("app_version".to_string(), json!(APP_VERSION));
        row.insert("t".to_string(), json!(self.elapsed_s()));
        row.insert("wall_ts".to_string(), json!(wall_iso_ms()));
        row.insert("tag".to_string(), json!(tag));
        row.insert("detail".to_string(), json!(detail));
        row.insert("frame".to_string(), json!(rel));
        if let Some(ex) = extra {
            for (ek, ev) in ex {
                row.insert(ek.clone(), ev.clone());
            }
        }
        self.write_event(&Value::Object(row));
    }

    pub fn end_match(
        &mut self,
        reason: &str,
        extra: Option<&Map<String, Value>>,
    ) -> Option<Value> {
        if !self.active {
            return None;
        }
        let base = self.base_dir.clone()?;
        let duration_s = (self.elapsed_s() * 10.0).round() / 10.0;
        let mut summary = Map::new();
        summary.insert("event".to_string(), json!("match_end"));
        summary.insert("schema".to_string(), json!(AUTO_MATCH_SCHEMA_VERSION));
        summary.insert("app_version".to_string(), json!(APP_VERSION));
        summary.insert("match_id".to_string(), json!(self.match_id));
        summary.insert("combat_mode".to_string(), json!(self.combat_mode));
        summary.insert("team".to_string(), json!(self.team));
        summary.insert("started_at".to_string(), json!(self.started_iso));
        summary.insert("ended_at".to_string(), json!(wall_iso_sec()));
        summary.insert("duration_s".to_string(), json!(duration_s));
        summary.insert("end_reason".to_string(), json!(reason));
        summary.insert("turns_total".to_string(), json!(self.turn_seq));
        summary.insert("frames_saved".to_string(), json!(self.frame_seq));
        for (k, v) in &self.counts {
            summary.insert(k.clone(), json!(v));
        }
        if let Some(ex) = extra {
            for (k, v) in ex {
                summary.insert(k.clone(), v.clone());
            }
        }
        let summary_val = Value::Object(summary.clone());
        self.write_event(&summary_val);

        if let Some(ref mdir) = self.match_dir {
            if let Ok(pretty) = serde_json::to_string_pretty(&summary_val) {
                let _ = fs::write(mdir.join("summary.json"), pretty);
            }
        }
        let idx_path = base.join("index.jsonl");
        trim_log_file_if_needed(&idx_path, 1_048_576, 524_288);
        summary.remove("event");
        if let Ok(mut fh) = OpenOptions::new().create(true).append(true).open(&idx_path) {
            let _ = writeln!(fh, "{}", Value::Object(summary));
        }

        self.active = false;
        self.match_dir = None;
        self.frames_dir = None;
        self.events_path = None;
        Some(summary_val)
    }
}

/// Lightweight per-match recorder for Live Assist (`🎯 实时辅助`) mode writing under `battle_logs/match_*`.
pub struct LiveAssistRecorder {
    logs_root: PathBuf,
    enabled: bool,
    active_dir: Option<PathBuf>,
    events_path: Option<PathBuf>,
    started_at: Option<Instant>,
    seq: usize,
    tick_seq: usize,
}

impl LiveAssistRecorder {
    pub fn new(logs_root: PathBuf, enabled: bool) -> Self {
        Self {
            logs_root,
            enabled,
            active_dir: None,
            events_path: None,
            started_at: None,
            seq: 0,
            tick_seq: 0,
        }
    }

    pub fn is_active(&self) -> bool {
        self.active_dir.is_some()
    }

    pub fn begin_match(&mut self, profile_name: &str, self_team: &str) -> Option<PathBuf> {
        if !self.enabled {
            return None;
        }
        if self.active_dir.is_some() {
            self.end_match("new_match");
        }
        prune_unified_matches(
            &self.logs_root,
            Some(DEFAULT_UNIFIED_MAX_MATCHES),
            None,
            1,
        );
        enforce_logs_disk_budget(&self.logs_root, Some(DEFAULT_MAX_TOTAL_LOG_MB), &[]);
        self.seq += 1;
        let dt = Local::now();
        let dir_name = format!("match_{}_{:02}", dt.format("%Y%m%d_%H%M%S_%3f"), self.seq);
        let mdir = self.logs_root.join(&dir_name);
        if fs::create_dir_all(mdir.join("frames")).is_err() {
            return None;
        }
        let ep = mdir.join("events.jsonl");
        let start_row = json!({
            "event": "match_start",
            "schema": RECORDER_SCHEMA_VERSION,
            "app_version": APP_VERSION,
            "match_id": dir_name,
            "wall_ts": wall_iso_ms(),
            "profile": profile_name,
            "self_team": self_team,
        });
        if let Ok(mut fh) = OpenOptions::new().create(true).append(true).open(&ep) {
            let _ = writeln!(fh, "{start_row}");
        }
        self.active_dir = Some(mdir.clone());
        self.events_path = Some(ep);
        self.started_at = Some(Instant::now());
        self.tick_seq = 0;
        Some(mdir)
    }

    pub fn log_tick(&mut self, det: &FrameDetection, self_team: &str) {
        let Some(ref ep) = self.events_path else {
            return;
        };
        self.tick_seq += 1;
        let t = self
            .started_at
            .map(|s| (s.elapsed().as_secs_f64() * 100.0).round() / 100.0)
            .unwrap_or(0.0);
        let row = json!({
            "event": "tick",
            "seq": self.tick_seq,
            "t": t,
            "wall_ts": wall_iso_ms(),
            "scene": det.scene,
            "self_team": self_team,
            "dx": det.dx,
            "dy": det.dy,
            "facing": det.facing,
            "wind_dir": det.wind_dir,
            "wind_mag": det.wind_mag,
            "wind_conf": det.wind_conf,
            "pass_visible": det.pass_visible,
            "power_fill": det.power_fill,
            "power_mark": det.power_mark,
        });
        if let Ok(mut fh) = OpenOptions::new().create(true).append(true).open(ep) {
            let _ = writeln!(fh, "{row}");
        }
    }

    pub fn end_match(&mut self, reason: &str) {
        if let Some(ref ep) = self.events_path {
            let dur = self
                .started_at
                .map(|s| (s.elapsed().as_secs_f64() * 10.0).round() / 10.0)
                .unwrap_or(0.0);
            let row = json!({
                "event": "match_end",
                "wall_ts": wall_iso_ms(),
                "duration_s": dur,
                "ticks": self.tick_seq,
                "reason": reason,
            });
            if let Ok(mut fh) = OpenOptions::new().create(true).append(true).open(ep) {
                let _ = writeln!(fh, "{row}");
            }
        }
        self.active_dir = None;
        self.events_path = None;
        self.started_at = None;
    }
}
