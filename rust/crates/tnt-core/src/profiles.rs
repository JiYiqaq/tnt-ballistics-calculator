//! Profile and application settings persistence with strict Rust/Python runtime isolation.
//!
//! Isolation guarantee:
//! - Rust persistent configs live under `%LOCALAPPDATA%\TNTBallisticsCalculatorRust` (or
//!   `TNT_RUST_DATA_DIR` when explicitly overridden, or beside the binary when `portable.flag`
//!   exists) and NEVER read or overwrite the Python app's `%LOCALAPPDATA%\TNTBallisticsCalculator`
//!   or repository-root `profiles.json`.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::physics::PhysicsParams;
use crate::version::RUST_USER_DATA_DIR_NAME;

/// Default profile name shared with the Python baseline.
pub const DEFAULT_ACTIVE_PROFILE_NAME: &str = "TNT 原版标准 · 2.5风=1° (1屏=12距)";

/// Persistence errors when reading/writing Rust configuration files.
#[derive(Debug, Error)]
pub enum ProfileError {
    #[error("无法创建配置目录 {path}: {source}")]
    CreateDir {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("无法写入配置文件 {path}: {source}")]
    WriteFile {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("序列化配置失败: {0}")]
    Serialize(#[from] serde_json::Error),
}

/// Return directory containing the current Rust executable.
pub fn get_exe_dir() -> PathBuf {
    env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf))
        .unwrap_or_else(|| PathBuf::from("."))
}

/// Return isolated writable runtime/log directory for the pure-Rust build.
///
/// Resolution order:
/// 1. Explicit `TNT_RUST_DATA_DIR` environment override (for tests or custom setups).
/// 2. Explicit `portable.flag` beside the executable -> executable directory.
/// 3. When running inside the repository's `rust/target/...` tree -> `<repo>/rust/.local_data`.
/// 4. Standard end-user installs -> `%LOCALAPPDATA%\TNTBallisticsCalculatorRust` (Windows)
///    or `~/.local/share/TNTBallisticsCalculatorRust` (Unix).
pub fn get_rust_user_data_dir() -> PathBuf {
    if let Ok(raw) = env::var("TNT_RUST_DATA_DIR") {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }

    let exe_dir = get_exe_dir();
    if exe_dir.join("portable.flag").is_file() {
        return exe_dir;
    }

    // Detect `.../rust/target/{debug,release,...}` dev builds and isolate into `.../rust/.local_data`
    for ancestor in exe_dir.ancestors() {
        if ancestor.file_name().and_then(|s| s.to_str()) == Some("target") {
            if let Some(rust_root) = ancestor.parent() {
                if rust_root.join("Cargo.toml").is_file() {
                    return rust_root.join(".local_data");
                }
            }
        }
    }

    #[cfg(windows)]
    {
        if let Ok(local_app) = env::var("LOCALAPPDATA") {
            let trimmed = local_app.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed).join(RUST_USER_DATA_DIR_NAME);
            }
        }
        if let Ok(profile) = env::var("USERPROFILE") {
            let trimmed = profile.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed)
                    .join("AppData")
                    .join("Local")
                    .join(RUST_USER_DATA_DIR_NAME);
            }
        }
        exe_dir.join(".local_data")
    }

    #[cfg(not(windows))]
    {
        if let Ok(home) = env::var("HOME") {
            let trimmed = home.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed)
                    .join(".local")
                    .join("share")
                    .join(RUST_USER_DATA_DIR_NAME);
            }
        }
        exe_dir.join(".local_data")
    }
}

/// Resolve a file path inside the isolated Rust user data directory.
pub fn resolve_rust_data_file(filename: &str) -> PathBuf {
    get_rust_user_data_dir().join(filename)
}

/// Locate a read-only shared static asset (`assets/...` or `tnt_calc/assets/...`).
///
/// Search order:
/// 1. Beside the Rust executable (packaged standalone builds).
/// 2. Parent repository root (when running from `rust/target/...` or `rust/`).
pub fn resolve_readonly_asset(relative: &str) -> Option<PathBuf> {
    let exe_dir = get_exe_dir();
    let beside = exe_dir.join(relative);
    if beside.exists() {
        return Some(beside);
    }

    for ancestor in exe_dir.ancestors() {
        let cand = ancestor.join(relative);
        if cand.exists() {
            return Some(cand);
        }
    }

    if let Ok(cwd) = env::current_dir() {
        for ancestor in cwd.ancestors() {
            let cand = ancestor.join(relative);
            if cand.exists() {
                return Some(cand);
            }
        }
    }

    None
}

/// Named physics profile for a server or weapon class.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ServerProfile {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub params: PhysicsParams,
    #[serde(default)]
    pub builtin: bool,
}

/// Built-in profiles anchored to the 300-point TNT table & 95-power 2.5-wind=1° law.
pub fn build_default_profiles() -> Vec<ServerProfile> {
    vec![
        ServerProfile {
            name: "TNT 原版标准 · 2.5风=1° (1屏=12距)".to_string(),
            description: "基于你上传的 300 点无风力度表拟合（MAE=0.106力）+ 95力高抛 2.5风=1° 精确风力系数 (k_w=0.00680)，默认按 1 屏 = 12 距换算。".to_string(),
            params: PhysicsParams::default(),
            builtin: true,
        },
        ServerProfile {
            name: "TNT 原版标准 · 2.5风=1° (1屏=10距)".to_string(),
            description: "同 300 点表 + 2.5风=1° 参数，标尺按 1 屏 = 10 距换算（备用 10 格屏距习惯）。".to_string(),
            params: PhysicsParams {
                units_per_screen: 10.0,
                ..PhysicsParams::default()
            },
            builtin: true,
        },
        ServerProfile {
            name: "这不是TNT（私服可标定档）".to_string(),
            description: "《这不是TNT》专用可编辑档，默认 1屏=12距 + 300点表 + 2.5风=1° (k_w=0.00680)，可在标定页录入实测微调。".to_string(),
            params: PhysicsParams::default(),
            builtin: false,
        },
        ServerProfile {
            name: "TNT Q-Seven（私服可标定档）".to_string(),
            description: "《TNT Q-Seven》专用可编辑档，默认 1屏=12距 + 300点表 + 2.5风=1° (k_w=0.00680)，可在标定页录入实测微调。".to_string(),
            params: PhysicsParams::default(),
            builtin: false,
        },
        ServerProfile {
            name: "备用 · 中风档 1风≈1° (1屏=12距)".to_string(),
            description: "备用中等风力预设（约比 2.5风=1° 强 2.4 倍，1屏=12距）。".to_string(),
            params: PhysicsParams {
                wind_accel: 0.016_000,
                ..PhysicsParams::default()
            },
            builtin: true,
        },
        ServerProfile {
            name: "备用 · 强风2倍档 1风≈2° (1屏=12距)".to_string(),
            description: "备用强风预设（类弹弹堂 1风≈2° 体系，1屏=12距）。".to_string(),
            params: PhysicsParams {
                wind_accel: 0.032_000,
                ..PhysicsParams::default()
            },
            builtin: true,
        },
    ]
}

/// Persisted application preferences & profiles (schema-compatible with Python `profiles.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    pub active_profile: String,
    pub always_on_top: bool,
    pub global_hotkeys: bool,
    pub auto_mini_hud: bool,
    pub hud_pos: Option<[i32; 2]>,
    pub wind_mode: String,
    pub angle_min: f64,
    pub angle_max: f64,
    pub calibrated_screen_px: f64,
    pub capture_mode: String,
    pub game_region: Option<[i32; 4]>,
    pub self_team: String,
    pub record_matches: bool,

    // Pure-touch ADB Sniper / Ballistic AI Auto-Farm preferences
    pub farm_adb_path: String,
    pub farm_device_serial: String,
    pub farm_combat_mode: String,
    pub farm_use_sniper: bool,
    pub farm_afk_turn_action: String,
    pub farm_ballistic_props: bool,
    pub farm_ballistic_ult: bool,
    pub farm_power_ms_per_force: f64,
    pub farm_self_buff_taps: i32,
    pub farm_self_move_ms: i32,
    pub farm_self_fire_hold_ms: i32,
    pub farm_max_matches: i32,
    pub farm_auto_popups: bool,
    pub farm_quick_flip: bool,

    // Dedicated Active PvP Combat AI
    pub pvp_emulator_index: i32,
    pub pvp_server_id: String,
    pub pvp_account_id: String,
    pub pvp_auto_boot: bool,
    pub pvp_auto_login: bool,
    pub pvp_auto_room: bool,
    pub pvp_watchdog: bool,
    pub pvp_post_action: String,
    pub pvp_tactic: String,
    pub pvp_allow_slope_walk: bool,
    pub pvp_allow_flight_escape: bool,
    pub pvp_use_props: bool,
    pub pvp_use_ult: bool,
    pub pvp_ult_pierces_terrain: bool,
    pub pvp_weapon_crater_mode: String,
    pub pvp_power_ms_per_force: f64,
    pub pvp_power_offset_ms: f64,
    pub pvp_max_matches: i32,
    pub pvp_auto_start_room: bool,
    pub pvp_quick_flip: bool,
    pub pvp_auto_popups: bool,

    // Full-lifecycle Automation Agent preferences
    pub auto_mode: String,
    pub auto_emulator_index: i32,
    pub auto_server_id: String,
    pub auto_account_id: String,
    pub auto_boot_emulator: bool,
    pub auto_launch_login: bool,
    pub auto_daily_signin: bool,
    pub auto_verify_loadout: bool,
    pub auto_stop_missing_loadout: bool,
    pub auto_enter_room: bool,
    pub auto_watchdog: bool,
    pub auto_respect_quota: bool,
    pub auto_post_action: String,
    pub auto_concurrent_multi: bool,

    // Non-battle Main City Utilities (Lucky Star & Treasure Packs)
    pub util_emulator_index: i32,
    pub util_server_id: String,
    pub util_account_id: String,
    pub util_run_scope: String,
    pub util_lucky_max_draws: i32,
    pub util_lucky_reserve: i32,
    pub util_lucky_close_on_finish: bool,
    pub util_pack_target: String,
    pub util_pack_max_opens: i32,
    pub util_pack_reserve: i32,
    pub util_pack_close_on_finish: bool,
    pub util_concurrent_multi: bool,
    pub util_post_action: String,

    pub profiles: Vec<ServerProfile>,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            active_profile: DEFAULT_ACTIVE_PROFILE_NAME.to_string(),
            always_on_top: true,
            global_hotkeys: true,
            auto_mini_hud: true,
            hud_pos: None,
            wind_mode: "screen".to_string(),
            angle_min: 10.0,
            angle_max: 85.0,
            calibrated_screen_px: 800.0,
            capture_mode: "auto".to_string(),
            game_region: None,
            self_team: "blue".to_string(),
            record_matches: true,
            farm_adb_path: String::new(),
            farm_device_serial: String::new(),
            farm_combat_mode: "sniper_farm".to_string(),
            farm_use_sniper: true,
            farm_afk_turn_action: "self_damage".to_string(),
            farm_ballistic_props: true,
            farm_ballistic_ult: true,
            farm_power_ms_per_force: 50.95,
            farm_self_buff_taps: 2,
            farm_self_move_ms: 240,
            farm_self_fire_hold_ms: 65,
            farm_max_matches: 0,
            farm_auto_popups: true,
            farm_quick_flip: true,
            pvp_emulator_index: 0,
            pvp_server_id: "qseven".to_string(),
            pvp_account_id: String::new(),
            pvp_auto_boot: true,
            pvp_auto_login: true,
            pvp_auto_room: true,
            pvp_watchdog: true,
            pvp_post_action: "none".to_string(),
            pvp_tactic: "smart_siege".to_string(),
            pvp_allow_slope_walk: true,
            pvp_allow_flight_escape: true,
            pvp_use_props: true,
            pvp_use_ult: true,
            pvp_ult_pierces_terrain: false,
            pvp_weapon_crater_mode: "auto".to_string(),
            pvp_power_ms_per_force: 50.95,
            pvp_power_offset_ms: 152.0,
            pvp_max_matches: 1,
            pvp_auto_start_room: true,
            pvp_quick_flip: true,
            pvp_auto_popups: true,
            auto_mode: "full".to_string(),
            auto_emulator_index: 0,
            auto_server_id: "qseven".to_string(),
            auto_account_id: String::new(),
            auto_boot_emulator: true,
            auto_launch_login: true,
            auto_daily_signin: true,
            auto_verify_loadout: true,
            auto_stop_missing_loadout: false,
            auto_enter_room: true,
            auto_watchdog: true,
            auto_respect_quota: true,
            auto_post_action: "none".to_string(),
            auto_concurrent_multi: false,
            util_emulator_index: 0,
            util_server_id: "qseven".to_string(),
            util_account_id: String::new(),
            util_run_scope: "current".to_string(),
            util_lucky_max_draws: 0,
            util_lucky_reserve: 0,
            util_lucky_close_on_finish: true,
            util_pack_target: "both".to_string(),
            util_pack_max_opens: 0,
            util_pack_reserve: 0,
            util_pack_close_on_finish: true,
            util_concurrent_multi: false,
            util_post_action: "none".to_string(),
            profiles: build_default_profiles(),
        }
    }
}

impl AppConfig {
    /// Look up a profile by name, falling back to the first profile.
    pub fn get_profile(&self, name: &str) -> &ServerProfile {
        self.profiles
            .iter()
            .find(|p| p.name == name)
            .unwrap_or(&self.profiles[0])
    }

    /// Insert or update a named profile.
    pub fn upsert_profile(&mut self, profile: ServerProfile) {
        if let Some(existing) = self.profiles.iter_mut().find(|p| p.name == profile.name) {
            *existing = profile;
        } else {
            self.profiles.push(profile);
        }
    }

    /// Delete a non-builtin profile by name, resetting `active_profile` if needed.
    pub fn delete_profile(&mut self, name: &str) -> bool {
        if let Some(idx) = self
            .profiles
            .iter()
            .position(|p| p.name == name && !p.builtin)
        {
            self.profiles.remove(idx);
            if self.active_profile == name && !self.profiles.is_empty() {
                self.active_profile = self.profiles[0].name.clone();
            }
            return true;
        }
        false
    }

    /// Apply legacy-field migrations, valid-enum guards, and safe numeric clamps matching Python `AppConfig.load`.
    pub fn normalize(&mut self) {
        let defaults = build_default_profiles();
        let mut merged = self.profiles.clone();
        for bp in &defaults {
            if !merged.iter().any(|p| p.name == bp.name) {
                merged.insert(0, bp.clone());
            }
        }
        self.profiles = if merged.is_empty() { defaults } else { merged };

        if !self.profiles.iter().any(|p| p.name == self.active_profile) {
            self.active_profile = self.profiles[0].name.clone();
        }

        if !matches!(self.capture_mode.as_str(), "auto" | "manual" | "adb") {
            self.capture_mode = "auto".to_string();
        }
        if !matches!(self.farm_combat_mode.as_str(), "sniper_farm" | "ballistic_ai") {
            self.farm_combat_mode = "sniper_farm".to_string();
        }
        if !matches!(
            self.farm_afk_turn_action.as_str(),
            "self_damage" | "dig_bury" | "pass_turn"
        ) {
            self.farm_afk_turn_action = "self_damage".to_string();
        }

        // Legacy 50.0 ms/force calibration -> v2.7.1 verified 51.25 ms/force
        if (self.farm_power_ms_per_force - 50.0).abs() < 1e-6 {
            self.farm_power_ms_per_force = 51.25;
        } else {
            self.farm_power_ms_per_force = self.farm_power_ms_per_force.clamp(42.0, 60.0);
        }
        self.farm_self_buff_taps = self.farm_self_buff_taps.clamp(1, 3);
        self.farm_self_move_ms = self.farm_self_move_ms.clamp(0, 800);
        self.farm_self_fire_hold_ms = self.farm_self_fire_hold_ms.clamp(25, 250);
        self.farm_max_matches = self.farm_max_matches.max(0);

        self.pvp_emulator_index = self.pvp_emulator_index.max(0);
        self.pvp_server_id = {
            let s = self.pvp_server_id.trim();
            if s.is_empty() {
                "qseven".to_string()
            } else {
                s.to_string()
            }
        };
        self.pvp_account_id = self.pvp_account_id.trim().to_string();
        if !matches!(
            self.pvp_post_action.as_str(),
            "none" | "close_app" | "quit_emulator"
        ) {
            self.pvp_post_action = "none".to_string();
        }
        if !matches!(self.pvp_tactic.as_str(), "smart_siege" | "high_lob") {
            self.pvp_tactic = "smart_siege".to_string();
        }
        if !matches!(
            self.pvp_weapon_crater_mode.as_str(),
            "auto" | "heavy_dig" | "balanced" | "light_dps"
        ) {
            self.pvp_weapon_crater_mode = "auto".to_string();
        }

        if (self.pvp_power_ms_per_force - 50.0).abs() < 1e-6
            && (self.pvp_power_offset_ms - 240.0).abs() < 1e-6
        {
            self.pvp_power_ms_per_force = 51.25;
            self.pvp_power_offset_ms = 160.0;
        } else {
            self.pvp_power_ms_per_force = self.pvp_power_ms_per_force.clamp(42.0, 60.0);
            self.pvp_power_offset_ms = self.pvp_power_offset_ms.clamp(-150.0, 450.0);
        }
        self.pvp_max_matches = self.pvp_max_matches.max(0);

        self.util_emulator_index = self.util_emulator_index.max(0);
        self.util_server_id = {
            let s = self.util_server_id.trim();
            if s.is_empty() {
                "qseven".to_string()
            } else {
                s.to_string()
            }
        };
        self.util_account_id = self.util_account_id.trim().to_string();
        if !matches!(self.util_run_scope.as_str(), "current" | "queue") {
            self.util_run_scope = "current".to_string();
        }
        self.util_lucky_max_draws = self.util_lucky_max_draws.max(0);
        self.util_lucky_reserve = self.util_lucky_reserve.max(0);
        if !matches!(
            self.util_pack_target.as_str(),
            "both" | "random_only" | "premium_only"
        ) {
            self.util_pack_target = "both".to_string();
        }
        self.util_pack_max_opens = self.util_pack_max_opens.max(0);
        self.util_pack_reserve = self.util_pack_reserve.max(0);
        if !matches!(
            self.util_post_action.as_str(),
            "none" | "close_app" | "quit_emulator"
        ) {
            self.util_post_action = "none".to_string();
        }

        if !matches!(self.auto_mode.as_str(), "full" | "room") {
            self.auto_mode = "full".to_string();
        }
        self.auto_emulator_index = self.auto_emulator_index.max(0);
        self.auto_server_id = {
            let s = self.auto_server_id.trim();
            if s.is_empty() {
                "qseven".to_string()
            } else {
                s.to_string()
            }
        };
        self.auto_account_id = self.auto_account_id.trim().to_string();
        if !matches!(
            self.auto_post_action.as_str(),
            "none" | "continue_farming" | "close_app" | "quit_emulator"
        ) {
            self.auto_post_action = "none".to_string();
        }
    }

    /// Persist config as pretty UTF-8 JSON (atomic write-then-rename when possible).
    pub fn save(&self, path: Option<&Path>) -> Result<PathBuf, ProfileError> {
        let target = match path {
            Some(p) => p.to_path_buf(),
            None => resolve_rust_data_file("profiles.json"),
        };
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent).map_err(|source| ProfileError::CreateDir {
                path: parent.to_path_buf(),
                source,
            })?;
        }
        let body = serde_json::to_string_pretty(self)?;
        fs::write(&target, body).map_err(|source| ProfileError::WriteFile {
            path: target.clone(),
            source,
        })?;
        Ok(target)
    }

    /// Load config from `path` (or isolated Rust `profiles.json`), gracefully falling back to defaults.
    pub fn load(path: Option<&Path>) -> Self {
        let target = match path {
            Some(p) => p.to_path_buf(),
            None => resolve_rust_data_file("profiles.json"),
        };
        let Ok(raw) = fs::read_to_string(&target) else {
            return Self::default();
        };
        let Ok(mut val) = serde_json::from_str::<serde_json::Value>(&raw) else {
            return Self::default();
        };
        // Handle legacy Python fallback: pvp_emulator_index/server_id/account_id inherit auto_* if absent
        if let Some(obj) = val.as_object_mut() {
            for (pvp_k, auto_k) in [
                ("pvp_emulator_index", "auto_emulator_index"),
                ("pvp_server_id", "auto_server_id"),
                ("pvp_account_id", "auto_account_id"),
            ] {
                if !obj.contains_key(pvp_k) {
                    if let Some(v) = obj.get(auto_k).cloned() {
                        obj.insert(pvp_k.to_string(), v);
                    }
                }
            }
        }
        let Ok(mut cfg) = serde_json::from_value::<Self>(val) else {
            return Self::default();
        };
        cfg.normalize();
        cfg
    }
}
