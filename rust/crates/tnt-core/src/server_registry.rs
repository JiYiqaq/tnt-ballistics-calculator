//! Extensible private-server manifest registry and package classification.

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::profiles::resolve_rust_data_file;

pub const BUILTIN_SERVER_QSEVEN: &str = "qseven";
pub const BUILTIN_SERVER_NOT_TNT: &str = "not_tnt";

/// Packages belonging to emulator system utilities excluded from unknown-game discovery.
pub const IGNORED_THIRD_PARTY_PACKAGES: &[&str] = &[
    "com.android.adbkeyboard",
    "com.bignox.app.store.hd",
    "com.bluestacks.appmart",
    "com.flydigi.gamecenter",
    "com.ldmnq.launcher3",
    "com.mumu.launcher",
    "com.mumu.store",
];

/// Persistence errors for `automation_state.json`.
#[derive(Debug, Error)]
pub enum RegistryError {
    #[error("无法创建状态目录 {path}: {source}")]
    CreateDir {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("无法写入私服注册表 {path}: {source}")]
    WriteFile {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("序列化私服注册表失败: {0}")]
    Serialize(#[from] serde_json::Error),
}

/// One pre-battle equipment/talisman/weapon requirement for a server.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct EquipmentRule {
    pub key: String,
    pub label: String,
    pub slot_category: String,
    pub enabled: bool,
    pub template_relpath: String,
}

impl Default for EquipmentRule {
    fn default() -> Self {
        Self {
            key: String::new(),
            label: String::new(),
            slot_category: "equipment".to_string(),
            enabled: true,
            template_relpath: String::new(),
        }
    }
}

/// Normalized `[0..1]` 16:9 coordinates for splash gate and login card widgets.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ServerLoginLayout {
    pub exit_report_continue_xy: [f64; 2],
    pub splash_start_xy: [f64; 2],
    pub username_box_xy: [f64; 2],
    pub password_box_xy: [f64; 2],
    pub login_btn_xy: [f64; 2],
}

impl Default for ServerLoginLayout {
    fn default() -> Self {
        Self {
            exit_report_continue_xy: [0.824, 0.935],
            splash_start_xy: [0.514, 0.869],
            username_box_xy: [0.620, 0.503],
            password_box_xy: [0.500, 0.590],
            login_btn_xy: [0.500, 0.677],
        }
    }
}

/// Normalized `[0..1]` 16:9 navigation coordinates for Main City, Bag, and Arena Hall.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ServerNavLayout {
    pub dock_bag_xy: [f64; 2],
    pub room_dock_bag_xy: [f64; 2],
    pub dock_return_city_xy: [f64; 2],
    pub city_signin_book_xy: [f64; 2],
    pub signin_claim_btn_xy: [f64; 2],
    pub signin_close_x_xy: [f64; 2],
    pub city_arena_hall_xy: [f64; 2],
    pub hall_arena_card_xy: [f64; 2],
    pub hall_create_room_xy: [f64; 2],
    pub create_room_1v1_xy: [f64; 2],
    pub create_room_random_xy: [f64; 2],
    pub hall_confirm_create_xy: [f64; 2],
}

impl Default for ServerNavLayout {
    fn default() -> Self {
        Self {
            dock_bag_xy: [0.615, 0.938],
            room_dock_bag_xy: [0.755, 0.945],
            dock_return_city_xy: [0.941, 0.940],
            city_signin_book_xy: [0.581, 0.073],
            signin_claim_btn_xy: [0.501, 0.821],
            signin_close_x_xy: [0.659, 0.170],
            city_arena_hall_xy: [0.545, 0.500],
            hall_arena_card_xy: [0.365, 0.345],
            hall_create_room_xy: [0.604, 0.785],
            create_room_1v1_xy: [0.436, 0.483],
            create_room_random_xy: [0.436, 0.550],
            hall_confirm_create_xy: [0.455, 0.642],
        }
    }
}

/// Complete adapter specification for one TNT private server client.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ServerManifest {
    pub server_id: String,
    pub name: String,
    pub package_name: String,
    pub launcher_component: String,
    pub daily_match_quota: u32,
    pub drop_summary: String,
    pub physics_profile: String,
    pub login_layout: ServerLoginLayout,
    pub nav_layout: ServerNavLayout,
    pub required_equipments: Vec<EquipmentRule>,
    pub builtin: bool,
}

impl Default for ServerManifest {
    fn default() -> Self {
        Self {
            server_id: String::new(),
            name: String::new(),
            package_name: String::new(),
            launcher_component: String::new(),
            daily_match_quota: 15,
            drop_summary: String::new(),
            physics_profile: "TNT 原版标准 · 2.5风=1° (1屏=12距)".to_string(),
            login_layout: ServerLoginLayout::default(),
            nav_layout: ServerNavLayout::default(),
            required_equipments: Vec::new(),
            builtin: false,
        }
    }
}

/// Return built-in private server adapters for TNT Q-Seven and 这不是TNT.
pub fn build_builtin_servers() -> Vec<ServerManifest> {
    vec![
        ServerManifest {
            server_id: BUILTIN_SERVER_QSEVEN.to_string(),
            name: "TNT Q-Seven (Q7服)".to_string(),
            package_name: "com.qsevenstar.game.u50".to_string(),
            launcher_component:
                "com.qsevenstar.game.u50/com.qsevenstar.game.tnt.ExitReportActivity".to_string(),
            daily_match_quota: 15,
            drop_summary: "每日 15 镜片 + 15 蔚蓝之星".to_string(),
            physics_profile: "TNT Q-Seven（私服可标定档）".to_string(),
            login_layout: ServerLoginLayout::default(),
            nav_layout: ServerNavLayout::default(),
            required_equipments: vec![
                EquipmentRule {
                    key: "forbidden_blood_chalice".to_string(),
                    label: "禁忌血杯（扣血宝物）".to_string(),
                    slot_category: "talisman".to_string(),
                    enabled: true,
                    template_relpath: "assets/templates/common/chalice_icon_raw.png".to_string(),
                },
                EquipmentRule {
                    key: "handheld_weapon".to_string(),
                    label: "手持类武器（神枪手前置）".to_string(),
                    slot_category: "weapon".to_string(),
                    enabled: true,
                    template_relpath: String::new(),
                },
                EquipmentRule {
                    key: "monocle_lens".to_string(),
                    label: "镜片（对局掉落装）".to_string(),
                    slot_category: "equipment".to_string(),
                    enabled: true,
                    template_relpath: String::new(),
                },
                EquipmentRule {
                    key: "azure_star".to_string(),
                    label: "蔚蓝之星（Q7专属掉落装）".to_string(),
                    slot_category: "equipment".to_string(),
                    enabled: true,
                    template_relpath: String::new(),
                },
            ],
            builtin: true,
        },
        ServerManifest {
            server_id: BUILTIN_SERVER_NOT_TNT.to_string(),
            name: "这不是TNT".to_string(),
            package_name: "com.grapefruit.game.tnt".to_string(),
            launcher_component: "com.grapefruit.game.tnt/.Activity".to_string(),
            daily_match_quota: 15,
            drop_summary: "每日 15 镜片".to_string(),
            physics_profile: "这不是TNT（私服可标定档）".to_string(),
            login_layout: ServerLoginLayout::default(),
            nav_layout: ServerNavLayout::default(),
            required_equipments: vec![
                EquipmentRule {
                    key: "forbidden_blood_chalice".to_string(),
                    label: "禁忌血杯（扣血宝物）".to_string(),
                    slot_category: "talisman".to_string(),
                    enabled: true,
                    template_relpath: "assets/templates/common/chalice_icon_raw.png".to_string(),
                },
                EquipmentRule {
                    key: "handheld_weapon".to_string(),
                    label: "手持类武器（神枪手前置）".to_string(),
                    slot_category: "weapon".to_string(),
                    enabled: true,
                    template_relpath: String::new(),
                },
                EquipmentRule {
                    key: "monocle_lens".to_string(),
                    label: "镜片（对局掉落装）".to_string(),
                    slot_category: "equipment".to_string(),
                    enabled: true,
                    template_relpath: String::new(),
                },
            ],
            builtin: true,
        },
    ]
}

#[derive(Debug, Serialize, Deserialize)]
struct PersistedRegistryPayload {
    #[serde(default)]
    servers: Vec<ServerManifest>,
    #[serde(default)]
    scanned_packages: BTreeMap<String, Vec<String>>,
}

/// Persistent registry of private servers and cached per-instance APK scan results.
#[derive(Debug, Clone)]
pub struct ServerRegistry {
    pub path: PathBuf,
    pub servers: Vec<ServerManifest>,
    pub scanned_packages: BTreeMap<String, Vec<String>>,
}

impl ServerRegistry {
    pub fn new(path: Option<PathBuf>) -> Self {
        Self {
            path: path.unwrap_or_else(|| resolve_rust_data_file("automation_state.json")),
            servers: build_builtin_servers(),
            scanned_packages: BTreeMap::new(),
        }
    }

    pub fn list_servers(&self) -> &[ServerManifest] {
        &self.servers
    }

    pub fn get_server(&self, server_id: &str) -> Option<&ServerManifest> {
        self.servers.iter().find(|s| s.server_id == server_id)
    }

    pub fn find_by_package(&self, package_name: &str) -> Option<&ServerManifest> {
        let pkg = package_name.trim();
        self.servers.iter().find(|s| s.package_name == pkg)
    }

    pub fn upsert_server(&mut self, manifest: ServerManifest) {
        if let Some(existing) = self
            .servers
            .iter_mut()
            .find(|s| s.server_id == manifest.server_id)
        {
            *existing = manifest;
        } else {
            self.servers.push(manifest);
        }
    }

    pub fn delete_server(&mut self, server_id: &str) -> bool {
        if let Some(idx) = self
            .servers
            .iter()
            .position(|s| s.server_id == server_id && !s.builtin)
        {
            self.servers.remove(idx);
            return true;
        }
        false
    }

    pub fn record_scanned_packages(&mut self, instance_key: &str, packages: &[String]) {
        let mut cleaned = Vec::new();
        let mut seen = HashSet::new();
        for p in packages {
            let ps = p.trim();
            if !ps.is_empty()
                && !IGNORED_THIRD_PARTY_PACKAGES.contains(&ps)
                && seen.insert(ps.to_string())
            {
                cleaned.push(ps.to_string());
            }
        }
        self.scanned_packages
            .insert(instance_key.to_string(), cleaned);
    }

    pub fn installed_servers_for_instance(&self, instance_key: &str) -> Vec<&ServerManifest> {
        let Some(pkgs) = self.scanned_packages.get(instance_key) else {
            return Vec::new();
        };
        let pkg_set: HashSet<&str> = pkgs.iter().map(String::as_str).collect();
        self.servers
            .iter()
            .filter(|s| pkg_set.contains(s.package_name.as_str()))
            .collect()
    }

    pub fn unregistered_packages_for_instance(&self, instance_key: &str) -> Vec<String> {
        let Some(pkgs) = self.scanned_packages.get(instance_key) else {
            return Vec::new();
        };
        let known: HashSet<&str> = self
            .servers
            .iter()
            .map(|s| s.package_name.as_str())
            .collect();
        pkgs.iter()
            .filter(|p| {
                let s = p.as_str();
                !known.contains(s) && !IGNORED_THIRD_PARTY_PACKAGES.contains(&s)
            })
            .cloned()
            .collect()
    }

    pub fn save(&self) -> Result<(), RegistryError> {
        if let Some(parent) = self.path.parent() {
            fs::create_dir_all(parent).map_err(|source| RegistryError::CreateDir {
                path: parent.to_path_buf(),
                source,
            })?;
        }
        let payload = PersistedRegistryPayload {
            servers: self.servers.clone(),
            scanned_packages: self.scanned_packages.clone(),
        };
        let body = serde_json::to_string_pretty(&payload)?;
        fs::write(&self.path, body).map_err(|source| RegistryError::WriteFile {
            path: self.path.clone(),
            source,
        })?;
        Ok(())
    }

    pub fn load(path: Option<&Path>) -> Self {
        let target = match path {
            Some(p) => p.to_path_buf(),
            None => resolve_rust_data_file("automation_state.json"),
        };
        let builtins = build_builtin_servers();
        let Ok(raw) = fs::read_to_string(&target) else {
            return Self {
                path: target,
                servers: builtins,
                scanned_packages: BTreeMap::new(),
            };
        };
        let Ok(payload) = serde_json::from_str::<PersistedRegistryPayload>(&raw) else {
            return Self {
                path: target,
                servers: builtins,
                scanned_packages: BTreeMap::new(),
            };
        };

        let mut by_id: BTreeMap<String, ServerManifest> = BTreeMap::new();
        let mut order: Vec<String> = Vec::new();
        for mut s in payload.servers {
            s.server_id = s.server_id.trim().to_string();
            if s.server_id.is_empty() {
                continue;
            }
            if s.name.trim().is_empty() {
                s.name = s.server_id.clone();
            }
            if !by_id.contains_key(&s.server_id) {
                order.push(s.server_id.clone());
            }
            by_id.insert(s.server_id.clone(), s);
        }

        let mut merged = Vec::new();
        for b in builtins {
            if let Some(mut saved_b) = by_id.remove(&b.server_id) {
                saved_b.builtin = true;
                // Migrate legacy Phase-1 default return-to-city coordinate (0.943, 0.946) -> (0.941, 0.940)
                if (saved_b.nav_layout.dock_return_city_xy[0] - 0.943).abs() < 1e-4
                    && (saved_b.nav_layout.dock_return_city_xy[1] - 0.946).abs() < 1e-4
                {
                    saved_b.nav_layout.dock_return_city_xy = b.nav_layout.dock_return_city_xy;
                }
                merged.push(saved_b);
            } else {
                merged.push(b);
            }
        }
        for sid in order {
            if let Some(extra) = by_id.remove(&sid) {
                merged.push(extra);
            }
        }

        Self {
            path: target,
            servers: merged,
            scanned_packages: payload.scanned_packages,
        }
    }
}
