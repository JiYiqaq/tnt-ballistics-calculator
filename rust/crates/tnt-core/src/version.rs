//! Single source of truth for the pure-Rust TNT Ballistics Calculator version and metadata.

/// Application semantic version sourced from Cargo workspace `Cargo.toml`.
pub const APP_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Historical Python parity baseline verified by offline golden tests (`rust/golden/`).
pub const PYTHON_PARITY_BASELINE: &str = "2.17.2";

/// User-facing display title.
pub const APP_DISPLAY_NAME: &str = "TNT 弹道计算器";

/// Persistent user-data folder under `%LOCALAPPDATA%` (kept stable across v0.x -> v3.x upgrades).
pub const RUST_USER_DATA_DIR_NAME: &str = "TNTBallisticsCalculatorRust";
