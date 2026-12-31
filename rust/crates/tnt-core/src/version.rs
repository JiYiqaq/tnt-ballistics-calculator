//! Single source of truth for the pure-Rust TNT Ballistics Calculator version and metadata.

/// Rust crate/application version (independent from Python `tnt_calc/version.py`).
pub const APP_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Python baseline version that this Rust core maintains parity with.
pub const PYTHON_PARITY_BASELINE: &str = "2.17.2";

/// User-facing display title.
pub const APP_DISPLAY_NAME: &str = "TNT 弹道计算器 (Rust)";

/// Isolated persistent user-data folder under `%LOCALAPPDATA%` so Rust never collides with Python.
pub const RUST_USER_DATA_DIR_NAME: &str = "TNTBallisticsCalculatorRust";
