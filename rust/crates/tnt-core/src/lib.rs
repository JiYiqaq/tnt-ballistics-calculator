//! Pure-Rust core domain library for TNT Ballistics Calculator.
//!
//! Contains zero OS/GUI dependencies so physics, calibration, configuration, and server
//! manifests can be tested deterministically against the Python `v2.17.2` golden baseline.

pub mod calibration;
pub mod physics;
pub mod profiles;
pub mod reference_table;
pub mod server_registry;
pub mod version;
