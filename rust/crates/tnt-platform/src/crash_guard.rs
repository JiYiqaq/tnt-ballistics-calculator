//! Panic forensics and bounded crash-log lifecycle with 1 MB disk-safety cap.

use std::backtrace::Backtrace;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use chrono::Local;
use tnt_core::profiles::get_rust_user_data_dir;
use tnt_core::version::{APP_VERSION, PYTHON_PARITY_BASELINE};

const MAX_EXISTING_LOG_BYTES: u64 = 1_048_576;
const TRUNCATE_TAIL_BYTES: usize = 524_288;
const RUNTIME_CAP_BYTES: usize = 1_048_576;

/// Open `battle_logs/crash.log` inside the isolated Rust data dir (or explicit `log_path`),
/// emit a version-stamped session header, and optionally install a global panic hook.
pub fn install_crash_handlers(
    log_path: Option<&Path>,
    install_global_hook: bool,
) -> std::io::Result<PathBuf> {
    let target = match log_path {
        Some(p) => p.to_path_buf(),
        None => get_rust_user_data_dir().join("battle_logs").join("crash.log"),
    };
    if let Some(parent) = target.parent() {
        fs::create_dir_all(parent)?;
    }

    if let Ok(meta) = fs::metadata(&target) {
        if meta.len() > MAX_EXISTING_LOG_BYTES {
            if let Ok(bytes) = fs::read(&target) {
                let start = bytes.len().saturating_sub(TRUNCATE_TAIL_BYTES);
                let tail = &bytes[start..];
                let slice = match tail.iter().position(|&b| b == b'\n') {
                    Some(nl) => &tail[nl + 1..],
                    None => tail,
                };
                let _ = fs::write(&target, slice);
            }
        }
    }

    let mut fh = OpenOptions::new().create(true).append(true).open(&target)?;
    let ts = Local::now().format("%Y-%m-%d %H:%M:%S");
    let pid = std::process::id();
    writeln!(
        fh,
        "\n=== Session start {ts} | App=v{APP_VERSION} (parity v{PYTHON_PARITY_BASELINE}) | PID={pid} | Runtime=Rust ==="
    )?;
    fh.flush()?;

    if install_global_hook {
        let log_file = Arc::new(Mutex::new(fh));
        let written = Arc::new(AtomicUsize::new(0));
        let cap_notified = Arc::new(AtomicBool::new(false));
        let prev_hook = std::panic::take_hook();

        std::panic::set_hook(Box::new(move |info| {
            let now = Local::now().format("%Y-%m-%d %H:%M:%S");
            let thread = std::thread::current();
            let tname = thread.name().unwrap_or("unnamed");
            let bt = Backtrace::force_capture();
            let block = format!("\n[UNCAUGHT PANIC {now} | thread={tname}]\n{info}\n{bt}\n");
            let block_len = block.len();

            if let Ok(mut guard) = log_file.lock() {
                let cur = written.load(Ordering::Relaxed);
                if cur >= RUNTIME_CAP_BYTES {
                    if !cap_notified.swap(true, Ordering::Relaxed) {
                        let _ = writeln!(
                            guard,
                            "\n[crash.log runtime 1 MB safety cap reached; further panics muted]"
                        );
                        let _ = guard.flush();
                    }
                } else {
                    let _ = guard.write_all(block.as_bytes());
                    let _ = guard.flush();
                    written.fetch_add(block_len, Ordering::Relaxed);
                }
            }
            prev_hook(info);
        }));
    }

    Ok(target)
}
