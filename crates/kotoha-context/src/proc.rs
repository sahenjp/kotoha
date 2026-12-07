//! Bounded child-process helpers for optional desktop integrations.
//!
//! Desktop probes (`hyprctl`, `wl-paste`) are strictly best-effort: a missing
//! binary, a non-zero exit status or a slow compositor degrades to `None`
//! instead of blocking the input method.

use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Runs `program args` and returns stdout, or `None` on any failure.
///
/// The child is polled until `timeout` elapses, then killed, so a wedged
/// compositor can never stall a keystroke.
pub(crate) fn run_capture(program: &str, args: &[&str], timeout: Duration) -> Option<String> {
    let mut child = Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    let deadline = Instant::now() + timeout;
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return None;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    }
    let output = child.wait_with_output().ok()?;
    if !output.status.success() {
        return None;
    }
    String::from_utf8(output.stdout).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_binary_degrades_to_none() {
        assert!(
            run_capture(
                "kotoha-context-definitely-missing-binary",
                &[],
                Duration::from_millis(50)
            )
            .is_none()
        );
    }

    #[test]
    fn failing_command_degrades_to_none() {
        assert!(run_capture("false", &[], Duration::from_millis(200)).is_none());
    }

    #[test]
    fn successful_command_returns_stdout() {
        let output = run_capture("printf", &["ok"], Duration::from_millis(500));
        assert_eq!(output.as_deref(), Some("ok"));
    }
}
