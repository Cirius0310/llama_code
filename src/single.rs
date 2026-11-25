//! One window per configuration: launching the app again brings the running
//! window to the front instead of starting a second copy.
//!
//! The first instance listens on a Unix socket (named after the config file, so
//! separate configs, e.g. tests, don't interfere); later launches send it
//! `activate` and exit.

use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::PathBuf;
use std::time::Duration;

pub enum Instance {
    /// We are the running app; the listener receives activation requests.
    Primary(UnixListener),
    /// Another instance is running and was asked to show itself.
    Forwarded,
}

pub fn socket_path() -> PathBuf {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    crate::config::config_path().hash(&mut h);
    dirs::runtime_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join(format!("llama-code-{:016x}.sock", h.finish()))
}

/// Ask the running instance connected on `s` to come to the front; true if it
/// confirmed in time.
fn activate(mut s: UnixStream) -> bool {
    let _ = s.set_read_timeout(Some(Duration::from_secs(3)));
    if s.write_all(b"activate\n").is_err() {
        return false;
    }
    let mut line = String::new();
    BufReader::new(s).read_line(&mut line).is_ok() && line.trim() == "ok"
}

pub fn acquire() -> std::io::Result<Instance> {
    acquire_at(&socket_path())
}

pub fn acquire_at(path: &std::path::Path) -> std::io::Result<Instance> {
    use std::io::ErrorKind;
    match UnixStream::connect(path) {
        // Someone is listening. A busy primary may answer late or not at all, but
        // it is running: never take its socket away (a second window would follow).
        Ok(s) => {
            if !activate(s) {
                eprintln!("note: the running Llama Code did not confirm the activation");
            }
            Ok(Instance::Forwarded)
        }
        // Nobody listens: the socket is stale (the app crashed or was killed).
        Err(e) if matches!(e.kind(), ErrorKind::ConnectionRefused | ErrorKind::NotFound) => {
            let _ = std::fs::remove_file(path);
            UnixListener::bind(path).map(Instance::Primary)
        }
        // Anything else (e.g. permissions): leave the file alone.
        Err(_) => UnixListener::bind(path).map(Instance::Primary),
    }
}

/// Answer one activation request; true if it asked us to show the window.
pub async fn serve_one(stream: tokio::net::UnixStream) -> bool {
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt};
    let mut reader = tokio::io::BufReader::new(stream);
    let mut line = String::new();
    if reader.read_line(&mut line).await.is_err() || line.trim() != "activate" {
        return false;
    }
    let _ = reader.get_mut().write_all(b"ok\n").await;
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn second_launch_is_forwarded() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("app.sock");
        // A stale socket file from a crashed run doesn't block startup.
        std::fs::write(&p, b"").unwrap();
        let Instance::Primary(listener) = acquire_at(&p).unwrap() else {
            panic!("first launch must be primary");
        };
        listener.set_nonblocking(true).unwrap();
        let listener = tokio::net::UnixListener::from_std(listener).unwrap();
        let server = tokio::spawn(async move {
            let (s, _) = listener.accept().await.unwrap();
            serve_one(s).await
        });
        let p2 = p.clone();
        let second = tokio::task::spawn_blocking(move || acquire_at(&p2).unwrap())
            .await
            .unwrap();
        assert!(matches!(second, Instance::Forwarded));
        assert!(server.await.unwrap(), "primary saw the activation");
    }

    #[test]
    fn slow_primary_keeps_its_socket() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("app.sock");
        let Instance::Primary(listener) = acquire_at(&p).unwrap() else {
            panic!("first launch must be primary");
        };
        // The primary never answers (busy): the second launch still forwards and
        // the primary's socket stays in place.
        assert!(matches!(acquire_at(&p).unwrap(), Instance::Forwarded));
        assert!(p.exists());
        drop(listener);
    }
}
