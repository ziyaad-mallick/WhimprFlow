//! Durable JSON persistence for the small on-disk stores (settings, dictionary,
//! stats). One helper pair so all three behave identically.
//!
//! Two guarantees the plain `fs::write` + `unwrap_or_default()` pattern did not
//! give us:
//!
//! 1. **A save never truncates the last good file.** The bytes go to a temp file
//!    beside the target and are renamed over it, so an interrupted write leaves
//!    the previous file intact instead of a half-written one. `stats.json` is
//!    rewritten in full after *every* dictation, which is the moment most likely
//!    to be interrupted.
//! 2. **An unreadable file is never silently discarded.** Losing a dictionary the
//!    user spent weeks teaching — with no message, because a parse error and a
//!    first run were indistinguishable — is worse than starting empty and saying
//!    so. The bad file is moved aside as `<name>.corrupt` so it can be recovered.

use std::path::{Path, PathBuf};

/// Serialize `value` as pretty JSON and replace `path` with it atomically.
///
/// Creates the parent directory if needed. On any failure the existing file at
/// `path` is left exactly as it was.
pub fn save_json<T: serde::Serialize>(path: &Path, value: &T) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    // Serialize before touching the filesystem: a value that cannot be encoded
    // must not cost us the old file. (The previous code wrote `unwrap_or_default()`
    // here, i.e. an empty file.)
    let json = serde_json::to_vec_pretty(value)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;

    let tmp = sibling(path, ".tmp");
    // Scope the handle so it is closed before the rename — Windows refuses to
    // rename over a path whose handle is still open.
    {
        use std::io::Write;
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(&json)?;
        f.sync_all()?;
    }
    std::fs::rename(&tmp, path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        e
    })
}

/// Load JSON from `path`, falling back to `T::default()`.
///
/// A missing file is the normal first-run case and is silent. A file that exists
/// but cannot be read or parsed is reported on stderr (matching how the rest of
/// the app logs) and, when it is a parse failure, moved aside rather than
/// overwritten by the next save.
pub fn load_json<T: serde::de::DeserializeOwned + Default>(path: &Path) -> T {
    let raw = match std::fs::read_to_string(path) {
        Ok(raw) => raw,
        Err(e) => {
            if e.kind() != std::io::ErrorKind::NotFound {
                eprintln!("[whimpr] could not read {} ({e}) — using defaults", path.display());
            }
            return T::default();
        }
    };
    match serde_json::from_str(&raw) {
        Ok(value) => value,
        Err(e) => {
            let kept = quarantine_path(path);
            let moved = std::fs::rename(path, &kept).is_ok();
            eprintln!(
                "[whimpr] {} is not valid JSON ({e}) — starting from defaults; {}",
                path.display(),
                if moved {
                    format!("the unreadable file is kept at {}", kept.display())
                } else {
                    "it could not be moved aside".to_string()
                }
            );
            T::default()
        }
    }
}

/// Where to move a file that could not be parsed.
///
/// Never reuses a name. Quarantining to a fixed `<name>.corrupt` means a second
/// corruption overwrites the evidence from the first, and the first is the one that
/// held the user's real data — the second was written by us after we had already
/// fallen back to defaults.
fn quarantine_path(path: &Path) -> PathBuf {
    let first = sibling(path, ".corrupt");
    if !first.exists() {
        return first;
    }
    for n in 2..100u32 {
        let candidate = sibling(path, &format!(".corrupt.{n}"));
        if !candidate.exists() {
            return candidate;
        }
    }
    // A hundred quarantined copies means something is very wrong; stop making files.
    first
}

/// `path` with `suffix` appended to its file name (`stats.json` → `stats.json.tmp`).
fn sibling(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.file_name().map(|n| n.to_os_string()).unwrap_or_default();
    name.push(suffix);
    path.with_file_name(name)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};

    static N: AtomicU32 = AtomicU32::new(0);

    /// A unique empty directory under the OS temp dir, removed by [`TempDir::drop`].
    struct TempDir(PathBuf);
    impl TempDir {
        fn new() -> Self {
            let dir = std::env::temp_dir().join(format!(
                "whimpr-persist-{}-{}",
                std::process::id(),
                N.fetch_add(1, Ordering::SeqCst)
            ));
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
        fn join(&self, name: &str) -> PathBuf {
            self.0.join(name)
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[derive(Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
    struct Doc {
        n: u32,
        s: String,
    }

    #[test]
    fn round_trips_and_leaves_no_temp_file() {
        let dir = TempDir::new();
        let path = dir.join("doc.json");
        let doc = Doc { n: 7, s: "seven".into() };
        save_json(&path, &doc).unwrap();
        assert_eq!(load_json::<Doc>(&path), doc);
        assert!(!path.with_file_name("doc.json.tmp").exists());
    }

    #[test]
    fn save_replaces_the_previous_contents() {
        let dir = TempDir::new();
        let path = dir.join("doc.json");
        save_json(&path, &Doc { n: 1, s: "one".into() }).unwrap();
        save_json(&path, &Doc { n: 2, s: "two".into() }).unwrap();
        assert_eq!(load_json::<Doc>(&path), Doc { n: 2, s: "two".into() });
    }

    #[test]
    fn save_creates_missing_parent_dirs() {
        let dir = TempDir::new();
        let path = dir.join("nested").join("deeper").join("doc.json");
        save_json(&path, &Doc::default()).unwrap();
        assert!(path.exists());
    }

    #[test]
    fn missing_file_is_a_silent_default_and_is_not_quarantined() {
        let dir = TempDir::new();
        let path = dir.join("absent.json");
        assert_eq!(load_json::<Doc>(&path), Doc::default());
        assert!(!path.with_file_name("absent.json.corrupt").exists());
    }

    #[test]
    fn a_second_corruption_does_not_overwrite_the_first() {
        // The first quarantined copy is the one holding the user's real data; the
        // second was written by us after we had already fallen back to defaults.
        let dir = TempDir::new();
        let path = dir.join("doc.json");

        std::fs::write(&path, "first bad copy").unwrap();
        let _: Doc = load_json(&path);
        std::fs::write(&path, "second bad copy").unwrap();
        let _: Doc = load_json(&path);

        assert_eq!(
            std::fs::read_to_string(path.with_file_name("doc.json.corrupt")).unwrap(),
            "first bad copy"
        );
        assert_eq!(
            std::fs::read_to_string(path.with_file_name("doc.json.corrupt.2")).unwrap(),
            "second bad copy"
        );
    }

    #[test]
    fn corrupt_file_is_kept_aside_instead_of_being_lost() {
        let dir = TempDir::new();
        let path = dir.join("doc.json");
        // A save interrupted by the old non-atomic write looked like this.
        std::fs::write(&path, "{\"n\": 7, \"s\": \"sev").unwrap();

        assert_eq!(load_json::<Doc>(&path), Doc::default());

        let kept = path.with_file_name("doc.json.corrupt");
        assert!(kept.exists(), "the unreadable file must survive for recovery");
        assert_eq!(std::fs::read_to_string(&kept).unwrap(), "{\"n\": 7, \"s\": \"sev");
        // And it is out of the way, so the next save starts clean.
        assert!(!path.exists());
    }
}
