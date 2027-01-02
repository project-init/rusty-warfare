//! Cross-platform standalone asset discovery for `rw-headless` (`mods/` and `maps/`).
//!
//! Resolution priority (matching `rw-client`'s `paths.rs`, with explicit CLI/MCP arg first):
//! 1. Explicit argument (`--mods-dir` / `--maps-dir` or MCP `mods_dir` / `maps_dir`)
//! 2. `RW_MODS_DIR` / `RW_MAPS_DIR` environment override
//! 3. Current working directory (`./mods`, `./maps`)
//! 4. Next to the running executable (`<exe_dir>/mods`, `<exe_dir>/maps`)
//! 5. Unix FHS install layout (`<exe_dir>/../share/rusty-warfare/{mods,maps}`, plus
//!    `/usr/local/share/rusty-warfare/{mods,maps}` and `/usr/share/rusty-warfare/{mods,maps}` on Unix)
//! 6. Development workspace parent fallback (`../{mods,maps}`, `../../{mods,maps}`)

use std::backtrace::Backtrace;
use std::env;
use std::ffi::OsString;
use std::fs;
use std::io::{self, Write as _};
use std::panic::PanicHookInfo;
use std::path::{Component, Path, PathBuf};
use std::sync::Once;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static HEADLESS_CRASH_LOG_SEQ: AtomicU64 = AtomicU64::new(0);

/// Returns the non-empty `RW_MODS_DIR` environment variable as a [`PathBuf`], if set.
#[must_use]
pub fn env_mods_dir() -> Option<PathBuf> {
    env_non_empty("RW_MODS_DIR")
}

/// Returns the non-empty `RW_MAPS_DIR` environment variable as a [`PathBuf`], if set.
#[must_use]
pub fn env_maps_dir() -> Option<PathBuf> {
    env_non_empty("RW_MAPS_DIR")
}

/// Discovers the highest-priority `maps/` directory (preferring one containing `.tmx` maps).
#[must_use]
pub fn discover_maps_dir(explicit_dir: Option<&Path>) -> Option<PathBuf> {
    let env_override = env_maps_dir();
    let cwd = env::current_dir().ok();
    let exe_dir = current_exe_dir();
    discover_maps_dir_with(
        explicit_dir,
        env_override.as_deref(),
        cwd.as_deref(),
        exe_dir.as_deref(),
        true,
    )
}

/// Discovers the highest-priority `mods/` directory containing a valid mod package (`mod.toml`).
#[must_use]
pub fn discover_mods_dir(explicit_dir: Option<&Path>) -> Option<PathBuf> {
    let env_override = env_mods_dir();
    let cwd = env::current_dir().ok();
    let exe_dir = current_exe_dir();
    discover_mods_dir_with(
        explicit_dir,
        env_override.as_deref(),
        cwd.as_deref(),
        exe_dir.as_deref(),
        true,
    )
}

/// Resolves the `mods/` path used by `validate_assets`, honoring explicit arg -> `RW_MODS_DIR` ->
/// standalone auto-discovery -> `"mods"` fallback so invalid explicit/env paths report clearly.
#[must_use]
pub fn resolve_validate_mods_dir(explicit_dir: Option<&str>) -> PathBuf {
    explicit_dir
        .map(PathBuf::from)
        .or_else(env_mods_dir)
        .or_else(|| discover_mods_dir(None))
        .unwrap_or_else(|| PathBuf::from("mods"))
}

/// Resolves the `maps/` path used by `validate_assets`, honoring explicit arg -> `RW_MAPS_DIR` ->
/// standalone auto-discovery -> `"maps"` fallback so invalid explicit/env paths report clearly.
#[must_use]
pub fn resolve_validate_maps_dir(explicit_dir: Option<&str>) -> PathBuf {
    explicit_dir
        .map(PathBuf::from)
        .or_else(env_maps_dir)
        .or_else(|| discover_maps_dir(None))
        .unwrap_or_else(|| PathBuf::from("maps"))
}

/// Returns the standard OS user data directory for Rusty Warfare (`RW_DATA_DIR`,
/// `$XDG_DATA_HOME/rusty-warfare`, `~/.local/share/rusty-warfare`, macOS Application Support,
/// or Windows `%APPDATA%\rusty-warfare`).
#[must_use]
pub fn user_data_dir() -> Option<PathBuf> {
    if let Some(custom) = env_non_empty("RW_DATA_DIR") {
        return Some(custom);
    }

    #[cfg(target_os = "windows")]
    {
        if let Some(appdata) = env_non_empty("APPDATA") {
            return Some(appdata.join("rusty-warfare"));
        }
        if let Some(profile) = env_non_empty("USERPROFILE") {
            return Some(
                profile
                    .join("AppData")
                    .join("Roaming")
                    .join("rusty-warfare"),
            );
        }
    }

    #[cfg(target_os = "macos")]
    {
        if let Some(home) = env_non_empty("HOME") {
            return Some(
                home.join("Library")
                    .join("Application Support")
                    .join("rusty-warfare"),
            );
        }
    }

    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        if let Some(xdg) = env_non_empty("XDG_DATA_HOME") {
            return Some(xdg.join("rusty-warfare"));
        }
        if let Some(home) = env_non_empty("HOME") {
            return Some(home.join(".local").join("share").join("rusty-warfare"));
        }
    }

    None
}

/// Returns the crash-log directory for `rw-headless` (`<user_data_dir>/crashes`, falling back
/// to `.rusty-warfare/crashes` when no OS user-data directory can be resolved).
#[must_use]
pub fn headless_crashes_dir() -> PathBuf {
    user_data_dir()
        .unwrap_or_else(|| PathBuf::from(".rusty-warfare"))
        .join("crashes")
}

/// Formats a structured human-readable crash report for `crashes/headless-crash-<unix_secs>-<pid>-<seq>.log`.
#[must_use]
pub fn format_headless_crash_report(
    unix_secs: u64,
    message: &str,
    location: Option<&str>,
    backtrace: &str,
) -> String {
    let version = env!("CARGO_PKG_VERSION");
    let os = env::consts::OS;
    let arch = env::consts::ARCH;
    let loc = location.unwrap_or("unknown");
    format!(
        "=== RUSTY WARFARE HEADLESS CRASH REPORT ===\n\
         timestamp_unix_s: {unix_secs}\n\
         version:          {version}\n\
         os:               {os}\n\
         arch:             {arch}\n\
         location:         {loc}\n\
         message:          {message}\n\
         \n\
         --- BACKTRACE ---\n\
         {backtrace}\n"
    )
}

/// Atomically writes `report` into a unique file
/// `<crashes_dir>/headless-crash-<unix_secs>-<pid>-<seq>.log`, auto-creating `crashes_dir`.
///
/// # Errors
/// Returns [`io::Error`] if directory creation or atomic file creation/writing fails.
pub fn write_headless_crash_log(
    crashes_dir: &Path,
    unix_secs: u64,
    report: &str,
) -> io::Result<PathBuf> {
    fs::create_dir_all(crashes_dir)?;
    let pid = std::process::id();
    for _ in 0..64_u64 {
        let seq = HEADLESS_CRASH_LOG_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = crashes_dir.join(format!("headless-crash-{unix_secs}-{pid}-{seq}.log"));
        match fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
        {
            Ok(mut file) => {
                file.write_all(report.as_bytes())?;
                file.sync_all()?;
                return Ok(path);
            }
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {}
            Err(err) => return Err(err),
        }
    }
    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        "unable to allocate unique headless crash log filename",
    ))
}

/// Installs the global fatal panic hook once per process for `rw-headless`, writing timestamped
/// crash logs to `crashes_dir/headless-crash-<unix_secs>-<pid>-<seq>.log` and reporting the saved
/// path exclusively to `stderr` (never `stdout`, preserving pure JSON-RPC stdio hygiene).
pub fn install_headless_crash_handler(crashes_dir: PathBuf) {
    static INSTALL_ONCE: Once = Once::new();
    INSTALL_ONCE.call_once(move || {
        let prev_hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info: &PanicHookInfo<'_>| {
            let unix_secs = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_secs());
            let message = extract_panic_message(info);
            let location = info
                .location()
                .map(|loc| format!("{}:{}:{}", loc.file(), loc.line(), loc.column()));
            let bt = Backtrace::force_capture().to_string();
            let report =
                format_headless_crash_report(unix_secs, &message, location.as_deref(), &bt);

            if let Ok(path) = write_headless_crash_log(&crashes_dir, unix_secs, &report) {
                eprintln!(
                    "[rw-headless] fatal error — crash log written to {}",
                    path.display()
                );
            }
            prev_hook(info);
        }));
    });
}

fn extract_panic_message(info: &PanicHookInfo<'_>) -> String {
    if let Some(s) = info.payload().downcast_ref::<&str>() {
        (*s).to_owned()
    } else if let Some(s) = info.payload().downcast_ref::<String>() {
        s.clone()
    } else {
        String::from("non-string panic payload")
    }
}

/// Confines an MCP file read path to canonicalized allowed roots (current workspace / assets root,
/// user data directory, and `std::env::temp_dir()`), rejecting `..` traversal and symlinks that
/// escape those roots.
///
/// # Errors
/// Returns a descriptive error string if the path contains invalid characters or `..` segments,
/// follows a dangling symlink, or resolves outside the allowed roots.
pub fn confine_read_path(raw: &Path) -> Result<PathBuf, String> {
    confine_mcp_file_path(raw, false, true)
}

/// Confines an MCP directory read path (`maps_dir` / `mods_dir`) to canonicalized allowed roots
/// (current workspace / assets root, user data directory, and `std::env::temp_dir()`), rejecting
/// `..` traversal, symlinks that escape those roots, and out-of-root directory probes BEFORE
/// checking whether the directory exists.
///
/// # Errors
/// Returns a descriptive error string if the path contains invalid characters or `..` segments,
/// follows a dangling symlink, resolves outside the allowed roots, or (once confined within an
/// allowed root) does not exist or is not a directory.
pub fn confine_read_dir(raw: &Path) -> Result<PathBuf, String> {
    let resolved = confine_mcp_file_path(raw, false, false)?;
    if !resolved.is_dir() {
        return Err(format!(
            "directory '{}' does not exist or is not a directory",
            raw.display()
        ));
    }
    Ok(resolved)
}

/// Confines an MCP file write path to canonicalized allowed roots (current workspace, user data
/// directory, and `std::env::temp_dir()`), rejecting `..` traversal, symlink write targets,
/// existing directories, and symlinks that escape those roots.
///
/// # Errors
/// Returns a descriptive error string if the path is invalid, traverses outside allowed roots,
/// targets a symlink or existing directory, or follows a dangling symlink.
pub fn confine_write_path(raw: &Path) -> Result<PathBuf, String> {
    confine_mcp_file_path(raw, true, true)
}

fn has_trailing_dir_syntax(raw: &Path) -> bool {
    let lossy = raw.to_string_lossy();
    let trimmed = lossy.trim_end_matches(|c| c == '/' || (cfg!(windows) && c == '\\'));
    if trimmed.len() != lossy.len() {
        return true;
    }
    trimmed == "." || trimmed.ends_with("/.") || (cfg!(windows) && trimmed.ends_with("\\."))
}

fn confine_mcp_file_path(raw: &Path, is_write: bool, expect_file: bool) -> Result<PathBuf, String> {
    if raw.as_os_str().is_empty() {
        return Err(String::from("file path must not be empty"));
    }
    let lossy = raw.to_string_lossy();
    if lossy.chars().any(|c| c == '\0' || c.is_control()) {
        return Err(format!(
            "file path '{}' contains forbidden NUL or control characters",
            raw.display()
        ));
    }
    for comp in raw.components() {
        if matches!(comp, Component::ParentDir) {
            return Err(format!(
                "file path '{}' must not contain parent-directory ('..') traversal segments",
                raw.display()
            ));
        }
    }
    if expect_file && has_trailing_dir_syntax(raw) {
        return Err(format!(
            "file path '{}' must not end with a directory separator or '.' component",
            raw.display()
        ));
    }

    let raw_abs = if raw.is_absolute() {
        raw.to_path_buf()
    } else {
        let cwd = env::current_dir()
            .map_err(|err| format!("failed resolving current working directory: {err}"))?;
        cwd.join(raw)
    };
    let mut abs_path = PathBuf::new();
    for comp in raw_abs.components() {
        match comp {
            Component::ParentDir => {
                return Err(format!(
                    "file path '{}' must not contain parent-directory ('..') traversal segments",
                    raw.display()
                ));
            }
            Component::CurDir => {}
            Component::Prefix(_) | Component::RootDir | Component::Normal(_) => {
                abs_path.push(comp.as_os_str());
            }
        }
    }

    let allowed_roots = allowed_mcp_file_roots(is_write);
    confine_mcp_file_path_with_roots(raw, &abs_path, is_write, &allowed_roots)
}

fn confine_mcp_file_path_with_roots(
    raw: &Path,
    abs_path: &Path,
    is_write: bool,
    allowed_roots: &[PathBuf],
) -> Result<PathBuf, String> {
    let out_of_root_err = || {
        format!(
            "path '{}' resolves outside allowed workspace, temp, and user-data roots",
            raw.display()
        )
    };

    // Only inspect write-target metadata before canonicalization when the path's
    // canonicalized parent directory is already inside `allowed_roots`; this avoids
    // leaking existence, directory, or symlink state for out-of-root host paths
    // while still refusing in-root symlinks (including escape/dangling symlinks).
    let parent_in_roots = canonical_parent_in_allowed_roots(abs_path, allowed_roots);
    if is_write && parent_in_roots {
        check_write_target_metadata(raw, abs_path, allowed_roots, &out_of_root_err)?;
    }

    let resolved = match canonicalize_with_nonexistent_tail(abs_path) {
        Ok(path) => path,
        Err(CanonicalizeError::PermissionDenied(msg) | CanonicalizeError::Other(msg)) => {
            if !parent_in_roots {
                return Err(out_of_root_err());
            }
            return Err(msg);
        }
    };
    if !allowed_roots.iter().any(|root| resolved.starts_with(root)) {
        return Err(out_of_root_err());
    }

    if is_write && !parent_in_roots {
        check_write_target_metadata(raw, abs_path, allowed_roots, &out_of_root_err)?;
    }

    Ok(resolved)
}

fn check_write_target_metadata<F: Fn() -> String>(
    raw: &Path,
    abs_path: &Path,
    allowed_roots: &[PathBuf],
    out_of_root_err: &F,
) -> Result<(), String> {
    match fs::symlink_metadata(abs_path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(format!(
                    "refusing to write through symlink '{}'",
                    raw.display()
                ));
            }
            if meta.is_dir() {
                return Err(format!(
                    "output path '{}' is an existing directory, not a file",
                    raw.display()
                ));
            }
            Ok(())
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(err) if err.kind() == std::io::ErrorKind::PermissionDenied => {
            if !canonical_parent_in_allowed_roots(abs_path, allowed_roots) {
                return Err(out_of_root_err());
            }
            Err(format!(
                "failed inspecting output path '{}': {err}",
                raw.display()
            ))
        }
        Err(err) => Err(format!(
            "failed inspecting output path '{}': {err}",
            raw.display()
        )),
    }
}

enum CanonicalizeError {
    PermissionDenied(String),
    Other(String),
}

fn canonical_parent_in_allowed_roots(abs_path: &Path, allowed_roots: &[PathBuf]) -> bool {
    let mut cur = abs_path;
    while let Some(parent) = cur.parent() {
        if let Ok(canon_parent) = fs::canonicalize(parent) {
            return allowed_roots
                .iter()
                .any(|root| canon_parent.starts_with(root));
        }
        cur = parent;
    }
    false
}

fn canonicalize_with_nonexistent_tail(abs_path: &Path) -> Result<PathBuf, CanonicalizeError> {
    let mut cur = abs_path.to_path_buf();
    let mut tail: Vec<OsString> = Vec::new();
    loop {
        match fs::canonicalize(&cur) {
            Ok(canon) => {
                let mut full = canon;
                for part in tail.into_iter().rev() {
                    full.push(part);
                }
                return Ok(full);
            }
            Err(canon_err) => match fs::symlink_metadata(&cur) {
                Ok(meta) if meta.file_type().is_symlink() => {
                    return Err(CanonicalizeError::Other(format!(
                        "refusing to follow dangling symlink '{}'",
                        cur.display()
                    )));
                }
                Ok(_) => {
                    let msg = format!(
                        "failed canonicalizing existing path '{}': {canon_err}",
                        cur.display()
                    );
                    if canon_err.kind() == io::ErrorKind::PermissionDenied {
                        return Err(CanonicalizeError::PermissionDenied(msg));
                    }
                    return Err(CanonicalizeError::Other(msg));
                }
                Err(meta_err) if meta_err.kind() == std::io::ErrorKind::NotFound => {
                    let Some(name) = cur.file_name().map(std::ffi::OsStr::to_os_string) else {
                        return Err(CanonicalizeError::Other(format!(
                            "failed resolving canonical ancestor for '{}'",
                            abs_path.display()
                        )));
                    };
                    tail.push(name);
                    if !cur.pop() {
                        return Err(CanonicalizeError::Other(format!(
                            "failed resolving canonical ancestor for '{}'",
                            abs_path.display()
                        )));
                    }
                }
                Err(meta_err) => {
                    let msg = format!("failed inspecting path '{}': {meta_err}", cur.display());
                    if meta_err.kind() == io::ErrorKind::PermissionDenied {
                        return Err(CanonicalizeError::PermissionDenied(msg));
                    }
                    return Err(CanonicalizeError::Other(msg));
                }
            },
        }
    }
}

fn allowed_mcp_file_roots(is_write: bool) -> Vec<PathBuf> {
    let mut roots = Vec::new();
    let mut push_root = |cand: PathBuf| {
        if cand.parent().is_some() && !roots.contains(&cand) {
            roots.push(cand);
        }
    };

    if let Ok(cwd) = env::current_dir()
        && let Ok(canon_cwd) = fs::canonicalize(&cwd)
    {
        push_root(canon_cwd.clone());
        // Allow development workspace root when running from a nested crate directory
        // (e.g. `cargo test` inside `crates/headless`).
        let mut ancestor = canon_cwd.as_path();
        for _ in 0..2 {
            if let Some(parent) = ancestor.parent() {
                if parent.join("Cargo.toml").is_file()
                    && (parent.join("mods").join("core").join("mod.toml").is_file()
                        || parent.join("maps").is_dir())
                    && let Ok(canon_ws) = fs::canonicalize(parent)
                {
                    push_root(canon_ws);
                }
                ancestor = parent;
            } else {
                break;
            }
        }
    }

    if let Ok(canon_tmp) = canonicalize_with_nonexistent_tail(&env::temp_dir()) {
        push_root(canon_tmp);
    }

    if let Some(data_dir) = user_data_dir()
        && let Ok(canon_data) = canonicalize_with_nonexistent_tail(&data_dir)
    {
        push_root(canon_data);
    }

    if !is_write {
        for dir in [
            env_maps_dir(),
            env_mods_dir(),
            discover_maps_dir(None),
            discover_mods_dir(None),
        ]
        .into_iter()
        .flatten()
        {
            if let Ok(canon_dir) = fs::canonicalize(&dir) {
                push_root(canon_dir);
            }
        }
    }

    roots
}

/// Pure, deterministic candidate collector accepting explicit inputs for unit testing.
#[must_use]
pub fn candidate_asset_dirs_with(
    explicit_dir: Option<&Path>,
    env_override: Option<&Path>,
    cwd: Option<&Path>,
    exe_dir: Option<&Path>,
    folder_name: &str,
    include_system_fhs: bool,
) -> Vec<PathBuf> {
    if let Some(dir) = explicit_dir {
        return vec![dir.to_path_buf()];
    }

    let mut dirs = Vec::new();
    let mut push_if_dir = |cand: PathBuf| {
        if cand.is_dir() && !dirs.contains(&cand) {
            dirs.push(cand);
        }
    };

    // 1. Environment override (`RW_MODS_DIR` / `RW_MAPS_DIR`)
    if let Some(dir) = env_override {
        push_if_dir(dir.to_path_buf());
    }

    // 2. Current working directory (`./mods`, `./maps`)
    if let Some(cwd_path) = cwd {
        push_if_dir(cwd_path.join(folder_name));
    }

    // 3. Next to the running executable (`<exe_dir>/mods`, `<exe_dir>/maps`)
    if let Some(exe_path) = exe_dir {
        push_if_dir(exe_path.join(folder_name));

        // 4. Unix FHS install layout (`<exe_dir>/../share/rusty-warfare/<folder>`)
        if let Some(parent) = exe_path.parent() {
            push_if_dir(parent.join("share").join("rusty-warfare").join(folder_name));
        }
    }

    // 4b. System-wide Unix FHS fallback paths
    #[cfg(unix)]
    if include_system_fhs {
        for prefix in ["/usr/local/share/rusty-warfare", "/usr/share/rusty-warfare"] {
            push_if_dir(Path::new(prefix).join(folder_name));
        }
    }
    #[cfg(not(unix))]
    let _ = include_system_fhs;

    // 5. Development workspace parent fallback (e.g., `cargo test` inside `crates/headless`)
    if let Some(cwd_path) = cwd {
        for depth in 1..=2 {
            let mut ancestor = cwd_path;
            let mut ok = true;
            for _ in 0..depth {
                if let Some(p) = ancestor.parent() {
                    ancestor = p;
                } else {
                    ok = false;
                    break;
                }
            }
            if ok {
                push_if_dir(ancestor.join(folder_name));
            }
        }
    }

    dirs
}

/// Pure, deterministic `maps/` resolver accepting explicit inputs for unit testing.
#[must_use]
pub fn discover_maps_dir_with(
    explicit_dir: Option<&Path>,
    env_override: Option<&Path>,
    cwd: Option<&Path>,
    exe_dir: Option<&Path>,
    include_system_fhs: bool,
) -> Option<PathBuf> {
    if let Some(dir) = explicit_dir.or(env_override) {
        return Some(dir.to_path_buf());
    }
    let candidates =
        candidate_asset_dirs_with(None, None, cwd, exe_dir, "maps", include_system_fhs);
    if let Some(with_tmx) = candidates.iter().find(|dir| dir_has_tmx_file(dir)) {
        return Some(with_tmx.clone());
    }
    candidates.into_iter().next()
}

/// Pure, deterministic `mods/` resolver accepting explicit inputs for unit testing.
#[must_use]
pub fn discover_mods_dir_with(
    explicit_dir: Option<&Path>,
    env_override: Option<&Path>,
    cwd: Option<&Path>,
    exe_dir: Option<&Path>,
    include_system_fhs: bool,
) -> Option<PathBuf> {
    if let Some(dir) = explicit_dir.or(env_override) {
        return Some(dir.to_path_buf());
    }
    let candidates =
        candidate_asset_dirs_with(None, None, cwd, exe_dir, "mods", include_system_fhs);
    candidates.into_iter().find(|dir| is_mod_pack_dir(dir))
}

fn env_non_empty(var: &str) -> Option<PathBuf> {
    env::var_os(var)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

fn current_exe_dir() -> Option<PathBuf> {
    env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(Path::to_path_buf))
}

fn is_mod_pack_dir(dir: &Path) -> bool {
    if dir.join("core").join("mod.toml").is_file() {
        return true;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return false;
    };
    for entry in entries.flatten() {
        if entry.path().join("mod.toml").is_file() {
            return true;
        }
    }
    false
}

fn dir_contains_regular_tmx(dir: &Path) -> bool {
    let Ok(entries) = fs::read_dir(dir) else {
        return false;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.extension().is_some_and(|e| e.eq_ignore_ascii_case("tmx"))
            && fs::symlink_metadata(&p).is_ok_and(|m| !m.file_type().is_symlink() && m.is_file())
        {
            return true;
        }
    }
    false
}

fn dir_has_tmx_file(dir: &Path) -> bool {
    if dir_contains_regular_tmx(dir) {
        return true;
    }
    for subdir in ["survival", "challenge", "campaign"] {
        let sub = dir.join(subdir);
        if fs::symlink_metadata(&sub).is_ok_and(|m| !m.file_type().is_symlink() && m.is_dir())
            && dir_contains_regular_tmx(&sub)
        {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use std::time::{SystemTime, UNIX_EPOCH};

    use super::*;

    fn temp_test_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = env::temp_dir().join(format!(
            "rw_headless_paths_{tag}_{}_{nanos}",
            std::process::id()
        ));
        let _ = fs::create_dir_all(&dir);
        dir
    }

    fn seed_mod_dir(dir: &Path) {
        let core = dir.join("core");
        fs::create_dir_all(&core).unwrap();
        fs::write(core.join("mod.toml"), "id = \"core\"\n").unwrap();
    }

    fn seed_map_dir(dir: &Path) {
        fs::create_dir_all(dir).unwrap();
        fs::write(dir.join("test.tmx"), "<map/>").unwrap();
    }

    #[test]
    fn mods_discovery_honors_explicit_env_cwd_exe_fhs_and_parent_priority() {
        let root = temp_test_dir("mods_priority");
        let explicit_mods = root.join("explicit_mods");
        let env_mods = root.join("env_mods");
        let ws_root = root.join("workspace");
        let ws_mods = ws_root.join("mods");
        let cwd_sub = ws_root.join("crates").join("headless");
        let cwd_mods = cwd_sub.join("mods");
        let empty_cwd = root.join("unrelated_cwd");
        let exe_dir = root.join("prefix").join("bin");
        let exe_mods = exe_dir.join("mods");
        let fhs_mods = root
            .join("prefix")
            .join("share")
            .join("rusty-warfare")
            .join("mods");

        fs::create_dir_all(&cwd_sub).unwrap();
        fs::create_dir_all(&empty_cwd).unwrap();
        fs::create_dir_all(&exe_dir).unwrap();

        // 6. Only workspace parent fallback exists (depth 2 from cwd_sub).
        seed_mod_dir(&ws_mods);
        assert_eq!(
            discover_mods_dir_with(None, None, Some(&cwd_sub), Some(&exe_dir), false),
            Some(ws_mods)
        );

        // 5. FHS (<exe_dir>/../share/rusty-warfare/mods) beats workspace parent & works from unrelated CWD.
        seed_mod_dir(&fhs_mods);
        assert_eq!(
            discover_mods_dir_with(None, None, Some(&empty_cwd), Some(&exe_dir), false),
            Some(fhs_mods.clone())
        );
        assert_eq!(
            discover_mods_dir_with(None, None, Some(&cwd_sub), Some(&exe_dir), false),
            Some(fhs_mods)
        );

        // 4. <exe_dir>/mods beats FHS from unrelated CWD; unrelated empty ./mods does NOT shadow it.
        seed_mod_dir(&exe_mods);
        fs::create_dir_all(empty_cwd.join("mods")).unwrap();
        assert_eq!(
            discover_mods_dir_with(None, None, Some(&empty_cwd), Some(&exe_dir), false),
            Some(exe_mods)
        );

        // 3. Valid CWD ./mods beats <exe_dir>/mods.
        seed_mod_dir(&cwd_mods);
        assert_eq!(
            discover_mods_dir_with(None, None, Some(&cwd_sub), Some(&exe_dir), false),
            Some(cwd_mods)
        );

        // 2. RW_MODS_DIR env override beats CWD and <exe_dir>.
        seed_mod_dir(&env_mods);
        assert_eq!(
            discover_mods_dir_with(None, Some(&env_mods), Some(&cwd_sub), Some(&exe_dir), false),
            Some(env_mods.clone())
        );

        // 1. Explicit CLI/MCP argument beats everything.
        assert_eq!(
            discover_mods_dir_with(
                Some(&explicit_mods),
                Some(&env_mods),
                Some(&cwd_sub),
                Some(&exe_dir),
                false,
            ),
            Some(explicit_mods)
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn maps_discovery_honors_explicit_env_cwd_exe_fhs_and_parent_priority() {
        let root = temp_test_dir("maps_priority");
        let empty_cwd = root.join("unrelated_cwd");
        let exe_dir = root.join("prefix").join("bin");
        let fhs_maps = root
            .join("prefix")
            .join("share")
            .join("rusty-warfare")
            .join("maps");
        let exe_maps = exe_dir.join("maps");
        let env_maps = root.join("env_maps");
        let explicit_maps = root.join("explicit_maps");

        fs::create_dir_all(&empty_cwd).unwrap();
        fs::create_dir_all(&exe_dir).unwrap();

        seed_map_dir(&fhs_maps);
        assert_eq!(
            discover_maps_dir_with(None, None, Some(&empty_cwd), Some(&exe_dir), false),
            Some(fhs_maps)
        );

        seed_map_dir(&exe_maps);
        fs::create_dir_all(empty_cwd.join("maps")).unwrap();
        assert_eq!(
            discover_maps_dir_with(None, None, Some(&empty_cwd), Some(&exe_dir), false),
            Some(exe_maps)
        );

        seed_map_dir(&env_maps);
        assert_eq!(
            discover_maps_dir_with(
                None,
                Some(&env_maps),
                Some(&empty_cwd),
                Some(&exe_dir),
                false,
            ),
            Some(env_maps.clone())
        );

        assert_eq!(
            discover_maps_dir_with(
                Some(&explicit_maps),
                Some(&env_maps),
                Some(&empty_cwd),
                Some(&exe_dir),
                false,
            ),
            Some(explicit_maps)
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn confine_read_dir_enforces_root_confinement_before_existence_and_rejects_files() {
        let root = temp_test_dir("confine_read_dir");
        let valid_sub = root.join("maps_sub");
        let file_inside = root.join("not_a_dir.txt");
        let missing_inside = root.join("missing_inside");
        fs::create_dir_all(&valid_sub).unwrap();
        fs::write(&file_inside, "hello").unwrap();

        let confined = confine_read_dir(&valid_sub).expect("valid temp dir must pass");
        assert!(confined.is_dir());

        let file_err = confine_read_dir(&file_inside).expect_err("file inside root must fail");
        assert!(file_err.contains("not a directory"), "err={file_err}");

        let missing_err =
            confine_read_dir(&missing_inside).expect_err("missing dir inside root must fail");
        assert!(missing_err.contains("does not exist"), "err={missing_err}");

        let trav_err =
            confine_read_dir(Path::new("../../etc")).expect_err("traversal must be rejected");
        assert!(trav_err.contains("parent-directory"), "err={trav_err}");

        #[cfg(unix)]
        {
            // Out-of-root existing AND nonexistent dirs must BOTH fail with confinement error
            // (never leaking directory existence outside allowed roots!).
            let etc_err = confine_read_dir(Path::new("/etc")).expect_err("/etc must fail");
            let etc_missing_err = confine_read_dir(Path::new("/etc/rw_w16_nonexistent_probe_xyz"))
                .expect_err("/etc/nonexistent must fail");
            assert!(
                etc_err.contains("outside allowed"),
                "expected confinement error for /etc, got: {etc_err}"
            );
            assert!(
                etc_missing_err.contains("outside allowed"),
                "expected confinement error for /etc/nonexistent, got: {etc_missing_err}"
            );

            let escape_link = root.join("link_to_etc");
            std::os::unix::fs::symlink("/etc", &escape_link).unwrap();
            let link_err = confine_read_dir(&escape_link).expect_err("symlink to /etc must fail");
            assert!(
                link_err.contains("outside allowed"),
                "expected confinement error for symlink escape, got: {link_err}"
            );
        }

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn confine_read_and_write_path_block_traversal_symlinks_control_chars_and_out_of_root() {
        let root = temp_test_dir("confine_rw_paths");
        let existing_file = root.join("sample.rwr");
        let new_nested_file = root.join("sub").join("out.png");
        let existing_dir = root.join("dir_target");
        fs::write(&existing_file, b"replay-data").unwrap();
        fs::create_dir_all(&existing_dir).unwrap();

        // Valid paths inside temp root pass for both read and write (including nonexistent tail).
        assert!(confine_read_path(&existing_file).is_ok());
        assert!(confine_write_path(&existing_file).is_ok());
        assert!(confine_write_path(&new_nested_file).is_ok());

        // Relative path inside workspace/CWD passes.
        assert!(confine_read_path(Path::new("Cargo.toml")).is_ok());

        // Empty, NUL, and control characters rejected.
        assert!(confine_read_path(Path::new("")).is_err());
        assert!(confine_write_path(Path::new("")).is_err());
        assert!(confine_read_path(Path::new("bad\0name.rwr")).is_err());
        assert!(confine_write_path(Path::new("bad\nname.rwr")).is_err());

        // `..` traversal rejected even through nonexistent parents.
        let rel_trav = Path::new("nonexistent_parent/../Cargo.toml");
        assert!(
            confine_read_path(rel_trav)
                .expect_err(".. traversal read must fail")
                .contains("parent-directory")
        );
        assert!(
            confine_write_path(Path::new("../../etc/pwned.rws"))
                .expect_err(".. traversal write must fail")
                .contains("parent-directory")
        );

        // `confine_write_path` rejects writing onto an existing directory.
        let dir_err = confine_write_path(&existing_dir).expect_err("dir write must fail");
        assert!(dir_err.contains("existing directory"), "err={dir_err}");

        #[cfg(unix)]
        {
            // Out-of-root absolute paths rejected for both read and write.
            let read_etc = confine_read_path(Path::new("/etc/passwd"))
                .expect_err("/etc/passwd read must fail");
            assert!(read_etc.contains("outside allowed"), "err={read_etc}");
            let write_etc = confine_write_path(Path::new("/etc/rw_w17_probe.rws"))
                .expect_err("/etc write must fail");
            assert!(write_etc.contains("outside allowed"), "err={write_etc}");

            // Symlink escaping outside allowed roots rejected for both read and write.
            let escape_file_link = root.join("link_passwd");
            std::os::unix::fs::symlink("/etc/passwd", &escape_file_link).unwrap();
            assert!(
                confine_read_path(&escape_file_link)
                    .expect_err("symlink escape read must fail")
                    .contains("outside allowed")
            );
            assert!(
                confine_write_path(&escape_file_link)
                    .expect_err("symlink write must fail")
                    .contains("symlink")
            );

            // Symlink inside allowed root pointing to an allowed file still blocked on write.
            let local_link = root.join("local_link.rwr");
            std::os::unix::fs::symlink(&existing_file, &local_link).unwrap();
            assert!(confine_read_path(&local_link).is_ok());
            assert!(
                confine_write_path(&local_link)
                    .expect_err("write through symlink must fail")
                    .contains("symlink")
            );

            // Dangling symlink rejected cleanly.
            let dangling = root.join("dangling.rwr");
            std::os::unix::fs::symlink(root.join("missing_target.rwr"), &dangling).unwrap();
            assert!(
                confine_read_path(&dangling)
                    .expect_err("dangling symlink read must fail")
                    .contains("dangling symlink")
            );
            assert!(
                confine_write_path(&dangling)
                    .expect_err("dangling symlink write must fail")
                    .contains("symlink")
            );
        }

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn resolve_validate_mods_and_maps_dir_honor_explicit_arg_and_auto_discovery() {
        assert_eq!(
            resolve_validate_mods_dir(Some("/custom/mods_path")),
            PathBuf::from("/custom/mods_path")
        );
        assert_eq!(
            resolve_validate_maps_dir(Some("/custom/maps_path")),
            PathBuf::from("/custom/maps_path")
        );

        let discovered_mods = resolve_validate_mods_dir(None);
        let discovered_maps = resolve_validate_maps_dir(None);
        assert!(
            discovered_mods.join("core").join("mod.toml").is_file(),
            "expected workspace mods/core/mod.toml via auto-discovery, got {}",
            discovered_mods.display()
        );
        assert!(
            dir_has_tmx_file(&discovered_maps),
            "expected workspace maps/*.tmx via auto-discovery, got {}",
            discovered_maps.display()
        );
    }

    #[test]
    fn headless_crash_log_creates_directory_formats_fields_and_is_unique_same_second() {
        let root = temp_test_dir("headless_crash");
        let crashes = root.join("nested").join("crashes");
        assert!(!crashes.exists());

        let report_1 = format_headless_crash_report(
            1_700_000_555,
            "simulated headless panic",
            Some("crates/headless/src/main.rs:99:13"),
            "0: rw_headless::main",
        );
        assert!(report_1.contains("version:"));
        assert!(report_1.contains(env!("CARGO_PKG_VERSION")));
        assert!(report_1.contains(env::consts::OS));
        assert!(report_1.contains(env::consts::ARCH));
        assert!(report_1.contains("simulated headless panic"));
        assert!(report_1.contains("crates/headless/src/main.rs:99:13"));
        assert!(report_1.contains("0: rw_headless::main"));

        let path_1 = write_headless_crash_log(&crashes, 1_700_000_555, &report_1)
            .expect("first headless crash log must succeed and auto-create directory");
        assert!(crashes.is_dir());
        let name_1 = path_1
            .file_name()
            .and_then(std::ffi::OsStr::to_str)
            .expect("utf-8 crash filename");
        let expected_prefix = format!("headless-crash-1700000555-{}-", std::process::id());
        assert!(
            name_1.starts_with(&expected_prefix)
                && path_1
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("log")),
            "unexpected crash filename: {name_1}"
        );
        assert_eq!(fs::read_to_string(&path_1).unwrap(), report_1);

        let report_2 = format_headless_crash_report(
            1_700_000_555,
            "second same-second panic",
            None,
            "0: rw_headless::mcp",
        );
        let path_2 = write_headless_crash_log(&crashes, 1_700_000_555, &report_2)
            .expect("same-second headless crash log must allocate unique filename");
        assert_ne!(path_1, path_2);
        assert_eq!(fs::read_to_string(&path_1).unwrap(), report_1);
        assert_eq!(fs::read_to_string(&path_2).unwrap(), report_2);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn p3ah002_out_of_root_paths_return_uniform_error_without_filesystem_oracle() {
        let base = temp_test_dir("p3ah002_oracle");
        let allowed = base.join("allowed");
        let outside = base.join("outside");
        fs::create_dir_all(&allowed).unwrap();
        fs::create_dir_all(&outside).unwrap();

        let canon_allowed = fs::canonicalize(&allowed).unwrap();
        let allowed_roots = vec![canon_allowed];

        let out_file = outside.join("secret.txt");
        let out_dir = outside.join("subdir");
        let out_missing = outside.join("nonexistent.rws");
        fs::write(&out_file, b"classified").unwrap();
        fs::create_dir_all(&out_dir).unwrap();

        let mut probes = vec![out_file.clone(), out_dir.clone(), out_missing];

        #[cfg(unix)]
        {
            let out_live_link = outside.join("live_link");
            let out_dangling_link = outside.join("dangling_link");
            let in_root_escape_dir = allowed.join("escape_dir");
            std::os::unix::fs::symlink(&out_file, &out_live_link).unwrap();
            std::os::unix::fs::symlink(outside.join("missing_target"), &out_dangling_link).unwrap();
            std::os::unix::fs::symlink(&outside, &in_root_escape_dir).unwrap();

            probes.push(out_live_link);
            probes.push(out_dangling_link);
            probes.push(in_root_escape_dir.join("subdir"));
            probes.push(in_root_escape_dir.join("live_link"));
            probes.push(in_root_escape_dir.join("dangling_link"));
        }

        for is_write in [false, true] {
            for probe in &probes {
                let err = confine_mcp_file_path_with_roots(probe, probe, is_write, &allowed_roots)
                    .expect_err("out-of-root target must be rejected");
                let expected = format!(
                    "path '{}' resolves outside allowed workspace, temp, and user-data roots",
                    probe.display()
                );
                assert_eq!(
                    err, expected,
                    "P3AH-002: out-of-root probe (is_write={is_write}) leaked filesystem metadata: {err}"
                );
            }
        }

        let _ = fs::remove_dir_all(&base);
    }
}
