//! Cross-platform standalone asset discovery, OS user data paths, settings persistence,
//! and fatal panic crash-log handler (`crashes/crash-<unix_secs>.log`).
//!
//! Asset resolution priority (`mods/` and `maps/`):
//! 1. `RW_MODS_DIR` / `RW_MAPS_DIR` environment override
//! 2. Current working directory (`./mods`, `./maps`)
//! 3. Next to the running executable (`<exe_dir>/mods`, `<exe_dir>/maps`)
//! 4. Unix FHS share directory (`<exe_dir>/../share/rusty-warfare/mods`, etc.)
//! 5. Development workspace parent fallback (`../mods`, `../../mods`)

use std::backtrace::Backtrace;
use std::env;
use std::fs;
use std::io::{self, Write as _};
use std::panic::PanicHookInfo;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Once};
use std::time::{SystemTime, UNIX_EPOCH};

static CRASH_LOG_SEQ: AtomicU64 = AtomicU64::new(0);

/// Primary bounded runtime log filename inside `<data_dir>/logs/`.
pub const RUNTIME_LOG_FILE_NAME: &str = "rw-client.log";
/// Rotated previous runtime log filename inside `<data_dir>/logs/`.
pub const RUNTIME_PREV_LOG_FILE_NAME: &str = "rw-client.prev.log";
/// Maximum runtime log file size in bytes before rotating to [`RUNTIME_PREV_LOG_FILE_NAME`] (`4 MiB`).
pub const MAX_RUNTIME_LOG_BYTES: u64 = 4 * 1024 * 1024;

/// Resolved standalone asset and OS user-data paths for the Rusty Warfare client.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ClientPaths {
    /// Directory containing TOML/Luau mod packs (`mods/`).
    pub mods_dir: PathBuf,
    /// Directory containing `.tmx` battlefields (`maps/`).
    pub maps_dir: PathBuf,
    /// Root OS user data directory (`~/.local/share/rusty-warfare`, `%APPDATA%\rusty-warfare`, etc.).
    pub data_dir: PathBuf,
    /// User configuration TOML file (`<data_dir>/settings.toml`).
    pub settings_path: PathBuf,
    /// Recorded `.rwr` replays directory (`<data_dir>/replays`).
    pub replays_dir: PathBuf,
    /// Saved match checkpoints directory (`<data_dir>/saves`).
    pub saves_dir: PathBuf,
    /// Fatal crash logs directory (`<data_dir>/crashes`).
    pub crashes_dir: PathBuf,
}

impl ClientPaths {
    /// Discovers all standalone asset and OS user-data directories cleanly from the environment.
    #[must_use]
    pub fn discover() -> Self {
        Self::with_data_dir(user_data_dir())
    }

    /// Builds [`ClientPaths`] using discovered standalone asset directories (`mods/`, `maps/`)
    /// while isolating all user-writable files (`settings.toml`, `replays/`, `saves/`, `crashes/`)
    /// inside `data_dir` (ideal for hermetic tests and portable sandboxes).
    #[must_use]
    pub fn with_data_dir(data_dir: PathBuf) -> Self {
        Self {
            mods_dir: resolve_mods_dir(),
            maps_dir: resolve_maps_dir(),
            settings_path: data_dir.join("settings.toml"),
            replays_dir: data_dir.join("replays"),
            saves_dir: data_dir.join("saves"),
            crashes_dir: data_dir.join("crashes"),
            data_dir,
        }
    }

    /// Ensures user-writable subdirectories (`replays/`, `saves/`, `crashes/`, `logs/`, `screenshots/`) exist on disk.
    ///
    /// # Errors
    /// Returns [`io::Error`] if directory creation fails.
    pub fn ensure_user_dirs(&self) -> io::Result<()> {
        fs::create_dir_all(&self.data_dir)?;
        fs::create_dir_all(&self.replays_dir)?;
        fs::create_dir_all(&self.saves_dir)?;
        fs::create_dir_all(&self.crashes_dir)?;
        fs::create_dir_all(self.logs_dir())?;
        fs::create_dir_all(self.screenshots_dir())?;
        Ok(())
    }

    /// Returns the runtime diagnostics logs directory (`<data_dir>/logs`).
    #[must_use]
    pub fn logs_dir(&self) -> PathBuf {
        self.data_dir.join("logs")
    }

    /// Returns the user screenshots directory (`<data_dir>/screenshots`).
    #[must_use]
    pub fn screenshots_dir(&self) -> PathBuf {
        self.data_dir.join("screenshots")
    }
}

/// Resolves the `mods/` asset directory using standalone-safe priority order.
#[must_use]
pub fn resolve_mods_dir() -> PathBuf {
    resolve_asset_dir("RW_MODS_DIR", "mods")
}

/// Resolves the `maps/` asset directory using standalone-safe priority order.
#[must_use]
pub fn resolve_maps_dir() -> PathBuf {
    resolve_asset_dir("RW_MAPS_DIR", "maps")
}

/// Resolves an asset directory (`mods` or `maps`) cleanly from env, CWD, executable directory,
/// Unix FHS share directory, or workspace parent fallback.
#[must_use]
pub fn resolve_asset_dir(env_var: &str, folder_name: &str) -> PathBuf {
    let env_override = env::var_os(env_var)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    let cwd = env::current_dir().ok();
    let exe_dir = env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(Path::to_path_buf));
    resolve_asset_dir_with(
        env_override.as_deref(),
        cwd.as_deref(),
        exe_dir.as_deref(),
        folder_name,
    )
}

/// Pure, deterministic asset-directory resolver accepting explicit env/CWD/executable roots
/// (used by [`resolve_asset_dir`] and unit tests).
///
/// Validates candidate directories (`is_mod_pack_dir` for `"mods"`, `dir_has_tmx_file` for `"maps"`)
/// so an empty or unrelated `./mods` or `./maps` in CWD never shadows bundled assets (`T5-P5`).
#[must_use]
pub fn resolve_asset_dir_with(
    env_override: Option<&Path>,
    cwd: Option<&Path>,
    exe_dir: Option<&Path>,
    folder_name: &str,
) -> PathBuf {
    // 1. Explicit environment override (`RW_MODS_DIR` / `RW_MAPS_DIR`)
    if let Some(dir) = env_override {
        if dir.is_dir() {
            return dir.to_path_buf();
        }
        tracing::warn!(
            path = %dir.display(),
            folder = folder_name,
            "configured asset directory override does not exist; falling back to auto-discovery"
        );
    }

    let mut candidates = Vec::new();
    let mut push_if_dir = |cand: PathBuf| {
        if cand.is_dir() && !candidates.contains(&cand) {
            candidates.push(cand);
        }
    };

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
    for prefix in ["/usr/local/share/rusty-warfare", "/usr/share/rusty-warfare"] {
        push_if_dir(Path::new(prefix).join(folder_name));
    }

    // 5. Development workspace parent fallback (e.g., `cargo test` running inside `crates/client`)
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

    if let Some(populated) = candidates
        .iter()
        .find(|dir| asset_dir_matches_folder(dir, folder_name))
    {
        return populated.clone();
    }

    candidates
        .into_iter()
        .next()
        .unwrap_or_else(|| PathBuf::from(folder_name))
}

fn asset_dir_matches_folder(dir: &Path, folder_name: &str) -> bool {
    match folder_name {
        "mods" => is_mod_pack_dir(dir),
        "maps" => dir_has_tmx_file(dir),
        _ => dir.is_dir(),
    }
}

/// Returns `true` when `dir` contains a `core/mod.toml` or any immediate `<subdir>/mod.toml`.
#[must_use]
pub fn is_mod_pack_dir(dir: &Path) -> bool {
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

/// Returns `true` when `dir` (or any immediate scenario subdirectory such as `campaign/`,
/// `survival/`, or `challenge/`) contains at least one `.tmx` map file.
#[must_use]
pub fn dir_has_tmx_file(dir: &Path) -> bool {
    let Ok(entries) = fs::read_dir(dir) else {
        return false;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_file() && p.extension().is_some_and(|e| e.eq_ignore_ascii_case("tmx")) {
            return true;
        }
        if p.is_dir()
            && let Ok(sub_entries) = fs::read_dir(&p)
        {
            for sub in sub_entries.flatten() {
                let sp = sub.path();
                if sp.is_file()
                    && sp
                        .extension()
                        .is_some_and(|e| e.eq_ignore_ascii_case("tmx"))
                {
                    return true;
                }
            }
        }
    }
    false
}

/// Returns the standard OS user data directory for `settings.toml`, `replays/`, `saves/`, and `crashes/`.
///
/// Honors `RW_DATA_DIR` when set for portable installs and isolated tests.
#[must_use]
pub fn user_data_dir() -> PathBuf {
    if let Some(custom) = env::var_os("RW_DATA_DIR").filter(|v| !v.is_empty()) {
        return PathBuf::from(custom);
    }

    #[cfg(target_os = "windows")]
    {
        if let Some(appdata) = env::var_os("APPDATA").filter(|v| !v.is_empty()) {
            return PathBuf::from(appdata).join("rusty-warfare");
        }
        if let Some(profile) = env::var_os("USERPROFILE").filter(|v| !v.is_empty()) {
            return PathBuf::from(profile)
                .join("AppData")
                .join("Roaming")
                .join("rusty-warfare");
        }
    }

    #[cfg(target_os = "macos")]
    {
        if let Some(home) = env::var_os("HOME").filter(|v| !v.is_empty()) {
            return PathBuf::from(home)
                .join("Library")
                .join("Application Support")
                .join("rusty-warfare");
        }
    }

    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        if let Some(xdg) = env::var_os("XDG_DATA_HOME").filter(|v| !v.is_empty()) {
            return PathBuf::from(xdg).join("rusty-warfare");
        }
        if let Some(home) = env::var_os("HOME").filter(|v| !v.is_empty()) {
            return PathBuf::from(home)
                .join(".local")
                .join("share")
                .join("rusty-warfare");
        }
    }

    PathBuf::from(".rusty-warfare")
}

/// Formats a structured human-readable crash report for `crashes/crash-<unix_secs>.log`.
#[must_use]
pub fn format_crash_report(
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
        "=== RUSTY WARFARE CRASH REPORT ===\n\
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

/// Writes `report` into `<crashes_dir>/crash-<unix_secs>.log` (creating parent directories)
/// using `create_new` + atomic counter fallback so concurrent same-second panics never clobber
/// an earlier crash log (`[L-3]`).
///
/// # Errors
/// Returns [`io::Error`] if directory creation or writing fails.
pub fn write_crash_log(crashes_dir: &Path, unix_secs: u64, report: &str) -> io::Result<PathBuf> {
    fs::create_dir_all(crashes_dir)?;
    let pid = std::process::id();
    for attempt in 0..64_u64 {
        let path = if attempt == 0 {
            crashes_dir.join(format!("crash-{unix_secs}.log"))
        } else {
            let seq = CRASH_LOG_SEQ.fetch_add(1, Ordering::Relaxed);
            crashes_dir.join(format!("crash-{unix_secs}-{pid}-{seq}.log"))
        };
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
        "unable to allocate unique crash log filename",
    ))
}

/// Installs the global fatal panic hook once per process, writing timestamped crash logs to
/// `crashes_dir/crash-<unix_secs>.log` while preserving the default stderr panic reporter.
pub fn install_crash_handler(crashes_dir: PathBuf) {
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
            let report = format_crash_report(unix_secs, &message, location.as_deref(), &bt);

            if let Ok(path) = write_crash_log(&crashes_dir, unix_secs, &report) {
                eprintln!(
                    "[rusty-warfare] fatal error — crash log written to {}",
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

#[derive(Debug)]
struct BoundedLogState {
    log_path: PathBuf,
    prev_path: PathBuf,
    max_bytes: u64,
    written_bytes: u64,
    file: Option<fs::File>,
}

impl BoundedLogState {
    fn rotate_live(&mut self) {
        self.file = None;
        let _ = fs::remove_file(&self.prev_path);
        if fs::rename(&self.log_path, &self.prev_path).is_ok()
            && let Ok(fresh) = fs::OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&self.log_path)
        {
            self.written_bytes = 0;
            self.file = Some(fresh);
            return;
        }
        // Recover from transient rename failure (e.g. external log viewer or scanner holding a
        // lock on `prev_path`/`log_path`) by truncating or reopening the live log file instead of
        // permanently disabling runtime file logging for the remainder of the process lifetime.
        if let Ok(truncated) = fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&self.log_path)
        {
            self.written_bytes = 0;
            self.file = Some(truncated);
        } else if let Ok(appended) = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.log_path)
        {
            self.written_bytes = appended.metadata().map_or(0, |m| m.len());
            self.file = Some(appended);
        }
    }

    fn write_bytes(&mut self, buf: &[u8]) {
        let len = u64::try_from(buf.len()).unwrap_or(u64::MAX);
        if self.written_bytes > 0 && self.written_bytes.saturating_add(len) > self.max_bytes {
            self.rotate_live();
        }
        if self.file.is_none()
            && let Ok(reopened) = fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&self.log_path)
        {
            self.written_bytes = reopened.metadata().map_or(0, |m| m.len());
            self.file = Some(reopened);
        }
        if let Some(file) = self.file.as_mut()
            && file.write_all(buf).is_ok()
        {
            self.written_bytes = self.written_bytes.saturating_add(len);
        }
    }
}

/// Zero-dependency bounded desktop runtime log file sink (`<logs_dir>/rw-client.log`).
///
/// Rotates any existing `rw-client.log` exceeding `max_bytes` (`4 MiB` by default) to
/// `rw-client.prev.log` on launch and during long sessions so desktop GUI diagnostics remain
/// available without unbounded disk growth.
#[derive(Clone, Debug)]
pub struct BoundedLogFile {
    inner: Arc<Mutex<BoundedLogState>>,
}

/// Per-event writer handle produced by [`BoundedLogFile`]'s [`tracing_subscriber::fmt::MakeWriter`].
#[derive(Debug)]
pub struct BoundedLogWriter {
    inner: Arc<Mutex<BoundedLogState>>,
}

impl BoundedLogFile {
    /// Opens `<logs_dir>/rw-client.log` with the default `4 MiB` rotation threshold
    /// ([`MAX_RUNTIME_LOG_BYTES`]).
    ///
    /// # Errors
    /// Returns [`io::Error`] if `logs_dir` cannot be created or the log file cannot be opened
    /// for writing (allowing callers to degrade gracefully to stdout-only logging).
    pub fn open(logs_dir: &Path) -> io::Result<Self> {
        Self::open_with_max_bytes(logs_dir, MAX_RUNTIME_LOG_BYTES)
    }

    /// Opens `<logs_dir>/rw-client.log` using a custom `max_bytes` rotation threshold.
    ///
    /// # Errors
    /// Returns [`io::Error`] if `logs_dir` cannot be created, rotation fails, or the log file
    /// cannot be opened for append.
    pub fn open_with_max_bytes(logs_dir: &Path, max_bytes: u64) -> io::Result<Self> {
        fs::create_dir_all(logs_dir)?;
        let log_path = logs_dir.join(RUNTIME_LOG_FILE_NAME);
        let prev_path = logs_dir.join(RUNTIME_PREV_LOG_FILE_NAME);
        let max_bytes = max_bytes.max(1);

        let mut truncate_existing = false;
        if let Ok(meta) = fs::metadata(&log_path)
            && meta.is_file()
            && meta.len() > max_bytes
        {
            let _ = fs::remove_file(&prev_path);
            if fs::rename(&log_path, &prev_path).is_err() {
                // Recover from transient rename locks (e.g. external log viewer on Windows)
                // by truncating the active log file instead of disabling file logging.
                truncate_existing = true;
            }
        }

        let file = if truncate_existing {
            fs::OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&log_path)
                .or_else(|_| {
                    fs::OpenOptions::new()
                        .create(true)
                        .append(true)
                        .open(&log_path)
                })?
        } else {
            fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&log_path)?
        };
        let written_bytes = file.metadata().map_or(0, |m| m.len());

        Ok(Self {
            inner: Arc::new(Mutex::new(BoundedLogState {
                log_path,
                prev_path,
                max_bytes,
                written_bytes,
                file: Some(file),
            })),
        })
    }
}

impl io::Write for BoundedLogWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let mut state = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.write_bytes(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        let mut state = self
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(file) = state.file.as_mut() {
            let _ = file.flush();
        }
        Ok(())
    }
}

impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for BoundedLogFile {
    type Writer = BoundedLogWriter;

    fn make_writer(&'a self) -> Self::Writer {
        BoundedLogWriter {
            inner: Arc::clone(&self.inner),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_test_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = env::temp_dir().join(format!("rw_paths_{tag}_{}_{nanos}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        dir
    }

    #[test]
    fn asset_resolution_honors_env_cwd_exe_and_fhs_priority() {
        let root = temp_test_dir("priority");
        let env_mods = root.join("env_mods");
        let cwd_root = root.join("cwd");
        let cwd_mods = cwd_root.join("mods");
        let exe_root = root.join("prefix").join("bin");
        let exe_mods = exe_root.join("mods");
        let fhs_mods = root
            .join("prefix")
            .join("share")
            .join("rusty-warfare")
            .join("mods");

        fs::create_dir_all(&fhs_mods).unwrap();
        fs::create_dir_all(&exe_root).unwrap();
        let empty_cwd = root.join("empty_cwd");
        fs::create_dir_all(&empty_cwd).unwrap();

        // 4. Only Unix FHS exists -> picks exe_dir/../share/rusty-warfare/mods
        let p4 = resolve_asset_dir_with(None, Some(&empty_cwd), Some(&exe_root), "mods");
        assert_eq!(p4, fhs_mods);

        // 3. exe_dir/mods beats Unix FHS
        fs::create_dir_all(&exe_mods).unwrap();
        let p3 = resolve_asset_dir_with(None, Some(&empty_cwd), Some(&exe_root), "mods");
        assert_eq!(p3, exe_mods);

        // 2. CWD ./mods beats exe_dir/mods
        fs::create_dir_all(&cwd_mods).unwrap();
        let p2 = resolve_asset_dir_with(None, Some(&cwd_root), Some(&exe_root), "mods");
        assert_eq!(p2, cwd_mods);

        // 1. Env override beats everything
        fs::create_dir_all(&env_mods).unwrap();
        let p1 = resolve_asset_dir_with(Some(&env_mods), Some(&cwd_root), Some(&exe_root), "mods");
        assert_eq!(p1, env_mods);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn crash_log_writes_structured_timestamped_file() {
        let root = temp_test_dir("crash");
        let crashes = root.join("crashes");
        let report = format_crash_report(
            1_700_000_123,
            "simulated fatal renderer fault",
            Some("crates/client/src/main.rs:42:5"),
            "0: rw_client::main",
        );
        assert!(report.contains("version:"));
        assert!(report.contains(env::consts::OS));
        assert!(report.contains(env::consts::ARCH));
        assert!(report.contains("simulated fatal renderer fault"));
        assert!(report.contains("crates/client/src/main.rs:42:5"));

        let path = write_crash_log(&crashes, 1_700_000_123, &report).unwrap();
        assert_eq!(path, crashes.join("crash-1700000123.log"));
        let disk = fs::read_to_string(&path).unwrap();
        assert_eq!(disk, report);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn w17_ensure_user_dirs_screenshots_dir_and_workspace_parent_fallback() {
        let root = temp_test_dir("user_dirs_and_fallback");
        let data_dir = root.join("isolated_user_data");
        let paths = ClientPaths::with_data_dir(data_dir.clone());
        assert_eq!(paths.settings_path, data_dir.join("settings.toml"));
        assert_eq!(paths.screenshots_dir(), data_dir.join("screenshots"));

        paths
            .ensure_user_dirs()
            .expect("ensure_user_dirs creates all subdirectories in temp dir");
        assert!(paths.data_dir.is_dir());
        assert!(paths.replays_dir.is_dir());
        assert!(paths.saves_dir.is_dir());
        assert!(paths.crashes_dir.is_dir());
        assert!(paths.screenshots_dir().is_dir());

        // Public `resolve_mods_dir`, `resolve_maps_dir`, and `resolve_asset_dir` work cleanly
        assert!(resolve_mods_dir().is_dir());
        assert!(resolve_maps_dir().is_dir());
        assert_eq!(
            resolve_asset_dir("RW_NONEXISTENT_ENV_VAR_W17", "w17_missing_folder"),
            PathBuf::from("w17_missing_folder")
        );

        // Workspace parent fallback (depth 1 & depth 2) when CWD is nested inside workspace
        let ws_root = root.join("workspace");
        let ws_mods = ws_root.join("mods");
        let nested_d1 = ws_root.join("crates");
        let nested_d2 = nested_d1.join("client");
        fs::create_dir_all(&ws_mods).unwrap();
        fs::create_dir_all(&nested_d2).unwrap();
        assert_eq!(
            resolve_asset_dir_with(None, Some(&nested_d1), None, "mods"),
            ws_mods
        );
        assert_eq!(
            resolve_asset_dir_with(None, Some(&nested_d2), None, "mods"),
            ws_mods
        );
        // Non-existent env override falls through cleanly, and completely missing folder returns relative fallback
        let bogus_env = root.join("does_not_exist");
        let empty_dir = root.join("empty_only");
        fs::create_dir_all(&empty_dir).unwrap();
        assert_eq!(
            resolve_asset_dir_with(
                Some(&bogus_env),
                Some(&empty_dir),
                Some(&empty_dir),
                "w17_absent_assets"
            ),
            PathBuf::from("w17_absent_assets")
        );

        // Second crash log at identical timestamp appends PID suffix instead of overwriting
        let c1 = write_crash_log(&paths.crashes_dir, 42, "first").unwrap();
        let c2 = write_crash_log(&paths.crashes_dir, 42, "second").unwrap();
        assert_ne!(c1, c2);
        assert_eq!(fs::read_to_string(&c1).unwrap(), "first");
        assert_eq!(fs::read_to_string(&c2).unwrap(), "second");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn bounded_log_file_rotates_on_launch_above_4_mib_and_caps_in_session_growth() {
        use tracing_subscriber::fmt::MakeWriter as _;

        let root = temp_test_dir("bounded_log_rotation");
        let logs_dir = root.join("logs");
        let log_path = logs_dir.join(RUNTIME_LOG_FILE_NAME);
        let prev_path = logs_dir.join(RUNTIME_PREV_LOG_FILE_NAME);

        // 1. Fresh launch creates logs/rw-client.log and appends when <= 4 MiB.
        let writer = BoundedLogFile::open(&logs_dir).expect("open fresh runtime log");
        writer
            .make_writer()
            .write_all(b"session-1 line\n")
            .expect("write session 1");
        assert!(!prev_path.exists());

        let writer2 = BoundedLogFile::open(&logs_dir).expect("reopen small runtime log");
        writer2
            .make_writer()
            .write_all(b"session-2 line\n")
            .expect("write session 2");
        assert!(!prev_path.exists());
        let combined = fs::read_to_string(&log_path).expect("read appended log");
        assert!(combined.contains("session-1 line"));
        assert!(combined.contains("session-2 line"));

        // 2. Existing log > 4 MiB rotates to rw-client.prev.log on launch.
        let oversized_len = usize::try_from(MAX_RUNTIME_LOG_BYTES + 1).expect("4 MiB + 1 fits");
        let oversized = vec![b'X'; oversized_len];
        fs::write(&log_path, &oversized).expect("seed > 4 MiB log");
        let writer3 = BoundedLogFile::open(&logs_dir).expect("rotate oversized log on launch");
        writer3
            .make_writer()
            .write_all(b"post-rotation entry\n")
            .expect("write post-rotation entry");

        assert!(
            prev_path.is_file(),
            "oversized rw-client.log must rotate to rw-client.prev.log"
        );
        assert_eq!(
            fs::metadata(&prev_path).expect("prev metadata").len(),
            MAX_RUNTIME_LOG_BYTES + 1
        );
        assert_eq!(
            fs::read_to_string(&log_path).expect("read fresh active log"),
            "post-rotation entry\n"
        );

        // 3. In-session writes past the limit also rotate without unbounded growth.
        let bounded_dir = root.join("logs_small_limit");
        let small = BoundedLogFile::open_with_max_bytes(&bounded_dir, 32)
            .expect("open small-limit bounded log");
        small
            .make_writer()
            .write_all(b"01234567890123456789012345\n")
            .expect("first write");
        small
            .make_writer()
            .write_all(b"triggers-live-rotation\n")
            .expect("second write rotates");
        assert_eq!(
            fs::read_to_string(bounded_dir.join(RUNTIME_PREV_LOG_FILE_NAME)).expect("prev"),
            "01234567890123456789012345\n"
        );
        assert_eq!(
            fs::read_to_string(bounded_dir.join(RUNTIME_LOG_FILE_NAME)).expect("active"),
            "triggers-live-rotation\n"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn bounded_log_file_degrades_gracefully_on_unwritable_and_readonly_paths() {
        let root = temp_test_dir("bounded_log_readonly");
        // Regular file occupying the logs directory path fails on every platform (even as root).
        let blocking_file = root.join("blocked_logs");
        fs::write(&blocking_file, b"not a directory").expect("create blocking file");
        assert!(
            BoundedLogFile::open(&blocking_file).is_err(),
            "file-blocked logs dir must return Err without panicking"
        );
        assert!(
            BoundedLogFile::open(&blocking_file.join("nested")).is_err(),
            "nested path under file-blocked parent must return Err without panicking"
        );

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;

            let ro_dir = root.join("readonly_logs");
            fs::create_dir_all(&ro_dir).expect("create ro_dir");
            fs::set_permissions(&ro_dir, fs::Permissions::from_mode(0o555))
                .expect("chmod 0555 ro_dir");

            // Confirm the OS enforces read-only permissions for the current user (non-root).
            if fs::File::create(ro_dir.join("probe.tmp")).is_err() {
                assert!(
                    BoundedLogFile::open(&ro_dir).is_err(),
                    "read-only logs dir must return Err cleanly for stdout fallback"
                );
            }

            let _ = fs::set_permissions(&ro_dir, fs::Permissions::from_mode(0o755));
        }

        let _ = fs::remove_dir_all(&root);
    }
}
