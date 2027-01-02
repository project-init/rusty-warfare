//! Stage 3 live sandbox hot-reload manager with atomic rollback on parse/compile failure.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use rw_types::{AbilityId, BakedRegistry, UnitTypeId, WeaponId};

use crate::error::ModError;
use crate::loader::{
    LoadedModPack, MAX_MOD_FILE_BYTES, ModLoadOptions, ModLoader, collect_tracked_files,
    read_mod_file,
};
use crate::runtime::LuauRuntime;
use crate::sandbox::LuauRuntimeConfig;

/// Deterministic file change fingerprint combining mtime, byte length, and BLAKE3 content hash.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct FileFingerprint {
    /// Last modification timestamp in nanoseconds since `UNIX_EPOCH` (`0` if unavailable).
    pub modified_unix_nanos: u128,
    /// File length in bytes.
    pub len: u64,
    /// Exact BLAKE3 content digest of the file.
    pub blake3: [u8; 32],
}

/// Outcome returned by [`HotReloadManager::poll_changes`] or [`HotReloadManager::force_reload`].
#[derive(Debug)]
pub enum HotReloadOutcome {
    /// No tracked TOML or Luau files changed since the last check.
    Unchanged,
    /// Modified files compiled and baked cleanly; active registry and runtime were atomically swapped.
    Reloaded {
        /// Paths of added, modified, or deleted files that triggered this reload.
        changed_files: Vec<PathBuf>,
        /// New canonical [`BakedRegistry::content_hash`].
        registry_hash: [u8; 32],
        /// Total loaded mod count.
        mod_count: usize,
    },
    /// Reload failed; the previous last-good [`LoadedModPack`] and [`LuauRuntime`] remain active.
    RolledBack {
        /// Paths whose edits triggered the failed reload attempt.
        changed_files: Vec<PathBuf>,
        /// Exact human-readable diagnostic message for display in the Sandbox HUD.
        error_message: String,
        /// Underlying structured [`ModError`].
        error: ModError,
    },
}

#[derive(Clone, Debug, Default)]
struct Scan {
    files: BTreeMap<PathBuf, FileFingerprint>,
    manifest_ids: BTreeMap<PathBuf, String>,
}

/// Watches a mods directory for TOML, Luau, and asset (`.png`, `.wav`, `.tmx`) edits
/// and reloads atomically with rollback protection.
#[derive(Debug)]
pub struct HotReloadManager {
    mods_dir: PathBuf,
    loader: ModLoader,
    runtime_config: LuauRuntimeConfig,
    load_options: ModLoadOptions,
    active_pack: LoadedModPack,
    active_runtime: LuauRuntime,
    /// Monotonically preserved prototype IDs across live hot-reloads so adding/removing entries
    /// never shifts or corrupts live `SimWorld` unit/weapon/ability handles.
    preserved_unit_ids: BTreeMap<String, UnitTypeId>,
    preserved_weapon_ids: BTreeMap<String, WeaponId>,
    preserved_ability_ids: BTreeMap<String, AbilityId>,
    fingerprints: Scan,
    active_folders: BTreeMap<PathBuf, String>,
    last_error: Option<String>,
}

impl HotReloadManager {
    /// Performs initial load using default [`ModLoadOptions`] and begins tracking all
    /// `.toml`, `.luau`, `.png`, `.wav`, and `.tmx` files under `mods_dir`.
    ///
    /// # Errors
    /// Returns [`ModError`] if the initial mod directory load fails.
    pub fn new(
        mods_dir: impl Into<PathBuf>,
        runtime_config: LuauRuntimeConfig,
    ) -> Result<Self, ModError> {
        Self::new_with_options(mods_dir, runtime_config, ModLoadOptions::default())
    }

    /// Performs initial load with explicit [`ModLoadOptions`] (enabled mod filter, load order,
    /// and community mod error isolation) and begins tracking `.toml`, `.luau`, `.png`, `.wav`,
    /// and `.tmx` files under `mods_dir`.
    ///
    /// # Errors
    /// Returns [`ModError`] if the initial mod directory load fails.
    pub fn new_with_options(
        mods_dir: impl Into<PathBuf>,
        runtime_config: LuauRuntimeConfig,
        load_options: ModLoadOptions,
    ) -> Result<Self, ModError> {
        let mods_dir = mods_dir.into();
        let loader = ModLoader::with_patch_config(runtime_config);
        let fingerprints = scan_fingerprints(&mods_dir, load_options.isolate_errors)?;
        let mut active_pack = loader.load_directory_with_options(&mods_dir, &load_options)?;
        let mut active_runtime = LuauRuntime::new(runtime_config)?;
        if load_options.isolate_errors {
            let rt_diags = active_runtime.load_mod_pack_isolated(&active_pack)?;
            active_pack.mod_diagnostics.extend(rt_diags);
        } else {
            active_runtime.load_mod_pack(&active_pack)?;
        }

        let preserved_unit_ids = active_pack.unit_ids_by_name.clone();
        let preserved_weapon_ids = active_pack.weapon_ids_by_name.clone();
        let preserved_ability_ids = active_pack.ability_ids_by_name.clone();

        Ok(Self {
            mods_dir,
            loader,
            runtime_config,
            load_options,
            active_pack,
            active_runtime,
            preserved_unit_ids,
            preserved_weapon_ids,
            preserved_ability_ids,
            active_folders: fingerprints.manifest_ids.clone(),
            fingerprints,
            last_error: None,
        })
    }

    /// Returns the active [`ModLoadOptions`] applied during initial load and hot-reloads.
    #[must_use]
    pub const fn load_options(&self) -> &ModLoadOptions {
        &self.load_options
    }

    /// Updates the [`ModLoadOptions`] applied on subsequent reloads.
    pub fn set_load_options(&mut self, load_options: ModLoadOptions) {
        self.load_options = load_options;
    }

    /// Returns the currently active, validated [`LoadedModPack`].
    #[must_use]
    pub const fn mod_pack(&self) -> &LoadedModPack {
        &self.active_pack
    }

    /// Returns the currently active immutable [`BakedRegistry`].
    #[must_use]
    pub const fn registry(&self) -> &BakedRegistry {
        &self.active_pack.registry
    }

    /// Returns an immutable reference to the active [`LuauRuntime`].
    #[must_use]
    pub const fn runtime(&self) -> &LuauRuntime {
        &self.active_runtime
    }

    /// Returns a mutable reference to the active [`LuauRuntime`].
    pub const fn runtime_mut(&mut self) -> &mut LuauRuntime {
        &mut self.active_runtime
    }

    /// Returns the last hot-reload error message if the most recent reload rolled back.
    #[must_use]
    pub fn last_error(&self) -> Option<&str> {
        self.last_error.as_deref()
    }

    /// Returns the number of tracked `.toml`, `.luau`, `.png`, `.wav`, and `.tmx` files.
    #[must_use]
    pub fn tracked_file_count(&self) -> usize {
        self.fingerprints.files.len()
    }

    /// Polls the mods directory for any added, deleted, or modified `.toml`, `.luau`, `.png`,
    /// `.wav`, or `.tmx` files (comparing mtime, length, and BLAKE3 digest). Reloads cleanly on
    /// valid changes or rolls back while preserving the last-good registry and runtime on error.
    pub fn poll_changes(&mut self) -> HotReloadOutcome {
        self.reload_if_changed(false)
    }

    /// Unconditionally reloads all mods in `mods_dir`, rolling back cleanly on failure.
    pub fn force_reload(&mut self) -> HotReloadOutcome {
        self.reload_if_changed(true)
    }

    fn reload_if_changed(&mut self, force: bool) -> HotReloadOutcome {
        match self.poll_changed_files() {
            Ok(files) if !force && files.is_empty() => HotReloadOutcome::Unchanged,
            Ok(files) => self.attempt_reload(files),
            Err(error) => {
                let error_message = error.to_string();
                self.last_error = Some(error_message.clone());
                HotReloadOutcome::RolledBack {
                    changed_files: Vec::new(),
                    error_message,
                    error,
                }
            }
        }
    }

    /// Acknowledges edits without changing the active pack or runtime. A failed or
    /// no-op reload will not repeatedly trigger until the next edit.
    ///
    /// # Errors
    /// Returns an I/O error if the directory cannot be scanned.
    pub fn poll_changed_files(&mut self) -> Result<Vec<PathBuf>, ModError> {
        let fingerprints = scan_fingerprints(&self.mods_dir, self.load_options.isolate_errors)?;
        let changed = diff_fingerprints(&self.fingerprints.files, &fingerprints.files);
        self.fingerprints = fingerprints;
        Ok(changed)
    }

    /// Prepares a replacement for hosts that must validate live references before committing.
    /// Dropping the result leaves this manager, including its ID assignments, untouched.
    ///
    /// # Errors
    /// Returns the scan, load, or script initialization error.
    pub fn stage_reload(&self) -> Result<Self, ModError> {
        self.prepare(scan_fingerprints(
            &self.mods_dir,
            self.load_options.isolate_errors,
        )?)
    }

    fn prepare(&self, fingerprints: Scan) -> Result<Self, ModError> {
        // Folders may have a version suffix. Pin their declared identity across edits.
        for (path, old_id) in &self.active_folders {
            if let Some(id) = fingerprints.manifest_ids.get(path)
                && id != old_id
                && self.active_pack.manifests.iter().any(|m| &m.id == old_id)
            {
                return Err(ModError::InvalidValue {
                    context: path.display().to_string(),
                    message: format!("active mod ID changed from '{old_id}' to '{id}'"),
                });
            }
        }
        let mut pack = self.loader.load_directory_with_options_preserving_ids(
            &self.mods_dir,
            &self.load_options,
            &self.preserved_unit_ids,
            &self.preserved_weapon_ids,
            &self.preserved_ability_ids,
        )?;
        let mut runtime = LuauRuntime::new(self.runtime_config)?;
        if self.load_options.isolate_errors {
            let diagnostics = runtime.load_mod_pack_isolated(&pack)?;
            pack.mod_diagnostics.extend(diagnostics);
        } else {
            runtime.load_mod_pack(&pack)?;
        }
        // Isolation can skip a broken add-on at startup. Do not turn an edit
        // error into the removal of an already working pack on live reload.
        if let Some(diagnostic) = pack.mod_diagnostics.iter().find(|d| {
            d.skipped
                && !self
                    .active_pack
                    .mod_diagnostics
                    .iter()
                    .any(|old| old.skipped && old.mod_id == d.mod_id)
        }) {
            return Err(ModError::InvalidValue {
                context: format!("reload of mod '{}'", diagnostic.mod_id),
                message: diagnostic.message.clone(),
            });
        }
        if let Some(mode) = self.active_runtime.game_mode_active() {
            runtime.seed_game_mode_state(&mode)?;
        }
        let mut units = self.preserved_unit_ids.clone();
        let mut weapons = self.preserved_weapon_ids.clone();
        let mut abilities = self.preserved_ability_ids.clone();
        units.extend(pack.unit_ids_by_name.clone());
        weapons.extend(pack.weapon_ids_by_name.clone());
        abilities.extend(pack.ability_ids_by_name.clone());
        Ok(Self {
            mods_dir: self.mods_dir.clone(),
            loader: self.loader.clone(),
            runtime_config: self.runtime_config,
            load_options: self.load_options.clone(),
            active_pack: pack,
            active_runtime: runtime,
            preserved_unit_ids: units,
            preserved_weapon_ids: weapons,
            preserved_ability_ids: abilities,
            active_folders: fingerprints.manifest_ids.clone(),
            fingerprints,
            last_error: None,
        })
    }

    fn attempt_reload(&mut self, changed_files: Vec<PathBuf>) -> HotReloadOutcome {
        match self.prepare(self.fingerprints.clone()) {
            Ok(candidate) => {
                if self.active_pack == candidate.active_pack {
                    self.active_folders = candidate.active_folders;
                } else {
                    *self = candidate;
                }
                self.last_error = None;
                HotReloadOutcome::Reloaded {
                    changed_files,
                    registry_hash: self.active_pack.registry.content_hash,
                    mod_count: self.active_pack.manifests.len(),
                }
            }
            Err(error) => {
                let error_message = error.to_string();
                self.last_error = Some(error_message.clone());
                HotReloadOutcome::RolledBack {
                    changed_files,
                    error_message,
                    error,
                }
            }
        }
    }
}

fn is_tracked_hot_reload_asset(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| {
            ext.eq_ignore_ascii_case("toml")
                || ext.eq_ignore_ascii_case("luau")
                || ext.eq_ignore_ascii_case("png")
                || ext.eq_ignore_ascii_case("wav")
                || ext.eq_ignore_ascii_case("tmx")
        })
}

fn scan_fingerprints(mods_dir: &Path, isolate_errors: bool) -> Result<Scan, ModError> {
    let mut scan = Scan::default();
    let root = fs::canonicalize(mods_dir).map_err(|e| ModError::Io {
        path: mods_dir.into(),
        message: e.to_string(),
    })?;
    for path in collect_tracked_files(mods_dir, isolate_errors)? {
        if !is_tracked_hot_reload_asset(&path) {
            continue;
        }
        let canonical = fs::canonicalize(&path).map_err(|e| ModError::Io {
            path: path.clone(),
            message: e.to_string(),
        })?;
        if !canonical.starts_with(&root) {
            return Err(ModError::InvalidValue {
                context: path.display().to_string(),
                message: "tracked path escapes mods directory".into(),
            });
        }
        let meta = fs::symlink_metadata(&path).map_err(|e| ModError::Io {
            path: path.clone(),
            message: e.to_string(),
        })?;
        if !meta.is_file() {
            continue;
        }
        let modified_unix_nanos = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_nanos());
        let blake3 = if isolate_errors && meta.len() > MAX_MOD_FILE_BYTES {
            // Track additions and removals even when the loader will skip this file.
            [0; 32]
        } else {
            let bytes = read_mod_file(&canonical)?;
            if path.file_name().is_some_and(|file| file == "mod.toml")
                && path.parent().and_then(Path::parent) == Some(mods_dir)
                && let Ok(text) = std::str::from_utf8(&bytes)
                && let Ok(manifest) = toml::from_str::<crate::schema::ModManifest>(text)
            {
                scan.manifest_ids.insert(path.clone(), manifest.id);
            }
            *blake3::hash(&bytes).as_bytes()
        };
        scan.files.insert(
            path,
            FileFingerprint {
                modified_unix_nanos,
                len: meta.len(),
                blake3,
            },
        );
    }
    Ok(scan)
}

fn diff_fingerprints(
    old: &BTreeMap<PathBuf, FileFingerprint>,
    new: &BTreeMap<PathBuf, FileFingerprint>,
) -> Vec<PathBuf> {
    let mut changed = Vec::new();
    for (path, new_fp) in new {
        match old.get(path) {
            Some(old_fp)
                if old_fp.blake3 == new_fp.blake3
                    && old_fp.len == new_fp.len
                    && old_fp.modified_unix_nanos == new_fp.modified_unix_nanos => {}
            _ => changed.push(path.clone()),
        }
    }
    for path in old.keys() {
        if !new.contains_key(path) {
            changed.push(path.clone());
        }
    }
    changed.sort();
    changed
}
