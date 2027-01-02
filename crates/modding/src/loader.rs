//! Stage 1 `ModLoader`: mod folder discovery, deterministic BLAKE3 content hashing,
//! semantic-version dependency resolution via deterministic topological sort, declarative
//! TOML loading, load-time Luau patching, and flat [`BakedRegistry`] compilation.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Read;
use std::path::{Component, Path, PathBuf};

/// Hard directory traversal recursion limit inside mod directories.
const MAX_MOD_DIR_DEPTH: usize = 32;

use rw_types::{AbilityId, BakedRegistry, ModManifestMeta, UnitTypeId, WeaponId};

use crate::error::ModError;
#[cfg(feature = "luau")]
use crate::patcher::apply_luau_patch_with_attribution;
#[cfg(feature = "luau")]
use crate::sandbox::LuauRuntimeConfig;
use crate::schema::{
    AbilityDraft, BakedTurretInput, GameModeDraft, GameModeProto, ModManifest, ModValidationReport,
    PrototypeDrafts, UnitDraft, WeaponDraft, bake_ability, bake_game_mode, bake_unit_with_units,
    bake_weapon, qualify_code_name,
};
use crate::semver::{SemVer, VersionReq};

/// Per-draft Pass-2 (`data/patches.luau`) mutation & deletion attribution so Pass-3 baking
/// failures blame the offending patching mod rather than `"core"`.
#[derive(Clone, Debug, Default)]
pub(crate) struct PatchAttribution {
    pub unit_patcher: BTreeMap<String, String>,
    pub weapon_patcher: BTreeMap<String, String>,
    pub ability_patcher: BTreeMap<String, String>,
    pub game_mode_patcher: BTreeMap<String, String>,
    pub deleted_units: BTreeMap<String, String>,
    pub deleted_weapons: BTreeMap<String, String>,
    pub deleted_abilities: BTreeMap<String, String>,
    pub unit_sprite_owner: BTreeMap<String, String>,
    pub turret_sprite_owner: BTreeMap<(String, String), String>,
    pub weapon_sfx_owner: BTreeMap<String, String>,
    pub unit_visual_scale_owner: BTreeMap<String, String>,
}

/// Stage 2 Luau runtime script discovered in a mod package.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LoadedRuntimeScript {
    /// Owning mod ID.
    pub mod_id: String,
    /// Relative script path inside the mod directory (POSIX `/` normalized).
    pub relative_path: String,
    /// Raw Luau script source.
    pub source: String,
    /// BLAKE3 digest of `source`.
    pub content_hash: [u8; 32],
}

/// Options controlling mod filtering, load-order tie-breaking, and per-mod error isolation.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ModLoadOptions {
    /// Optional allow-list of enabled mod IDs (`None` = load all discovered mods).
    /// `"core"` is always kept enabled when present.
    pub enabled_mods: Option<BTreeSet<String>>,
    /// Optional preferred load order for independent mods (dependency DAG constraints always take
    /// precedence, and `"core"` is always prioritized first).
    pub load_order: Vec<String>,
    /// When `true`, errors in non-`"core"` community mods are isolated, logged in
    /// [`LoadedModPack::mod_diagnostics`], and skipped without rolling back `"core"` or healthy mods.
    pub isolate_errors: bool,
}

/// Diagnostic recorded while loading mods (e.g. when a broken community mod is skipped under
/// [`ModLoadOptions::isolate_errors`]).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ModDiagnostic {
    /// Mod ID (or folder name if `mod.toml` could not be parsed).
    pub mod_id: String,
    /// Human-readable error or warning detail.
    pub message: String,
    /// `true` if the mod was skipped because it failed to load.
    pub skipped: bool,
}

/// Custom `.tmx` map bundled inside `mods/<mod_id>/maps/*.tmx`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ModMapEntry {
    /// Owning mod ID.
    pub mod_id: String,
    /// Stable namespaced map identifier (`"<mod_id>:<stem>"`).
    pub map_id: String,
    /// Relative POSIX path inside the mod directory (e.g. `"maps/arena.tmx"`).
    pub relative_path: String,
    /// Canonical filesystem path to the `.tmx` file.
    pub path: PathBuf,
}

/// Complete immutable output of Stage 1 loading, patching, and flat baking.
#[derive(Clone, Debug, PartialEq)]
pub struct LoadedModPack {
    /// Validated immutable [`BakedRegistry`] with canonical BLAKE3 `content_hash`.
    pub registry: BakedRegistry,
    /// Resolved mod manifests in deterministic topological load order.
    pub manifests: Vec<ModManifest>,
    /// Baked game mode presets sorted by `code_name`.
    pub game_modes: Vec<GameModeProto>,
    /// Multi-turret mounts keyed by dense [`UnitTypeId`].
    pub unit_turrets: BTreeMap<UnitTypeId, Vec<BakedTurretInput>>,
    /// Lookup table from namespaced unit `code_name` to dense [`UnitTypeId`].
    pub unit_ids_by_name: BTreeMap<String, UnitTypeId>,
    /// Lookup table from namespaced weapon `code_name` to dense [`WeaponId`].
    pub weapon_ids_by_name: BTreeMap<String, WeaponId>,
    /// Lookup table from namespaced ability `code_name` to dense [`AbilityId`].
    pub ability_ids_by_name: BTreeMap<String, AbilityId>,
    /// Runtime Luau entry scripts in deterministic mod load order.
    pub runtime_scripts: Vec<LoadedRuntimeScript>,
    /// Composite BLAKE3 digest over all mod bundles, baked registry, game modes, scripts, and tracked assets.
    pub bundle_hash: [u8; 32],
    /// Non-fatal diagnostics (including skipped broken community mods when `isolate_errors` is set).
    pub mod_diagnostics: Vec<ModDiagnostic>,
    /// Resolved absolute PNG sprite paths declared on unit prototypes.
    pub unit_sprites: BTreeMap<UnitTypeId, PathBuf>,
    /// Resolved absolute PNG turret sprite paths keyed by `(UnitTypeId, turret_name)`.
    pub turret_sprites: BTreeMap<(UnitTypeId, String), PathBuf>,
    /// Resolved absolute custom weapon SFX asset paths keyed by [`WeaponId`].
    pub weapon_sfx: BTreeMap<WeaponId, PathBuf>,
    /// Custom `.tmx` skirmish maps bundled inside loaded mods (`mods/<id>/maps/*.tmx`).
    pub mod_maps: Vec<ModMapEntry>,
}

impl LoadedModPack {
    /// Extracts the baked [`rw_types::TurretProto`] map ready for `rw_sim::SimWorld::apply_unit_turrets`.
    #[must_use]
    pub fn sim_unit_turrets(&self) -> BTreeMap<UnitTypeId, Vec<rw_types::TurretProto>> {
        let mut out = BTreeMap::new();
        for unit in &self.registry.units {
            if !unit.traits.turrets.is_empty() {
                out.insert(unit.id, unit.traits.turrets.clone());
            }
        }
        out
    }
}

/// Discovered mod package before dependency resolution.
#[derive(Clone, Debug)]
struct DiscoveredMod {
    dir: PathBuf,
    manifest: ModManifest,
    content_hash: [u8; 32],
}

/// Stage 1 mod directory loader, dependency resolver, patch runner, and registry baker.
#[derive(Clone, Debug)]
pub struct ModLoader {
    #[cfg(feature = "luau")]
    patch_config: LuauRuntimeConfig,
}

impl Default for ModLoader {
    fn default() -> Self {
        Self::new()
    }
}

impl ModLoader {
    /// Creates a new [`ModLoader`] using default sandbox limits for `data/patches.luau`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            #[cfg(feature = "luau")]
            patch_config: LuauRuntimeConfig::default(),
        }
    }

    /// Creates a [`ModLoader`] with custom Luau sandbox limits for load-time patching.
    #[cfg(feature = "luau")]
    #[must_use]
    pub const fn with_patch_config(patch_config: LuauRuntimeConfig) -> Self {
        Self { patch_config }
    }

    /// Scans `mods_dir` for mod folders containing `mod.toml`, resolves dependencies via
    /// deterministic topological sort, parses TOML prototypes, executes `data/patches.luau`
    /// scripts in dependency order, and bakes an immutable [`LoadedModPack`].
    ///
    /// # Errors
    /// Returns [`ModError`] on I/O, TOML syntax, missing/mismatched/cyclic dependencies,
    /// Luau patch errors, broken cross-references, or registry validation errors.
    pub fn load_directory(&self, mods_dir: &Path) -> Result<LoadedModPack, ModError> {
        let empty_units = BTreeMap::new();
        let empty_weapons = BTreeMap::new();
        let empty_abilities = BTreeMap::new();
        self.load_directory_preserving_ids(mods_dir, &empty_units, &empty_weapons, &empty_abilities)
    }

    /// Loads mods under `mods_dir` according to [`ModLoadOptions`] (mod enable/disable filter,
    /// preferred load order, and optional per-mod error isolation).
    ///
    /// # Errors
    /// Returns [`ModError`] if `"core"` fails, `mods_dir` does not exist, or any mod fails when
    /// `options.isolate_errors` is `false`.
    pub fn load_directory_with_options(
        &self,
        mods_dir: &Path,
        options: &ModLoadOptions,
    ) -> Result<LoadedModPack, ModError> {
        let empty_units = BTreeMap::new();
        let empty_weapons = BTreeMap::new();
        let empty_abilities = BTreeMap::new();
        self.load_directory_with_options_preserving_ids(
            mods_dir,
            options,
            &empty_units,
            &empty_weapons,
            &empty_abilities,
        )
    }

    /// Loads and bakes `mods_dir` while preserving existing prototype ID assignments from an
    /// active session (used during live Sandbox hot-reload so adding or removing prototypes
    /// never shifts or corrupts live [`UnitTypeId`], [`WeaponId`], or [`AbilityId`] handles).
    ///
    /// # Errors
    /// Returns [`ModError`] on I/O, TOML syntax, dependency, patch, or registry validation errors.
    pub fn load_directory_preserving_ids(
        &self,
        mods_dir: &Path,
        preserved_units: &BTreeMap<String, UnitTypeId>,
        preserved_weapons: &BTreeMap<String, WeaponId>,
        preserved_abilities: &BTreeMap<String, AbilityId>,
    ) -> Result<LoadedModPack, ModError> {
        self.load_directory_with_options_preserving_ids(
            mods_dir,
            &ModLoadOptions::default(),
            preserved_units,
            preserved_weapons,
            preserved_abilities,
        )
    }

    /// Loads and bakes `mods_dir` with explicit [`ModLoadOptions`] and preserved prototype IDs.
    ///
    /// # Errors
    /// Returns [`ModError`] on fatal directory / `"core"` errors, or on any mod error when
    /// `options.isolate_errors` is `false`.
    #[allow(clippy::too_many_lines)]
    pub fn load_directory_with_options_preserving_ids(
        &self,
        mods_dir: &Path,
        options: &ModLoadOptions,
        preserved_units: &BTreeMap<String, UnitTypeId>,
        preserved_weapons: &BTreeMap<String, WeaponId>,
        preserved_abilities: &BTreeMap<String, AbilityId>,
    ) -> Result<LoadedModPack, ModError> {
        let mut diagnostics = Vec::new();
        let mut discovered = discover_mods(mods_dir, options.isolate_errors, &mut diagnostics)?;

        if let Some(enabled) = &options.enabled_mods {
            discovered.retain(|id, _| id == "core" || enabled.contains(id));
        }

        let ordered = if options.isolate_errors {
            resolve_dependencies_isolated(&mut discovered, &options.load_order, &mut diagnostics)?
        } else {
            resolve_dependencies(&discovered, &options.load_order)?
        };

        let mut active_mods = ordered;
        loop {
            match self.compile_mod_set(
                &active_mods,
                options.isolate_errors,
                preserved_units,
                preserved_weapons,
                preserved_abilities,
                &diagnostics,
            ) {
                Ok(pack) => return Ok(pack),
                Err(boxed) => {
                    let (bad_opt, err) = *boxed;
                    if let Some(bad_mod_id) = bad_opt
                        && options.isolate_errors
                        && bad_mod_id != "core"
                        && active_mods.iter().any(|pkg| pkg.manifest.id == bad_mod_id)
                    {
                        diagnostics.push(ModDiagnostic {
                            mod_id: bad_mod_id.clone(),
                            message: err.to_string(),
                            skipped: true,
                        });
                        active_mods.retain(|pkg| pkg.manifest.id != bad_mod_id);
                        let mut remaining: BTreeMap<String, DiscoveredMod> = active_mods
                            .into_iter()
                            .map(|pkg| (pkg.manifest.id.clone(), pkg))
                            .collect();
                        active_mods = resolve_dependencies_isolated(
                            &mut remaining,
                            &options.load_order,
                            &mut diagnostics,
                        )?;
                    } else {
                        return Err(err);
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    #[cfg_attr(not(feature = "luau"), allow(clippy::unused_self))]
    fn compile_mod_set(
        &self,
        ordered: &[DiscoveredMod],
        isolate_errors: bool,
        preserved_units: &BTreeMap<String, UnitTypeId>,
        preserved_weapons: &BTreeMap<String, WeaponId>,
        preserved_abilities: &BTreeMap<String, AbilityId>,
        diagnostics: &[ModDiagnostic],
    ) -> Result<LoadedModPack, AttributedError> {
        let mut drafts = PrototypeDrafts::default();
        let mut manifests = Vec::with_capacity(ordered.len());
        let mut mods_meta = Vec::with_capacity(ordered.len());
        let mut runtime_scripts = Vec::new();
        let mut effective_preserved_units = preserved_units.clone();
        let mut effective_preserved_weapons = preserved_weapons.clone();
        let mut effective_preserved_abilities = preserved_abilities.clone();
        let mut mod_dirs = BTreeMap::new();
        let mut mod_maps = Vec::new();
        let mut loaded_pkgs: Vec<&DiscoveredMod> = Vec::with_capacity(ordered.len());

        // Pass 1: Load all declarative TOML prototypes, optional ID manifests, runtime scripts, and bundled maps.
        for pkg in ordered {
            let mut next_drafts = if isolate_errors && pkg.manifest.id != "core" {
                drafts.clone()
            } else {
                PrototypeDrafts::default()
            };
            let target_drafts = if isolate_errors && pkg.manifest.id != "core" {
                &mut next_drafts
            } else {
                &mut drafts
            };

            let step_res = (|| -> Result<Pass1Output, ModError> {
                load_mod_toml_data(pkg, target_drafts)?;
                let id_manifest = load_mod_id_manifest(pkg, target_drafts)?;
                let scripts = load_mod_runtime_scripts(pkg)?;
                let maps = discover_mod_maps(pkg)?;
                Ok(Pass1Output {
                    id_manifest,
                    scripts,
                    maps,
                })
            })();

            match step_res {
                Ok(Pass1Output {
                    id_manifest,
                    scripts,
                    maps,
                }) => {
                    if isolate_errors && pkg.manifest.id != "core" {
                        drafts = next_drafts;
                    }
                    if let Some(manifest) = id_manifest {
                        merge_id_manifest(
                            &pkg.manifest.id,
                            manifest,
                            &mut effective_preserved_units,
                            &mut effective_preserved_weapons,
                            &mut effective_preserved_abilities,
                        );
                    }
                    manifests.push(pkg.manifest.clone());
                    mods_meta.push(ModManifestMeta {
                        mod_id: pkg.manifest.id.clone(),
                        version: pkg.manifest.version.clone(),
                        content_hash: pkg.content_hash,
                    });
                    mod_dirs.insert(pkg.manifest.id.clone(), pkg.dir.clone());
                    runtime_scripts.extend(scripts);
                    mod_maps.extend(maps);
                    loaded_pkgs.push(pkg);
                }
                Err(err) => {
                    if isolate_errors && pkg.manifest.id != "core" {
                        return Err(Box::new((Some(pkg.manifest.id.clone()), err)));
                    }
                    return Err(Box::new((None, err)));
                }
            }
        }

        // Pass 2: Execute load-time `data/patches.luau` scripts in deterministic dependency order,
        // tracking per-draft `last_patched_by` attribution for Pass-3 error isolation.
        #[cfg(feature = "luau")]
        let speed_scales: BTreeMap<_, _> = manifests
            .iter()
            .filter_map(|m| {
                let scale = m.unit_defaults?.speed_scale?;
                Some((m.id.as_str(), f64::from(scale)))
            })
            .collect();
        #[cfg_attr(not(feature = "luau"), allow(unused_mut))]
        let mut attribution = PatchAttribution::default();
        for pkg in &loaded_pkgs {
            let patch_candidate = pkg.dir.join("data").join("patches.luau");
            if fs::symlink_metadata(&patch_candidate).is_ok() {
                #[cfg(feature = "luau")]
                let existing_unit_keys: BTreeSet<String> = drafts.units.keys().cloned().collect();
                #[cfg(feature = "luau")]
                let outcome = (|| -> Result<(), ModError> {
                    let patch_rel = "data/patches.luau";
                    let (patch_path, _) =
                        resolve_mod_asset_path(&pkg.manifest.id, &pkg.dir, patch_rel, "script")?;
                    let patch_src = read_to_string(&patch_path)?;
                    apply_luau_patch_with_attribution(
                        &pkg.manifest.id,
                        &patch_src,
                        &mut drafts,
                        self.patch_config,
                        Some(&mut attribution),
                    )
                })();
                #[cfg(not(feature = "luau"))]
                let outcome: Result<(), ModError> = Err(ModError::ScriptError {
                    mod_id: pkg.manifest.id.clone(),
                    message: String::from(
                        "load-time data/patches.luau requires the `luau` feature of rw-modding",
                    ),
                });
                if let Err(err) = outcome {
                    if isolate_errors && pkg.manifest.id != "core" {
                        return Err(Box::new((Some(pkg.manifest.id.clone()), err)));
                    }
                    return Err(Box::new((None, err)));
                }
                // Apply owner `unit_defaults.speed_scale` only to units newly created by this
                // Luau patch; pre-existing units whose `speed_scale` was explicitly cleared to
                // `nil` preserve `None`.
                #[cfg(feature = "luau")]
                for (key, unit) in &mut drafts.units {
                    if !existing_unit_keys.contains(key) && unit.speed_scale.is_none() {
                        unit.speed_scale = speed_scales.get(unit.source_mod.as_str()).copied();
                    }
                }
            }
        }

        // Pass 3: Flat deterministic Rust baking into stable u16 IDs + validated BakedRegistry.
        bake_drafts_preserving_ids(
            mods_meta,
            manifests,
            &drafts,
            &attribution,
            runtime_scripts,
            &mod_dirs,
            mod_maps,
            diagnostics.to_vec(),
            &effective_preserved_units,
            &effective_preserved_weapons,
            &effective_preserved_abilities,
        )
    }

    /// Validates all mods in `mods_dir` and produces a [`ModValidationReport`].
    ///
    /// # Errors
    /// Returns [`ModError`] if any mod fails loading, patching, or baking.
    pub fn validate_directory(&self, mods_dir: &Path) -> Result<ModValidationReport, ModError> {
        let pack = self.load_directory(mods_dir)?;
        let registry_hash_hex = blake3::Hash::from_bytes(pack.registry.content_hash)
            .to_hex()
            .to_string();
        let mut diagnostics = Vec::new();
        for manifest in &pack.manifests {
            diagnostics.push(format!(
                "loaded mod '{}' v{}",
                manifest.id, manifest.version
            ));
        }
        Ok(ModValidationReport {
            mod_count: pack.manifests.len(),
            registry_hash_hex,
            diagnostics,
        })
    }
}

/// Normalizes Windows CRLF (`\r\n`) line endings to LF (`\n`) so text files hash identically
/// across Windows, Linux, and macOS checkouts.
pub(crate) fn normalize_crlf_bytes(bytes: &[u8]) -> Cow<'_, [u8]> {
    if !bytes.windows(2).any(|w| w == b"\r\n") {
        return Cow::Borrowed(bytes);
    }
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\r' && bytes.get(i + 1) == Some(&b'\n') {
            out.push(b'\n');
            i += 2;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    Cow::Owned(out)
}

fn is_text_hash_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| {
            ext.eq_ignore_ascii_case("toml")
                || ext.eq_ignore_ascii_case("luau")
                || ext.eq_ignore_ascii_case("tmx")
                || ext.eq_ignore_ascii_case("md")
                || ext.eq_ignore_ascii_case("txt")
                || ext.eq_ignore_ascii_case("json")
        })
}

/// Computes a deterministic BLAKE3 hash over every file inside `mod_dir`, sorted strictly by
/// POSIX-normalized relative path (length-prefixed paths + length-prefixed contents).
///
/// Text assets (`.toml`, `.luau`, `.tmx`, `.md`, `.txt`, `.json`) have `\r\n` normalized to `\n`
/// prior to hashing so CRLF and LF checkouts produce identical hashes across OSes.
///
/// # Errors
/// Returns [`ModError::Io`] if directory traversal or file reads fail.
pub fn compute_mod_dir_hash(mod_dir: &Path) -> Result<[u8; 32], ModError> {
    let files = collect_files_sorted(mod_dir)?;
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"rw-mod-bundle-v1");
    for abs_path in files {
        let rel = abs_path.strip_prefix(mod_dir).unwrap_or(&abs_path);
        let rel_str = normalize_rel_path(rel);
        let raw_bytes = read_mod_file(&abs_path)?;
        let bytes = if is_text_hash_extension(&abs_path) {
            normalize_crlf_bytes(&raw_bytes)
        } else {
            Cow::Borrowed(raw_bytes.as_slice())
        };
        hasher.update(&(rel_str.len() as u64).to_le_bytes());
        hasher.update(rel_str.as_bytes());
        hasher.update(&(bytes.len() as u64).to_le_bytes());
        hasher.update(&bytes);
    }
    Ok(*hasher.finalize().as_bytes())
}

fn load_mod_runtime_scripts(pkg: &DiscoveredMod) -> Result<Vec<LoadedRuntimeScript>, ModError> {
    let mut declared_scripts: Vec<String> = Vec::new();
    if let Some(entry_rel) = &pkg.manifest.entry_luau {
        declared_scripts.push(entry_rel.clone());
    }
    for extra_rel in &pkg.manifest.runtime_scripts {
        if !declared_scripts
            .iter()
            .any(|existing| existing == extra_rel)
        {
            declared_scripts.push(extra_rel.clone());
        }
    }
    let mut out = Vec::with_capacity(declared_scripts.len());
    let mut seen_normalized = std::collections::BTreeSet::new();
    for script_rel in declared_scripts {
        let (script_path, normalized_rel) =
            resolve_mod_asset_path(&pkg.manifest.id, &pkg.dir, &script_rel, "script")?;
        if !seen_normalized.insert(normalized_rel.clone()) {
            continue;
        }
        let source = read_to_string(&script_path)?;
        let normalized = normalize_crlf_bytes(source.as_bytes());
        let content_hash = *blake3::hash(&normalized).as_bytes();
        out.push(LoadedRuntimeScript {
            mod_id: pkg.manifest.id.clone(),
            relative_path: normalized_rel,
            source,
            content_hash,
        });
    }
    Ok(out)
}

fn discover_mod_maps(pkg: &DiscoveredMod) -> Result<Vec<ModMapEntry>, ModError> {
    let maps_dir = pkg.dir.join("maps");
    match fs::symlink_metadata(&maps_dir) {
        Ok(meta) if meta.file_type().is_symlink() => {
            return Err(ModError::InvalidValue {
                context: format!("mod '{}' maps directory", pkg.manifest.id),
                message: String::from("symlinks are forbidden inside mod directories"),
            });
        }
        Ok(meta) if meta.file_type().is_dir() => {}
        _ => return Ok(Vec::new()),
    }
    let mut out = Vec::new();
    for path in collect_files_sorted(&maps_dir)? {
        if !path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("tmx"))
        {
            continue;
        }
        let rel = path.strip_prefix(&pkg.dir).unwrap_or(&path);
        let relative_path = normalize_rel_path(rel);
        // A0158: Preserve mod-relative subdirectory structure under `maps/` so distinct maps in
        // sibling folders (e.g. `maps/pack_a/arena.tmx` vs `maps/pack_b/arena.tmx`) retain unique
        // path-aware IDs across desktop, headless, launch, and replay, while top-level
        // `maps/arena.tmx` keeps `mod:arena`.
        let under_maps = path.strip_prefix(&maps_dir).unwrap_or(&path);
        let slug = normalize_rel_path(&under_maps.with_extension(""));
        let map_slug = if slug.is_empty() {
            String::from("map")
        } else {
            slug
        };
        let (canon_path, norm_rel) =
            resolve_mod_asset_path(&pkg.manifest.id, &pkg.dir, &relative_path, "map")?;
        out.push(ModMapEntry {
            mod_id: pkg.manifest.id.clone(),
            map_id: format!("{}:{map_slug}", pkg.manifest.id),
            relative_path: norm_rel,
            path: canon_path,
        });
    }
    Ok(out)
}

fn legacy_marker(path: &Path) -> bool {
    path.file_name()
        .is_some_and(|name| name.eq_ignore_ascii_case("mod-info.txt"))
        || path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("ini"))
}

// Ignore unrelated, hidden and inaccessible folders outside declared packages.
// Check file types without following symlinks, and stop at nested manifests.
fn contains_legacy_content(dir: &Path, depth: usize) -> bool {
    if depth > MAX_MOD_DIR_DEPTH || dir.join("mod.toml").exists() {
        return false;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return false;
    };
    entries.filter_map(Result::ok).any(|entry| {
        if entry.file_name().as_encoded_bytes().starts_with(b".") {
            return false;
        }
        entry.file_type().is_ok_and(|kind| {
            (kind.is_file() && legacy_marker(&entry.path()))
                || (kind.is_dir() && contains_legacy_content(&entry.path(), depth + 1))
        })
    })
}

fn unsupported_package(
    dir: &Path,
    isolate_errors: bool,
    diagnostics: &mut Vec<ModDiagnostic>,
) -> Result<(), ModError> {
    let label = dir.file_name().unwrap_or_default().to_string_lossy();
    let error = ModError::InvalidValue {
        context: format!("mod directory '{}'", dir.display()),
        message: String::from(
            "INI packages are unsupported. Create a mod.toml manifest and convert the content to TOML/Luau.",
        ),
    };
    if !isolate_errors || label == "core" {
        return Err(error);
    }
    diagnostics.push(ModDiagnostic {
        mod_id: label.into_owned(),
        message: error.to_string(),
        skipped: true,
    });
    Ok(())
}

#[allow(clippy::too_many_lines)]
fn discover_mods(
    mods_dir: &Path,
    isolate_errors: bool,
    diagnostics: &mut Vec<ModDiagnostic>,
) -> Result<BTreeMap<String, DiscoveredMod>, ModError> {
    if !mods_dir.exists() {
        return Err(ModError::Io {
            path: mods_dir.to_path_buf(),
            message: String::from("mods directory does not exist"),
        });
    }
    let mut raw_paths = Vec::new();
    let entries = fs::read_dir(mods_dir).map_err(|e| ModError::Io {
        path: mods_dir.to_path_buf(),
        message: e.to_string(),
    })?;
    for entry in entries {
        let entry = entry.map_err(|e| ModError::Io {
            path: mods_dir.to_path_buf(),
            message: e.to_string(),
        })?;
        raw_paths.push(entry.path());
    }
    // Sort deterministically and pin canonical `core/` first so community subdirs
    // (e.g. `aaa_dup_core`) can never claim `"core"` ahead of the real `core/` folder.
    raw_paths.sort_by(|a, b| {
        let a_non_core = a.file_name().and_then(|s| s.to_str()) != Some("core");
        let b_non_core = b.file_name().and_then(|s| s.to_str()) != Some("core");
        a_non_core.cmp(&b_non_core).then_with(|| a.cmp(b))
    });

    // Also diagnose a package passed directly as the scan root.
    let legacy_root = !mods_dir.join("mod.toml").is_file()
        && raw_paths.iter().any(|p| legacy_marker(p) && p.is_file());
    if legacy_root {
        unsupported_package(mods_dir, isolate_errors, diagnostics)?;
    }
    let mut subdirs = Vec::new();
    for path in raw_paths {
        let dir_label = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("unknown")
            .to_owned();
        let entry_meta = fs::symlink_metadata(&path).map_err(|e| ModError::Io {
            path: path.clone(),
            message: e.to_string(),
        })?;
        if entry_meta.file_type().is_symlink() {
            let err = ModError::InvalidValue {
                context: format!("mod directory '{}'", path.display()),
                message: String::from("symlinks are forbidden inside mods directory"),
            };
            if isolate_errors && dir_label != "core" {
                diagnostics.push(ModDiagnostic {
                    mod_id: dir_label,
                    message: err.to_string(),
                    skipped: true,
                });
                continue;
            }
            return Err(err);
        }
        if entry_meta.file_type().is_dir() {
            let manifest_path = path.join("mod.toml");
            if let Ok(manifest_meta) = fs::symlink_metadata(&manifest_path) {
                if manifest_meta.file_type().is_symlink() {
                    let err = ModError::InvalidValue {
                        context: format!("mod manifest '{}'", manifest_path.display()),
                        message: String::from("symlinks are forbidden inside mod directories"),
                    };
                    if isolate_errors && dir_label != "core" {
                        diagnostics.push(ModDiagnostic {
                            mod_id: dir_label,
                            message: err.to_string(),
                            skipped: true,
                        });
                        continue;
                    }
                    return Err(err);
                }
                if manifest_meta.file_type().is_file() {
                    subdirs.push(path);
                }
            } else if !legacy_root
                && !dir_label.starts_with('.')
                && contains_legacy_content(&path, 0)
            {
                unsupported_package(&path, isolate_errors, diagnostics)?;
            }
        }
    }

    let mut mods = BTreeMap::new();
    for dir in subdirs {
        let dir_label = dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("unknown")
            .to_owned();
        let parse_res = parse_discovered_mod(&dir);
        match parse_res {
            Ok(pkg) => {
                if pkg.manifest.id == "core" && dir_label != "core" {
                    let err = ModError::InvalidValue {
                        context: format!("mod directory '{dir_label}'"),
                        message: String::from(
                            "reserved mod id 'core' may only be declared by the canonical 'core/' folder",
                        ),
                    };
                    if isolate_errors {
                        diagnostics.push(ModDiagnostic {
                            mod_id: dir_label,
                            message: err.to_string(),
                            skipped: true,
                        });
                        continue;
                    }
                    return Err(err);
                }
                if mods.contains_key(&pkg.manifest.id) {
                    let err = ModError::DuplicateModId {
                        id: pkg.manifest.id.clone(),
                    };
                    if isolate_errors && pkg.manifest.id != "core" {
                        diagnostics.push(ModDiagnostic {
                            mod_id: dir_label,
                            message: err.to_string(),
                            skipped: true,
                        });
                        continue;
                    }
                    return Err(err);
                }
                mods.insert(pkg.manifest.id.clone(), pkg);
            }
            Err(err) => {
                if isolate_errors && dir_label != "core" {
                    diagnostics.push(ModDiagnostic {
                        mod_id: dir_label,
                        message: err.to_string(),
                        skipped: true,
                    });
                    continue;
                }
                return Err(err);
            }
        }
    }
    Ok(mods)
}

fn parse_discovered_mod(dir: &Path) -> Result<DiscoveredMod, ModError> {
    let manifest_path = dir.join("mod.toml");
    let raw = read_to_string(&manifest_path)?;
    let manifest: ModManifest = toml::from_str(&raw).map_err(|source| ModError::TomlFile {
        path: manifest_path,
        source,
    })?;
    crate::validate_mod_id(&manifest.id)?;
    if manifest.version.trim().is_empty() {
        return Err(ModError::EmptyField { field: "version" });
    }
    SemVer::parse(&manifest.version).ok_or_else(|| ModError::InvalidVersion {
        mod_id: manifest.id.clone(),
        version: manifest.version.clone(),
    })?;
    crate::validate_manifest_unit_defaults(&manifest)?;
    let content_hash = compute_mod_dir_hash(dir)?;
    Ok(DiscoveredMod {
        dir: dir.to_path_buf(),
        manifest,
        content_hash,
    })
}

fn mod_priority_key(id: &str, load_order: &[String]) -> (u8, usize, String) {
    if id == "core" {
        return (0, 0, id.to_owned());
    }
    if let Some(pos) = load_order.iter().position(|entry| entry == id) {
        return (1, pos, id.to_owned());
    }
    (2, usize::MAX, id.to_owned())
}

fn resolve_dependencies_isolated(
    mods: &mut BTreeMap<String, DiscoveredMod>,
    load_order: &[String],
    diagnostics: &mut Vec<ModDiagnostic>,
) -> Result<Vec<DiscoveredMod>, ModError> {
    loop {
        match resolve_dependencies(mods, load_order) {
            Ok(ordered) => return Ok(ordered),
            Err(err) => {
                let offending = match &err {
                    ModError::MissingDependency { mod_id, .. }
                    | ModError::InvalidVersionReq { mod_id, .. }
                    | ModError::VersionMismatch { mod_id, .. } => Some(mod_id.clone()),
                    ModError::ModConflict {
                        mod_id,
                        conflicts_with,
                    } => {
                        if mod_priority_key(mod_id, load_order)
                            < mod_priority_key(conflicts_with, load_order)
                        {
                            Some(conflicts_with.clone())
                        } else {
                            Some(mod_id.clone())
                        }
                    }
                    ModError::DependencyCycle { cycle } => {
                        cycle.iter().find(|id| id.as_str() != "core").cloned()
                    }
                    _ => None,
                };
                if let Some(bad_id) = offending
                    && bad_id != "core"
                    && mods.remove(&bad_id).is_some()
                {
                    diagnostics.push(ModDiagnostic {
                        mod_id: bad_id,
                        message: err.to_string(),
                        skipped: true,
                    });
                    continue;
                }
                return Err(err);
            }
        }
    }
}

/// Deterministic topological sort via Kahn's algorithm with `"core"`-first + `load_order` +
/// lexicographical tie-breaking, semver validation, and deterministic cycle path reconstruction.
fn resolve_dependencies(
    mods: &BTreeMap<String, DiscoveredMod>,
    load_order: &[String],
) -> Result<Vec<DiscoveredMod>, ModError> {
    let mut in_degree: BTreeMap<String, usize> = BTreeMap::new();
    let mut dependents: BTreeMap<String, Vec<String>> = BTreeMap::new();

    for id in mods.keys() {
        in_degree.insert(id.clone(), 0);
        dependents.insert(id.clone(), Vec::new());
    }

    // Validate all dependencies and build DAG edges (dep -> mod).
    for (mod_id, pkg) in mods {
        for (dep_id, req_str) in &pkg.manifest.dependencies {
            if dep_id == mod_id {
                return Err(ModError::DependencyCycle {
                    cycle: vec![mod_id.clone(), mod_id.clone()],
                });
            }
            let Some(dep_pkg) = mods.get(dep_id) else {
                return Err(ModError::MissingDependency {
                    mod_id: mod_id.clone(),
                    dependency: dep_id.clone(),
                });
            };
            let req = VersionReq::parse(req_str).ok_or_else(|| ModError::InvalidVersionReq {
                mod_id: mod_id.clone(),
                dependency: dep_id.clone(),
                requirement: req_str.clone(),
            })?;
            if !SemVer::parse(&dep_pkg.manifest.version).is_some_and(|v| req.matches(v)) {
                return Err(ModError::VersionMismatch {
                    mod_id: mod_id.clone(),
                    dependency: dep_id.clone(),
                    required: req_str.clone(),
                    found: dep_pkg.manifest.version.clone(),
                });
            }
            if let Some(deg) = in_degree.get_mut(mod_id) {
                *deg += 1;
            }
            if let Some(children) = dependents.get_mut(dep_id) {
                children.push(mod_id.clone());
            }
        }
        for conflict_id in &pkg.manifest.conflicts {
            if mods.contains_key(conflict_id) {
                return Err(ModError::ModConflict {
                    mod_id: mod_id.clone(),
                    conflicts_with: conflict_id.clone(),
                });
            }
        }
    }

    let mut ready: BTreeSet<(u8, usize, String)> = in_degree
        .iter()
        .filter(|&(_, &deg)| deg == 0)
        .map(|(id, _)| mod_priority_key(id, load_order))
        .collect();

    let mut ordered = Vec::with_capacity(mods.len());
    while let Some((_, _, next_id)) = ready.pop_first() {
        if let Some(pkg) = mods.get(&next_id) {
            ordered.push(pkg.clone());
        }
        if let Some(children) = dependents.get(&next_id) {
            for child in children {
                if let Some(deg) = in_degree.get_mut(child) {
                    *deg = deg.saturating_sub(1);
                    if *deg == 0 {
                        ready.insert(mod_priority_key(child, load_order));
                    }
                }
            }
        }
    }

    if ordered.len() != mods.len() {
        let cycle = find_deterministic_cycle(mods, &in_degree);
        return Err(ModError::DependencyCycle { cycle });
    }

    Ok(ordered)
}

fn find_deterministic_cycle(
    mods: &BTreeMap<String, DiscoveredMod>,
    in_degree: &BTreeMap<String, usize>,
) -> Vec<String> {
    let remaining: BTreeSet<String> = in_degree
        .iter()
        .filter(|&(_, &deg)| deg > 0)
        .map(|(id, _)| id.clone())
        .collect();
    let mut visited = BTreeSet::new();
    let mut stack = Vec::new();
    let mut on_stack = BTreeSet::new();

    for start in &remaining {
        if visited.contains(start) {
            continue;
        }
        if let Some(cycle) = dfs_cycle(
            start,
            mods,
            &remaining,
            &mut visited,
            &mut stack,
            &mut on_stack,
        ) {
            return cycle;
        }
    }
    remaining.into_iter().collect()
}

fn dfs_cycle(
    node: &str,
    mods: &BTreeMap<String, DiscoveredMod>,
    remaining: &BTreeSet<String>,
    visited: &mut BTreeSet<String>,
    stack: &mut Vec<String>,
    on_stack: &mut BTreeSet<String>,
) -> Option<Vec<String>> {
    visited.insert(node.to_owned());
    stack.push(node.to_owned());
    on_stack.insert(node.to_owned());

    if let Some(pkg) = mods.get(node) {
        for dep in pkg.manifest.dependencies.keys() {
            if !remaining.contains(dep) {
                continue;
            }
            if on_stack.contains(dep) {
                if let Some(pos) = stack.iter().position(|x| x == dep) {
                    let mut cycle = stack[pos..].to_vec();
                    cycle.push(dep.clone());
                    return Some(cycle);
                }
            } else if !visited.contains(dep)
                && let Some(cycle) = dfs_cycle(dep, mods, remaining, visited, stack, on_stack)
            {
                return Some(cycle);
            }
        }
    }

    stack.pop();
    on_stack.remove(node);
    None
}

/// Select the single-record or batch shape before deserializing. An untagged
/// enum discards the actual field error when neither variant parses.
fn read_prototypes<T: serde::de::DeserializeOwned>(
    path: &Path,
    kind: &str,
) -> Result<Vec<T>, ModError> {
    let raw = read_to_string(path)?;
    let invalid = |source| ModError::TomlFile {
        path: path.to_owned(),
        source,
    };
    let mut fields: toml::Table = toml::from_str(&raw).map_err(invalid)?;
    if let Some(batch) = fields.remove(kind) {
        if let Some(key) = fields.keys().next() {
            return Err(ModError::InvalidValue {
                context: path.display().to_string(),
                message: format!("unknown field '{key}' alongside [[{kind}]]"),
            });
        }
        batch.try_into().map_err(invalid)
    } else {
        Ok(vec![fields.try_into().map_err(invalid)?])
    }
}

fn validate_toml_code_name(
    mod_id: &str,
    raw_code_name: &str,
    kind: &'static str,
    path: &Path,
) -> Result<String, ModError> {
    let trimmed = raw_code_name.trim();
    if trimmed.is_empty() {
        return Err(ModError::InvalidValue {
            context: path.display().to_string(),
            message: format!("{kind} code_name must not be empty"),
        });
    }
    if let Some((owner, local)) = trimmed.split_once(':') {
        if owner.is_empty() || local.is_empty() || local.contains(':') {
            return Err(ModError::InvalidValue {
                context: path.display().to_string(),
                message: format!(
                    "malformed {kind} code_name '{trimmed}'; expected '<name>' or '{mod_id}:<name>'"
                ),
            });
        }
        if owner != mod_id {
            return Err(ModError::InvalidValue {
                context: path.display().to_string(),
                message: format!(
                    "mod '{mod_id}' cannot declare {kind} '{trimmed}' in foreign namespace '{owner}' via TOML; use data/patches.luau to modify another mod's prototypes"
                ),
            });
        }
        return Ok(trimmed.to_owned());
    }
    Ok(qualify_code_name(mod_id, trimmed))
}

fn load_mod_toml_data(pkg: &DiscoveredMod, drafts: &mut PrototypeDrafts) -> Result<(), ModError> {
    let data_dir = pkg.dir.join("data");
    match fs::symlink_metadata(&data_dir) {
        Ok(meta) if meta.file_type().is_symlink() => {
            return Err(ModError::InvalidValue {
                context: format!("mod '{}' data directory", pkg.manifest.id),
                message: String::from("symlinks are forbidden inside mod directories"),
            });
        }
        Ok(meta) if meta.file_type().is_dir() => {}
        _ => return Ok(()),
    }
    let mod_id = &pkg.manifest.id;

    for path in collect_toml_files(&data_dir.join("weapons"))? {
        let items = read_prototypes::<WeaponDraft>(&path, "weapons")?;
        for mut w in items {
            w.code_name = validate_toml_code_name(mod_id, &w.code_name, "weapon", &path)?;
            w.source_mod.clone_from(mod_id);
            if drafts.weapons.contains_key(&w.code_name) {
                return Err(ModError::DuplicateCodeName {
                    kind: "weapon",
                    code_name: w.code_name,
                    path,
                });
            }
            drafts.weapons.insert(w.code_name.clone(), w);
        }
    }

    for path in collect_toml_files(&data_dir.join("abilities"))? {
        let items = read_prototypes::<AbilityDraft>(&path, "abilities")?;
        for mut a in items {
            a.code_name = validate_toml_code_name(mod_id, &a.code_name, "ability", &path)?;
            a.source_mod.clone_from(mod_id);
            if drafts.abilities.contains_key(&a.code_name) {
                return Err(ModError::DuplicateCodeName {
                    kind: "ability",
                    code_name: a.code_name,
                    path,
                });
            }
            drafts.abilities.insert(a.code_name.clone(), a);
        }
    }

    let default_speed_scale = pkg
        .manifest
        .unit_defaults
        .and_then(|d| d.speed_scale)
        .map(f64::from);

    for path in collect_toml_files(&data_dir.join("units"))? {
        let items = read_prototypes::<UnitDraft>(&path, "units")?;
        for mut u in items {
            u.code_name = validate_toml_code_name(mod_id, &u.code_name, "unit", &path)?;
            u.source_mod.clone_from(mod_id);
            if u.speed_scale.is_none() {
                u.speed_scale = default_speed_scale;
            }
            if drafts.units.contains_key(&u.code_name) {
                return Err(ModError::DuplicateCodeName {
                    kind: "unit",
                    code_name: u.code_name,
                    path,
                });
            }
            drafts.units.insert(u.code_name.clone(), u);
        }
    }

    for path in collect_toml_files(&data_dir.join("game_modes"))? {
        let items = read_prototypes::<GameModeDraft>(&path, "game_modes")?;
        for mut m in items {
            m.code_name = validate_toml_code_name(mod_id, &m.code_name, "game_mode", &path)?;
            m.source_mod.clone_from(mod_id);
            if drafts.game_modes.contains_key(&m.code_name) {
                return Err(ModError::DuplicateCodeName {
                    kind: "game_mode",
                    code_name: m.code_name,
                    path,
                });
            }
            drafts.game_modes.insert(m.code_name.clone(), m);
        }
    }

    Ok(())
}

type AttributedError = Box<(Option<String>, ModError)>;

struct Pass1Output {
    id_manifest: Option<IdManifest>,
    scripts: Vec<LoadedRuntimeScript>,
    maps: Vec<ModMapEntry>,
}

/// Optional per-mod stable ID manifest (`data/ids.toml`).
///
/// Reserving explicit IDs prevents deleting or inserting prototypes from shifting existing
/// numeric handles and removes the need for hardcoded name-bucket exceptions.
#[derive(Clone, Debug, Default, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
struct IdManifest {
    units: BTreeMap<String, u16>,
    weapons: BTreeMap<String, u16>,
    abilities: BTreeMap<String, u16>,
}

fn validate_manifest_ids(
    mod_id: &str,
    section: &str,
    entries: &BTreeMap<String, u16>,
    declared: impl Fn(&str) -> bool,
) -> Result<(), ModError> {
    let mut names = BTreeSet::new();
    let mut seen = BTreeMap::new();
    for (name, &raw) in entries {
        let qualified = qualify_code_name(mod_id, name);
        if !qualified.split_once(':').is_some_and(|(owner, local)| {
            owner == mod_id && !local.is_empty() && !local.contains(':')
        }) || !declared(&qualified)
            || !names.insert(qualified)
        {
            return Err(ModError::InvalidValue {
                context: format!("mod '{mod_id}' data/ids.toml [{section}]"),
                message: format!(
                    "expected a unique prototype declared by '{mod_id}', got '{name}'"
                ),
            });
        }
        if let Some(prev) = seen.insert(raw, name) {
            return Err(ModError::InvalidValue {
                context: format!("mod '{mod_id}' data/ids.toml [{section}]"),
                message: format!("duplicate ID {raw} assigned to '{prev}' and '{name}'"),
            });
        }
    }
    Ok(())
}

fn load_mod_id_manifest(
    pkg: &DiscoveredMod,
    drafts: &PrototypeDrafts,
) -> Result<Option<IdManifest>, ModError> {
    let path = pkg.dir.join("data").join("ids.toml");
    match fs::symlink_metadata(&path) {
        Ok(meta) if meta.file_type().is_symlink() => {
            return Err(ModError::InvalidValue {
                context: format!("mod '{}' data/ids.toml", pkg.manifest.id),
                message: String::from("symlinks are forbidden inside mod directories"),
            });
        }
        Ok(meta) if meta.is_file() => {}
        _ => return Ok(None),
    }
    let raw = read_to_string(&path)?;
    let manifest: IdManifest = toml::from_str(&raw).map_err(|source| ModError::TomlFile {
        path: path.clone(),
        source,
    })?;
    validate_manifest_ids(&pkg.manifest.id, "units", &manifest.units, |key| {
        drafts
            .units
            .get(key)
            .is_some_and(|d| d.source_mod == pkg.manifest.id)
    })?;
    validate_manifest_ids(&pkg.manifest.id, "weapons", &manifest.weapons, |key| {
        drafts
            .weapons
            .get(key)
            .is_some_and(|d| d.source_mod == pkg.manifest.id)
    })?;
    validate_manifest_ids(&pkg.manifest.id, "abilities", &manifest.abilities, |key| {
        drafts
            .abilities
            .get(key)
            .is_some_and(|d| d.source_mod == pkg.manifest.id)
    })?;
    Ok(Some(manifest))
}

fn merge_id_manifest(
    mod_id: &str,
    manifest: IdManifest,
    preserved_units: &mut BTreeMap<String, UnitTypeId>,
    preserved_weapons: &mut BTreeMap<String, WeaponId>,
    preserved_abilities: &mut BTreeMap<String, AbilityId>,
) {
    let mut used_units: BTreeSet<u16> = preserved_units.values().map(|id| id.0).collect();
    for (name, raw) in manifest.units {
        let q = qualify_code_name(mod_id, &name);
        if !preserved_units.contains_key(&q) && used_units.insert(raw) {
            preserved_units.insert(q, UnitTypeId(raw));
        }
    }
    let mut used_weapons: BTreeSet<u16> = preserved_weapons.values().map(|id| id.0).collect();
    for (name, raw) in manifest.weapons {
        let q = qualify_code_name(mod_id, &name);
        if !preserved_weapons.contains_key(&q) && used_weapons.insert(raw) {
            preserved_weapons.insert(q, WeaponId(raw));
        }
    }
    let mut used_abilities: BTreeSet<u16> = preserved_abilities.values().map(|id| id.0).collect();
    for (name, raw) in manifest.abilities {
        let q = qualify_code_name(mod_id, &name);
        if !preserved_abilities.contains_key(&q) && used_abilities.insert(raw) {
            preserved_abilities.insert(q, AbilityId(raw));
        }
    }
}

fn assign_stable_id_map<'a, Id: Copy>(
    names: impl ExactSizeIterator<Item = (&'a String, &'a str)>,
    preserved: &BTreeMap<String, Id>,
    to_raw: fn(Id) -> u16,
    from_raw: fn(u16) -> Id,
    kind: &'static str,
) -> Result<BTreeMap<String, Id>, AttributedError> {
    let used: BTreeSet<u16> = preserved.values().copied().map(to_raw).collect();
    let start = used.last().map_or(0, |raw| raw.wrapping_add(1));
    let mut free = (start..=u16::MAX)
        .chain(0..start)
        .filter(|id| !used.contains(id));
    let count = names.len();

    // Prefer appending above the high-water mark, then wrap into unreserved holes.
    let mut sorted_names: Vec<_> = names.collect();
    sorted_names.sort_unstable_by_key(|(name, owner)| (*owner != "core", *name));
    // If reservations leave too little space for core itself, isolate the
    // reserving add-on before attempting to bake a partial core registry.
    let reserved_addon = sorted_names.iter().rev().find_map(|(name, owner)| {
        (*owner != "core" && preserved.contains_key(*name)).then_some(*owner)
    });
    let mut assigned = BTreeMap::new();
    for (name, owner) in sorted_names {
        let id = if let Some(&existing) = preserved.get(name) {
            existing
        } else {
            from_raw(free.next().ok_or_else(|| {
                let owner = if owner == "core" {
                    reserved_addon.unwrap_or(owner)
                } else {
                    owner
                };
                Box::new((
                    Some(owner.to_owned()),
                    ModError::PrototypeOverflow { kind, count },
                ))
            })?)
        };
        assigned.insert(name.clone(), id);
    }
    Ok(assigned)
}

fn resolve_draft_blame(
    name: &str,
    source_mod: &str,
    last_patched_by: &BTreeMap<String, String>,
) -> String {
    if let Some(patcher) = last_patched_by.get(name)
        && patcher != "core"
    {
        return patcher.clone();
    }
    if source_mod != "core" {
        return source_mod.to_owned();
    }
    last_patched_by
        .get(name)
        .cloned()
        .unwrap_or_else(|| source_mod.to_owned())
}

fn resolve_unit_error_blame(
    unit_name: &str,
    draft: &UnitDraft,
    attribution: &PatchAttribution,
    err: &ModError,
) -> String {
    if let Some(patcher) = attribution.unit_patcher.get(unit_name)
        && patcher != "core"
    {
        return patcher.clone();
    }
    if draft.source_mod != "core" {
        return draft.source_mod.clone();
    }
    if let ModError::BrokenReference { kind, target, .. } = err {
        let qualified = qualify_code_name(&draft.source_mod, target);
        let deleted_map = match *kind {
            "weapon" | "module weapon" => Some(&attribution.deleted_weapons),
            "ability" => Some(&attribution.deleted_abilities),
            "can_build"
            | "can_produce"
            | "upgrade_to"
            | "revert_to"
            | "force_nano_build_units"
            | "produces_deployed_units" => Some(&attribution.deleted_units),
            _ => None,
        };
        if let Some(map) = deleted_map
            && let Some(deleter) = map.get(&qualified).or_else(|| map.get(target))
        {
            return deleter.clone();
        }
    }
    attribution
        .unit_patcher
        .get(unit_name)
        .cloned()
        .unwrap_or_else(|| draft.source_mod.clone())
}

fn resolve_registry_error_blame(
    err: &rw_types::RegistryError,
    unit_ids_by_name: &BTreeMap<String, UnitTypeId>,
    weapon_ids_by_name: &BTreeMap<String, WeaponId>,
    ability_ids_by_name: &BTreeMap<String, AbilityId>,
    drafts: &PrototypeDrafts,
    attribution: &PatchAttribution,
) -> Option<String> {
    let unit_blame = |uid: UnitTypeId| -> Option<String> {
        let (unit_name, _) = unit_ids_by_name.iter().find(|&(_, &id)| id == uid)?;
        let draft = drafts.units.get(unit_name)?;
        Some(resolve_draft_blame(
            unit_name,
            &draft.source_mod,
            &attribution.unit_patcher,
        ))
    };
    match err {
        rw_types::RegistryError::UnknownModuleWeapon {
            unit, reference, ..
        } => {
            let (unit_name, _) = unit_ids_by_name.iter().find(|&(_, &id)| id == *unit)?;
            let draft = drafts.units.get(unit_name)?;
            let blame =
                resolve_draft_blame(unit_name, &draft.source_mod, &attribution.unit_patcher);
            if blame == "core" {
                let qualified = qualify_code_name(&draft.source_mod, reference);
                if let Some(deleter) = attribution
                    .deleted_weapons
                    .get(&qualified)
                    .or_else(|| attribution.deleted_weapons.get(reference))
                {
                    return Some(deleter.clone());
                }
            }
            Some(blame)
        }
        rw_types::RegistryError::UnknownWeaponRef { unit, .. }
        | rw_types::RegistryError::UnknownAbilityRef { unit, .. }
        | rw_types::RegistryError::UnknownUnitRef { unit, .. }
        | rw_types::RegistryError::DuplicateTurretName { unit, .. }
        | rw_types::RegistryError::InvalidTurretWeaponIndex { unit, .. }
        | rw_types::RegistryError::InvalidTurretParent { unit, .. }
        | rw_types::RegistryError::CyclicTurretLink { unit, .. }
        | rw_types::RegistryError::InvalidTurretLinkIndex { unit, .. }
        | rw_types::RegistryError::DuplicateUnitId(unit) => unit_blame(*unit),
        rw_types::RegistryError::DuplicateWeaponId(wid) => {
            let (name, _) = weapon_ids_by_name.iter().find(|&(_, &id)| id == *wid)?;
            let draft = drafts.weapons.get(name)?;
            Some(resolve_draft_blame(
                name,
                &draft.source_mod,
                &attribution.weapon_patcher,
            ))
        }
        rw_types::RegistryError::DuplicateAbilityId(aid) => {
            let (name, _) = ability_ids_by_name.iter().find(|&(_, &id)| id == *aid)?;
            let draft = drafts.abilities.get(name)?;
            Some(resolve_draft_blame(
                name,
                &draft.source_mod,
                &attribution.ability_patcher,
            ))
        }
        rw_types::RegistryError::DuplicateCodeName { kind, code_name }
        | rw_types::RegistryError::UnknownUnitCodeRef {
            kind, code_name, ..
        }
        | rw_types::RegistryError::UnknownWeaponCodeRef {
            kind, code_name, ..
        }
        | rw_types::RegistryError::NonFiniteFloat {
            kind, code_name, ..
        }
        | rw_types::RegistryError::NonCanonicalNegativeZero {
            kind, code_name, ..
        } => match *kind {
            "unit" => drafts
                .units
                .get(code_name)
                .map(|d| resolve_draft_blame(code_name, &d.source_mod, &attribution.unit_patcher)),
            "weapon" => drafts.weapons.get(code_name).map(|d| {
                resolve_draft_blame(code_name, &d.source_mod, &attribution.weapon_patcher)
            }),
            "ability" => drafts.abilities.get(code_name).map(|d| {
                resolve_draft_blame(code_name, &d.source_mod, &attribution.ability_patcher)
            }),
            _ => None,
        },
        rw_types::RegistryError::DuplicateModId(mod_id) => Some(mod_id.clone()),
        rw_types::RegistryError::Serialization(_)
        | rw_types::RegistryError::UnsupportedSchemaVersion { .. }
        | rw_types::RegistryError::UnsupportedTickRate { .. }
        | rw_types::RegistryError::UnsortedIds { .. }
        | rw_types::RegistryError::ContentHashMismatch => None,
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn bake_drafts_preserving_ids(
    mods_meta: Vec<ModManifestMeta>,
    manifests: Vec<ModManifest>,
    drafts: &PrototypeDrafts,
    attribution: &PatchAttribution,
    runtime_scripts: Vec<LoadedRuntimeScript>,
    mod_dirs: &BTreeMap<String, PathBuf>,
    mod_maps: Vec<ModMapEntry>,
    mut mod_diagnostics: Vec<ModDiagnostic>,
    preserved_units: &BTreeMap<String, UnitTypeId>,
    preserved_weapons: &BTreeMap<String, WeaponId>,
    preserved_abilities: &BTreeMap<String, AbilityId>,
) -> Result<LoadedModPack, AttributedError> {
    let weapon_ids_by_name = assign_stable_id_map(
        drafts
            .weapons
            .iter()
            .map(|(name, draft)| (name, draft.source_mod.as_str())),
        preserved_weapons,
        |id| id.0,
        WeaponId,
        "weapon",
    )?;
    let mut baked_weapons = Vec::with_capacity(drafts.weapons.len());
    let mut weapon_sfx = BTreeMap::new();
    for (name, draft) in &drafts.weapons {
        let Some(&id) = weapon_ids_by_name.get(name) else {
            continue;
        };
        let blame = || resolve_draft_blame(name, &draft.source_mod, &attribution.weapon_patcher);
        let mut proto = bake_weapon(id, draft).map_err(|e| Box::new((Some(blame()), e)))?;
        if let Some(target) = &mut proto.traits.spawn_on_expiry_weapon {
            let trimmed = target.trim();
            let local = qualify_code_name(&draft.source_mod, trimmed);
            let resolved =
                crate::schema::resolve_ref(&draft.source_mod, trimmed, &weapon_ids_by_name)
                    .ok_or_else(|| {
                        let owner = attribution
                            .deleted_weapons
                            .get(&local)
                            .cloned()
                            .unwrap_or_else(blame);
                        Box::new((
                            Some(owner),
                            ModError::InvalidValue {
                                context: format!("weapon '{name}'.spawn_on_expiry_weapon"),
                                message: format!("unknown weapon '{trimmed}'"),
                            },
                        ))
                    })?;
            *target = if weapon_ids_by_name.get(&local) == Some(&resolved) {
                local
            } else {
                qualify_code_name("core", trimmed)
            };
        }
        if let Some(sfx_rel) = &proto.visual.sfx {
            let sfx_owner = attribution
                .weapon_sfx_owner
                .get(name)
                .map_or(draft.source_mod.as_str(), String::as_str);
            if let Some(mod_dir) = mod_dirs.get(sfx_owner) {
                let sfx_blame = || {
                    if sfx_owner == "core" {
                        blame()
                    } else {
                        sfx_owner.to_owned()
                    }
                };
                let (canon, _) = resolve_mod_asset_path(sfx_owner, mod_dir, sfx_rel, "sfx")
                    .map_err(|e| Box::new((Some(sfx_blame()), e)))?;
                let wav_info = crate::wav::validate_file(&canon)
                    .map_err(|e| Box::new((Some(sfx_blame()), e)))?;
                if wav_info.exceeds_max_duration {
                    mod_diagnostics.push(ModDiagnostic {
                        mod_id: sfx_owner.to_owned(),
                        message: format!(
                            "warning: weapon '{name}' sfx '{sfx_rel}' duration (~{}s) exceeds {}s mixer limit and will be truncated",
                            wav_info.duration_secs_ceil,
                            crate::wav::MAX_WEAPON_SFX_DURATION_SECS,
                        ),
                        skipped: false,
                    });
                }
                weapon_sfx.insert(id, canon);
            }
        }
        baked_weapons.push(proto);
    }

    let ability_ids_by_name = assign_stable_id_map(
        drafts
            .abilities
            .iter()
            .map(|(name, draft)| (name, draft.source_mod.as_str())),
        preserved_abilities,
        |id| id.0,
        AbilityId,
        "ability",
    )?;
    let unit_ids_by_name = assign_stable_id_map(
        drafts
            .units
            .iter()
            .map(|(name, draft)| (name, draft.source_mod.as_str())),
        preserved_units,
        |id| id.0,
        UnitTypeId,
        "unit",
    )?;
    let mut baked_abilities = Vec::with_capacity(drafts.abilities.len());
    for (name, draft) in &drafts.abilities {
        let Some(&id) = ability_ids_by_name.get(name) else {
            continue;
        };
        let blame = || resolve_draft_blame(name, &draft.source_mod, &attribution.ability_patcher);
        let mut proto = bake_ability(id, draft).map_err(|e| Box::new((Some(blame()), e)))?;
        if let Some(target) = &proto.spawn_unit
            && crate::schema::resolve_ref(&draft.source_mod, target, &unit_ids_by_name).is_none()
        {
            let qualified = qualify_code_name(&draft.source_mod, target);
            let owner = attribution
                .deleted_units
                .get(&qualified)
                .cloned()
                .unwrap_or_else(blame);
            return Err(Box::new((
                Some(owner),
                ModError::InvalidValue {
                    context: format!("ability '{name}'.spawn_unit"),
                    message: format!("unknown unit '{target}'"),
                },
            )));
        }
        // The simulation has no caller namespace when it later resolves a
        // payload. Pin local references whenever the suffix is shared.
        if let Some(target) = &mut proto.spawn_unit
            && !target.contains(':')
        {
            let local = qualify_code_name(&draft.source_mod, target);
            if unit_ids_by_name.contains_key(&local)
                && unit_ids_by_name.keys().any(|key| {
                    *key != local && key.rsplit_once(':').is_some_and(|(_, name)| name == target)
                })
            {
                *target = local;
            }
        }
        // DF006: Validate `transform_target` references against the baked unit table and pin
        // ambiguous unqualified names to the declaring mod's namespace.
        if let Some(target) = &proto.transform_target
            && crate::schema::resolve_ref(&draft.source_mod, target, &unit_ids_by_name).is_none()
        {
            let qualified = qualify_code_name(&draft.source_mod, target);
            let owner = attribution
                .deleted_units
                .get(&qualified)
                .cloned()
                .unwrap_or_else(blame);
            return Err(Box::new((
                Some(owner),
                ModError::InvalidValue {
                    context: format!("ability '{name}'.transform_target"),
                    message: format!("unknown unit '{target}'"),
                },
            )));
        }
        if let Some(target) = &mut proto.transform_target
            && !target.contains(':')
        {
            let local = qualify_code_name(&draft.source_mod, target);
            if unit_ids_by_name.contains_key(&local)
                && unit_ids_by_name.keys().any(|key| {
                    *key != local && key.rsplit_once(':').is_some_and(|(_, name)| name == target)
                })
            {
                *target = local;
            }
        }
        baked_abilities.push(proto);
    }

    let mut baked_units = Vec::with_capacity(drafts.units.len());
    let mut unit_turrets = BTreeMap::new();
    let mut unit_sprites = BTreeMap::new();
    let mut turret_sprites = BTreeMap::new();
    for (name, draft) in &drafts.units {
        let Some(&id) = unit_ids_by_name.get(name) else {
            continue;
        };
        let (unit_proto, turrets) = bake_unit_with_units(
            id,
            draft,
            &unit_ids_by_name,
            &weapon_ids_by_name,
            &ability_ids_by_name,
        )
        .map_err(|e| {
            let blame = resolve_unit_error_blame(name, draft, attribution, &e);
            Box::new((Some(blame), e))
        })?;
        let asset_blame =
            || resolve_draft_blame(name, &draft.source_mod, &attribution.unit_patcher);
        let scale_owner = attribution
            .unit_visual_scale_owner
            .get(name)
            .map_or(draft.source_mod.as_str(), String::as_str);
        if scale_owner != "core" && unit_proto.visual.scale != rw_types::Fixed::ONE {
            mod_diagnostics.push(ModDiagnostic {
                mod_id: scale_owner.to_owned(),
                message: format!(
                    "warning: unit '{name}' sets non-1.0 'visual.scale'; the atlas renderer fits art to unit radius/footprint and ignores visual.scale"
                ),
                skipped: false,
            });
        }
        if let Some(sprite_rel) = &unit_proto.visual.sprite {
            let sprite_owner = attribution
                .unit_sprite_owner
                .get(name)
                .map_or(draft.source_mod.as_str(), String::as_str);
            if let Some(mod_dir) = mod_dirs.get(sprite_owner) {
                let owner_blame = || {
                    if sprite_owner == "core" {
                        asset_blame()
                    } else {
                        sprite_owner.to_owned()
                    }
                };
                let (canon, _) =
                    resolve_mod_asset_path(sprite_owner, mod_dir, sprite_rel, "sprite")
                        .map_err(|e| Box::new((Some(owner_blame()), e)))?;
                crate::png::validate_file(&canon, "unit sprite")
                    .map_err(|e| Box::new((Some(owner_blame()), e)))?;
                unit_sprites.insert(id, canon);
            }
        }
        for turret in &turrets {
            if let Some(ts_rel) = &turret.turret_sprite {
                let ts_owner = attribution
                    .turret_sprite_owner
                    .get(&(name.clone(), turret.name.clone()))
                    .map_or(draft.source_mod.as_str(), String::as_str);
                if let Some(mod_dir) = mod_dirs.get(ts_owner) {
                    let owner_blame = || {
                        if ts_owner == "core" {
                            asset_blame()
                        } else {
                            ts_owner.to_owned()
                        }
                    };
                    let (canon, _) =
                        resolve_mod_asset_path(ts_owner, mod_dir, ts_rel, "turret_sprite")
                            .map_err(|e| Box::new((Some(owner_blame()), e)))?;
                    crate::png::validate_file(&canon, "turret sprite")
                        .map_err(|e| Box::new((Some(owner_blame()), e)))?;
                    turret_sprites.insert((id, turret.name.clone()), canon);
                }
            }
        }
        if !turrets.is_empty() {
            unit_turrets.insert(id, turrets);
        }
        baked_units.push(unit_proto);
    }

    let mut game_modes = Vec::with_capacity(drafts.game_modes.len());
    for (name, draft) in &drafts.game_modes {
        let blame = || resolve_draft_blame(name, &draft.source_mod, &attribution.game_mode_patcher);
        let mode = bake_game_mode(draft).map_err(|e| Box::new((Some(blame()), e)))?;
        game_modes.push(mode);
    }

    let registry = BakedRegistry::bake(mods_meta, baked_units, baked_weapons, baked_abilities)
        .map_err(|e| {
            let blame = resolve_registry_error_blame(
                &e,
                &unit_ids_by_name,
                &weapon_ids_by_name,
                &ability_ids_by_name,
                drafts,
                attribution,
            );
            Box::new((blame, ModError::from(e)))
        })?;
    let asset_digests = collect_mod_asset_digests(mod_dirs)?;
    let bundle_hash = compute_bundle_hash(
        &registry.content_hash,
        &game_modes,
        &runtime_scripts,
        &asset_digests,
    );

    Ok(LoadedModPack {
        registry,
        manifests,
        game_modes,
        unit_turrets,
        unit_ids_by_name,
        weapon_ids_by_name,
        ability_ids_by_name,
        runtime_scripts,
        bundle_hash,
        mod_diagnostics,
        unit_sprites,
        turret_sprites,
        weapon_sfx,
        mod_maps,
    })
}

fn hash_len_prefixed_str(hasher: &mut blake3::Hasher, value: &str) {
    hasher.update(&(value.len() as u64).to_le_bytes());
    hasher.update(value.as_bytes());
}

fn is_bundle_asset_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| {
            ext.eq_ignore_ascii_case("png")
                || ext.eq_ignore_ascii_case("wav")
                || ext.eq_ignore_ascii_case("tmx")
        })
}

fn collect_mod_asset_digests(
    mod_dirs: &BTreeMap<String, PathBuf>,
) -> Result<Vec<(String, String, [u8; 32])>, AttributedError> {
    let mut digests = Vec::new();
    for (mod_id, mod_dir) in mod_dirs {
        let files =
            collect_files_sorted(mod_dir).map_err(|e| Box::new((Some(mod_id.clone()), e)))?;
        for abs_path in files {
            if !is_bundle_asset_extension(&abs_path) {
                continue;
            }
            let rel = abs_path.strip_prefix(mod_dir).unwrap_or(&abs_path);
            let rel_str = normalize_rel_path(rel);
            let raw_bytes =
                read_mod_file(&abs_path).map_err(|e| Box::new((Some(mod_id.clone()), e)))?;
            let bytes = if is_text_hash_extension(&abs_path) {
                normalize_crlf_bytes(&raw_bytes)
            } else {
                Cow::Borrowed(raw_bytes.as_slice())
            };
            let digest = *blake3::hash(&bytes).as_bytes();
            digests.push((mod_id.clone(), rel_str, digest));
        }
    }
    digests.sort_by(|a, b| (&a.0, &a.1).cmp(&(&b.0, &b.1)));
    Ok(digests)
}

pub(crate) fn compute_bundle_hash(
    registry_hash: &[u8; 32],
    game_modes: &[GameModeProto],
    runtime_scripts: &[LoadedRuntimeScript],
    asset_digests: &[(String, String, [u8; 32])],
) -> [u8; 32] {
    let mut bundle_hasher = blake3::Hasher::new();
    bundle_hasher.update(b"rw-loaded-mod-pack-v3");
    bundle_hasher.update(registry_hash);
    bundle_hasher.update(&(game_modes.len() as u64).to_le_bytes());
    for mode in game_modes {
        hash_len_prefixed_str(&mut bundle_hasher, &mode.code_name);
        bundle_hasher.update(&mode.starting_credits.to_le_bytes());
        bundle_hasher.update(&mode.income_multiplier_pct.to_le_bytes());
        let fog_mode_tag = match mode.effective_fog_mode() {
            rw_types::FogMode::None => 0_u8,
            rw_types::FogMode::Regular => 1_u8,
            rw_types::FogMode::Los => 2_u8,
        };
        bundle_hasher.update(&[
            u8::from(mode.fog_of_war),
            fog_mode_tag,
            u8::from(mode.nukes_enabled),
            mode.max_players,
            mode.tech_level_cap,
            mode.is_sandbox.map_or(2, u8::from),
            mode.allow_nukes.map_or(2, u8::from),
            mode.experimental_wars.map_or(2, u8::from),
            u8::from(mode.allow_no_hq_start),
        ]);
        hash_len_prefixed_str(&mut bundle_hasher, &mode.win_condition);
        bundle_hasher.update(&(mode.extra_rules.len() as u64).to_le_bytes());
        for (k, v) in &mode.extra_rules {
            hash_len_prefixed_str(&mut bundle_hasher, k);
            hash_len_prefixed_str(&mut bundle_hasher, v);
        }
    }
    bundle_hasher.update(&(runtime_scripts.len() as u64).to_le_bytes());
    for script in runtime_scripts {
        hash_len_prefixed_str(&mut bundle_hasher, &script.mod_id);
        hash_len_prefixed_str(&mut bundle_hasher, &script.relative_path);
        bundle_hasher.update(&script.content_hash);
    }
    bundle_hasher.update(&(asset_digests.len() as u64).to_le_bytes());
    for (mod_id, relative_path, content_hash) in asset_digests {
        hash_len_prefixed_str(&mut bundle_hasher, mod_id);
        hash_len_prefixed_str(&mut bundle_hasher, relative_path);
        bundle_hasher.update(content_hash);
    }
    *bundle_hasher.finalize().as_bytes()
}

fn collect_toml_files(dir: &Path) -> Result<Vec<PathBuf>, ModError> {
    match fs::symlink_metadata(dir) {
        Ok(meta) if meta.file_type().is_symlink() => {
            return Err(ModError::InvalidValue {
                context: format!("mod path '{}'", dir.display()),
                message: String::from("symlinks are forbidden inside mod directories"),
            });
        }
        Ok(meta) if meta.file_type().is_dir() => {}
        _ => return Ok(Vec::new()),
    }
    let mut files = Vec::new();
    for path in collect_files_sorted(dir)? {
        if path.extension().and_then(|e| e.to_str()) == Some("toml") {
            files.push(path);
        }
    }
    Ok(files)
}

pub(crate) fn collect_files_sorted(root: &Path) -> Result<Vec<PathBuf>, ModError> {
    collect_tracked_files(root, false)
}

pub(crate) fn collect_tracked_files(
    root: &Path,
    skip_links: bool,
) -> Result<Vec<PathBuf>, ModError> {
    let mut out = Vec::new();
    collect_files_rec(root, 0, &mut out, skip_links)?;
    out.sort();
    Ok(out)
}

fn collect_files_rec(
    dir: &Path,
    depth: usize,
    out: &mut Vec<PathBuf>,
    skip_links: bool,
) -> Result<(), ModError> {
    if depth > MAX_MOD_DIR_DEPTH {
        return Err(ModError::InvalidValue {
            context: format!("mod path '{}'", dir.display()),
            message: format!("mod directory nesting exceeds maximum depth ({MAX_MOD_DIR_DEPTH})"),
        });
    }
    let entries = fs::read_dir(dir).map_err(|e| ModError::Io {
        path: dir.to_path_buf(),
        message: e.to_string(),
    })?;
    let mut paths = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| ModError::Io {
            path: dir.to_path_buf(),
            message: e.to_string(),
        })?;
        paths.push(entry.path());
    }
    paths.sort();
    for path in paths {
        if let Some(name) = path.file_name().and_then(|n| n.to_str())
            && name.starts_with('.')
        {
            continue;
        }
        let meta = fs::symlink_metadata(&path).map_err(|e| ModError::Io {
            path: path.clone(),
            message: e.to_string(),
        })?;
        let ft = meta.file_type();
        if ft.is_symlink() {
            if skip_links {
                continue;
            }
            return Err(ModError::InvalidValue {
                context: format!("mod path '{}'", path.display()),
                message: String::from("symlinks are forbidden inside mod directories"),
            });
        }
        if ft.is_dir() {
            collect_files_rec(&path, depth + 1, out, skip_links)?;
        } else if ft.is_file() {
            out.push(path);
        }
    }
    Ok(())
}

/// Validates that a manifest- or prototype-declared relative asset/script path stays strictly
/// inside `mod_dir`: rejects absolute paths, backslashes, NUL bytes, `..` traversal, symlinks
/// along any path segment, and canonicalizes both paths to confirm containment inside the mod root.
fn resolve_mod_asset_path(
    mod_id: &str,
    mod_dir: &Path,
    raw_rel: &str,
    kind: &str,
) -> Result<(PathBuf, String), ModError> {
    let ctx = format!("mod '{mod_id}' {kind} path '{raw_rel}'");
    if raw_rel.trim().is_empty() || raw_rel.contains('\0') || raw_rel.contains('\\') {
        return Err(ModError::InvalidValue {
            context: ctx,
            message: format!("{kind} path must be a non-empty relative POSIX path"),
        });
    }
    let rel_path = Path::new(raw_rel);
    if rel_path.is_absolute() || raw_rel.starts_with('/') {
        return Err(ModError::InvalidValue {
            context: ctx,
            message: format!("absolute {kind} paths are forbidden"),
        });
    }

    // Pass 1 (lexical): validate EVERY component before touching the filesystem so traversal
    // attempts like `scripts/../outside.luau` always fail with `InvalidValue`, never `Io`.
    let mut clean_segments: Vec<String> = Vec::new();
    for component in rel_path.components() {
        match component {
            Component::CurDir => {}
            Component::Normal(seg) => {
                let seg_str = seg.to_string_lossy();
                if seg_str.is_empty() || seg_str == ".." || seg_str.starts_with('.') {
                    return Err(ModError::InvalidValue {
                        context: ctx,
                        message: format!("forbidden path segment '{seg_str}'"),
                    });
                }
                clean_segments.push(seg_str.into_owned());
            }
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(ModError::InvalidValue {
                    context: ctx,
                    message: String::from("path traversal outside mod root is forbidden"),
                });
            }
        }
    }

    if clean_segments.is_empty() {
        return Err(ModError::InvalidValue {
            context: ctx,
            message: String::from("script path must name a file inside the mod directory"),
        });
    }

    // Pass 2 (filesystem): walk each segment from `mod_dir` and reject any symlink component.
    let mut current = mod_dir.to_path_buf();
    for seg in &clean_segments {
        current.push(seg);
        let meta = fs::symlink_metadata(&current).map_err(|e| ModError::Io {
            path: current.clone(),
            message: e.to_string(),
        })?;
        if meta.file_type().is_symlink() {
            return Err(ModError::InvalidValue {
                context: ctx,
                message: String::from("symlinked script paths are forbidden"),
            });
        }
    }

    let target_meta = fs::symlink_metadata(&current).map_err(|e| ModError::Io {
        path: current.clone(),
        message: e.to_string(),
    })?;
    if !target_meta.file_type().is_file() {
        return Err(ModError::InvalidValue {
            context: ctx,
            message: String::from("script path must resolve to a regular file"),
        });
    }

    let canon_root = fs::canonicalize(mod_dir).map_err(|e| ModError::Io {
        path: mod_dir.to_path_buf(),
        message: e.to_string(),
    })?;
    let canon_target = fs::canonicalize(&current).map_err(|e| ModError::Io {
        path: current.clone(),
        message: e.to_string(),
    })?;
    if !canon_target.starts_with(&canon_root) {
        return Err(ModError::InvalidValue {
            context: ctx,
            message: String::from("canonical script path escapes mod root directory"),
        });
    }

    Ok((canon_target, clean_segments.join("/")))
}

// Bound both initial compilation and subsequent fingerprint scans, including
// files that grow between the metadata check and the read.
pub(crate) const MAX_MOD_FILE_BYTES: u64 = 16 * 1024 * 1024;

pub(crate) fn read_mod_file(path: &Path) -> Result<Vec<u8>, ModError> {
    let io_error = |e: std::io::Error| ModError::Io {
        path: path.to_path_buf(),
        message: e.to_string(),
    };
    let file = fs::File::open(path).map_err(io_error)?;
    let mut bytes = Vec::new();
    if file.metadata().map_err(io_error)?.len() <= MAX_MOD_FILE_BYTES {
        file.take(MAX_MOD_FILE_BYTES + 1)
            .read_to_end(&mut bytes)
            .map_err(io_error)?;
        if bytes.len() as u64 <= MAX_MOD_FILE_BYTES {
            return Ok(bytes);
        }
    }
    Err(ModError::InvalidValue {
        context: path.display().to_string(),
        message: format!("mod file exceeds {MAX_MOD_FILE_BYTES} bytes"),
    })
}

fn read_to_string(path: &Path) -> Result<String, ModError> {
    String::from_utf8(read_mod_file(path)?).map_err(|e| ModError::Io {
        path: path.to_path_buf(),
        message: e.to_string(),
    })
}

pub(crate) fn normalize_rel_path(path: &Path) -> String {
    path.components()
        .map(|c| c.as_os_str().to_string_lossy())
        .collect::<Vec<_>>()
        .join("/")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_mode(extra: BTreeMap<String, String>) -> GameModeProto {
        GameModeProto {
            code_name: String::from("core:duel"),
            display_name: String::from("Duel"),
            description: String::new(),
            starting_credits: 4_000,
            income_multiplier_pct: 100,
            fog_of_war: true,
            fog_mode: Some(rw_types::FogMode::Regular),
            nukes_enabled: true,
            max_players: 2,
            tech_level_cap: 3,
            win_condition: String::from("annihilation"),
            extra_rules: extra,
            is_sandbox: None,
            allow_nukes: None,
            experimental_wars: None,
            allow_no_hq_start: false,
            schedule: crate::schema::ModeSchedule::default(),
        }
    }

    #[test]
    fn compute_bundle_hash_separates_concatenation_boundaries() {
        let reg_hash = [0x42_u8; 32];

        // 1. extra_rules ("ab", "c") vs ("a", "bc") MUST NOT collide.
        let mode_a = sample_mode(BTreeMap::from([(String::from("ab"), String::from("c"))]));
        let mode_b = sample_mode(BTreeMap::from([(String::from("a"), String::from("bc"))]));
        assert_ne!(
            compute_bundle_hash(&reg_hash, &[mode_a], &[], &[]),
            compute_bundle_hash(&reg_hash, &[mode_b], &[], &[]),
        );

        // 2. runtime_scripts ("mod_a", "init.luau") vs ("mod_", "ainit.luau") MUST NOT collide.
        let script_a = LoadedRuntimeScript {
            mod_id: String::from("mod_a"),
            relative_path: String::from("init.luau"),
            source: String::new(),
            content_hash: [0x11; 32],
        };
        let script_b = LoadedRuntimeScript {
            mod_id: String::from("mod_"),
            relative_path: String::from("ainit.luau"),
            source: String::new(),
            content_hash: [0x11; 32],
        };
        assert_ne!(
            compute_bundle_hash(&reg_hash, &[], &[script_a], &[]),
            compute_bundle_hash(&reg_hash, &[], &[script_b], &[]),
        );

        // 3. asset_digests ("mod_a", "sprite.png") vs ("mod_", "asprite.png") and differing
        //    asset bytes MUST produce distinct hashes.
        let asset_a = [(
            String::from("mod_a"),
            String::from("sprite.png"),
            [0x22; 32],
        )];
        let asset_b = [(
            String::from("mod_"),
            String::from("asprite.png"),
            [0x22; 32],
        )];
        let asset_c = [(
            String::from("mod_a"),
            String::from("sprite.png"),
            [0x33; 32],
        )];
        assert_ne!(
            compute_bundle_hash(&reg_hash, &[], &[], &asset_a),
            compute_bundle_hash(&reg_hash, &[], &[], &asset_b),
        );
        assert_ne!(
            compute_bundle_hash(&reg_hash, &[], &[], &asset_a),
            compute_bundle_hash(&reg_hash, &[], &[], &asset_c),
        );
    }
}
