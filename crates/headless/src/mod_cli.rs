//! Modder authoring CLI helpers (`rw-headless mod-init` and `rw-headless mod-check`).
//!
//! - `mod-init <dir> [--id <mod_id>]`: scaffolds a valid declarative TOML + sandboxed Luau
//!   starter mod (`mod.toml`, sample unit/weapon/ability TOML, `scripts/init.luau`, and
//!   `rusty_warfare.d.luau` strict LSP typedefs).
//! - `mod-check <dir>`: validates either a single mod folder (`<dir>/mod.toml`) or a multi-mod
//!   directory (`<dir>/*/mod.toml`) with per-mod error isolation, Luau sandbox verification,
//!   and bundled `.tmx` map checks.

use std::collections::BTreeSet;
use std::fs::{self, File};
use std::io::{self, Read as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::maps::MapIndex;
use rw_modding::{
    LuauRuntime, LuauRuntimeConfig, ModLoadOptions, ModLoader, parse_manifest_toml,
    write_luau_typedefs,
};
use rw_net::hex32;
use serde::{Deserialize, Serialize};

use crate::mod_bridge::run_sandbox_kill_switch_checks;
use crate::paths;

/// Summary of a scaffolded starter mod created by [`run_mod_init`].
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ModInitReport {
    /// Target mod directory path.
    pub dir: PathBuf,
    /// Normalized mod identifier written to `mod.toml`.
    pub mod_id: String,
    /// Relative paths of files generated inside `dir`.
    pub created_files: Vec<String>,
}

/// Per-mod diagnostic record returned by [`run_mod_check`].
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ModCheckEntry {
    /// Mod identifier (or folder name if `mod.toml` failed to parse).
    pub mod_id: String,
    /// Semantic version string if loaded.
    pub version: String,
    /// `true` if this mod passed Stage 1 TOML/patching and Stage 2 Luau runtime validation.
    pub valid: bool,
    /// Canonical BLAKE3 content hash hex (when loaded).
    pub content_hash_hex: Option<String>,
    /// Per-mod diagnostic messages / errors.
    pub diagnostics: Vec<String>,
}

/// Complete validation report produced by [`run_mod_check`].
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ModCheckReport {
    /// Checked directory path.
    pub target_dir: PathBuf,
    /// `true` iff every checked mod, Luau script, sandbox kill-switch, and bundled map passed.
    pub valid: bool,
    /// Total successfully loaded mods (including dependency mods such as `core` when resolved).
    pub loaded_mod_count: usize,
    /// Total unit prototypes baked.
    pub unit_count: usize,
    /// Total weapon prototypes baked.
    pub weapon_count: usize,
    /// Total ability prototypes baked.
    pub ability_count: usize,
    /// Total game modes baked.
    pub game_mode_count: usize,
    /// Total bundled `.tmx` maps validated.
    pub map_count: usize,
    /// Baked registry BLAKE3 hex digest (if baking succeeded).
    pub registry_hash_hex: Option<String>,
    /// Per-mod diagnostics.
    pub mods: Vec<ModCheckEntry>,
    /// Aggregated error strings.
    pub errors: Vec<String>,
}

/// Maximum byte length of a valid mod identifier (matching `rw_modding::validate_mod_id`).
pub const MAX_MOD_ID_BYTES: usize = 64;

/// Maximum directory nesting depth copied when staging a single mod for `mod-check`.
const MAX_MOD_COPY_DEPTH: usize = 16;

/// Maximum `mod.toml` manifest size read directly by `mod-check` (`256 KiB`).
const MAX_MANIFEST_BYTES: u64 = 256 * 1024;

/// Maximum single file size copied during `mod-check` staging (`16 MiB`, matching `rw-modding`).
const MAX_STAGE_FILE_BYTES: u64 = 16 * 1024 * 1024;

/// Maximum total staged bytes per `mod-check` invocation (`128 MiB`).
const MAX_STAGE_TOTAL_BYTES: u64 = 128 * 1024 * 1024;

/// Maximum total staged files per `mod-check` invocation.
const MAX_STAGE_FILES: usize = 4_096;

/// Shared staging copy budget preventing disk-fill denial of service during `mod-check` staging.
#[derive(Clone, Copy, Debug)]
struct CopyBudget {
    max_files: usize,
    max_total_bytes: u64,
    max_file_bytes: u64,
    files_copied: usize,
    bytes_copied: u64,
}

impl Default for CopyBudget {
    fn default() -> Self {
        Self {
            max_files: MAX_STAGE_FILES,
            max_total_bytes: MAX_STAGE_TOTAL_BYTES,
            max_file_bytes: MAX_STAGE_FILE_BYTES,
            files_copied: 0,
            bytes_copied: 0,
        }
    }
}

fn ensure_non_symlink_dir(path: &Path) -> Result<(), String> {
    let meta = fs::symlink_metadata(path).map_err(|_| {
        format!(
            "mod path '{}' does not exist or is not a directory",
            path.display()
        )
    })?;
    if meta.file_type().is_symlink() {
        return Err(format!(
            "refusing to follow symlinked directory '{}'",
            path.display()
        ));
    }
    if !meta.is_dir() {
        return Err(format!(
            "mod path '{}' does not exist or is not a directory",
            path.display()
        ));
    }
    Ok(())
}

fn read_bounded_regular_file_utf8(
    path: &Path,
    max_bytes: u64,
    label: &str,
) -> Result<String, String> {
    let meta = fs::symlink_metadata(path)
        .map_err(|e| format!("failed inspecting {label} '{}': {e}", path.display()))?;
    if meta.file_type().is_symlink() {
        return Err(format!(
            "symlinks are forbidden for {label}: '{}'",
            path.display()
        ));
    }
    if !meta.is_file() {
        return Err(format!(
            "{label} '{}' is not a regular file",
            path.display()
        ));
    }
    if meta.len() > max_bytes {
        return Err(format!(
            "{label} '{}' exceeds maximum allowed size ({max_bytes} bytes)",
            path.display()
        ));
    }
    let file = File::open(path)
        .map_err(|e| format!("failed reading {label} '{}': {e}", path.display()))?;
    let mut buf = Vec::new();
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut buf)
        .map_err(|e| format!("failed reading {label} '{}': {e}", path.display()))?;
    if (buf.len() as u64) > max_bytes {
        return Err(format!(
            "{label} '{}' exceeds maximum allowed size ({max_bytes} bytes)",
            path.display()
        ));
    }
    String::from_utf8(buf)
        .map_err(|e| format!("{label} '{}' is not valid UTF-8: {e}", path.display()))
}

fn check_no_symlink_if_exists(path: &Path) -> Result<bool, String> {
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(format!(
                    "refusing to write through symlink '{}'",
                    path.display()
                ));
            }
            Ok(true)
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(err) => Err(format!("failed inspecting '{}': {err}", path.display())),
    }
}

/// Sanitizes or derives a valid lowercase `snake_case` mod identifier.
///
/// # Errors
/// Returns an error if the derived identifier is empty, exceeds [`MAX_MOD_ID_BYTES`] (`64` bytes),
/// or is `"core"`.
pub fn normalize_mod_id(raw: &str) -> Result<String, String> {
    let mut out = String::new();
    let mut prev_sep = false;
    for ch in raw.trim().chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_sep = false;
        } else if matches!(ch, '_' | '-' | ' ') && !out.is_empty() && !prev_sep {
            out.push('_');
            prev_sep = true;
        }
    }
    while out.ends_with('_') {
        out.pop();
    }
    if out.is_empty() || !out.chars().next().is_some_and(|c| c.is_ascii_alphabetic()) {
        return Err(format!(
            "invalid mod id '{raw}': must start with an ASCII letter and contain alphanumeric characters"
        ));
    }
    if out.len() > MAX_MOD_ID_BYTES {
        return Err(format!(
            "invalid mod id '{raw}': normalized id exceeds maximum length of {MAX_MOD_ID_BYTES} bytes (got {})",
            out.len()
        ));
    }
    if out == "core" {
        return Err(String::from(
            "mod id 'core' is reserved for the base game pack; choose another id",
        ));
    }
    Ok(out)
}

/// Scaffolds a valid starter mod package inside `target_dir`.
///
/// # Errors
/// Returns a descriptive error string if `target_dir` already contains a `mod.toml`, the mod ID
/// is invalid, or file creation fails.
#[expect(
    clippy::too_many_lines,
    reason = "scaffolds complete starter mod manifest, TOML unit/weapon/ability templates, Luau init script, and .d.luau typedefs"
)]
pub fn run_mod_init(target_dir: &Path, explicit_id: Option<&str>) -> Result<ModInitReport, String> {
    if let Ok(meta) = fs::symlink_metadata(target_dir) {
        if meta.file_type().is_symlink() {
            return Err(format!(
                "refusing to initialize mod inside symlink '{}'",
                target_dir.display()
            ));
        }
        if !meta.is_dir() {
            return Err(format!(
                "target path '{}' exists and is not a directory",
                target_dir.display()
            ));
        }
    }
    if check_no_symlink_if_exists(&target_dir.join("mod.toml"))? {
        return Err(format!(
            "'{}' already contains a mod.toml; refusing to overwrite existing mod",
            target_dir.display()
        ));
    }

    let raw_id = if let Some(id) = explicit_id {
        id.to_owned()
    } else {
        target_dir
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| {
                String::from("cannot derive mod id from target directory; pass --id <mod_id>")
            })?
            .to_owned()
    };
    let mod_id = normalize_mod_id(&raw_id)?;
    let display_title = title_case_id(&mod_id);
    let mut created_dirs: Vec<PathBuf> = Vec::new();
    let mut created_files: Vec<PathBuf> = Vec::new();

    let mut ensure_dir_tracked = |dir: &Path| -> Result<(), String> {
        let mut to_create = Vec::new();
        let mut cursor = Some(dir);
        while let Some(cur) = cursor {
            match fs::symlink_metadata(cur) {
                Ok(meta) => {
                    if meta.file_type().is_symlink() {
                        return Err(format!(
                            "refusing to initialize through symlinked directory '{}'",
                            cur.display()
                        ));
                    }
                    if !meta.is_dir() {
                        return Err(format!(
                            "path '{}' exists and is not a directory",
                            cur.display()
                        ));
                    }
                    break;
                }
                Err(err) if err.kind() == io::ErrorKind::NotFound => {
                    to_create.push(cur.to_path_buf());
                    cursor = cur.parent();
                }
                Err(err) => {
                    return Err(format!("failed inspecting '{}': {err}", cur.display()));
                }
            }
        }
        for new_dir in to_create.into_iter().rev() {
            fs::create_dir(&new_dir)
                .map_err(|e| format!("failed creating dir '{}': {e}", new_dir.display()))?;
            created_dirs.push(new_dir);
        }
        Ok(())
    };

    let scaffold_res = (|| -> Result<ModInitReport, String> {
        for rel_dir in [
            "data",
            "data/units",
            "data/weapons",
            "data/abilities",
            "scripts",
        ] {
            ensure_dir_tracked(&target_dir.join(rel_dir))?;
        }
        for rel_file in [
            "mod.toml",
            "data/weapons/starter_weapons.toml",
            "data/units/starter_units.toml",
            "data/abilities/starter_abilities.toml",
            "scripts/init.luau",
            "rusty_warfare.d.luau",
        ] {
            let p = target_dir.join(rel_file);
            if let Ok(meta) = fs::symlink_metadata(&p) {
                if meta.file_type().is_symlink() {
                    return Err(format!(
                        "refusing to write through symlink '{}'",
                        p.display()
                    ));
                }
                if meta.is_dir() {
                    return Err(format!("path '{}' exists and is a directory", p.display()));
                }
            }
        }

        let manifest_toml = format!(
            r#"id = "{mod_id}"
name = "{display_title}"
version = "0.1.0"
description = "Starter Rusty Warfare mod scaffolded by rw-headless mod-init."
author = "Mod Author"
entry_luau = "scripts/init.luau"
"#
        );
        let weapon_toml = r##"# Starter weapon definition — namespaced automatically as `<mod_id>:starter_railgun`.
[[weapons]]
code_name = "starter_railgun"
kind = "ballistic"
damage = 75
splash_radius = 0.5
range = 16.0
reload_seconds = 1.25
projectile_speed = 30.0
deflectable = true
deflection_cost = 1
can_target_domains = ["land", "hover", "amphibious", "naval"]

[weapons.visual]
style = "RailgunSlug"
neon_glow = "#00E5FF"
core_color = "#FFFFFF"
muzzle_flash = "#38BDF8"
impact_ring = "#FF2E97"
trail_width = 0.24
emissive_intensity = 1.50
"##;
        let unit_toml = format!(
            r##"# Starter unit definition — namespaced automatically as `{mod_id}:vanguard_skirmisher`.
[[units]]
code_name = "vanguard_skirmisher"
display_name = "{display_title} — Vanguard Skirmisher"
move_domain = "land"
max_hp = 520
max_shield = 120
cost_credits = 650
build_time_seconds = 9.0
move_speed = 3.2
speed_scale = 1.0
turn_rate_deg_per_sec = 180.0
radius = 0.70
sight_range = 15.0
tech_tier = 1
shield_regen_per_sec = 10.0
weapons = ["starter_railgun"]
abilities = ["starter_overcharge"]

[[units.turrets]]
name = "main_rail"
offset_x = 0.15
offset_y = 0.0
weapon = "starter_railgun"
arc_degrees = 360.0
turn_rate_deg_per_sec = 220.0
recoil_distance = 0.20

[units.visual]
silhouette = "TrackedHull"
primary_gunmetal = "#161B26"
secondary_plate = "#273142"
neon_accent = "#00E5FF"
emissive_intensity = 1.30
trail_style = "SlagSpark"
strategic_icon = "Tank"
scale = 1.0
"##
        );
        let ability_toml = r#"# Starter activated ability — namespaced automatically as `<mod_id>:starter_overcharge`.
[[abilities]]
code_name = "starter_overcharge"
effect = "script"
cooldown_seconds = 18.0
energy_cost = 50
range = 0.0
"#;
        let init_luau = format!(
            r#"--!strict
-- {display_title} — Deterministic Stage-2 Luau Runtime Script
-- Zero hardcoded numeric IDs: resolve all prototypes dynamically via ctx:resolve_*.

rw.state.{mod_id}_matches = rw.state.{mod_id}_matches or 0
rw.state.{mod_id}_activations = rw.state.{mod_id}_activations or 0

rw.on_match_start(function(ctx, _ev)
	rw.state.{mod_id}_matches = (rw.state.{mod_id}_matches or 0) + 1
	local size = ctx:map_size()
	ctx:emit_notification(
		"{display_title} loaded (" .. tostring(size.width) .. "x" .. tostring(size.height) .. ")",
		nil,
		"{mod_id}",
		"info"
	)
end)

rw.on_ability(function(ctx, ev)
	local overcharge_id = ctx:resolve_ability("{mod_id}:starter_overcharge")
	if overcharge_id == nil or ev.ability ~= overcharge_id then
		return
	end
	rw.state.{mod_id}_activations = (rw.state.{mod_id}_activations or 0) + 1
	ctx:add_shield(ev.caster, 100)
	ctx:heal_unit(ev.caster, 60)
end)
"#
        );

        let mut write_tracked = |rel: &str, content: &str| -> Result<(), String> {
            let p = target_dir.join(rel);
            let pre_existed = check_no_symlink_if_exists(&p)?;
            fs::write(&p, content).map_err(|e| format!("failed writing {rel}: {e}"))?;
            if !pre_existed {
                created_files.push(p);
            }
            Ok(())
        };

        write_tracked("mod.toml", &manifest_toml)?;
        write_tracked("data/weapons/starter_weapons.toml", weapon_toml)?;
        write_tracked("data/units/starter_units.toml", &unit_toml)?;
        write_tracked("data/abilities/starter_abilities.toml", ability_toml)?;
        write_tracked("scripts/init.luau", &init_luau)?;

        let typedefs_path = target_dir.join("rusty_warfare.d.luau");
        let typedefs_pre_existed = check_no_symlink_if_exists(&typedefs_path)?;
        write_luau_typedefs(&typedefs_path)
            .map_err(|e| format!("failed writing rusty_warfare.d.luau: {e}"))?;
        if !typedefs_pre_existed {
            created_files.push(typedefs_path);
        }

        Ok(ModInitReport {
            dir: target_dir.to_path_buf(),
            mod_id: mod_id.clone(),
            created_files: vec![
                String::from("mod.toml"),
                String::from("data/weapons/starter_weapons.toml"),
                String::from("data/units/starter_units.toml"),
                String::from("data/abilities/starter_abilities.toml"),
                String::from("scripts/init.luau"),
                String::from("rusty_warfare.d.luau"),
            ],
        })
    })();

    if scaffold_res.is_err() {
        for path in created_files.into_iter().rev() {
            let _ = fs::remove_file(path);
        }
        for dir in created_dirs.into_iter().rev() {
            let _ = fs::remove_dir(dir);
        }
    }
    scaffold_res
}

/// Validates a single mod folder (`<dir>/mod.toml`) or a directory of mods (`<dir>/*/mod.toml`).
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "handles single-mod staging with optional core dependency resolution, per-mod isolation, Luau sandbox, and bundled map checks"
)]
pub fn run_mod_check(target_dir: &Path, core_mods_dir: Option<&Path>) -> ModCheckReport {
    let mut errors = Vec::new();
    let mut mods = Vec::new();

    if let Err(err) = ensure_non_symlink_dir(target_dir) {
        errors.push(err);
        return ModCheckReport {
            target_dir: target_dir.to_path_buf(),
            valid: false,
            loaded_mod_count: 0,
            unit_count: 0,
            weapon_count: 0,
            ability_count: 0,
            game_mode_count: 0,
            map_count: 0,
            registry_hash_hex: None,
            mods,
            errors,
        };
    }

    let sandbox = run_sandbox_kill_switch_checks();
    if !sandbox.stripped_globals_verified
        || !sandbox.env_isolation_verified
        || !sandbox.instruction_kill_switch_verified
        || !sandbox.errors.is_empty()
    {
        errors.extend(sandbox.errors);
    }

    // If `target_dir/mod.toml` exists, stage this single mod into a clean temporary directory
    // (alongside `core` if it declares a `core` dependency) so `ModLoader` validates it cleanly
    // without touching any unrelated sibling folders!
    let _temp_stage_guard: Option<TempDirCleanupGuard>;
    let mut injected_external_core = false;
    let top_manifest = target_dir.join("mod.toml");
    let top_manifest_meta = fs::symlink_metadata(&top_manifest).ok();
    let is_single_mod = match &top_manifest_meta {
        Some(meta) if meta.file_type().is_symlink() => {
            let err = format!(
                "symlinks are forbidden inside mod packages: '{}'",
                top_manifest.display()
            );
            errors.push(err.clone());
            mods.push(ModCheckEntry {
                mod_id: target_dir
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("unknown")
                    .to_owned(),
                version: String::new(),
                valid: false,
                content_hash_hex: None,
                diagnostics: vec![err],
            });
            return ModCheckReport {
                target_dir: target_dir.to_path_buf(),
                valid: false,
                loaded_mod_count: 0,
                unit_count: 0,
                weapon_count: 0,
                ability_count: 0,
                game_mode_count: 0,
                map_count: 0,
                registry_hash_hex: None,
                mods,
                errors,
            };
        }
        Some(meta) => meta.is_file(),
        None => false,
    };

    let load_dir = if is_single_mod {
        match stage_single_mod_for_check(target_dir, core_mods_dir) {
            Ok(staged) => {
                let path = staged.path().to_path_buf();
                _temp_stage_guard = Some(staged);
                path
            }
            Err(err) => {
                errors.push(err.clone());
                mods.push(ModCheckEntry {
                    mod_id: target_dir
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or("unknown")
                        .to_owned(),
                    version: String::new(),
                    valid: false,
                    content_hash_hex: None,
                    diagnostics: vec![err],
                });
                return ModCheckReport {
                    target_dir: target_dir.to_path_buf(),
                    valid: false,
                    loaded_mod_count: 0,
                    unit_count: 0,
                    weapon_count: 0,
                    ability_count: 0,
                    game_mode_count: 0,
                    map_count: 0,
                    registry_hash_hex: None,
                    mods,
                    errors,
                };
            }
        }
    } else if let Some(core_dir) = core_mods_dir {
        // Always validate explicit `--core-mods-dir` even when `target_dir/core/mod.toml` exists.
        if let Err(err) = resolve_core_mod_dir(core_dir) {
            errors.push(err);
            return ModCheckReport {
                target_dir: target_dir.to_path_buf(),
                valid: false,
                loaded_mod_count: 0,
                unit_count: 0,
                weapon_count: 0,
                ability_count: 0,
                game_mode_count: 0,
                map_count: 0,
                registry_hash_hex: None,
                mods,
                errors,
            };
        }
        let local_core_manifest = target_dir.join("core/mod.toml");
        let has_local_core = match fs::symlink_metadata(&local_core_manifest) {
            Ok(meta) if meta.file_type().is_symlink() => {
                errors.push(format!(
                    "symlinks are forbidden inside mod packages: '{}'",
                    local_core_manifest.display()
                ));
                return ModCheckReport {
                    target_dir: target_dir.to_path_buf(),
                    valid: false,
                    loaded_mod_count: 0,
                    unit_count: 0,
                    weapon_count: 0,
                    ability_count: 0,
                    game_mode_count: 0,
                    map_count: 0,
                    registry_hash_hex: None,
                    mods,
                    errors,
                };
            }
            Ok(meta) => meta.is_file(),
            Err(_) => false,
        };
        if has_local_core {
            _temp_stage_guard = None;
            target_dir.to_path_buf()
        } else {
            injected_external_core = true;
            match stage_multi_mod_dir_for_check(target_dir, core_dir) {
                Ok(staged) => {
                    let path = staged.path().to_path_buf();
                    _temp_stage_guard = Some(staged);
                    path
                }
                Err(err) => {
                    errors.push(err);
                    return ModCheckReport {
                        target_dir: target_dir.to_path_buf(),
                        valid: false,
                        loaded_mod_count: 0,
                        unit_count: 0,
                        weapon_count: 0,
                        ability_count: 0,
                        game_mode_count: 0,
                        map_count: 0,
                        registry_hash_hex: None,
                        mods,
                        errors,
                    };
                }
            }
        }
    } else {
        _temp_stage_guard = None;
        target_dir.to_path_buf()
    };

    let options = ModLoadOptions {
        enabled_mods: None,
        load_order: Vec::new(),
        isolate_errors: true,
    };

    let loader = ModLoader::new();
    match loader.load_directory_with_options(&load_dir, &options) {
        Ok(pack) => {
            let mut failed_mod_ids: BTreeSet<String> = BTreeSet::new();
            let mut diag_by_mod: std::collections::BTreeMap<String, Vec<String>> =
                std::collections::BTreeMap::new();

            for diag in &pack.mod_diagnostics {
                diag_by_mod
                    .entry(diag.mod_id.clone())
                    .or_default()
                    .push(diag.message.clone());
                if diag.skipped {
                    failed_mod_ids.insert(diag.mod_id.clone());
                    errors.push(format!("[{}] {}", diag.mod_id, diag.message));
                }
            }

            // Stage 2: Load & execute all runtime scripts with per-mod isolation.
            match LuauRuntime::new(LuauRuntimeConfig::default()) {
                Ok(mut rt) => match rt.load_mod_pack_isolated(&pack) {
                    Ok(rt_diags) => {
                        for diag in rt_diags {
                            diag_by_mod
                                .entry(diag.mod_id.clone())
                                .or_default()
                                .push(diag.message.clone());
                            if diag.skipped {
                                failed_mod_ids.insert(diag.mod_id.clone());
                                errors.push(format!("[{} runtime] {}", diag.mod_id, diag.message));
                            }
                        }
                    }
                    Err(err) => {
                        failed_mod_ids.insert(String::from("core"));
                        errors.push(format!("[core runtime] {err}"));
                    }
                },
                Err(err) => {
                    errors.push(format!("LuauRuntime init error: {err}"));
                }
            }

            // Validate any mod-bundled `.tmx` maps.
            let mut bundled = MapIndex::default();
            bundled.bundled(&pack);
            for (entry, _, issues) in bundled.checks() {
                let Some(mod_id) = entry.mod_id.as_deref() else {
                    continue;
                };
                for issue in issues {
                    let msg = format!("map '{}': {issue}", entry.id);
                    diag_by_mod
                        .entry(mod_id.to_owned())
                        .or_default()
                        .push(msg.clone());
                    failed_mod_ids.insert(mod_id.to_owned());
                    errors.push(format!("[{mod_id}] {msg}"));
                }
            }

            let mut seen_ids = BTreeSet::new();
            for meta in &pack.registry.mods {
                seen_ids.insert(meta.mod_id.clone());
                let mod_diags = diag_by_mod.remove(&meta.mod_id).unwrap_or_default();
                let is_ok = !failed_mod_ids.contains(&meta.mod_id);
                mods.push(ModCheckEntry {
                    mod_id: meta.mod_id.clone(),
                    version: meta.version.clone(),
                    valid: is_ok,
                    content_hash_hex: Some(hex32(&meta.content_hash)),
                    diagnostics: mod_diags,
                });
            }
            for (mod_id, mod_diags) in diag_by_mod {
                if !seen_ids.contains(&mod_id) {
                    mods.push(ModCheckEntry {
                        mod_id,
                        version: String::new(),
                        valid: false,
                        content_hash_hex: None,
                        diagnostics: mod_diags,
                    });
                }
            }

            let only_injected_core = injected_external_core
                && mods.iter().all(|m| m.mod_id == "core")
                && errors.is_empty();
            if (pack.manifests.is_empty() && mods.is_empty()) || only_injected_core {
                errors.push(format!("no mods found under '{}'", target_dir.display()));
            }

            let valid = errors.is_empty() && !mods.is_empty() && mods.iter().all(|m| m.valid);
            ModCheckReport {
                target_dir: target_dir.to_path_buf(),
                valid,
                loaded_mod_count: pack.manifests.len(),
                unit_count: pack.registry.units.len(),
                weapon_count: pack.registry.weapons.len(),
                ability_count: pack.registry.abilities.len(),
                game_mode_count: pack.game_modes.len(),
                map_count: pack.mod_maps.len(),
                registry_hash_hex: Some(hex32(&pack.registry.content_hash)),
                mods,
                errors,
            }
        }
        Err(err) => {
            errors.push(err.to_string());
            ModCheckReport {
                target_dir: target_dir.to_path_buf(),
                valid: false,
                loaded_mod_count: 0,
                unit_count: 0,
                weapon_count: 0,
                ability_count: 0,
                game_mode_count: 0,
                map_count: 0,
                registry_hash_hex: None,
                mods,
                errors,
            }
        }
    }
}

static STAGE_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Builds a strictly safe, traversal-free temp staging directory name from a mod ID.
///
/// Never interpolates raw `mod_id` into filesystem paths; retains at most 24 ASCII `[a-z0-9_-]`
/// characters paired with an 8-hex-char BLAKE3 digest prefix so arbitrary or malicious IDs can
/// never escape `std::env::temp_dir()`.
#[must_use]
pub fn safe_mod_check_staging_name(mod_id: &str, pid: u32, nanos: u128, seq: u64) -> String {
    let mut safe_prefix = String::with_capacity(24);
    for ch in mod_id.chars() {
        let lower = ch.to_ascii_lowercase();
        if lower.is_ascii_alphanumeric() || matches!(lower, '_' | '-') {
            safe_prefix.push(lower);
            if safe_prefix.len() >= 24 {
                break;
            }
        }
    }
    if safe_prefix.is_empty() {
        safe_prefix.push_str("mod");
    }
    let hash_hex = blake3::hash(mod_id.as_bytes()).to_hex();
    let hash_prefix = &hash_hex.as_str()[..8];
    format!("rw_mod_check_{safe_prefix}_{hash_prefix}_{pid}_{nanos}_{seq}")
}

fn is_safe_single_folder_name(name: &str) -> bool {
    !name.is_empty()
        && name != "."
        && name != ".."
        && !name
            .chars()
            .any(|c| c == '\0' || c.is_control() || matches!(c, '/' | '\\'))
}

/// RAII guard that removes a temporary `mod-check` staging directory on drop,
/// guaranteeing zero leaked temp folders even if recursive copying errors out partway through.
struct TempDirCleanupGuard {
    path: PathBuf,
}

impl TempDirCleanupGuard {
    const fn new(path: PathBuf) -> Self {
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirCleanupGuard {
    fn drop(&mut self) {
        if !self.path.as_os_str().is_empty() {
            let _ = fs::remove_dir_all(&self.path);
        }
    }
}

fn stage_single_mod_for_check(
    mod_dir: &Path,
    core_mods_dir: Option<&Path>,
) -> Result<TempDirCleanupGuard, String> {
    ensure_non_symlink_dir(mod_dir)?;
    let manifest_src =
        read_bounded_regular_file_utf8(&mod_dir.join("mod.toml"), MAX_MANIFEST_BYTES, "mod.toml")?;
    let (manifest, _) =
        parse_manifest_toml(&manifest_src).map_err(|e| format!("invalid mod.toml: {e}"))?;

    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let seq = STAGE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let stage_name = safe_mod_check_staging_name(&manifest.id, std::process::id(), nanos, seq);
    let temp_root = std::env::temp_dir();
    fs::create_dir_all(&temp_root)
        .map_err(|e| format!("failed ensuring temp root '{}': {e}", temp_root.display()))?;
    let stage = temp_root.join(&stage_name);
    fs::create_dir(&stage).map_err(|e| format!("failed creating temp staging dir: {e}"))?;
    let guard = TempDirCleanupGuard::new(stage);

    let folder_name = if manifest.id == "core" {
        String::from("core")
    } else {
        let candidate_name = mod_dir
            .file_name()
            .and_then(|n| n.to_str())
            .filter(|name| is_safe_single_folder_name(name) && *name != "core");
        if let Some(name) = candidate_name {
            name.to_owned()
        } else {
            let hash_hex = blake3::hash(manifest.id.as_bytes()).to_hex();
            format!("mod_{}", &hash_hex.as_str()[..8])
        }
    };
    let mut budget = CopyBudget::default();
    copy_dir_recursive_with_budget(mod_dir, &guard.path().join(&folder_name), &mut budget)?;

    // Stage `core` whenever `--core-mods-dir` is explicitly provided (validating it up front),
    // or auto-discover `core` when the mod declares a `core` dependency.
    if manifest.id != "core" {
        if let Some(dir) = core_mods_dir {
            let core_src = resolve_core_mod_dir(dir)?;
            copy_dir_recursive_with_budget(&core_src, &guard.path().join("core"), &mut budget)?;
        } else if manifest.dependencies.contains_key("core")
            && let Some(parent) = paths::discover_mods_dir(None)
            && let Ok(core_src) = resolve_core_mod_dir(&parent)
        {
            copy_dir_recursive_with_budget(&core_src, &guard.path().join("core"), &mut budget)?;
        }
    }

    Ok(guard)
}

fn verify_core_mod_dir(candidate: &Path) -> Result<bool, String> {
    let manifest_path = candidate.join("mod.toml");
    let meta = match fs::symlink_metadata(&manifest_path) {
        Ok(meta) => meta,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(err) => {
            return Err(format!(
                "failed inspecting '{}': {err}",
                manifest_path.display()
            ));
        }
    };
    if meta.file_type().is_symlink() {
        return Err(format!(
            "symlinks are forbidden for core mod manifest: '{}'",
            manifest_path.display()
        ));
    }
    if !meta.is_file() {
        return Ok(false);
    }
    let src = read_bounded_regular_file_utf8(&manifest_path, MAX_MANIFEST_BYTES, "core mod.toml")?;
    let (manifest, _) =
        parse_manifest_toml(&src).map_err(|e| format!("invalid core mod.toml: {e}"))?;
    if manifest.id != "core" {
        return Err(format!(
            "core mods directory '{}' has manifest id '{}' instead of 'core'",
            candidate.display(),
            manifest.id
        ));
    }
    Ok(true)
}

fn resolve_core_mod_dir(dir: &Path) -> Result<PathBuf, String> {
    let dir_meta = fs::symlink_metadata(dir).map_err(|_| {
        format!(
            "core mods directory '{}' does not exist or is not a directory",
            dir.display()
        )
    })?;
    if dir_meta.file_type().is_symlink() {
        return Err(format!(
            "refusing to follow symlinked core mods directory '{}'",
            dir.display()
        ));
    }
    if !dir_meta.is_dir() {
        return Err(format!(
            "core mods directory '{}' does not exist or is not a directory",
            dir.display()
        ));
    }
    let nested = dir.join("core");
    match fs::symlink_metadata(&nested) {
        Ok(meta) if meta.file_type().is_symlink() => {
            return Err(format!(
                "refusing to follow symlinked core directory '{}'",
                nested.display()
            ));
        }
        Ok(meta) if meta.is_dir() => {
            if verify_core_mod_dir(&nested)? {
                return Ok(nested);
            }
        }
        Ok(_) | Err(_) => {}
    }
    if verify_core_mod_dir(dir)? {
        return Ok(dir.to_path_buf());
    }
    Err(format!(
        "core mods directory '{}' does not contain a valid core/mod.toml or mod.toml with id = \"core\"",
        dir.display()
    ))
}

fn stage_multi_mod_dir_for_check(
    mods_dir: &Path,
    core_mods_dir: &Path,
) -> Result<TempDirCleanupGuard, String> {
    ensure_non_symlink_dir(mods_dir)?;
    let core_src = resolve_core_mod_dir(core_mods_dir)?;
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let seq = STAGE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let stage_name = safe_mod_check_staging_name("multi_mod_dir", std::process::id(), nanos, seq);
    let temp_root = std::env::temp_dir();
    fs::create_dir_all(&temp_root)
        .map_err(|e| format!("failed ensuring temp root '{}': {e}", temp_root.display()))?;
    let stage = temp_root.join(&stage_name);
    fs::create_dir(&stage).map_err(|e| format!("failed creating temp staging dir: {e}"))?;
    let guard = TempDirCleanupGuard::new(stage);

    let mut budget = CopyBudget::default();
    copy_dir_recursive_with_budget(&core_src, &guard.path().join("core"), &mut budget)?;
    let entries = fs::read_dir(mods_dir)
        .map_err(|e| format!("failed reading dir '{}': {e}", mods_dir.display()))?;
    let mut staged_any_target = false;
    for entry_res in entries {
        let entry = entry_res.map_err(|e| format!("dir entry error: {e}"))?;
        let name = entry.file_name();
        let name_lossy = name.to_string_lossy();
        if name == "core" || name_lossy.starts_with('.') {
            continue;
        }
        let src = entry.path();
        let meta = fs::symlink_metadata(&src)
            .map_err(|e| format!("failed stat '{}': {e}", src.display()))?;
        if meta.file_type().is_symlink() {
            return Err(format!(
                "refusing to follow symlink '{}' inside mod directory",
                src.display()
            ));
        }
        if meta.file_type().is_dir() {
            copy_dir_recursive_with_budget(&src, &guard.path().join(&name), &mut budget)?;
            staged_any_target = true;
        } else if meta.is_file() {
            let is_legacy_marker = name_lossy.eq_ignore_ascii_case("mod-info.txt")
                || src
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("ini"));
            if is_legacy_marker {
                let dst = guard.path().join(&name);
                copy_file_bounded(&src, &dst, meta.len(), &mut budget)?;
                staged_any_target = true;
            }
        }
    }
    if !staged_any_target {
        return Err(format!("no mods found under '{}'", mods_dir.display()));
    }
    Ok(guard)
}

fn copy_file_bounded(
    src_path: &Path,
    dst_path: &Path,
    reported_len: u64,
    budget: &mut CopyBudget,
) -> Result<(), String> {
    if budget.files_copied >= budget.max_files {
        return Err(format!(
            "mod staging file count exceeds maximum limit ({})",
            budget.max_files
        ));
    }
    if reported_len > budget.max_file_bytes {
        return Err(format!(
            "mod file '{}' ({reported_len} bytes) exceeds maximum file size ({} bytes)",
            src_path.display(),
            budget.max_file_bytes
        ));
    }
    if budget.bytes_copied.saturating_add(reported_len) > budget.max_total_bytes {
        return Err(format!(
            "mod staging total bytes exceeds maximum limit ({} bytes)",
            budget.max_total_bytes
        ));
    }
    let src_file = File::open(src_path)
        .map_err(|e| format!("failed opening '{}': {e}", src_path.display()))?;
    let mut dst_file = File::create(dst_path)
        .map_err(|e| format!("failed creating '{}': {e}", dst_path.display()))?;
    let mut limited = src_file.take(budget.max_file_bytes.saturating_add(1));
    let copied = io::copy(&mut limited, &mut dst_file)
        .map_err(|e| format!("failed copying '{}': {e}", src_path.display()))?;
    if copied > budget.max_file_bytes {
        return Err(format!(
            "mod file '{}' exceeded maximum file size ({} bytes) during copy",
            src_path.display(),
            budget.max_file_bytes
        ));
    }
    budget.bytes_copied = budget.bytes_copied.saturating_add(copied);
    if budget.bytes_copied > budget.max_total_bytes {
        return Err(format!(
            "mod staging total bytes exceeds maximum limit ({} bytes)",
            budget.max_total_bytes
        ));
    }
    budget.files_copied = budget.files_copied.saturating_add(1);
    Ok(())
}

fn copy_dir_recursive_with_budget(
    src: &Path,
    dst: &Path,
    budget: &mut CopyBudget,
) -> Result<(), String> {
    copy_dir_recursive_bounded(src, dst, 0, budget)
}

fn copy_dir_recursive_bounded(
    src: &Path,
    dst: &Path,
    depth: usize,
    budget: &mut CopyBudget,
) -> Result<(), String> {
    if depth > MAX_MOD_COPY_DEPTH {
        return Err(format!(
            "mod directory nesting exceeds maximum depth ({MAX_MOD_COPY_DEPTH}): '{}'",
            src.display()
        ));
    }
    let root_meta = fs::symlink_metadata(src)
        .map_err(|e| format!("metadata error on '{}': {e}", src.display()))?;
    if root_meta.file_type().is_symlink() {
        return Err(format!(
            "symlinks are forbidden inside mod packages: '{}'",
            src.display()
        ));
    }
    if !root_meta.is_dir() {
        return Err(format!("expected directory '{}'", src.display()));
    }
    fs::create_dir_all(dst).map_err(|e| format!("failed creating dir '{}': {e}", dst.display()))?;
    let entries =
        fs::read_dir(src).map_err(|e| format!("failed reading dir '{}': {e}", src.display()))?;
    for entry_res in entries {
        let entry = entry_res.map_err(|e| format!("dir entry error: {e}"))?;
        let file_name = entry.file_name();
        // Skip dotfiles and dotdirs (e.g. `.git/`, `.DS_Store`, `.gitignore`) so
        // git-managed mod repos with symlinks/objects inside `.git/` stage cleanly.
        if file_name.to_string_lossy().starts_with('.') {
            continue;
        }
        let src_path = entry.path();
        let dst_path = dst.join(&file_name);
        let meta = fs::symlink_metadata(&src_path)
            .map_err(|e| format!("metadata error on '{}': {e}", src_path.display()))?;
        if meta.file_type().is_symlink() {
            return Err(format!(
                "symlinks are forbidden inside mod packages: '{}'",
                src_path.display()
            ));
        }
        if meta.is_dir() {
            copy_dir_recursive_bounded(&src_path, &dst_path, depth + 1, budget)?;
        } else if meta.is_file() {
            copy_file_bounded(&src_path, &dst_path, meta.len(), budget)?;
        }
    }
    Ok(())
}

fn title_case_id(id: &str) -> String {
    id.split('_')
        .filter(|part| !part.is_empty())
        .map(|part| {
            let mut chars = part.chars();
            match chars.next() {
                None => String::new(),
                Some(first) => {
                    let mut s = String::new();
                    s.push(first.to_ascii_uppercase());
                    s.push_str(chars.as_str());
                    s
                }
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}
