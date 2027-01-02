//! TOML + sandboxed deterministic Luau modding engine and [`BakedRegistry`] compiler.
//!
//! Unsupported `.ini` mod packages are explicitly out of scope; Rusty Warfare
//! provides a two-stage deterministic modding pipeline:
//!
//! - **Stage 1 (Load-time)**: Declarative TOML packages (`mod.toml`, `data/units/*.toml`,
//!   `data/weapons/*.toml`, `data/abilities/*.toml`, `data/game_modes/*.toml`), deterministic
//!   topological dependency resolution, Factorio-style `data/patches.luau` patching in a
//!   sandboxed Luau VM, and flat baking into an immutable BLAKE3-verified [`BakedRegistry`].
//! - **Stage 2 (Runtime)**: Hardened deterministic Luau VM (`mlua` vendored Luau) with stripped
//!   unsafe/non-deterministic globals, seeded `ChaCha8Rng`, sorted iteration, hard memory cap,
//!   instruction budget kill-switch, batched [`ModMutation`] event hooks, per-mod profiler stats,
//!   and canonical BLAKE3 `mod_state_hash` for lockstep desync detection.
//! - **Stage 3 (Authoring DX)**: Atomic [`HotReloadManager`] with rollback-on-error and
//!   [`generate_luau_typedefs`] for strict `rusty_warfare.d.luau` LSP autocomplete.

#![forbid(unsafe_code)]

pub mod error;
#[cfg(feature = "luau")]
pub mod hot_reload;
pub mod loader;
#[cfg(feature = "luau")]
pub mod patcher;
mod png;
#[cfg(feature = "luau")]
pub mod runtime;
#[cfg(feature = "luau")]
pub mod sandbox;
pub mod schema;
pub mod semver;
#[cfg(feature = "luau")]
mod transaction;
pub mod typedefs;
mod wav;

pub use error::ModError;
#[cfg(feature = "luau")]
pub use hot_reload::{FileFingerprint, HotReloadManager, HotReloadOutcome};
pub use loader::{
    LoadedModPack, LoadedRuntimeScript, ModDiagnostic, ModLoadOptions, ModLoader, ModMapEntry,
    compute_mod_dir_hash,
};
#[cfg(feature = "luau")]
pub use patcher::{
    MAX_PATCH_COLLECTION_ITEMS, MAX_PATCH_HOST_BYTES, MAX_PATCH_PROTOTYPES_PER_KIND,
    MAX_PATCH_STRING_BYTES, apply_luau_patch,
};
#[cfg(feature = "luau")]
pub use runtime::{
    AbilityEvent, BuildCompleteEvent, CaptureEvent, DEFAULT_GAME_MODE_ID, DamageEvent, DeathEvent,
    DispatchReport, FireEvent, HookError, LuauRuntime, MAX_HOOKS_PER_MOD,
    MAX_MUTATION_BYTES_PER_DISPATCH, MAX_MUTATION_BYTES_PER_HOOK, MAX_MUTATIONS_PER_DISPATCH,
    MAX_MUTATIONS_PER_HOOK, MAX_NOTIFICATION_MESSAGE_BYTES, MAX_NOTIFICATION_TITLE_BYTES,
    MAX_TOTAL_HOOKS, MatchStartEvent, ModMutation, ModProfilerStats, NotificationSeverity,
    SimModBridge, SpawnEvent, UnitFilter, normalize_game_mode_id, seed_game_mode_state,
};
#[cfg(feature = "luau")]
pub use sandbox::{
    DEFAULT_INSTRUCTION_LIMIT, DEFAULT_MAX_MEMORY_BYTES, LuauRuntimeConfig, STRIPPED_GLOBALS,
    STRIPPED_STDLIB_MEMBERS,
};
pub use schema::{
    AbilityDraft, AntiNukeSpecDraft, BakedTurretInput, ColorDraft, GameModeDraft, GameModeProto,
    LaserDefenseDraft, ModManifest, ModValidationReport, NukeSpecDraft, PrototypeDrafts,
    TurretDraft, UnitDraft, UnitVisualDraft, WeaponDraft, WeaponVisualDraft, bake_unit_with_units,
    f64_to_fixed, qualify_code_name, seconds_to_ticks,
};
pub use semver::{SemVer, VersionReq};
pub use typedefs::{generate_luau_typedefs, write_luau_typedefs};

use rw_types::{BakedRegistry, ModManifestMeta};

/// Validates a mod manifest identifier against the strict slug grammar
/// `^[a-z0-9][a-z0-9_-]{0,63}$`.
///
/// Rejects path separators (`/`, `\`), traversal (`..`), uppercase ASCII, whitespace,
/// control characters, non-ASCII characters, leading `-`/`_`, and IDs longer than 64 bytes.
///
/// # Errors
/// Returns [`ModError::EmptyField`] if blank, or [`ModError::InvalidValue`] if the identifier
/// violates `^[a-z0-9][a-z0-9_-]{0,63}$`.
pub fn validate_mod_id(id: &str) -> Result<(), ModError> {
    if id.trim().is_empty() {
        return Err(ModError::EmptyField { field: "id" });
    }
    let bytes = id.as_bytes();
    let valid_len = !bytes.is_empty() && bytes.len() <= 64;
    let valid_first = bytes
        .first()
        .is_some_and(|b| b.is_ascii_lowercase() || b.is_ascii_digit());
    let valid_rest = bytes
        .iter()
        .skip(1)
        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || *b == b'_' || *b == b'-');
    if !(valid_len && valid_first && valid_rest) {
        return Err(ModError::InvalidValue {
            context: String::from("mod.toml field 'id'"),
            message: format!(
                "mod id {id:?} must match ^[a-z0-9][a-z0-9_-]{{0,63}}$ (lowercase ASCII letters/digits, optional '_' or '-', max 64 chars)"
            ),
        });
    }
    Ok(())
}

/// Validates `manifest.unit_defaults.speed_scale` unconditionally so invalid values
/// (`NaN`, `Inf`, `<= 0.0`) are rejected even on unitless/patch-only mods.
pub(crate) fn validate_manifest_unit_defaults(manifest: &ModManifest) -> Result<(), ModError> {
    if let Some(scale) = manifest.unit_defaults.and_then(|d| d.speed_scale)
        && (!scale.is_finite() || scale <= 0.0)
    {
        return Err(ModError::InvalidValue {
            context: format!("mod '{}' unit_defaults.speed_scale", manifest.id),
            message: format!("speed_scale must be finite and > 0.0, got {scale}"),
        });
    }
    Ok(())
}

/// Parses and validates a `mod.toml` string and derives its BLAKE3 [`ModManifestMeta`].
///
/// # Errors
/// Returns [`ModError`] if TOML syntax is invalid, required fields are blank, `id` fails
/// strict slug validation (`^[a-z0-9][a-z0-9_-]{0,63}$`), `version` is not valid [`SemVer`],
/// or `unit_defaults.speed_scale` is non-finite / non-positive.
pub fn parse_manifest_toml(toml_src: &str) -> Result<(ModManifest, ModManifestMeta), ModError> {
    let manifest: ModManifest = toml::from_str(toml_src)?;
    validate_mod_id(&manifest.id)?;
    if manifest.version.trim().is_empty() {
        return Err(ModError::EmptyField { field: "version" });
    }
    if SemVer::parse(&manifest.version).is_none() {
        return Err(ModError::InvalidVersion {
            mod_id: manifest.id.clone(),
            version: manifest.version.clone(),
        });
    }
    validate_manifest_unit_defaults(&manifest)?;
    let normalized = loader::normalize_crlf_bytes(toml_src.as_bytes());
    let content_hash = *blake3::hash(&normalized).as_bytes();
    let meta = ModManifestMeta {
        mod_id: manifest.id.clone(),
        version: manifest.version.clone(),
        content_hash,
    };
    Ok((manifest, meta))
}

/// Bakes a clean baseline [`BakedRegistry`] from the given mod metadata list.
///
/// # Errors
/// Returns [`ModError::Registry`] if registry baking fails.
pub fn bake_baseline_registry(mods: Vec<ModManifestMeta>) -> Result<BakedRegistry, ModError> {
    Ok(BakedRegistry::bake(
        mods,
        Vec::new(),
        Vec::new(),
        Vec::new(),
    )?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_valid_toml_manifest_and_bakes_registry() {
        let src = r#"
            id = "cyber-core"
            name = "Cyberpunk Core Units"
            version = "0.1.0"
            entry_luau = "scripts/init.luau"
        "#;
        let (manifest, meta) = parse_manifest_toml(src).unwrap();
        assert_eq!(manifest.id, "cyber-core");
        let reg = bake_baseline_registry(vec![meta]).unwrap();
        assert!(reg.verify_hash());
    }
}
