//! Typed error definitions for TOML loading, dependency resolution, Luau sandboxing,
//! prototype baking, and live hot-reload.

use std::path::PathBuf;

use rw_types::RegistryError;
use thiserror::Error;

/// Errors raised during mod discovery, TOML parsing, Luau execution, or registry baking.
#[derive(Debug, Error)]
pub enum ModError {
    /// TOML deserialization failure (manifest or standalone string).
    #[error("invalid TOML manifest: {0}")]
    InvalidToml(#[from] toml::de::Error),
    /// TOML deserialization failure tied to a specific file path.
    #[error("invalid TOML in '{}': {source}", path.display())]
    TomlFile {
        /// File path that failed to parse.
        path: PathBuf,
        /// Underlying TOML parser error.
        #[source]
        source: toml::de::Error,
    },
    /// Filesystem I/O failure.
    #[error("I/O error at '{}': {message}", path.display())]
    Io {
        /// File or directory path involved.
        path: PathBuf,
        /// Human-readable error message.
        message: String,
    },
    /// Manifest contained an empty required field.
    #[error("mod manifest field '{field}' must not be empty")]
    EmptyField {
        /// Offending field name.
        field: &'static str,
    },
    /// Two mod directories declared the same `id`.
    #[error("duplicate mod id '{id}'")]
    DuplicateModId {
        /// Conflicting mod identifier.
        id: String,
    },
    /// Two TOML prototype definitions declared the same `code_name`.
    #[error("duplicate {kind} code_name '{code_name}' in '{}'", path.display())]
    DuplicateCodeName {
        /// Prototype category (`"unit"`, `"weapon"`, `"ability"`, or `"game_mode"`).
        kind: &'static str,
        /// Conflicting qualified code name.
        code_name: String,
        /// TOML file where the duplicate definition appeared.
        path: PathBuf,
    },
    /// A mod declared a dependency on a mod ID that is not present.
    #[error("mod '{mod_id}' requires missing dependency '{dependency}'")]
    MissingDependency {
        /// Mod declaring the dependency.
        mod_id: String,
        /// Missing target mod ID.
        dependency: String,
    },
    /// A mod manifest declared an invalid semantic version.
    #[error("mod '{mod_id}' has invalid semver '{version}'")]
    InvalidVersion {
        /// Mod with the invalid version string.
        mod_id: String,
        /// Raw invalid version string.
        version: String,
    },
    /// A mod manifest declared an invalid dependency version constraint.
    #[error(
        "mod '{mod_id}' has invalid version requirement '{requirement}' for dependency '{dependency}'"
    )]
    InvalidVersionReq {
        /// Mod declaring the requirement.
        mod_id: String,
        /// Target dependency mod ID.
        dependency: String,
        /// Raw invalid constraint string.
        requirement: String,
    },
    /// A dependency is installed, but its version does not satisfy the requirement.
    #[error("mod '{mod_id}' requires '{dependency}' {required}, but found {found}")]
    VersionMismatch {
        /// Mod declaring the requirement.
        mod_id: String,
        /// Dependency mod ID.
        dependency: String,
        /// Required version constraint.
        required: String,
        /// Actual installed version.
        found: String,
    },
    /// Mod dependency graph contains a cycle.
    #[error("mod dependency cycle detected: {}", cycle.join(" -> "))]
    DependencyCycle {
        /// Deterministic cycle path (starting and ending on the repeated mod ID).
        cycle: Vec<String>,
    },
    /// Two enabled mods declared an explicit incompatibility conflict.
    #[error("mod '{mod_id}' conflicts with enabled mod '{conflicts_with}'")]
    ModConflict {
        /// Mod declaring the conflict.
        mod_id: String,
        /// Conflicting enabled mod ID.
        conflicts_with: String,
    },
    /// A TOML or Luau prototype field failed semantic validation.
    #[error("invalid value for {context}: {message}")]
    InvalidValue {
        /// Prototype/field location.
        context: String,
        /// Human-readable validation message.
        message: String,
    },
    /// A unit prototype referenced a weapon or ability code name that does not exist.
    #[error("unit '{unit}' references unknown {kind} '{target}'")]
    BrokenReference {
        /// Referencing unit code name.
        unit: String,
        /// Referenced prototype kind (`"weapon"` or `"ability"`).
        kind: &'static str,
        /// Missing target code name.
        target: String,
    },
    /// Number of prototypes exceeded dense `u16` ID space.
    #[error(
        "too many {kind} prototypes ({count}); maximum supported is {}",
        u16::MAX
    )]
    PrototypeOverflow {
        /// Prototype category name.
        kind: &'static str,
        /// Actual prototype count.
        count: usize,
    },
    /// A Luau script exceeded its per-invocation VM instruction budget.
    #[error("mod '{mod_id}' exceeded instruction limit ({limit} VM interrupts)")]
    InstructionLimitExceeded {
        /// Offending mod ID.
        mod_id: String,
        /// Configured instruction budget.
        limit: u64,
    },
    /// A Luau script exceeded its hard VM memory allocation cap.
    #[error("mod '{mod_id}' exceeded memory limit ({limit_bytes} bytes)")]
    MemoryLimitExceeded {
        /// Offending mod ID.
        mod_id: String,
        /// Configured memory limit in bytes.
        limit_bytes: usize,
    },
    /// General Luau compile or runtime error.
    #[error("Luau error in mod '{mod_id}': {message}")]
    ScriptError {
        /// Offending mod ID.
        mod_id: String,
        /// Exact Luau error text.
        message: String,
    },
    /// Registry baking or validation failure.
    #[error(transparent)]
    Registry(#[from] RegistryError),
}
