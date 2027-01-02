//! Declarative TOML mod manifest, prototype drafts, baked auxiliary prototypes,
//! and deterministic Q16.16 fixed-point conversion helpers.

use std::collections::BTreeMap;

use rw_types::registry::{ProjectileFlightProto, UnitDefaults};
use rw_types::{
    AbilityId, AbilityProto, AntiNukeSpecProto, CYBERPUNK_HUD, ChassisSilhouette, Fixed, FogMode,
    LaserDefenseProto, MoveDomain, NukeSpecProto, ProjectileKind, Rgba8, SIM_TICK_HZ,
    StrategicIcon, TrailStyle, TurretProto as BakedTurretProto, UnitProto, UnitTraitsProto,
    UnitTypeId, UnitVisualProto, Vec2Fx, WeaponId, WeaponProto, WeaponTraitsProto,
    WeaponVisualProto, WeaponVisualStyle,
};
use serde::{Deserialize, Serialize};

use crate::error::ModError;

// Nested records shared with the registry have permissive deserializers for
// old saves. Authored TOML still needs to reject unrecognized settings.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StrictRecord<T> {
    #[serde(flatten)]
    value: T,
}

fn optional_record<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    Ok(Option::<StrictRecord<T>>::deserialize(deserializer)?.map(|record| record.value))
}

fn record_list<'de, D, T>(deserializer: D) -> Result<Vec<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    Ok(Vec::<StrictRecord<T>>::deserialize(deserializer)?
        .into_iter()
        .map(|record| record.value)
        .collect())
}

/// Parsed `mod.toml` package manifest.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModManifest {
    /// Stable unique mod identifier (lowercase slug, e.g. `"core"`).
    pub id: String,
    /// Human-readable display title.
    pub name: String,
    /// Semantic version string (`MAJOR.MINOR.PATCH`).
    pub version: String,
    /// Optional human-readable mod description.
    #[serde(default)]
    pub description: Option<String>,
    /// Optional author attribution.
    #[serde(default)]
    pub author: Option<String>,
    /// Optional Luau runtime entrypoint script relative path (e.g. `"scripts/init.luau"`).
    #[serde(default)]
    pub entry_luau: Option<String>,
    /// Optional additional Luau runtime scripts executed in declaration order after `entry_luau`.
    #[serde(default)]
    pub runtime_scripts: Vec<String>,
    /// Mod dependencies mapping `dependency_mod_id -> semver requirement` (e.g. `"^0.1.0"`).
    #[serde(default)]
    pub dependencies: BTreeMap<String, String>,
    /// Optional list of incompatible mod IDs that cannot be loaded alongside this mod.
    #[serde(default)]
    pub conflicts: Vec<String>,
    /// Optional defaults for units owned by this mod.
    #[serde(default, deserialize_with = "optional_record")]
    pub unit_defaults: Option<UnitDefaults>,
}

/// Summary produced by headless/CLI mod validation.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ModValidationReport {
    /// Number of valid mod manifests discovered.
    pub mod_count: usize,
    /// Canonical BLAKE3 registry digest in lowercase hex.
    pub registry_hash_hex: String,
    /// Validation warnings or diagnostics.
    pub diagnostics: Vec<String>,
}

/// Intermediate baked turret mount representation produced by `rw-modding` before
/// flattening into [`rw_types::TurretProto`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BakedTurretInput {
    /// Stable turret mount name within the owning unit.
    pub name: String,
    /// Optional parent turret name for hierarchical multi-turrets.
    #[serde(default)]
    pub parent: Option<String>,
    /// Local mount offset from hull or parent turret center in world units (`Q16.16`).
    pub offset: Vec2Fx,
    /// Mounted weapon prototype ID.
    pub weapon: WeaponId,
    /// Half-angle firing arc in binary-angle units (`32_768` = full 360°).
    pub arc_half_angle: u16,
    /// Rest angle relative to hull heading in degrees (`0` = straight forward).
    #[serde(default)]
    pub idle_angle_deg: i16,
    /// Turret rotation rate in binary-angle units per `60 Hz` tick.
    pub turn_rate_per_tick: u16,
    /// Charge/warmup ticks before firing.
    #[serde(default)]
    pub warmup_ticks: Option<u16>,
    /// Visual barrel recoil kickback distance (`Q16.16`).
    pub recoil_distance: Fixed,
    /// Optional relative path to a custom mod PNG turret sprite.
    #[serde(default)]
    pub turret_sprite: Option<String>,
    /// Total firing arc in degrees, independent of the traverse limit.
    #[serde(default)]
    pub firing_arc_deg: Option<f32>,
    /// Zero-based index of the turret sharing this reload.
    #[serde(default)]
    pub link_reload_with: Option<usize>,
    /// Zero-based index of the turret controlling firing delay.
    #[serde(default)]
    pub link_delay_master: Option<usize>,
    /// Warmup decay rate as a percentage (`100` = `1.0/tick`, `400` = `4.0/tick`, max `10_000`).
    #[serde(default)]
    pub warmup_calldown_pct: Option<u16>,
    /// Retain accumulated warmup after firing.
    #[serde(default)]
    pub warmup_no_reset: Option<bool>,
    /// Forward mount offset in tiles.
    #[serde(default)]
    pub offset_fwd_tiles: Option<f32>,
    /// Lateral mount offset in tiles.
    #[serde(default)]
    pub offset_lat_tiles: Option<f32>,
    /// Apply the deployed range bonus to this mount.
    #[serde(default)]
    pub applies_deployed_range_bonus: Option<bool>,
    /// Optional per-mount inclusive maximum firing range in pixels (`G04`).
    #[serde(default)]
    pub limiting_range_px: Option<f32>,
    /// Optional per-mount inclusive minimum firing range in pixels (`G04`).
    #[serde(default)]
    pub limiting_min_range_px: Option<f32>,
    /// Whether this mount can target surface units not currently touching water (`G07`).
    #[serde(default)]
    pub can_attack_not_touching_water: Option<bool>,
    /// Whether this mount fires projectiles (`false` = nonshooting parent/pivot).
    #[serde(default)]
    pub can_shoot: Option<bool>,
    /// Whether this mount copies its parent's angle and alignment.
    #[serde(default)]
    pub slave: Option<bool>,
    /// Angular acceleration in degrees per tick squared.
    #[serde(default)]
    pub turn_accel_deg: Option<f32>,
    /// Angular deceleration in degrees per tick squared.
    #[serde(default)]
    pub turn_decel_deg: Option<f32>,
    /// Authored barrel recoil offset in pixels.
    #[serde(default)]
    pub recoil_offset_px: Option<f32>,
    /// Outward recoil phase duration in ticks.
    #[serde(default)]
    pub recoil_out_ticks: Option<f32>,
    /// Return recoil phase duration in ticks.
    #[serde(default)]
    pub recoil_return_ticks: Option<f32>,
    /// Lateral muzzle offset in pixels.
    #[serde(default)]
    pub barrel_x_px: Option<f32>,
    /// Forward muzzle barrel length in pixels (`G28`/`G32`/`G36`/`G38`/`G40`/`G41`).
    #[serde(default)]
    pub barrel_y_px: Option<f32>,
    /// Alternating odd-shot lateral muzzle offset in pixels.
    #[serde(default)]
    pub barrel_odd_dx_px: Option<f32>,
    /// Vertical muzzle height offset in pixels.
    #[serde(default)]
    pub barrel_height_px: Option<f32>,
    /// Y-axis foreshortening scale for mount transform.
    #[serde(default)]
    pub y_axis_scaling: Option<f32>,
    /// Maximum reload-delay reduction from retained warmup (`G24`).
    #[serde(default)]
    pub warmup_shoot_delay_transfer: Option<f32>,
    /// Continuous warmup decay rate per update (`G24`).
    #[serde(default)]
    pub warmup_calldown_rate: Option<f32>,
    /// Exact per-mount reload delay in binary32 ticks (`G34`).
    #[serde(default)]
    pub reload_delay_ticks_f32: Option<f32>,
    /// Exact per-mount deployed reload delay in binary32 ticks (`G55`).
    #[serde(default)]
    pub deployed_delay_ticks_f32: Option<f32>,
    /// Per-mount aim spread multiplier (`G25`).
    #[serde(default)]
    pub aim_offset_spread: Option<f32>,
    /// Whether this mount is the designated primary nano/work tool turret.
    #[serde(default)]
    pub is_main_nano_turret: Option<bool>,
    /// Optional weapon swapped onto this mount while submerged.
    #[serde(default)]
    pub submerged_weapon: Option<WeaponId>,
}

/// Absolute simulation ticks, independent of runtime initialization or reload.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct CreditSchedule {
    /// Tick of the first credit grant.
    pub first_tick: u32,
    /// Period in simulation ticks.
    pub interval: std::num::NonZeroU32,
    /// Nonnegative credits per active player or shared team treasury.
    pub credits: i32,
}

impl CreditSchedule {
    #[cfg(feature = "luau")]
    pub(crate) fn due(self, tick: u64) -> bool {
        tick.checked_sub(u64::from(self.first_tick))
            .is_some_and(|elapsed| elapsed.is_multiple_of(u64::from(self.interval.get())))
    }
}

/// Optional periodic grants baked from the mode's catalog rules.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct ModeSchedule {
    /// First dividend is one full period into the match.
    pub dividend: Option<CreditSchedule>,
    /// Escalation starts on the configured sudden death tick.
    pub escalation: Option<CreditSchedule>,
}

impl ModeSchedule {
    fn bake(draft: &GameModeDraft) -> Result<Self, ModError> {
        let rules = &draft.extra_rules;
        let error = |key: &str, expected: &str| ModError::InvalidValue {
            context: format!("game_mode '{}'.extra_rules.{key}", draft.code_name),
            message: format!("expected {expected}"),
        };
        let schedule = |period: &str, amount: &str, start: Option<&str>| {
            if !rules.contains_key(period)
                && !rules.contains_key(amount)
                && !start.is_some_and(|key| rules.contains_key(key))
            {
                return Ok(None);
            }
            let interval = rules
                .get(period)
                .and_then(|s| s.parse::<std::num::NonZeroU32>().ok())
                .ok_or_else(|| error(period, "a positive tick interval"))?;
            let credits = rules
                .get(amount)
                .and_then(|s| s.parse::<i32>().ok())
                .filter(|v| *v >= 0)
                .ok_or_else(|| error(amount, "nonnegative whole credits"))?;
            let first_tick = if let Some(key) = start {
                rules
                    .get(key)
                    .and_then(|s| s.parse::<u32>().ok())
                    .ok_or_else(|| error(key, "a nonnegative tick"))?
            } else {
                interval.get()
            };
            Ok::<_, ModError>(Some(CreditSchedule {
                first_tick,
                interval,
                credits,
            }))
        };
        Ok(Self {
            dividend: schedule("dividend_interval_ticks", "dividend_credits", None)?,
            escalation: schedule(
                "escalation_interval_ticks",
                "escalation_credit_bonus",
                Some("sudden_death_tick"),
            )?,
        })
    }
}

/// Baked immutable game-mode rule preset parsed from `data/game_modes/*.toml`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct GameModeProto {
    /// Validated periodic payments from the extra rules.
    #[serde(default)]
    pub schedule: ModeSchedule,
    /// Namespaced unique code name (e.g. `"core:standard_skirmish"`).
    pub code_name: String,
    /// Human-readable mode title.
    pub display_name: String,
    /// Human-readable summary shown in lobby UI.
    pub description: String,
    /// Starting credits per player.
    pub starting_credits: i32,
    /// Income multiplier percentage (`100` = `1.0x`, `150` = `1.5x`).
    pub income_multiplier_pct: u16,
    /// Whether fog-of-war is enabled by default.
    pub fog_of_war: bool,
    /// Optional explicit 3-way fog mode (`None`, `Regular`, `Los`).
    #[serde(default)]
    pub fog_mode: Option<FogMode>,
    /// Whether strategic nuclear weapons are enabled.
    pub nukes_enabled: bool,
    /// Maximum supported player count (`2..=10`).
    pub max_players: u8,
    /// Maximum tech tier unlocked (`1..=4`).
    pub tech_level_cap: u8,
    /// Victory condition identifier (`"annihilation"`, `"assassination"`, `"king_of_the_hill"`, etc.).
    pub win_condition: String,
    /// Deterministic extra mode-specific key/value parameters.
    pub extra_rules: BTreeMap<String, String>,
    /// Enable sandbox rules.
    #[serde(default)]
    pub is_sandbox: Option<bool>,
    /// Permit nuclear weapons and death explosions.
    #[serde(default)]
    pub allow_nukes: Option<bool>,
    /// Enable experimental unit rules.
    #[serde(default)]
    pub experimental_wars: Option<bool>,
    /// Keep a match without completed headquarters alive until the first one exists.
    #[serde(default)]
    pub allow_no_hq_start: bool,
}

impl GameModeProto {
    /// Keep community identifiers qualified even when their local name matches core.
    #[must_use]
    pub fn id(&self) -> &str {
        self.code_name
            .strip_prefix("core:")
            .unwrap_or(&self.code_name)
    }

    /// Resolve an exact identifier first. A bare name may abbreviate a unique custom mode.
    #[must_use]
    pub fn find<'a>(modes: &'a [Self], id: &str) -> Option<&'a Self> {
        modes
            .iter()
            .find(|m| m.code_name == id || m.id() == id)
            .or_else(|| {
                if id.contains(':') {
                    return None;
                }
                let mut matches = modes
                    .iter()
                    .filter(|m| m.code_name.rsplit(':').next() == Some(id));
                let first = matches.next()?;
                matches.next().is_none().then_some(first)
            })
    }

    /// Freeze rule defaults before transmitting a match or recording its commands.
    #[must_use]
    pub fn rules(&self) -> rw_types::ModeRules {
        let defaults = rw_types::ModeRules::default();
        let is_survival = self
            .extra_rules
            .get("is_survival")
            .is_some_and(|v| v.trim().eq_ignore_ascii_case("true") || v.trim() == "1");
        let survival_classic_waves = self
            .extra_rules
            .get("survival_classic_waves")
            .is_some_and(|v| v.trim().eq_ignore_ascii_case("true") || v.trim() == "1");
        let survival_difficulty = self
            .extra_rules
            .get("survival_difficulty")
            .and_then(|v| v.trim().parse::<i8>().ok())
            .unwrap_or(defaults.survival_difficulty);
        rw_types::ModeRules {
            allow_no_hq_start: self.allow_no_hq_start,
            is_sandbox: self.is_sandbox.unwrap_or(defaults.is_sandbox),
            allow_nukes: self.allow_nukes.unwrap_or(defaults.allow_nukes),
            experimental_wars: self.experimental_wars.unwrap_or(defaults.experimental_wars),
            tech_level_cap: self.tech_level_cap.clamp(1, 4),
            is_survival,
            survival_classic_waves,
            survival_difficulty,
            ..defaults
        }
    }

    /// Declarative normal survival wave roster override from `extra_rules`, if configured.
    #[must_use]
    pub fn survival_normal_roster(&self) -> Option<&str> {
        self.extra_rules
            .get("survival_normal_roster")
            .map(String::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
    }

    /// Declarative boss survival wave roster override from `extra_rules`, if configured.
    #[must_use]
    pub fn survival_boss_roster(&self) -> Option<&str> {
        self.extra_rules
            .get("survival_boss_roster")
            .map(String::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
    }

    /// Resolves the effective 3-way [`FogMode`] for this game mode preset.
    #[must_use]
    pub const fn effective_fog_mode(&self) -> FogMode {
        match self.fog_mode {
            Some(mode) => mode,
            None => {
                if self.fog_of_war {
                    FogMode::Los
                } else {
                    FogMode::None
                }
            }
        }
    }
}

/// Flexible color representation accepted in TOML and Luau drafts.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ColorDraft {
    /// Hex string (`"#RRGGBB"` or `"#RRGGBBAA"`).
    Hex(String),
    /// RGB array `[r, g, b]` with implicit opaque alpha.
    Rgb([u8; 3]),
    /// RGBA array `[r, g, b, a]`.
    Rgba([u8; 4]),
    /// Packed `0xRRGGBBAA` integer.
    Packed(u32),
}

/// Human-readable declarative unit visual definition.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct UnitVisualDraft {
    /// Silhouette name (e.g. `"TrackedHull"`, `"tracked_hull"`, `"walker_mech"`).
    pub silhouette: Option<String>,
    /// Primary gunmetal armor tone.
    pub primary_gunmetal: Option<ColorDraft>,
    /// Secondary plate tone.
    pub secondary_plate: Option<ColorDraft>,
    /// Neon accent color.
    pub neon_accent: Option<ColorDraft>,
    /// Emissive intensity multiplier (`1.0` default).
    pub emissive_intensity: Option<f64>,
    /// Trail style name (e.g. `"SlagSpark"`, `"contrail_cyan"`).
    pub trail_style: Option<String>,
    /// Strategic zoom icon name (e.g. `"Tank"`, `"air_fighter"`).
    pub strategic_icon: Option<String>,
    /// Draw scale multiplier (`1.0` default).
    pub scale: Option<f64>,
    /// Optional relative path to a custom mod PNG hull sprite (e.g. `"assets/rail_striker.png"`).
    pub sprite: Option<String>,
}

/// Declarative point-defense laser shield configuration inside a [`UnitDraft`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LaserDefenseDraft {
    /// Interception radius in world tiles.
    pub radius: f64,
    /// Maximum capacitor energy pool.
    pub max_energy: u32,
    /// Default capacitor cost per deflected projectile.
    pub energy_per_shot: u32,
    /// Capacitor recharge rate in energy units per second.
    pub recharge_per_sec: f64,
    /// Whether depletion forces a full recharge lockout before firing again.
    pub needs_full_recharge: bool,
    /// Optional exact continuous capacitor capacity in micro-units (`1_000_000 = 1.0`).
    pub max_energy_micros: Option<i64>,
    /// Optional exact continuous energy consumed per shot in micro-units (`110_000 = 0.11`).
    pub energy_per_shot_micros: Option<i64>,
    /// Optional exact continuous capacitor recharge per `60 Hz` tick in micro-units (`400 = 0.0004/t`).
    pub recharge_per_tick_micros: Option<i64>,
    /// Optional local lateral mount offset in pixels rotated with the hull (`G52`).
    pub offset_x_px: Option<f32>,
    /// Optional local forward mount offset in pixels rotated with the hull (`G52`).
    pub offset_y_px: Option<f32>,
    /// Optional local barrel length in pixels along the hull heading (`G52`).
    pub barrel_px: Option<f32>,
}

/// Declarative nuclear warhead silo specification inside a [`UnitDraft`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct NukeSpecDraft {
    /// Credit cost per warhead.
    pub build_cost: i32,
    /// Explicit warhead build duration in `60 Hz` ticks.
    pub build_ticks: Option<u32>,
    /// Human-readable warhead build duration in seconds.
    pub build_seconds: Option<f64>,
    /// Maximum stored warheads.
    pub max_stored: u8,
    /// Core blast damage.
    pub core_damage: i32,
    /// Splash blast damage.
    pub splash_damage: i32,
    /// Splash blast radius in world tiles.
    pub splash_radius: f64,
    /// Missile flight speed in tiles per second.
    pub launch_speed: f64,
    /// Increase in tiles per second per simulation tick.
    #[serde(default)]
    pub acceleration: Option<f64>,
    /// Cruise speed limit in tiles per second.
    #[serde(default)]
    pub max_speed: Option<f64>,
    /// Altitude in tiles before horizontal travel starts.
    #[serde(default)]
    pub move_height: Option<f64>,
    /// Cruise altitude in tiles.
    #[serde(default)]
    pub apex: Option<f64>,
    /// Minimum launch distance from the silo in world tiles (`13.0 t` / `260 px`).
    #[serde(alias = "min_range_tiles")]
    pub min_range: Option<f64>,
}

impl NukeSpecDraft {
    /// Canonical stock nuclear silo specification defaults matching `mods/core/data/units/defenses.toml`.
    #[must_use]
    pub const fn stock_defaults() -> Self {
        Self {
            build_cost: 11_000,
            build_ticks: Some(3_333),
            build_seconds: None,
            max_stored: 4,
            core_damage: 5_400,
            splash_damage: 0,
            splash_radius: 12.5,
            launch_speed: 0.3,
            acceleration: Some(0.06),
            max_speed: Some(8.1),
            move_height: Some(4.0),
            apex: Some(5.5),
            min_range: Some(13.0),
        }
    }
}

/// Declarative anti-nuke interceptor specification inside a [`UnitDraft`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AntiNukeSpecDraft {
    /// Credit cost per interceptor missile.
    pub build_cost: i32,
    /// Explicit interceptor build duration in `60 Hz` ticks.
    pub build_ticks: Option<u32>,
    /// Human-readable interceptor build duration in seconds.
    pub build_seconds: Option<f64>,
    /// Maximum stored interceptors.
    pub max_stored: u8,
    /// Defense umbrella interception radius in world tiles.
    pub intercept_radius: f64,
    /// Interceptor flight speed in tiles per second.
    pub interceptor_speed: f64,
    /// Initial speed in tiles per second.
    #[serde(default)]
    pub launch_speed: Option<f64>,
    /// Increase in tiles per second per simulation tick.
    #[serde(default)]
    pub acceleration: Option<f64>,
    /// Altitude in tiles before horizontal travel starts.
    #[serde(default)]
    pub move_height: Option<f64>,
    /// Cruise altitude in tiles.
    #[serde(default)]
    pub apex: Option<f64>,
    /// Minimum target altitude in tiles for interception.
    #[serde(default)]
    pub min_height: Option<f64>,
    /// Maximum distance from launcher to nuke impact target in world tiles (`50 t`).
    #[serde(alias = "target_radius_tiles")]
    pub target_intercept_radius: Option<f64>,
}

impl AntiNukeSpecDraft {
    /// Canonical stock anti-nuke launcher defaults matching `mods/core/data/units/defenses.toml`.
    #[must_use]
    pub const fn stock_defaults() -> Self {
        Self {
            build_cost: 4_000,
            build_ticks: Some(1_429),
            build_seconds: None,
            max_stored: 12,
            intercept_radius: 110.0,
            interceptor_speed: 19.5,
            launch_speed: Some(0.6),
            acceleration: Some(0.15),
            move_height: Some(4.0),
            apex: Some(5.5),
            min_height: Some(2.5),
            target_intercept_radius: Some(50.0),
        }
    }
}

/// Human-readable declarative turret definition inside a unit draft.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TurretDraft {
    /// Turret identifier within the unit.
    pub name: String,
    /// Optional parent turret name.
    #[serde(default)]
    pub parent: Option<String>,
    /// Local X offset in world units.
    #[serde(default)]
    pub offset_x: f64,
    /// Local Y offset in world units.
    #[serde(default)]
    pub offset_y: f64,
    /// Weapon code name (short name in same mod or `"mod:weapon"`).
    /// May be omitted on non-shooting mounts (`can_shoot = false`).
    #[serde(default)]
    pub weapon: String,
    /// Total firing arc in degrees (`360.0` default).
    #[serde(default = "default_turret_arc_deg")]
    pub arc_degrees: f64,
    /// Rest angle relative to hull heading in degrees (`0` = straight forward).
    #[serde(default)]
    pub idle_angle_deg: i16,
    /// Turret rotation rate in degrees per second (`180.0` default).
    #[serde(default = "default_turret_turn_deg_s")]
    pub turn_rate_deg_per_sec: f64,
    /// Optional warmup duration in seconds.
    #[serde(default)]
    pub warmup_seconds: Option<f64>,
    /// Optional explicit warmup duration in `60 Hz` ticks.
    #[serde(default)]
    pub warmup_ticks: Option<u16>,
    /// Visual barrel recoil kickback distance.
    #[serde(default = "default_recoil_distance")]
    pub recoil_distance: f64,
    /// Optional relative path to a custom mod PNG turret sprite.
    #[serde(default)]
    pub turret_sprite: Option<String>,
    /// Total firing arc in degrees, independent of the traverse limit.
    #[serde(default)]
    pub firing_arc_deg: Option<f32>,
    /// Zero-based index of the turret sharing this reload.
    #[serde(default)]
    pub link_reload_with: Option<usize>,
    /// Zero-based index of the turret controlling firing delay.
    #[serde(default)]
    pub link_delay_master: Option<usize>,
    /// Warmup decay rate as a percentage (`100` = `1.0/tick`, `400` = `4.0/tick`, max `10_000`).
    #[serde(default)]
    pub warmup_calldown_pct: Option<u16>,
    /// Retain accumulated warmup after firing.
    #[serde(default)]
    pub warmup_no_reset: Option<bool>,
    /// Forward mount offset in tiles.
    #[serde(default)]
    pub offset_fwd_tiles: Option<f32>,
    /// Lateral mount offset in tiles.
    #[serde(default)]
    pub offset_lat_tiles: Option<f32>,
    /// Apply the deployed range bonus to this mount.
    #[serde(default)]
    pub applies_deployed_range_bonus: Option<bool>,
    /// Optional per-mount inclusive maximum firing range in pixels (`G04`).
    #[serde(default)]
    pub limiting_range_px: Option<f32>,
    /// Optional per-mount inclusive minimum firing range in pixels (`G04`).
    #[serde(default)]
    pub limiting_min_range_px: Option<f32>,
    /// Whether this mount can target surface units not currently touching water (`G07`).
    #[serde(default)]
    pub can_attack_not_touching_water: Option<bool>,
    /// Whether this mount fires projectiles (`false` = nonshooting parent/pivot).
    #[serde(default)]
    pub can_shoot: Option<bool>,
    /// Whether this mount copies its parent's angle and alignment.
    #[serde(default)]
    pub slave: Option<bool>,
    /// Angular acceleration in degrees per tick squared.
    #[serde(default)]
    pub turn_accel_deg: Option<f32>,
    /// Angular deceleration in degrees per tick squared.
    #[serde(default)]
    pub turn_decel_deg: Option<f32>,
    /// Authored barrel recoil offset in pixels.
    #[serde(default)]
    pub recoil_offset_px: Option<f32>,
    /// Outward recoil phase duration in ticks.
    #[serde(default)]
    pub recoil_out_ticks: Option<f32>,
    /// Return recoil phase duration in ticks.
    #[serde(default)]
    pub recoil_return_ticks: Option<f32>,
    /// Lateral muzzle offset in pixels.
    #[serde(default)]
    pub barrel_x_px: Option<f32>,
    /// Forward muzzle barrel length in pixels (`G28`/`G32`/`G36`/`G38`/`G40`/`G41`).
    #[serde(default)]
    pub barrel_y_px: Option<f32>,
    /// Alternating odd-shot lateral muzzle offset in pixels.
    #[serde(default)]
    pub barrel_odd_dx_px: Option<f32>,
    /// Vertical muzzle height offset in pixels.
    #[serde(default)]
    pub barrel_height_px: Option<f32>,
    /// Y-axis foreshortening scale for mount transform.
    #[serde(default)]
    pub y_axis_scaling: Option<f32>,
    /// Maximum reload-delay reduction from retained warmup (`G24`).
    #[serde(default)]
    pub warmup_shoot_delay_transfer: Option<f32>,
    /// Continuous warmup decay rate per update (`G24`).
    #[serde(default)]
    pub warmup_calldown_rate: Option<f32>,
    /// Optional per-mount reload cooldown in `60 Hz` ticks.
    #[serde(default)]
    pub reload_ticks: Option<u32>,
    /// Optional per-mount reload cooldown in seconds.
    #[serde(default)]
    pub reload_seconds: Option<f64>,
    /// Exact per-mount reload delay in binary32 ticks (`G34`).
    #[serde(default)]
    pub reload_delay_ticks_f32: Option<f32>,
    /// Exact per-mount deployed reload delay in binary32 ticks (`G55`).
    #[serde(default)]
    pub deployed_delay_ticks_f32: Option<f32>,
    /// Per-mount aim spread multiplier (`G25`).
    #[serde(default)]
    pub aim_offset_spread: Option<f32>,
    /// Whether this mount is the designated primary nano/work tool turret.
    #[serde(default)]
    pub is_main_nano_turret: Option<bool>,
    /// Optional weapon code name swapped onto this mount while submerged.
    #[serde(default)]
    pub submerged_weapon: Option<String>,
}

pub(crate) const fn default_recoil_distance() -> f64 {
    0.2
}

const fn default_turret_arc_deg() -> f64 {
    360.0
}

const fn default_turret_turn_deg_s() -> f64 {
    180.0
}

/// Human-readable declarative unit prototype loaded from `data/units/*.toml`
/// and patchable via `data/patches.luau`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[allow(clippy::struct_excessive_bools)]
#[serde(deny_unknown_fields)]
pub struct UnitDraft {
    /// Additional construction or interaction model.
    #[serde(default)]
    pub behavior: Option<String>,
    /// Health removed from a deposit per tick in thousandths of an HP.
    #[serde(default)]
    pub extraction_milli_hp_per_tick: Option<u32>,
    /// Upgrade work per tick in single precision.
    #[serde(default)]
    pub upgrade_rate: Option<f32>,
    /// Code name (auto-namespaced as `"<mod_id>:<code_name>"` if unqualified).
    pub code_name: String,
    /// Owning mod ID (populated by loader for short-name reference resolution).
    #[serde(default)]
    pub source_mod: String,
    /// Human-readable display title (defaults to `code_name` if omitted).
    #[serde(default)]
    pub display_name: Option<String>,
    /// Locomotion domain (`"land"`, `"naval"`, `"hover"`, `"amphibious"`, `"air"`).
    #[serde(default = "default_move_domain")]
    pub move_domain: String,
    /// Maximum hit points (accepts `hp` or `max_hp` in TOML/Luau).
    #[serde(alias = "hp")]
    pub max_hp: i32,
    /// Maximum shield points (`0` default; accepts `shield` or `max_shield`).
    #[serde(default, alias = "shield")]
    pub max_shield: i32,
    /// Credit build cost (accepts `cost` or `cost_credits`).
    #[serde(default, alias = "cost")]
    pub cost_credits: i32,
    /// Explicit build time in `60 Hz` ticks.
    #[serde(default)]
    pub build_time_ticks: Option<u32>,
    /// Human-readable build time in seconds (converted to `60 Hz` ticks).
    #[serde(default)]
    pub build_time_seconds: Option<f64>,
    /// Movement speed in world units per second (accepts `speed` or `move_speed`).
    #[serde(default = "default_move_speed", alias = "speed")]
    pub move_speed: f64,
    /// Explicit turn rate in binary-angle units per tick (`u16`).
    #[serde(default)]
    pub turn_rate_per_tick: Option<u16>,
    /// Human-readable turn rate in degrees per second.
    #[serde(default)]
    pub turn_rate_deg_per_sec: Option<f64>,
    /// Collision radius in world units.
    #[serde(default = "default_radius")]
    pub radius: f64,
    /// Vision / fog-of-war radius in world units.
    #[serde(default = "default_sight_range")]
    pub sight_range: f64,
    /// Mounted weapon code names.
    #[serde(default)]
    pub weapons: Vec<String>,
    /// Activated ability code names.
    #[serde(default)]
    pub abilities: Vec<String>,
    /// Optional hierarchical multi-turret mounts.
    #[serde(default)]
    pub turrets: Vec<TurretDraft>,
    /// Cyberpunk visual configuration.
    #[serde(default)]
    pub visual: UnitVisualDraft,
    /// Optional top-level custom hull PNG sprite path (alias for `visual.sprite`).
    #[serde(default)]
    pub sprite: Option<String>,
    /// Declarative RTS role tag (`"combat"`, `"builder"`, `"factory"`, `"extractor"`, `"fabricator"`,
    /// `"turret"`, `"laser_defense"`, `"transport"`, `"command_center"`, `"nuke_silo"`, `"anti_nuke"`,
    /// `"radar"`, `"repair_bay"`).
    #[serde(default)]
    pub role: Option<String>,
    /// Whether this unit is an immobile structure placed on the map tile grid.
    #[serde(default)]
    pub is_structure: Option<bool>,
    /// Whether structure placement requires a `ResourcePool` node.
    #[serde(default)]
    pub requires_resource_node: Option<bool>,
    /// Solid width and height in grid cells, independent of collision radius.
    /// On a mobile unit the footprint applies only while deployed.
    #[serde(default)]
    pub footprint_tiles: Option<[u8; 2]>,
    /// Grid anchor within the occupied cells, measured from the top left.
    #[serde(default)]
    pub footprint_anchor: Option<[u8; 2]>,
    /// Unit position relative to the anchor's top left in half tiles.
    #[serde(default)]
    pub origin_half_tiles: Option<[u8; 2]>,
    /// Extra construction clearance in cells on the left, top, right and bottom.
    #[serde(default)]
    pub construction_padding: Option<[u8; 4]>,
    /// Passive credit income per second.
    #[serde(default)]
    pub income_per_sec: Option<i32>,
    /// Cumulative total build cost (used for direct T2 builds, sell refunds, reclaim, and wrecks).
    #[serde(default)]
    pub cumulative_cost: Option<i32>,
    /// Completed unit valuation for reclaim, editor and scoring. Defaults to cumulative cost.
    #[serde(default)]
    pub declared_price: Option<i32>,
    /// Structure code names this builder can construct.
    #[serde(default)]
    pub can_build: Option<Vec<String>>,
    /// Unit code names this factory/producer can manufacture.
    #[serde(default)]
    pub can_produce: Option<Vec<String>>,
    /// Structure code names this structure can upgrade into.
    #[serde(default)]
    pub upgrade_to: Vec<String>,
    /// Optional base structure code name this branch can revert into.
    #[serde(default)]
    pub revert_to: Option<String>,
    /// Credit refund percentage granted on revert (`0..=100`).
    #[serde(default)]
    pub revert_refund_pct: Option<u16>,
    /// Construction speed power (`1` = standard builder).
    #[serde(default)]
    pub build_power: Option<u16>,
    /// Optional fractional construction-assist scaling percentage (`1..=10_000`, default `100`).
    #[serde(default)]
    pub build_power_pct: Option<u16>,
    /// Build / repair / reclaim range in world tiles.
    #[serde(default)]
    pub build_range: Option<f64>,
    /// Whether this unit can reclaim wreckage and friendly structures.
    #[serde(default)]
    pub can_reclaim: Option<bool>,
    /// Whether this builder can construct nuclear silos.
    #[serde(default)]
    pub can_build_nuke: Option<bool>,
    /// Active repair rate in HP per second.
    #[serde(default)]
    pub repair_per_sec: Option<f64>,
    /// Passive self-regeneration rate in HP per second.
    #[serde(default)]
    pub self_repair_per_sec: Option<f64>,
    /// Passive energy shield regeneration rate in shield points per second.
    #[serde(default)]
    pub shield_regen_per_sec: Option<f64>,
    /// Shield regeneration delay in `60 Hz` ticks after taking damage.
    #[serde(default)]
    pub shield_regen_delay_ticks: Option<u32>,
    /// Shield regeneration delay in seconds after taking damage.
    #[serde(default)]
    pub shield_regen_delay_seconds: Option<f64>,
    /// Maximum internal weapon energy / ammo pool (`0` = unlimited).
    #[serde(default)]
    pub max_energy: Option<f64>,
    /// Internal energy regeneration rate per second.
    #[serde(default, alias = "energy_regen_per_sec")]
    pub energy_regen: Option<f64>,
    /// If `true`, depleting energy requires recharging to full before firing again.
    #[serde(default, alias = "energy_needs_full_recharge")]
    pub needs_full_recharge: Option<bool>,
    /// Producer build-speed multiplier (`1.0` = normal, `2.0` = Carrier 2x).
    #[serde(default)]
    pub production_speed_mult: Option<f64>,
    /// If `true`, produced units embark directly into this unit's transport bay.
    #[serde(default)]
    pub embark_on_produce: Option<bool>,
    /// Whether this unit can climb `MegastructureCliff` tiles (`elevation <= 4`).
    #[serde(default)]
    pub over_cliff: Option<bool>,
    /// Whether this unit can toggle underwater submergence.
    #[serde(default)]
    pub can_submerge: Option<bool>,
    /// Whether this unit spawns submerged.
    #[serde(default)]
    pub starts_submerged: Option<bool>,
    /// If `true`, unit remains permanently submerged and cannot surface.
    #[serde(default)]
    pub submerged_only: Option<bool>,
    /// Optional speed override when traversing water.
    #[serde(default)]
    pub water_speed: Option<f64>,
    /// Optional speed override while submerged.
    #[serde(default)]
    pub submerged_speed: Option<f64>,
    /// Optional firing range override (tiles) while submerged.
    #[serde(default)]
    pub submerged_range: Option<f64>,
    /// Transport cargo bay slot capacity (`0` = not a transport).
    #[serde(default)]
    pub transport_capacity: Option<u8>,
    /// Cargo slot weight occupied when carried inside a transport.
    #[serde(default)]
    pub transport_slot_cost: Option<u8>,
    /// Movement domains allowed to board this transport.
    #[serde(default)]
    pub transport_allowed_domains: Vec<String>,
    /// Whether passengers die when the transport is destroyed.
    #[serde(default)]
    pub kill_passengers_on_death: Option<bool>,
    /// Passenger healing rate in HP per second.
    #[serde(default)]
    pub passenger_heal_per_sec: Option<f64>,
    /// Whether this unit is stealthed unless revealed by stealth detection.
    #[serde(default, alias = "is_stealth")]
    pub stealth: Option<bool>,
    /// Stealth-detection reveal radius in world tiles.
    #[serde(default)]
    pub detects_stealth_range: Option<f64>,
    /// Long-range radar scan radius in world tiles.
    #[serde(default)]
    pub radar_range: Option<f64>,
    /// Whether this unit can toggle deploy / undeploy mode.
    #[serde(default)]
    pub can_deploy: Option<bool>,
    /// Deploy transition duration in `60 Hz` ticks.
    #[serde(default)]
    pub deploy_ticks: Option<u32>,
    /// Deploy transition duration in seconds.
    #[serde(default)]
    pub deploy_seconds: Option<f64>,
    /// Undeploy transition duration in `60 Hz` ticks.
    #[serde(default)]
    pub undeploy_ticks: Option<u32>,
    /// Undeploy transition duration in seconds.
    #[serde(default)]
    pub undeploy_seconds: Option<f64>,
    /// Maximum energy shield granted once deployed.
    #[serde(default)]
    pub deployed_max_shield: Option<i32>,
    /// Weapon range bonus in tiles while deployed.
    #[serde(default)]
    pub deployed_range_bonus: Option<f64>,
    /// Weapon reload percentage while deployed (`75` = `25%` faster).
    #[serde(default)]
    pub deployed_reload_mult_pct: Option<u16>,
    /// Whether this unit triggers a nuclear explosion on death.
    #[serde(default)]
    pub nuke_on_death: Option<bool>,
    /// Whether this unit automatically repairs nearby allies within `build_range`.
    #[serde(default)]
    pub auto_repair_aura: Option<bool>,
    /// Number of modular upgrade slots (`6` for Modular Spider).
    #[serde(default)]
    pub max_module_slots: Option<u8>,
    /// Tech tier (`1..=4`).
    #[serde(default)]
    pub tech_tier: Option<u8>,
    /// Structure sell refund percentage (`0..=100`).
    #[serde(default)]
    pub sell_refund_pct: Option<u16>,
    /// Whether an air unit behaves as a fixed-wing aircraft.
    #[serde(default)]
    pub is_fixed_wing: Option<bool>,
    /// Whether an air unit has a VTOL/gunship rotor.
    #[serde(default)]
    pub has_rotor: Option<bool>,
    /// Whether an air unit uses carpet-bombing overflight attack passes.
    #[serde(default)]
    pub is_bomber_overflight: Option<bool>,
    /// Optional explicit speed scale multiplier (e.g. `3.0` for RW `px/frame`, `1.0` for `tiles/sec`).
    #[serde(default)]
    pub speed_scale: Option<f64>,
    /// Whether this unit is restricted to starter/sandbox modes rather than standard factory builds.
    #[serde(default)]
    pub starter_unit_only: Option<bool>,
    /// Optional point-defense laser shield configuration.
    #[serde(default)]
    pub laser_defense: Option<LaserDefenseDraft>,
    /// Optional nuclear warhead silo specification.
    #[serde(default)]
    pub nuke_spec: Option<NukeSpecDraft>,
    /// Optional anti-nuke interceptor specification.
    #[serde(default)]
    pub anti_nuke_spec: Option<AntiNukeSpecDraft>,
    /// Flat hull armor reduction applied before minimum damage floor (`0` on core units).
    #[serde(default)]
    pub armour: i32,
    /// Minimum hull damage preserved after flat armor reduction (`None` defaults to `1`).
    #[serde(default)]
    pub armour_min_damage_to_keep: Option<i32>,
    /// Whether this unit can place new structures (`None` infers from `!can_build.is_empty()`).
    #[serde(default)]
    pub can_build_structures: Option<bool>,
    /// Optional non-nuclear death explosion area damage (e.g. Fabricator T1/T2/T3: `350/450/850`).
    #[serde(default)]
    pub death_explosion_damage: Option<i32>,
    /// Optional non-nuclear death explosion splash radius in tiles (e.g. Fabricator `4.5 t`).
    #[serde(default, alias = "death_explosion_radius_tiles")]
    pub death_explosion_radius: Option<f64>,
    /// Whether the non-nuclear death explosion hits friendly units (`true` for RW Fabricators).
    #[serde(default)]
    pub death_explosion_friendly_fire: Option<bool>,
    /// Optional per-unit death-nuke damage override (e.g. Spider `4400`, Carrier `4000`, Lab `5400`).
    #[serde(default)]
    pub nuke_on_death_damage: Option<i32>,
    /// Optional per-unit death-nuke blast radius override in tiles (`10 t`, `6.5 t`, `12.5 t`).
    #[serde(default, alias = "nuke_on_death_radius_tiles")]
    pub nuke_on_death_radius: Option<f64>,
    /// If `true`, disables this unit's death-nuke when `MatchConfig::nukes_enabled == false`.
    #[serde(default)]
    pub nuke_on_death_disable_when_no_nuke: Option<bool>,
    /// Optional alternate energy regen rate per second while locked in full recharge.
    #[serde(default, alias = "energy_regen_when_recharging")]
    pub energy_regen_when_recharging_per_sec: Option<f64>,
    /// If `true`, negative energy decay destroys this unit cleanly when energy reaches `0`.
    #[serde(default)]
    pub energy_decay_kills_unit: Option<bool>,
    /// Optional shield regeneration rate per second while deployed.
    #[serde(default)]
    pub deployed_shield_regen_per_sec: Option<f64>,
    /// If `true`, this unit's point-defense laser dome operates only while deployed/landed.
    #[serde(default, alias = "requires_landed")]
    pub laser_defense_only_when_deployed: Option<bool>,
    /// If `false`, this flying unit cannot attack ground/surface units unless landed/deployed.
    #[serde(default)]
    pub can_attack_land_while_flying: Option<bool>,
    /// Marks editor/sandbox-only prototypes excluded from normal factory build lists.
    #[serde(default)]
    pub sandbox_only: Option<bool>,
    /// Optional single-hit damage cap applied to this unit (e.g. `2500` on Command Center).
    #[serde(default)]
    pub max_damage_per_hit: Option<i32>,
    /// If `true`, this flying unit automatically descends to ground altitude when idle or
    /// stationary-attacking over passable land (e.g. `flying_fortress`).
    #[serde(default)]
    pub land_on_ground: Option<bool>,
    /// Include this unit in the editor's unit list.
    #[serde(default)]
    pub show_in_editor: Option<bool>,
    /// Declared builder action-list level, independent of the AI and HUD tier.
    #[serde(default)]
    pub tech_level: Option<u8>,
    /// Credit value of the wreck, including an explicit zero.
    #[serde(default)]
    pub reclaim_price: Option<i32>,
    /// Extractor upgrade branch (standard, reinforced or overclocked).
    #[serde(default)]
    pub extractor_branch: Option<String>,
    /// Construction time in seconds when built directly.
    #[serde(default)]
    pub direct_build_time_seconds: Option<f32>,
    /// Flat credit refund on reversion.
    #[serde(default)]
    pub revert_refund: Option<i32>,
    /// Count this unit as a builder for victory conditions.
    #[serde(default)]
    pub is_builder_for_victory: Option<bool>,
    /// Allow forced nano construction.
    #[serde(default)]
    pub can_force_nano_build: Option<bool>,
    /// Create newly produced units in their deployed state.
    #[serde(default)]
    pub produces_deployed: Option<bool>,
    /// Movement acceleration in pixels per tick squared.
    #[serde(default)]
    pub move_acceleration: Option<f32>,
    /// Movement braking in pixels per tick squared.
    #[serde(default)]
    pub move_deceleration: Option<f32>,
    /// Desired height, negative for submerged units.
    #[serde(default)]
    pub target_height: Option<f32>,
    /// Horizontal steering controller. Defaults to standard velocity steering.
    #[serde(default)]
    pub steering_model: Option<String>,
    /// Contact mass in thousands, with a resolution of one mass unit.
    #[serde(default)]
    pub contact_mass: Option<f32>,
    /// Additional movement grace granted to units built by this producer.
    #[serde(default)]
    pub extra_exit_ticks: Option<u8>,
    /// Use the lift, hover drift and settling controller.
    #[serde(default)]
    pub vertical_flight: Option<bool>,
    /// Optional rendered height at physical cruise, in tiles.
    #[serde(default)]
    pub display_height: Option<f32>,
    /// Allow movement independently of hull heading.
    #[serde(default)]
    pub move_sliding_mode: Option<bool>,
    /// Diving and surfacing movement model.
    #[serde(default)]
    pub dive_model: Option<String>,
    /// Require takeoff before horizontal movement.
    #[serde(default)]
    pub requires_liftoff_before_move: Option<bool>,
    /// Start landed when spawned above ground.
    #[serde(default)]
    pub starts_landed_over_land: Option<bool>,
    /// Parent-specific weapon references keyed by module kind.
    #[serde(default)]
    pub module_weapons: BTreeMap<String, String>,
    /// Override factory production duration in ticks.
    #[serde(default)]
    pub production_time_ticks: Option<u32>,
    /// Upgrade reversion duration in ticks.
    #[serde(default)]
    pub revert_ticks: Option<u32>,
    /// Restrict forced nano construction to these unit types.
    #[serde(default)]
    pub force_nano_build_units: Option<Vec<String>>,
    /// Restrict deployed production to these unit types.
    #[serde(default)]
    pub produces_deployed_units: Option<Vec<String>>,
    /// Reclaim work multiplier in percent.
    #[serde(default)]
    pub reclaim_power_pct: Option<u32>,
    /// Ticks of warmup before the nano beam starts work.
    #[serde(default)]
    pub nano_warmup_ticks: Option<u16>,
    /// Require the hull to face the nano beam target.
    #[serde(default)]
    pub nano_requires_body_alignment: Option<bool>,
    /// Construction power after deploying.
    #[serde(default)]
    pub deployed_build_power: Option<u32>,
    /// Construction reach in tiles after deploying.
    #[serde(default)]
    pub deployed_build_range: Option<f64>,
    /// Repair rate after deploying.
    #[serde(default)]
    pub deployed_repair_per_sec: Option<f64>,
    /// Collision radius in tiles after deploying.
    #[serde(default)]
    pub deployed_radius: Option<f64>,
    /// Scale deployment by the production speed multiplier.
    #[serde(default)]
    pub deploy_uses_factory_speed: Option<bool>,
    /// Sight radius in tiles while under construction.
    #[serde(default)]
    pub sight_range_while_not_built: Option<f64>,
    /// Minimum ticks between point defense interceptions.
    #[serde(default)]
    pub laser_defense_cooldown_ticks: Option<u32>,
    /// Discrete ticks per point defense charge.
    #[serde(default)]
    pub laser_defense_recharge_ticks: Option<u32>,
    /// Require water for boarding and unloading.
    #[serde(default)]
    pub transport_requires_water: Option<bool>,
    /// Disallow unloading over water.
    #[serde(default)]
    pub transport_forbids_water_unload: Option<bool>,
    /// Embark newly produced units while submerged.
    #[serde(default)]
    pub embark_on_produce_when_submerged: Option<bool>,
    /// Begin a dive on spawn.
    #[serde(default)]
    pub auto_dives_on_spawn: Option<bool>,
    /// Hull turn rate over water, in degrees per second.
    #[serde(default)]
    pub water_turn_rate_deg_per_sec: Option<f64>,
    /// Hull turn rate underwater, in degrees per second.
    #[serde(default)]
    pub submerged_turn_rate_deg_per_sec: Option<f64>,
    /// Lateral traction per tick in Q8.
    #[serde(default)]
    pub lateral_drag_q8: Option<u8>,
    /// Minimum fixed-wing airspeed as a Q8 ratio.
    #[serde(default)]
    pub min_airspeed_ratio_q8: Option<u8>,
    /// Optional global unit-level maximum attack range in pixels (`G04`).
    #[serde(default)]
    pub max_attack_range_px: Option<f32>,
    /// Whether this unit uses melee center-to-center radius addition (`G08`).
    #[serde(default)]
    pub is_melee: Option<bool>,
    /// Whether projectile contact uses built-in building `max(6, 0.8 * radius)` (`G14`).
    #[serde(default)]
    pub builtin_building_contact: Option<bool>,
    /// Whether independent mounts acquire separate targets when incompatible with primary (`G56`).
    #[serde(default)]
    pub turret_multi_targeting: Option<bool>,
    /// Whether this unit aims by turning its hull (`isFixedFiring` parity).
    #[serde(default)]
    pub is_fixed_firing: Option<bool>,
    /// Whether weapon discharge advances the per-shot RNG stream before projectile creation.
    #[serde(default)]
    pub advance_rng_on_discharge: Option<bool>,
    /// Whether projectile creation advances the firing unit's per-shot RNG counter.
    #[serde(default)]
    pub advance_rng_on_projectile: Option<bool>,
    /// Whether this unit can target surface units not currently touching water (`G07`).
    #[serde(default)]
    pub can_attack_not_touching_water: Option<bool>,
    /// Optional expansion duration in ticks for non-nuclear death explosions (`G11`).
    #[serde(default)]
    pub death_explosion_expand_ticks: Option<u16>,
    /// Explicit UI click/selection target radius override in pixels (pre-scale).
    #[serde(default, alias = "ui_target_radius")]
    pub ui_target_radius_px: Option<f32>,
    /// Optional AI upgrade probability in `[0.0, 1.0]` (or `-1.0` for default).
    #[serde(default)]
    pub ai_upgrade_priority: Option<f32>,
    /// Additional pursuit distance for melee attackers in pixels (defaults to `250.0` on melee units).
    #[serde(default)]
    pub melee_engage_range_px: Option<f32>,
    /// Tags available for transport admission.
    #[serde(default)]
    pub cargo_tags: Vec<String>,
    /// Explicit surface or normal transport admission policy.
    #[serde(default)]
    pub cargo_policy: Option<rw_types::CargoPolicyProto>,
    /// Alternate transport admission policy while submerged.
    #[serde(default)]
    pub submerged_cargo_policy: Option<rw_types::CargoPolicyProto>,
}

fn default_move_domain() -> String {
    String::from("land")
}

const fn default_move_speed() -> f64 {
    3.0
}

const fn default_radius() -> f64 {
    0.75
}

const fn default_sight_range() -> f64 {
    14.0
}

/// Human-readable declarative weapon visual definition.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct WeaponVisualDraft {
    /// Ordnance visual style (e.g. `"RailgunSlug"`, `"plasma_bolt"`, `"laser_beam"`).
    pub style: Option<String>,
    /// Outer neon glow tint.
    pub neon_glow: Option<ColorDraft>,
    /// Inner core luminance tint.
    pub core_color: Option<ColorDraft>,
    /// Muzzle flash bloom tint.
    pub muzzle_flash: Option<ColorDraft>,
    /// Impact shockwave ring tint.
    pub impact_ring: Option<ColorDraft>,
    /// Visual trail width in world units.
    pub trail_width: Option<f64>,
    /// Emissive HDR intensity multiplier.
    pub emissive_intensity: Option<f64>,
    /// Optional relative path to a custom weapon firing SFX asset.
    pub sfx: Option<String>,
}

/// Human-readable declarative weapon prototype loaded from `data/weapons/*.toml`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[allow(clippy::struct_excessive_bools)]
#[serde(deny_unknown_fields)]
pub struct WeaponDraft {
    /// Base mechanics, one of standard, melee, lightning, torpedo.
    #[serde(default)]
    pub weapon_class: Option<String>,
    /// Physical battery and aim model.
    #[serde(default)]
    pub battery: Option<String>,
    /// Forward distance from a pivot to the muzzle in pixels.
    #[serde(default)]
    pub barrel_px: Option<u16>,
    /// Forward position of the first pivot row in pixels.
    #[serde(default)]
    pub pivot_px: Option<i16>,
    /// Forward position of the rear pivot row in pixels.
    #[serde(default)]
    pub rear_pivot_px: Option<i16>,
    /// Lateral distance from the centerline in pixels.
    #[serde(default)]
    pub lateral_px: Option<u16>,
    /// Number of leading broadside mounts with reversed lateral offsets.
    #[serde(default)]
    pub mirrored_mounts: Option<u8>,
    /// Aim acceleration in tenths of a degree per tick squared.
    #[serde(default)]
    pub aim_accel_tenths: Option<u16>,
    /// Code name (auto-namespaced as `"<mod_id>:<code_name>"` if unqualified).
    pub code_name: String,
    /// Owning mod ID.
    #[serde(default)]
    pub source_mod: String,
    /// Projectile class (`"ballistic"`, `"homing"`, `"beam"`, `"instant_hit"`, `"nuke"`, `"anti_nuke"`).
    #[serde(default = "default_weapon_kind")]
    pub kind: String,
    /// Direct impact damage.
    pub damage: i32,
    /// Splash damage radius (`0.0` for single-target).
    #[serde(default)]
    pub splash_radius: f64,
    /// Maximum firing range in tiles unless `range_in_pixels` is enabled.
    #[serde(default = "default_weapon_range", alias = "max_range")]
    pub range: f64,
    /// Explicit reload cooldown in `60 Hz` ticks.
    #[serde(default)]
    pub reload_ticks: Option<u32>,
    /// Human-readable reload cooldown in seconds.
    #[serde(default)]
    pub reload_seconds: Option<f64>,
    /// Projectile speed in world units per second (`0.0` for hitscan/beam).
    #[serde(default = "default_projectile_speed")]
    pub projectile_speed: f64,
    /// Valid target movement domains (defaults to `["land", "hover", "amphibious"]`).
    #[serde(default = "default_target_domains")]
    pub can_target_domains: Vec<String>,
    /// Cyberpunk ordnance visual configuration.
    #[serde(default)]
    pub visual: WeaponVisualDraft,
    /// Optional top-level custom firing SFX asset path (alias for `visual.sfx`).
    #[serde(default)]
    pub sfx: Option<String>,
    /// Number of projectiles fired per volley (`>= 1`).
    #[serde(default, alias = "burst_count")]
    pub salvo_count: Option<u8>,
    /// Minimum firing range in world tiles.
    #[serde(default)]
    pub min_range: Option<f64>,
    /// Percentage of damage bypassing energy shields (`0..=100`).
    #[serde(default)]
    pub shield_pierce_pct: Option<u16>,
    /// Damage multiplier percentage against structures (`100` = `1.0x`).
    #[serde(default)]
    pub building_damage_mult_pct: Option<u16>,
    /// Damage multiplier percentage against energy shields (`100` = `1.0x`).
    #[serde(default)]
    pub shield_damage_mult_pct: Option<u16>,
    /// Whether point-defense lasers can intercept this weapon's projectiles.
    #[serde(default)]
    pub deflectable: Option<bool>,
    /// Energy cost / deflection power for a Laser Defense turret to deflect one projectile from this weapon.
    #[serde(default, alias = "deflection_power")]
    pub deflection_cost: Option<u16>,
    /// Whether this weapon can hit submerged units.
    #[serde(default)]
    pub hits_submerged: Option<bool>,
    /// If `true`, hits submerged targets only while the shooter itself is submerged.
    #[serde(default)]
    pub hits_submerged_only_when_submerged: Option<bool>,
    /// If `true`, shooter must be over water to fire this weapon.
    #[serde(default)]
    pub requires_shooter_in_water: Option<bool>,
    /// If `true`, splash damage can hit air and ground targets simultaneously.
    #[serde(default)]
    pub splash_hits_all_domains: Option<bool>,
    /// Homing steering turn rate in binary-angle units per tick.
    #[serde(default)]
    pub homing_turn_rate: Option<u16>,
    /// Minimum reload cooldown in `60 Hz` ticks after full minigun spin-up.
    #[serde(default)]
    pub ramped_reload_ticks: Option<u32>,
    /// Minimum reload cooldown in seconds after full minigun spin-up.
    #[serde(default)]
    pub ramped_reload_seconds: Option<f64>,
    /// Unit energy consumed per shot (`0.0` = no energy cost).
    #[serde(default)]
    pub energy_per_shot: Option<f64>,
    /// Whether this weapon deals lightning bonus shield damage.
    #[serde(default)]
    pub is_lightning: Option<bool>,
    /// Whether this weapon deals penetrating flame-cone `AoE` damage.
    #[serde(default, alias = "is_flame")]
    pub flame_cone: Option<bool>,
    /// Amount of target flat [`UnitTraitsProto::armour`] ignored by this weapon.
    #[serde(default)]
    pub armour_ignore_amount: i32,
    /// If `true`, splash damage deals flat `100%` across the entire `splash_radius` without linear falloff.
    #[serde(default)]
    pub area_damage_no_falloff: Option<bool>,
    /// Measure area distance from the nearest point on the victim's hull.
    #[serde(default)]
    pub area_radius_from_edge: bool,
    /// Alternate ground detonation radius in tiles. Defaults to the primary radius.
    #[serde(default)]
    pub secondary_splash_radius: Option<f64>,
    /// Individual emitter positions in release order. Absent offsets are centered.
    #[serde(default, deserialize_with = "record_list")]
    pub emitters: Vec<rw_types::registry::EmitterOffset>,
    /// Percentage of damage absorbed/deflected by shields (`100` = `1.0x`, `10` = `0.1x` lightning turret).
    #[serde(default, alias = "shield_deflection_mult_pct")]
    pub shield_defection_mult_pct: Option<u16>,
    /// Optional separate area-of-effect splash damage value (when weapon deals both direct + area damage).
    #[serde(default)]
    pub splash_damage: Option<i32>,
    /// If `true`, this weapon can ONLY target submerged units (e.g. anti-submarine torpedo turrets).
    #[serde(default)]
    pub submerged_target_only: Option<bool>,
    /// If `true`, projectile/splash damage can also hit friendly/allied units (default `false`).
    #[serde(default)]
    pub friendly_fire: Option<bool>,
    /// Maximum ground target scatter per axis in pixels.
    #[serde(default)]
    pub target_ground_spread_px: Option<f32>,
    /// Variation in projectile speed in pixels per tick.
    #[serde(default)]
    pub speed_spread: Option<f32>,
    /// Follow the target's current position during flight.
    #[serde(default)]
    pub tracks_live_target: Option<bool>,
    /// Seek another target when the original target dies.
    #[serde(default)]
    pub auto_retarget_on_dead: Option<bool>,
    /// Rotation rate of the weapon mount in degrees per second.
    #[serde(default)]
    pub mount_turn_rate_deg_per_sec: Option<f32>,
    /// Per-shot delays in ticks within a salvo.
    #[serde(default)]
    pub salvo_stagger_ticks: Option<Vec<u16>>,
    /// Energy cost of each shot in a salvo.
    #[serde(default)]
    pub energy_per_salvo_shot: Option<f32>,
    /// Increase beam damage during sustained fire.
    #[serde(default)]
    pub continuous_ramping_beam: Option<bool>,
    /// Interpret minimum and maximum range in pixels instead of tiles.
    #[serde(default)]
    pub range_in_pixels: Option<bool>,
    /// Require the shooter to be submerged.
    #[serde(default)]
    pub requires_shooter_submerged: Option<bool>,
    /// Require the shooter to be surfaced (not submerged).
    #[serde(default)]
    pub requires_shooter_surfaced: Option<bool>,
    /// Fallback charge time for a mount without its own warmup.
    #[serde(default)]
    pub warmup_ticks: Option<u16>,
    /// Ground scatter in pixels for split projectiles only.
    #[serde(default)]
    pub split_target_ground_spread_px: Option<f32>,
    /// Optional projectile motion parameters.
    #[serde(default, deserialize_with = "optional_record")]
    pub flight: Option<ProjectileFlightProto>,
    /// Whether area damage ignores shallow-submerged immunity (`G17`).
    #[serde(default)]
    pub area_hit_underwater_always: Option<bool>,
    /// Explicit area damage layer policy (`G12`).
    #[serde(default)]
    pub area_domain: Option<rw_types::AreaDamageDomain>,
    /// Exact weapon reload delay in binary32 ticks (`G34`).
    #[serde(default)]
    pub reload_delay_ticks_f32: Option<f32>,
    /// Launch origin frame override (`G39`/`G40`/`G41`).
    #[serde(default)]
    pub origin: Option<rw_types::WeaponOrigin>,
    /// Whether fresh projectiles copy the mount's aim offset.
    #[serde(default)]
    pub copy_aim_offset: Option<bool>,
    /// Code name of a child weapon spawned when this projectile expires (`G36`).
    #[serde(default)]
    pub spawn_on_expiry_weapon: Option<String>,
    /// Reuse the mount's previous live instant beam projectile when firing again.
    #[serde(default)]
    pub instant_reuse_last: Option<bool>,
    /// Feed the reused beam's live sweep offset back into subsequent turret aim bearing.
    #[serde(default)]
    pub instant_reuse_last_change_aim: Option<bool>,
    /// Keep the active beam origin attached to the firing mount's live muzzle pose.
    #[serde(default)]
    pub move_with_parent: Option<bool>,
    /// Constant target sweep amplitude in pixels for reusable beams.
    #[serde(default)]
    pub sweep_offset_px: Option<f32>,
    /// Target-radius multiplier for reusable beam sweep offset.
    #[serde(default)]
    pub sweep_offset_from_target_radius: Option<f32>,
    /// Angular progression speed of reusable beam sweep offset.
    #[serde(default)]
    pub sweep_speed: Option<f32>,
}

fn default_weapon_kind() -> String {
    String::from("ballistic")
}

const fn default_weapon_range() -> f64 {
    12.0
}

const fn default_projectile_speed() -> f64 {
    24.0
}

fn default_target_domains() -> Vec<String> {
    vec![
        String::from("land"),
        String::from("hover"),
        String::from("amphibious"),
    ]
}

/// Human-readable declarative ability prototype loaded from `data/abilities/*.toml`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AbilityDraft {
    /// Code name (auto-namespaced as `"<mod_id>:<code_name>"` if unqualified).
    pub code_name: String,
    /// Owning mod ID.
    #[serde(default)]
    pub source_mod: String,
    /// Explicit cooldown in `60 Hz` ticks.
    #[serde(default)]
    pub cooldown_ticks: Option<u32>,
    /// Human-readable cooldown in seconds.
    #[serde(default)]
    pub cooldown_seconds: Option<f64>,
    /// Activation credit/energy cost.
    #[serde(default)]
    pub energy_cost: i32,
    /// Interpret the cast range in pixels. Omitted ranges are in tiles.
    #[serde(default)]
    pub range_in_pixels: bool,
    /// Cast range in world units (`0.0` for self-cast).
    #[serde(default)]
    pub range: f64,
    /// Effect kind, such as `transform`, `afterburner`, `blink` or `spawn_pods`.
    #[serde(default)]
    pub effect: Option<String>,
    /// Base damage, heal or shield gain per cast.
    #[serde(default)]
    pub effect_amount: Option<i32>,
    /// Effect radius in tiles.
    #[serde(default)]
    pub effect_radius: Option<f64>,
    /// Multiplier on shield damage in percent.
    #[serde(default)]
    pub shield_damage_mult_pct: Option<u16>,
    /// Unit code name after transformation.
    #[serde(default)]
    pub transform_target: Option<String>,
    /// Fraction of transformation progress per tick.
    #[serde(default)]
    pub build_speed_rate: Option<f32>,
    /// Movement speed multiplier during a boost.
    #[serde(default)]
    pub boost_speed_mult: Option<f32>,
    /// Boosted turn rate in degrees per tick.
    #[serde(default)]
    pub boost_turn_rate_deg_per_tick: Option<f32>,
    /// Energy consumed per tick during a boost.
    #[serde(default)]
    pub boost_energy_drain_per_tick: Option<f32>,
    /// Time to install the blink upgrade in ticks.
    #[serde(default)]
    pub blink_install_ticks: Option<u32>,
    /// Blink windup in ticks.
    #[serde(default)]
    pub blink_cast_ticks: Option<u32>,
    /// Maximum blink distance in tiles.
    #[serde(default)]
    pub blink_range_tiles: Option<f32>,
    /// Unit code name to spawn.
    #[serde(default)]
    pub spawn_unit: Option<String>,
    /// Number of units to spawn.
    #[serde(default)]
    pub spawn_count: Option<u16>,
    /// Casting time in ticks.
    #[serde(default)]
    pub cast_ticks: Option<u32>,
}

/// Human-readable declarative game mode preset loaded from `data/game_modes/*.toml`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GameModeDraft {
    /// Code name (auto-namespaced as `"<mod_id>:<code_name>"` if unqualified).
    pub code_name: String,
    /// Owning mod ID.
    #[serde(default)]
    pub source_mod: String,
    /// Human-readable mode title.
    #[serde(default)]
    pub display_name: Option<String>,
    /// Human-readable description.
    #[serde(default)]
    pub description: String,
    /// Starting credits per player (`4000` default).
    #[serde(default = "default_starting_credits")]
    pub starting_credits: i32,
    /// Income multiplier percentage (`100` default).
    #[serde(default = "default_income_pct")]
    pub income_multiplier_pct: u16,
    /// Fog of war toggle (`true` default).
    #[serde(default = "default_true")]
    pub fog_of_war: bool,
    /// Optional explicit 3-way fog mode (`"none"`, `"regular"`, or `"los"`).
    #[serde(default)]
    pub fog_mode: Option<String>,
    /// Whether strategic nukes are enabled (`true` default).
    #[serde(default = "default_true")]
    pub nukes_enabled: bool,
    /// Maximum supported player count (`10` default).
    #[serde(default = "default_max_players")]
    pub max_players: u8,
    /// Maximum tech level (`4` default).
    #[serde(default = "default_tech_cap")]
    pub tech_level_cap: u8,
    /// Victory condition identifier (`"annihilation"` default).
    #[serde(default = "default_win_condition")]
    pub win_condition: String,
    /// Extra mode-specific rule flags.
    #[serde(default)]
    pub extra_rules: BTreeMap<String, String>,
    /// Enable sandbox rules.
    #[serde(default)]
    pub is_sandbox: Option<bool>,
    /// Permit nuclear weapons and death explosions.
    #[serde(default)]
    pub allow_nukes: Option<bool>,
    /// Enable experimental unit rules.
    #[serde(default)]
    pub experimental_wars: Option<bool>,
    /// Keep a match without completed headquarters alive until the first one exists.
    #[serde(default)]
    pub allow_no_hq_start: bool,
}

const fn default_starting_credits() -> i32 {
    4_000
}

const fn default_income_pct() -> u16 {
    100
}

const fn default_true() -> bool {
    true
}

const fn default_max_players() -> u8 {
    10
}

const fn default_tech_cap() -> u8 {
    4
}

fn default_win_condition() -> String {
    String::from("annihilation")
}

/// Mutable Stage-1 prototype collection populated from TOML and patched by `data/patches.luau`
/// prior to deterministic flat Rust baking.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PrototypeDrafts {
    /// Unit drafts keyed by canonical code name (`"mod:unit"`).
    pub units: BTreeMap<String, UnitDraft>,
    /// Weapon drafts keyed by canonical code name (`"mod:weapon"`).
    pub weapons: BTreeMap<String, WeaponDraft>,
    /// Ability drafts keyed by canonical code name (`"mod:ability"`).
    pub abilities: BTreeMap<String, AbilityDraft>,
    /// Game mode drafts keyed by canonical code name (`"mod:mode"`).
    pub game_modes: BTreeMap<String, GameModeDraft>,
}

/// Qualifies an unqualified code name with `<mod_id>:` while preserving already-namespaced IDs.
#[must_use]
pub fn qualify_code_name(mod_id: &str, raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.contains(':') || mod_id.is_empty() {
        trimmed.to_owned()
    } else {
        format!("{mod_id}:{trimmed}")
    }
}

/// Deterministically converts a finite human-readable `f64` from TOML/Luau into Q16.16 [`Fixed`].
///
/// # Errors
/// Returns [`ModError::InvalidValue`] if `value` is `NaN`, infinite, or outside Q16.16 range.
pub fn f64_to_fixed(value: f64, context: &str) -> Result<Fixed, ModError> {
    if !value.is_finite() {
        return Err(ModError::InvalidValue {
            context: context.to_owned(),
            message: format!("expected finite number, got {value}"),
        });
    }
    let scaled = (value * f64::from(Fixed::SCALE)).round();
    if scaled < f64::from(i32::MIN) || scaled > f64::from(i32::MAX) {
        return Err(ModError::InvalidValue {
            context: context.to_owned(),
            message: format!("value {value} overflows Q16.16 Fixed range [-32768, 32767.99998]"),
        });
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "scaled is explicitly range-checked within [i32::MIN, i32::MAX]"
    )]
    let raw = scaled as i32;
    Ok(Fixed::from_raw(raw))
}

/// Converts a non-negative human-readable duration in seconds into `60 Hz` simulation ticks.
///
/// # Errors
/// Returns [`ModError::InvalidValue`] if `seconds` is negative, non-finite, or exceeds `u32::MAX`.
pub fn seconds_to_ticks(seconds: f64, context: &str) -> Result<u32, ModError> {
    if !seconds.is_finite() || seconds < 0.0 {
        return Err(ModError::InvalidValue {
            context: context.to_owned(),
            message: format!("duration must be finite and >= 0, got {seconds}"),
        });
    }
    let ticks = (seconds * f64::from(SIM_TICK_HZ)).round();
    if ticks > f64::from(u32::MAX) {
        return Err(ModError::InvalidValue {
            context: context.to_owned(),
            message: format!("duration {seconds}s overflows u32 tick counter"),
        });
    }
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "ticks is explicitly checked to be finite, >= 0, and <= u32::MAX"
    )]
    Ok(ticks as u32)
}

/// Converts degrees per second into binary-angle (`u16` per full turn) units per `60 Hz` tick.
///
/// # Errors
/// Returns [`ModError::InvalidValue`] if `deg_per_sec` is negative or non-finite.
pub fn deg_per_sec_to_turn_rate(deg_per_sec: f64, context: &str) -> Result<u16, ModError> {
    if !deg_per_sec.is_finite() || deg_per_sec < 0.0 {
        return Err(ModError::InvalidValue {
            context: context.to_owned(),
            message: format!("turn rate must be finite and >= 0, got {deg_per_sec}"),
        });
    }
    let deg_per_tick = deg_per_sec / f64::from(SIM_TICK_HZ);
    if deg_per_sec > f64::from(f32::MAX)
        || !deg_per_tick.is_finite()
        || deg_per_tick > f64::from(f32::MAX)
    {
        return Err(ModError::InvalidValue {
            context: context.to_owned(),
            message: format!("turn rate {deg_per_sec} deg/sec exceeds finite f32 range"),
        });
    }
    let raw_per_tick = (deg_per_sec * 65_536.0 / (360.0 * f64::from(SIM_TICK_HZ))).round();
    if raw_per_tick > f64::from(u16::MAX) {
        return Ok(u16::MAX);
    }
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "raw_per_tick is explicitly bounded within [0, u16::MAX]"
    )]
    Ok(raw_per_tick as u16)
}

/// Converts a firing arc in degrees (`[0, 360]`) to half-angle binary-angle units (`[0, 32768]`).
///
/// # Errors
/// Returns [`ModError::InvalidValue`] if `degrees` is outside `[0.0, 360.0]` or non-finite.
pub fn arc_degrees_to_half_angle(degrees: f64, context: &str) -> Result<u16, ModError> {
    if !degrees.is_finite() || !(0.0..=360.0).contains(&degrees) {
        return Err(ModError::InvalidValue {
            context: context.to_owned(),
            message: format!("firing arc must be in [0, 360] degrees, got {degrees}"),
        });
    }
    let half = (degrees * 0.5 * 65_536.0 / 360.0).round();
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "half is bounded within [0, 32768]"
    )]
    Ok((half as u16).min(32_768))
}

/// Parses a [`ColorDraft`] into a packed [`Rgba8`].
///
/// # Errors
/// Returns [`ModError::InvalidValue`] for malformed hex color strings.
pub fn parse_color_draft(color: &ColorDraft, context: &str) -> Result<Rgba8, ModError> {
    match color {
        ColorDraft::Packed(raw) => Ok(Rgba8(*raw)),
        ColorDraft::Rgb([r, g, b]) => Ok(Rgba8::from_rgb(*r, *g, *b)),
        ColorDraft::Rgba([r, g, b, a]) => Ok(Rgba8::from_rgba(*r, *g, *b, *a)),
        ColorDraft::Hex(s) => parse_hex_color(s, context),
    }
}

/// Parses `"#RRGGBB"` or `"#RRGGBBAA"` hex color strings into [`Rgba8`].
///
/// # Errors
/// Returns [`ModError::InvalidValue`] if the string is not valid 6- or 8-digit hex.
pub fn parse_hex_color(raw: &str, context: &str) -> Result<Rgba8, ModError> {
    let hex = raw.trim().strip_prefix('#').unwrap_or(raw.trim());
    if !hex.is_ascii() {
        return Err(ModError::InvalidValue {
            context: context.to_owned(),
            message: format!("expected ASCII #RRGGBB or #RRGGBBAA color, got '{raw}'"),
        });
    }
    let parse_byte = |slice: &str| -> Result<u8, ModError> {
        u8::from_str_radix(slice, 16).map_err(|_| ModError::InvalidValue {
            context: context.to_owned(),
            message: format!("invalid hex color '{raw}'"),
        })
    };
    match hex.len() {
        6 => Ok(Rgba8::from_rgb(
            parse_byte(&hex[0..2])?,
            parse_byte(&hex[2..4])?,
            parse_byte(&hex[4..6])?,
        )),
        8 => Ok(Rgba8::from_rgba(
            parse_byte(&hex[0..2])?,
            parse_byte(&hex[2..4])?,
            parse_byte(&hex[4..6])?,
            parse_byte(&hex[6..8])?,
        )),
        _ => Err(ModError::InvalidValue {
            context: context.to_owned(),
            message: format!("expected #RRGGBB or #RRGGBBAA color, got '{raw}'"),
        }),
    }
}

fn normalize_enum_key(raw: &str) -> String {
    raw.chars()
        .filter(char::is_ascii_alphanumeric)
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

/// Parses a human-readable [`MoveDomain`] name (case- and separator-insensitive).
///
/// # Errors
/// Returns [`ModError::InvalidValue`] if unrecognized.
pub fn parse_move_domain(raw: &str, context: &str) -> Result<MoveDomain, ModError> {
    match normalize_enum_key(raw).as_str() {
        "land" | "ground" => Ok(MoveDomain::Land),
        "naval" | "water" | "sea" => Ok(MoveDomain::Naval),
        "hover" | "hovercraft" => Ok(MoveDomain::Hover),
        "amphibious" | "amphib" => Ok(MoveDomain::Amphibious),
        "air" | "flying" | "vtol" => Ok(MoveDomain::Air),
        _ => Err(ModError::InvalidValue {
            context: context.to_owned(),
            message: format!(
                "unknown move_domain '{raw}' (expected land, naval, hover, amphibious, or air)"
            ),
        }),
    }
}

/// Parses a human-readable [`ProjectileKind`] name.
///
/// # Errors
/// Returns [`ModError::InvalidValue`] if unrecognized.
pub fn parse_projectile_kind(raw: &str, context: &str) -> Result<ProjectileKind, ModError> {
    match normalize_enum_key(raw).as_str() {
        "ballistic" | "shell" | "kinetic" => Ok(ProjectileKind::Ballistic),
        "homing" | "missile" => Ok(ProjectileKind::Homing),
        "beam" | "laser" => Ok(ProjectileKind::Beam),
        "instanthit" | "hitscan" | "instant" => Ok(ProjectileKind::InstantHit),
        "nuke" | "nuclear" => Ok(ProjectileKind::Nuke),
        "antinuke" | "interceptor" => Ok(ProjectileKind::AntiNuke),
        _ => Err(ModError::InvalidValue {
            context: context.to_owned(),
            message: format!(
                "unknown weapon kind '{raw}' (expected ballistic, homing, beam, instant_hit, nuke, or anti_nuke)"
            ),
        }),
    }
}

/// Parses a human-readable [`ChassisSilhouette`] name.
///
/// # Errors
/// Returns [`ModError::InvalidValue`] if unrecognized.
pub fn parse_silhouette(raw: &str, context: &str) -> Result<ChassisSilhouette, ModError> {
    match normalize_enum_key(raw).as_str() {
        "trackedhull" | "tank" => Ok(ChassisSilhouette::TrackedHull),
        "heavytrackedhull" => Ok(ChassisSilhouette::HeavyTrackedHull),
        "wheeledchassis" | "wheeled" => Ok(ChassisSilhouette::WheeledChassis),
        "hoverskirt" | "hover" => Ok(ChassisSilhouette::HoverSkirt),
        "walkermech" | "mech" | "spider" => Ok(ChassisSilhouette::WalkerMech),
        "gunshiprotor" | "gunship" => Ok(ChassisSilhouette::GunshipRotor),
        "stealthjet" | "jet" | "fighter" => Ok(ChassisSilhouette::StealthJet),
        "navaldestroyer" | "naval" | "ship" => Ok(ChassisSilhouette::NavalDestroyer),
        "submersible" | "sub" | "submarine" => Ok(ChassisSilhouette::Submersible),
        "hexbastion" | "turret" | "bastion" => Ok(ChassisSilhouette::HexBastion),
        "spiretower" | "spire" | "tower" | "factory" => Ok(ChassisSilhouette::SpireTower),
        "orbitalsilo" | "silo" | "nukesilo" => Ok(ChassisSilhouette::OrbitalSilo),
        "experimentaltitan" | "experimental" | "titan" => Ok(ChassisSilhouette::ExperimentalTitan),
        _ => Err(ModError::InvalidValue {
            context: context.to_owned(),
            message: format!("unknown chassis silhouette '{raw}'"),
        }),
    }
}

/// Parses a human-readable [`TrailStyle`] name.
///
/// # Errors
/// Returns [`ModError::InvalidValue`] if unrecognized.
pub fn parse_trail_style(raw: &str, context: &str) -> Result<TrailStyle, ModError> {
    match normalize_enum_key(raw).as_str() {
        "none" => Ok(TrailStyle::None),
        "ionwake" | "wake" => Ok(TrailStyle::IonWake),
        "plasmaexhaust" | "plasma" => Ok(TrailStyle::PlasmaExhaust),
        "hoverpulse" | "hover" => Ok(TrailStyle::HoverPulse),
        "contrailcyan" | "contrail" => Ok(TrailStyle::ContrailCyan),
        "contrailamber" => Ok(TrailStyle::ContrailAmber),
        "slagspark" | "spark" => Ok(TrailStyle::SlagSpark),
        _ => Err(ModError::InvalidValue {
            context: context.to_owned(),
            message: format!("unknown trail_style '{raw}'"),
        }),
    }
}

/// Parses a human-readable [`StrategicIcon`] name.
///
/// # Errors
/// Returns [`ModError::InvalidValue`] if unrecognized.
pub fn parse_strategic_icon(raw: &str, context: &str) -> Result<StrategicIcon, ModError> {
    match normalize_enum_key(raw).as_str() {
        "infantry" | "scout" => Ok(StrategicIcon::Infantry),
        "tank" | "armor" => Ok(StrategicIcon::Tank),
        "artillery" => Ok(StrategicIcon::Artillery),
        "antiair" | "aa" => Ok(StrategicIcon::AntiAir),
        "airfighter" | "fighter" | "gunship" => Ok(StrategicIcon::AirFighter),
        "airbomber" | "bomber" => Ok(StrategicIcon::AirBomber),
        "navalsurface" | "naval" => Ok(StrategicIcon::NavalSurface),
        "submarine" | "sub" => Ok(StrategicIcon::Submarine),
        "builder" | "engineer" => Ok(StrategicIcon::Builder),
        "factory" => Ok(StrategicIcon::Factory),
        "resource" | "extractor" => Ok(StrategicIcon::Resource),
        "defense" | "turret" => Ok(StrategicIcon::Defense),
        "nuclear" | "nuke" => Ok(StrategicIcon::Nuclear),
        "experimental" | "titan" => Ok(StrategicIcon::Experimental),
        _ => Err(ModError::InvalidValue {
            context: context.to_owned(),
            message: format!("unknown strategic_icon '{raw}'"),
        }),
    }
}

/// Parses a human-readable [`WeaponVisualStyle`] name.
///
/// # Errors
/// Returns [`ModError::InvalidValue`] if unrecognized.
pub fn parse_weapon_visual_style(raw: &str, context: &str) -> Result<WeaponVisualStyle, ModError> {
    match normalize_enum_key(raw).as_str() {
        "kinetictracer" | "kinetic" | "tracer" => Ok(WeaponVisualStyle::KineticTracer),
        "railgunslug" | "railgun" => Ok(WeaponVisualStyle::RailgunSlug),
        "plasmabolt" | "plasma" => Ok(WeaponVisualStyle::PlasmaBolt),
        "laserbeam" | "laser" | "beam" => Ok(WeaponVisualStyle::LaserBeam),
        "ionarc" | "ion" => Ok(WeaponVisualStyle::IonArc),
        "missileplume" | "missile" => Ok(WeaponVisualStyle::MissilePlume),
        "artilleryshell" | "artillery" | "shell" => Ok(WeaponVisualStyle::ArtilleryShell),
        "thermonuclearwarhead" | "nuke" | "thermonuclear" => {
            Ok(WeaponVisualStyle::ThermonuclearWarhead)
        }
        "flakburst" | "flak" => Ok(WeaponVisualStyle::FlakBurst),
        _ => Err(ModError::InvalidValue {
            context: context.to_owned(),
            message: format!("unknown weapon visual style '{raw}'"),
        }),
    }
}

/// Bakes a [`WeaponDraft`] into a validated [`WeaponProto`].
///
/// # Errors
/// Returns [`ModError::InvalidValue`] on invalid numeric or enum fields.
#[allow(clippy::too_many_lines)]
pub fn bake_weapon(id: WeaponId, draft: &WeaponDraft) -> Result<WeaponProto, ModError> {
    let ctx = format!("weapon '{}'", draft.code_name);
    if draft.damage < 0 {
        return Err(ModError::InvalidValue {
            context: format!("{ctx}.damage"),
            message: format!("damage must be >= 0, got {}", draft.damage),
        });
    }
    if draft.splash_radius < 0.0 {
        return Err(ModError::InvalidValue {
            context: format!("{ctx}.splash_radius"),
            message: format!("splash_radius must be >= 0, got {}", draft.splash_radius),
        });
    }
    if draft.range < 0.0 {
        return Err(ModError::InvalidValue {
            context: format!("{ctx}.range"),
            message: format!("range must be >= 0, got {}", draft.range),
        });
    }
    if draft.projectile_speed < 0.0 {
        return Err(ModError::InvalidValue {
            context: format!("{ctx}.projectile_speed"),
            message: format!(
                "projectile_speed must be >= 0, got {}",
                draft.projectile_speed
            ),
        });
    }

    let kind = parse_projectile_kind(&draft.kind, &format!("{ctx}.kind"))?;
    let reload_ticks = match (
        draft.reload_ticks,
        draft.reload_seconds,
        draft.reload_delay_ticks_f32,
    ) {
        (Some(ticks), _, _) => ticks,
        (None, Some(secs), _) => seconds_to_ticks(secs, &format!("{ctx}.reload_seconds"))?,
        (None, None, Some(precise)) if precise.is_finite() && precise >= 0.0 => {
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "validated non-negative finite precise delay fits in u32"
            )]
            {
                precise.round().min(f32::from(u16::MAX)) as u32
            }
        }
        (None, None, _) => 60,
    };

    let mut can_target_domains = Vec::with_capacity(draft.can_target_domains.len());
    for dom in &draft.can_target_domains {
        can_target_domains.push(parse_move_domain(
            dom,
            &format!("{ctx}.can_target_domains"),
        )?);
    }

    let default_style = match kind {
        ProjectileKind::Ballistic => WeaponVisualStyle::RailgunSlug,
        ProjectileKind::Homing => WeaponVisualStyle::MissilePlume,
        ProjectileKind::Beam => WeaponVisualStyle::LaserBeam,
        ProjectileKind::InstantHit => WeaponVisualStyle::KineticTracer,
        ProjectileKind::Nuke => WeaponVisualStyle::ThermonuclearWarhead,
        ProjectileKind::AntiNuke => WeaponVisualStyle::IonArc,
    };
    let style = match &draft.visual.style {
        Some(s) => parse_weapon_visual_style(s, &format!("{ctx}.visual.style"))?,
        None => default_style,
    };
    let neon_glow = match &draft.visual.neon_glow {
        Some(c) => parse_color_draft(c, &format!("{ctx}.visual.neon_glow"))?,
        None => CYBERPUNK_HUD.accent_cyan,
    };
    let core_color = match &draft.visual.core_color {
        Some(c) => parse_color_draft(c, &format!("{ctx}.visual.core_color"))?,
        None => Rgba8::from_rgb(0xFF, 0xFF, 0xFF),
    };
    let muzzle_flash = match &draft.visual.muzzle_flash {
        Some(c) => parse_color_draft(c, &format!("{ctx}.visual.muzzle_flash"))?,
        None => CYBERPUNK_HUD.accent_amber,
    };
    let impact_ring = match &draft.visual.impact_ring {
        Some(c) => parse_color_draft(c, &format!("{ctx}.visual.impact_ring"))?,
        None => CYBERPUNK_HUD.accent_magenta,
    };
    let trail_width = f64_to_fixed(
        draft.visual.trail_width.unwrap_or(0.25),
        &format!("{ctx}.visual.trail_width"),
    )?;
    let emissive_intensity = f64_to_fixed(
        draft.visual.emissive_intensity.unwrap_or(1.5),
        &format!("{ctx}.visual.emissive_intensity"),
    )?;

    let traits = bake_weapon_traits(draft, &ctx, kind)?;
    let sfx = draft.visual.sfx.clone().or_else(|| draft.sfx.clone());

    Ok(WeaponProto {
        id,
        code_name: draft.code_name.clone(),
        kind,
        damage: draft.damage,
        splash_radius: f64_to_fixed(draft.splash_radius, &format!("{ctx}.splash_radius"))?,
        range: rw_types::registry::range_tiles(
            f64_to_fixed(draft.range, &format!("{ctx}.range"))?,
            draft.range_in_pixels.unwrap_or_default(),
        ),
        reload_ticks,
        projectile_speed: f64_to_fixed(draft.projectile_speed, &format!("{ctx}.projectile_speed"))?,
        can_target_domains,
        visual: WeaponVisualProto {
            style,
            neon_glow,
            core_color,
            muzzle_flash,
            impact_ring,
            trail_width,
            emissive_intensity,
            sfx,
        },
        traits,
    })
}

fn check_finite_fields(ctx: &str, fields: &[(&str, Option<f32>)]) -> Result<(), ModError> {
    for &(field, value) in fields {
        if value.is_some_and(|v| !v.is_finite()) {
            return Err(ModError::InvalidValue {
                context: format!("{ctx}.{field}"),
                message: String::from("expected a finite number"),
            });
        }
    }
    Ok(())
}

fn check_nonnegative_fields(ctx: &str, fields: &[(&str, Option<f32>)]) -> Result<(), ModError> {
    check_finite_fields(ctx, fields)?;
    for &(field, value) in fields {
        if value.is_some_and(|v| v < 0.0) {
            return Err(ModError::InvalidValue {
                context: format!("{ctx}.{field}"),
                message: "expected a non-negative number".into(),
            });
        }
    }
    Ok(())
}

fn check_positive_fields(ctx: &str, fields: &[(&str, Option<f32>)]) -> Result<(), ModError> {
    check_finite_fields(ctx, fields)?;
    for &(field, value) in fields {
        if value.is_some_and(|v| v <= 0.0) {
            return Err(ModError::InvalidValue {
                context: format!("{ctx}.{field}"),
                message: "expected a positive number".into(),
            });
        }
    }
    Ok(())
}

fn validate_weapon_motion(draft: &WeaponDraft, ctx: &str) -> Result<(), ModError> {
    check_finite_fields(
        ctx,
        &[
            ("target_ground_spread_px", draft.target_ground_spread_px),
            ("speed_spread", draft.speed_spread),
            (
                "split_target_ground_spread_px",
                draft.split_target_ground_spread_px,
            ),
            (
                "mount_turn_rate_deg_per_sec",
                draft.mount_turn_rate_deg_per_sec,
            ),
        ],
    )?;
    check_nonnegative_fields(
        ctx,
        &[
            ("energy_per_salvo_shot", draft.energy_per_salvo_shot),
            ("reload_delay_ticks_f32", draft.reload_delay_ticks_f32),
        ],
    )?;
    if draft.salvo_count == Some(0) {
        return Err(ModError::InvalidValue {
            context: format!("{ctx}.salvo_count"),
            message: "expected at least one shot".into(),
        });
    }
    if !draft.emitters.is_empty()
        && draft.emitters.len() != usize::from(draft.salvo_count.unwrap_or(1))
    {
        return Err(ModError::InvalidValue {
            context: format!("{ctx}.emitters"),
            message: "expected one offset for each shot".into(),
        });
    }
    if let Some(flight) = draft.flight {
        // Preparation and stagger are u16 inputs. The mount combines them
        // and any traverse time in u32, so the full input range is valid.
        if flight.life_ticks == Some(0) {
            return Err(ModError::InvalidValue {
                context: format!("{ctx}.flight.life_ticks"),
                message: "expected a positive flight lifetime".into(),
            });
        }
        check_finite_fields(
            ctx,
            &[
                // Negative near-target rates snap directly to the target bearing.
                ("flight.turn_when_near_deg", flight.turn_when_near_deg),
                ("flight.initial_speed", flight.initial_speed),
                ("flight.muzzle_offset_tiles", flight.muzzle_offset_tiles),
                ("flight.vertical_speed_px", flight.vertical_speed_px),
                ("flight.gravity_px", flight.gravity_px),
                (
                    "flight.delay_move_height_tiles",
                    flight.delay_move_height_tiles,
                ),
                ("flight.max_speed", flight.max_speed),
                ("flight.acceleration", flight.acceleration),
                (
                    "flight.turn_rate_deg_per_tick",
                    flight.turn_rate_deg_per_tick,
                ),
                ("flight.ballistic_apex_tiles", flight.ballistic_apex_tiles),
                (
                    "flight.ballistic_descent_radius_tiles",
                    flight.ballistic_descent_radius_tiles,
                ),
            ],
        )?;
        check_nonnegative_fields(
            ctx,
            &[
                ("flight.acceleration", flight.acceleration),
                ("flight.fixed_arc_rate_px", flight.fixed_arc_rate_px),
                ("flight.true_gravity_px", flight.true_gravity_px),
                ("flight.wobble_amplitude_px", flight.wobble_amplitude_px),
            ],
        )?;
        check_positive_fields(
            ctx,
            &[("flight.wobble_period_ticks", flight.wobble_period_ticks)],
        )?;
    }
    if draft
        .salvo_stagger_ticks
        .as_ref()
        .is_some_and(|ticks| ticks.len() > rw_types::registry::MAX_SALVO_DELAYS)
    {
        return Err(ModError::InvalidValue {
            context: format!("{ctx}.salvo_stagger_ticks"),
            message: format!(
                "expected at most {} launch delays",
                rw_types::registry::MAX_SALVO_DELAYS
            ),
        });
    }
    Ok(())
}

fn bake_battery(
    draft: &WeaponDraft,
    ctx: &str,
    kind: ProjectileKind,
) -> Result<Option<rw_types::WeaponBattery>, ModError> {
    use rw_types::WeaponBattery as Battery;
    let invalid = |message: &str| ModError::InvalidValue {
        context: format!("{ctx}.battery"),
        message: message.into(),
    };
    let fields = (
        draft.battery.as_deref(),
        draft.barrel_px,
        draft.pivot_px,
        draft.rear_pivot_px,
        draft.lateral_px,
        draft.mirrored_mounts,
        draft.aim_accel_tenths,
    );
    if draft
        .aim_accel_tenths
        .is_some_and(|v| !(1..=1800).contains(&v))
    {
        return Err(invalid("aim_accel_tenths must be in 1..=1800"));
    }
    let battery = match fields {
        (None, None, None, None, None, None, None) => return Ok(None),
        (Some("standard"), None, None, None, None, None, None) => Battery::Standard,
        (Some("accelerating"), Some(barrel_px), None, None, None, None, Some(aim_accel_tenths)) => {
            Battery::Accelerating {
                barrel_px,
                aim_accel_tenths,
            }
        }
        (Some("attached"), None, None, None, None, None, Some(aim_accel_tenths)) => {
            Battery::Attached { aim_accel_tenths }
        }
        (Some("broadside"), Some(barrel_px), None, None, None, Some(mirrored_mounts), None) => {
            Battery::Broadside {
                barrel_px,
                mirrored_mounts,
            }
        }
        (Some("twin"), Some(barrel_px), Some(pivot_px), None, Some(lateral_px), None, None) => {
            Battery::Twin {
                barrel_px,
                pivot_px,
                lateral_px,
            }
        }
        (Some("vertical"), None, None, None, None, None, None) => Battery::Vertical,
        (
            Some("independent"),
            Some(barrel_px),
            Some(pivot_px),
            Some(rear_pivot_px),
            Some(lateral_px),
            None,
            Some(aim_accel_tenths @ 1..=20),
        ) => Battery::Independent {
            barrel_px,
            pivot_px,
            rear_pivot_px,
            lateral_px,
            aim_accel_tenths,
        },
        _ => {
            return Err(invalid(
                "unknown battery or incompatible mount geometry and aim fields",
            ));
        }
    };
    let (projectile, count) = match battery {
        Battery::Standard => return Ok(Some(battery)),
        Battery::Accelerating { .. } | Battery::Attached { .. } => (ProjectileKind::Ballistic, 1),
        Battery::Broadside { .. } => (ProjectileKind::Homing, 1),
        Battery::Twin { .. } | Battery::Vertical => (ProjectileKind::Homing, 2),
        Battery::Independent { .. } => (ProjectileKind::Ballistic, 4),
    };
    if kind != projectile || draft.salvo_count.unwrap_or(1) != count {
        return Err(invalid(&format!(
            "expected {projectile:?} and salvo_count = {count}"
        )));
    }
    if let Some(delays) = &draft.salvo_stagger_ticks
        && (delays.len() != usize::from(count) || delays.first() != Some(&0) || !delays.is_sorted())
    {
        return Err(invalid(
            "salvo_stagger_ticks must start at zero and give an ordered delay for each shot",
        ));
    }
    Ok(Some(battery))
}

#[expect(
    clippy::too_many_lines,
    reason = "maps all validated WeaponDraft fields into WeaponTraitsProto"
)]
fn bake_weapon_traits(
    draft: &WeaponDraft,
    ctx: &str,
    kind: ProjectileKind,
) -> Result<WeaponTraitsProto, ModError> {
    validate_weapon_motion(draft, ctx)?;
    check_non_neg_i32(draft.armour_ignore_amount, ctx, "armour_ignore_amount")?;
    check_opt_non_neg_i32(draft.splash_damage, ctx, "splash_damage")?;
    let min_range = opt_non_neg_f64_to_fixed(draft.min_range, ctx, "min_range")?;
    let ramped_reload_ticks = match (draft.ramped_reload_ticks, draft.ramped_reload_seconds) {
        (Some(ticks), _) => Some(ticks),
        (None, Some(secs)) => Some(seconds_to_ticks(
            secs,
            &format!("{ctx}.ramped_reload_seconds"),
        )?),
        (None, None) => None,
    };
    let energy_per_shot = opt_non_neg_f64_to_fixed(draft.energy_per_shot, ctx, "energy_per_shot")?;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "exact binary32 shot energy is preserved alongside Fixed"
    )]
    let energy_per_shot_f32 = draft.energy_per_shot.map(|v| v as f32);
    if draft.instant_reuse_last_change_aim == Some(true) && draft.instant_reuse_last != Some(true) {
        return Err(ModError::InvalidValue {
            context: format!("{ctx}.instant_reuse_last_change_aim"),
            message: String::from(
                "instant_reuse_last_change_aim requires instant_reuse_last = true",
            ),
        });
    }
    check_finite_fields(
        ctx,
        &[
            ("sweep_offset_px", draft.sweep_offset_px),
            (
                "sweep_offset_from_target_radius",
                draft.sweep_offset_from_target_radius,
            ),
            ("sweep_speed", draft.sweep_speed),
        ],
    )?;
    let spawn_on_expiry_weapon = match draft.spawn_on_expiry_weapon.as_deref() {
        Some(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return Err(ModError::InvalidValue {
                    context: format!("{ctx}.spawn_on_expiry_weapon"),
                    message: String::from("spawn_on_expiry_weapon must not be empty"),
                });
            }
            Some(trimmed.to_owned())
        }
        None => None,
    };
    Ok(WeaponTraitsProto {
        weapon_class: match draft.weapon_class.as_deref().unwrap_or("standard") {
            "standard" => rw_types::registry::WeaponClass::Standard,
            "melee" => rw_types::registry::WeaponClass::Melee,
            "lightning" => rw_types::registry::WeaponClass::Lightning,
            "torpedo" => rw_types::registry::WeaponClass::Torpedo,
            other => {
                return Err(ModError::InvalidValue {
                    context: format!("{ctx}.weapon_class"),
                    message: format!("unknown weapon class '{other}'"),
                });
            }
        },
        battery: bake_battery(draft, ctx, kind)?,
        salvo_count: draft.salvo_count,
        min_range: min_range
            .map(|v| rw_types::registry::range_tiles(v, draft.range_in_pixels.unwrap_or_default())),
        shield_pierce_pct: {
            if let Some(pct) = draft.shield_pierce_pct
                && pct > 100
            {
                return Err(ModError::InvalidValue {
                    context: format!("{ctx}.shield_pierce_pct"),
                    message: format!("shield_pierce_pct must be in 0..=100, got {pct}"),
                });
            }
            draft.shield_pierce_pct
        },
        building_damage_mult_pct: draft.building_damage_mult_pct,
        shield_damage_mult_pct: draft.shield_damage_mult_pct,
        deflectable: {
            if draft.deflectable == Some(true) && draft.deflection_cost == Some(0) {
                return Err(ModError::InvalidValue {
                    context: format!("{ctx}.deflection_cost"),
                    message: String::from(
                        "deflectable = true contradicts deflection_cost = 0 (must be >= 1)",
                    ),
                });
            }
            draft.deflectable
        },
        deflection_cost: draft.deflection_cost,
        hits_submerged: draft.hits_submerged,
        hits_submerged_only_when_submerged: draft.hits_submerged_only_when_submerged,
        requires_shooter_in_water: draft.requires_shooter_in_water,
        splash_hits_all_domains: draft.splash_hits_all_domains,
        homing_turn_rate: draft.homing_turn_rate,
        ramped_reload_ticks,
        energy_per_shot,
        energy_per_shot_f32,
        is_lightning: draft.is_lightning,
        is_flame: draft.flame_cone,
        armour_ignore_amount: draft.armour_ignore_amount,
        area_damage_no_falloff: draft.area_damage_no_falloff,
        area_radius_from_edge: draft.area_radius_from_edge,
        secondary_splash_radius: opt_non_neg_f64_to_fixed(
            draft.secondary_splash_radius,
            ctx,
            "secondary_splash_radius",
        )?,
        emitters: draft.emitters.clone(),
        shield_defection_mult_pct: draft.shield_defection_mult_pct,
        splash_damage: draft.splash_damage,
        submerged_target_only: draft.submerged_target_only,
        friendly_fire: draft.friendly_fire,
        target_ground_spread_px: draft.target_ground_spread_px,
        speed_spread: draft.speed_spread,
        tracks_live_target: draft.tracks_live_target,
        auto_retarget_on_dead: draft.auto_retarget_on_dead,
        mount_turn_rate_deg_per_sec: draft.mount_turn_rate_deg_per_sec,
        salvo_stagger_ticks: draft.salvo_stagger_ticks.clone(),
        energy_per_salvo_shot: draft.energy_per_salvo_shot,
        continuous_ramping_beam: draft.continuous_ramping_beam,
        // Baked bounds are normalized to tiles while preserving explicit-field presence.
        range_in_pixels: draft.range_in_pixels.map(|_| false),
        requires_shooter_submerged: draft.requires_shooter_submerged,
        requires_shooter_surfaced: draft.requires_shooter_surfaced,
        warmup_ticks: draft.warmup_ticks,
        split_target_ground_spread_px: draft.split_target_ground_spread_px,
        flight: draft.flight,
        area_hit_underwater_always: draft.area_hit_underwater_always,
        area_domain: draft.area_domain,
        reload_delay_ticks_f32: draft.reload_delay_ticks_f32,
        origin: draft.origin,
        copy_aim_offset: draft.copy_aim_offset,
        spawn_on_expiry_weapon,
        instant_reuse_last: draft.instant_reuse_last,
        instant_reuse_last_change_aim: draft.instant_reuse_last_change_aim,
        move_with_parent: draft.move_with_parent,
        sweep_offset_px: draft.sweep_offset_px,
        sweep_offset_from_target_radius: draft.sweep_offset_from_target_radius,
        sweep_speed: draft.sweep_speed,
    })
}

/// Bakes an [`AbilityDraft`] into a validated [`AbilityProto`].
///
/// # Errors
/// Returns [`ModError::InvalidValue`] on invalid numeric fields.
pub fn bake_ability(id: AbilityId, draft: &AbilityDraft) -> Result<AbilityProto, ModError> {
    let ctx = format!("ability '{}'", draft.code_name);
    check_positive_fields(
        &ctx,
        &[
            ("build_speed_rate", draft.build_speed_rate),
            ("boost_speed_mult", draft.boost_speed_mult),
        ],
    )?;
    check_nonnegative_fields(
        &ctx,
        &[
            (
                "boost_turn_rate_deg_per_tick",
                draft.boost_turn_rate_deg_per_tick,
            ),
            (
                "boost_energy_drain_per_tick",
                draft.boost_energy_drain_per_tick,
            ),
            ("blink_range_tiles", draft.blink_range_tiles),
        ],
    )?;
    if draft.energy_cost < 0 {
        return Err(ModError::InvalidValue {
            context: format!("{ctx}.energy_cost"),
            message: format!("energy_cost must be >= 0, got {}", draft.energy_cost),
        });
    }
    if draft.range < 0.0 {
        return Err(ModError::InvalidValue {
            context: format!("{ctx}.range"),
            message: format!("range must be >= 0, got {}", draft.range),
        });
    }
    let cooldown_ticks = match (draft.cooldown_ticks, draft.cooldown_seconds) {
        (Some(ticks), _) => ticks,
        (None, Some(secs)) => seconds_to_ticks(secs, &format!("{ctx}.cooldown_seconds"))?,
        (None, None) => 300,
    };
    check_opt_non_neg_i32(draft.effect_amount, &ctx, "effect_amount")?;
    if let Some(effect) = draft.effect.as_deref()
        && rw_types::AbilityEffect::parse(effect) == rw_types::AbilityEffect::Unavailable
    {
        return Err(ModError::InvalidValue {
            context: format!("{ctx}.effect"),
            message: format!("unknown effect '{effect}', use 'script' for a scripted action"),
        });
    }
    let range = match draft.blink_range_tiles {
        Some(tiles) => non_neg_f64_to_fixed(f64::from(tiles), &ctx, "blink_range_tiles")?,
        None => rw_types::registry::range_tiles(
            f64_to_fixed(draft.range, &format!("{ctx}.range"))?,
            draft.range_in_pixels,
        ),
    };
    Ok(AbilityProto {
        id,
        code_name: draft.code_name.clone(),
        cooldown_ticks,
        energy_cost: draft.energy_cost,
        range,
        effect: draft.effect.clone(),
        effect_amount: draft.effect_amount,
        effect_radius: opt_non_neg_f64_to_fixed(draft.effect_radius, &ctx, "effect_radius")?,
        shield_damage_mult_pct: draft.shield_damage_mult_pct,
        transform_target: draft.transform_target.clone(),
        build_speed_rate: draft.build_speed_rate,
        boost_speed_mult: draft.boost_speed_mult,
        boost_turn_rate_deg_per_tick: draft.boost_turn_rate_deg_per_tick,
        boost_energy_drain_per_tick: draft.boost_energy_drain_per_tick,
        blink_install_ticks: draft.blink_install_ticks,
        blink_cast_ticks: draft.blink_cast_ticks,
        blink_range_tiles: draft.blink_range_tiles,
        spawn_unit: draft.spawn_unit.clone(),
        spawn_count: draft.spawn_count,
        cast_ticks: draft.cast_ticks,
    })
}

/// Resolves a reference name against `ids_by_name`, supporting exact namespaced keys,
/// short names within `source_mod`, and fallback to `core:<name>` for cross-mod references.
pub(crate) fn resolve_ref<T: Copy>(
    source_mod: &str,
    raw_ref: &str,
    ids_by_name: &BTreeMap<String, T>,
) -> Option<T> {
    if !raw_ref.contains(':') {
        if !source_mod.is_empty() {
            let qualified = format!("{source_mod}:{raw_ref}");
            if let Some(&id) = ids_by_name.get(&qualified) {
                return Some(id);
            }
        }
        let core_qualified = format!("core:{raw_ref}");
        if let Some(&id) = ids_by_name.get(&core_qualified) {
            return Some(id);
        }
    }
    ids_by_name.get(raw_ref).copied()
}

/// Bakes a [`UnitDraft`] into a validated [`UnitProto`] and optional [`BakedTurretInput`] list.
///
/// # Errors
/// Returns [`ModError::InvalidValue`] or [`ModError::BrokenReference`].
pub fn bake_unit(
    id: UnitTypeId,
    draft: &UnitDraft,
    weapon_ids: &BTreeMap<String, WeaponId>,
    ability_ids: &BTreeMap<String, AbilityId>,
) -> Result<(UnitProto, Vec<BakedTurretInput>), ModError> {
    let empty_units = BTreeMap::new();
    bake_unit_with_units(id, draft, &empty_units, weapon_ids, ability_ids)
}

/// Bakes a [`UnitDraft`] with full cross-unit reference resolution (`can_build`, `can_produce`,
/// `upgrade_to`, `revert_to`) into a validated [`UnitProto`] and [`BakedTurretInput`] list.
///
/// # Errors
/// Returns [`ModError::InvalidValue`] or [`ModError::BrokenReference`].
pub fn bake_unit_with_units(
    id: UnitTypeId,
    draft: &UnitDraft,
    unit_ids: &BTreeMap<String, UnitTypeId>,
    weapon_ids: &BTreeMap<String, WeaponId>,
    ability_ids: &BTreeMap<String, AbilityId>,
) -> Result<(UnitProto, Vec<BakedTurretInput>), ModError> {
    let ctx = format!("unit '{}'", draft.code_name);
    validate_unit_basics(draft, &ctx)?;

    let move_domain = parse_move_domain(&draft.move_domain, &format!("{ctx}.move_domain"))?;
    let build_time_ticks = match (draft.build_time_ticks, draft.build_time_seconds) {
        (Some(ticks), _) => ticks,
        (None, Some(secs)) => seconds_to_ticks(secs, &format!("{ctx}.build_time_seconds"))?,
        (None, None) => 300,
    };
    if let Some(deg_s) = draft.turn_rate_deg_per_sec {
        let _ = deg_per_sec_to_turn_rate(deg_s, &format!("{ctx}.turn_rate_deg_per_sec"))?;
    }
    let turn_rate_per_tick = match (draft.turn_rate_per_tick, draft.turn_rate_deg_per_sec) {
        (Some(rate), _) => rate,
        (None, Some(deg_s)) => {
            deg_per_sec_to_turn_rate(deg_s, &format!("{ctx}.turn_rate_deg_per_sec"))?
        }
        (None, None) => 512,
    };

    let mut weapons = Vec::with_capacity(draft.weapons.len());
    for w_ref in &draft.weapons {
        let wid = resolve_ref(&draft.source_mod, w_ref, weapon_ids).ok_or_else(|| {
            ModError::BrokenReference {
                unit: draft.code_name.clone(),
                kind: "weapon",
                target: w_ref.clone(),
            }
        })?;
        weapons.push(wid);
    }

    let mut abilities = Vec::with_capacity(draft.abilities.len());
    for a_ref in &draft.abilities {
        let aid = resolve_ref(&draft.source_mod, a_ref, ability_ids).ok_or_else(|| {
            ModError::BrokenReference {
                unit: draft.code_name.clone(),
                kind: "ability",
                target: a_ref.clone(),
            }
        })?;
        abilities.push(aid);
    }

    let turrets = bake_unit_turrets(draft, &ctx, weapon_ids, &mut weapons)?;
    let mut visual = bake_unit_visual(&draft.visual, move_domain, &ctx)?;
    if visual.sprite.is_none() {
        visual.sprite.clone_from(&draft.sprite);
    }
    let mut traits = bake_unit_traits(draft, &ctx, unit_ids, &weapons, &turrets)?;
    bake_module_weapons(draft, weapon_ids, &mut traits)?;

    let display_name = draft
        .display_name
        .clone()
        .unwrap_or_else(|| draft.code_name.clone());

    let proto = UnitProto {
        id,
        code_name: draft.code_name.clone(),
        display_name,
        move_domain,
        max_hp: draft.max_hp,
        max_shield: draft.max_shield,
        cost_credits: draft.cost_credits,
        build_time_ticks,
        move_speed: f64_to_fixed(draft.move_speed, &format!("{ctx}.move_speed"))?,
        turn_rate_per_tick,
        radius: f64_to_fixed(draft.radius, &format!("{ctx}.radius"))?,
        sight_range: f64_to_fixed(draft.sight_range, &format!("{ctx}.sight_range"))?,
        weapons,
        abilities,
        visual,
        traits,
    };

    Ok((proto, turrets))
}

fn bake_module_weapons(
    draft: &UnitDraft,
    weapons: &BTreeMap<String, WeaponId>,
    traits: &mut UnitTraitsProto,
) -> Result<(), ModError> {
    let resolve = |reference: &str| {
        resolve_ref(&draft.source_mod, reference, weapons).ok_or_else(|| {
            ModError::BrokenReference {
                unit: draft.code_name.clone(),
                kind: "module weapon",
                target: reference.to_owned(),
            }
        })
    };
    for (key, reference) in &draft.module_weapons {
        let kind = rw_types::ModularSlotKind::WEAPON_SLOTS
            .into_iter()
            .find(|k| k.weapon_slot_key() == Some(key.as_str()))
            .ok_or_else(|| ModError::InvalidValue {
                context: format!("{}.module_weapons", draft.code_name),
                message: format!("unknown module weapon slot '{key}'"),
            })?;
        let id = resolve(reference)?;
        traits.module_weapon_ids.insert(kind, id);
    }
    for (&kind, &id) in &traits.module_weapon_ids {
        if let Some((name, _)) = weapons.iter().find(|&(_, &wid)| wid == id) {
            traits.module_weapons.insert(kind, name.clone());
        }
    }
    Ok(())
}

fn validate_unit_basics(draft: &UnitDraft, ctx: &str) -> Result<(), ModError> {
    if draft.max_hp <= 0 {
        return Err(ModError::InvalidValue {
            context: format!("{ctx}.max_hp"),
            message: format!("max_hp must be > 0, got {}", draft.max_hp),
        });
    }
    if draft.max_shield < 0 {
        return Err(ModError::InvalidValue {
            context: format!("{ctx}.max_shield"),
            message: format!("max_shield must be >= 0, got {}", draft.max_shield),
        });
    }
    if draft.cost_credits < 0 {
        return Err(ModError::InvalidValue {
            context: format!("{ctx}.cost_credits"),
            message: format!("cost_credits must be >= 0, got {}", draft.cost_credits),
        });
    }
    if draft.move_speed < 0.0 {
        return Err(ModError::InvalidValue {
            context: format!("{ctx}.move_speed"),
            message: format!("move_speed must be >= 0, got {}", draft.move_speed),
        });
    }
    if let Some(size) = draft.footprint_tiles
        && (size.iter().any(|n| !(1..=32).contains(n))
            || (draft.requires_resource_node == Some(true) && size != [1, 1]))
    {
        return Err(ModError::InvalidValue {
            context: format!("{ctx}.footprint_tiles"),
            message: "expected width and height from 1 to 32, with [1, 1] for deposits".to_owned(),
        });
    }
    let [width, height] = draft.footprint_tiles.unwrap_or([1, 1]);
    if draft
        .footprint_anchor
        .is_some_and(|[x, y]| x >= width || y >= height)
        || draft
            .origin_half_tiles
            .is_some_and(|origin| origin.into_iter().any(|n| n > 2))
        || draft
            .construction_padding
            .is_some_and(|padding| padding.into_iter().any(|n| n > 32))
        || (draft.requires_resource_node == Some(true)
            && (draft.construction_padding.unwrap_or_default() != [0; 4]
                || draft.origin_half_tiles.unwrap_or([1; 2]) != [1; 2]))
    {
        return Err(ModError::InvalidValue {
            context: format!("{ctx}.footprint"),
            message: "anchor must be inside the footprint, half-tile origin in 0..=2 and padding in 0..=32. Resource sites require a centered origin and no padding".to_owned(),
        });
    }
    if f64_to_fixed(draft.radius, &format!("{ctx}.radius"))? <= Fixed::ZERO {
        return Err(ModError::InvalidValue {
            context: format!("{ctx}.radius"),
            message: format!("radius must be > 0, got {}", draft.radius),
        });
    }
    if draft.sight_range < 0.0 {
        return Err(ModError::InvalidValue {
            context: format!("{ctx}.sight_range"),
            message: format!("sight_range must be >= 0, got {}", draft.sight_range),
        });
    }
    Ok(())
}

fn opt_f64_to_fixed(val: Option<f64>, ctx: &str, field: &str) -> Result<Option<Fixed>, ModError> {
    match val {
        Some(v) => Ok(Some(f64_to_fixed(v, &format!("{ctx}.{field}"))?)),
        None => Ok(None),
    }
}

fn non_neg_f64_to_fixed(val: f64, ctx: &str, field: &str) -> Result<Fixed, ModError> {
    if !val.is_finite() || val < 0.0 {
        return Err(ModError::InvalidValue {
            context: format!("{ctx}.{field}"),
            message: format!("{field} must be finite and >= 0, got {val}"),
        });
    }
    f64_to_fixed(val, &format!("{ctx}.{field}"))
}

fn opt_non_neg_f64_to_fixed(
    val: Option<f64>,
    ctx: &str,
    field: &str,
) -> Result<Option<Fixed>, ModError> {
    match val {
        Some(v) => Ok(Some(non_neg_f64_to_fixed(v, ctx, field)?)),
        None => Ok(None),
    }
}

fn check_non_neg_i32(val: i32, ctx: &str, field: &str) -> Result<(), ModError> {
    if val < 0 {
        return Err(ModError::InvalidValue {
            context: format!("{ctx}.{field}"),
            message: format!("{field} must be >= 0, got {val}"),
        });
    }
    Ok(())
}

fn check_opt_non_neg_i32(val: Option<i32>, ctx: &str, field: &str) -> Result<(), ModError> {
    if let Some(v) = val {
        check_non_neg_i32(v, ctx, field)?;
    }
    Ok(())
}

fn check_opt_non_neg_i64(val: Option<i64>, ctx: &str, field: &str) -> Result<(), ModError> {
    if let Some(v) = val
        && v < 0
    {
        return Err(ModError::InvalidValue {
            context: format!("{ctx}.{field}"),
            message: format!("{field} must be >= 0, got {v}"),
        });
    }
    Ok(())
}

fn resolve_unit_ref_list(
    draft: &UnitDraft,
    refs: &[String],
    unit_ids: &BTreeMap<String, UnitTypeId>,
    kind: &'static str,
) -> Result<Vec<UnitTypeId>, ModError> {
    let mut out = Vec::with_capacity(refs.len());
    for raw in refs {
        let uid = resolve_ref(&draft.source_mod, raw, unit_ids).ok_or_else(|| {
            ModError::BrokenReference {
                unit: draft.code_name.clone(),
                kind,
                target: raw.clone(),
            }
        })?;
        out.push(uid);
    }
    Ok(out)
}

type BakedUnitSpecialSpecs = (
    Option<LaserDefenseProto>,
    Option<NukeSpecProto>,
    Option<AntiNukeSpecProto>,
);

#[allow(clippy::too_many_arguments)]
fn validate_strategic_spec(
    context: &str,
    capacity: u8,
    ticks: u32,
    radius: Fixed,
    launch: Fixed,
    limit: Fixed,
    move_height: Option<Fixed>,
    apex: Option<Fixed>,
) -> Result<(), ModError> {
    let invalid = |message: &str| ModError::InvalidValue {
        context: context.to_owned(),
        message: message.to_owned(),
    };
    if capacity == 0 || ticks == 0 {
        return Err(invalid("max_stored and build duration must be positive"));
    }
    if radius <= Fixed::ZERO || launch <= Fixed::ZERO || limit <= Fixed::ZERO {
        return Err(invalid(
            "radius and speeds must be positive at simulation precision",
        ));
    }
    if launch > limit {
        return Err(invalid("launch_speed exceeds the speed limit"));
    }
    if move_height.unwrap_or(Fixed::from_int(4)) > apex.unwrap_or(Fixed::from_ratio(11, 2)) {
        return Err(invalid("move_height exceeds apex"));
    }
    Ok(())
}

#[allow(clippy::too_many_lines)]
fn bake_unit_special_specs(
    draft: &UnitDraft,
    ctx: &str,
) -> Result<BakedUnitSpecialSpecs, ModError> {
    let laser_defense = match &draft.laser_defense {
        Some(ld) => {
            check_finite_fields(
                ctx,
                &[
                    ("laser_defense.offset_x_px", ld.offset_x_px),
                    ("laser_defense.offset_y_px", ld.offset_y_px),
                ],
            )?;
            check_nonnegative_fields(ctx, &[("laser_defense.barrel_px", ld.barrel_px)])?;
            check_opt_non_neg_i64(ld.max_energy_micros, ctx, "laser_defense.max_energy_micros")?;
            check_opt_non_neg_i64(
                ld.energy_per_shot_micros,
                ctx,
                "laser_defense.energy_per_shot_micros",
            )?;
            check_opt_non_neg_i64(
                ld.recharge_per_tick_micros,
                ctx,
                "laser_defense.recharge_per_tick_micros",
            )?;
            Some(LaserDefenseProto {
                radius: non_neg_f64_to_fixed(ld.radius, ctx, "laser_defense.radius")?,
                max_energy: ld.max_energy,
                energy_per_shot: ld.energy_per_shot,
                recharge_per_sec: non_neg_f64_to_fixed(
                    ld.recharge_per_sec,
                    ctx,
                    "laser_defense.recharge_per_sec",
                )?,
                needs_full_recharge: ld.needs_full_recharge,
                max_energy_micros: ld.max_energy_micros,
                energy_per_shot_micros: ld.energy_per_shot_micros,
                recharge_per_tick_micros: ld.recharge_per_tick_micros,
                offset_x_px: ld.offset_x_px,
                offset_y_px: ld.offset_y_px,
                barrel_px: ld.barrel_px,
            })
        }
        None => None,
    };
    let nuke_spec = match &draft.nuke_spec {
        Some(ns) => {
            check_non_neg_i32(ns.build_cost, ctx, "nuke_spec.build_cost")?;
            check_non_neg_i32(ns.core_damage, ctx, "nuke_spec.core_damage")?;
            check_non_neg_i32(ns.splash_damage, ctx, "nuke_spec.splash_damage")?;
            let spec = NukeSpecProto {
                build_cost: ns.build_cost,
                build_ticks: match (ns.build_ticks, ns.build_seconds) {
                    (Some(t), _) => t,
                    (None, Some(s)) => {
                        seconds_to_ticks(s, &format!("{ctx}.nuke_spec.build_seconds"))?
                    }
                    (None, None) => NukeSpecDraft::stock_defaults().build_ticks.unwrap_or(3_333),
                },
                max_stored: ns.max_stored,
                acceleration: opt_non_neg_f64_to_fixed(
                    ns.acceleration,
                    ctx,
                    "nuke_spec.acceleration",
                )?,
                max_speed: opt_non_neg_f64_to_fixed(ns.max_speed, ctx, "nuke_spec.max_speed")?,
                move_height: opt_non_neg_f64_to_fixed(
                    ns.move_height,
                    ctx,
                    "nuke_spec.move_height",
                )?,
                apex: opt_non_neg_f64_to_fixed(ns.apex, ctx, "nuke_spec.apex")?,
                core_damage: ns.core_damage,
                splash_damage: ns.splash_damage,
                splash_radius: non_neg_f64_to_fixed(
                    ns.splash_radius,
                    ctx,
                    "nuke_spec.splash_radius",
                )?,
                launch_speed: non_neg_f64_to_fixed(ns.launch_speed, ctx, "nuke_spec.launch_speed")?,
                min_range: opt_non_neg_f64_to_fixed(ns.min_range, ctx, "nuke_spec.min_range")?,
            };
            validate_strategic_spec(
                &format!("{ctx}.nuke_spec"),
                spec.max_stored,
                spec.build_ticks,
                spec.splash_radius,
                spec.launch_speed,
                spec.max_speed.unwrap_or(spec.launch_speed),
                spec.move_height,
                spec.apex,
            )?;
            Some(spec)
        }
        None => None,
    };
    let anti_nuke_spec = match &draft.anti_nuke_spec {
        Some(an) => {
            check_non_neg_i32(an.build_cost, ctx, "anti_nuke_spec.build_cost")?;
            let spec = AntiNukeSpecProto {
                build_cost: an.build_cost,
                build_ticks: match (an.build_ticks, an.build_seconds) {
                    (Some(t), _) => t,
                    (None, Some(s)) => {
                        seconds_to_ticks(s, &format!("{ctx}.anti_nuke_spec.build_seconds"))?
                    }
                    (None, None) => AntiNukeSpecDraft::stock_defaults()
                        .build_ticks
                        .unwrap_or(1_429),
                },
                max_stored: an.max_stored,
                launch_speed: opt_non_neg_f64_to_fixed(
                    an.launch_speed,
                    ctx,
                    "anti_nuke_spec.launch_speed",
                )?,
                acceleration: opt_non_neg_f64_to_fixed(
                    an.acceleration,
                    ctx,
                    "anti_nuke_spec.acceleration",
                )?,
                move_height: opt_non_neg_f64_to_fixed(
                    an.move_height,
                    ctx,
                    "anti_nuke_spec.move_height",
                )?,
                apex: opt_non_neg_f64_to_fixed(an.apex, ctx, "anti_nuke_spec.apex")?,
                min_height: opt_non_neg_f64_to_fixed(
                    an.min_height,
                    ctx,
                    "anti_nuke_spec.min_height",
                )?,
                intercept_radius: non_neg_f64_to_fixed(
                    an.intercept_radius,
                    ctx,
                    "anti_nuke_spec.intercept_radius",
                )?,
                interceptor_speed: non_neg_f64_to_fixed(
                    an.interceptor_speed,
                    ctx,
                    "anti_nuke_spec.interceptor_speed",
                )?,
                target_intercept_radius: opt_non_neg_f64_to_fixed(
                    an.target_intercept_radius,
                    ctx,
                    "anti_nuke_spec.target_intercept_radius",
                )?,
            };
            validate_strategic_spec(
                &format!("{ctx}.anti_nuke_spec"),
                spec.max_stored,
                spec.build_ticks,
                spec.intercept_radius,
                spec.launch_speed.unwrap_or(spec.interceptor_speed),
                spec.interceptor_speed,
                spec.move_height,
                spec.apex,
            )?;
            Some(spec)
        }
        None => None,
    };
    Ok((laser_defense, nuke_spec, anti_nuke_spec))
}

fn bake_behavior(
    draft: &UnitDraft,
    weapons: &[WeaponId],
    ctx: &str,
) -> Result<Option<rw_types::UnitBehavior>, ModError> {
    use rw_types::UnitBehavior;
    if draft
        .upgrade_rate
        .is_some_and(|v| !(0.000_001..=1.0).contains(&v))
    {
        return Err(ModError::InvalidValue {
            context: format!("{ctx}.upgrade_rate"),
            message: "expected a finite rate in 0.000001..=1".into(),
        });
    }
    let behavior = match (draft.behavior.as_deref(), draft.extraction_milli_hp_per_tick) {
        (None, None) => return Ok(None),
        (Some("standard"), None) => UnitBehavior::Standard,
        (Some("consumed_builder"), None) => UnitBehavior::ConsumedBuilder,
        (Some("nest"), None) => UnitBehavior::Nest,
        (Some("growing_structure"), None) => UnitBehavior::GrowingStructure,
        (Some("detonator"), None) if !weapons.is_empty() => UnitBehavior::Detonator,
        (Some("deposit"), Some(milli_hp_per_tick @ 1..)) => UnitBehavior::Deposit { milli_hp_per_tick },
        _ => return Err(ModError::InvalidValue {
            context: format!("{ctx}.behavior"),
            message: "unknown behavior, unarmed detonator or invalid deposit extraction_milli_hp_per_tick".into(),
        }),
    };
    if (behavior.self_builds() || matches!(behavior, UnitBehavior::Deposit { .. }))
        && draft.is_structure != Some(true)
    {
        return Err(ModError::InvalidValue {
            context: format!("{ctx}.behavior"),
            message: "growth and deposit behaviors require is_structure".into(),
        });
    }
    Ok(Some(behavior))
}

#[allow(clippy::too_many_lines)]
fn bake_unit_traits(
    draft: &UnitDraft,
    ctx: &str,
    unit_ids: &BTreeMap<String, UnitTypeId>,
    weapons: &[WeaponId],
    turrets: &[BakedTurretInput],
) -> Result<UnitTraitsProto, ModError> {
    if draft.tech_level.is_some_and(|v| !(1..=3).contains(&v)) {
        return Err(ModError::InvalidValue {
            context: format!("{ctx}.tech_level"),
            message: String::from("expected a level in 1..=3"),
        });
    }
    let can_build = resolve_unit_ref_list(
        draft,
        draft.can_build.as_deref().unwrap_or_default(),
        unit_ids,
        "can_build",
    )?;
    let can_produce = resolve_unit_ref_list(
        draft,
        draft.can_produce.as_deref().unwrap_or_default(),
        unit_ids,
        "can_produce",
    )?;
    // The effective roster is authoritative. A disabled builder cannot advertise
    // choices, and an empty list must never mean unrestricted construction.
    let can_build_structures = draft.can_build_structures.unwrap_or(!can_build.is_empty());
    if can_build_structures && can_build.is_empty() {
        return Err(ModError::InvalidValue {
            context: format!("{ctx}.can_build_structures"),
            message: "requires a non-empty can_build roster".into(),
        });
    }
    let can_build = if can_build_structures {
        can_build
    } else {
        Vec::new()
    };
    let upgrade_to = resolve_unit_ref_list(draft, &draft.upgrade_to, unit_ids, "upgrade_to")?;
    let revert_to = match draft.revert_to.as_ref() {
        Some(raw) => Some(
            resolve_ref(&draft.source_mod, raw, unit_ids).ok_or_else(|| {
                ModError::BrokenReference {
                    unit: draft.code_name.clone(),
                    kind: "revert_to",
                    target: raw.clone(),
                }
            })?,
        ),
        None => None,
    };
    let mut transport_allowed_domains = Vec::with_capacity(draft.transport_allowed_domains.len());
    for dom in &draft.transport_allowed_domains {
        transport_allowed_domains.push(parse_move_domain(
            dom,
            &format!("{ctx}.transport_allowed_domains"),
        )?);
    }

    let shield_regen_delay_ticks = match (
        draft.shield_regen_delay_ticks,
        draft.shield_regen_delay_seconds,
    ) {
        (Some(t), _) => Some(t),
        (None, Some(s)) => Some(seconds_to_ticks(
            s,
            &format!("{ctx}.shield_regen_delay_seconds"),
        )?),
        (None, None) => None,
    };
    let deploy_ticks = match (draft.deploy_ticks, draft.deploy_seconds) {
        (Some(t), _) => Some(t),
        (None, Some(s)) => Some(seconds_to_ticks(s, &format!("{ctx}.deploy_seconds"))?),
        (None, None) => None,
    };
    let undeploy_ticks = match (draft.undeploy_ticks, draft.undeploy_seconds) {
        (Some(t), _) => Some(t),
        (None, Some(s)) => Some(seconds_to_ticks(s, &format!("{ctx}.undeploy_seconds"))?),
        (None, None) => None,
    };
    let production_speed_mult_pct = match draft.production_speed_mult {
        Some(m) if m.is_finite() && m > 0.0 => {
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "multiplier is checked finite and positive and clamped to u16::MAX"
            )]
            let pct = (m * 100.0).round().clamp(1.0, f64::from(u16::MAX)) as u16;
            Some(pct)
        }
        Some(m) => {
            return Err(ModError::InvalidValue {
                context: format!("{ctx}.production_speed_mult"),
                message: format!("production_speed_mult must be finite and > 0, got {m}"),
            });
        }
        None => None,
    };
    let speed_scale_pct = match draft.speed_scale {
        Some(m) if m.is_finite() && m > 0.0 => {
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "speed_scale is checked finite and positive and clamped to u16::MAX"
            )]
            let pct = (m * 100.0).round().clamp(1.0, f64::from(u16::MAX)) as u16;
            Some(pct)
        }
        Some(m) => {
            return Err(ModError::InvalidValue {
                context: format!("{ctx}.speed_scale"),
                message: format!("speed_scale must be finite and > 0, got {m}"),
            });
        }
        None => None,
    };

    let (laser_defense, nuke_spec, anti_nuke_spec) = bake_unit_special_specs(draft, ctx)?;

    let baked_turrets = turrets
        .iter()
        .map(|t| {
            let weapon_index = weapons.iter().position(|w| *w == t.weapon).unwrap_or(0);
            let arc_degrees = if t.arc_half_angle >= 32_768 {
                None
            } else {
                let deg = (u32::from(t.arc_half_angle).saturating_mul(720) + 32_768) / 65_536;
                Some(u16::try_from(deg.min(360)).unwrap_or(360))
            };
            BakedTurretProto {
                name: t.name.clone(),
                offset_x: t.offset.x,
                offset_y: t.offset.y,
                barrel_length: t.recoil_distance,
                turn_rate_per_tick: t.turn_rate_per_tick,
                weapon_index,
                arc_degrees,
                idle_angle_deg: t.idle_angle_deg,
                turret_sprite: t.turret_sprite.clone(),
                warmup_ticks: t.warmup_ticks,
                parent: t.parent.clone(),
                firing_arc_deg: t.firing_arc_deg,
                link_reload_with: t.link_reload_with,
                link_delay_master: t.link_delay_master,
                warmup_calldown_pct: t.warmup_calldown_pct,
                warmup_no_reset: t.warmup_no_reset,
                offset_fwd_tiles: t.offset_fwd_tiles,
                offset_lat_tiles: t.offset_lat_tiles,
                applies_deployed_range_bonus: t.applies_deployed_range_bonus,
                limiting_range_px: t.limiting_range_px,
                limiting_min_range_px: t.limiting_min_range_px,
                can_attack_not_touching_water: t.can_attack_not_touching_water,
                can_shoot: t.can_shoot,
                slave: t.slave,
                turn_accel_deg: t.turn_accel_deg,
                turn_decel_deg: t.turn_decel_deg,
                recoil_offset_px: t.recoil_offset_px,
                recoil_out_ticks: t.recoil_out_ticks,
                recoil_return_ticks: t.recoil_return_ticks,
                barrel_x_px: t.barrel_x_px,
                barrel_y_px: t.barrel_y_px,
                barrel_odd_dx_px: t.barrel_odd_dx_px,
                barrel_height_px: t.barrel_height_px,
                y_axis_scaling: t.y_axis_scaling,
                warmup_shoot_delay_transfer: t.warmup_shoot_delay_transfer,
                warmup_calldown_rate: t.warmup_calldown_rate,
                reload_delay_ticks_f32: t.reload_delay_ticks_f32,
                deployed_delay_ticks_f32: t.deployed_delay_ticks_f32,
                aim_offset_spread: t.aim_offset_spread,
                is_main_nano_turret: t.is_main_nano_turret,
                submerged_weapon_index: t
                    .submerged_weapon
                    .and_then(|sw| weapons.iter().position(|w| *w == sw)),
            }
        })
        .collect();

    check_positive_fields(
        ctx,
        &[
            ("direct_build_time_seconds", draft.direct_build_time_seconds),
            ("ui_target_radius_px", draft.ui_target_radius_px),
        ],
    )?;
    let ai_upgrade_priority = match draft.ai_upgrade_priority {
        None => None,
        Some(v) if v.to_bits() == (-1.0_f32).to_bits() => None,
        Some(v) if v.is_finite() && (0.0..=1.0).contains(&v) => Some(v * 100.0),
        Some(v) => {
            return Err(ModError::InvalidValue {
                context: format!("{ctx}.ai_upgrade_priority"),
                message: format!("expected a value in 0.0..=1.0 or -1.0 for default, got {v}"),
            });
        }
    };
    if let Some(melee_range) = draft.melee_engage_range_px {
        if !melee_range.is_finite() || melee_range < 0.0 {
            return Err(ModError::InvalidValue {
                context: format!("{ctx}.melee_engage_range_px"),
                message: format!("expected finite value >= 0.0, got {melee_range}"),
            });
        }
        if draft.is_melee != Some(true) {
            return Err(ModError::InvalidValue {
                context: format!("{ctx}.melee_engage_range_px"),
                message: String::from("melee_engage_range_px requires is_melee = true"),
            });
        }
    }
    check_nonnegative_fields(
        ctx,
        &[
            ("max_attack_range_px", draft.max_attack_range_px),
            ("move_acceleration", draft.move_acceleration),
            ("move_deceleration", draft.move_deceleration),
        ],
    )?;
    check_finite_fields(
        ctx,
        &[
            ("target_height", draft.target_height),
            ("display_height", draft.display_height),
            ("contact_mass", draft.contact_mass),
        ],
    )?;
    if draft
        .contact_mass
        .is_some_and(|mass| !(0.001..=4_294_967.0).contains(&mass))
    {
        return Err(ModError::InvalidValue {
            context: format!("{ctx}.contact_mass"),
            message: String::from("contact_mass must be between 0.001 and 4294967 thousand units"),
        });
    }
    if let Some(model) = draft.dive_model.as_deref()
        && !matches!(
            model,
            "none" | "submarine" | "nautilus" | "amphibious_jet" | "submerged_only"
        )
    {
        return Err(ModError::InvalidValue {
            context: format!("{ctx}.dive_model"),
            message: format!("unsupported dive model '{model}'"),
        });
    }
    if let Some(branch) = draft.extractor_branch.as_deref()
        && !matches!(branch, "standard" | "overclocked" | "reinforced")
    {
        return Err(ModError::InvalidValue {
            context: format!("{ctx}.extractor_branch"),
            message: format!("unsupported extractor branch '{branch}'"),
        });
    }
    let steering_model = match draft.steering_model.as_deref() {
        None => None,
        Some("standard") => Some(rw_types::SteeringModel::Standard),
        Some("tracked") => Some(rw_types::SteeringModel::Tracked),
        Some("heavy_tracked") => Some(rw_types::SteeringModel::HeavyTracked),
        Some("boarding") => Some(rw_types::SteeringModel::Boarding),
        Some("sliding_aircraft") => Some(rw_types::SteeringModel::SlidingAircraft),
        Some(other) => {
            return Err(ModError::InvalidValue {
                context: format!("{ctx}.steering_model"),
                message: format!("unknown steering_model '{other}'"),
            });
        }
    };
    check_opt_non_neg_i32(draft.declared_price, ctx, "declared_price")?;
    check_opt_non_neg_i32(draft.cumulative_cost, ctx, "cumulative_cost")?;
    check_opt_non_neg_i32(draft.deployed_max_shield, ctx, "deployed_max_shield")?;
    check_non_neg_i32(draft.armour, ctx, "armour")?;
    check_opt_non_neg_i32(
        draft.armour_min_damage_to_keep,
        ctx,
        "armour_min_damage_to_keep",
    )?;
    check_opt_non_neg_i32(draft.death_explosion_damage, ctx, "death_explosion_damage")?;
    check_opt_non_neg_i32(draft.nuke_on_death_damage, ctx, "nuke_on_death_damage")?;
    if let Some(cap) = draft.max_damage_per_hit
        && cap <= 0
    {
        return Err(ModError::InvalidValue {
            context: format!("{ctx}.max_damage_per_hit"),
            message: format!("max_damage_per_hit must be > 0, got {cap}"),
        });
    }

    if let Some(ref role) = draft.role
        && !matches!(
            role.as_str(),
            "command_center"
                | "extractor"
                | "fabricator"
                | "factory"
                | "builder"
                | "repair_bay"
                | "turret"
                | "laser_defense"
                | "radar"
                | "transport"
                | "nuke_silo"
                | "anti_nuke"
                | "combat"
        )
    {
        return Err(ModError::InvalidValue {
            context: format!("{ctx}.role"),
            message: format!("unknown unit role '{role}'"),
        });
    }

    if let Some(pct) = draft.revert_refund_pct
        && pct > 100
    {
        return Err(ModError::InvalidValue {
            context: format!("{ctx}.revert_refund_pct"),
            message: format!("revert_refund_pct must be in 0..=100, got {pct}"),
        });
    }
    if let Some(pct) = draft.sell_refund_pct
        && pct > 100
    {
        return Err(ModError::InvalidValue {
            context: format!("{ctx}.sell_refund_pct"),
            message: format!("sell_refund_pct must be in 0..=100, got {pct}"),
        });
    }
    if let Some(tier) = draft.tech_tier
        && !(1..=4).contains(&tier)
    {
        return Err(ModError::InvalidValue {
            context: format!("{ctx}.tech_tier"),
            message: format!("tech_tier must be in 1..=4, got {tier}"),
        });
    }
    check_opt_non_neg_i32(draft.reclaim_price, ctx, "reclaim_price")?;
    check_opt_non_neg_i32(draft.revert_refund, ctx, "revert_refund")?;

    Ok(UnitTraitsProto {
        behavior: bake_behavior(draft, weapons, ctx)?,
        upgrade_rate: draft.upgrade_rate,
        role: draft.role.clone(),
        is_structure: draft.is_structure,
        requires_resource_node: draft.requires_resource_node,
        footprint_tiles: draft.footprint_tiles,
        footprint_anchor: draft.footprint_anchor,
        origin_half_tiles: draft.origin_half_tiles,
        construction_padding: draft.construction_padding,
        income_per_sec: draft.income_per_sec,
        cumulative_cost: draft.cumulative_cost,
        declared_price: draft.declared_price,
        can_build,
        can_produce,
        upgrade_to,
        revert_to,
        revert_refund_pct: draft.revert_refund_pct,
        build_power: draft.build_power,
        build_power_pct: match draft.build_power_pct {
            Some(pct) if (1..=10_000).contains(&pct) => Some(pct),
            Some(pct) => {
                return Err(ModError::InvalidValue {
                    context: format!("{ctx}.build_power_pct"),
                    message: format!("build_power_pct must be within 1..=10000, got {pct}"),
                });
            }
            None => None,
        },
        build_range: opt_non_neg_f64_to_fixed(draft.build_range, ctx, "build_range")?,
        can_reclaim: draft.can_reclaim,
        can_build_nuke: draft.can_build_nuke,
        repair_per_sec: opt_non_neg_f64_to_fixed(draft.repair_per_sec, ctx, "repair_per_sec")?,
        self_repair_per_sec: opt_non_neg_f64_to_fixed(
            draft.self_repair_per_sec,
            ctx,
            "self_repair_per_sec",
        )?,
        shield_regen_per_sec: opt_non_neg_f64_to_fixed(
            draft.shield_regen_per_sec,
            ctx,
            "shield_regen_per_sec",
        )?,
        shield_regen_delay_ticks,
        max_energy: opt_non_neg_f64_to_fixed(draft.max_energy, ctx, "max_energy")?,
        energy_regen_per_sec: opt_f64_to_fixed(draft.energy_regen, ctx, "energy_regen")?,
        energy_needs_full_recharge: draft.needs_full_recharge,
        production_speed_mult_pct,
        embark_on_produce: draft.embark_on_produce,
        over_cliff: draft.over_cliff,
        can_submerge: draft.can_submerge,
        starts_submerged: draft.starts_submerged,
        submerged_only: draft.submerged_only,
        water_move_speed: opt_non_neg_f64_to_fixed(draft.water_speed, ctx, "water_speed")?,
        submerged_move_speed: opt_non_neg_f64_to_fixed(
            draft.submerged_speed,
            ctx,
            "submerged_speed",
        )?,
        submerged_range_override: opt_non_neg_f64_to_fixed(
            draft.submerged_range,
            ctx,
            "submerged_range",
        )?,
        transport_capacity: draft.transport_capacity,
        transport_slot_cost: draft.transport_slot_cost,
        transport_allowed_domains,
        kill_passengers_on_death: draft.kill_passengers_on_death,
        passenger_heal_per_sec: opt_non_neg_f64_to_fixed(
            draft.passenger_heal_per_sec,
            ctx,
            "passenger_heal_per_sec",
        )?,
        is_stealth: draft.stealth,
        detects_stealth_range: opt_non_neg_f64_to_fixed(
            draft.detects_stealth_range,
            ctx,
            "detects_stealth_range",
        )?,
        radar_range: opt_non_neg_f64_to_fixed(draft.radar_range, ctx, "radar_range")?,
        can_deploy: draft.can_deploy,
        deploy_ticks,
        undeploy_ticks,
        deployed_max_shield: draft.deployed_max_shield,
        deployed_range_bonus: opt_f64_to_fixed(
            draft.deployed_range_bonus,
            ctx,
            "deployed_range_bonus",
        )?,
        deployed_reload_mult_pct: draft.deployed_reload_mult_pct,
        nuke_on_death: draft.nuke_on_death,
        auto_repair_aura: draft.auto_repair_aura,
        max_module_slots: draft.max_module_slots,
        tech_tier: draft.tech_tier,
        sell_refund_pct: draft.sell_refund_pct,
        is_fixed_wing: draft.is_fixed_wing,
        has_rotor: draft.has_rotor,
        is_bomber_overflight: draft.is_bomber_overflight,
        speed_scale_pct,
        starter_unit_only: draft.starter_unit_only,
        laser_defense,
        nuke_spec,
        anti_nuke_spec,
        turrets: baked_turrets,
        armour: draft.armour,
        armour_min_damage_to_keep: draft.armour_min_damage_to_keep,
        can_build_structures: draft.can_build_structures.or_else(|| {
            draft
                .can_build
                .as_ref()
                .is_some_and(Vec::is_empty)
                .then_some(false)
        }),
        death_explosion_damage: draft.death_explosion_damage,
        death_explosion_radius: opt_non_neg_f64_to_fixed(
            draft.death_explosion_radius,
            ctx,
            "death_explosion_radius",
        )?,
        death_explosion_friendly_fire: draft.death_explosion_friendly_fire,
        nuke_on_death_damage: draft.nuke_on_death_damage,
        nuke_on_death_radius: opt_non_neg_f64_to_fixed(
            draft.nuke_on_death_radius,
            ctx,
            "nuke_on_death_radius",
        )?,
        nuke_on_death_disable_when_no_nuke: draft.nuke_on_death_disable_when_no_nuke,
        energy_regen_when_recharging_per_sec: opt_non_neg_f64_to_fixed(
            draft.energy_regen_when_recharging_per_sec,
            ctx,
            "energy_regen_when_recharging_per_sec",
        )?,
        energy_decay_kills_unit: draft.energy_decay_kills_unit,
        deployed_shield_regen_per_sec: opt_non_neg_f64_to_fixed(
            draft.deployed_shield_regen_per_sec,
            ctx,
            "deployed_shield_regen_per_sec",
        )?,
        laser_defense_only_when_deployed: draft.laser_defense_only_when_deployed,
        can_attack_land_while_flying: draft.can_attack_land_while_flying,
        sandbox_only: draft.sandbox_only,
        max_damage_per_hit: draft.max_damage_per_hit,
        land_on_ground: draft.land_on_ground,
        show_in_editor: draft.show_in_editor,
        tech_level: draft.tech_level,
        reclaim_price: draft.reclaim_price,
        extractor_branch: draft.extractor_branch.clone(),
        direct_build_time_seconds: draft.direct_build_time_seconds,
        revert_refund: draft.revert_refund,
        is_builder_for_victory: draft.is_builder_for_victory,
        can_force_nano_build: draft.can_force_nano_build,
        produces_deployed: draft.produces_deployed,
        move_acceleration: draft.move_acceleration,
        move_deceleration: draft.move_deceleration,
        target_height: draft.target_height,
        steering_model,
        contact_mass: draft.contact_mass,
        extra_exit_ticks: draft.extra_exit_ticks,
        vertical_flight: draft.vertical_flight,
        display_height: draft.display_height,
        move_sliding_mode: draft.move_sliding_mode,
        dive_model: draft.dive_model.clone(),
        requires_liftoff_before_move: draft.requires_liftoff_before_move,
        starts_landed_over_land: draft.starts_landed_over_land,
        module_weapons: BTreeMap::new(),
        module_weapon_ids: BTreeMap::new(),
        production_time_ticks: draft.production_time_ticks,
        revert_ticks: draft.revert_ticks,
        force_nano_build_units: draft
            .force_nano_build_units
            .as_deref()
            .map(|refs| resolve_unit_ref_list(draft, refs, unit_ids, "force_nano_build_units"))
            .transpose()?,
        produces_deployed_units: draft
            .produces_deployed_units
            .as_deref()
            .map(|refs| resolve_unit_ref_list(draft, refs, unit_ids, "produces_deployed_units"))
            .transpose()?,
        reclaim_power_pct: draft.reclaim_power_pct,
        nano_warmup_ticks: draft.nano_warmup_ticks,
        nano_requires_body_alignment: draft.nano_requires_body_alignment,
        deployed_build_power: draft.deployed_build_power,
        deployed_build_range: opt_non_neg_f64_to_fixed(
            draft.deployed_build_range,
            ctx,
            "deployed_build_range",
        )?,
        deployed_repair_per_sec: opt_non_neg_f64_to_fixed(
            draft.deployed_repair_per_sec,
            ctx,
            "deployed_repair_per_sec",
        )?,
        deployed_radius: opt_non_neg_f64_to_fixed(draft.deployed_radius, ctx, "deployed_radius")?,
        deploy_uses_factory_speed: draft.deploy_uses_factory_speed,
        sight_range_while_not_built: opt_non_neg_f64_to_fixed(
            draft.sight_range_while_not_built,
            ctx,
            "sight_range_while_not_built",
        )?,
        laser_defense_cooldown_ticks: draft.laser_defense_cooldown_ticks,
        laser_defense_recharge_ticks: draft.laser_defense_recharge_ticks,
        transport_requires_water: draft.transport_requires_water,
        transport_forbids_water_unload: draft.transport_forbids_water_unload,
        embark_on_produce_when_submerged: draft.embark_on_produce_when_submerged,
        auto_dives_on_spawn: draft.auto_dives_on_spawn,
        water_turn_rate_per_tick: draft
            .water_turn_rate_deg_per_sec
            .map(|v| deg_per_sec_to_turn_rate(v, &format!("{ctx}.water_turn_rate_deg_per_sec")))
            .transpose()?,
        submerged_turn_rate_per_tick: draft
            .submerged_turn_rate_deg_per_sec
            .map(|v| deg_per_sec_to_turn_rate(v, &format!("{ctx}.submerged_turn_rate_deg_per_sec")))
            .transpose()?,
        lateral_drag_q8: draft.lateral_drag_q8,
        min_airspeed_ratio_q8: draft.min_airspeed_ratio_q8,
        #[expect(
            clippy::cast_possible_truncation,
            reason = "hull turn rate in degrees per tick is stored as binary32"
        )]
        turn_rate_deg_per_tick: if draft.turn_rate_per_tick.is_some() {
            None
        } else {
            draft.turn_rate_deg_per_sec.map(|v| (v / 60.0) as f32)
        },
        max_attack_range_px: draft.max_attack_range_px,
        is_melee: draft.is_melee,
        builtin_building_contact: draft.builtin_building_contact,
        turret_multi_targeting: draft.turret_multi_targeting,
        is_fixed_firing: draft.is_fixed_firing,
        advance_rng_on_discharge: draft.advance_rng_on_discharge,
        advance_rng_on_projectile: draft.advance_rng_on_projectile,
        can_attack_not_touching_water: draft.can_attack_not_touching_water,
        death_explosion_expand_ticks: draft.death_explosion_expand_ticks,
        ui_target_radius_px: draft.ui_target_radius_px,
        ai_upgrade_priority,
        melee_engage_range_px: draft.melee_engage_range_px,
        cargo_tags: draft.cargo_tags.clone(),
        cargo_policy: draft.cargo_policy.clone(),
        submerged_cargo_policy: draft.submerged_cargo_policy.clone(),
    })
}

// Preserve public indices and shot order. Acyclic forward parents (e.g. a
// child mount declared before its non-shooting base pivot) are permitted here
// and evaluated in topological parent-before-child order by the simulation.
fn validate_mount_graph(mounts: &[TurretDraft], ctx: &str) -> Result<(), ModError> {
    let mut names = BTreeMap::new();
    let invalid = |i: usize, field: &str, message: String| ModError::InvalidValue {
        context: format!("{ctx}.turrets[{i}].{field}"),
        message,
    };
    for (i, mount) in mounts.iter().enumerate() {
        if mount.name.trim().is_empty() || names.insert(mount.name.as_str(), i).is_some() {
            return Err(invalid(
                i,
                "name",
                format!("expected a unique non-empty name, got '{}'", mount.name),
            ));
        }
    }
    for (i, mount) in mounts.iter().enumerate() {
        if let Some(parent) = &mount.parent {
            let Some(&index) = names.get(parent.as_str()) else {
                return Err(invalid(i, "parent", format!("unknown turret '{parent}'")));
            };
            if index == i {
                return Err(invalid(
                    i,
                    "parent",
                    format!("turret '{}' cannot parent itself", mount.name),
                ));
            }
            let mut cur = index;
            let mut steps = 0_usize;
            while let Some(next_name) = mounts.get(cur).and_then(|m| m.parent.as_deref()) {
                steps += 1;
                if steps > mounts.len() {
                    return Err(invalid(
                        i,
                        "parent",
                        format!("cyclic turret parent chain involving '{}'", mount.name),
                    ));
                }
                let Some(&next_idx) = names.get(next_name) else {
                    break;
                };
                if next_idx == i {
                    return Err(invalid(
                        i,
                        "parent",
                        format!("cyclic turret parent chain involving '{}'", mount.name),
                    ));
                }
                cur = next_idx;
            }
        }
        for (field, link) in [
            ("link_reload_with", mount.link_reload_with),
            ("link_delay_master", mount.link_delay_master),
        ] {
            if let Some(index) = link
                && (index == i || index >= mounts.len())
            {
                return Err(invalid(
                    i,
                    field,
                    format!(
                        "expected another turret index in 0..{}, got {index}",
                        mounts.len()
                    ),
                ));
            }
        }
    }
    // Reload sharing may be reciprocal. Delay masters must terminate at a
    // free-running mount. Walk iteratively so long chains cannot overflow.
    let mut seen = vec![None; mounts.len()];
    for start in 0..mounts.len() {
        let mut current = Some(start);
        while let Some(i) = current {
            if let Some(root) = seen[i] {
                if root == start {
                    return Err(invalid(
                        i,
                        "link_delay_master",
                        "cycle in firing delay dependencies".into(),
                    ));
                }
                break;
            }
            seen[i] = Some(start);
            current = mounts[i].link_delay_master;
        }
    }
    Ok(())
}

#[expect(
    clippy::too_many_lines,
    reason = "validates and bakes all declarative TurretDraft fields into BakedTurretInput"
)]
fn bake_unit_turrets(
    draft: &UnitDraft,
    ctx: &str,
    weapon_ids: &BTreeMap<String, WeaponId>,
    unit_weapons: &mut Vec<WeaponId>,
) -> Result<Vec<BakedTurretInput>, ModError> {
    validate_mount_graph(&draft.turrets, ctx)?;
    let mut turrets = Vec::with_capacity(draft.turrets.len());
    for turret in &draft.turrets {
        let t_ctx = format!("{ctx}.turrets['{}']", turret.name);
        let wid =
            if turret.can_shoot == Some(false) && turret.weapon.trim().is_empty() {
                WeaponId(0)
            } else {
                let resolved = resolve_ref(&draft.source_mod, &turret.weapon, weapon_ids)
                    .ok_or_else(|| ModError::BrokenReference {
                        unit: draft.code_name.clone(),
                        kind: "weapon",
                        target: turret.weapon.clone(),
                    })?;
                if !unit_weapons.contains(&resolved) {
                    unit_weapons.push(resolved);
                }
                resolved
            };
        let submerged_wid = if let Some(ref sw) = turret.submerged_weapon {
            let resolved = resolve_ref(&draft.source_mod, sw, weapon_ids).ok_or_else(|| {
                ModError::BrokenReference {
                    unit: draft.code_name.clone(),
                    kind: "weapon",
                    target: sw.clone(),
                }
            })?;
            if !unit_weapons.contains(&resolved) {
                unit_weapons.push(resolved);
            }
            Some(resolved)
        } else {
            None
        };
        check_finite_fields(
            &t_ctx,
            &[
                ("firing_arc_deg", turret.firing_arc_deg),
                ("offset_fwd_tiles", turret.offset_fwd_tiles),
                ("offset_lat_tiles", turret.offset_lat_tiles),
                ("recoil_offset_px", turret.recoil_offset_px),
                ("barrel_x_px", turret.barrel_x_px),
                ("barrel_y_px", turret.barrel_y_px),
                ("barrel_odd_dx_px", turret.barrel_odd_dx_px),
                ("barrel_height_px", turret.barrel_height_px),
            ],
        )?;
        check_positive_fields(&t_ctx, &[("y_axis_scaling", turret.y_axis_scaling)])?;
        check_nonnegative_fields(
            &t_ctx,
            &[
                ("limiting_range_px", turret.limiting_range_px),
                ("limiting_min_range_px", turret.limiting_min_range_px),
                ("turn_accel_deg", turret.turn_accel_deg),
                ("turn_decel_deg", turret.turn_decel_deg),
                ("recoil_out_ticks", turret.recoil_out_ticks),
                ("recoil_return_ticks", turret.recoil_return_ticks),
                (
                    "warmup_shoot_delay_transfer",
                    turret.warmup_shoot_delay_transfer,
                ),
                ("warmup_calldown_rate", turret.warmup_calldown_rate),
                ("reload_delay_ticks_f32", turret.reload_delay_ticks_f32),
                ("deployed_delay_ticks_f32", turret.deployed_delay_ticks_f32),
                ("aim_offset_spread", turret.aim_offset_spread),
            ],
        )?;
        if let Some(degrees) = turret.firing_arc_deg {
            arc_degrees_to_half_angle(f64::from(degrees), &format!("{t_ctx}.firing_arc_deg"))?;
        }
        // The public registry currently stores whole degrees. Do not silently
        // turn a narrow traverse arc into a locked mount or a wider arc.
        if turret.arc_degrees.fract() != 0.0 {
            return Err(ModError::InvalidValue {
                context: format!("{t_ctx}.arc_degrees"),
                message: "expected whole degrees in 0..=360".into(),
            });
        }
        let warmup_ticks = match (turret.warmup_ticks, turret.warmup_seconds) {
            (None, Some(seconds)) => {
                let context = format!("{t_ctx}.warmup_seconds");
                let ticks = seconds_to_ticks(seconds, &context)?;
                Some(u16::try_from(ticks).map_err(|_| ModError::InvalidValue {
                    context,
                    message: format!("warmup exceeds {} ticks", u16::MAX),
                })?)
            }
            (ticks, _) => ticks,
        };
        if let Some(pct) = turret.warmup_calldown_pct
            && pct > 10_000
        {
            return Err(ModError::InvalidValue {
                context: format!("{t_ctx}.warmup_calldown_pct"),
                message: format!("warmup_calldown_pct must be <= 10000, got {pct}"),
            });
        }
        if !(-360..=360).contains(&turret.idle_angle_deg) {
            return Err(ModError::InvalidValue {
                context: format!("{t_ctx}.idle_angle_deg"),
                message: format!(
                    "idle_angle_deg must be in [-360, 360] degrees, got {}",
                    turret.idle_angle_deg
                ),
            });
        }
        #[expect(
            clippy::cast_precision_loss,
            reason = "mount delays use single precision"
        )]
        let reload_delay_ticks_f32 = match (
            turret.reload_delay_ticks_f32,
            turret.reload_ticks,
            turret.reload_seconds,
        ) {
            (Some(precise), _, _) => Some(precise),
            (None, Some(ticks), _) => Some(ticks as f32),
            (None, None, Some(seconds)) => {
                Some(seconds_to_ticks(seconds, &format!("{t_ctx}.reload_seconds"))? as f32)
            }
            (None, None, None) => None,
        };
        turrets.push(BakedTurretInput {
            name: turret.name.clone(),
            parent: turret.parent.clone(),
            offset: Vec2Fx::new(
                f64_to_fixed(turret.offset_x, &format!("{t_ctx}.offset_x"))?,
                f64_to_fixed(turret.offset_y, &format!("{t_ctx}.offset_y"))?,
            ),
            weapon: wid,
            arc_half_angle: arc_degrees_to_half_angle(
                turret.arc_degrees,
                &format!("{t_ctx}.arc_degrees"),
            )?,
            idle_angle_deg: turret.idle_angle_deg,
            turn_rate_per_tick: deg_per_sec_to_turn_rate(
                turret.turn_rate_deg_per_sec,
                &format!("{t_ctx}.turn_rate_deg_per_sec"),
            )?,
            warmup_ticks,
            recoil_distance: non_neg_f64_to_fixed(
                turret.recoil_distance,
                &t_ctx,
                "recoil_distance",
            )?,
            turret_sprite: turret.turret_sprite.clone(),
            firing_arc_deg: turret.firing_arc_deg,
            link_reload_with: turret.link_reload_with,
            link_delay_master: turret.link_delay_master,
            warmup_calldown_pct: turret.warmup_calldown_pct,
            warmup_no_reset: turret.warmup_no_reset,
            offset_fwd_tiles: turret.offset_fwd_tiles,
            offset_lat_tiles: turret.offset_lat_tiles,
            applies_deployed_range_bonus: turret.applies_deployed_range_bonus,
            limiting_range_px: turret.limiting_range_px,
            limiting_min_range_px: turret.limiting_min_range_px,
            can_attack_not_touching_water: turret.can_attack_not_touching_water,
            can_shoot: turret.can_shoot,
            slave: turret.slave,
            turn_accel_deg: turret.turn_accel_deg,
            turn_decel_deg: turret.turn_decel_deg,
            recoil_offset_px: turret.recoil_offset_px,
            recoil_out_ticks: turret.recoil_out_ticks,
            recoil_return_ticks: turret.recoil_return_ticks,
            barrel_x_px: turret.barrel_x_px,
            barrel_y_px: turret.barrel_y_px,
            barrel_odd_dx_px: turret.barrel_odd_dx_px,
            barrel_height_px: turret.barrel_height_px,
            y_axis_scaling: turret.y_axis_scaling,
            warmup_shoot_delay_transfer: turret.warmup_shoot_delay_transfer,
            warmup_calldown_rate: turret.warmup_calldown_rate,
            reload_delay_ticks_f32,
            deployed_delay_ticks_f32: turret.deployed_delay_ticks_f32,
            aim_offset_spread: turret.aim_offset_spread,
            is_main_nano_turret: turret.is_main_nano_turret,
            submerged_weapon: submerged_wid,
        });
    }
    Ok(turrets)
}

fn bake_unit_visual(
    draft: &UnitVisualDraft,
    move_domain: MoveDomain,
    ctx: &str,
) -> Result<UnitVisualProto, ModError> {
    let default_silhouette = match move_domain {
        MoveDomain::Land | MoveDomain::Amphibious => ChassisSilhouette::TrackedHull,
        MoveDomain::Naval => ChassisSilhouette::NavalDestroyer,
        MoveDomain::Hover => ChassisSilhouette::HoverSkirt,
        MoveDomain::Air => ChassisSilhouette::GunshipRotor,
    };
    let default_icon = match move_domain {
        MoveDomain::Land | MoveDomain::Amphibious | MoveDomain::Hover => StrategicIcon::Tank,
        MoveDomain::Naval => StrategicIcon::NavalSurface,
        MoveDomain::Air => StrategicIcon::AirFighter,
    };
    let silhouette = match &draft.silhouette {
        Some(s) => parse_silhouette(s, &format!("{ctx}.visual.silhouette"))?,
        None => default_silhouette,
    };
    let primary_gunmetal = match &draft.primary_gunmetal {
        Some(c) => parse_color_draft(c, &format!("{ctx}.visual.primary_gunmetal"))?,
        None => Rgba8::from_rgb(0x1E, 0x24, 0x30),
    };
    let secondary_plate = match &draft.secondary_plate {
        Some(c) => parse_color_draft(c, &format!("{ctx}.visual.secondary_plate"))?,
        None => Rgba8::from_rgb(0x2F, 0x38, 0x4A),
    };
    let neon_accent = match &draft.neon_accent {
        Some(c) => parse_color_draft(c, &format!("{ctx}.visual.neon_accent"))?,
        None => CYBERPUNK_HUD.accent_cyan,
    };
    let emissive_intensity = f64_to_fixed(
        draft.emissive_intensity.unwrap_or(1.0),
        &format!("{ctx}.visual.emissive_intensity"),
    )?;
    let trail_style = match &draft.trail_style {
        Some(s) => parse_trail_style(s, &format!("{ctx}.visual.trail_style"))?,
        None => TrailStyle::None,
    };
    let strategic_icon = match &draft.strategic_icon {
        Some(s) => parse_strategic_icon(s, &format!("{ctx}.visual.strategic_icon"))?,
        None => default_icon,
    };
    let raw_scale = draft.scale.unwrap_or(1.0);
    if !raw_scale.is_finite() || raw_scale <= 0.0 {
        return Err(ModError::InvalidValue {
            context: format!("{ctx}.visual.scale"),
            message: format!("scale must be finite and > 0, got {raw_scale}"),
        });
    }
    let scale = f64_to_fixed(raw_scale, &format!("{ctx}.visual.scale"))?;
    if scale <= Fixed::ZERO {
        return Err(ModError::InvalidValue {
            context: format!("{ctx}.visual.scale"),
            message: format!("scale must be > 0 at fixed-point precision, got {raw_scale}"),
        });
    }

    Ok(UnitVisualProto {
        silhouette,
        primary_gunmetal,
        secondary_plate,
        neon_accent,
        emissive_intensity,
        trail_style,
        strategic_icon,
        scale,
        sprite: draft.sprite.clone(),
    })
}

/// Bakes a [`GameModeDraft`] into a validated [`GameModeProto`].
///
/// # Errors
/// Returns [`ModError::InvalidValue`] if constraints like player count or tech cap are invalid.
pub fn bake_game_mode(draft: &GameModeDraft) -> Result<GameModeProto, ModError> {
    let ctx = format!("game_mode '{}'", draft.code_name);
    if draft.starting_credits < 0 {
        return Err(ModError::InvalidValue {
            context: format!("{ctx}.starting_credits"),
            message: format!(
                "starting_credits must be >= 0, got {}",
                draft.starting_credits
            ),
        });
    }
    if !(2..=10).contains(&draft.max_players) {
        return Err(ModError::InvalidValue {
            context: format!("{ctx}.max_players"),
            message: format!("max_players must be in 2..=10, got {}", draft.max_players),
        });
    }
    if !(1..=4).contains(&draft.tech_level_cap) {
        return Err(ModError::InvalidValue {
            context: format!("{ctx}.tech_level_cap"),
            message: format!(
                "tech_level_cap must be in 1..=4, got {}",
                draft.tech_level_cap
            ),
        });
    }
    // The rules parser accepts several aliases but otherwise defaults to
    // standard elimination. Only the named presets may opt into that default.
    let rule = draft.win_condition.trim().to_ascii_lowercase();
    if rw_types::WinCondition::from_rule_str(&rule)
        == rw_types::WinCondition::AllFactoriesAndBuilders
        && !matches!(rule.as_str(), "all_factories_and_builders" | "sudden_death")
    {
        return Err(ModError::InvalidValue {
            context: format!("{ctx}.win_condition"),
            message: format!("unsupported victory rule '{}'", draft.win_condition),
        });
    }
    let fog_mode = match &draft.fog_mode {
        Some(raw) => Some(
            FogMode::from_mode_str(raw).ok_or_else(|| ModError::InvalidValue {
                context: format!("{ctx}.fog_mode"),
                message: format!(
                    "unsupported fog_mode '{raw}' (expected 'none', 'regular', or 'los')"
                ),
            })?,
        ),
        None => None,
    };
    let fog_of_war = fog_mode.map_or(draft.fog_of_war, |m| !matches!(m, FogMode::None));
    for key in ["survival_normal_roster", "survival_boss_roster"] {
        if let Some(raw) = draft.extra_rules.get(key) {
            validate_survival_roster(raw, &format!("{ctx}.extra_rules.{key}"))?;
        }
    }
    Ok(GameModeProto {
        schedule: ModeSchedule::bake(draft)?,
        code_name: draft.code_name.clone(),
        display_name: draft
            .display_name
            .clone()
            .unwrap_or_else(|| draft.code_name.clone()),
        description: draft.description.clone(),
        starting_credits: draft.starting_credits,
        income_multiplier_pct: draft.income_multiplier_pct,
        fog_of_war,
        fog_mode,
        nukes_enabled: draft.nukes_enabled,
        max_players: draft.max_players,
        tech_level_cap: draft.tech_level_cap,
        win_condition: draft.win_condition.clone(),
        extra_rules: draft.extra_rules.clone(),
        is_sandbox: draft.is_sandbox,
        allow_nukes: draft.allow_nukes,
        experimental_wars: draft.experimental_wars,
        allow_no_hq_start: draft.allow_no_hq_start,
    })
}

fn validate_survival_roster(raw: &str, context: &str) -> Result<(), ModError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(());
    }
    for entry in trimmed.split(',') {
        let entry = entry.trim();
        if entry.is_empty() {
            return Err(ModError::InvalidValue {
                context: context.to_owned(),
                message: String::from("survival roster contains an empty entry"),
            });
        }
        let Some((code_name, weight_str)) = entry.rsplit_once(':') else {
            return Err(ModError::InvalidValue {
                context: context.to_owned(),
                message: format!(
                    "expected '<unit_code_name>:<positive_weight>' entry, got '{entry}'"
                ),
            });
        };
        if code_name.trim().is_empty() {
            return Err(ModError::InvalidValue {
                context: context.to_owned(),
                message: format!("survival roster entry '{entry}' is missing a unit code name"),
            });
        }
        let weight = weight_str
            .trim()
            .parse::<f64>()
            .map_err(|_| ModError::InvalidValue {
                context: context.to_owned(),
                message: format!(
                    "survival roster entry '{entry}' has non-numeric weight '{weight_str}'"
                ),
            })?;
        if !weight.is_finite() || weight <= 0.0 {
            return Err(ModError::InvalidValue {
                context: context.to_owned(),
                message: format!(
                    "survival roster entry '{entry}' weight must be finite and > 0, got {weight}"
                ),
            });
        }
    }
    Ok(())
}
