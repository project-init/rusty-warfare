//! Immutable baked gameplay registry with canonical BLAKE3 content hashing.
//!
//! All base game units, weapons, abilities, and TOML/Luau mods compile into a single
//! sorted [`BakedRegistry`] before match start. Peers verify identical `content_hash`
//! values inside [`crate::RoomTicket`] prior to entering `60 Hz` lockstep.

use crate::ModularSlotKind;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use thiserror::Error;

use crate::domain::{MoveDomain, ProjectileKind};
use crate::ids::{AbilityId, UnitTypeId, WeaponId};
use crate::math::{Fixed, SIM_TICK_HZ};
use crate::theme::{UnitVisualProto, WeaponVisualProto};

/// Current binary schema version for [`BakedRegistry`].
pub const REGISTRY_SCHEMA_VERSION: u32 = 1;

/// Declarative baked turret mount geometry and firing arc attached to a [`UnitProto`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TurretProto {
    /// Turret mount identifier (e.g. `"main"`, `"aa_pod"`).
    pub name: String,
    /// Lateral hull offset in world units.
    #[serde(default)]
    pub offset_x: Fixed,
    /// Longitudinal hull offset in world units.
    #[serde(default)]
    pub offset_y: Fixed,
    /// Legacy visual barrel recoil/length hint in world units (baked from draft `recoil_distance`;
    /// forward muzzle offset in pixels lives in [`Self::barrel_y_px`]).
    #[serde(default)]
    pub barrel_length: Fixed,
    /// Turret rotation speed in [`crate::AngleFx`] units per tick.
    #[serde(default)]
    pub turn_rate_per_tick: u16,
    /// Index into the owning unit's `weapons` vector.
    #[serde(default)]
    pub weapon_index: usize,
    /// Optional total firing arc in degrees (`None` = unrestricted `360°` rotation).
    #[serde(default)]
    pub arc_degrees: Option<u16>,
    /// Rest angle relative to hull heading in degrees (`0` = straight forward).
    #[serde(default)]
    pub idle_angle_deg: i16,
    /// Optional relative path to a custom mod PNG turret sprite.
    #[serde(default)]
    pub turret_sprite: Option<String>,
    /// Charge time before firing, in ticks.
    #[serde(default)]
    pub warmup_ticks: Option<u16>,
    /// Parent turret name for a hierarchical mount.
    #[serde(default)]
    pub parent: Option<String>,
    /// Total firing arc in degrees, independent of the traverse limit.
    #[serde(default)]
    pub firing_arc_deg: Option<f32>,
    /// Zero-based index of the turret sharing this reload.
    #[serde(default)]
    pub link_reload_with: Option<usize>,
    /// Zero-based index of the turret controlling firing delay.
    #[serde(default)]
    pub link_delay_master: Option<usize>,
    /// Warmup decay rate as a percentage (`100` = `1.0/tick`, `400` = `4.0/tick`).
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
    /// Whether this mount fires projectiles (`false` = nonshooting parent/pivot; `G05`/`G31`/`G33`/`G54`).
    #[serde(default)]
    pub can_shoot: Option<bool>,
    /// Whether this mount copies its parent's angle and alignment instead of turning independently.
    #[serde(default)]
    pub slave: Option<bool>,
    /// Angular acceleration in degrees per tick squared (`None` = instant step).
    #[serde(default)]
    pub turn_accel_deg: Option<f32>,
    /// Angular deceleration in degrees per tick squared (defaults to `turn_accel_deg`).
    #[serde(default)]
    pub turn_decel_deg: Option<f32>,
    /// Authored barrel recoil offset in pixels (negative kicks backward).
    #[serde(default)]
    pub recoil_offset_px: Option<f32>,
    /// Duration of outward recoil phase in ticks (default `4.0`).
    #[serde(default)]
    pub recoil_out_ticks: Option<f32>,
    /// Duration of recoil return phase in ticks (default `7.0`).
    #[serde(default)]
    pub recoil_return_ticks: Option<f32>,
    /// Lateral muzzle offset in pixels along turret local X axis.
    #[serde(default)]
    pub barrel_x_px: Option<f32>,
    /// Forward muzzle barrel length in pixels along turret local Y axis (`G28`/`G32`/`G36`/`G38`/`G40`/`G41`).
    #[serde(default)]
    pub barrel_y_px: Option<f32>,
    /// Additional lateral muzzle offset applied on odd-numbered shots (toggled on dispatch).
    #[serde(default)]
    pub barrel_odd_dx_px: Option<f32>,
    /// Vertical muzzle height offset in pixels.
    #[serde(default)]
    pub barrel_height_px: Option<f32>,
    /// Y-axis foreshortening scale for mount local-to-world transform (default `1.0`).
    #[serde(default)]
    pub y_axis_scaling: Option<f32>,
    /// Maximum reload-delay reduction in ticks transferred from retained warmup (`G24`).
    #[serde(default)]
    pub warmup_shoot_delay_transfer: Option<f32>,
    /// Continuous retained-warmup decay rate in ticks per update (`G24`).
    #[serde(default)]
    pub warmup_calldown_rate: Option<f32>,
    /// Exact per-mount reload delay in binary32 ticks (`G34`).
    #[serde(default)]
    pub reload_delay_ticks_f32: Option<f32>,
    /// Exact per-mount reload delay in binary32 ticks while deployed (`G55`).
    #[serde(default)]
    pub deployed_delay_ticks_f32: Option<f32>,
    /// Per-mount aim spread multiplier relative to target radius (`G25`, default `0.6`).
    #[serde(default)]
    pub aim_offset_spread: Option<f32>,
    /// Whether this mount is the designated primary nano/work tool turret.
    #[serde(default)]
    pub is_main_nano_turret: Option<bool>,
    /// Optional index into [`UnitProto::weapons`] swapped onto this mount while submerged.
    #[serde(default)]
    pub submerged_weapon_index: Option<usize>,
}

/// Declarative point-defense laser dome specification baked into [`UnitTraitsProto`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LaserDefenseProto {
    /// Interception radius in world tiles.
    #[serde(default)]
    pub radius: Fixed,
    /// Maximum capacitor energy pool.
    #[serde(default)]
    pub max_energy: u32,
    /// Default capacitor cost per intercepted projectile (may be overridden per weapon).
    #[serde(default)]
    pub energy_per_shot: u32,
    /// Capacitor recharge rate in energy units per second.
    #[serde(default)]
    pub recharge_per_sec: Fixed,
    /// If `true`, depleting the capacitor locks out interception until fully recharged.
    #[serde(default)]
    pub needs_full_recharge: bool,
    /// Optional exact continuous capacitor capacity in micro-units (`1_000_000 = 1.0`).
    #[serde(default)]
    pub max_energy_micros: Option<i64>,
    /// Optional exact continuous energy consumed per shot in micro-units (`110_000 = 0.11`).
    #[serde(default)]
    pub energy_per_shot_micros: Option<i64>,
    /// Optional exact continuous capacitor recharge per `60 Hz` tick in micro-units (`400 = 0.0004/t`).
    #[serde(default)]
    pub recharge_per_tick_micros: Option<i64>,
    /// Optional local lateral mount offset in pixels rotated with the hull (`G52`).
    #[serde(default)]
    pub offset_x_px: Option<f32>,
    /// Optional local forward mount offset in pixels rotated with the hull (`G52`).
    #[serde(default)]
    pub offset_y_px: Option<f32>,
    /// Optional local barrel length in pixels along the hull heading (`G52`).
    #[serde(default)]
    pub barrel_px: Option<f32>,
}

/// Declarative nuclear missile silo specification baked into [`UnitTraitsProto`].
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct NukeSpecProto {
    /// Credit cost per constructed warhead.
    #[serde(default)]
    pub build_cost: i32,
    /// Build time per warhead in `60 Hz` ticks.
    #[serde(default)]
    pub build_ticks: u32,
    /// Maximum stored warheads.
    #[serde(default)]
    pub max_stored: u8,
    /// Direct detonation damage at ground zero.
    #[serde(default)]
    pub core_damage: i32,
    /// Area-of-effect splash damage across `splash_radius`.
    #[serde(default)]
    pub splash_damage: i32,
    /// Blast splash radius in world tiles.
    #[serde(default)]
    pub splash_radius: Fixed,
    /// Strategic missile flight speed in tiles per second.
    #[serde(default)]
    pub launch_speed: Fixed,
    /// Increase in tiles per second per simulation tick.
    #[serde(default)]
    pub acceleration: Option<Fixed>,
    /// Cruise speed limit in tiles per second.
    #[serde(default)]
    pub max_speed: Option<Fixed>,
    /// Altitude in tiles before horizontal travel starts.
    #[serde(default)]
    pub move_height: Option<Fixed>,
    /// Cruise altitude in tiles.
    #[serde(default)]
    pub apex: Option<Fixed>,
    /// Minimum launch distance from the silo in world tiles (`13.0 t` / `260 px`).
    #[serde(default)]
    pub min_range: Option<Fixed>,
}

/// Declarative anti-nuke interceptor launcher specification baked into [`UnitTraitsProto`].
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct AntiNukeSpecProto {
    /// Credit cost per interceptor missile.
    #[serde(default)]
    pub build_cost: i32,
    /// Build time per interceptor in `60 Hz` ticks.
    #[serde(default)]
    pub build_ticks: u32,
    /// Maximum stored interceptors.
    #[serde(default)]
    pub max_stored: u8,
    /// Defense dome radius in world tiles (nuke-to-launcher detect radius, e.g. `110 t`).
    #[serde(default)]
    pub intercept_radius: Fixed,
    /// Interceptor flight speed in tiles per second.
    #[serde(default)]
    pub interceptor_speed: Fixed,
    /// Initial speed in tiles per second.
    #[serde(default)]
    pub launch_speed: Option<Fixed>,
    /// Increase in tiles per second per simulation tick.
    #[serde(default)]
    pub acceleration: Option<Fixed>,
    /// Altitude in tiles before horizontal travel starts.
    #[serde(default)]
    pub move_height: Option<Fixed>,
    /// Cruise altitude in tiles.
    #[serde(default)]
    pub apex: Option<Fixed>,
    /// Minimum target altitude in tiles for interception.
    #[serde(default)]
    pub min_height: Option<Fixed>,
    /// Maximum distance from launcher to nuke impact target in world tiles (`50 t`).
    #[serde(default)]
    pub target_intercept_radius: Option<Fixed>,
}

/// Horizontal motion controller selected by a unit definition.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SteeringModel {
    /// Steer the velocity vector using the unit's domain and traction.
    #[default]
    Standard,
    /// Accelerate along the hull with short-range reverse.
    Tracked,
    /// Slower hull acceleration with full-speed reverse.
    HeavyTracked,
    /// Align the hull only during transport approach.
    Boarding,
    /// Slide while independently accelerating yaw.
    SlidingAircraft,
}

/// Construction, production and interaction rules independent of a unit's combat role.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum UnitBehavior {
    /// No additional rules.
    #[default]
    Standard,
    /// The builder is consumed when it plants a foundation.
    ConsumedBuilder,
    /// A self-growing factory with a ground-level spawn point.
    Nest,
    /// A foundation that completes without ongoing builder work.
    GrowingStructure,
    /// Detonate on contact or by manual command.
    Detonator,
    /// A finite resource mined by reclaiming its health.
    Deposit { milli_hp_per_tick: u32 },
}

impl UnitBehavior {
    /// Whether a foundation grows without external work.
    #[must_use]
    pub const fn self_builds(self) -> bool {
        matches!(self, Self::Nest | Self::GrowingStructure)
    }
}

/// Exact locomotion class used for cargo restrictions.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CargoMovement {
    Land,
    Hover,
    Amphibious,
    Water,
    Air,
    OverCliff,
    OverCliffWater,
}

/// Per-form transport admission. Empty movement lists use the air and water defaults.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CargoPolicyProto {
    pub required_tags: Vec<String>,
    pub movements: Vec<CargoMovement>,
    pub block_air_water: Option<bool>,
    pub block_carriers: Option<bool>,
    pub capacity: Option<u16>,
    pub slot_cost: Option<u16>,
}

/// Declarative RTS simulation traits attached to a [`UnitProto`].
///
/// Allows TOML data files and `data/patches.luau` to define complete custom units without
/// hardcoding codename branches inside `rw-sim`. All fields default to `None` / empty so
/// sparse prototypes and minimal synthetic tests stay concise.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[allow(clippy::struct_excessive_bools)]
pub struct UnitTraitsProto {
    /// Additional construction and interaction rules.
    #[serde(default)]
    pub behavior: Option<UnitBehavior>,
    /// Fraction of an upgrade completed per tick, before single-precision accumulation.
    #[serde(default)]
    pub upgrade_rate: Option<f32>,
    /// Declarative role tag (e.g. `"combat"`, `"builder"`, `"factory"`, `"extractor"`,
    /// `"fabricator"`, `"turret"`, `"laser_defense"`, `"transport"`, `"command_center"`,
    /// `"nuke_silo"`, `"anti_nuke"`, `"radar"`, `"repair_bay"`).
    #[serde(default)]
    pub role: Option<String>,
    /// Whether this unit is an immobile structure placed on the tile grid.
    #[serde(default)]
    pub is_structure: Option<bool>,
    /// Whether structure placement requires a map resource node (`ResourcePool`).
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
    /// Passive credit income generated per second.
    #[serde(default)]
    pub income_per_sec: Option<i32>,
    /// Cumulative total credit value (for direct T2 builds, sell refunds, reclaim, and wrecks).
    #[serde(default)]
    pub cumulative_cost: Option<i32>,
    /// Completed unit valuation for reclaim, editor and scoring. Defaults to cumulative cost.
    #[serde(default)]
    pub declared_price: Option<i32>,
    /// Structure prototypes this builder can construct.
    #[serde(default)]
    pub can_build: Vec<UnitTypeId>,
    /// Unit prototypes this factory or mobile producer can manufacture.
    #[serde(default)]
    pub can_produce: Vec<UnitTypeId>,
    /// Target structure prototypes this unit can upgrade into.
    #[serde(default)]
    pub upgrade_to: Vec<UnitTypeId>,
    /// Optional base structure prototype this specialized branch can revert into.
    #[serde(default)]
    pub revert_to: Option<UnitTypeId>,
    /// Credit refund percentage granted on revert (`0..=100`).
    #[serde(default)]
    pub revert_refund_pct: Option<u16>,
    /// Construction speed power (`1` = standard builder).
    #[serde(default)]
    pub build_power: Option<u16>,
    /// Optional fractional construction-assist scaling percentage (`100` = `1.0x`, `40` = `0.4x`).
    #[serde(default)]
    pub build_power_pct: Option<u16>,
    /// Construction / repair / reclaim reach in world tiles.
    #[serde(default)]
    pub build_range: Option<Fixed>,
    /// Whether this unit can reclaim wreckage and friendly structures.
    #[serde(default)]
    pub can_reclaim: Option<bool>,
    /// Whether this builder can construct nuclear silos.
    #[serde(default)]
    pub can_build_nuke: Option<bool>,
    /// Active repair rate in HP per second.
    #[serde(default)]
    pub repair_per_sec: Option<Fixed>,
    /// Passive self-regeneration rate in HP per second.
    #[serde(default)]
    pub self_repair_per_sec: Option<Fixed>,
    /// Passive shield regeneration rate in shield points per second.
    #[serde(default)]
    pub shield_regen_per_sec: Option<Fixed>,
    /// Delay in `60 Hz` ticks after taking damage before shield regen resumes.
    #[serde(default)]
    pub shield_regen_delay_ticks: Option<u32>,
    /// Maximum internal weapon energy / ammo pool (`Fixed::ZERO` = unlimited).
    #[serde(default)]
    pub max_energy: Option<Fixed>,
    /// Internal weapon energy recharge rate per second.
    #[serde(default)]
    pub energy_regen_per_sec: Option<Fixed>,
    /// If `true`, depleting energy locks weapons until recharged back to `max_energy`.
    #[serde(default)]
    pub energy_needs_full_recharge: Option<bool>,
    /// Factory / producer build speed percentage (`100` = `1.0x`, `200` = `2.0x` Carrier).
    #[serde(default)]
    pub production_speed_mult_pct: Option<u16>,
    /// If `true`, newly produced units embark directly into this producer's transport bay.
    #[serde(default)]
    pub embark_on_produce: Option<bool>,
    /// Whether this land/experimental unit can climb `MegastructureCliff` tiles (`elevation <= 4`).
    #[serde(default)]
    pub over_cliff: Option<bool>,
    /// Whether this unit can toggle underwater submergence.
    #[serde(default)]
    pub can_submerge: Option<bool>,
    /// Whether this unit spawns submerged.
    #[serde(default)]
    pub starts_submerged: Option<bool>,
    /// If `true`, this unit must remain permanently submerged and cannot surface.
    #[serde(default)]
    pub submerged_only: Option<bool>,
    /// Optional speed override (in raw unit speed units before `speed_scale_pct`) when traversing water.
    #[serde(default)]
    pub water_move_speed: Option<Fixed>,
    /// Optional speed override (in raw unit speed units before `speed_scale_pct`) while submerged.
    #[serde(default)]
    pub submerged_move_speed: Option<Fixed>,
    /// Optional weapon range override (tiles) while submerged.
    #[serde(default)]
    pub submerged_range_override: Option<Fixed>,
    /// Transport bay capacity in cargo slots (`0` = not a transport).
    #[serde(default)]
    pub transport_capacity: Option<u8>,
    /// Cargo slot weight occupied by this unit when carried by a transport.
    #[serde(default)]
    pub transport_slot_cost: Option<u8>,
    /// Movement domains eligible to board this transport.
    #[serde(default)]
    pub transport_allowed_domains: Vec<MoveDomain>,
    /// If `true`, passengers die when the transport is destroyed.
    #[serde(default)]
    pub kill_passengers_on_death: Option<bool>,
    /// Healing applied to carried passengers in HP per second.
    #[serde(default)]
    pub passenger_heal_per_sec: Option<Fixed>,
    /// Whether this unit is stealthed unless revealed by stealth detection.
    #[serde(default)]
    pub is_stealth: Option<bool>,
    /// Radius in world tiles within which this unit reveals stealthed enemies.
    #[serde(default)]
    pub detects_stealth_range: Option<Fixed>,
    /// Long-range radar contact detection radius in world tiles.
    #[serde(default)]
    pub radar_range: Option<Fixed>,
    /// Whether this unit supports deploy / undeploy mode toggling.
    #[serde(default)]
    pub can_deploy: Option<bool>,
    /// Deploy transition duration in `60 Hz` ticks (`168` = `2.8 s`).
    #[serde(default)]
    pub deploy_ticks: Option<u32>,
    /// Undeploy transition duration in `60 Hz` ticks (`102` = `1.7 s`).
    #[serde(default)]
    pub undeploy_ticks: Option<u32>,
    /// Maximum energy shield granted once deployed.
    #[serde(default)]
    pub deployed_max_shield: Option<i32>,
    /// Weapon range bonus in tiles granted while deployed.
    #[serde(default)]
    pub deployed_range_bonus: Option<Fixed>,
    /// Weapon reload percentage while deployed (`75` = `25%` faster fire rate).
    #[serde(default)]
    pub deployed_reload_mult_pct: Option<u16>,
    /// If `true`, triggers a tactical nuclear blast when destroyed.
    #[serde(default)]
    pub nuke_on_death: Option<bool>,
    /// If `true`, automatically repairs nearby damaged allies within `build_range`.
    #[serde(default)]
    pub auto_repair_aura: Option<bool>,
    /// Modular upgrade slot count (`6` for Modular Spider).
    #[serde(default)]
    pub max_module_slots: Option<u8>,
    /// Tech tier classification (`1..=4`).
    #[serde(default)]
    pub tech_tier: Option<u8>,
    /// Structure sell refund percentage (`0..=100`, default `75`).
    #[serde(default)]
    pub sell_refund_pct: Option<u16>,
    /// Whether an air unit behaves as a fixed-wing aircraft (continuous forward flight/orbit).
    #[serde(default)]
    pub is_fixed_wing: Option<bool>,
    /// Whether an air unit renders an animated VTOL/gunship rotor.
    #[serde(default)]
    pub has_rotor: Option<bool>,
    /// Whether an air unit executes carpet-bombing overflight attack passes.
    #[serde(default)]
    pub is_bomber_overflight: Option<bool>,
    /// Speed scale percentage applied to `UnitProto::move_speed` (`300` converts RW `px/frame` to `tiles/sec`).
    #[serde(default)]
    pub speed_scale_pct: Option<u16>,
    /// Whether this unit is restricted to starter/sandbox modes rather than normal factory production.
    #[serde(default)]
    pub starter_unit_only: Option<bool>,
    /// Optional point-defense laser shield specification.
    #[serde(default)]
    pub laser_defense: Option<LaserDefenseProto>,
    /// Optional strategic nuclear warhead silo specification.
    #[serde(default)]
    pub nuke_spec: Option<NukeSpecProto>,
    /// Optional strategic anti-nuke interceptor specification.
    #[serde(default)]
    pub anti_nuke_spec: Option<AntiNukeSpecProto>,
    /// Declarative mounted turret definitions.
    #[serde(default)]
    pub turrets: Vec<TurretProto>,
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
    #[serde(default)]
    pub death_explosion_radius: Option<Fixed>,
    /// Whether the non-nuclear death explosion hits friendly units (`true` for RW Fabricators).
    #[serde(default)]
    pub death_explosion_friendly_fire: Option<bool>,
    /// Optional per-unit death-nuke damage override (e.g. Spider `4400`, Carrier `4000`, Lab `5400`).
    #[serde(default)]
    pub nuke_on_death_damage: Option<i32>,
    /// Optional per-unit death-nuke blast radius override in tiles (`10 t`, `6.5 t`, `12.5 t`).
    #[serde(default)]
    pub nuke_on_death_radius: Option<Fixed>,
    /// If `true`, disables this unit's death-nuke when `MatchConfig::nukes_enabled == false`.
    /// Defaults to `false` (`nuke_on_death_disable_when_no_nuke`).
    #[serde(default)]
    pub nuke_on_death_disable_when_no_nuke: Option<bool>,
    /// Optional alternate energy regen rate per second while locked in full recharge (e.g. AA Beam Gunship `3.0/s`).
    #[serde(default)]
    pub energy_regen_when_recharging_per_sec: Option<Fixed>,
    /// If `true`, negative energy decay destroys this unit cleanly when energy reaches `0` (e.g. `robot_crab`).
    #[serde(default)]
    pub energy_decay_kills_unit: Option<bool>,
    /// Optional shield regeneration rate per second while deployed (e.g. `support_hovertank` `60/s`).
    #[serde(default)]
    pub deployed_shield_regen_per_sec: Option<Fixed>,
    /// If `true`, this unit's point-defense laser dome operates only while deployed/landed.
    #[serde(default)]
    pub laser_defense_only_when_deployed: Option<bool>,
    /// If `false`, this flying unit cannot attack ground/surface units unless landed/deployed (e.g. `flying_fortress`).
    #[serde(default)]
    pub can_attack_land_while_flying: Option<bool>,
    /// Marks editor/sandbox-only prototypes excluded from normal factory build lists.
    #[serde(default)]
    pub sandbox_only: Option<bool>,
    /// Optional single-hit damage cap applied to this unit (e.g. `2500` on Command Center).
    #[serde(default)]
    pub max_damage_per_hit: Option<i32>,
    /// If `true`, this flying unit automatically descends to `altitude = 0` when idle or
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
    pub steering_model: Option<SteeringModel>,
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
    /// Canonical weapon references by mount type.
    #[serde(default)]
    pub module_weapons: BTreeMap<ModularSlotKind, String>,
    /// Resolved once at registry bake time.
    #[serde(default)]
    pub module_weapon_ids: BTreeMap<ModularSlotKind, WeaponId>,
    /// Override factory production duration in ticks.
    #[serde(default)]
    pub production_time_ticks: Option<u32>,
    /// Upgrade reversion duration in ticks.
    #[serde(default)]
    pub revert_ticks: Option<u32>,
    /// Restrict forced nano construction to these unit types.
    #[serde(default)]
    pub force_nano_build_units: Option<Vec<UnitTypeId>>,
    /// Restrict deployed production to these unit types.
    #[serde(default)]
    pub produces_deployed_units: Option<Vec<UnitTypeId>>,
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
    pub deployed_build_range: Option<Fixed>,
    /// Repair rate after deploying.
    #[serde(default)]
    pub deployed_repair_per_sec: Option<Fixed>,
    /// Collision radius in tiles after deploying.
    #[serde(default)]
    pub deployed_radius: Option<Fixed>,
    /// Scale deployment by the production speed multiplier.
    #[serde(default)]
    pub deploy_uses_factory_speed: Option<bool>,
    /// Sight radius in tiles while under construction.
    #[serde(default)]
    pub sight_range_while_not_built: Option<Fixed>,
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
    /// Hull turn rate over water, in binary angle units per tick.
    #[serde(default)]
    pub water_turn_rate_per_tick: Option<u16>,
    /// Hull turn rate underwater, in binary angle units per tick.
    #[serde(default)]
    pub submerged_turn_rate_per_tick: Option<u16>,
    /// Lateral traction per tick in Q8.
    #[serde(default)]
    pub lateral_drag_q8: Option<u8>,
    /// Minimum fixed-wing airspeed as a Q8 ratio.
    #[serde(default)]
    pub min_airspeed_ratio_q8: Option<u8>,
    /// Unquantized authored hull turn rate in degrees per tick (derived from `turn_rate_deg_per_sec / 60`).
    #[serde(default)]
    pub turn_rate_deg_per_tick: Option<f32>,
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
    /// Whether this unit aims by turning its hull (`isFixedFiring` parity, pre-turn firing arc check).
    #[serde(default)]
    pub is_fixed_firing: Option<bool>,
    /// Whether weapon discharge advances the unit's per-shot RNG stream before spawning a projectile.
    /// Defaults to `true` (data-driven units); set `false` for built-in units whose discharge only
    /// advances the RNG counter inside projectile creation.
    #[serde(default)]
    pub advance_rng_on_discharge: Option<bool>,
    /// Whether creating a projectile advances the firing unit's per-shot RNG counter.
    /// Defaults to `true`; set `false` for built-in units whose basic projectile constructor does
    /// not draw a per-projectile stream step.
    #[serde(default)]
    pub advance_rng_on_projectile: Option<bool>,
    /// Whether this unit can target surface units not currently touching water (`G07`).
    #[serde(default)]
    pub can_attack_not_touching_water: Option<bool>,
    /// Optional expansion duration in ticks for non-nuclear death explosions (`G11`).
    #[serde(default)]
    pub death_explosion_expand_ticks: Option<u16>,
    /// Cursor selection radius before visual scaling, in pixels.
    #[serde(default)]
    pub ui_target_radius_px: Option<f32>,
    /// Optional AI upgrade probability as a baked percentage in `[0.0, 100.0]`
    /// (scaled from the authored `[0.0, 1.0]` interval).
    #[serde(default)]
    pub ai_upgrade_priority: Option<f32>,
    /// Additional pursuit distance for melee attackers, in pixels.
    #[serde(default)]
    pub melee_engage_range_px: Option<f32>,
    /// Tags available for transport admission.
    #[serde(default)]
    pub cargo_tags: Vec<String>,
    /// Explicit surface or normal cargo form.
    #[serde(default)]
    pub cargo_policy: Option<CargoPolicyProto>,
    /// Alternate cargo form while submerged.
    #[serde(default)]
    pub submerged_cargo_policy: Option<CargoPolicyProto>,
}

/// Layer filter for area-of-effect splash and shockwave damage (`G12`).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AreaDamageDomain {
    /// Match impact height layer (`victim.is_air == (impact_z >= 5 px)`).
    #[default]
    MatchHeight,
    /// Hit only non-air targets regardless of impact height.
    Surface,
    /// Hit both air and surface targets simultaneously.
    Both,
}

/// Number of individually timed shots supported by a fixed-size volley schedule.
pub const MAX_SALVO_DELAYS: usize = 8;

/// Optional projectile motion overrides for a weapon.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ProjectileFlightProto {
    /// Projectile speed at launch.
    #[serde(default)]
    pub initial_speed: Option<f32>,
    /// Maximum projectile speed.
    #[serde(default)]
    pub max_speed: Option<f32>,
    /// Projectile acceleration.
    #[serde(default)]
    pub acceleration: Option<f32>,
    /// Maximum turn in degrees per tick.
    #[serde(default)]
    pub turn_rate_deg_per_tick: Option<f32>,
    /// Peak ballistic height in tiles.
    #[serde(default)]
    pub ballistic_apex_tiles: Option<f32>,
    /// Distance to the target in tiles at which descent begins.
    #[serde(default)]
    pub ballistic_descent_radius_tiles: Option<f32>,
    /// Delay before launch in ticks.
    #[serde(default)]
    pub launch_delay_ticks: Option<u16>,
    /// Maximum projectile lifetime in ticks.
    #[serde(default)]
    pub life_ticks: Option<u32>,
    /// Climb to this altitude in tiles before horizontal movement.
    #[serde(default)]
    pub delay_move_height_tiles: Option<f32>,
    /// Distance from the pivot to the muzzle in tiles.
    #[serde(default)]
    pub muzzle_offset_tiles: Option<f32>,
    /// Vertical lift per tick in pixels for a lofted ground shot.
    #[serde(default)]
    pub vertical_speed_px: Option<f32>,
    /// Height lost per airborne tick in pixels.
    #[serde(default)]
    pub gravity_px: Option<f32>,
    /// Fixed vertical ascent/descent rate in pixels per tick for built-in arc missiles (`None` = use current speed).
    #[serde(default)]
    pub fixed_arc_rate_px: Option<f32>,
    /// Vertical velocity decrement per tick (`w -= true_gravity_px`).
    #[serde(default)]
    pub true_gravity_px: Option<f32>,
    /// Homing turn rate in degrees per tick when within 15 px (`D < 225`; negative snaps to bearing).
    #[serde(default)]
    pub turn_when_near_deg: Option<f32>,
    /// Perpendicular sinusoidal wobble amplitude in pixels per tick.
    #[serde(default)]
    pub wobble_amplitude_px: Option<f32>,
    /// Perpendicular sinusoidal wobble period in ticks.
    #[serde(default)]
    pub wobble_period_ticks: Option<f32>,
    /// Explicit ground-point targeting independent of vertical lift (`G05`/`G28`/`G29`/`G32`).
    #[serde(default)]
    pub target_ground: Option<bool>,
}

/// Launch origin frame for a weapon's projectiles (`G39`/`G40`/`G41`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WeaponOrigin {
    /// Launch from the turret muzzle (pivot + barrel length along gun angle).
    #[default]
    Turret,
    /// Launch along hull forward heading offset by barrel length.
    HullForward,
    /// Launch directly from hull center.
    Center,
}

/// Firing mechanics of a weapon. Distances are measured in pixels from
/// the chassis or pivot. Acceleration is in tenths of a degree per tick squared.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum WeaponBattery {
    /// Ordinary single turret with predictive aim.
    #[default]
    Standard,
    /// Accelerating turret with direct aim against modular targets.
    Accelerating {
        barrel_px: u16,
        aim_accel_tenths: u16,
    },
    /// Rotate the weapon offset with an independently aimed parent.
    Attached { aim_accel_tenths: u16 },
    /// Linked turrets with a shared lock and staggered warmups.
    Broadside { barrel_px: u16, mirrored_mounts: u8 },
    /// Paired launch tubes rotating about one pivot.
    Twin {
        pivot_px: i16,
        barrel_px: u16,
        lateral_px: u16,
    },
    /// Vertical launch from the center of the hull.
    Vertical,
    /// Two rows of independently accelerating cannons.
    Independent {
        pivot_px: i16,
        rear_pivot_px: i16,
        lateral_px: u16,
        barrel_px: u16,
        aim_accel_tenths: u16,
    },
}

impl WeaponBattery {
    /// Whether shots in this battery share target acquisition and release state.
    #[must_use]
    pub const fn linked(self) -> bool {
        matches!(
            self,
            Self::Broadside { .. } | Self::Twin { .. } | Self::Vertical | Self::Independent { .. }
        )
    }
}

/// Weapon mechanics selected independently of name, appearance or projectile motion.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WeaponClass {
    /// Ordinary center-to-center range and projectile defaults.
    #[default]
    Standard,
    /// Reach is measured between the two collision surfaces.
    Melee,
    /// Electrical damage with reduced structural damage and shield absorption.
    Lightning,
    /// Subsurface projectile immune to interception by lasers.
    Torpedo,
}

/// Local emitter position relative to a rotating weapon mount, in pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmitterOffset {
    /// Signed displacement along the line of fire.
    pub forward_px: i16,
    /// Signed displacement perpendicular to the line of fire.
    pub lateral_px: i16,
}

/// Declarative RTS simulation traits attached to a [`WeaponProto`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct WeaponTraitsProto {
    /// Base mechanics before per-weapon traits are applied.
    #[serde(default)]
    pub weapon_class: WeaponClass,
    /// Physical mounts and their aiming model.
    #[serde(default)]
    pub battery: Option<WeaponBattery>,
    /// Number of projectiles fired per volley (`>= 1`).
    #[serde(default)]
    pub salvo_count: Option<u8>,
    /// Minimum firing range in the same units as the maximum (`Fixed::ZERO` = no minimum).
    #[serde(default)]
    pub min_range: Option<Fixed>,
    /// Percentage of damage that bypasses energy shields (`0..=100`).
    #[serde(default)]
    pub shield_pierce_pct: Option<u16>,
    /// Damage multiplier percentage against structures (`100` = `1.0x`).
    #[serde(default)]
    pub building_damage_mult_pct: Option<u16>,
    /// Damage multiplier percentage against energy shields (`100` = `1.0x`, `150` = `1.5x` lightning).
    #[serde(default)]
    pub shield_damage_mult_pct: Option<u16>,
    /// Whether point-defense laser shields can intercept this weapon's projectiles.
    #[serde(default)]
    pub deflectable: Option<bool>,
    /// Laser defense energy cost to deflect one projectile from this weapon.
    #[serde(default)]
    pub deflection_cost: Option<u16>,
    /// Whether this weapon can hit submerged units.
    #[serde(default)]
    pub hits_submerged: Option<bool>,
    /// If `true`, hits submerged targets only when the shooter itself is submerged (and surface when surfaced).
    #[serde(default)]
    pub hits_submerged_only_when_submerged: Option<bool>,
    /// If `true`, shooter must currently be over a water tile to fire this weapon (e.g. Nautilus torpedoes).
    #[serde(default)]
    pub requires_shooter_in_water: Option<bool>,
    /// If `true`, splash damage can hit both air and surface targets simultaneously (`false` by default).
    #[serde(default)]
    pub splash_hits_all_domains: Option<bool>,
    /// Homing steering turn rate in `AngleFx` units per tick (`0` = unguided).
    #[serde(default)]
    pub homing_turn_rate: Option<u16>,
    /// Minimum reload ticks reached after full minigun/autocannon spin-up.
    #[serde(default)]
    pub ramped_reload_ticks: Option<u32>,
    /// Unit energy consumed per firing cycle (`Fixed::ZERO` = no energy cost).
    #[serde(default)]
    pub energy_per_shot: Option<Fixed>,
    /// Exact binary32 energy consumed per firing cycle, stored alongside fixed-point `energy_per_shot`.
    #[serde(default)]
    pub energy_per_shot_f32: Option<f32>,
    /// Whether this weapon deals lightning-type bonus shield damage.
    #[serde(default)]
    pub is_lightning: Option<bool>,
    /// Whether this weapon projects a penetrating flame cone along its firing line.
    #[serde(default)]
    pub is_flame: Option<bool>,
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
    pub secondary_splash_radius: Option<Fixed>,
    /// Individual emitter positions in release order. Absent offsets are centered.
    #[serde(default)]
    pub emitters: Vec<EmitterOffset>,
    /// Percentage of damage absorbed/deflected by shields (`100` = `1.0x`, `10` = `0.1x` lightning turret).
    #[serde(default)]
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
    /// Interpret both firing distances in pixels instead of tiles.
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
    #[serde(default)]
    pub flight: Option<ProjectileFlightProto>,
    /// Whether area damage ignores shallow-submerged immunity (`G17`).
    #[serde(default)]
    pub area_hit_underwater_always: Option<bool>,
    /// Explicit area damage layer policy (`G12`).
    #[serde(default)]
    pub area_domain: Option<AreaDamageDomain>,
    /// Exact weapon reload delay in binary32 ticks (`G34`).
    #[serde(default)]
    pub reload_delay_ticks_f32: Option<f32>,
    /// Launch origin frame override (`G39`/`G40`/`G41`).
    #[serde(default)]
    pub origin: Option<WeaponOrigin>,
    /// Whether freshly launched projectiles copy the mount's aim offset (`G25`/`G28`/`G39`/`G40`/`G41`).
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

/// Baked immutable unit prototype definition.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UnitProto {
    /// Unique prototype index.
    pub id: UnitTypeId,
    /// Stable programmatic identifier (e.g. `cyber_mbt_mk1`).
    pub code_name: String,
    /// Localized/human-readable unit name.
    pub display_name: String,
    /// Locomotion and targeting domain.
    pub move_domain: MoveDomain,
    /// Maximum hit points.
    pub max_hp: i32,
    /// Maximum energy shield points (`0` if unshielded).
    pub max_shield: i32,
    /// Credit construction cost.
    pub cost_credits: i32,
    /// Construction duration in `60 Hz` ticks.
    pub build_time_ticks: u32,
    /// Maximum movement speed in world units per second.
    pub move_speed: Fixed,
    /// Turn speed in [`crate::AngleFx`] units per tick.
    pub turn_rate_per_tick: u16,
    /// Collision radius in world units.
    pub radius: Fixed,
    /// Vision / fog-of-war reveal radius in world units.
    pub sight_range: Fixed,
    /// Mounted weapon prototype IDs.
    pub weapons: Vec<WeaponId>,
    /// Activated ability prototype IDs.
    pub abilities: Vec<AbilityId>,
    /// Cyberpunk visual prototype.
    pub visual: UnitVisualProto,
    /// Declarative simulation traits baked from TOML / `data/patches.luau`.
    #[serde(default)]
    pub traits: UnitTraitsProto,
}

impl UnitProto {
    /// Whether this mount can be installed with the unit's baked weapon references.
    #[must_use]
    pub fn supports_module(&self, kind: ModularSlotKind) -> bool {
        !kind.is_weapon() || self.traits.module_weapon_ids.contains_key(&kind)
    }
}

/// Baked immutable weapon prototype definition.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WeaponProto {
    /// Unique weapon prototype index.
    pub id: WeaponId,
    /// Stable programmatic identifier (e.g. `railgun_120mm`).
    pub code_name: String,
    /// Projectile simulation class.
    pub kind: ProjectileKind,
    /// Direct impact damage.
    pub damage: i32,
    /// Splash damage radius (`Fixed::ZERO` for single-target).
    pub splash_radius: Fixed,
    /// Maximum firing range in tiles after baking.
    pub range: Fixed,
    /// Reload cooldown in `60 Hz` ticks.
    pub reload_ticks: u32,
    /// Projectile travel speed in world units per second (`Fixed::ZERO` for `Beam`/`InstantHit`).
    pub projectile_speed: Fixed,
    /// Valid target movement domains.
    pub can_target_domains: Vec<MoveDomain>,
    /// Cyberpunk ordnance visual prototype.
    pub visual: WeaponVisualProto,
    /// Declarative combat traits baked from TOML / `data/patches.luau`.
    #[serde(default)]
    pub traits: WeaponTraitsProto,
}

/// Convert an explicitly tagged distance to world tiles. Untagged ranges use tiles.
#[must_use]
pub fn range_tiles(value: Fixed, in_pixels: bool) -> Fixed {
    if in_pixels {
        value.saturating_div(Fixed::from_int(20))
    } else {
        value
    }
}

impl WeaponProto {
    /// Add the supplied hull radius when reach is measured from its surface.
    #[must_use]
    pub fn reach_from_center(&self, reach: Fixed, radius: Fixed) -> Fixed {
        if self.traits.weapon_class == WeaponClass::Melee {
            reach.saturating_add(radius)
        } else {
            reach
        }
    }

    /// Maximum firing distance in tiles.
    #[must_use]
    pub fn range_tiles(&self) -> Fixed {
        range_tiles(self.range, self.traits.range_in_pixels.unwrap_or_default())
    }

    /// Minimum firing distance in the same units as the maximum.
    #[must_use]
    pub fn min_range_tiles(&self) -> Fixed {
        range_tiles(
            self.traits.min_range.unwrap_or_default(),
            self.traits.range_in_pixels.unwrap_or_default(),
        )
    }
}

macro_rules! ability_effects {
    ($($variant:ident => $name:literal),+ $(,)?) => {
        /// Registered effect handlers. Script-only actions require an explicit script effect.
        #[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
        pub enum AbilityEffect {
            #[default]
            Unavailable,
            $($variant,)+
        }

        impl AbilityEffect {
            /// Resolve authored effect identifiers independently of the prototype name.
            #[must_use]
            pub fn parse(name: &str) -> Self {
                match name {
                    "shield" => Self::ShieldBoost,
                    $($name => Self::$variant,)+
                    _ => Self::Unavailable,
                }
            }

            /// Stable identifier exposed to scripts and command discovery.
            #[must_use]
            pub const fn as_str(self) -> &'static str {
                match self {
                    Self::Unavailable => "",
                    $(Self::$variant => $name,)+
                }
            }
        }
    };
}

ability_effects! {
    ShieldBoost => "shield_boost",
    Emp => "emp",
    Afterburner => "afterburner",
    CancelAfterburner => "cancel_afterburner",
    LaunchNuke => "launch_nuke",
    DeployToggle => "deploy_toggle",
    SubmergeToggle => "submerge_toggle",
    Revert => "revert",
    AreaHeal => "area_heal",
    SpawnPods => "spawn_pods",
    InstallBlink => "install_blink",
    Blink => "blink",
    ModularInstallSmallGun => "modular_install_small_gun",
    ModularUpgradeSmallGunT2 => "modular_upgrade_small_gun_t2",
    ModularInstallTurret => "modular_install_turret",
    ModularUpgradeTurretT2 => "modular_upgrade_turret_t2",
    ModularInstallArtillery => "modular_install_artillery",
    ModularInstallLightning => "modular_install_lightning",
    ModularInstallAaTurret => "modular_install_aa_turret",
    ModularUpgradeAaTurretT2 => "modular_upgrade_aa_turret_t2",
    ModularUpgradeAaFlak => "modular_upgrade_aa_flak",
    ModularInstallFabricator => "modular_install_fabricator",
    ModularUpgradeFabricatorT2 => "modular_upgrade_fabricator_t2",
    ModularInstallShieldGen => "modular_install_shield_gen",
    ModularInstallLaserDefense => "modular_install_laser_defense",
    ModularInstallAntiNuke => "modular_install_anti_nuke",
    ModularInstallSpeed => "modular_install_speed",
    ModularInstallBlink => "modular_install_blink",
    ModularReclaimSlot => "modular_reclaim_slot",
    Transform => "transform",
    BugBeeExplode => "bug_bee_explode",
    EmpOvercharge => "emp_overcharge",
    Script => "script",
}

impl AbilityEffect {
    /// Weapon that must be available on a parent advertising this effect.
    #[must_use]
    pub const fn module_weapon_slot(self) -> Option<ModularSlotKind> {
        match self {
            Self::ModularInstallSmallGun => Some(ModularSlotKind::SmallGun),
            Self::ModularUpgradeSmallGunT2 => Some(ModularSlotKind::SmallGunT2),
            Self::ModularInstallTurret => Some(ModularSlotKind::GunTurret),
            Self::ModularUpgradeTurretT2 => Some(ModularSlotKind::GunTurretT2),
            Self::ModularInstallArtillery => Some(ModularSlotKind::Artillery),
            Self::ModularInstallLightning => Some(ModularSlotKind::Lightning),
            Self::ModularInstallAaTurret => Some(ModularSlotKind::AaTurret),
            Self::ModularUpgradeAaTurretT2 => Some(ModularSlotKind::AaTurretT2),
            Self::ModularUpgradeAaFlak => Some(ModularSlotKind::AaFlak),
            _ => None,
        }
    }
}

/// Effective cast parameters captured before the caster or registry can change.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct AbilityParameters {
    pub effect: AbilityEffect,
    pub range: Fixed,
    pub amount: i32,
    pub radius: Fixed,
    pub shield_damage_mult_pct: u16,
    pub energy_cost: i32,
    pub cooldown_ticks: u32,
    pub cast_ticks: u32,
    pub spawn_count: u16,
}

impl AbilityProto {
    /// The declared native or script handler, if any.
    #[must_use]
    pub fn effect_kind(&self) -> AbilityEffect {
        AbilityEffect::parse(self.effect.as_deref().unwrap_or_default())
    }

    /// Whether this effect requires a player-supplied target.
    #[must_use]
    pub fn requires_target(&self) -> bool {
        use AbilityEffect as E;
        match self.effect_kind() {
            E::Blink | E::Emp | E::LaunchNuke | E::SpawnPods => true,
            E::Script => self.range > Fixed::ZERO,
            _ => false,
        }
    }

    /// Effective effect parameters shared by simulation and hooks.
    #[must_use]
    pub fn parameters(&self) -> AbilityParameters {
        use AbilityEffect as E;
        let effect = self.effect_kind();
        let (amount, radius, shield_pct) = match effect {
            E::Emp | E::EmpOvercharge => (120, Fixed::from_ratio(9, 2), 150),
            E::ShieldBoost => (300, Fixed::ZERO, 100),
            E::AreaHeal => (500, Fixed::from_int(10), 100),
            _ => (0, Fixed::ZERO, 100),
        };
        AbilityParameters {
            effect,
            range: self.range,
            amount: self.effect_amount.unwrap_or(amount),
            radius: self.effect_radius.unwrap_or(radius),
            shield_damage_mult_pct: self.shield_damage_mult_pct.unwrap_or(shield_pct),
            energy_cost: self.energy_cost,
            cooldown_ticks: self.cooldown_ticks,
            cast_ticks: self
                .blink_cast_ticks
                .or(self.blink_install_ticks)
                .or(self.cast_ticks)
                .unwrap_or_default(),
            spawn_count: self.spawn_count.unwrap_or(1),
        }
    }
}

/// Baked immutable activated ability definition.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct AbilityProto {
    /// Unique ability prototype index.
    pub id: AbilityId,
    /// Stable programmatic identifier (e.g. `overclock_shields`).
    pub code_name: String,
    /// Cooldown duration in `60 Hz` ticks.
    pub cooldown_ticks: u32,
    /// Credit/energy activation cost.
    pub energy_cost: i32,
    /// Cast range in world units (`Fixed::ZERO` for self-cast).
    pub range: Fixed,
    /// Effect kind, such as `transform`, `afterburner`, `blink` or `spawn_pods`.
    #[serde(default)]
    pub effect: Option<String>,
    /// Base damage, heal or shield gain per cast.
    #[serde(default)]
    pub effect_amount: Option<i32>,
    /// Effect radius in tiles.
    #[serde(default)]
    pub effect_radius: Option<Fixed>,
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

/// Defaults supplied by a mod for its own unit prototypes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct UnitDefaults {
    /// Speed multiplier inherited when the unit omits its own speed scale.
    #[serde(default)]
    pub speed_scale: Option<f32>,
}

/// Provenance metadata for a loaded mod package included in a [`BakedRegistry`].
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ModManifestMeta {
    /// Unique mod identifier.
    pub mod_id: String,
    /// Semantic version string.
    pub version: String,
    /// BLAKE3 digest of the mod's canonical TOML/Luau/asset bundle.
    pub content_hash: [u8; 32],
}

/// Validation or hashing errors raised while baking a [`BakedRegistry`].
#[derive(Debug, Error, Eq, PartialEq)]
pub enum RegistryError {
    /// Duplicate mod manifest identifier detected.
    #[error("duplicate mod manifest id '{0}'")]
    DuplicateModId(String),
    /// Duplicate unit prototype ID detected.
    #[error("duplicate unit prototype id {0:?}")]
    DuplicateUnitId(UnitTypeId),
    /// Duplicate weapon prototype ID detected.
    #[error("duplicate weapon prototype id {0:?}")]
    DuplicateWeaponId(WeaponId),
    /// Duplicate ability prototype ID detected.
    #[error("duplicate ability prototype id {0:?}")]
    DuplicateAbilityId(AbilityId),
    /// Unit referenced a weapon prototype ID that does not exist in the registry.
    #[error("unit {unit:?} references unknown weapon {weapon:?}")]
    UnknownWeaponRef {
        /// Referencing unit prototype ID.
        unit: UnitTypeId,
        /// Missing weapon prototype ID.
        weapon: WeaponId,
    },
    /// Unit referenced an ability prototype ID that does not exist in the registry.
    #[error("unit {unit:?} references unknown ability {ability:?}")]
    UnknownAbilityRef {
        /// Referencing unit prototype ID.
        unit: UnitTypeId,
        /// Missing ability prototype ID.
        ability: AbilityId,
    },
    /// Missing weapon table entry or unresolved module weapon.
    #[error("unit {unit:?} has no valid weapon for {slot:?}: {reference}")]
    UnknownModuleWeapon {
        unit: UnitTypeId,
        slot: ModularSlotKind,
        reference: String,
    },
    /// Duplicate prototype `code_name` detected within a registry category.
    #[error("duplicate {kind} prototype code_name '{code_name}'")]
    DuplicateCodeName {
        /// Prototype category (`"unit"`, `"weapon"`, or `"ability"`).
        kind: &'static str,
        /// Duplicate code name.
        code_name: String,
    },
    /// Unit referenced another unit prototype ID that does not exist in the registry.
    #[error("unit {unit:?}.{field} references unknown unit {target:?}")]
    UnknownUnitRef {
        /// Referencing unit prototype ID.
        unit: UnitTypeId,
        /// Trait field carrying the dangling reference.
        field: &'static str,
        /// Missing target unit prototype ID.
        target: UnitTypeId,
    },
    /// Duplicate non-empty turret mount name detected on the same unit.
    #[error("unit {unit:?} has duplicate turret name '{turret}'")]
    DuplicateTurretName {
        /// Owning unit prototype ID.
        unit: UnitTypeId,
        /// Duplicated turret mount name.
        turret: String,
    },
    /// Turret referenced a weapon index outside the owning unit's `weapons` vector.
    #[error(
        "unit {unit:?} turret '{turret}' references weapon index {weapon_index} (unit has {weapon_count} weapons)"
    )]
    InvalidTurretWeaponIndex {
        /// Owning unit prototype ID.
        unit: UnitTypeId,
        /// Offending turret mount name.
        turret: String,
        /// Out-of-bounds weapon index.
        weapon_index: usize,
        /// Length of the owning unit's `weapons` vector.
        weapon_count: usize,
    },
    /// Turret referenced an unknown parent turret mount on the same unit.
    #[error("unit {unit:?} turret '{turret}' references unknown parent turret '{parent}'")]
    InvalidTurretParent {
        /// Owning unit prototype ID.
        unit: UnitTypeId,
        /// Offending turret mount name.
        turret: String,
        /// Missing parent mount name.
        parent: String,
    },
    /// Turret parent hierarchy or delay-master graph contains a cycle.
    #[error("unit {unit:?} turret '{turret}' has cyclic {field} link")]
    CyclicTurretLink {
        /// Owning unit prototype ID.
        unit: UnitTypeId,
        /// Offending turret mount name.
        turret: String,
        /// Field forming the cycle (`"parent"` or `"link_delay_master"`).
        field: &'static str,
    },
    /// Turret link index (`link_reload_with` or `link_delay_master`) is out of bounds or self-referential.
    #[error(
        "unit {unit:?} turret '{turret}' has invalid {field} index {index} (unit has {turret_count} turrets)"
    )]
    InvalidTurretLinkIndex {
        /// Owning unit prototype ID.
        unit: UnitTypeId,
        /// Offending turret mount name.
        turret: String,
        /// Offending link field name.
        field: &'static str,
        /// Invalid turret index.
        index: usize,
        /// Total turret count on the owning unit.
        turret_count: usize,
    },
    /// Weapon or ability referenced an unknown unit prototype by code name.
    #[error("{kind} '{code_name}'.{field} references unknown unit '{reference}'")]
    UnknownUnitCodeRef {
        /// Referencing prototype category (`"ability"`).
        kind: &'static str,
        /// Referencing prototype code name.
        code_name: String,
        /// Field carrying the dangling reference.
        field: &'static str,
        /// Unresolved unit code name.
        reference: String,
    },
    /// Weapon referenced an unknown child weapon prototype by code name.
    #[error("{kind} '{code_name}'.{field} references unknown weapon '{reference}'")]
    UnknownWeaponCodeRef {
        /// Referencing prototype category (`"weapon"`).
        kind: &'static str,
        /// Referencing prototype code name.
        code_name: String,
        /// Field carrying the dangling reference.
        field: &'static str,
        /// Unresolved weapon code name.
        reference: String,
    },
    /// Non-finite floating-point value (`NaN` or `±Inf`) encountered during registry bake.
    #[error("{kind} '{code_name}'.{field} contains non-finite float")]
    NonFiniteFloat {
        /// Prototype category (`"unit"`, `"weapon"`, or `"ability"`).
        kind: &'static str,
        /// Prototype code name.
        code_name: String,
        /// Field carrying the non-finite float.
        field: &'static str,
    },
    /// Registry schema version does not match [`REGISTRY_SCHEMA_VERSION`].
    #[error("unsupported registry schema version {found} (expected {expected})")]
    UnsupportedSchemaVersion {
        /// Schema version encoded in the registry.
        found: u32,
        /// Expected [`REGISTRY_SCHEMA_VERSION`].
        expected: u32,
    },
    /// Registry simulation tick rate does not match [`SIM_TICK_HZ`].
    #[error("unsupported registry tick rate {found} Hz (expected {expected} Hz)")]
    UnsupportedTickRate {
        /// Tick rate encoded in the registry.
        found: u32,
        /// Expected [`SIM_TICK_HZ`].
        expected: u32,
    },
    /// Prototype IDs are not sorted in strictly ascending order.
    #[error("{kind} prototype IDs are not sorted in strictly ascending order")]
    UnsortedIds {
        /// Prototype category (`"unit"`, `"weapon"`, or `"ability"`).
        kind: &'static str,
    },
    /// Non-canonical `-0.0` floating-point value encountered during registry validation.
    #[error("{kind} '{code_name}'.{field} contains non-canonical negative zero")]
    NonCanonicalNegativeZero {
        /// Prototype category (`"unit"`, `"weapon"`, or `"ability"`).
        kind: &'static str,
        /// Prototype code name.
        code_name: String,
        /// Field carrying `-0.0`.
        field: &'static str,
    },
    /// Baked `content_hash` does not match the recomputed canonical BLAKE3 digest.
    #[error("registry content_hash does not match recomputed canonical BLAKE3 digest")]
    ContentHashMismatch,
    /// Canonical serialization failed during hashing.
    #[error("failed to serialize registry for BLAKE3 hashing: {0}")]
    Serialization(String),
}

/// Canonical payload hashed to derive [`BakedRegistry::content_hash`].
#[derive(Serialize)]
struct CanonicalRegistryHashInput<'a> {
    schema_version: u32,
    sim_tick_hz: u32,
    mods: &'a [ModManifestMeta],
    units: &'a [UnitProto],
    weapons: &'a [WeaponProto],
    abilities: &'a [AbilityProto],
}

/// Immutable, deterministically ordered gameplay content registry with a BLAKE3 digest.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BakedRegistry {
    /// Registry binary schema version.
    pub schema_version: u32,
    /// Locked simulation tick rate (`SIM_TICK_HZ = 60`).
    pub sim_tick_hz: u32,
    /// Loaded mods in deterministic load order.
    pub mods: Vec<ModManifestMeta>,
    /// Unit prototypes sorted strictly by [`UnitTypeId`].
    pub units: Vec<UnitProto>,
    /// Weapon prototypes sorted strictly by [`WeaponId`].
    pub weapons: Vec<WeaponProto>,
    /// Ability prototypes sorted strictly by [`AbilityId`].
    pub abilities: Vec<AbilityProto>,
    /// Canonical BLAKE3 digest across schema, tick rate, mods, and all sorted prototypes.
    pub content_hash: [u8; 32],
}

impl BakedRegistry {
    /// Deterministically sorts, validates, and BLAKE3-hashes a content registry.
    ///
    /// Independent of input vector ordering for `units`, `weapons`, and `abilities`,
    /// guaranteeing identical `content_hash` values across every platform and peer.
    ///
    /// # Errors
    /// Returns [`RegistryError`] if duplicate IDs or dangling weapon/ability references exist.
    pub fn bake(
        mods: Vec<ModManifestMeta>,
        mut units: Vec<UnitProto>,
        mut weapons: Vec<WeaponProto>,
        mut abilities: Vec<AbilityProto>,
    ) -> Result<Self, RegistryError> {
        check_unique_mod_ids(&mods)?;

        units.sort_by_key(|u| u.id);
        weapons.sort_by_key(|w| w.id);
        abilities.sort_by_key(|a| a.id);

        for pair in units.windows(2) {
            if pair[0].id == pair[1].id {
                return Err(RegistryError::DuplicateUnitId(pair[0].id));
            }
        }
        for pair in weapons.windows(2) {
            if pair[0].id == pair[1].id {
                return Err(RegistryError::DuplicateWeaponId(pair[0].id));
            }
        }
        for pair in abilities.windows(2) {
            if pair[0].id == pair[1].id {
                return Err(RegistryError::DuplicateAbilityId(pair[0].id));
            }
        }

        check_unique_code_names("unit", units.iter().map(|u| u.code_name.as_str()))?;
        check_unique_code_names("weapon", weapons.iter().map(|w| w.code_name.as_str()))?;
        check_unique_code_names("ability", abilities.iter().map(|a| a.code_name.as_str()))?;

        for unit in &mut units {
            canonicalize_unit_floats(unit)?;
        }
        for weapon in &mut weapons {
            canonicalize_weapon_floats(weapon)?;
        }
        for ability in &mut abilities {
            canonicalize_ability_floats(ability)?;
        }

        let valid_unit_ids: Vec<UnitTypeId> = units.iter().map(|u| u.id).collect();
        for unit in &mut units {
            validate_and_resolve_unit_refs(unit, &valid_unit_ids, &weapons, &abilities)?;
        }
        validate_weapon_and_ability_code_refs(&units, &weapons, &abilities)?;

        let content_hash = compute_registry_hash(
            REGISTRY_SCHEMA_VERSION,
            SIM_TICK_HZ,
            &mods,
            &units,
            &weapons,
            &abilities,
        )?;

        Ok(Self {
            schema_version: REGISTRY_SCHEMA_VERSION,
            sim_tick_hz: SIM_TICK_HZ,
            mods,
            units,
            weapons,
            abilities,
            content_hash,
        })
    }

    /// Recomputes the canonical BLAKE3 digest and verifies it matches `self.content_hash`.
    #[must_use]
    pub fn verify_hash(&self) -> bool {
        compute_registry_hash(
            self.schema_version,
            self.sim_tick_hz,
            &self.mods,
            &self.units,
            &self.weapons,
            &self.abilities,
        )
        .is_ok_and(|computed| computed == self.content_hash)
    }

    /// Validates all structural, schema, tick-rate, float, reference, and digest invariants.
    ///
    /// # Errors
    /// Returns [`RegistryError`] if the schema version or tick rate is unsupported, prototype IDs
    /// are unsorted or duplicated, code names collide, floats are non-finite or `-0.0`, prototype
    /// references are invalid, or `content_hash` does not match the recomputed canonical digest.
    pub fn validate(&self) -> Result<(), RegistryError> {
        if self.schema_version != REGISTRY_SCHEMA_VERSION {
            return Err(RegistryError::UnsupportedSchemaVersion {
                found: self.schema_version,
                expected: REGISTRY_SCHEMA_VERSION,
            });
        }
        if self.sim_tick_hz != SIM_TICK_HZ {
            return Err(RegistryError::UnsupportedTickRate {
                found: self.sim_tick_hz,
                expected: SIM_TICK_HZ,
            });
        }
        check_unique_mod_ids(&self.mods)?;
        for pair in self.units.windows(2) {
            if pair[0].id == pair[1].id {
                return Err(RegistryError::DuplicateUnitId(pair[0].id));
            }
            if pair[0].id > pair[1].id {
                return Err(RegistryError::UnsortedIds { kind: "unit" });
            }
        }
        for pair in self.weapons.windows(2) {
            if pair[0].id == pair[1].id {
                return Err(RegistryError::DuplicateWeaponId(pair[0].id));
            }
            if pair[0].id > pair[1].id {
                return Err(RegistryError::UnsortedIds { kind: "weapon" });
            }
        }
        for pair in self.abilities.windows(2) {
            if pair[0].id == pair[1].id {
                return Err(RegistryError::DuplicateAbilityId(pair[0].id));
            }
            if pair[0].id > pair[1].id {
                return Err(RegistryError::UnsortedIds { kind: "ability" });
            }
        }

        check_unique_code_names("unit", self.units.iter().map(|u| u.code_name.as_str()))?;
        check_unique_code_names("weapon", self.weapons.iter().map(|w| w.code_name.as_str()))?;
        check_unique_code_names(
            "ability",
            self.abilities.iter().map(|a| a.code_name.as_str()),
        )?;

        for unit in &self.units {
            validate_unit_floats(unit)?;
        }
        for weapon in &self.weapons {
            validate_weapon_floats(weapon)?;
        }
        for ability in &self.abilities {
            validate_ability_floats(ability)?;
        }

        let valid_unit_ids: Vec<UnitTypeId> = self.units.iter().map(|u| u.id).collect();
        for unit in &self.units {
            validate_unit_refs(unit, &valid_unit_ids, &self.weapons, &self.abilities)?;
        }
        validate_weapon_and_ability_code_refs(&self.units, &self.weapons, &self.abilities)?;

        if !self.verify_hash() {
            return Err(RegistryError::ContentHashMismatch);
        }
        Ok(())
    }

    /// Looks up a baked unit prototype by [`UnitTypeId`] in `O(log N)`.
    #[must_use]
    pub fn unit(&self, id: UnitTypeId) -> Option<&UnitProto> {
        self.units
            .binary_search_by_key(&id, |u| u.id)
            .ok()
            .and_then(|idx| self.units.get(idx))
    }

    /// Looks up a baked weapon prototype by [`WeaponId`] in `O(log N)`.
    #[must_use]
    pub fn weapon(&self, id: WeaponId) -> Option<&WeaponProto> {
        self.weapons
            .binary_search_by_key(&id, |w| w.id)
            .ok()
            .and_then(|idx| self.weapons.get(idx))
    }

    /// Looks up a baked ability prototype by [`AbilityId`] in `O(log N)`.
    #[must_use]
    pub fn ability(&self, id: AbilityId) -> Option<&AbilityProto> {
        self.abilities
            .binary_search_by_key(&id, |a| a.id)
            .ok()
            .and_then(|idx| self.abilities.get(idx))
    }

    /// Resolve a qualified unit or a short player-facing name.
    #[must_use]
    pub fn unit_by_code_name(&self, code: &str) -> Option<&UnitProto> {
        resolve_code(&self.units, code, |u| &u.code_name)
    }

    /// Resolve a qualified weapon or a short player-facing name.
    #[must_use]
    pub fn weapon_by_code_name(&self, code: &str) -> Option<&WeaponProto> {
        resolve_code(&self.weapons, code, |w| &w.code_name)
    }

    /// Resolve a qualified ability or a short player-facing name.
    #[must_use]
    pub fn ability_by_code_name(&self, code: &str) -> Option<&AbilityProto> {
        resolve_code(&self.abilities, code, |a| &a.code_name)
    }

    /// Serializes this [`BakedRegistry`] to canonical `postcard` bytes.
    ///
    /// # Errors
    /// Returns [`RegistryError::Serialization`] if `postcard` encoding fails.
    pub fn to_postcard_bytes(&self) -> Result<Vec<u8>, RegistryError> {
        postcard::to_stdvec(self).map_err(|err| RegistryError::Serialization(err.to_string()))
    }

    /// Deserializes and validates a [`BakedRegistry`] from `postcard` bytes, rejecting trailing bytes.
    ///
    /// # Errors
    /// Returns [`RegistryError`] if `postcard` decoding fails, trailing bytes remain, or
    /// [`Self::validate`] fails.
    pub fn from_postcard_bytes(bytes: &[u8]) -> Result<Self, RegistryError> {
        let (registry, remainder): (Self, &[u8]) = postcard::take_from_bytes(bytes)
            .map_err(|err| RegistryError::Serialization(err.to_string()))?;
        if !remainder.is_empty() {
            return Err(RegistryError::Serialization(format!(
                "unexpected {} trailing byte(s) in BakedRegistry postcard payload",
                remainder.len()
            )));
        }
        registry.validate()?;
        Ok(registry)
    }
}

fn validate_and_resolve_unit_refs(
    unit: &mut UnitProto,
    valid_unit_ids: &[UnitTypeId],
    weapons: &[WeaponProto],
    abilities: &[AbilityProto],
) -> Result<(), RegistryError> {
    let has_unit = |target: UnitTypeId| valid_unit_ids.binary_search(&target).is_ok();
    unit.traits.module_weapon_ids.clear();
    for (&slot, reference) in &unit.traits.module_weapons {
        let Some(weapon) = weapons.iter().find(|w| w.code_name == *reference) else {
            return Err(RegistryError::UnknownModuleWeapon {
                unit: unit.id,
                slot,
                reference: reference.clone(),
            });
        };
        unit.traits.module_weapon_ids.insert(slot, weapon.id);
    }
    for &weapon_id in &unit.weapons {
        if weapons.binary_search_by_key(&weapon_id, |w| w.id).is_err() {
            return Err(RegistryError::UnknownWeaponRef {
                unit: unit.id,
                weapon: weapon_id,
            });
        }
    }
    for &ability_id in &unit.abilities {
        if let Ok(idx) = abilities.binary_search_by_key(&ability_id, |a| a.id) {
            if let Some(slot) = abilities[idx].effect_kind().module_weapon_slot()
                && !unit.supports_module(slot)
            {
                return Err(RegistryError::UnknownModuleWeapon {
                    unit: unit.id,
                    slot,
                    reference: "missing module_weapons entry".into(),
                });
            }
        } else {
            return Err(RegistryError::UnknownAbilityRef {
                unit: unit.id,
                ability: ability_id,
            });
        }
    }
    for (field, refs) in [
        ("can_build", Some(unit.traits.can_build.as_slice())),
        ("can_produce", Some(unit.traits.can_produce.as_slice())),
        ("upgrade_to", Some(unit.traits.upgrade_to.as_slice())),
        (
            "force_nano_build_units",
            unit.traits.force_nano_build_units.as_deref(),
        ),
        (
            "produces_deployed_units",
            unit.traits.produces_deployed_units.as_deref(),
        ),
    ] {
        if let Some(list) = refs {
            for &target in list {
                if !has_unit(target) {
                    return Err(RegistryError::UnknownUnitRef {
                        unit: unit.id,
                        field,
                        target,
                    });
                }
            }
        }
    }
    if let Some(target) = unit.traits.revert_to
        && !has_unit(target)
    {
        return Err(RegistryError::UnknownUnitRef {
            unit: unit.id,
            field: "revert_to",
            target,
        });
    }
    validate_unit_turrets(unit.id, unit.weapons.len(), &unit.traits.turrets)
}

fn validate_unit_refs(
    unit: &UnitProto,
    valid_unit_ids: &[UnitTypeId],
    weapons: &[WeaponProto],
    abilities: &[AbilityProto],
) -> Result<(), RegistryError> {
    let has_unit = |target: UnitTypeId| valid_unit_ids.binary_search(&target).is_ok();
    if unit.traits.module_weapon_ids.len() != unit.traits.module_weapons.len() {
        return Err(RegistryError::UnknownModuleWeapon {
            unit: unit.id,
            slot: ModularSlotKind::Empty,
            reference: "module_weapon_ids length does not match module_weapons".into(),
        });
    }
    for (&slot, reference) in &unit.traits.module_weapons {
        let Some(weapon) = weapons.iter().find(|w| w.code_name == *reference) else {
            return Err(RegistryError::UnknownModuleWeapon {
                unit: unit.id,
                slot,
                reference: reference.clone(),
            });
        };
        if unit.traits.module_weapon_ids.get(&slot) != Some(&weapon.id) {
            return Err(RegistryError::UnknownModuleWeapon {
                unit: unit.id,
                slot,
                reference: reference.clone(),
            });
        }
    }
    for &weapon_id in &unit.weapons {
        if weapons.binary_search_by_key(&weapon_id, |w| w.id).is_err() {
            return Err(RegistryError::UnknownWeaponRef {
                unit: unit.id,
                weapon: weapon_id,
            });
        }
    }
    for &ability_id in &unit.abilities {
        if let Ok(idx) = abilities.binary_search_by_key(&ability_id, |a| a.id) {
            if let Some(slot) = abilities[idx].effect_kind().module_weapon_slot()
                && !unit.supports_module(slot)
            {
                return Err(RegistryError::UnknownModuleWeapon {
                    unit: unit.id,
                    slot,
                    reference: "missing module_weapons entry".into(),
                });
            }
        } else {
            return Err(RegistryError::UnknownAbilityRef {
                unit: unit.id,
                ability: ability_id,
            });
        }
    }
    for (field, refs) in [
        ("can_build", Some(unit.traits.can_build.as_slice())),
        ("can_produce", Some(unit.traits.can_produce.as_slice())),
        ("upgrade_to", Some(unit.traits.upgrade_to.as_slice())),
        (
            "force_nano_build_units",
            unit.traits.force_nano_build_units.as_deref(),
        ),
        (
            "produces_deployed_units",
            unit.traits.produces_deployed_units.as_deref(),
        ),
    ] {
        if let Some(list) = refs {
            for &target in list {
                if !has_unit(target) {
                    return Err(RegistryError::UnknownUnitRef {
                        unit: unit.id,
                        field,
                        target,
                    });
                }
            }
        }
    }
    if let Some(target) = unit.traits.revert_to
        && !has_unit(target)
    {
        return Err(RegistryError::UnknownUnitRef {
            unit: unit.id,
            field: "revert_to",
            target,
        });
    }
    validate_unit_turrets(unit.id, unit.weapons.len(), &unit.traits.turrets)
}

fn check_unique_turret_names(
    unit_id: UnitTypeId,
    turrets: &[TurretProto],
) -> Result<(), RegistryError> {
    let mut seen_names = BTreeSet::new();
    for turret in turrets {
        if !turret.name.is_empty() && !seen_names.insert(turret.name.as_str()) {
            return Err(RegistryError::DuplicateTurretName {
                unit: unit_id,
                turret: turret.name.clone(),
            });
        }
    }
    Ok(())
}

fn validate_unit_turrets(
    unit_id: UnitTypeId,
    weapon_count: usize,
    turrets: &[TurretProto],
) -> Result<(), RegistryError> {
    check_unique_turret_names(unit_id, turrets)?;
    let turret_count = turrets.len();
    for (idx, turret) in turrets.iter().enumerate() {
        if turret.can_shoot != Some(false) && turret.weapon_index >= weapon_count {
            return Err(RegistryError::InvalidTurretWeaponIndex {
                unit: unit_id,
                turret: turret.name.clone(),
                weapon_index: turret.weapon_index,
                weapon_count,
            });
        }
        if let Some(sw_idx) = turret.submerged_weapon_index
            && sw_idx >= weapon_count
        {
            return Err(RegistryError::InvalidTurretWeaponIndex {
                unit: unit_id,
                turret: turret.name.clone(),
                weapon_index: sw_idx,
                weapon_count,
            });
        }
        if let Some(parent_name) = &turret.parent {
            let Some(parent_idx) = turrets.iter().position(|t| t.name == *parent_name) else {
                return Err(RegistryError::InvalidTurretParent {
                    unit: unit_id,
                    turret: turret.name.clone(),
                    parent: parent_name.clone(),
                });
            };
            if parent_idx == idx {
                return Err(RegistryError::CyclicTurretLink {
                    unit: unit_id,
                    turret: turret.name.clone(),
                    field: "parent",
                });
            }
            let mut cursor = Some(parent_idx);
            let mut steps = 0usize;
            while let Some(cur) = cursor {
                if cur == idx || steps > turret_count {
                    return Err(RegistryError::CyclicTurretLink {
                        unit: unit_id,
                        turret: turret.name.clone(),
                        field: "parent",
                    });
                }
                steps += 1;
                cursor = turrets[cur]
                    .parent
                    .as_deref()
                    .and_then(|p| turrets.iter().position(|t| t.name == p));
            }
        }
        if let Some(linked_idx) = turret.link_reload_with
            && (linked_idx >= turret_count || linked_idx == idx)
        {
            return Err(RegistryError::InvalidTurretLinkIndex {
                unit: unit_id,
                turret: turret.name.clone(),
                field: "link_reload_with",
                index: linked_idx,
                turret_count,
            });
        }
        if let Some(master_idx) = turret.link_delay_master {
            if master_idx >= turret_count {
                return Err(RegistryError::InvalidTurretLinkIndex {
                    unit: unit_id,
                    turret: turret.name.clone(),
                    field: "link_delay_master",
                    index: master_idx,
                    turret_count,
                });
            }
            if master_idx == idx {
                return Err(RegistryError::CyclicTurretLink {
                    unit: unit_id,
                    turret: turret.name.clone(),
                    field: "link_delay_master",
                });
            }
            let mut cursor = Some(master_idx);
            let mut steps = 0usize;
            while let Some(cur) = cursor {
                if cur == idx || steps > turret_count {
                    return Err(RegistryError::CyclicTurretLink {
                        unit: unit_id,
                        turret: turret.name.clone(),
                        field: "link_delay_master",
                    });
                }
                steps += 1;
                cursor = turrets.get(cur).and_then(|t| t.link_delay_master);
            }
        }
    }
    Ok(())
}

fn validate_weapon_and_ability_code_refs(
    units: &[UnitProto],
    weapons: &[WeaponProto],
    abilities: &[AbilityProto],
) -> Result<(), RegistryError> {
    for weapon in weapons {
        if let Some(target) = &weapon.traits.spawn_on_expiry_weapon
            && resolve_code(weapons, target, |w| &w.code_name).is_none()
        {
            return Err(RegistryError::UnknownWeaponCodeRef {
                kind: "weapon",
                code_name: weapon.code_name.clone(),
                field: "spawn_on_expiry_weapon",
                reference: target.clone(),
            });
        }
    }
    for ability in abilities {
        if let Some(target) = &ability.transform_target
            && resolve_code(units, target, |u| &u.code_name).is_none()
        {
            return Err(RegistryError::UnknownUnitCodeRef {
                kind: "ability",
                code_name: ability.code_name.clone(),
                field: "transform_target",
                reference: target.clone(),
            });
        }
        if let Some(target) = &ability.spawn_unit
            && resolve_code(units, target, |u| &u.code_name).is_none()
        {
            return Err(RegistryError::UnknownUnitCodeRef {
                kind: "ability",
                code_name: ability.code_name.clone(),
                field: "spawn_unit",
                reference: target.clone(),
            });
        }
    }
    Ok(())
}

fn canonicalize_opt_f32(
    val: &mut Option<f32>,
    kind: &'static str,
    code_name: &str,
    field: &'static str,
) -> Result<(), RegistryError> {
    if let Some(v) = val {
        if !v.is_finite() {
            return Err(RegistryError::NonFiniteFloat {
                kind,
                code_name: code_name.to_owned(),
                field,
            });
        }
        if *v == 0.0 {
            *v = 0.0;
        }
    }
    Ok(())
}

fn validate_opt_f32(
    val: Option<f32>,
    kind: &'static str,
    code_name: &str,
    field: &'static str,
) -> Result<(), RegistryError> {
    if let Some(v) = val {
        if !v.is_finite() {
            return Err(RegistryError::NonFiniteFloat {
                kind,
                code_name: code_name.to_owned(),
                field,
            });
        }
        if v == 0.0 && v.is_sign_negative() {
            return Err(RegistryError::NonCanonicalNegativeZero {
                kind,
                code_name: code_name.to_owned(),
                field,
            });
        }
    }
    Ok(())
}

fn validate_unit_floats(unit: &UnitProto) -> Result<(), RegistryError> {
    let code = unit.code_name.as_str();
    let tr = &unit.traits;
    for (field, val) in [
        ("upgrade_rate", tr.upgrade_rate),
        ("direct_build_time_seconds", tr.direct_build_time_seconds),
        ("move_acceleration", tr.move_acceleration),
        ("move_deceleration", tr.move_deceleration),
        ("target_height", tr.target_height),
        ("contact_mass", tr.contact_mass),
        ("display_height", tr.display_height),
        ("turn_rate_deg_per_tick", tr.turn_rate_deg_per_tick),
        ("max_attack_range_px", tr.max_attack_range_px),
        ("ui_target_radius_px", tr.ui_target_radius_px),
        ("ai_upgrade_priority", tr.ai_upgrade_priority),
        ("melee_engage_range_px", tr.melee_engage_range_px),
    ] {
        validate_opt_f32(val, "unit", code, field)?;
    }
    if let Some(ld) = &tr.laser_defense {
        for (field, val) in [
            ("laser_defense.offset_x_px", ld.offset_x_px),
            ("laser_defense.offset_y_px", ld.offset_y_px),
            ("laser_defense.barrel_px", ld.barrel_px),
        ] {
            validate_opt_f32(val, "unit", code, field)?;
        }
    }
    for turret in &tr.turrets {
        for (field, val) in [
            ("turrets.firing_arc_deg", turret.firing_arc_deg),
            ("turrets.offset_fwd_tiles", turret.offset_fwd_tiles),
            ("turrets.offset_lat_tiles", turret.offset_lat_tiles),
            ("turrets.limiting_range_px", turret.limiting_range_px),
            (
                "turrets.limiting_min_range_px",
                turret.limiting_min_range_px,
            ),
            ("turrets.turn_accel_deg", turret.turn_accel_deg),
            ("turrets.turn_decel_deg", turret.turn_decel_deg),
            ("turrets.recoil_offset_px", turret.recoil_offset_px),
            ("turrets.recoil_out_ticks", turret.recoil_out_ticks),
            ("turrets.recoil_return_ticks", turret.recoil_return_ticks),
            ("turrets.barrel_x_px", turret.barrel_x_px),
            ("turrets.barrel_y_px", turret.barrel_y_px),
            ("turrets.barrel_odd_dx_px", turret.barrel_odd_dx_px),
            ("turrets.barrel_height_px", turret.barrel_height_px),
            ("turrets.y_axis_scaling", turret.y_axis_scaling),
            (
                "turrets.warmup_shoot_delay_transfer",
                turret.warmup_shoot_delay_transfer,
            ),
            ("turrets.warmup_calldown_rate", turret.warmup_calldown_rate),
            (
                "turrets.reload_delay_ticks_f32",
                turret.reload_delay_ticks_f32,
            ),
            (
                "turrets.deployed_delay_ticks_f32",
                turret.deployed_delay_ticks_f32,
            ),
            ("turrets.aim_offset_spread", turret.aim_offset_spread),
        ] {
            validate_opt_f32(val, "unit", code, field)?;
        }
    }
    Ok(())
}

fn validate_weapon_floats(weapon: &WeaponProto) -> Result<(), RegistryError> {
    let code = weapon.code_name.as_str();
    let tr = &weapon.traits;
    for (field, val) in [
        ("energy_per_shot_f32", tr.energy_per_shot_f32),
        ("target_ground_spread_px", tr.target_ground_spread_px),
        ("speed_spread", tr.speed_spread),
        (
            "mount_turn_rate_deg_per_sec",
            tr.mount_turn_rate_deg_per_sec,
        ),
        ("energy_per_salvo_shot", tr.energy_per_salvo_shot),
        (
            "split_target_ground_spread_px",
            tr.split_target_ground_spread_px,
        ),
        ("reload_delay_ticks_f32", tr.reload_delay_ticks_f32),
        ("sweep_offset_px", tr.sweep_offset_px),
        (
            "sweep_offset_from_target_radius",
            tr.sweep_offset_from_target_radius,
        ),
        ("sweep_speed", tr.sweep_speed),
    ] {
        validate_opt_f32(val, "weapon", code, field)?;
    }
    if let Some(flight) = &tr.flight {
        for (field, val) in [
            ("flight.initial_speed", flight.initial_speed),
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
            (
                "flight.delay_move_height_tiles",
                flight.delay_move_height_tiles,
            ),
            ("flight.muzzle_offset_tiles", flight.muzzle_offset_tiles),
            ("flight.vertical_speed_px", flight.vertical_speed_px),
            ("flight.gravity_px", flight.gravity_px),
            ("flight.fixed_arc_rate_px", flight.fixed_arc_rate_px),
            ("flight.true_gravity_px", flight.true_gravity_px),
            ("flight.turn_when_near_deg", flight.turn_when_near_deg),
            ("flight.wobble_amplitude_px", flight.wobble_amplitude_px),
            ("flight.wobble_period_ticks", flight.wobble_period_ticks),
        ] {
            validate_opt_f32(val, "weapon", code, field)?;
        }
    }
    Ok(())
}

fn validate_ability_floats(ability: &AbilityProto) -> Result<(), RegistryError> {
    let code = ability.code_name.as_str();
    for (field, val) in [
        ("build_speed_rate", ability.build_speed_rate),
        ("boost_speed_mult", ability.boost_speed_mult),
        (
            "boost_turn_rate_deg_per_tick",
            ability.boost_turn_rate_deg_per_tick,
        ),
        (
            "boost_energy_drain_per_tick",
            ability.boost_energy_drain_per_tick,
        ),
        ("blink_range_tiles", ability.blink_range_tiles),
    ] {
        validate_opt_f32(val, "ability", code, field)?;
    }
    Ok(())
}

fn canonicalize_unit_floats(unit: &mut UnitProto) -> Result<(), RegistryError> {
    let code = unit.code_name.as_str();
    let tr = &mut unit.traits;
    for (field, slot) in [
        ("upgrade_rate", &mut tr.upgrade_rate),
        (
            "direct_build_time_seconds",
            &mut tr.direct_build_time_seconds,
        ),
        ("move_acceleration", &mut tr.move_acceleration),
        ("move_deceleration", &mut tr.move_deceleration),
        ("target_height", &mut tr.target_height),
        ("contact_mass", &mut tr.contact_mass),
        ("display_height", &mut tr.display_height),
        ("turn_rate_deg_per_tick", &mut tr.turn_rate_deg_per_tick),
        ("max_attack_range_px", &mut tr.max_attack_range_px),
        ("ui_target_radius_px", &mut tr.ui_target_radius_px),
        ("ai_upgrade_priority", &mut tr.ai_upgrade_priority),
        ("melee_engage_range_px", &mut tr.melee_engage_range_px),
    ] {
        canonicalize_opt_f32(slot, "unit", code, field)?;
    }
    if let Some(ld) = &mut tr.laser_defense {
        for (field, slot) in [
            ("laser_defense.offset_x_px", &mut ld.offset_x_px),
            ("laser_defense.offset_y_px", &mut ld.offset_y_px),
            ("laser_defense.barrel_px", &mut ld.barrel_px),
        ] {
            canonicalize_opt_f32(slot, "unit", code, field)?;
        }
    }
    for turret in &mut tr.turrets {
        for (field, slot) in [
            ("turrets.firing_arc_deg", &mut turret.firing_arc_deg),
            ("turrets.offset_fwd_tiles", &mut turret.offset_fwd_tiles),
            ("turrets.offset_lat_tiles", &mut turret.offset_lat_tiles),
            ("turrets.limiting_range_px", &mut turret.limiting_range_px),
            (
                "turrets.limiting_min_range_px",
                &mut turret.limiting_min_range_px,
            ),
            ("turrets.turn_accel_deg", &mut turret.turn_accel_deg),
            ("turrets.turn_decel_deg", &mut turret.turn_decel_deg),
            ("turrets.recoil_offset_px", &mut turret.recoil_offset_px),
            ("turrets.recoil_out_ticks", &mut turret.recoil_out_ticks),
            (
                "turrets.recoil_return_ticks",
                &mut turret.recoil_return_ticks,
            ),
            ("turrets.barrel_x_px", &mut turret.barrel_x_px),
            ("turrets.barrel_y_px", &mut turret.barrel_y_px),
            ("turrets.barrel_odd_dx_px", &mut turret.barrel_odd_dx_px),
            ("turrets.barrel_height_px", &mut turret.barrel_height_px),
            ("turrets.y_axis_scaling", &mut turret.y_axis_scaling),
            (
                "turrets.warmup_shoot_delay_transfer",
                &mut turret.warmup_shoot_delay_transfer,
            ),
            (
                "turrets.warmup_calldown_rate",
                &mut turret.warmup_calldown_rate,
            ),
            (
                "turrets.reload_delay_ticks_f32",
                &mut turret.reload_delay_ticks_f32,
            ),
            (
                "turrets.deployed_delay_ticks_f32",
                &mut turret.deployed_delay_ticks_f32,
            ),
            ("turrets.aim_offset_spread", &mut turret.aim_offset_spread),
        ] {
            canonicalize_opt_f32(slot, "unit", code, field)?;
        }
    }
    Ok(())
}

fn canonicalize_weapon_floats(weapon: &mut WeaponProto) -> Result<(), RegistryError> {
    let code = weapon.code_name.as_str();
    let tr = &mut weapon.traits;
    for (field, slot) in [
        ("energy_per_shot_f32", &mut tr.energy_per_shot_f32),
        ("target_ground_spread_px", &mut tr.target_ground_spread_px),
        ("speed_spread", &mut tr.speed_spread),
        (
            "mount_turn_rate_deg_per_sec",
            &mut tr.mount_turn_rate_deg_per_sec,
        ),
        ("energy_per_salvo_shot", &mut tr.energy_per_salvo_shot),
        (
            "split_target_ground_spread_px",
            &mut tr.split_target_ground_spread_px,
        ),
        ("reload_delay_ticks_f32", &mut tr.reload_delay_ticks_f32),
        ("sweep_offset_px", &mut tr.sweep_offset_px),
        (
            "sweep_offset_from_target_radius",
            &mut tr.sweep_offset_from_target_radius,
        ),
        ("sweep_speed", &mut tr.sweep_speed),
    ] {
        canonicalize_opt_f32(slot, "weapon", code, field)?;
    }
    if let Some(flight) = &mut tr.flight {
        for (field, slot) in [
            ("flight.initial_speed", &mut flight.initial_speed),
            ("flight.max_speed", &mut flight.max_speed),
            ("flight.acceleration", &mut flight.acceleration),
            (
                "flight.turn_rate_deg_per_tick",
                &mut flight.turn_rate_deg_per_tick,
            ),
            (
                "flight.ballistic_apex_tiles",
                &mut flight.ballistic_apex_tiles,
            ),
            (
                "flight.ballistic_descent_radius_tiles",
                &mut flight.ballistic_descent_radius_tiles,
            ),
            (
                "flight.delay_move_height_tiles",
                &mut flight.delay_move_height_tiles,
            ),
            (
                "flight.muzzle_offset_tiles",
                &mut flight.muzzle_offset_tiles,
            ),
            ("flight.vertical_speed_px", &mut flight.vertical_speed_px),
            ("flight.gravity_px", &mut flight.gravity_px),
            ("flight.fixed_arc_rate_px", &mut flight.fixed_arc_rate_px),
            ("flight.true_gravity_px", &mut flight.true_gravity_px),
            ("flight.turn_when_near_deg", &mut flight.turn_when_near_deg),
            (
                "flight.wobble_amplitude_px",
                &mut flight.wobble_amplitude_px,
            ),
            (
                "flight.wobble_period_ticks",
                &mut flight.wobble_period_ticks,
            ),
        ] {
            canonicalize_opt_f32(slot, "weapon", code, field)?;
        }
    }
    Ok(())
}

fn canonicalize_ability_floats(ability: &mut AbilityProto) -> Result<(), RegistryError> {
    let code = ability.code_name.as_str();
    for (field, slot) in [
        ("build_speed_rate", &mut ability.build_speed_rate),
        ("boost_speed_mult", &mut ability.boost_speed_mult),
        (
            "boost_turn_rate_deg_per_tick",
            &mut ability.boost_turn_rate_deg_per_tick,
        ),
        (
            "boost_energy_drain_per_tick",
            &mut ability.boost_energy_drain_per_tick,
        ),
        ("blink_range_tiles", &mut ability.blink_range_tiles),
    ] {
        canonicalize_opt_f32(slot, "ability", code, field)?;
    }
    Ok(())
}

fn check_unique_mod_ids(mods: &[ModManifestMeta]) -> Result<(), RegistryError> {
    let mut seen = BTreeSet::new();
    for manifest in mods {
        if !seen.insert(manifest.mod_id.as_str()) {
            return Err(RegistryError::DuplicateModId(manifest.mod_id.clone()));
        }
    }
    Ok(())
}

fn check_unique_code_names<'a>(
    kind: &'static str,
    names: impl Iterator<Item = &'a str>,
) -> Result<(), RegistryError> {
    let mut seen = std::collections::BTreeSet::new();
    for name in names {
        if !name.is_empty() && !seen.insert(name) {
            return Err(RegistryError::DuplicateCodeName {
                kind,
                code_name: name.to_owned(),
            });
        }
    }
    Ok(())
}

// Qualified references must match exactly. A short name prefers the base pack,
// then a unique addon. Ambiguity must never depend on registry order.
fn resolve_code<'a, T>(items: &'a [T], code: &str, name: impl Fn(&T) -> &str) -> Option<&'a T> {
    let exact = items.iter().find(|p| name(p) == code);
    if exact.is_some() || code.contains(':') {
        return exact;
    }
    let mut matches = items.iter().filter(|p| {
        name(p)
            .rsplit_once(':')
            .is_some_and(|(_, local)| local == code)
    });
    let first = matches.next()?;
    if name(first).starts_with("core:") {
        return Some(first);
    }
    let Some(second) = matches.next() else {
        return Some(first);
    };
    std::iter::once(second)
        .chain(matches)
        .find(|p| name(p).starts_with("core:"))
}

fn compute_registry_hash(
    schema_version: u32,
    sim_tick_hz: u32,
    mods: &[ModManifestMeta],
    units: &[UnitProto],
    weapons: &[WeaponProto],
    abilities: &[AbilityProto],
) -> Result<[u8; 32], RegistryError> {
    let payload = CanonicalRegistryHashInput {
        schema_version,
        sim_tick_hz,
        mods,
        units,
        weapons,
        abilities,
    };
    let bytes = postcard::to_stdvec(&payload)
        .map_err(|err| RegistryError::Serialization(err.to_string()))?;
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"rw-baked-registry-v1");
    hasher.update(&bytes);
    Ok(*hasher.finalize().as_bytes())
}
