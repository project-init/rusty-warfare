//! Simulation gameplay profiles for units, turrets, weapons, economy, and baseline registry.
//!
//! Because `rw_types::UnitProto` and `rw_types::WeaponProto` are frozen Wave 0 contracts,
//! `UnitSimProfile` and `WeaponSimProfile` attach detailed `60 Hz` behavioral parameters
//! (extractor/fabricator economy, multi-turret hierarchy, shields, laser defense, stealth,
//! radar, transports, nukes/anti-nukes, builder capabilities) automatically derived from
//! `BakedRegistry` prototypes and customizable per match or mod.

use rw_types::registry::WeaponClass;
use rw_types::{
    AbilityId, AbilityProto, AngleFx, BakedRegistry, CYBERPUNK_HUD, ChassisSilhouette, Fixed,
    MoveDomain, ProjectileKind, Rgba8, StrategicIcon, TrailStyle, UnitProto, UnitTypeId,
    UnitVisualProto, WeaponId, WeaponProto, WeaponVisualProto, WeaponVisualStyle,
};

/// Declarative core ability ID for the Bug Bee self-destruct action (`DA-012`).
/// Falls back to a non-colliding ID on pre-migration/custom registries via
/// [`crate::SimWorld::resolve_detonate_ability_id`].
pub const BUG_BEE_EXPLODE: AbilityId = AbilityId(31);

pub(crate) static EXPLODE: std::sync::LazyLock<AbilityProto> =
    std::sync::LazyLock::new(|| AbilityProto {
        id: BUG_BEE_EXPLODE,
        code_name: "core:bug_bee_explode".into(),
        effect: Some("bug_bee_explode".into()),
        cast_ticks: Some(60),
        ..AbilityProto::default()
    });

/// Canonical unit type IDs provided by [`default_cyberpunk_registry`].
pub mod unit_ids {
    use rw_types::UnitTypeId;

    /// Starting headquarters (`4000 HP`, `$18/s` passive income).
    pub const COMMAND_CENTER: UnitTypeId = UnitTypeId(1);
    /// Tier 1 Resource Extractor (`$700`, `800 HP`, `$8/s`).
    pub const EXTRACTOR_T1: UnitTypeId = UnitTypeId(2);
    /// Tier 2 Resource Extractor (`+$1400`, `1000 HP`, `$12/s`).
    pub const EXTRACTOR_T2: UnitTypeId = UnitTypeId(3);
    /// Tier 3 Resource Extractor (`+$4000`, `2000 HP`, `$20/s`).
    pub const EXTRACTOR_T3: UnitTypeId = UnitTypeId(4);
    /// Tier 3 Reinforced Extractor (`+$3000`, `4700 HP`, `800 shield`, `$20/s`, self-repair).
    pub const EXTRACTOR_REINFORCED: UnitTypeId = UnitTypeId(5);
    /// Tier 3 Overclocked Extractor (`+$8000`, `1100 HP`, `$30/s`).
    pub const EXTRACTOR_OVERCLOCKED: UnitTypeId = UnitTypeId(6);
    /// Tier 1 Fabricator (`$2200`, `500 HP`, `$2/s`).
    pub const FABRICATOR_T1: UnitTypeId = UnitTypeId(7);
    /// Tier 2 Fabricator (`+$4400`, `1000 HP`, `$7/s`).
    pub const FABRICATOR_T2: UnitTypeId = UnitTypeId(8);
    /// Tier 3 Fabricator (`+$7500`, `2200 HP`, `$14/s`).
    pub const FABRICATOR_T3: UnitTypeId = UnitTypeId(9);
    /// Tier 1 Builder Engineer.
    pub const BUILDER: UnitTypeId = UnitTypeId(10);
    /// Combat Engineer (T2 mobile builder capable of building Nuke Silos).
    pub const COMBAT_ENGINEER: UnitTypeId = UnitTypeId(11);
    /// Land Factory (produces ground combat units & builders).
    pub const LAND_FACTORY: UnitTypeId = UnitTypeId(12);
    /// Air Factory (produces gunships, fighters, transports).
    pub const AIR_FACTORY: UnitTypeId = UnitTypeId(13);
    /// Naval Shipyard (produces ships, submarines, hovercraft).
    pub const NAVAL_FACTORY: UnitTypeId = UnitTypeId(14);
    /// Main Battle Tank (Vanguard Rail-Tank).
    pub const TANK: UnitTypeId = UnitTypeId(15);
    /// Heavy Shielded Multi-Turret Tank.
    pub const HEAVY_TANK: UnitTypeId = UnitTypeId(16);
    /// Long-range Splash Artillery.
    pub const ARTILLERY: UnitTypeId = UnitTypeId(17);
    /// Dedicated Anti-Air Turret.
    pub const AA_TURRET: UnitTypeId = UnitTypeId(18);
    /// Point-defense Laser Defense Tower (intercepts incoming projectiles).
    pub const LASER_DEFENSE: UnitTypeId = UnitTypeId(19);
    /// Long-range Radar & Stealth Detector Array.
    pub const RADAR_TOWER: UnitTypeId = UnitTypeId(20);
    /// Cloaked Stealth Recon Striker.
    pub const STEALTH_STRIKER: UnitTypeId = UnitTypeId(21);
    /// Hovercraft Skirmisher (crosses water and acid swamp; blocked by molten slag).
    pub const HOVER_TANK: UnitTypeId = UnitTypeId(22);
    /// Naval Destroyer (water-only surface combatant).
    pub const NAVAL_DESTROYER: UnitTypeId = UnitTypeId(23);
    /// Attack Submarine (can submerge & fire torpedoes).
    pub const SUBMARINE: UnitTypeId = UnitTypeId(24);
    /// Amphibious Assault Walker (traverses land and water).
    pub const AMPHIBIOUS_MECH: UnitTypeId = UnitTypeId(25);
    /// VTOL Air Gunship.
    pub const GUNSHIP: UnitTypeId = UnitTypeId(26);
    /// Air Transport Dropship (carries ground units).
    pub const DROPSHIP: UnitTypeId = UnitTypeId(27);
    /// Strategic Nuclear Missile Silo.
    pub const NUKE_SILO: UnitTypeId = UnitTypeId(28);
    /// Strategic Anti-Nuke Interceptor Silo.
    pub const ANTI_NUKE: UnitTypeId = UnitTypeId(29);
    /// Lightning Mech (shield-piercing arc weapon).
    pub const LIGHTNING_MECH: UnitTypeId = UnitTypeId(30);
    /// Stationary Repair Bay (repairs allies & assists construction).
    pub const REPAIR_BAY: UnitTypeId = UnitTypeId(31);
}

/// Canonical weapon IDs provided by [`default_cyberpunk_registry`].
pub mod weapon_ids {
    use rw_types::WeaponId;

    /// Standard ballistic tank railgun (`45 dmg`).
    pub const RAILGUN: WeaponId = WeaponId(1);
    /// Secondary coax plasma autocannon (`18 dmg`).
    pub const PLASMA_COAX: WeaponId = WeaponId(2);
    /// Splash artillery shell (`110 dmg`, `3.5` radius).
    pub const ARTILLERY_SHELL: WeaponId = WeaponId(3);
    /// Homing SAM anti-air missile (`60 dmg`).
    pub const SAM_MISSILE: WeaponId = WeaponId(4);
    /// Continuous beam laser (`30 dmg`, instant/beam, undeflectable).
    pub const ION_BEAM: WeaponId = WeaponId(5);
    /// Shield-piercing lightning arc (`55 dmg`, 100% shield pierce).
    pub const LIGHTNING_ARC: WeaponId = WeaponId(6);
    /// Instant-hit sniper rail (`70 dmg`).
    pub const HITSCAN_RAIL: WeaponId = WeaponId(7);
    /// Submarine anti-naval/anti-sub homing torpedo (`75 dmg`).
    pub const TORPEDO: WeaponId = WeaponId(8);
    /// Defensive interceptor payload, never an offensive mount.
    pub const INTERCEPTOR: WeaponId = WeaponId(9);
}

/// Specialization branch for Tier 3 Extractors.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum ExtractorBranch {
    /// Base Tier 1/2/3 extractor.
    Standard,
    /// High-HP, shielded, self-repairing Tier 3 branch.
    Reinforced,
    /// High-yield, lower-HP Tier 3 branch.
    Overclocked,
}

/// High-level simulation archetype of a unit or structure.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum UnitRole {
    /// Standard mobile combatant.
    Combat,
    /// Headquarters structure with passive income.
    CommandCenter,
    /// Resource extractor placed on a `ResourceNode` tile.
    Extractor {
        /// Tech tier (`1..=3`).
        tier: u8,
        /// Optional Tier 3 specialization branch.
        branch: ExtractorBranch,
    },
    /// Land credit fabricator (`1..=3`).
    Fabricator {
        /// Tech tier (`1..=3`).
        tier: u8,
    },
    /// Unit production factory.
    Factory,
    /// Mobile constructor / repair / reclaim engineer.
    Builder,
    /// Static repair & construction assist bay.
    RepairBay,
    /// Static defensive turret.
    Turret,
    /// Point-defense projectile interceptor tower.
    LaserDefense,
    /// Radar & stealth detection array.
    Radar,
    /// Passenger transport craft.
    Transport,
    /// Strategic nuclear missile launcher.
    NukeSilo,
    /// Strategic anti-nuke defense launcher.
    AntiNuke,
}

/// Idle turret sweep specification in bit-exact binary32 representation (`CB-010`).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct IdleSweepSpec {
    /// Half-angle excursion from resting direction in degrees (binary32 bits).
    pub angle_deg_bits: u32,
    /// Ticks between direction reversals before random jitter (binary32 bits).
    pub delay_ticks_bits: u32,
    /// Turn-speed fraction used during idle sweep (binary32 bits).
    pub speed_scale_bits: u32,
    /// Upper bound for deterministic reversal delay jitter draw (`0..=random_delay_max`).
    pub random_delay_max: i32,
}

impl IdleSweepSpec {
    /// Builds an [`IdleSweepSpec`] from explicit degree/tick/scale parameters.
    #[must_use]
    pub const fn new(
        angle_deg: f32,
        delay_ticks: f32,
        speed_scale: f32,
        random_delay_max: i32,
    ) -> Self {
        Self {
            angle_deg_bits: angle_deg.to_bits(),
            delay_ticks_bits: delay_ticks.to_bits(),
            speed_scale_bits: speed_scale.to_bits(),
            random_delay_max,
        }
    }
}

/// Hierarchical turret mount configuration on a unit.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "declarative mount configuration carries independent boolean behavioral flags"
)]
pub struct TurretSpec {
    /// Local mount offset relative to parent chassis or parent turret.
    pub offset: rw_types::Vec2Fx,
    /// Optional parent turret index (`None` = mounted directly on chassis).
    pub parent_turret: Option<usize>,
    /// Weapon fired by this turret.
    pub weapon_id: WeaponId,
    /// Optional alternate weapon swapped onto this mount while submerged.
    pub submerged_weapon_id: Option<WeaponId>,
    /// Angular turn rate in `AngleFx` units per `60 Hz` tick.
    pub turn_rate_per_tick: u16,
    /// Half-width firing arc tolerance around target angle (`32_768` = full 360°).
    pub firing_arc_half: u16,
    /// Maximum allowed traverse from `base_angle_offset` (`32_768` = unrestricted 360°).
    pub max_traverse_half: u16,
    /// Rest angle offset relative to hull/parent forward (`AngleFx::ZERO` = forward, `±90°` = broadsides).
    pub base_angle_offset: AngleFx,
    /// Optional partner turret index sharing single-turret reload cooldown (e.g. `heavy_tank`,
    /// `mega_tank`, `missile_ship`, `flying_fortress` linked turrets).
    pub linked_reload_turret: Option<usize>,
    /// Index of the mount whose shot restarts this mount's delay clock.
    pub link_delay_master: Option<usize>,
    /// Whether `UnitSimProfile::deployed_range_bonus` applies to this turret (`false` on
    /// `support_hovertank` secondary plasma turret whose range stays `260 px` while deployed).
    pub applies_deployed_range_bonus: bool,
    /// Warmup ticks required before full fire rate (e.g. `laser_tank` `60f` charge).
    pub warmup_ticks: u16,
    /// If `true`, `warmup_progress` is NOT reset to `0` after firing (RW `warmupNoReset: true`,
    /// e.g. `turret_t2_flame`: spins up 10f once, then fires every 5f while engaged, cooling down when idle).
    pub warmup_no_reset: bool,
    /// Warmup cooldown decay rate when idle or out of arc, in hundredths of a tick per tick
    /// (RW `warmupCallDownRate * 100`; default `400` = `4.0/t`,
    /// `flame_turret` = `5` = `0.05/t`, `amphibious_jet` = `20` = `0.20/t`,
    /// `tesla_mech` = `30` = `0.30/t`).
    pub warmup_calldown_pct: u16,
    /// Visual/kinematic barrel recoil kick on fire.
    pub recoil_distance: Fixed,
    /// Recoil recovery per tick.
    pub recoil_recovery_per_tick: Fixed,
    /// Optional per-mount inclusive maximum range in pixels (`G04`).
    pub limiting_range_px_bits: Option<u32>,
    /// Optional per-mount inclusive minimum range in pixels (`G04`).
    pub limiting_min_range_px_bits: Option<u32>,
    /// Optional per-mount override for targeting surface units not touching water (`G07`).
    pub can_attack_not_touching_water: Option<bool>,
    /// Whether this mount fires projectiles (`false` = nonshooting parent/pivot; `G05`/`G31`/`G33`/`G54`).
    pub can_shoot: bool,
    /// Whether this mount copies its parent's world angle and alignment (`G05`/`G33`/`G54`).
    pub slave: bool,
    /// Angular acceleration in degrees per tick squared (binary32 bits; `None` = instant clamp).
    pub turn_accel_deg_bits: Option<u32>,
    /// Angular deceleration in degrees per tick squared (binary32 bits; defaults to accel).
    pub turn_decel_deg_bits: Option<u32>,
    /// Authored barrel recoil offset in pixels (binary32 bits; negative kicks back).
    pub recoil_offset_px_bits: u32,
    /// Outward recoil phase duration in ticks (binary32 bits; default `4.0`).
    pub recoil_out_ticks_bits: u32,
    /// Return recoil phase duration in ticks (binary32 bits; default `7.0`).
    pub recoil_return_ticks_bits: u32,
    /// Lateral muzzle offset in pixels (binary32 bits).
    pub barrel_x_px_bits: u32,
    /// Explicit forward muzzle barrel length in pixels (binary32 bits; `None` = legacy pivot).
    pub barrel_y_px_bits: Option<u32>,
    /// Alternating odd-shot lateral muzzle offset in pixels (binary32 bits).
    pub barrel_odd_dx_px_bits: u32,
    /// Vertical muzzle height offset in pixels (binary32 bits).
    pub barrel_height_px_bits: u32,
    /// Vertical pivot height offset in pixels inherited by child mounts (binary32 bits; `P1-17`).
    pub pivot_height_px_bits: u32,
    /// Y-axis foreshortening scale for mount transform (binary32 bits; default `1.0`).
    pub y_axis_scaling_bits: u32,
    /// Maximum reload-delay reduction from retained warmup (binary32 bits; `G24`).
    pub warmup_shoot_delay_transfer_bits: u32,
    /// Continuous retained-warmup decay rate per update (binary32 bits; `G24`).
    pub warmup_calldown_rate_bits: Option<u32>,
    /// Exact per-mount reload delay in binary32 ticks (`G34`).
    pub reload_delay_ticks_f32_bits: Option<u32>,
    /// Exact per-mount deployed reload delay in binary32 ticks (`G55`).
    pub deployed_delay_ticks_f32_bits: Option<u32>,
    /// Per-mount aim spread multiplier relative to target radius (binary32 bits; `G25`).
    pub aim_offset_spread_bits: Option<u32>,
    /// Whether this mount is the designated primary nano/work tool turret (`P1-16`).
    pub is_main_nano_turret: bool,
    /// Whether this turret recenters toward `base_angle_offset` while idle (`CB-010`, default `true`).
    pub should_reset_turret: bool,
    /// Optional non-modular idle sweep parameters (`CB-010`).
    pub idle_sweep: Option<IdleSweepSpec>,
    /// Optional rest angle override (degrees) while the chassis is deployed (`CB-034`).
    pub deployed_idle_angle_deg: Option<i16>,
}

impl TurretSpec {
    /// Local forward coordinate in tiles, before the hull or parent rotates.
    #[must_use]
    pub const fn offset_fwd_tiles(&self) -> Fixed {
        self.offset.x
    }

    /// Full firing tolerance in degrees, after binary angle quantization.
    #[must_use]
    pub const fn firing_arc_deg(&self) -> Fixed {
        Fixed::from_ratio(self.firing_arc_half as i64 * 720, 65_536)
    }

    /// Local lateral coordinate in tiles.
    #[must_use]
    pub const fn offset_lat_tiles(&self) -> Fixed {
        self.offset.y
    }
}

/// Point-defense laser interception specification.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct LaserDefenseSpec {
    /// Interception radius in world units.
    pub range: Fixed,
    /// Minimum ticks between consecutive interceptions.
    pub cooldown_ticks: u32,
    /// Maximum stored interception shots from a full capacitor.
    pub max_charges: u16,
    /// Legacy discrete capacitor charges consumed per intercepted projectile.
    pub energy_per_shot: u16,
    /// Legacy approximate ticks required to regenerate one capacitor charge.
    pub recharge_ticks: u32,
    /// Legacy capacitor policy. Modern lasers lock on overdraft, regardless of mount type.
    pub needs_full_recharge: bool,
    /// Exact continuous capacitor capacity in micro-units (`1_000_000 = 1.0`).
    pub max_energy_micros: i64,
    /// Exact continuous capacitor energy consumed per shot in micro-units (`110_000 = 0.11`).
    pub energy_per_shot_micros: i64,
    /// Exact continuous capacitor recharge per `60 Hz` tick in micro-units (`400 = 0.0004/t`).
    pub recharge_per_tick_micros: i64,
    /// Local lateral mount offset in pixels rotated with the hull (`G52`).
    pub offset_x_px_bits: u32,
    /// Local forward mount offset in pixels rotated with the hull (`G52`).
    pub offset_y_px_bits: u32,
    /// Local barrel length in pixels along the hull heading (`G52`).
    pub barrel_px_bits: u32,
}

impl LaserDefenseSpec {
    /// A positive balance permits one last shot even below the nominal cost.
    #[must_use]
    pub const fn can_fire(self, energy_micros: i64) -> bool {
        energy_micros > 0
    }

    /// Computes the remaining shot count available from `energy_micros` under RW's continuous capacitor rule.
    #[must_use]
    pub fn remaining_shots(self, energy_micros: i64) -> u16 {
        if !self.can_fire(energy_micros) {
            return 0;
        }
        let step = self.energy_per_shot_micros.max(1);
        let shots = (energy_micros - 1) / step + 1;
        u16::try_from(shots)
            .unwrap_or(u16::MAX)
            .min(self.max_charges)
    }
}

/// Default Laser Defense spec unlocked when a `Modular Spider` installs a Laser Defense module
/// (`8.0 t` range, `1.0` cap, `0.05`/shot = `20` shots, `0.0003/t` recharge = `55.56 s`).
pub const MODULAR_SPIDER_LASER_SPEC: LaserDefenseSpec = LaserDefenseSpec {
    range: Fixed::from_int(8),
    cooldown_ticks: 1,
    max_charges: 20,
    energy_per_shot: 1,
    recharge_ticks: 167,
    needs_full_recharge: false,
    max_energy_micros: 1_000_000,
    energy_per_shot_micros: 50_000,
    recharge_per_tick_micros: 300,
    offset_x_px_bits: 0,
    offset_y_px_bits: 0,
    barrel_px_bits: 1.0_f32.to_bits(),
};

/// Default Anti-Nuke spec unlocked when a `Modular Spider` installs an Anti-Nuke module
/// (`$3,000`, `1429 t` / `23.81 s`, max `12`, `75 t` detect AND `50 t` target, `19.5 t/s`).
pub const MODULAR_SPIDER_ANTI_NUKE_SPEC: AntiNukeSpec = AntiNukeSpec {
    mount_px: Some([0, 0, 1]),
    max_stored: 12,
    interceptor_cost: 3_000,
    build_ticks: 1_429,
    intercept_radius: Fixed::from_int(75),
    target_intercept_radius: Fixed::from_int(50),
    min_height: Fixed::from_ratio(5, 2),
    launch_speed: Fixed::from_ratio(3, 5),
    acceleration: Fixed::from_ratio(3, 20),
    move_height: Fixed::from_int(4),
    apex: Fixed::from_ratio(11, 2),
    interceptor_speed: Fixed::from_ratio(39, 2),
};

/// Strategic nuclear silo specification.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct NukeSiloSpec {
    /// Maximum stored warheads (`4` per parity spec).
    pub max_stored: u16,
    /// Credit cost per warhead (`11_000` per parity spec).
    pub missile_cost: i32,
    /// Construction duration in `60 Hz` ticks per warhead (`3_333` = `55.56 s`).
    pub build_ticks: u32,
    /// Detonation blast radius in world units (`12.5 t`).
    pub blast_radius: Fixed,
    /// Core blast damage (`5_400`).
    pub core_damage: i32,
    /// Optional explicit splash blast damage override (`ST012`); falls back to `core_damage` when `None`.
    pub splash_damage: Option<i32>,
    /// Warhead flight speed in world units per second (`8.1 t/s`).
    pub travel_speed: Fixed,
    /// Initial speed in tiles per second.
    pub launch_speed: Fixed,
    /// Increase in tiles per second per simulation tick.
    pub acceleration: Fixed,
    /// Altitude in tiles before horizontal travel starts.
    pub move_height: Fixed,
    /// Cruise altitude in tiles.
    pub apex: Fixed,
    /// Minimum launch distance from silo in world units (`13.0 t` = `260 px`).
    pub min_range: Fixed,
}

/// Strategic anti-nuke interceptor specification.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct AntiNukeSpec {
    /// Dedicated defensive mount (lateral, forward, barrel) in pixels.
    pub mount_px: Option<[i16; 3]>,
    /// Maximum stored interceptors (`12` per parity spec).
    pub max_stored: u16,
    /// Credit cost per interceptor missile.
    pub interceptor_cost: i32,
    /// Construction duration in `60 Hz` ticks per interceptor (`1_429` = `23.81 s`).
    pub build_ticks: u32,
    /// Nuke-to-launcher detection radius in world units (`110 t` silo, `75 t` mobile).
    pub intercept_radius: Fixed,
    /// Target-to-launcher protected ground radius in world units (`50 t`; AND with `intercept_radius`).
    pub target_intercept_radius: Fixed,
    /// Interceptor flight speed in world units per second (`19.5 t/s`).
    pub interceptor_speed: Fixed,
    /// Initial speed in tiles per second.
    pub launch_speed: Fixed,
    /// Increase in tiles per second per simulation tick.
    pub acceleration: Fixed,
    /// Altitude in tiles before horizontal travel starts.
    pub move_height: Fixed,
    /// Cruise altitude in tiles.
    pub apex: Fixed,
    /// Minimum target altitude in tiles for interception.
    pub min_height: Fixed,
}

impl AntiNukeSpec {
    /// Only the first update of this expanding contact blast applies.
    pub const EXPAND_TICKS: u16 = 75;
}

/// Movement model used when changing between surface and submerged states.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DiveModel {
    /// No special vertical movement.
    None,
    /// A surface vessel that can dive and resurface.
    Submarine,
    /// A walker that transitions between land, surface, and submerged travel.
    Nautilus,
    /// An aircraft that transitions to underwater travel.
    AmphibiousJet,
    /// A permanently submerged vessel.
    SubmergedOnly,
}

/// Live vertical combat layer derived from signed binary32 height and active movement kind.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CombatLayer {
    /// Airborne layer (targeted by anti-air weapons).
    Air,
    /// Underwater layer (targeted by anti-submarine / submerged-capable weapons).
    Underwater,
    /// Surface layer (land, hover, naval surface, or landed aircraft).
    Surface,
}

/// Explicit vertical combat-layer classification model for a unit profile.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum CombatLayerModel {
    /// Custom unit classification: Air iff `move_domain == Air && height_px >= 4.0`,
    /// Underwater iff `height_px <= -1.0`, else Surface.
    #[default]
    Custom,
    /// Native submarine classification: Underwater iff `height_px < -1.0`, never Air.
    NativeSubmarine,
    /// Native amphibious jet classification: Air iff flying intent and `height_px >= 0.0`,
    /// Underwater iff `height_px < -1.0`, else Surface.
    NativeAmphibiousJet,
    /// Always-airborne aircraft classification: Air while in Air domain and not underwater.
    AlwaysAirborne,
}

/// Rich deterministic simulation profile for a [`UnitTypeId`].
#[expect(
    clippy::struct_excessive_bools,
    reason = "unit gameplay profile captures independent orthogonal RTS capabilities"
)]
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct UnitSimProfile {
    /// Archetype role.
    pub role: UnitRole,
    /// `true` for immobile buildings/structures.
    pub is_structure: bool,
    /// `true` if placement is restricted to `TerrainKind::ResourceNode` tiles.
    pub requires_resource_node: bool,
    /// Passive credit generation per second (`60` ticks).
    pub income_per_sec: i32,
    /// Cumulative total credit cost across upgrade tiers (used for direct T2 builds, sell, reclaim, and wrecks).
    pub cumulative_cost: i32,
    /// Optional valuation independent of construction and upgrade payments.
    pub declared_price: Option<i32>,
    /// Optional base construction time in `build_power = 1` ticks when directly constructed by a
    /// builder (incorporating direct-build rate and tech-level scaling,
    /// distinct from incremental upgrade timers).
    pub direct_build_time_ticks: Option<u32>,
    /// Optional exact factory production duration override in `60 Hz` ticks for units whose
    /// reciprocal build rate rounds to a distinct completion tick.
    pub production_time_ticks_override: Option<u32>,
    /// Shield hit points regenerated per second once regen delay expires (accumulated fractionally at `60 Hz`).
    pub shield_regen_per_sec: Fixed,
    /// Ticks after taking damage before shield regeneration resumes.
    pub shield_regen_delay_ticks: u32,
    /// Self-repair HP regenerated per second (`> 0` for Reinforced Extractor, `fire_bee`, etc.).
    pub self_repair_per_sec: Fixed,
    /// Construction progress contributed per tick when building/assisting.
    pub build_power: u32,
    /// Reach radius for build, repair, and reclaim actions.
    pub build_range: Fixed,
    /// Whether this unit can reclaim wrecks and friendly structures.
    pub can_reclaim: bool,
    /// Whether this builder is allowed to construct Nuclear Silos (`false` for T1 builder).
    pub can_build_nuke: bool,
    /// Hit points repaired per second on friendly targets (accumulated fractionally at `60 Hz`).
    pub repair_per_sec: Fixed,
    /// Maximum internal weapon energy / ammo pool (`Fixed::ZERO` = unlimited).
    pub max_energy: Fixed,
    /// Internal weapon energy recharge rate per second.
    pub energy_regen_per_sec: Fixed,
    /// If `true`, depleting energy locks weapons until recharged to `max_energy`.
    pub energy_needs_full_recharge: bool,
    /// Factory / mobile producer build-speed percentage (`100` = `1.0x`, `200` = `2.0x` Carrier).
    pub production_speed_mult_pct: u16,
    /// If `true`, newly produced units embark directly into this producer's transport bay (`Flying Fortress`).
    pub embark_on_produce: bool,
    /// Whether this land/amphibious unit can climb `MegastructureCliff` tiles (`elevation <= 4`).
    pub over_cliff: bool,
    /// Allowed constructible structure types (empty allows any structure respecting `can_build_nuke`).
    pub can_build: Vec<UnitTypeId>,
    /// Allowed mobile unit types constructible directly at a commanded point via nano-lathe
    /// (`BuildStructure` placing an unfinished mobile unit site, distinct from `QueueProduction`).
    pub can_force_nano_build: Vec<UnitTypeId>,
    /// Allowed producible unit types (empty on a `Factory` allows any non-structure unit).
    pub can_produce: Vec<UnitTypeId>,
    /// Allowed direct upgrade targets.
    pub upgrade_to: Vec<UnitTypeId>,
    /// Optional revert target `(target_type, refund_pct)` (e.g. T3 Reinforced/Overclocked -> T3 at 50%).
    pub revert_to: Option<(UnitTypeId, u16)>,
    /// Hierarchical turret mounts.
    pub turrets: Vec<TurretSpec>,
    /// Optional template spec for dynamically installed modular AA turrets (never mutating shared `turrets`).
    pub modular_aa_turret_spec: Option<TurretSpec>,
    /// Optional point-defense laser defense capability.
    pub laser_defense: Option<LaserDefenseSpec>,
    /// Long-range radar detection radius (`Fixed::ZERO` if none).
    pub radar_range: Fixed,
    /// Whether this unit is stealth-cloaked from standard enemy vision.
    pub is_stealth: bool,
    /// True-sight radius revealing enemy stealth units.
    pub detects_stealth_range: Fixed,
    /// Whether this naval/amphibious unit can submerge.
    pub can_submerge: bool,
    /// If `true`, this unit must stay permanently submerged and cannot surface (`heavy_sub`, `underwater_probe`).
    pub submerged_only: bool,
    /// Optional scaled water movement speed override (`landing_craft`, `nautilus`).
    pub water_move_speed: Option<Fixed>,
    /// Optional scaled submerged movement speed override (`attack_submarine`, `amphibious_jet`, `nautilus`).
    pub submerged_move_speed: Option<Fixed>,
    /// Optional hull turn rate override while over water (`landing_craft`: `1.8°/t`, `builder`: `1.7°/t`).
    pub water_turn_rate_per_tick: Option<u16>,
    /// Optional hull turn rate override while submerged (`amphibious_jet`: `1.5°/t`).
    pub submerged_turn_rate_per_tick: Option<u16>,
    /// Optional weapon range override in tiles while submerged (`attack_submarine`, `amphibious_jet`).
    pub submerged_range_override: Option<Fixed>,
    /// Total passenger slot capacity (`0` if not a transport).
    pub transport_capacity: u16,
    /// Passenger slot cost when loaded into a transport (`1` default, `2` heavy, `5` experimental).
    pub transport_slot_cost: u16,
    /// Domains allowed as passengers (typically `[Land, Hover, Amphibious]`).
    pub transport_allowed_domains: Vec<MoveDomain>,
    /// If `true`, manual boarding and unloading require this transport to be surfaced over water
    /// (`nautilus`: land and submerged forms block boarding/unloading; only surfaced over water
    /// allows unloading).
    pub transport_requires_water: bool,
    /// If `true`, unloading passengers is forbidden while over water/liquid (`support_hovertank`).
    pub transport_forbids_water_unload: bool,
    /// Optional sight range override while under construction (RW `fogOfWarSightRangeWhileNotBuilt: 15`
    /// on `watch_tower_t1/t2`, `artillery_turret_t1/t2`, `scout`, `spy_drone`; `None` = full `sight_range`).
    pub sight_range_while_not_built: Option<Fixed>,
    /// If `true`, passengers die when transport is destroyed.
    pub kill_passengers_on_death: bool,
    /// Optional strategic nuclear silo parameters.
    pub nuke_spec: Option<NukeSiloSpec>,
    /// Optional strategic anti-nuke defense parameters.
    pub anti_nuke_spec: Option<AntiNukeSpec>,
    /// Tech tier (`1..=3`).
    pub tech_tier: u8,
    /// Builder action-list level, independent of AI and presentation tiers.
    pub tech_level: u8,
    /// Whether the unit appears in the editor's normal roster.
    pub show_in_editor: bool,
    /// Optional explicit UI click/selection target radius override in pixels (pre-scale, `f32::to_bits`).
    pub ui_target_radius_px_bits: Option<u32>,
    /// Optional authored AI upgrade probability percentage (`0.0..=100.0`, `f32::to_bits`).
    pub ai_upgrade_priority_bits: Option<u32>,
    /// Model for diving, surfacing and conversion.
    pub dive_model: DiveModel,
    /// Explicit vertical combat-layer classification model (independent of motion/separation).
    pub combat_layer_model: CombatLayerModel,
    /// Sell refund percentage (`0..=100`, default `50`).
    pub sell_refund_pct: u16,
    /// Credits recoverable from this unit's wreckage.
    pub wreck_credit_value: i32,
    /// Whether this unit supports toggling into stationary deployed siege mode (`Mobile Turret`, `Support Hovertank`).
    pub can_deploy: bool,
    /// Deploy transition duration in `60 Hz` ticks (`167` = `2.78 s`, RW `0.006/t`).
    pub deploy_ticks: u16,
    /// Undeploy transition duration in `60 Hz` ticks (`100` = `1.67 s`, RW `0.010/t`).
    pub undeploy_ticks: u16,
    /// Maximum energy shield capacity granted while deployed (`0` if unchanged).
    pub deployed_max_shield: i32,
    /// Extra weapon range (in tiles) granted while deployed.
    pub deployed_range_bonus: Fixed,
    /// Weapon reload percentage while deployed (`100` = normal, `75` = 25% faster reload).
    pub deployed_reload_mult_pct: u16,
    /// Whether destruction triggers a surface/air nuclear detonation (`Experimental Spider`, `Modular Spider`, `Carrier`).
    pub nuke_on_death: bool,
    /// Whether this mobile capital unit passively repairs nearby damaged allies (`Carrier`, Spiders, `Support Hovertank`).
    pub auto_repair_aura: bool,
    /// Hit points healed per second on each embarked passenger (`Flying Fortress`, `Carrier`).
    pub passenger_heal_per_sec: Fixed,
    /// Whether this submarine starts submerged upon spawning (`Underwater Probe`, `Heavy Sub`).
    pub starts_submerged: bool,
    /// Whether this submarine spawns surfaced at depth `0.0` with an automatic dive target
    /// (`Attack Submarine`).
    pub auto_dives_on_spawn: bool,
    /// Whether this unit counts as a builder for `WinCondition::AllFactoriesAndBuilders`
    /// (true for builders and repair-capable builder-flagged units such as `robot_crab`).
    pub is_builder_for_victory: bool,
    /// Whether this structure counts as a main building for scenario `mainBuilings` victory
    /// and `unitDetect` `onlyMainBuildings` filters (command centers and unit-producing factories; `P2SC-016`).
    pub is_main_building: bool,
    /// Passive income generation cadence in ticks (`0` = default 10 for CC / 40 for custom; `H1-15`).
    pub generation_delay_ticks: u16,
    /// Maximum customizable module hardpoint slots (`6` for `Modular Spider`, `0` otherwise).
    pub max_module_slots: u8,
    /// `true` if this air unit has continuously spinning rotor blades (helicopters, gunships, dropships).
    pub has_rotor: bool,
    /// Speed scale percentage inherited from the unit or its mod manifest.
    pub speed_scale_pct: u16,
    /// Scaled maximum movement speed in world tiles per second (`proto.move_speed * speed_scale_pct / 100`).
    pub effective_move_speed: Fixed,
    /// Forward acceleration rate in world units per second squared (`Q16.16`).
    pub accel_per_sec: Fixed,
    /// Braking / deceleration rate in world units per second squared (`Q16.16`).
    pub decel_per_sec: Fixed,
    /// Lateral traction / grip per tick (`0..=255`; `235` = tracked traction, `26..=36` = hover drift).
    pub lateral_drag_q8: u8,
    /// If `true`, hull turns toward travel heading before applying full throttle (tracked/legged & naval).
    pub turn_before_move: bool,
    /// If `true`, aircraft uses fixed-wing flight physics (forward airspeed, wing banking, orbit-strafe).
    pub is_fixed_wing: bool,
    /// If `true`, aircraft executes carpet-bombing overflight attack passes (`bomber`).
    pub is_bomber_overflight: bool,
    /// If `true`, factory production is restricted to `"sandbox"` / `"experimental_wars"` game modes.
    pub starter_unit_only: bool,
    /// Controller for horizontal movement and yaw.
    pub steering_model: rw_types::SteeringModel,
    /// Explicit weight in individual mass units. The default is 3,000.
    pub contact_mass: Option<u32>,
    /// Optional contact mass override while deployed (`CB-034`).
    pub deployed_contact_mass: Option<u32>,
    /// Integrate lift and settling separately from horizontal velocity.
    pub vertical_flight: bool,
    /// Optional presentation height in tiles at physical cruise.
    pub display_height: Option<Fixed>,
    /// Physical target altitude in tiles.
    pub cruise_altitude: Fixed,
    /// Minimum forward airspeed fraction (`0..=255`) for fixed-wing aircraft while airborne.
    pub min_airspeed_ratio_q8: u8,
    /// Flat hull armor reduction (`0` on core units).
    pub armour: i32,
    /// Minimum hull damage floor preserved after flat armor subtraction (`1` default).
    pub armour_min_damage_to_keep: i32,
    /// Whether this builder can construct new structures (`false` for `robot_crab`).
    pub can_build_structures: bool,
    /// Non-nuclear death explosion area damage (Fabricator T1/T2/T3: `350/450/850`).
    pub death_explosion_damage: i32,
    /// Non-nuclear death explosion splash radius (`4.5 t` for Fabricators).
    pub death_explosion_radius: Fixed,
    /// Whether the non-nuclear death explosion damages friendly units (`true` for Fabricators).
    pub death_explosion_friendly_fire: bool,
    /// Per-unit death-nuke core damage (`4400` Exp Spider, `4000` Carrier, `5400` Modular/Lab).
    pub nuke_on_death_damage: i32,
    /// Per-unit death-nuke blast radius (`10 t`, `6.5 t`, `12.5 t`).
    pub nuke_on_death_radius: Fixed,
    /// If `true`, disables death-nuke when `MatchConfig::nukes_enabled == false` (default `false` in RW).
    pub nuke_on_death_disable_when_no_nuke: bool,
    /// Alternate energy regen per second during full-recharge lockout (`3.0/s` for AA Beam Gunship).
    pub energy_regen_when_recharging_per_sec: Option<Fixed>,
    /// If `true`, negative energy decay cleanly destroys the unit at `0` (`robot_crab`).
    pub energy_decay_kills_unit: bool,
    /// Optional shield regen rate per second while deployed (`60/s` for Support Hovertank).
    pub deployed_shield_regen_per_sec: Option<Fixed>,
    /// If `true`, Laser Defense only operates while deployed/landed (`support_hovertank`).
    pub laser_defense_only_when_deployed: bool,
    /// If `false`, airborne unit cannot fire on ground/surface units unless landed (`flying_fortress`).
    pub can_attack_land_while_flying: bool,
    /// Marks editor/sandbox-only units excluded from normal factory production.
    pub sandbox_only: bool,
    /// If `true`, newly produced air combat craft lift off vertically before horizontal motion.
    pub requires_liftoff_before_move: bool,
    /// Optional single-hit damage cap (`Some(2_500)` on `command_center`).
    pub max_damage_per_hit: Option<i32>,
    /// If `true`, flying unit auto-descends to `altitude = 0` when idle or stationary-attacking
    /// over passable land (`flying_fortress`, matching RW `landOnGround: true`).
    pub land_on_ground: bool,
    /// Optional nano build/repair range override while deployed (`14.25 t` on `support_hovertank`).
    pub deployed_build_range: Option<Fixed>,
    /// Optional repair rate override while deployed (`24 HP/s` on `support_hovertank`).
    pub deployed_repair_per_sec: Option<Fixed>,
    /// Optional construction speed power override while deployed (`8` on deployed `support_hovertank`).
    pub deployed_build_power: Option<u32>,
    /// Optional flat credit refund on structure reversion (`PlayerCommand::RevertStructure`, exact
    /// RW `addResources` such as `+$2,000` on `extractor_reinforced`, `+$4,000` on `extractor_overclocked`).
    pub revert_flat_refund: Option<i32>,
    /// Canonical RW revert action duration in `60 Hz` ticks (`333` for reinforced, `3_000` for overclocked).
    pub revert_ticks: u32,
    /// If `true`, newly produced units embark directly into this producer's transport bay while
    /// submerged (`nautilus`: `transportUnitsKeepBuiltUnits: true`).
    pub embark_on_produce_when_submerged: bool,
    /// Reclaim speed percentage relative to integer `build_power` (`100` default; `40` for `robot_crab`
    /// matching stock `0.4` reclaim rate).
    pub reclaim_power_pct: u32,
    /// Construction-assist speed percentage relative to integer `build_power` (`100` default; `40` for
    /// `robot_crab` matching stock `0.4` construction assist rate).
    pub build_power_pct: u32,
    /// Unit types spawned already deployed when produced by this unit (`mech_engineer` producing
    /// `mobile_turret` -> RW `mechBunkerDeployed`).
    pub produces_deployed: Vec<UnitTypeId>,
    /// Optional collision radius override while deployed (`1.15 t` vs `1.45 t` mobile).
    pub deployed_radius: Option<Fixed>,
    /// Apply factory speed to both directions of the deployment transition.
    pub deploy_uses_factory_speed: bool,
    /// Startup warmup ticks required by a mobile builder's nano-turret before construction/repair
    /// beams advance progress (`30` for standard builders and zero for uncharged tools).
    pub nano_warmup_ticks: u16,
    /// If `true`, builder hull must align within `30` degrees of its work target before nano
    /// warmup and work beams engage.
    pub nano_requires_body_alignment: bool,
    /// If `true`, air transport spawns landed (`altitude = 0`) when spawned over passable land.
    pub starts_landed_over_land: bool,
    /// Optional global unit-level maximum attack range in pixels (`G04`).
    pub max_attack_range_px_bits: Option<u32>,
    /// Whether this unit adds both collision radii to reach (`G08`).
    pub is_melee: bool,
    /// Additional pursuit distance for melee attackers in pixels (`250.0` default on melee units; `P1-20`).
    pub melee_engage_range_px_bits: Option<u32>,
    /// Whether projectile contact uses built-in building `max(6, 0.8 * radius)` (`G14`).
    pub builtin_building_contact: bool,
    /// Whether independent mounts acquire separate targets when incompatible with primary (`G56`).
    pub turret_multi_targeting: bool,
    /// Whether this unit aims by turning its hull (`isFixedFiring` parity).
    pub is_fixed_firing: bool,
    /// Whether weapon discharge advances the unit's per-shot RNG stream before projectile creation.
    pub advance_rng_on_discharge: bool,
    /// Whether projectile creation advances the firing unit's per-shot RNG counter.
    pub advance_rng_on_projectile: bool,
    /// Whether this unit can target surface units not currently touching water (`G07`).
    pub can_attack_not_touching_water: bool,
    /// Expansion duration in ticks for non-nuclear death explosions (`0` = instant, `35` = Fabricator, `G11`).
    pub death_explosion_expand_ticks: u16,
}

/// Packs a positive normal IEEE-754 binary32 exponent and 24-bit significand into `u32` bits.
const fn pack_soft_f32(exp: i32, mant: u64) -> u32 {
    (exp.cast_unsigned() << 23) | ((mant & 0x7F_FFFF) as u32)
}

/// Converts a non-negative `u32` integer to its exact IEEE-754 binary32 bit pattern
/// using pure integer round-to-nearest-even arithmetic (zero floating-point instructions).
const fn soft_f32_from_u32(n: u32) -> u32 {
    if n == 0 {
        return 0;
    }
    let msb = n.ilog2();
    let mut exp = msb + 127;
    let mant = if msb <= 23 {
        n << (23 - msb)
    } else {
        let shift = msb - 23;
        let q = n >> shift;
        let rem = n & ((1_u32 << shift) - 1);
        let half = 1_u32 << (shift - 1);
        let rounded = if rem > half || (rem == half && (q & 1) != 0) {
            q + 1
        } else {
            q
        };
        if rounded == (1_u32 << 24) {
            exp += 1;
            rounded >> 1
        } else {
            rounded
        }
    };
    (exp << 23) | (mant & 0x7F_FFFF)
}

/// Computes `a / b` for positive finite IEEE-754 binary32 bit patterns using pure integer
/// round-to-nearest-even arithmetic (normalizing subnormals cleanly; `CB-036`).
const fn soft_f32_div_pos(a: u32, b: u32) -> u32 {
    if a == 0 || b == 0 {
        return 0;
    }
    let mut ea = ((a >> 23) & 0xFF).cast_signed();
    let mut eb = ((b >> 23) & 0xFF).cast_signed();
    let mut ma = (a & 0x7F_FFFF) as u64;
    let mut mb = (b & 0x7F_FFFF) as u64;
    if ea == 0 {
        ea = 1;
        while ma < 0x80_0000 {
            ma <<= 1;
            ea -= 1;
        }
    } else {
        ma |= 0x80_0000;
    }
    if eb == 0 {
        eb = 1;
        while mb < 0x80_0000 {
            mb <<= 1;
            eb -= 1;
        }
    } else {
        mb |= 0x80_0000;
    }
    let mut exp = ea - eb + 127;
    if ma < mb {
        ma <<= 1;
        exp -= 1;
    }
    let num = ma << 25;
    let q_full = num / mb;
    let rem = num % mb;
    let mut mant = q_full >> 2;
    let low2 = q_full & 3;
    if low2 > 2 || (low2 == 2 && (rem != 0 || (mant & 1) != 0)) {
        mant += 1;
        if mant == (1_u64 << 24) {
            mant >>= 1;
            exp += 1;
        }
    }
    if exp <= 0 {
        return 0;
    }
    pack_soft_f32(exp, mant)
}

/// Computes `a * b` for positive finite IEEE-754 binary32 bit patterns using pure integer
/// round-to-nearest-even arithmetic (normalizing subnormals cleanly; `CB-036`).
const fn soft_f32_mul_pos(a: u32, b: u32) -> u32 {
    if a == 0 || b == 0 {
        return 0;
    }
    let mut ea = ((a >> 23) & 0xFF).cast_signed();
    let mut eb = ((b >> 23) & 0xFF).cast_signed();
    let mut ma = (a & 0x7F_FFFF) as u64;
    let mut mb = (b & 0x7F_FFFF) as u64;
    if ea == 0 {
        ea = 1;
        while ma < 0x80_0000 {
            ma <<= 1;
            ea -= 1;
        }
    } else {
        ma |= 0x80_0000;
    }
    if eb == 0 {
        eb = 1;
        while mb < 0x80_0000 {
            mb <<= 1;
            eb -= 1;
        }
    } else {
        mb |= 0x80_0000;
    }
    let prod = ma * mb;
    let mut exp = ea + eb - 127;
    let shift = if prod >= (1_u64 << 47) {
        exp += 1;
        24_u32
    } else {
        23_u32
    };
    let mut mant = prod >> shift;
    let rem = prod & ((1_u64 << shift) - 1);
    let half = 1_u64 << (shift - 1);
    if rem > half || (rem == half && (mant & 1) != 0) {
        mant += 1;
        if mant == (1_u64 << 24) {
            mant >>= 1;
            exp += 1;
        }
    }
    if exp <= 0 {
        return 0;
    }
    pack_soft_f32(exp, mant)
}

/// Computes `a + b` for non-negative finite IEEE-754 binary32 bit patterns using pure integer
/// round-to-nearest-even arithmetic (normalizing subnormals cleanly; `CB-036`).
const fn soft_f32_add_pos(a: u32, b: u32) -> u32 {
    if a == 0 {
        return b;
    }
    if b == 0 {
        return a;
    }
    let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
    let e_hi_raw = ((hi >> 23) & 0xFF).cast_signed();
    let e_lo_raw = ((lo >> 23) & 0xFF).cast_signed();
    if e_hi_raw == 0 {
        return (hi & 0x7F_FFFF) + (lo & 0x7F_FFFF);
    }
    let e_hi = e_hi_raw;
    let e_lo = if e_lo_raw == 0 { 1 } else { e_lo_raw };
    let diff = (e_hi - e_lo).cast_unsigned();
    if diff >= 26 {
        return hi;
    }
    let m_hi = (((hi & 0x7F_FFFF) | 0x80_0000) as u64) << 3;
    let m_lo_bits = if e_lo_raw == 0 {
        lo & 0x7F_FFFF
    } else {
        (lo & 0x7F_FFFF) | 0x80_0000
    };
    let m_lo_raw = (m_lo_bits as u64) << 3;
    let (m_lo, sticky) = if diff == 0 {
        (m_lo_raw, false)
    } else {
        let lost = m_lo_raw & ((1_u64 << diff) - 1);
        (m_lo_raw >> diff, lost != 0)
    };
    // Discarded bits set the sticky bit even if it was already set by alignment.
    let mut sum = m_hi + (m_lo | (sticky as u64));
    let mut exp = e_hi;
    if sum >= (1_u64 << 27) {
        let carry_sticky = (sum & 1) != 0;
        sum = (sum >> 1) | (carry_sticky as u64);
        exp += 1;
    }
    let mut mant = sum >> 3;
    let grs = sum & 7;
    if grs > 4 || (grs == 4 && (mant & 1) != 0) {
        mant += 1;
        if mant == (1_u64 << 24) {
            mant >>= 1;
            exp += 1;
        }
    }
    pack_soft_f32(exp, mant)
}

const ONE_F32: u32 = 0x3F80_0000;

const fn work_rate_bits(base_ticks: u32, speed_mult_pct: u32) -> u32 {
    let base_rate = soft_f32_div_pos(ONE_F32, soft_f32_from_u32(base_ticks));
    scaled_rate(base_rate, speed_mult_pct)
}

pub(crate) const fn scaled_rate(base_rate: u32, speed_mult_pct: u32) -> u32 {
    let eff_mult = if speed_mult_pct == 0 {
        1
    } else {
        speed_mult_pct
    };
    if eff_mult == 100 {
        base_rate
    } else {
        let mult_f32 = soft_f32_div_pos(soft_f32_from_u32(eff_mult), soft_f32_from_u32(100));
        soft_f32_mul_pos(base_rate, mult_f32)
    }
}

/// Add one update of work, rounding the rate and sum separately. This also handles
/// changes in factory speed or builder power while an item is in progress.
pub(crate) fn advance_work(bits: &mut u32, base_ticks: u32, speed_mult_pct: u32) -> bool {
    if speed_mult_pct > 0 {
        let step = work_rate_bits(base_ticks.max(1), speed_mult_pct);
        *bits = soft_f32_add_pos(*bits, step).min(ONE_F32);
    }
    *bits == ONE_F32
}

/// Computes the exact tick count required to reach `>= 1.0` under deterministic single-precision
/// per-tick rate accumulation (`sum += (1 / base_ticks) * (speed_mult_pct / 100)`), using pure
/// integer software binary32 arithmetic with zero CPU floating-point instructions.
#[must_use]
pub const fn accumulated_rate_ticks(base_ticks: u32, speed_mult_pct: u32) -> u32 {
    if base_ticks == 0 {
        return 0;
    }
    let step = work_rate_bits(base_ticks, speed_mult_pct);
    if step == 0 {
        return base_ticks;
    }
    ticks_for_step(step)
}

const fn ticks_for_step(step: u32) -> u32 {
    let mut sum = 0_u32;
    let mut ticks = 0_u32;
    while sum < ONE_F32 {
        let next = soft_f32_add_pos(sum, step);
        if next == sum {
            return u32::MAX;
        }
        sum = next;
        ticks += 1;
    }
    ticks
}

/// Predict completion by accumulating the fractional rate at the given speed.
#[must_use]
pub fn rate_ticks(rate: f32, speed: u16) -> u32 {
    if !crate::work::valid_rate(rate) || speed == 0 {
        return u32::MAX;
    }
    ticks_for_step(scaled_rate(rate.to_bits(), u32::from(speed)))
}

/// Upgrade progress uses the authored rate directly. Converting it to a
/// duration before accumulating would change the completion tick.
pub(crate) const fn upgrade_ticks(rate: f32) -> u32 {
    let bits = rate.to_bits();
    let sign = bits >> 31;
    let exp = (bits >> 23) & 0xFF;
    if sign != 0 || exp == 0 || exp == 0xFF {
        return u32::MAX;
    }
    ticks_for_step(bits)
}

/// Saturated `u16` convenience wrapper around [`accumulated_rate_ticks`].
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "clamped to u16::MAX before casting u32 -> u16"
)]
pub const fn accumulated_rate_ticks_u16(base_ticks: u16, speed_mult_pct: u16) -> u16 {
    let ticks = accumulated_rate_ticks(base_ticks as u32, speed_mult_pct as u32);
    if ticks > u16::MAX as u32 {
        u16::MAX
    } else {
        ticks as u16
    }
}

/// Conservative packed extent for the default five-degree firing tolerance.
/// Traverse searches use the enclosing bin, final aim uses precise degrees.
pub(crate) const DEFAULT_HALF_ARC: u16 = 911;

// A prototype can omit mount geometry entirely and declare just the weapon list.
fn implicit_turrets(proto: &UnitProto) -> Vec<TurretSpec> {
    let mut turrets = Vec::with_capacity(proto.weapons.len());
    for (idx, &weapon_id) in proto.weapons.iter().enumerate() {
        let offset = if idx == 0 {
            rw_types::Vec2Fx::ZERO
        } else {
            // Slight offset for secondary turrets mounted on primary turret or hull.
            rw_types::Vec2Fx::new(Fixed::from_ratio(1, 4), Fixed::from_ratio(1, 4))
        };
        turrets.push(TurretSpec {
            offset,
            parent_turret: if idx > 0 { Some(0) } else { None },
            weapon_id,
            submerged_weapon_id: None,
            turn_rate_per_tick: proto.turn_rate_per_tick.max(512),
            firing_arc_half: DEFAULT_HALF_ARC, // ~5.00 degrees half-arc default
            max_traverse_half: 32_768,
            base_angle_offset: AngleFx::ZERO,
            linked_reload_turret: None,
            link_delay_master: None,
            applies_deployed_range_bonus: true,
            warmup_ticks: 0,
            warmup_no_reset: false,
            warmup_calldown_pct: 400,
            recoil_distance: Fixed::from_ratio(1, 5),
            recoil_recovery_per_tick: Fixed::from_ratio(1, 20),
            limiting_range_px_bits: None,
            limiting_min_range_px_bits: None,
            can_attack_not_touching_water: None,
            can_shoot: true,
            slave: false,
            turn_accel_deg_bits: None,
            turn_decel_deg_bits: None,
            recoil_offset_px_bits: 0,
            recoil_out_ticks_bits: 4.0_f32.to_bits(),
            recoil_return_ticks_bits: 7.0_f32.to_bits(),
            barrel_x_px_bits: 0,
            barrel_y_px_bits: None,
            barrel_odd_dx_px_bits: 0,
            barrel_height_px_bits: 0,
            pivot_height_px_bits: 0,
            y_axis_scaling_bits: 1.0_f32.to_bits(),
            warmup_shoot_delay_transfer_bits: 0,
            warmup_calldown_rate_bits: None,
            reload_delay_ticks_f32_bits: None,
            deployed_delay_ticks_f32_bits: None,
            aim_offset_spread_bits: None,
            is_main_nano_turret: false,
            should_reset_turret: !proto.traits.is_structure.unwrap_or(false),
            idle_sweep: None,
            deployed_idle_angle_deg: None,
        });
    }
    turrets
}

impl UnitSimProfile {
    /// Converted weapon and cargo form. Physical depth still governs incoming fire.
    #[must_use]
    pub fn submerged_form(&self, u: &crate::UnitState) -> bool {
        if self.dive_model == DiveModel::Nautilus {
            crate::movement::nautilus_is_sub_form(u)
        } else {
            u.is_submerged
        }
    }

    /// Alternate firing reach during a dive, independently of propulsion.
    #[must_use]
    pub fn live_range_override(&self, u: &crate::UnitState) -> Option<Fixed> {
        self.submerged_range_override.filter(|_| {
            if self.dive_model == DiveModel::AmphibiousJet {
                u.submerge_target || u.live_height_px() < 0.0
            } else {
                self.submerged_form(u)
            }
        })
    }

    /// Contact and impulse mass in the active form.
    #[must_use]
    pub fn mass(&self, deployed: bool) -> u32 {
        self.deployed_contact_mass
            .filter(|_| deployed)
            .or(self.contact_mass)
            .unwrap_or(3_000)
            .max(1)
    }

    /// Convert a physical altitude to the height used by render snapshots.
    #[must_use]
    pub fn rendered_altitude(&self, altitude: Fixed) -> Fixed {
        match self.display_height {
            Some(height) if self.cruise_altitude > Fixed::ZERO => {
                altitude.mul_div(height, self.cruise_altitude)
            }
            _ => altitude,
        }
    }

    /// Completed unit value for reclaim, editor placement and scoring.
    #[must_use]
    pub const fn declared_price(&self) -> i32 {
        match self.declared_price {
            Some(price) => price,
            None => self.cumulative_cost,
        }
    }

    const fn transition_ticks(&self, ticks: u16) -> u16 {
        if self.deploy_uses_factory_speed {
            accumulated_rate_ticks_u16(ticks, self.production_speed_mult_pct)
        } else {
            ticks
        }
    }

    /// Effective deployment duration in ticks, including optional factory speed scaling.
    #[must_use]
    pub const fn effective_deploy_ticks(&self) -> u16 {
        self.transition_ticks(self.deploy_ticks)
    }

    /// Effective undeployment duration in ticks, including optional factory speed scaling.
    #[must_use]
    pub const fn effective_undeploy_ticks(&self) -> u16 {
        self.transition_ticks(self.undeploy_ticks)
    }

    /// Optional authored melee pursuit bonus in pixels (defaults to `250.0` when `is_melee`).
    #[must_use]
    pub const fn melee_engage_range_px(&self) -> f32 {
        match self.melee_engage_range_px_bits {
            Some(bits) => f32::from_bits(bits),
            None if self.is_melee => 250.0_f32,
            None => 0.0_f32,
        }
    }

    /// Optional explicit UI click/selection target radius override in pixels (pre-scale).
    #[must_use]
    pub const fn ui_target_radius_px(&self) -> Option<f32> {
        match self.ui_target_radius_px_bits {
            Some(bits) => Some(f32::from_bits(bits)),
            None => None,
        }
    }

    /// Optional authored AI upgrade probability percentage (`0.0..=100.0`).
    #[must_use]
    pub const fn ai_upgrade_priority(&self) -> Option<f32> {
        match self.ai_upgrade_priority_bits {
            Some(bits) => Some(f32::from_bits(bits)),
            None => None,
        }
    }
    /// Derives a clean default [`UnitSimProfile`] from a frozen [`UnitProto`].
    #[must_use]
    pub fn derive_from_proto(proto: &UnitProto) -> Self {
        Self::derive_inner(proto, None)
    }

    /// Derives a [`UnitSimProfile`] from `proto` with dynamic `upgrade_to` / `revert_to` /
    /// `can_produce` ID resolution against `registry` (works for both `default_cyberpunk_registry`
    /// and any namespaced mod such as `mods/core`).
    #[must_use]
    pub fn derive_from_proto_in_registry(proto: &UnitProto, registry: &BakedRegistry) -> Self {
        Self::derive_inner(proto, Some(registry))
    }

    #[expect(
        clippy::too_many_lines,
        reason = "initializes orthogonal gameplay capabilities before applying baked traits"
    )]
    fn derive_inner(proto: &UnitProto, registry: Option<&BakedRegistry>) -> Self {
        let tr = &proto.traits;
        let is_structure = proto.move_speed == Fixed::ZERO;
        let turrets = if tr.turrets.is_empty() {
            implicit_turrets(proto)
        } else {
            turret_specs_from_protos(proto, &tr.turrets)
        };
        let speed_scale_pct = tr.speed_scale_pct.unwrap_or(100);
        let effective_move_speed = scale_speed_pct(proto.move_speed, speed_scale_pct);

        let mut profile = Self {
            role: if is_structure {
                UnitRole::Turret
            } else {
                UnitRole::Combat
            },
            is_structure,
            requires_resource_node: false,
            income_per_sec: 0,
            cumulative_cost: proto.cost_credits,
            declared_price: tr.declared_price,
            direct_build_time_ticks: None,
            production_time_ticks_override: None,
            shield_regen_per_sec: if proto.max_shield > 0 {
                Fixed::from_int(15)
            } else {
                Fixed::ZERO
            },
            shield_regen_delay_ticks: 0, // continuous shield regen with 0s post-hit delay
            self_repair_per_sec: Fixed::ZERO,
            build_power: 0,
            build_range: Fixed::from_int(6),
            can_reclaim: false,
            can_build_nuke: false,
            repair_per_sec: Fixed::ZERO,
            max_energy: Fixed::ZERO,
            energy_regen_per_sec: Fixed::ZERO,
            energy_needs_full_recharge: false,
            production_speed_mult_pct: 100,
            embark_on_produce: false,
            over_cliff: false,
            can_build: Vec::new(),
            can_force_nano_build: Vec::new(),
            can_produce: Vec::new(),
            upgrade_to: Vec::new(),
            revert_to: None,
            turrets,
            modular_aa_turret_spec: None,
            laser_defense: None,
            radar_range: Fixed::ZERO,
            is_stealth: false,
            detects_stealth_range: Fixed::ZERO,
            can_submerge: false,
            submerged_only: false,
            water_move_speed: None,
            submerged_move_speed: None,
            water_turn_rate_per_tick: None,
            submerged_turn_rate_per_tick: None,
            submerged_range_override: None,
            transport_capacity: 0,
            transport_slot_cost: 1,
            transport_allowed_domains: vec![
                MoveDomain::Land,
                MoveDomain::Hover,
                MoveDomain::Amphibious,
            ],
            transport_requires_water: false,
            transport_forbids_water_unload: false,
            sight_range_while_not_built: None,
            kill_passengers_on_death: true,
            nuke_spec: None,
            anti_nuke_spec: None,
            tech_tier: 1,
            tech_level: tr.tech_level.unwrap_or(1).clamp(1, 3),
            show_in_editor: tr.show_in_editor.unwrap_or(true),
            ui_target_radius_px_bits: tr
                .ui_target_radius_px
                .filter(|v| v.is_finite())
                .map(f32::to_bits),
            ai_upgrade_priority_bits: tr
                .ai_upgrade_priority
                .filter(|v| v.is_finite())
                .map(f32::to_bits),
            dive_model: match tr.dive_model.as_deref() {
                Some("submarine") => DiveModel::Submarine,
                Some("nautilus") => DiveModel::Nautilus,
                Some("amphibious_jet") => DiveModel::AmphibiousJet,
                Some("submerged_only") => DiveModel::SubmergedOnly,
                _ => DiveModel::None,
            },
            combat_layer_model: match tr.dive_model.as_deref() {
                Some("submarine") => CombatLayerModel::NativeSubmarine,
                Some("amphibious_jet") => CombatLayerModel::NativeAmphibiousJet,
                _ => CombatLayerModel::Custom,
            },
            sell_refund_pct: 50,
            wreck_credit_value: 0,
            can_deploy: false,
            deploy_ticks: 167,
            undeploy_ticks: 100,
            deployed_max_shield: 0,
            deployed_range_bonus: Fixed::ZERO,
            deployed_reload_mult_pct: 100,
            nuke_on_death: false,
            auto_repair_aura: false,
            passenger_heal_per_sec: Fixed::ZERO,
            starts_submerged: false,
            auto_dives_on_spawn: false,
            is_builder_for_victory: false,
            is_main_building: false,
            generation_delay_ticks: 0,
            max_module_slots: 0,
            has_rotor: proto.visual.silhouette == ChassisSilhouette::GunshipRotor,
            speed_scale_pct,
            effective_move_speed,
            accel_per_sec: Fixed::ZERO,
            decel_per_sec: Fixed::ZERO,
            lateral_drag_q8: 235,
            turn_before_move: false,
            is_fixed_wing: false,
            is_bomber_overflight: false,
            starter_unit_only: false,
            steering_model: tr.steering_model.unwrap_or_default(),
            contact_mass: tr.contact_mass.map(|mass| {
                let scaled = (f64::from(mass) * 1_000.0).round();
                #[expect(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "validated positive mass rounded to individual units"
                )]
                {
                    scaled as u32
                }
            }),
            deployed_contact_mass: None,
            vertical_flight: tr.vertical_flight.unwrap_or_default(),
            display_height: tr.display_height.map(fixed_decimal),
            cruise_altitude: Fixed::ZERO,
            min_airspeed_ratio_q8: 0,
            armour: 0,
            armour_min_damage_to_keep: 1,
            can_build_structures: true,
            death_explosion_damage: 0,
            death_explosion_radius: Fixed::ZERO,
            death_explosion_friendly_fire: false,
            nuke_on_death_damage: 5_400,
            nuke_on_death_radius: Fixed::from_ratio(25, 2),
            nuke_on_death_disable_when_no_nuke: false,
            energy_regen_when_recharging_per_sec: None,
            energy_decay_kills_unit: false,
            deployed_shield_regen_per_sec: None,
            laser_defense_only_when_deployed: false,
            can_attack_land_while_flying: true,
            sandbox_only: false,
            requires_liftoff_before_move: false,
            max_damage_per_hit: None,
            land_on_ground: false,
            deployed_build_range: None,
            deployed_repair_per_sec: None,
            deployed_build_power: None,
            revert_flat_refund: None,
            revert_ticks: 0,
            embark_on_produce_when_submerged: false,
            reclaim_power_pct: 100,
            build_power_pct: 100,
            produces_deployed: Vec::new(),
            deployed_radius: None,
            deploy_uses_factory_speed: false,
            nano_warmup_ticks: 0,
            nano_requires_body_alignment: false,
            starts_landed_over_land: false,
            max_attack_range_px_bits: None,
            is_melee: false,
            melee_engage_range_px_bits: None,
            builtin_building_contact: false,
            turret_multi_targeting: false,
            is_fixed_firing: false,
            advance_rng_on_discharge: true,
            advance_rng_on_projectile: true,
            can_attack_not_touching_water: true,
            death_explosion_expand_ticks: 0,
        };

        apply_proto_traits(proto, &mut profile);
        profile.wreck_credit_value = tr
            .reclaim_price
            .unwrap_or_else(|| (profile.cumulative_cost.saturating_mul(35) / 100).max(25));
        derive_movement_physics(proto, &mut profile);
        profile.modular_aa_turret_spec = tr
            .module_weapon_ids
            .get(&rw_types::ModularSlotKind::AaTurret)
            .copied()
            .map(default_modular_aa_turret_spec);
        if let Some(registry) = registry {
            crate::work::bind_forms(registry, proto, &mut profile);
        }
        profile.is_main_building = profile.is_structure
            && (matches!(profile.role, UnitRole::CommandCenter | UnitRole::Factory)
                || !profile.can_produce.is_empty());
        profile
    }

    /// Borrows the baked [`TurretSpec`] for non-modular turret socket `idx` without copying.
    #[inline]
    #[must_use]
    pub fn turret_spec_ref(&self, idx: usize) -> Option<&TurretSpec> {
        self.turrets.get(idx)
    }

    /// Resolves the [`TurretSpec`] for turret slot `idx` on a unit, cleanly supporting per-unit
    /// dynamically installed Modular Spider turrets with distinct hexagonal chassis offsets.
    #[must_use]
    pub fn turret_spec_for(&self, idx: usize, weapon_id: WeaponId) -> Option<TurretSpec> {
        if let Some(spec) = self.turrets.get(idx) {
            return Some(*spec);
        }
        if self.max_module_slots > 0 {
            let mut spec = self
                .modular_aa_turret_spec
                .filter(|spec| spec.weapon_id == weapon_id)
                .unwrap_or_else(|| default_modular_aa_turret_spec(weapon_id));
            // S06/S07: Use exact baked 6-socket attachment coordinates and idle orientation.
            spec.offset = modular_spider_attachment_offset(idx);
            spec.base_angle_offset = modular_spider_attachment_idle_dir(idx);
            return Some(spec);
        }
        None
    }
}

/// Applies projectile life, acceleration, and aim-offset defaults for an armed
/// Modular Spider child module (`kind`) without mutating shared base [`WeaponSimProfile`] data (`I10`).
#[must_use]
pub fn modular_slot_weapon_profile(
    kind: rw_types::ModularSlotKind,
    proto: &WeaponProto,
    mut base: WeaponSimProfile,
) -> WeaponSimProfile {
    use rw_types::ModularSlotKind as K;
    let defaults: Option<(u32, Fixed, bool)> = match kind {
        K::SmallGun | K::SmallGunT2 => Some((70, Fixed::ZERO, true)),
        K::GunTurret | K::GunTurretT2 => Some((60, Fixed::ZERO, true)),
        K::Artillery => Some((80, Fixed::from_ratio(21, 10), true)),
        K::Lightning => Some((25, Fixed::ZERO, false)),
        K::AaTurret | K::AaTurretT2 | K::AaFlak => Some((240, Fixed::ZERO, true)),
        _ => None,
    };
    if let Some((life_ticks, accel_per_tick, copy_aim)) = defaults {
        if base.flight_spec.is_none() {
            base.flight_spec = Some(ProjectileFlightSpec {
                initial_speed: proto.projectile_speed,
                target_speed: proto.projectile_speed,
                accel_per_tick,
                delaymove_height: Fixed::ZERO,
                ballistic_height: Fixed::ZERO,
                life_ticks,
                turn_rate_per_tick: None,
                turn_rate_deg_bits: None,
                descent_radius: None,
                launch_delay_ticks: 0,
                muzzle_offset: Fixed::ZERO,
                vertical_speed_px: Fixed::ZERO,
                gravity_px: Fixed::ZERO,
                fixed_arc_rate_px_bits: None,
                true_gravity_px_bits: 0,
                turn_when_near_deg_bits: None,
                wobble_amplitude_px_bits: 0,
                wobble_period_ticks_bits: 0,
                target_ground: false,
            });
        }
        if proto.traits.copy_aim_offset.is_none() && copy_aim {
            base.copy_aim_offset = Some(true);
        }
    }
    base
}

/// Idle turret sweep specification for armed Modular Spider child modules (`I10`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ModularIdleSweepSpec {
    /// Half-angle excursion from the socket's idle resting direction, in degrees.
    pub angle_deg: f32,
    /// Ticks between direction reversals before adding deterministic random jitter.
    pub delay_ticks: f32,
    /// Fraction of the turret's nominal turn speed used during idle sweep.
    pub speed_scale: f32,
    /// Upper bound for the deterministic reversal delay jitter draw (`0..=random_delay_max`).
    pub random_delay_max: i32,
}

/// Returns the idle sweep parameters for a Modular Spider weapon module (`I10`).
#[must_use]
pub const fn modular_slot_idle_sweep(
    kind: rw_types::ModularSlotKind,
) -> Option<ModularIdleSweepSpec> {
    use rw_types::ModularSlotKind as K;
    match kind {
        K::GunTurret => Some(ModularIdleSweepSpec {
            angle_deg: 20.0_f32,
            delay_ticks: 120.0_f32,
            speed_scale: 0.2_f32,
            random_delay_max: 5,
        }),
        K::GunTurretT2 => Some(ModularIdleSweepSpec {
            angle_deg: 20.0_f32,
            delay_ticks: 120.0_f32,
            speed_scale: 0.3_f32,
            random_delay_max: 5,
        }),
        K::AaTurret => Some(ModularIdleSweepSpec {
            angle_deg: 45.0_f32,
            delay_ticks: 110.0_f32,
            speed_scale: 0.6_f32,
            random_delay_max: 5,
        }),
        K::AaTurretT2 => Some(ModularIdleSweepSpec {
            angle_deg: 45.0_f32,
            delay_ticks: 110.0_f32,
            speed_scale: 0.2_f32,
            random_delay_max: 5,
        }),
        K::AaFlak => Some(ModularIdleSweepSpec {
            angle_deg: 45.0_f32,
            delay_ticks: 90.0_f32,
            speed_scale: 0.3_f32,
            random_delay_max: 5,
        }),
        _ => None,
    }
}

/// Builds the authoritative [`TurretSpec`] for armed Modular Spider child module
/// `kind` mounted at hexagonal socket `slot_idx` (`I10`).
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "declarative per-module turret specifications for all 9 armed Modular Spider variants"
)]
pub const fn modular_slot_turret_spec(
    slot_idx: usize,
    kind: rw_types::ModularSlotKind,
    weapon_id: WeaponId,
) -> TurretSpec {
    use rw_types::ModularSlotKind as K;
    let mut spec = default_modular_aa_turret_spec(weapon_id);
    spec.offset = modular_spider_attachment_offset(slot_idx);
    spec.base_angle_offset = modular_spider_attachment_idle_dir(slot_idx);
    spec.aim_offset_spread_bits = Some(0.6_f32.to_bits());
    match kind {
        K::SmallGun => {
            spec.turn_rate_per_tick = 910; // 5 deg/tick
            spec.turn_accel_deg_bits = Some(0.2_f32.to_bits());
            spec.turn_decel_deg_bits = Some(0.2_f32.to_bits());
            spec.reload_delay_ticks_f32_bits = Some(80.0_f32.to_bits());
            spec.warmup_ticks = 0;
            spec.barrel_y_px_bits = Some(17.0_f32.to_bits());
            spec.recoil_offset_px_bits = (-1.0_f32).to_bits();
            spec.recoil_out_ticks_bits = 3.0_f32.to_bits();
            spec.recoil_return_ticks_bits = 4.0_f32.to_bits();
        }
        K::SmallGunT2 => {
            spec.turn_rate_per_tick = 910; // 5 deg/tick
            spec.turn_accel_deg_bits = Some(0.2_f32.to_bits());
            spec.turn_decel_deg_bits = Some(0.2_f32.to_bits());
            spec.reload_delay_ticks_f32_bits = Some(30.0_f32.to_bits());
            spec.warmup_ticks = 0;
            spec.barrel_y_px_bits = Some(17.0_f32.to_bits());
            spec.barrel_x_px_bits = (-3.0_f32).to_bits();
            spec.barrel_odd_dx_px_bits = 6.0_f32.to_bits();
            spec.recoil_offset_px_bits = (-1.0_f32).to_bits();
            spec.recoil_out_ticks_bits = 3.0_f32.to_bits();
            spec.recoil_return_ticks_bits = 4.0_f32.to_bits();
        }
        K::GunTurret => {
            spec.turn_rate_per_tick = 364; // 2 deg/tick
            spec.reload_delay_ticks_f32_bits = Some(20.0_f32.to_bits());
            spec.warmup_ticks = 0;
            spec.barrel_y_px_bits = Some(22.0_f32.to_bits());
            spec.barrel_x_px_bits = (-3.0_f32).to_bits();
            spec.barrel_odd_dx_px_bits = 6.0_f32.to_bits();
            spec.recoil_offset_px_bits = (-0.5_f32).to_bits();
            spec.recoil_out_ticks_bits = 6.0_f32.to_bits();
            spec.recoil_return_ticks_bits = 12.0_f32.to_bits();
        }
        K::GunTurretT2 => {
            spec.turn_rate_per_tick = 1_092; // 6 deg/tick
            spec.reload_delay_ticks_f32_bits = Some(13.0_f32.to_bits());
            spec.warmup_ticks = 0;
            spec.barrel_y_px_bits = Some(23.0_f32.to_bits());
            spec.barrel_x_px_bits = (-4.0_f32).to_bits();
            spec.barrel_odd_dx_px_bits = 8.0_f32.to_bits();
            spec.recoil_offset_px_bits = (-0.5_f32).to_bits();
            spec.recoil_out_ticks_bits = 6.0_f32.to_bits();
            spec.recoil_return_ticks_bits = 12.0_f32.to_bits();
        }
        K::Lightning => {
            spec.turn_rate_per_tick = 364; // 2 deg/tick
            spec.reload_delay_ticks_f32_bits = Some(120.0_f32.to_bits());
            spec.warmup_ticks = 30;
            spec.barrel_y_px_bits = Some(20.0_f32.to_bits());
            spec.recoil_offset_px_bits = (-1.5_f32).to_bits();
            spec.recoil_out_ticks_bits = 3.0_f32.to_bits();
            spec.recoil_return_ticks_bits = 17.0_f32.to_bits();
        }
        K::Artillery => {
            spec.turn_rate_per_tick = 364; // 2 deg/tick
            spec.turn_accel_deg_bits = Some(0.1_f32.to_bits());
            spec.turn_decel_deg_bits = Some(0.1_f32.to_bits());
            spec.reload_delay_ticks_f32_bits = Some(110.0_f32.to_bits());
            spec.warmup_ticks = 20;
            spec.barrel_x_px_bits = (-0.5_f32).to_bits();
            spec.barrel_y_px_bits = Some(36.0_f32.to_bits());
            spec.recoil_offset_px_bits = (-6.0_f32).to_bits();
            spec.recoil_out_ticks_bits = 3.0_f32.to_bits();
            spec.recoil_return_ticks_bits = 38.0_f32.to_bits();
        }
        K::AaTurret => {
            spec.turn_rate_per_tick = 364; // 2 deg/tick
            spec.reload_delay_ticks_f32_bits = Some(85.0_f32.to_bits());
            spec.warmup_ticks = 0;
            spec.barrel_y_px_bits = Some(18.0_f32.to_bits());
            spec.recoil_offset_px_bits = (-3.0_f32).to_bits();
            spec.recoil_out_ticks_bits = 6.0_f32.to_bits();
            spec.recoil_return_ticks_bits = 12.0_f32.to_bits();
        }
        K::AaTurretT2 => {
            spec.turn_rate_per_tick = 1_092; // 6 deg/tick
            spec.reload_delay_ticks_f32_bits = Some(70.0_f32.to_bits());
            spec.warmup_ticks = 0;
            spec.barrel_y_px_bits = Some(6.0_f32.to_bits());
            spec.recoil_offset_px_bits = (-3.0_f32).to_bits();
            spec.recoil_out_ticks_bits = 6.0_f32.to_bits();
            spec.recoil_return_ticks_bits = 12.0_f32.to_bits();
        }
        K::AaFlak => {
            spec.turn_rate_per_tick = 1_092; // 6 deg/tick
            spec.reload_delay_ticks_f32_bits = Some(160.0_f32.to_bits());
            spec.warmup_ticks = 0;
            spec.barrel_y_px_bits = None;
            spec.recoil_offset_px_bits = (-3.0_f32).to_bits();
            spec.recoil_out_ticks_bits = 6.0_f32.to_bits();
            spec.recoil_return_ticks_bits = 12.0_f32.to_bits();
        }
        _ => {}
    }
    spec
}

/// Exact 6-slot Modular Spider attachment offsets in tiles (`(forward, right)` relative to
/// hull center and heading, scaled from 20-pixel tile coordinates; `S06`).
#[must_use]
pub const fn modular_spider_attachment_offset(idx: usize) -> rw_types::Vec2Fx {
    match idx % 6 {
        0 => rw_types::Vec2Fx::new(Fixed::from_ratio(8, 5), Fixed::from_ratio(-11, 20)),
        1 => rw_types::Vec2Fx::new(Fixed::from_ratio(8, 5), Fixed::from_ratio(11, 20)),
        2 => rw_types::Vec2Fx::new(Fixed::from_ratio(3, 10), Fixed::from_ratio(-11, 20)),
        3 => rw_types::Vec2Fx::new(Fixed::from_ratio(3, 10), Fixed::from_ratio(11, 20)),
        4 => rw_types::Vec2Fx::new(Fixed::from_int(-1), Fixed::from_ratio(-1, 2)),
        _ => rw_types::Vec2Fx::new(Fixed::from_int(-1), Fixed::from_ratio(11, 20)),
    }
}

/// Exact 6-slot Modular Spider attachment resting directions relative to hull heading (`S06`/`S07`):
/// `0°, 0°, -90°, +90°, 180°, 180°`.
#[must_use]
pub const fn modular_spider_attachment_idle_dir(idx: usize) -> AngleFx {
    match idx % 6 {
        0 | 1 => AngleFx::ZERO,
        2 => AngleFx::from_degrees_int(-90),
        3 => AngleFx::from_degrees_int(90),
        _ => AngleFx::from_degrees_int(180),
    }
}

/// Constructs the canonical [`TurretSpec`] template for a dynamically installed Modular Spider turret.
#[must_use]
pub const fn default_modular_aa_turret_spec(weapon_id: WeaponId) -> TurretSpec {
    TurretSpec {
        offset: rw_types::Vec2Fx::new(Fixed::from_ratio(-1, 4), Fixed::ZERO),
        parent_turret: None,
        weapon_id,
        submerged_weapon_id: None,
        turn_rate_per_tick: 768,
        firing_arc_half: DEFAULT_HALF_ARC,
        max_traverse_half: 32_768,
        base_angle_offset: AngleFx::ZERO,
        linked_reload_turret: None,
        link_delay_master: None,
        applies_deployed_range_bonus: true,
        warmup_ticks: 0,
        warmup_no_reset: false,
        warmup_calldown_pct: 400,
        recoil_distance: Fixed::from_ratio(3, 20),
        recoil_recovery_per_tick: Fixed::from_ratio(1, 20),
        limiting_range_px_bits: None,
        limiting_min_range_px_bits: None,
        can_attack_not_touching_water: None,
        can_shoot: true,
        slave: false,
        turn_accel_deg_bits: None,
        turn_decel_deg_bits: None,
        recoil_offset_px_bits: 0,
        recoil_out_ticks_bits: 4.0_f32.to_bits(),
        recoil_return_ticks_bits: 7.0_f32.to_bits(),
        barrel_x_px_bits: 0,
        barrel_y_px_bits: None,
        barrel_odd_dx_px_bits: 0,
        barrel_height_px_bits: 0,
        pivot_height_px_bits: 0,
        y_axis_scaling_bits: 1.0_f32.to_bits(),
        warmup_shoot_delay_transfer_bits: 0,
        warmup_calldown_rate_bits: None,
        reload_delay_ticks_f32_bits: None,
        deployed_delay_ticks_f32_bits: None,
        aim_offset_spread_bits: None,
        is_main_nano_turret: false,
        should_reset_turret: true,
        idle_sweep: None,
        deployed_idle_angle_deg: None,
    }
}

/// Scales a raw speed value by `scale_pct` (`300` = `3.0x` RW `px/frame` -> `tiles/sec`).
#[must_use]
pub fn scale_speed_pct(raw: Fixed, scale_pct: u16) -> Fixed {
    if raw <= Fixed::ZERO {
        return Fixed::ZERO;
    }
    if scale_pct == 100 {
        return raw;
    }
    raw.saturating_mul(Fixed::from_ratio(i64::from(scale_pct), 100))
}

/// Converts a declarative [`rw_types::TurretProto`] list into simulation [`TurretSpec`] mounts.
#[must_use]
pub fn turret_specs_from_protos(
    proto: &UnitProto,
    turret_protos: &[rw_types::TurretProto],
) -> Vec<TurretSpec> {
    let mut out = Vec::with_capacity(turret_protos.len());
    for (idx, tp) in turret_protos.iter().enumerate() {
        let weapon_id = match proto
            .weapons
            .get(tp.weapon_index)
            .or_else(|| proto.weapons.first())
            .copied()
        {
            Some(wid) => wid,
            None if tp.can_shoot == Some(false) => WeaponId(0),
            None => continue,
        };
        let max_traverse_half = tp.arc_degrees.map_or(32_768, |deg| {
            if deg >= 360 {
                32_768
            } else {
                // Half-arc in AngleFx units (65_536 = 360 deg => deg / 2 * 65536 / 360).
                let half = (u32::from(deg).saturating_mul(65_536)) / 720;
                u16::try_from(half.min(32_768)).unwrap_or(32_768)
            }
        });
        let recoil_distance = tp.barrel_length.max(Fixed::ZERO);
        out.push(TurretSpec {
            offset: rw_types::Vec2Fx::new(
                tp.offset_fwd_tiles.map_or(tp.offset_x, fixed_decimal),
                tp.offset_lat_tiles.map_or(tp.offset_y, fixed_decimal),
            ),
            parent_turret: tp.parent.as_ref().and_then(|name| {
                turret_protos
                    .iter()
                    .position(|parent| parent.name == *name)
                    .filter(|&parent| parent != idx)
            }),
            weapon_id,
            submerged_weapon_id: tp
                .submerged_weapon_index
                .and_then(|wi| proto.weapons.get(wi).copied()),
            // Preserve explicit zero turn rate for locked mounts; do not fabricate rotation.
            turn_rate_per_tick: tp.turn_rate_per_tick,
            firing_arc_half: tp.firing_arc_deg.map_or(DEFAULT_HALF_ARC, |deg| {
                binary_angle(deg.clamp(0.0, 360.0), 720.0)
            }),
            max_traverse_half,
            base_angle_offset: AngleFx::from_degrees_int(i32::from(tp.idle_angle_deg)),
            linked_reload_turret: tp
                .link_reload_with
                .filter(|&i| i != idx && i < turret_protos.len()),
            link_delay_master: tp
                .link_delay_master
                .filter(|&i| i != idx && i < turret_protos.len()),
            applies_deployed_range_bonus: tp.applies_deployed_range_bonus.unwrap_or(true),
            warmup_ticks: tp.warmup_ticks.unwrap_or_default(),
            warmup_no_reset: tp.warmup_no_reset.unwrap_or(false),
            warmup_calldown_pct: tp.warmup_calldown_pct.unwrap_or(400),
            recoil_distance,
            recoil_recovery_per_tick: Fixed::from_ratio(1, 20),
            limiting_range_px_bits: tp.limiting_range_px.map(f32::to_bits),
            limiting_min_range_px_bits: tp.limiting_min_range_px.map(f32::to_bits),
            can_attack_not_touching_water: tp.can_attack_not_touching_water,
            can_shoot: tp.can_shoot.unwrap_or(true),
            slave: tp.slave.unwrap_or(false),
            turn_accel_deg_bits: tp.turn_accel_deg.map(f32::to_bits),
            turn_decel_deg_bits: tp.turn_decel_deg.or(tp.turn_accel_deg).map(f32::to_bits),
            recoil_offset_px_bits: tp.recoil_offset_px.unwrap_or(0.0_f32).to_bits(),
            recoil_out_ticks_bits: tp.recoil_out_ticks.unwrap_or(4.0_f32).to_bits(),
            recoil_return_ticks_bits: tp.recoil_return_ticks.unwrap_or(7.0_f32).to_bits(),
            barrel_x_px_bits: tp.barrel_x_px.unwrap_or(0.0_f32).to_bits(),
            barrel_y_px_bits: tp.barrel_y_px.map(f32::to_bits),
            barrel_odd_dx_px_bits: tp.barrel_odd_dx_px.unwrap_or(0.0_f32).to_bits(),
            barrel_height_px_bits: tp.barrel_height_px.unwrap_or(0.0_f32).to_bits(),
            pivot_height_px_bits: 0,
            y_axis_scaling_bits: tp.y_axis_scaling.unwrap_or(1.0_f32).to_bits(),
            warmup_shoot_delay_transfer_bits: tp
                .warmup_shoot_delay_transfer
                .unwrap_or(0.0_f32)
                .to_bits(),
            warmup_calldown_rate_bits: tp.warmup_calldown_rate.map(f32::to_bits),
            reload_delay_ticks_f32_bits: tp.reload_delay_ticks_f32.map(f32::to_bits),
            deployed_delay_ticks_f32_bits: tp.deployed_delay_ticks_f32.map(f32::to_bits),
            aim_offset_spread_bits: tp.aim_offset_spread.map(f32::to_bits),
            is_main_nano_turret: tp.is_main_nano_turret.unwrap_or(false),
            should_reset_turret: !proto.traits.is_structure.unwrap_or(false),
            idle_sweep: None,
            deployed_idle_angle_deg: None,
        });
    }
    out
}

#[expect(
    clippy::too_many_lines,
    reason = "maps all declarative UnitTraitsProto fields onto UnitSimProfile"
)]
fn apply_proto_traits(proto: &UnitProto, p: &mut UnitSimProfile) {
    let tr = &proto.traits;
    if let Some(ref role) = tr.role {
        p.role = match role.as_str() {
            "command_center" => UnitRole::CommandCenter,
            "extractor" => UnitRole::Extractor {
                tier: tr.tech_tier.unwrap_or(p.tech_tier).max(1),
                branch: match tr.extractor_branch.as_deref() {
                    Some("overclocked") => ExtractorBranch::Overclocked,
                    Some("reinforced") => ExtractorBranch::Reinforced,
                    _ => ExtractorBranch::Standard,
                },
            },
            "fabricator" => UnitRole::Fabricator {
                tier: tr.tech_tier.unwrap_or(p.tech_tier).max(1),
            },
            "factory" => UnitRole::Factory,
            "builder" => UnitRole::Builder,
            "repair_bay" => UnitRole::RepairBay,
            "turret" => UnitRole::Turret,
            "laser_defense" => UnitRole::LaserDefense,
            "radar" => UnitRole::Radar,
            "transport" => UnitRole::Transport,
            "nuke_silo" => UnitRole::NukeSilo,
            "anti_nuke" => UnitRole::AntiNuke,
            _ => UnitRole::Combat,
        };
    }
    if let Some(seconds) = tr.direct_build_time_seconds {
        p.direct_build_time_ticks = Some(seconds_to_ticks(seconds));
    }
    p.production_time_ticks_override = tr
        .production_time_ticks
        .or(p.production_time_ticks_override);
    p.revert_flat_refund = tr.revert_refund.or(p.revert_flat_refund);
    p.revert_ticks = tr.revert_ticks.unwrap_or(p.revert_ticks);
    p.is_builder_for_victory = tr
        .is_builder_for_victory
        .unwrap_or(p.is_builder_for_victory);
    p.reclaim_power_pct = tr.reclaim_power_pct.unwrap_or(p.reclaim_power_pct);
    if let Some(v) = tr.build_power_pct {
        p.build_power_pct = u32::from(v);
    }
    p.nano_warmup_ticks = tr.nano_warmup_ticks.unwrap_or(p.nano_warmup_ticks);
    p.nano_requires_body_alignment = tr
        .nano_requires_body_alignment
        .unwrap_or(p.nano_requires_body_alignment);
    p.deploy_uses_factory_speed = tr
        .deploy_uses_factory_speed
        .unwrap_or(p.deploy_uses_factory_speed);
    p.requires_liftoff_before_move = tr
        .requires_liftoff_before_move
        .unwrap_or(p.requires_liftoff_before_move);
    p.starts_landed_over_land = tr
        .starts_landed_over_land
        .unwrap_or(p.starts_landed_over_land);
    p.auto_dives_on_spawn = tr.auto_dives_on_spawn.unwrap_or(p.auto_dives_on_spawn);
    p.transport_forbids_water_unload = tr
        .transport_forbids_water_unload
        .unwrap_or(p.transport_forbids_water_unload);
    p.transport_requires_water = tr
        .transport_requires_water
        .unwrap_or(p.transport_requires_water);
    p.embark_on_produce_when_submerged = tr
        .embark_on_produce_when_submerged
        .unwrap_or(p.embark_on_produce_when_submerged);
    p.deployed_build_power = tr.deployed_build_power.or(p.deployed_build_power);
    p.deployed_build_range = tr.deployed_build_range.or(p.deployed_build_range);
    p.deployed_repair_per_sec = tr.deployed_repair_per_sec.or(p.deployed_repair_per_sec);
    p.deployed_radius = tr.deployed_radius.or(p.deployed_radius);
    p.sight_range_while_not_built = tr
        .sight_range_while_not_built
        .or(p.sight_range_while_not_built);
    p.water_turn_rate_per_tick = tr.water_turn_rate_per_tick.or(p.water_turn_rate_per_tick);
    p.submerged_turn_rate_per_tick = tr
        .submerged_turn_rate_per_tick
        .or(p.submerged_turn_rate_per_tick);
    if let Some(v) = tr.is_structure {
        p.is_structure = v;
        if v {
            for t in &mut p.turrets {
                t.should_reset_turret = false;
            }
        }
    }
    if let Some(v) = tr.requires_resource_node {
        p.requires_resource_node = v;
    }
    if let Some(v) = tr.income_per_sec {
        p.income_per_sec = v;
    }
    if let Some(v) = tr.cumulative_cost {
        p.cumulative_cost = v.max(0);
    }
    if !tr.can_build.is_empty() {
        p.can_build.clone_from(&tr.can_build);
    }
    if !tr.can_produce.is_empty() {
        p.can_produce.clone_from(&tr.can_produce);
    }
    if tr.can_force_nano_build == Some(false) {
        p.can_force_nano_build.clear();
    } else if let Some(units) = &tr.force_nano_build_units {
        p.can_force_nano_build.clone_from(units);
    } else if tr.can_force_nano_build == Some(true) {
        p.can_force_nano_build.clone_from(&p.can_produce);
    }
    if tr.produces_deployed == Some(false) {
        p.produces_deployed.clear();
    } else if let Some(units) = &tr.produces_deployed_units {
        p.produces_deployed.clone_from(units);
    } else if tr.produces_deployed == Some(true) {
        p.produces_deployed.clone_from(&p.can_produce);
    }
    if !tr.upgrade_to.is_empty() {
        p.upgrade_to.clone_from(&tr.upgrade_to);
    }
    if let Some(rev) = tr.revert_to {
        p.revert_to = Some((rev, tr.revert_refund_pct.unwrap_or(50)));
    }
    if let Some(v) = tr.build_power {
        p.build_power = u32::from(v);
    }
    if let Some(v) = tr.build_range {
        p.build_range = v;
    }
    if let Some(v) = tr.can_reclaim {
        p.can_reclaim = v;
    }
    if let Some(v) = tr.can_build_nuke {
        p.can_build_nuke = v;
    }
    if let Some(v) = tr.repair_per_sec {
        p.repair_per_sec = v;
    }
    if let Some(v) = tr.self_repair_per_sec {
        p.self_repair_per_sec = v;
    }
    if let Some(v) = tr.shield_regen_per_sec {
        p.shield_regen_per_sec = v;
    }
    if let Some(v) = tr.shield_regen_delay_ticks {
        p.shield_regen_delay_ticks = v;
    }
    if let Some(v) = tr.max_energy {
        p.max_energy = v;
    }
    if let Some(v) = tr.energy_regen_per_sec {
        p.energy_regen_per_sec = v;
    }
    if let Some(v) = tr.energy_needs_full_recharge {
        p.energy_needs_full_recharge = v;
    }
    if let Some(v) = tr.production_speed_mult_pct {
        p.production_speed_mult_pct = v.max(10);
    }
    if let Some(v) = tr.embark_on_produce {
        p.embark_on_produce = v;
    }
    if let Some(v) = tr.over_cliff {
        p.over_cliff = v;
    }
    if let Some(v) = tr.can_submerge {
        p.can_submerge = v;
    }
    if let Some(v) = tr.starts_submerged {
        p.starts_submerged = v;
    }
    if let Some(v) = tr.submerged_only {
        p.submerged_only = v;
        if v {
            p.can_submerge = true;
            p.starts_submerged = true;
        }
    }
    if let Some(v) = tr.water_move_speed {
        p.water_move_speed = Some(scale_speed_pct(v, p.speed_scale_pct));
    }
    if let Some(v) = tr.submerged_move_speed {
        p.submerged_move_speed = Some(scale_speed_pct(v, p.speed_scale_pct));
    }
    if let Some(v) = tr.submerged_range_override {
        p.submerged_range_override = Some(v);
    }
    if let Some(v) = tr.transport_capacity {
        p.transport_capacity = u16::from(v);
    }
    if let Some(v) = tr.transport_slot_cost {
        p.transport_slot_cost = u16::from(v);
    }
    if !tr.transport_allowed_domains.is_empty() {
        p.transport_allowed_domains
            .clone_from(&tr.transport_allowed_domains);
    }
    if let Some(v) = tr.kill_passengers_on_death {
        p.kill_passengers_on_death = v;
    }
    if let Some(v) = tr.passenger_heal_per_sec {
        p.passenger_heal_per_sec = v;
    }
    if let Some(v) = tr.is_stealth {
        p.is_stealth = v;
    }
    if let Some(v) = tr.detects_stealth_range {
        p.detects_stealth_range = v;
    }
    if let Some(v) = tr.radar_range {
        p.radar_range = v;
    }
    if let Some(v) = tr.can_deploy {
        p.can_deploy = v;
    }
    if let Some(v) = tr.deploy_ticks {
        p.deploy_ticks = u16::try_from(v).unwrap_or(u16::MAX);
    }
    if let Some(v) = tr.undeploy_ticks {
        p.undeploy_ticks = u16::try_from(v).unwrap_or(u16::MAX);
    }
    if let Some(v) = tr.deployed_max_shield {
        p.deployed_max_shield = v;
    }
    if let Some(v) = tr.deployed_range_bonus {
        p.deployed_range_bonus = v;
    }
    if let Some(v) = tr.deployed_reload_mult_pct {
        p.deployed_reload_mult_pct = v.max(10);
    }
    if let Some(v) = tr.nuke_on_death {
        p.nuke_on_death = v;
    }
    if let Some(v) = tr.auto_repair_aura {
        p.auto_repair_aura = v;
    }
    if let Some(v) = tr.max_module_slots {
        p.max_module_slots = v;
    }
    if let Some(v) = tr.tech_tier {
        p.tech_tier = v;
    }
    if let Some(v) = tr.sell_refund_pct {
        p.sell_refund_pct = v.min(100);
    }
    if let Some(v) = tr.has_rotor {
        p.has_rotor = v;
    }
    if let Some(v) = tr.starter_unit_only {
        p.starter_unit_only = v;
    }
    if let Some(ref ld) = tr.laser_defense {
        let recharge_ticks = if ld.recharge_per_sec > Fixed::ZERO {
            u32::try_from(
                Fixed::from_int(60)
                    .saturating_div(ld.recharge_per_sec)
                    .to_int_round()
                    .max(1),
            )
            .unwrap_or(45)
        } else {
            45
        };
        let max_energy_micros = ld
            .max_energy_micros
            .unwrap_or_else(|| i64::from(ld.max_energy.max(1)).saturating_mul(1_000_000));
        let energy_per_shot_micros = ld
            .energy_per_shot_micros
            .unwrap_or_else(|| i64::from(ld.energy_per_shot.max(1)).saturating_mul(1_000_000));
        let recharge_per_tick_micros = ld.recharge_per_tick_micros.unwrap_or_else(|| {
            if ld.recharge_per_sec > Fixed::ZERO {
                ((i64::from(ld.recharge_per_sec.to_raw()).saturating_mul(1_000_000))
                    / (i64::from(Fixed::SCALE) * 60))
                    .max(1)
            } else {
                (energy_per_shot_micros / i64::from(recharge_ticks.max(1))).max(1)
            }
        });
        let max_shots = if max_energy_micros <= 0 {
            0
        } else {
            u16::try_from(
                ((max_energy_micros.saturating_sub(1)) / energy_per_shot_micros.max(1))
                    .saturating_add(1),
            )
            .unwrap_or(u16::MAX)
        };
        p.laser_defense = Some(LaserDefenseSpec {
            range: ld.radius,
            cooldown_ticks: tr.laser_defense_cooldown_ticks.unwrap_or(1),
            max_charges: max_shots,
            energy_per_shot: u16::try_from(ld.energy_per_shot.max(1)).unwrap_or(1),
            recharge_ticks: tr.laser_defense_recharge_ticks.unwrap_or(recharge_ticks),
            needs_full_recharge: ld.needs_full_recharge,
            max_energy_micros,
            energy_per_shot_micros,
            recharge_per_tick_micros,
            offset_x_px_bits: ld.offset_x_px.unwrap_or(0.0).to_bits(),
            offset_y_px_bits: ld.offset_y_px.unwrap_or(0.0).to_bits(),
            barrel_px_bits: ld.barrel_px.unwrap_or(0.0).to_bits(),
        });
    }
    if let Some(ref ns) = tr.nuke_spec {
        p.nuke_spec = Some(NukeSiloSpec {
            max_stored: u16::from(ns.max_stored),
            missile_cost: ns.build_cost,
            build_ticks: ns.build_ticks,
            blast_radius: ns.splash_radius,
            core_damage: ns.core_damage,
            splash_damage: (ns.splash_damage > 0).then_some(ns.splash_damage),
            launch_speed: ns.launch_speed,
            acceleration: ns.acceleration.unwrap_or_default(),
            travel_speed: ns.max_speed.unwrap_or(ns.launch_speed),
            move_height: ns.move_height.unwrap_or(Fixed::from_int(4)),
            apex: ns.apex.unwrap_or(Fixed::from_ratio(11, 2)),
            min_range: ns.min_range.unwrap_or(Fixed::from_int(13)),
        });
    }
    if let Some(ref ans) = tr.anti_nuke_spec {
        p.anti_nuke_spec = Some(AntiNukeSpec {
            mount_px: None,
            max_stored: u16::from(ans.max_stored),
            interceptor_cost: ans.build_cost,
            build_ticks: ans.build_ticks,
            intercept_radius: ans.intercept_radius,
            target_intercept_radius: ans.target_intercept_radius.unwrap_or(Fixed::from_int(50)),
            interceptor_speed: ans.interceptor_speed,
            launch_speed: ans.launch_speed.unwrap_or(ans.interceptor_speed),
            acceleration: ans.acceleration.unwrap_or_default(),
            min_height: ans.min_height.unwrap_or(Fixed::from_ratio(5, 2)),
            move_height: ans.move_height.unwrap_or(Fixed::from_int(4)),
            apex: ans.apex.unwrap_or(Fixed::from_ratio(11, 2)),
        });
    }
    if tr.armour != 0 {
        p.armour = tr.armour;
    }
    if let Some(v) = tr.armour_min_damage_to_keep {
        p.armour_min_damage_to_keep = v.max(0);
    }
    if let Some(v) = tr.can_build_structures {
        p.can_build_structures = v;
    }
    if let Some(v) = tr.death_explosion_damage {
        p.death_explosion_damage = v.max(0);
    }
    if let Some(v) = tr.death_explosion_radius {
        p.death_explosion_radius = v;
    }
    if let Some(v) = tr.death_explosion_friendly_fire {
        p.death_explosion_friendly_fire = v;
    }
    if let Some(v) = tr.nuke_on_death_damage {
        p.nuke_on_death_damage = v.max(0);
    }
    if let Some(v) = tr.nuke_on_death_radius {
        p.nuke_on_death_radius = v;
    }
    if let Some(v) = tr.nuke_on_death_disable_when_no_nuke {
        p.nuke_on_death_disable_when_no_nuke = v;
    }
    if let Some(v) = tr.energy_regen_when_recharging_per_sec {
        p.energy_regen_when_recharging_per_sec = Some(v);
    }
    if let Some(v) = tr.energy_decay_kills_unit {
        p.energy_decay_kills_unit = v;
    }
    if let Some(v) = tr.deployed_shield_regen_per_sec {
        p.deployed_shield_regen_per_sec = Some(v);
    }
    if let Some(v) = tr.laser_defense_only_when_deployed {
        p.laser_defense_only_when_deployed = v;
    }
    if let Some(v) = tr.can_attack_land_while_flying {
        p.can_attack_land_while_flying = v;
    }
    if let Some(v) = tr.sandbox_only {
        p.sandbox_only = v;
    }
    if let Some(v) = tr.max_damage_per_hit {
        p.max_damage_per_hit = Some(v.max(1));
    }
    if let Some(v) = tr.land_on_ground {
        p.land_on_ground = v;
    }
    if let Some(v) = tr.max_attack_range_px {
        p.max_attack_range_px_bits = Some(v.to_bits());
    }
    if let Some(v) = tr.is_melee {
        p.is_melee = v;
    }
    if let Some(v) = tr
        .melee_engage_range_px
        .filter(|v| v.is_finite() && *v >= 0.0)
    {
        p.melee_engage_range_px_bits = Some(v.to_bits());
    }
    if let Some(v) = tr.builtin_building_contact {
        p.builtin_building_contact = v;
    }
    if let Some(v) = tr.turret_multi_targeting {
        p.turret_multi_targeting = v;
    }
    if let Some(v) = tr.is_fixed_firing {
        p.is_fixed_firing = v;
    }
    if let Some(v) = tr.advance_rng_on_discharge {
        p.advance_rng_on_discharge = v;
    }
    if let Some(v) = tr.advance_rng_on_projectile {
        p.advance_rng_on_projectile = v;
    }
    if let Some(v) = tr.can_attack_not_touching_water {
        p.can_attack_not_touching_water = v;
    }
    if let Some(v) = tr.death_explosion_expand_ticks {
        p.death_explosion_expand_ticks = v;
    }
}

/// Replace fully specified mounts, or merge sparse external overrides into existing mounts.
#[expect(
    clippy::too_many_lines,
    reason = "merges each optional TurretProto override field into existing TurretSpec entries"
)]
pub(crate) fn merge_turret_protos_into_profile(
    proto: &UnitProto,
    turret_protos: &[rw_types::TurretProto],
    p: &mut UnitSimProfile,
) {
    if turret_protos.is_empty() {
        return;
    }
    let baked = turret_specs_from_protos(proto, turret_protos);
    if baked.is_empty() {
        return;
    }
    if baked.len() != p.turrets.len() {
        p.turrets = baked;
        return;
    }
    for ((dst, src), tp) in p.turrets.iter_mut().zip(baked).zip(turret_protos) {
        if tp.warmup_ticks.is_some() {
            dst.warmup_ticks = src.warmup_ticks;
        }
        if tp.warmup_no_reset.is_some() {
            dst.warmup_no_reset = src.warmup_no_reset;
        }
        if tp.warmup_calldown_pct.is_some() {
            dst.warmup_calldown_pct = src.warmup_calldown_pct;
        }
        if tp.parent.is_some() {
            dst.parent_turret = src.parent_turret;
        }
        if tp.firing_arc_deg.is_some() {
            dst.firing_arc_half = src.firing_arc_half;
        }
        if tp.link_reload_with.is_some() {
            dst.linked_reload_turret = src.linked_reload_turret;
        }
        if tp.link_delay_master.is_some() {
            dst.link_delay_master = src.link_delay_master;
        }
        if tp.applies_deployed_range_bonus.is_some() {
            dst.applies_deployed_range_bonus = src.applies_deployed_range_bonus;
        }
        if tp.limiting_range_px.is_some() {
            dst.limiting_range_px_bits = src.limiting_range_px_bits;
        }
        if tp.limiting_min_range_px.is_some() {
            dst.limiting_min_range_px_bits = src.limiting_min_range_px_bits;
        }
        if tp.can_attack_not_touching_water.is_some() {
            dst.can_attack_not_touching_water = src.can_attack_not_touching_water;
        }
        if tp.can_shoot.is_some() {
            dst.can_shoot = src.can_shoot;
        }
        if tp.slave.is_some() {
            dst.slave = src.slave;
        }
        if tp.turn_accel_deg.is_some() {
            dst.turn_accel_deg_bits = src.turn_accel_deg_bits;
            if tp.turn_decel_deg.is_none() {
                dst.turn_decel_deg_bits = src.turn_accel_deg_bits;
            }
        }
        if tp.turn_decel_deg.is_some() {
            dst.turn_decel_deg_bits = src.turn_decel_deg_bits;
        }
        if tp.recoil_offset_px.is_some() {
            dst.recoil_offset_px_bits = src.recoil_offset_px_bits;
        }
        if tp.recoil_out_ticks.is_some() {
            dst.recoil_out_ticks_bits = src.recoil_out_ticks_bits;
        }
        if tp.recoil_return_ticks.is_some() {
            dst.recoil_return_ticks_bits = src.recoil_return_ticks_bits;
        }
        if tp.barrel_x_px.is_some() {
            dst.barrel_x_px_bits = src.barrel_x_px_bits;
        }
        if tp.barrel_y_px.is_some() {
            dst.barrel_y_px_bits = src.barrel_y_px_bits;
        }
        if tp.barrel_odd_dx_px.is_some() {
            dst.barrel_odd_dx_px_bits = src.barrel_odd_dx_px_bits;
        }
        if tp.barrel_height_px.is_some() {
            dst.barrel_height_px_bits = src.barrel_height_px_bits;
        }
        if tp.y_axis_scaling.is_some() {
            dst.y_axis_scaling_bits = src.y_axis_scaling_bits;
        }
        if tp.warmup_shoot_delay_transfer.is_some() {
            dst.warmup_shoot_delay_transfer_bits = src.warmup_shoot_delay_transfer_bits;
        }
        if tp.warmup_calldown_rate.is_some() {
            dst.warmup_calldown_rate_bits = src.warmup_calldown_rate_bits;
        }
        if tp.reload_delay_ticks_f32.is_some() {
            dst.reload_delay_ticks_f32_bits = src.reload_delay_ticks_f32_bits;
        }
        if tp.deployed_delay_ticks_f32.is_some() {
            dst.deployed_delay_ticks_f32_bits = src.deployed_delay_ticks_f32_bits;
        }
        if tp.aim_offset_spread.is_some() {
            dst.aim_offset_spread_bits = src.aim_offset_spread_bits;
        }
        if tp.is_main_nano_turret.is_some() {
            dst.is_main_nano_turret = src.is_main_nano_turret;
        }
        dst.weapon_id = src.weapon_id;
        if tp.submerged_weapon_index.is_some() {
            dst.submerged_weapon_id = src.submerged_weapon_id;
        }
        if tp.offset_x != Fixed::ZERO
            || tp.offset_y != Fixed::ZERO
            || tp.offset_fwd_tiles.is_some()
            || tp.offset_lat_tiles.is_some()
        {
            dst.offset = src.offset;
        }
        dst.turn_rate_per_tick = src.turn_rate_per_tick;
        dst.recoil_distance = src.recoil_distance;
        if tp.arc_degrees.is_some() {
            dst.max_traverse_half = src.max_traverse_half;
        }
        if tp.idle_angle_deg != 0 {
            dst.base_angle_offset = src.base_angle_offset;
        }
    }
}

// Quantize decimal configuration once, before simulation. Using a rational here keeps
// rates such as 0.015 * 60 exact until the final Q16.16 conversion.
#[expect(
    clippy::cast_possible_truncation,
    reason = "round to integer millionths before fixed-point conversion"
)]
fn millionths(value: f32) -> i64 {
    (f64::from(value) * 1_000_000.0).round() as i64
}

fn fixed_decimal(value: f32) -> Fixed {
    Fixed::from_ratio(millionths(value), 1_000_000)
}

pub(crate) fn binary_angle(value: f32, divisor: f64) -> u16 {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "rounded binary angle saturates to u16"
    )]
    let angle = (f64::from(value) * 65536.0 / divisor).round() as u16;
    angle
}

fn seconds_to_ticks(seconds: f32) -> u32 {
    u32::try_from((millionths(seconds).max(0).saturating_mul(60) + 500_000) / 1_000_000)
        .unwrap_or(u32::MAX)
}

fn derive_movement_physics(proto: &UnitProto, p: &mut UnitSimProfile) {
    let tr = &proto.traits;
    let speed = p.effective_move_speed;
    p.is_bomber_overflight = tr.is_bomber_overflight.unwrap_or(p.is_bomber_overflight);
    if p.is_structure || speed <= Fixed::ZERO {
        p.lateral_drag_q8 = 255;
        return;
    }

    p.is_fixed_wing = tr.is_fixed_wing.unwrap_or(false);
    let heavy_hover = p.tech_tier >= 3;
    let capital = p.tech_tier >= 3 || proto.max_hp >= 1200;
    let (drag, turn_first, throttle, brake) = match proto.move_domain {
        MoveDomain::Air if p.is_fixed_wing => (180, false, 21, 27),
        MoveDomain::Air => (190, false, 21, 27),
        MoveDomain::Hover if heavy_hover => (26, false, 10, 9),
        MoveDomain::Hover => (36, false, 17, 13),
        MoveDomain::Naval if capital => (100, true, 8, 12),
        MoveDomain::Naval => (130, true, 14, 19),
        MoveDomain::Land | MoveDomain::Amphibious => {
            if p.tech_tier >= 3 || proto.max_hp >= 2400 {
                (235, true, 9, 16)
            } else if p.tech_tier == 2 {
                (235, true, 25, 32)
            } else {
                (235, true, 34, 46)
            }
        }
    };
    p.lateral_drag_q8 = tr.lateral_drag_q8.unwrap_or(drag);
    p.turn_before_move = tr.move_sliding_mode.map_or(turn_first, |slide| !slide);
    p.min_airspeed_ratio_q8 =
        tr.min_airspeed_ratio_q8
            .unwrap_or(if p.is_fixed_wing { 160 } else { 0 });
    p.cruise_altitude =
        if proto.move_domain == MoveDomain::Hover && tr.vertical_flight == Some(false) {
            Fixed::ZERO
        } else {
            tr.target_height.map_or_else(
                || match proto.move_domain {
                    MoveDomain::Air => Fixed::from_ratio(35, 20),
                    MoveDomain::Hover => Fixed::HALF,
                    _ => Fixed::ZERO,
                },
                fixed_decimal,
            )
        };
    let rate = |declared: Option<f32>, fallback| {
        let factor = if let Some(value) = declared {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "round per-second factor to hundred-thousandths before fixed-point conversion"
            )]
            let scaled = (f64::from(value) * 6_000_000.0).round() as i64;
            Fixed::from_ratio(scaled, 100_000)
        } else {
            Fixed::from_ratio(fallback, 10)
        };
        speed.saturating_mul(factor).max(Fixed::from_ratio(1, 4))
    };
    p.accel_per_sec = rate(tr.move_acceleration, throttle);
    p.decel_per_sec = rate(tr.move_deceleration, brake);
}

/// Projectile motion in tiles, seconds and simulation ticks.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ProjectileFlightSpec {
    /// Launch speed in tiles per second.
    pub initial_speed: Fixed,
    /// Terminal speed in tiles per second.
    pub target_speed: Fixed,
    /// Speed change per tick.
    pub accel_per_tick: Fixed,
    /// Altitude required to start horizontal travel.
    pub delaymove_height: Fixed,
    /// Apex of the climb in tiles.
    pub ballistic_height: Fixed,
    /// Lifetime in ticks.
    pub life_ticks: u32,
    /// Optional angular speed in binary angle units per tick.
    pub turn_rate_per_tick: Option<u16>,
    /// Exact authored angular turn speed in binary32 degrees per tick (`None` = instant snap).
    pub turn_rate_deg_bits: Option<u32>,
    /// Distance from the target at which descent begins.
    pub descent_radius: Option<Fixed>,
    /// Additional delay before release.
    pub launch_delay_ticks: u16,
    /// Distance from turret pivot to muzzle in tiles.
    pub muzzle_offset: Fixed,
    /// Upward travel per tick in pixels for ground-targeted shells.
    pub vertical_speed_px: Fixed,
    /// Downward travel per tick in pixels while above ground.
    pub gravity_px: Fixed,
    /// Fixed vertical arc climb/descent rate in px/tick (binary32 bits; `None` = use current speed).
    pub fixed_arc_rate_px_bits: Option<u32>,
    /// Vertical velocity decrement per tick (`w -= true_gravity`, binary32 bits).
    pub true_gravity_px_bits: u32,
    /// Near-target homing turn rate in deg/tick when `D < 225` (binary32 bits; negative snaps).
    pub turn_when_near_deg_bits: Option<u32>,
    /// Perpendicular sinusoidal wobble amplitude in px/tick (binary32 bits).
    pub wobble_amplitude_px_bits: u32,
    /// Perpendicular sinusoidal wobble period in ticks (binary32 bits).
    pub wobble_period_ticks_bits: u32,
    /// Explicit ground-point targeting independent of vertical lift (`G05`/`G28`/`G29`/`G32`).
    pub target_ground: bool,
}

/// Rich deterministic simulation profile for a [`WeaponId`].
#[expect(
    clippy::struct_excessive_bools,
    reason = "weapon profile stores orthogonal combat behavior and VFX archetype flags"
)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct WeaponSimProfile {
    /// Percentage of damage bypassing energy shields (`0..=100`).
    pub shield_pierce_pct: u16,
    /// Damage multiplier percentage applied against grounded structures (`50` for lightning, `100` default).
    pub building_damage_mult_pct: u16,
    /// Damage multiplier percentage applied against energy shields (`75` for AA beam, `100` default).
    pub shield_damage_mult_pct: u16,
    /// Damage multiplier percentage applied against unit hull HP (`100` default; `0` for EMP-only; `CB-051`).
    pub hull_damage_mult_pct: u16,
    /// Minimum splash radius in pixels inside which units are ignored (`0` default; `CB-051`).
    pub area_min_radius_px_bits: u32,
    /// Optional dead-target retarget search radius in binary32 pixels (`0` = `120.0 px`; `CB-029`).
    pub retarget_radius_px_bits: u32,
    /// Optional dead-target retarget forward lead offset in binary32 pixels (`0` = `15.0 px`; `CB-029`).
    pub retarget_lead_px_bits: u32,
    /// Whether point-defense Laser Defense can intercept this weapon's projectiles.
    pub deflectable: bool,
    /// Capacitor energy cost for Laser Defense to deflect one projectile from this weapon.
    pub deflection_cost: u16,
    /// Whether this weapon can engage submerged submarines.
    pub hits_submerged: bool,
    /// If `true`, engages submerged targets only while the shooter is submerged (and surface/air while surfaced).
    pub hits_submerged_only_when_submerged: bool,
    /// If `true`, shooter must be located over water to fire this weapon (`nautilus_torpedo_salvo`).
    pub requires_shooter_in_water: bool,
    /// Whether `AoE` splash damages both air and ground targets simultaneously (`false` by default).
    pub splash_hits_all_domains: bool,
    /// Homing turn rate (`AngleFx` units/tick) for [`ProjectileKind::Homing`].
    pub homing_turn_rate: u16,
    /// Number of projectiles/strikes discharged per fire cycle (`1` default; `2..=6` for multi-barrel salvos).
    pub salvo_count: u8,
    /// Optional ramped minimum reload ticks for fire-rate ramp-up weapons (Heavy Interceptor, Minigun Mech).
    pub ramped_reload_ticks: Option<u32>,
    /// Minimum firing range in world tiles (`Fixed::ZERO` = none).
    pub min_range: Fixed,
    /// Effective world-space firing range (normalizes vanilla pixel-scale `mods/core` ranges by `1 tile = 20 px`).
    pub effective_range: Fixed,
    /// Unit energy consumed per firing cycle (`Fixed::ZERO` = unlimited).
    pub energy_per_shot: Fixed,
    /// `true` for Tesla / Lightning electric arc weapons.
    pub is_lightning: bool,
    /// `true` for Flamethrower thermal stream weapons.
    pub is_flame: bool,
    /// Flat target armor ignored by this weapon (`0` default).
    pub armour_ignore_amount: i32,
    /// If `true`, splash deals flat `100%` across `splash_radius` with no linear falloff.
    pub area_damage_no_falloff: bool,
    /// Percentage of damage deflected by shields (`100` = `1.0x`, `10` = `0.1x` lightning turret).
    pub shield_defection_mult_pct: u16,
    /// Optional separate area-of-effect splash damage (for direct + area hybrid weapons).
    pub splash_damage: Option<i32>,
    /// If `true`, this weapon can ONLY target submerged submarines (never surfaced ships).
    pub submerged_target_only: bool,
    /// If `true`, this weapon can ONLY fire while the shooter itself is submerged (`nautilus_torpedo_salvo`).
    pub requires_shooter_submerged: bool,
    /// If `true`, this weapon can ONLY fire while the shooter itself is surfaced (`nautilus_surfaced_salvo`).
    pub requires_shooter_surfaced: bool,
    /// If `true`, impact/splash damage from this weapon can also hit friendly/allied units.
    pub friendly_fire: bool,
    /// Weapon-level warmup ticks used as fallback when a dynamic turret slot (such as
    /// Modular Spider `modular_artillery` / `modular_lightning`) has `TurretSpec::warmup_ticks == 0`.
    pub default_warmup_ticks: u16,
    /// Ground scatter radius in pixels.
    pub target_ground_spread_px: Fixed,
    /// Scatter for split projectiles only, in pixels.
    pub split_target_ground_spread_px: Fixed,
    /// Launch speed variation in pixels per tick.
    pub speed_spread: Fixed,
    /// Track live targets even for area damage.
    pub tracks_live_target: bool,
    /// Acquire a new target when the original dies.
    pub auto_retarget_on_dead: bool,
    /// Override rotation speed for dynamic mounts, in binary angle units per tick.
    pub mount_turn_rate: Option<u16>,
    /// Relative launch ticks, zero-padded to retain value semantics in the combat loop.
    pub salvo_stagger_ticks: [u16; rw_types::registry::MAX_SALVO_DELAYS],
    /// Number of authored launch delays.
    pub salvo_stagger_len: u8,
    /// Per-projectile energy draw for a staggered volley.
    pub energy_per_salvo_shot: Option<Fixed>,
    /// Exact binary32 energy cost per firing cycle (`P1-14`, preserved alongside legacy `Fixed`).
    pub energy_per_shot_f32_bits: Option<u32>,
    /// Exact binary32 energy cost per staggered salvo shot (`P1-14`).
    pub energy_per_salvo_shot_f32_bits: Option<u32>,
    /// Increase damage while the beam stays on its target.
    pub continuous_ramping_beam: bool,
    /// Reuse the mount's previous live instant beam projectile (`P1-15`).
    pub instant_reuse_last: bool,
    /// Feed reused beam sweep offsets back into turret aim (`P1-15`).
    pub instant_reuse_last_change_aim: bool,
    /// Keep active beam origin attached to the firing mount's live muzzle (`P1-15`).
    pub move_with_parent: bool,
    /// Constant target sweep amplitude in pixels for reusable beams (`P1-15`).
    pub sweep_offset_px_bits: u32,
    /// Target-radius multiplier for reusable beam sweep offset (`P1-15`).
    pub sweep_offset_from_target_radius_bits: u32,
    /// Angular progression speed of reusable beam sweep offset (`P1-15`).
    pub sweep_speed_bits: u32,
    /// Optional acceleration, climb and lifetime model.
    pub flight_spec: Option<ProjectileFlightSpec>,
    /// Whether area damage ignores shallow-submerged immunity (`G17`).
    pub area_hit_underwater_always: bool,
    /// Explicit area damage layer policy (`G12`).
    pub area_domain: rw_types::AreaDamageDomain,
    /// Exact weapon reload delay in binary32 ticks (`G34`).
    pub reload_delay_ticks_f32_bits: Option<u32>,
    /// Launch origin frame override (`G39`/`G40`/`G41`).
    pub origin: rw_types::WeaponOrigin,
    /// Whether fresh projectiles copy the mount's aim offset (`None` = default policy).
    pub copy_aim_offset: Option<bool>,
    /// Resolved child weapon ID spawned when this projectile expires (`G36`).
    pub spawn_on_expiry_weapon: Option<WeaponId>,
}

impl Default for WeaponSimProfile {
    fn default() -> Self {
        Self {
            shield_pierce_pct: 0,
            building_damage_mult_pct: 100,
            shield_damage_mult_pct: 100,
            hull_damage_mult_pct: 100,
            area_min_radius_px_bits: 0,
            retarget_radius_px_bits: 0,
            retarget_lead_px_bits: 0,
            deflectable: true,
            deflection_cost: 1,
            hits_submerged: false,
            hits_submerged_only_when_submerged: false,
            requires_shooter_in_water: false,
            splash_hits_all_domains: false,
            homing_turn_rate: 2_048,
            salvo_count: 1,
            ramped_reload_ticks: None,
            min_range: Fixed::ZERO,
            effective_range: Fixed::from_int(12),
            energy_per_shot: Fixed::ZERO,
            is_lightning: false,
            is_flame: false,
            armour_ignore_amount: 0,
            area_damage_no_falloff: false,
            shield_defection_mult_pct: 100,
            splash_damage: None,
            submerged_target_only: false,
            requires_shooter_submerged: false,
            requires_shooter_surfaced: false,
            friendly_fire: false,
            default_warmup_ticks: 0,
            target_ground_spread_px: Fixed::ZERO,
            split_target_ground_spread_px: Fixed::ZERO,
            speed_spread: Fixed::ZERO,
            tracks_live_target: false,
            auto_retarget_on_dead: false,
            mount_turn_rate: None,
            salvo_stagger_ticks: [0; rw_types::registry::MAX_SALVO_DELAYS],
            salvo_stagger_len: 0,
            energy_per_salvo_shot: None,
            energy_per_shot_f32_bits: None,
            energy_per_salvo_shot_f32_bits: None,
            continuous_ramping_beam: false,
            instant_reuse_last: false,
            instant_reuse_last_change_aim: false,
            move_with_parent: false,
            sweep_offset_px_bits: 0,
            sweep_offset_from_target_radius_bits: 0,
            sweep_speed_bits: 0,
            flight_spec: None,
            area_hit_underwater_always: false,
            area_domain: rw_types::AreaDamageDomain::MatchHeight,
            reload_delay_ticks_f32_bits: None,
            origin: rw_types::WeaponOrigin::Turret,
            copy_aim_offset: None,
            spawn_on_expiry_weapon: None,
        }
    }
}

impl WeaponSimProfile {
    /// Relative release ticks of the explicitly staggered portion of this volley.
    #[must_use]
    pub fn salvo_stagger(&self) -> &[u16] {
        &self.salvo_stagger_ticks
            [..usize::from(self.salvo_stagger_len).min(self.salvo_stagger_ticks.len())]
    }

    /// Exact binary32 energy cost required to commit a mount firing cycle (`P1-14`).
    #[must_use]
    pub fn effective_trigger_energy_f32(&self) -> f32 {
        if let Some(bits) = self.energy_per_salvo_shot_f32_bits {
            return f32::from_bits(bits);
        }
        if let Some(fixed) = self.energy_per_salvo_shot {
            return fixed.to_f32();
        }
        if let Some(bits) = self.energy_per_shot_f32_bits {
            return f32::from_bits(bits);
        }
        self.energy_per_shot.to_f32()
    }

    /// Exact binary32 energy cost for releasing `emitter` within a salvo (`P1-14`).
    #[must_use]
    pub fn effective_emitter_energy_f32(&self, emitter: u8) -> f32 {
        if let Some(bits) = self.energy_per_salvo_shot_f32_bits {
            return f32::from_bits(bits);
        }
        if let Some(fixed) = self.energy_per_salvo_shot {
            return fixed.to_f32();
        }
        if emitter == 0 {
            if let Some(bits) = self.energy_per_shot_f32_bits {
                return f32::from_bits(bits);
            }
            self.energy_per_shot.to_f32()
        } else {
            0.0_f32
        }
    }

    /// Constant target sweep amplitude in pixels (`P1-15`).
    #[must_use]
    pub const fn sweep_offset_px(&self) -> f32 {
        f32::from_bits(self.sweep_offset_px_bits)
    }

    /// Target-radius sweep multiplier (`P1-15`).
    #[must_use]
    pub const fn sweep_offset_from_target_radius(&self) -> f32 {
        f32::from_bits(self.sweep_offset_from_target_radius_bits)
    }

    /// Sweep progression speed per tick (`P1-15`).
    #[must_use]
    pub const fn sweep_speed(&self) -> f32 {
        f32::from_bits(self.sweep_speed_bits)
    }
}

impl WeaponSimProfile {
    /// Resolve a weapon's combat parameters from the loaded traits.
    #[must_use]
    pub fn derive_from_proto(proto: &WeaponProto) -> Self {
        let mut profile = Self {
            deflectable: matches!(
                proto.kind,
                ProjectileKind::Ballistic | ProjectileKind::Homing
            ),
            ..Self::default()
        };
        match proto.traits.weapon_class {
            WeaponClass::Lightning => {
                profile.is_lightning = true;
                profile.deflectable = false;
                profile.building_damage_mult_pct = 50;
                profile.shield_defection_mult_pct = 10;
            }
            WeaponClass::Torpedo => {
                profile.hits_submerged = true;
                profile.deflectable = false;
            }
            WeaponClass::Standard | WeaponClass::Melee => {}
        }
        profile.with_traits(proto)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "maps independent traits to the fixed-point profile"
    )]
    pub(crate) fn with_traits(mut self, proto: &WeaponProto) -> Self {
        let tr = &proto.traits;
        self.effective_range = proto.range_tiles();
        self.min_range = proto.min_range_tiles();
        if let Some(v) = tr.requires_shooter_submerged {
            self.requires_shooter_submerged = v;
        }
        if let Some(v) = tr.requires_shooter_surfaced {
            self.requires_shooter_surfaced = v;
        }
        if let Some(v) = tr.warmup_ticks {
            self.default_warmup_ticks = v;
        }
        if let Some(v) = tr.target_ground_spread_px {
            self.target_ground_spread_px = fixed_decimal(v);
        }
        self.split_target_ground_spread_px =
            fixed_decimal(tr.split_target_ground_spread_px.unwrap_or_default());
        self.speed_spread = fixed_decimal(tr.speed_spread.unwrap_or_default());
        self.tracks_live_target = tr.tracks_live_target.unwrap_or(self.tracks_live_target);
        self.auto_retarget_on_dead = tr
            .auto_retarget_on_dead
            .unwrap_or(self.auto_retarget_on_dead);
        if let Some(v) = tr.mount_turn_rate_deg_per_sec {
            self.mount_turn_rate = Some(binary_angle(v, 21600.0));
        }
        if let Some(ticks) = &tr.salvo_stagger_ticks {
            let len = ticks.len().min(self.salvo_stagger_ticks.len());
            self.salvo_stagger_ticks[..len].copy_from_slice(&ticks[..len]);
            self.salvo_stagger_len = u8::try_from(len).unwrap_or(u8::MAX);
        }
        self.energy_per_salvo_shot = tr.energy_per_salvo_shot.map(fixed_decimal);
        self.energy_per_salvo_shot_f32_bits = tr.energy_per_salvo_shot.map(f32::to_bits);
        self.continuous_ramping_beam = tr.continuous_ramping_beam.unwrap_or(false);
        self.instant_reuse_last = tr.instant_reuse_last.unwrap_or(false);
        self.instant_reuse_last_change_aim = tr.instant_reuse_last_change_aim.unwrap_or(false);
        self.move_with_parent = tr.move_with_parent.unwrap_or(false);
        self.sweep_offset_px_bits = tr.sweep_offset_px.unwrap_or(0.0_f32).to_bits();
        self.sweep_offset_from_target_radius_bits = tr
            .sweep_offset_from_target_radius
            .unwrap_or(0.0_f32)
            .to_bits();
        self.sweep_speed_bits = tr.sweep_speed.unwrap_or(0.0_f32).to_bits();
        self.flight_spec = tr.flight.map(|f| ProjectileFlightSpec {
            initial_speed: f
                .initial_speed
                .map_or(proto.projectile_speed, fixed_decimal),
            target_speed: f.max_speed.map_or(proto.projectile_speed, fixed_decimal),
            accel_per_tick: fixed_decimal(f.acceleration.unwrap_or_default()),
            delaymove_height: fixed_decimal(f.delay_move_height_tiles.unwrap_or_default()),
            ballistic_height: fixed_decimal(f.ballistic_apex_tiles.unwrap_or_default()),
            life_ticks: f.life_ticks.unwrap_or(240),
            turn_rate_per_tick: f.turn_rate_deg_per_tick.map(|v| binary_angle(v, 360.0)),
            turn_rate_deg_bits: f.turn_rate_deg_per_tick.map(f32::to_bits),
            descent_radius: f.ballistic_descent_radius_tiles.map(fixed_decimal),
            launch_delay_ticks: f.launch_delay_ticks.unwrap_or_default(),
            muzzle_offset: fixed_decimal(f.muzzle_offset_tiles.unwrap_or_default()),
            vertical_speed_px: fixed_decimal(f.vertical_speed_px.unwrap_or_default()),
            gravity_px: fixed_decimal(f.gravity_px.unwrap_or_default()),
            fixed_arc_rate_px_bits: f.fixed_arc_rate_px.map(f32::to_bits),
            true_gravity_px_bits: f.true_gravity_px.unwrap_or(0.0_f32).to_bits(),
            turn_when_near_deg_bits: f.turn_when_near_deg.map(f32::to_bits),
            wobble_amplitude_px_bits: f.wobble_amplitude_px.unwrap_or(0.0_f32).to_bits(),
            wobble_period_ticks_bits: f.wobble_period_ticks.unwrap_or(0.0_f32).to_bits(),
            target_ground: f.target_ground.unwrap_or(false),
        });
        if let Some(v) = tr.salvo_count {
            self.salvo_count = v.max(1);
        }
        if let Some(v) = tr.shield_pierce_pct {
            self.shield_pierce_pct = v.min(100);
        }
        if let Some(v) = tr.building_damage_mult_pct {
            self.building_damage_mult_pct = v;
        }
        if let Some(v) = tr.shield_damage_mult_pct {
            self.shield_damage_mult_pct = v;
        }
        if let Some(v) = tr.deflectable {
            self.deflectable = v;
        }
        if let Some(v) = tr.deflection_cost {
            self.deflection_cost = v;
            if v == 0 && tr.deflectable.is_none() {
                self.deflectable = false;
            }
        }
        if let Some(v) = tr.hits_submerged {
            self.hits_submerged = v;
        }
        if let Some(v) = tr.hits_submerged_only_when_submerged {
            self.hits_submerged_only_when_submerged = v;
        }
        if let Some(v) = tr.requires_shooter_in_water {
            self.requires_shooter_in_water = v;
        }
        if let Some(v) = tr.splash_hits_all_domains {
            self.splash_hits_all_domains = v;
        }
        if let Some(v) = tr.homing_turn_rate {
            self.homing_turn_rate = v;
        }
        if let Some(v) = tr.ramped_reload_ticks {
            self.ramped_reload_ticks = Some(v.max(1));
        }
        if let Some(v) = tr.energy_per_shot {
            self.energy_per_shot = v;
        }
        if let Some(v) = tr.energy_per_shot_f32 {
            self.energy_per_shot_f32_bits = Some(v.to_bits());
        }
        if let Some(v) = tr.is_lightning {
            self.is_lightning = v;
        }
        if let Some(v) = tr.is_flame {
            self.is_flame = v;
        }
        if tr.armour_ignore_amount != 0 {
            self.armour_ignore_amount = tr.armour_ignore_amount;
        }
        if let Some(v) = tr.area_damage_no_falloff {
            self.area_damage_no_falloff = v;
        }
        if let Some(v) = tr.shield_defection_mult_pct {
            self.shield_defection_mult_pct = v;
        }
        if let Some(v) = tr.splash_damage {
            self.splash_damage = Some(v);
        }
        if let Some(v) = tr.submerged_target_only {
            self.submerged_target_only = v;
        }
        if let Some(v) = tr.friendly_fire {
            self.friendly_fire = v;
        }
        if let Some(v) = tr.area_hit_underwater_always {
            self.area_hit_underwater_always = v;
        }
        if let Some(v) = tr.area_domain {
            self.area_domain = v;
        } else if self.splash_hits_all_domains {
            self.area_domain = rw_types::AreaDamageDomain::Both;
        }
        if let Some(v) = tr.reload_delay_ticks_f32 {
            self.reload_delay_ticks_f32_bits = Some(v.to_bits());
        }
        if let Some(v) = tr.origin {
            self.origin = v;
        }
        if let Some(v) = tr.copy_aim_offset {
            self.copy_aim_offset = Some(v);
        }
        self
    }
}

/// Builds a canonical cyberpunk dystopian [`BakedRegistry`] aligned with `tests/parity/specs`.
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "declarative canonical unit and weapon roster definition"
)]
pub fn default_cyberpunk_registry() -> BakedRegistry {
    let mut interceptor = make_weapon(
        weapon_ids::INTERCEPTOR,
        WeaponClass::Standard,
        "anti_nuke_interceptor",
        ProjectileKind::AntiNuke,
        600,
        Fixed::from_int(3),
        Fixed::from_int(110),
        120,
        Fixed::from_ratio(39, 2),
        vec![MoveDomain::Air],
        WeaponVisualStyle::MissilePlume,
        CYBERPUNK_HUD.accent_cyan,
    );
    interceptor.traits.splash_damage = Some(100);
    let weapons = vec![
        make_weapon(
            weapon_ids::RAILGUN,
            WeaponClass::Standard,
            "railgun_mk1",
            ProjectileKind::Ballistic,
            45,
            Fixed::ZERO,
            Fixed::from_int(14),
            45,
            Fixed::from_int(28),
            vec![
                MoveDomain::Land,
                MoveDomain::Hover,
                MoveDomain::Amphibious,
                MoveDomain::Naval,
            ],
            WeaponVisualStyle::RailgunSlug,
            CYBERPUNK_HUD.accent_cyan,
        ),
        make_weapon(
            weapon_ids::PLASMA_COAX,
            WeaponClass::Standard,
            "plasma_coax",
            ProjectileKind::Ballistic,
            18,
            Fixed::ZERO,
            Fixed::from_int(11),
            20,
            Fixed::from_int(32),
            vec![
                MoveDomain::Land,
                MoveDomain::Hover,
                MoveDomain::Amphibious,
                MoveDomain::Air,
            ],
            WeaponVisualStyle::PlasmaBolt,
            CYBERPUNK_HUD.accent_magenta,
        ),
        make_weapon(
            weapon_ids::ARTILLERY_SHELL,
            WeaponClass::Standard,
            "artillery_shell",
            ProjectileKind::Ballistic,
            110,
            Fixed::from_ratio(7, 2),
            Fixed::from_int(24),
            120,
            Fixed::from_int(18),
            vec![
                MoveDomain::Land,
                MoveDomain::Hover,
                MoveDomain::Amphibious,
                MoveDomain::Naval,
            ],
            WeaponVisualStyle::PlasmaBolt,
            CYBERPUNK_HUD.accent_amber,
        ),
        make_weapon(
            weapon_ids::SAM_MISSILE,
            WeaponClass::Standard,
            "sam_missile",
            ProjectileKind::Homing,
            60,
            Fixed::ZERO,
            Fixed::from_int(20),
            40,
            Fixed::from_int(26),
            vec![MoveDomain::Air],
            WeaponVisualStyle::MissilePlume,
            CYBERPUNK_HUD.accent_amber,
        ),
        make_weapon(
            weapon_ids::ION_BEAM,
            WeaponClass::Standard,
            "ion_beam",
            ProjectileKind::Beam,
            30,
            Fixed::ZERO,
            Fixed::from_int(15),
            30,
            Fixed::ZERO,
            vec![
                MoveDomain::Land,
                MoveDomain::Hover,
                MoveDomain::Amphibious,
                MoveDomain::Air,
                MoveDomain::Naval,
            ],
            WeaponVisualStyle::LaserBeam,
            CYBERPUNK_HUD.accent_cyan,
        ),
        make_weapon(
            weapon_ids::LIGHTNING_ARC,
            WeaponClass::Lightning,
            "lightning_arc",
            ProjectileKind::InstantHit,
            55,
            Fixed::ZERO,
            Fixed::from_int(12),
            40,
            Fixed::ZERO,
            vec![
                MoveDomain::Land,
                MoveDomain::Hover,
                MoveDomain::Amphibious,
                MoveDomain::Air,
            ],
            WeaponVisualStyle::IonArc,
            CYBERPUNK_HUD.accent_cyan,
        ),
        make_weapon(
            weapon_ids::HITSCAN_RAIL,
            WeaponClass::Standard,
            "hitscan_rail",
            ProjectileKind::InstantHit,
            70,
            Fixed::ZERO,
            Fixed::from_int(18),
            60,
            Fixed::ZERO,
            vec![MoveDomain::Land, MoveDomain::Hover, MoveDomain::Amphibious],
            WeaponVisualStyle::RailgunSlug,
            CYBERPUNK_HUD.accent_magenta,
        ),
        make_weapon(
            weapon_ids::TORPEDO,
            WeaponClass::Torpedo,
            "torpedo_mk1",
            ProjectileKind::Homing,
            75,
            Fixed::ZERO,
            Fixed::from_int(16),
            60,
            Fixed::from_int(16),
            vec![MoveDomain::Naval, MoveDomain::Amphibious],
            WeaponVisualStyle::MissilePlume,
            CYBERPUNK_HUD.accent_acid,
        ),
        interceptor,
    ];

    let abilities = vec![AbilityProto {
        id: AbilityId(1),
        code_name: String::from("emp_overcharge"),
        effect: Some("emp_overcharge".into()),
        cooldown_ticks: 300,
        energy_cost: 0,
        range: Fixed::from_int(8),
        ..AbilityProto::default()
    }];

    let mut units = vec![
        make_unit(
            unit_ids::COMMAND_CENTER,
            "command_center",
            "Command Center",
            MoveDomain::Land,
            4_000,
            0,
            5_000,
            1_800,
            Fixed::ZERO,
            Fixed::from_ratio(3, 2),
            Fixed::from_int(18),
            vec![weapon_ids::PLASMA_COAX],
            vec![],
            ChassisSilhouette::HexBastion,
            StrategicIcon::Defense,
        ),
        make_unit(
            unit_ids::EXTRACTOR_T1,
            "extractor_t1",
            "Extractor Mk I",
            MoveDomain::Land,
            800,
            0,
            700,
            1_128,
            Fixed::ZERO,
            Fixed::ONE,
            Fixed::from_int(10),
            vec![],
            vec![],
            ChassisSilhouette::SpireTower,
            StrategicIcon::Resource,
        ),
        make_unit(
            unit_ids::EXTRACTOR_T2,
            "extractor_t2",
            "Extractor Mk II",
            MoveDomain::Land,
            1_000,
            0,
            1_400,
            1_662,
            Fixed::ZERO,
            Fixed::ONE,
            Fixed::from_int(10),
            vec![],
            vec![],
            ChassisSilhouette::SpireTower,
            StrategicIcon::Resource,
        ),
        make_unit(
            unit_ids::EXTRACTOR_T3,
            "extractor_t3",
            "Extractor Mk III",
            MoveDomain::Land,
            2_000,
            0,
            4_000,
            3_330,
            Fixed::ZERO,
            Fixed::ONE,
            Fixed::from_int(12),
            vec![],
            vec![],
            ChassisSilhouette::SpireTower,
            StrategicIcon::Resource,
        ),
        {
            let mut unit = make_unit(
                unit_ids::EXTRACTOR_REINFORCED,
                "extractor_reinforced",
                "Reinforced Extractor",
                MoveDomain::Land,
                4_700,
                800,
                3_000,
                1_428,
                Fixed::ZERO,
                Fixed::ONE,
                Fixed::from_int(12),
                vec![],
                vec![],
                ChassisSilhouette::HexBastion,
                StrategicIcon::Resource,
            );
            unit.traits.declared_price = Some(10_100);
            unit
        },
        make_unit(
            unit_ids::EXTRACTOR_OVERCLOCKED,
            "extractor_overclocked",
            "Overclocked Extractor",
            MoveDomain::Land,
            1_100,
            0,
            8_000,
            4_998,
            Fixed::ZERO,
            Fixed::ONE,
            Fixed::from_int(12),
            vec![],
            vec![],
            ChassisSilhouette::SpireTower,
            StrategicIcon::Resource,
        ),
        make_unit(
            unit_ids::FABRICATOR_T1,
            "fabricator_t1",
            "Fabricator Mk I",
            MoveDomain::Land,
            500,
            0,
            2_200,
            1_662,
            Fixed::ZERO,
            Fixed::ONE,
            Fixed::from_int(8),
            vec![],
            vec![],
            ChassisSilhouette::SpireTower,
            StrategicIcon::Resource,
        ),
        make_unit(
            unit_ids::FABRICATOR_T2,
            "fabricator_t2",
            "Fabricator Mk II",
            MoveDomain::Land,
            1_000,
            0,
            4_400,
            3_330,
            Fixed::ZERO,
            Fixed::ONE,
            Fixed::from_int(8),
            vec![],
            vec![],
            ChassisSilhouette::SpireTower,
            StrategicIcon::Resource,
        ),
        make_unit(
            unit_ids::FABRICATOR_T3,
            "fabricator_t3",
            "Fabricator Mk III",
            MoveDomain::Land,
            2_200,
            0,
            7_500,
            4_998,
            Fixed::ZERO,
            Fixed::ONE,
            Fixed::from_int(8),
            vec![],
            vec![],
            ChassisSilhouette::SpireTower,
            StrategicIcon::Resource,
        ),
        make_unit(
            unit_ids::BUILDER,
            "builder",
            "Nano-Builder",
            MoveDomain::Land,
            200,
            0,
            500,
            240,
            Fixed::from_int(5),
            Fixed::from_ratio(3, 5),
            Fixed::from_int(14),
            vec![],
            vec![],
            ChassisSilhouette::WheeledChassis,
            StrategicIcon::Builder,
        ),
        make_unit(
            unit_ids::COMBAT_ENGINEER,
            "combat_engineer",
            "Combat Engineer",
            MoveDomain::Land,
            450,
            100,
            1_200,
            420,
            Fixed::from_int(5),
            Fixed::from_ratio(7, 10),
            Fixed::from_int(15),
            vec![weapon_ids::PLASMA_COAX],
            vec![],
            ChassisSilhouette::WalkerMech,
            StrategicIcon::Builder,
        ),
        make_unit(
            unit_ids::LAND_FACTORY,
            "land_factory",
            "Cyber Foundry",
            MoveDomain::Land,
            1_400,
            0,
            700,
            600,
            Fixed::ZERO,
            Fixed::from_ratio(3, 2),
            Fixed::from_int(12),
            vec![],
            vec![],
            ChassisSilhouette::HexBastion,
            StrategicIcon::Factory,
        ),
        make_unit(
            unit_ids::AIR_FACTORY,
            "air_factory",
            "VTOL Hangar",
            MoveDomain::Land,
            1_200,
            0,
            1_000,
            720,
            Fixed::ZERO,
            Fixed::from_ratio(3, 2),
            Fixed::from_int(14),
            vec![],
            vec![],
            ChassisSilhouette::HexBastion,
            StrategicIcon::Factory,
        ),
        make_unit(
            unit_ids::NAVAL_FACTORY,
            "naval_factory",
            "Drydock Arcology",
            MoveDomain::Naval,
            1_400,
            0,
            900,
            660,
            Fixed::ZERO,
            Fixed::from_ratio(3, 2),
            Fixed::from_int(12),
            vec![],
            vec![],
            ChassisSilhouette::HexBastion,
            StrategicIcon::Factory,
        ),
        make_unit(
            unit_ids::TANK,
            "vanguard_tank",
            "Vanguard Rail-Tank",
            MoveDomain::Land,
            420,
            0,
            500,
            300,
            Fixed::from_int(5),
            Fixed::from_ratio(3, 4),
            Fixed::from_int(15),
            vec![weapon_ids::RAILGUN],
            vec![AbilityId(1)],
            ChassisSilhouette::TrackedHull,
            StrategicIcon::Tank,
        ),
        {
            let mut unit = make_unit(
                unit_ids::HEAVY_TANK,
                "heavy_tank",
                "Aegis Heavy Tank",
                MoveDomain::Land,
                850,
                250,
                1_200,
                540,
                Fixed::from_ratio(7, 2),
                Fixed::from_ratio(9, 10),
                Fixed::from_int(16),
                vec![weapon_ids::RAILGUN, weapon_ids::PLASMA_COAX],
                vec![],
                ChassisSilhouette::TrackedHull,
                StrategicIcon::Tank,
            );
            unit.traits.contact_mass = Some(7.0);
            unit
        },
        {
            let mut unit = make_unit(
                unit_ids::ARTILLERY,
                "artillery",
                "Siege Rail-Artillery",
                MoveDomain::Land,
                280,
                0,
                900,
                480,
                Fixed::from_int(3),
                Fixed::from_ratio(3, 4),
                Fixed::from_int(14),
                vec![weapon_ids::ARTILLERY_SHELL],
                vec![],
                ChassisSilhouette::TrackedHull,
                StrategicIcon::Artillery,
            );
            unit.traits.contact_mass = Some(14.0);
            unit
        },
        make_unit(
            unit_ids::AA_TURRET,
            "aa_turret",
            "Flak-SAM Bastion",
            MoveDomain::Land,
            700,
            0,
            600,
            360,
            Fixed::ZERO,
            Fixed::from_ratio(9, 10),
            Fixed::from_int(20),
            vec![weapon_ids::SAM_MISSILE],
            vec![],
            ChassisSilhouette::HexBastion,
            StrategicIcon::AntiAir,
        ),
        make_unit(
            unit_ids::LASER_DEFENSE,
            "laser_defense",
            "Aegis Laser Defense",
            MoveDomain::Land,
            900,
            200,
            1_200,
            480,
            Fixed::ZERO,
            Fixed::from_ratio(9, 10),
            Fixed::from_int(16),
            vec![],
            vec![],
            ChassisSilhouette::HexBastion,
            StrategicIcon::Defense,
        ),
        make_unit(
            unit_ids::RADAR_TOWER,
            "radar_tower",
            "Panopticon Radar",
            MoveDomain::Land,
            500,
            0,
            800,
            360,
            Fixed::ZERO,
            Fixed::from_ratio(4, 5),
            Fixed::from_int(18),
            vec![],
            vec![],
            ChassisSilhouette::SpireTower,
            StrategicIcon::Defense,
        ),
        make_unit(
            unit_ids::STEALTH_STRIKER,
            "stealth_striker",
            "Phantom Recon",
            MoveDomain::Land,
            240,
            60,
            800,
            360,
            Fixed::from_int(7),
            Fixed::from_ratio(3, 5),
            Fixed::from_int(18),
            vec![weapon_ids::HITSCAN_RAIL],
            vec![],
            ChassisSilhouette::WheeledChassis,
            StrategicIcon::Infantry,
        ),
        make_unit(
            unit_ids::HOVER_TANK,
            "hover_tank",
            "Mirage Hover-Tank",
            MoveDomain::Hover,
            360,
            80,
            650,
            330,
            Fixed::from_int(6),
            Fixed::from_ratio(3, 4),
            Fixed::from_int(15),
            vec![weapon_ids::PLASMA_COAX],
            vec![],
            ChassisSilhouette::HoverSkirt,
            StrategicIcon::Tank,
        ),
        make_unit(
            unit_ids::NAVAL_DESTROYER,
            "naval_destroyer",
            "Aegis Destroyer",
            MoveDomain::Naval,
            950,
            150,
            1_100,
            480,
            Fixed::from_int(5),
            Fixed::ONE,
            Fixed::from_int(18),
            vec![weapon_ids::RAILGUN, weapon_ids::SAM_MISSILE],
            vec![],
            ChassisSilhouette::NavalDestroyer,
            StrategicIcon::NavalSurface,
        ),
        make_unit(
            unit_ids::SUBMARINE,
            "submarine",
            "Abyssal Sub",
            MoveDomain::Naval,
            500,
            0,
            950,
            420,
            Fixed::from_int(5),
            Fixed::from_ratio(4, 5),
            Fixed::from_int(14),
            vec![weapon_ids::TORPEDO],
            vec![],
            ChassisSilhouette::Submersible,
            StrategicIcon::Submarine,
        ),
        make_unit(
            unit_ids::AMPHIBIOUS_MECH,
            "amphibious_mech",
            "Tidebreaker Walker",
            MoveDomain::Amphibious,
            600,
            100,
            900,
            420,
            Fixed::from_int(4),
            Fixed::from_ratio(4, 5),
            Fixed::from_int(15),
            vec![weapon_ids::ION_BEAM],
            vec![],
            ChassisSilhouette::WalkerMech,
            StrategicIcon::Tank,
        ),
        make_unit(
            unit_ids::GUNSHIP,
            "wraith_gunship",
            "Wraith VTOL",
            MoveDomain::Air,
            300,
            50,
            750,
            360,
            Fixed::from_int(8),
            Fixed::from_ratio(3, 4),
            Fixed::from_int(18),
            vec![weapon_ids::PLASMA_COAX],
            vec![],
            ChassisSilhouette::GunshipRotor,
            StrategicIcon::AirFighter,
        ),
        {
            let mut unit = make_unit(
                unit_ids::DROPSHIP,
                "dropship",
                "Valkyrie Dropship",
                MoveDomain::Air,
                550,
                100,
                800,
                420,
                Fixed::from_int(7),
                Fixed::ONE,
                Fixed::from_int(16),
                vec![],
                vec![],
                ChassisSilhouette::GunshipRotor,
                StrategicIcon::AirBomber,
            );
            unit.traits.contact_mass = Some(16.0);
            unit
        },
        make_unit(
            unit_ids::NUKE_SILO,
            "nuke_silo",
            "Strategic Nuke Silo",
            MoveDomain::Land,
            2_000,
            0,
            12_000,
            2_400,
            Fixed::ZERO,
            Fixed::from_ratio(3, 2),
            Fixed::from_int(12),
            vec![],
            vec![],
            ChassisSilhouette::OrbitalSilo,
            StrategicIcon::Nuclear,
        ),
        make_unit(
            unit_ids::ANTI_NUKE,
            "anti_nuke",
            "Aegis Anti-Nuke",
            MoveDomain::Land,
            1_600,
            0,
            5_000,
            1_500,
            Fixed::ZERO,
            Fixed::from_ratio(5, 4),
            Fixed::from_int(14),
            vec![],
            vec![],
            ChassisSilhouette::OrbitalSilo,
            StrategicIcon::Defense,
        ),
        make_unit(
            unit_ids::LIGHTNING_MECH,
            "lightning_mech",
            "Tesla Arc-Walker",
            MoveDomain::Land,
            520,
            120,
            1_050,
            420,
            Fixed::from_int(4),
            Fixed::from_ratio(4, 5),
            Fixed::from_int(14),
            vec![weapon_ids::LIGHTNING_ARC],
            vec![],
            ChassisSilhouette::WalkerMech,
            StrategicIcon::Tank,
        ),
        make_unit(
            unit_ids::REPAIR_BAY,
            "repair_bay",
            "Nano-Repair Bay",
            MoveDomain::Land,
            700,
            0,
            1_500,
            480,
            Fixed::ZERO,
            Fixed::ONE,
            Fixed::from_int(12),
            vec![],
            vec![],
            ChassisSilhouette::HexBastion,
            StrategicIcon::Defense,
        ),
    ];

    // Populate explicit traits and build/production rosters for every built-in unit
    // in the synthetic fallback registry so profile derivation never infers from names.
    let default_structures = vec![
        unit_ids::COMMAND_CENTER,
        unit_ids::EXTRACTOR_T1,
        unit_ids::FABRICATOR_T1,
        unit_ids::LAND_FACTORY,
        unit_ids::AIR_FACTORY,
        unit_ids::NAVAL_FACTORY,
        unit_ids::AA_TURRET,
        unit_ids::LASER_DEFENSE,
        unit_ids::RADAR_TOWER,
        unit_ids::NUKE_SILO,
        unit_ids::ANTI_NUKE,
        unit_ids::REPAIR_BAY,
    ];
    let default_land_units = vec![
        unit_ids::BUILDER,
        unit_ids::COMBAT_ENGINEER,
        unit_ids::TANK,
        unit_ids::HEAVY_TANK,
        unit_ids::ARTILLERY,
        unit_ids::STEALTH_STRIKER,
        unit_ids::HOVER_TANK,
        unit_ids::AMPHIBIOUS_MECH,
        unit_ids::LIGHTNING_MECH,
    ];
    let default_air_units = vec![unit_ids::GUNSHIP, unit_ids::DROPSHIP];
    let default_naval_units = vec![
        unit_ids::NAVAL_DESTROYER,
        unit_ids::SUBMARINE,
        unit_ids::AMPHIBIOUS_MECH,
    ];
    for u in &mut units {
        let tr = &mut u.traits;
        match u.id {
            unit_ids::COMMAND_CENTER => {
                tr.role = Some(String::from("command_center"));
                tr.income_per_sec = Some(18);
                tr.detects_stealth_range = Some(Fixed::from_int(12));
                tr.max_damage_per_hit = Some(2_500);
                tr.can_produce = vec![unit_ids::BUILDER, unit_ids::COMBAT_ENGINEER];
                tr.turrets = vec![rw_types::TurretProto {
                    name: String::from("main"),
                    barrel_length: Fixed::from_ratio(1, 5),
                    turn_rate_per_tick: 32_768,
                    weapon_index: 0,
                    ..Default::default()
                }];
            }
            unit_ids::EXTRACTOR_T1 => {
                tr.role = Some(String::from("extractor"));
                tr.is_structure = Some(true);
                tr.requires_resource_node = Some(true);
                tr.income_per_sec = Some(8);
                tr.tech_tier = Some(1);
                tr.upgrade_to = vec![unit_ids::EXTRACTOR_T2];
            }
            unit_ids::EXTRACTOR_T2 => {
                tr.role = Some(String::from("extractor"));
                tr.is_structure = Some(true);
                tr.requires_resource_node = Some(true);
                tr.income_per_sec = Some(12);
                tr.cumulative_cost = Some(2_100);
                tr.direct_build_time_seconds = Some(2_000.0 / 60.0);
                tr.tech_tier = Some(2);
                tr.upgrade_to = vec![unit_ids::EXTRACTOR_T3];
            }
            unit_ids::EXTRACTOR_T3 => {
                tr.role = Some(String::from("extractor"));
                tr.is_structure = Some(true);
                tr.requires_resource_node = Some(true);
                tr.income_per_sec = Some(20);
                tr.cumulative_cost = Some(6_100);
                tr.direct_build_time_seconds = Some(4_000.0 / 60.0);
                tr.tech_tier = Some(3);
                tr.upgrade_to = vec![
                    unit_ids::EXTRACTOR_REINFORCED,
                    unit_ids::EXTRACTOR_OVERCLOCKED,
                ];
            }
            unit_ids::EXTRACTOR_REINFORCED => {
                tr.role = Some(String::from("extractor"));
                tr.extractor_branch = Some(String::from("reinforced"));
                tr.is_structure = Some(true);
                tr.requires_resource_node = Some(true);
                tr.income_per_sec = Some(20);
                tr.cumulative_cost = Some(9_100);
                tr.direct_build_time_seconds = Some(4_000.0 / 60.0);
                tr.tech_tier = Some(3);
                tr.self_repair_per_sec = Some(Fixed::from_int(6));
                tr.shield_regen_per_sec = Some(Fixed::from_int(9));
                tr.revert_to = Some(unit_ids::EXTRACTOR_T3);
                tr.revert_refund_pct = Some(67);
                tr.revert_refund = Some(2_000);
                tr.revert_ticks = Some(333);
            }
            unit_ids::EXTRACTOR_OVERCLOCKED => {
                tr.role = Some(String::from("extractor"));
                tr.extractor_branch = Some(String::from("overclocked"));
                tr.is_structure = Some(true);
                tr.requires_resource_node = Some(true);
                tr.income_per_sec = Some(30);
                tr.cumulative_cost = Some(14_100);
                tr.direct_build_time_seconds = Some(4_000.0 / 60.0);
                tr.tech_tier = Some(3);
                tr.revert_to = Some(unit_ids::EXTRACTOR_T3);
                tr.revert_refund_pct = Some(50);
                tr.revert_refund = Some(4_000);
                tr.revert_ticks = Some(3_000);
            }
            unit_ids::FABRICATOR_T1 => {
                tr.role = Some(String::from("fabricator"));
                tr.is_structure = Some(true);
                tr.income_per_sec = Some(2);
                tr.tech_tier = Some(1);
                tr.death_explosion_damage = Some(350);
                tr.death_explosion_radius = Some(Fixed::from_ratio(9, 2));
                tr.death_explosion_friendly_fire = Some(true);
                tr.upgrade_to = vec![unit_ids::FABRICATOR_T2];
            }
            unit_ids::FABRICATOR_T2 => {
                tr.role = Some(String::from("fabricator"));
                tr.is_structure = Some(true);
                tr.income_per_sec = Some(7);
                tr.cumulative_cost = Some(6_600);
                tr.direct_build_time_seconds = Some(5_000.0 / 60.0);
                tr.tech_tier = Some(2);
                tr.death_explosion_damage = Some(450);
                tr.death_explosion_radius = Some(Fixed::from_ratio(9, 2));
                tr.death_explosion_friendly_fire = Some(true);
                tr.upgrade_to = vec![unit_ids::FABRICATOR_T3];
            }
            unit_ids::FABRICATOR_T3 => {
                tr.role = Some(String::from("fabricator"));
                tr.is_structure = Some(true);
                tr.income_per_sec = Some(14);
                tr.cumulative_cost = Some(14_100);
                tr.direct_build_time_seconds = Some(6_667.0 / 60.0);
                tr.tech_tier = Some(3);
                tr.death_explosion_damage = Some(850);
                tr.death_explosion_radius = Some(Fixed::from_ratio(9, 2));
                tr.death_explosion_friendly_fire = Some(true);
            }
            unit_ids::BUILDER => {
                tr.role = Some(String::from("builder"));
                tr.build_power = Some(1);
                tr.build_range = Some(Fixed::from_ratio(17, 4));
                tr.can_reclaim = Some(true);
                tr.can_build_nuke = Some(true);
                tr.repair_per_sec = Some(Fixed::from_int(12));
                tr.nano_warmup_ticks = Some(30);
                tr.nano_requires_body_alignment = Some(true);
                tr.water_move_speed = Some(Fixed::from_ratio(3, 5));
                tr.water_turn_rate_per_tick = Some(309);
                tr.steering_model = Some(rw_types::SteeringModel::Boarding);
                tr.move_acceleration = Some(0.04);
                tr.move_deceleration = Some(0.10);
                tr.can_build.clone_from(&default_structures);
            }
            unit_ids::COMBAT_ENGINEER => {
                tr.role = Some(String::from("builder"));
                tr.tech_tier = Some(2);
                tr.transport_slot_cost = Some(2);
                tr.income_per_sec = Some(1);
                tr.build_power = Some(2);
                tr.build_range = Some(Fixed::from_ratio(19, 4));
                tr.can_reclaim = Some(true);
                tr.can_build_nuke = Some(true);
                tr.repair_per_sec = Some(Fixed::from_int(12));
                tr.nano_warmup_ticks = Some(30);
                tr.nano_requires_body_alignment = Some(true);
                tr.self_repair_per_sec = Some(Fixed::from_int(6));
                tr.detects_stealth_range = Some(Fixed::from_int(14));
                tr.can_build.clone_from(&default_structures);
                tr.can_produce = vec![unit_ids::HEAVY_TANK, unit_ids::BUILDER];
                tr.can_force_nano_build = Some(true);
                tr.move_acceleration = Some(0.03);
                tr.move_deceleration = Some(0.08);
                tr.turrets = vec![rw_types::TurretProto {
                    name: String::from("main"),
                    offset_x: Fixed::from_ratio(1, 4),
                    offset_y: Fixed::ZERO,
                    barrel_length: Fixed::from_ratio(4, 25),
                    turn_rate_per_tick: 640,
                    weapon_index: 0,
                    ..Default::default()
                }];
            }
            unit_ids::LAND_FACTORY => {
                tr.role = Some(String::from("factory"));
                tr.is_structure = Some(true);
                tr.can_produce.clone_from(&default_land_units);
            }
            unit_ids::AIR_FACTORY => {
                tr.role = Some(String::from("factory"));
                tr.is_structure = Some(true);
                tr.can_produce.clone_from(&default_air_units);
            }
            unit_ids::NAVAL_FACTORY => {
                tr.role = Some(String::from("factory"));
                tr.is_structure = Some(true);
                tr.can_produce.clone_from(&default_naval_units);
            }
            unit_ids::TANK | unit_ids::HOVER_TANK => {
                tr.role = Some(String::from("combat"));
            }
            unit_ids::HEAVY_TANK => {
                tr.role = Some(String::from("combat"));
                tr.tech_tier = Some(2);
                tr.transport_slot_cost = Some(1);
                tr.shield_regen_per_sec = Some(Fixed::from_int(15));
                tr.steering_model = Some(rw_types::SteeringModel::HeavyTracked);
                tr.move_acceleration = Some(0.05);
                tr.move_deceleration = Some(0.10);
                tr.turrets = vec![
                    rw_types::TurretProto {
                        name: String::from("main"),
                        barrel_length: Fixed::from_ratio(1, 5),
                        turn_rate_per_tick: 546,
                        weapon_index: 0,
                        ..Default::default()
                    },
                    rw_types::TurretProto {
                        name: String::from("coax"),
                        barrel_length: Fixed::from_ratio(3, 25),
                        turn_rate_per_tick: 546,
                        weapon_index: 1,
                        ..Default::default()
                    },
                ];
            }
            unit_ids::ARTILLERY => {
                tr.role = Some(String::from("combat"));
                tr.is_fixed_firing = Some(true);
                tr.move_acceleration = Some(0.05);
                tr.move_deceleration = Some(0.12);
                tr.turrets = vec![rw_types::TurretProto {
                    name: String::from("main"),
                    barrel_length: Fixed::from_ratio(1, 5),
                    turn_rate_per_tick: 1_024,
                    weapon_index: 0,
                    arc_degrees: Some(45),
                    ..Default::default()
                }];
            }
            unit_ids::AA_TURRET => {
                tr.role = Some(String::from("turret"));
            }
            unit_ids::LASER_DEFENSE => {
                tr.role = Some(String::from("laser_defense"));
                tr.is_structure = Some(true);
                tr.laser_defense = Some(rw_types::LaserDefenseProto {
                    radius: Fixed::from_int(8),
                    max_energy: 1,
                    energy_per_shot: 1,
                    recharge_per_sec: Fixed::ZERO,
                    needs_full_recharge: true,
                    max_energy_micros: Some(1_000_000),
                    energy_per_shot_micros: Some(110_000),
                    recharge_per_tick_micros: Some(400),
                    ..Default::default()
                });
                tr.laser_defense_cooldown_ticks = Some(1);
                tr.laser_defense_recharge_ticks = Some(250);
            }
            unit_ids::RADAR_TOWER => {
                tr.role = Some(String::from("radar"));
                tr.is_structure = Some(true);
                tr.radar_range = Some(Fixed::from_int(36));
                tr.detects_stealth_range = Some(Fixed::from_int(22));
                tr.sight_range_while_not_built = Some(Fixed::from_int(15));
            }
            unit_ids::STEALTH_STRIKER => {
                tr.role = Some(String::from("combat"));
                tr.is_stealth = Some(true);
            }
            unit_ids::NAVAL_DESTROYER => {
                tr.role = Some(String::from("combat"));
                tr.turret_multi_targeting = Some(true);
                tr.lateral_drag_q8 = Some(100);
                tr.move_acceleration = Some(8.0 / 600.0);
                tr.move_deceleration = Some(12.0 / 600.0);
                tr.turrets = vec![
                    rw_types::TurretProto {
                        name: String::from("fore"),
                        offset_x: Fixed::from_ratio(1, 3),
                        barrel_length: Fixed::from_ratio(1, 4),
                        turn_rate_per_tick: 512,
                        weapon_index: 0,
                        ..Default::default()
                    },
                    rw_types::TurretProto {
                        name: String::from("aft"),
                        offset_x: Fixed::from_ratio(-1, 3),
                        barrel_length: Fixed::from_ratio(3, 20),
                        turn_rate_per_tick: 896,
                        weapon_index: 1,
                        ..Default::default()
                    },
                ];
            }
            unit_ids::SUBMARINE => {
                tr.role = Some(String::from("combat"));
                tr.can_submerge = Some(true);
            }
            unit_ids::AMPHIBIOUS_MECH | unit_ids::LIGHTNING_MECH => {
                tr.role = Some(String::from("combat"));
                tr.move_acceleration = Some(25.0 / 600.0);
                tr.move_deceleration = Some(32.0 / 600.0);
            }
            unit_ids::GUNSHIP => {
                tr.role = Some(String::from("combat"));
                tr.requires_liftoff_before_move = Some(true);
                tr.target_height = Some(4.5);
            }
            unit_ids::DROPSHIP => {
                tr.role = Some(String::from("transport"));
                tr.tech_tier = Some(2);
                tr.transport_capacity = Some(4);
                tr.transport_slot_cost = Some(1);
                tr.starts_landed_over_land = Some(true);
                tr.requires_liftoff_before_move = Some(true);
                tr.has_rotor = Some(true);
                tr.target_height = Some(1.75);
                tr.move_acceleration = Some(0.03);
                tr.move_deceleration = Some(0.05);
            }
            unit_ids::NUKE_SILO => {
                tr.role = Some(String::from("nuke_silo"));
                tr.is_structure = Some(true);
                tr.tech_tier = Some(3);
                tr.nuke_spec = Some(rw_types::NukeSpecProto {
                    build_cost: 11_000,
                    build_ticks: 3_334,
                    max_stored: 4,
                    core_damage: 5_400,
                    splash_damage: 0,
                    splash_radius: Fixed::from_ratio(25, 2),
                    launch_speed: Fixed::from_ratio(3, 10),
                    acceleration: Some(Fixed::from_ratio(3, 50)),
                    max_speed: Some(Fixed::from_ratio(81, 10)),
                    move_height: Some(Fixed::from_int(4)),
                    apex: Some(Fixed::from_ratio(11, 2)),
                    min_range: Some(Fixed::from_int(13)),
                });
            }
            unit_ids::ANTI_NUKE => {
                tr.role = Some(String::from("anti_nuke"));
                tr.is_structure = Some(true);
                tr.tech_tier = Some(3);
                tr.anti_nuke_spec = Some(rw_types::AntiNukeSpecProto {
                    build_cost: 4_000,
                    build_ticks: 1_429,
                    max_stored: 12,
                    intercept_radius: Fixed::from_int(110),
                    interceptor_speed: Fixed::from_ratio(39, 2),
                    launch_speed: Some(Fixed::from_ratio(3, 5)),
                    acceleration: Some(Fixed::from_ratio(3, 20)),
                    move_height: Some(Fixed::from_int(4)),
                    apex: Some(Fixed::from_ratio(11, 2)),
                    min_height: Some(Fixed::from_ratio(5, 2)),
                    target_intercept_radius: Some(Fixed::from_int(50)),
                });
            }
            unit_ids::REPAIR_BAY => {
                tr.role = Some(String::from("repair_bay"));
                tr.is_structure = Some(true);
                tr.build_power = Some(2);
                tr.build_range = Some(Fixed::from_ratio(23, 2));
                tr.repair_per_sec = Some(Fixed::from_int(12));
            }
            _ => {}
        }
    }

    BakedRegistry::bake(Vec::new(), units, weapons, abilities).unwrap_or_else(|_| BakedRegistry {
        schema_version: rw_types::REGISTRY_SCHEMA_VERSION,
        sim_tick_hz: rw_types::SIM_TICK_HZ,
        mods: Vec::new(),
        units: Vec::new(),
        weapons: Vec::new(),
        abilities: Vec::new(),
        content_hash: [0; 32],
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "declarative prototype constructor helper"
)]
fn make_weapon(
    id: WeaponId,
    weapon_class: WeaponClass,
    code_name: &str,
    kind: ProjectileKind,
    damage: i32,
    splash_radius: Fixed,
    range: Fixed,
    reload_ticks: u32,
    projectile_speed: Fixed,
    can_target_domains: Vec<MoveDomain>,
    style: WeaponVisualStyle,
    neon_glow: Rgba8,
) -> WeaponProto {
    WeaponProto {
        id,
        code_name: String::from(code_name),
        kind,
        damage,
        splash_radius,
        range,
        reload_ticks,
        projectile_speed,
        can_target_domains,
        visual: WeaponVisualProto {
            style,
            neon_glow,
            core_color: Rgba8::from_rgb(0xFF, 0xFF, 0xFF),
            muzzle_flash: neon_glow,
            impact_ring: CYBERPUNK_HUD.accent_magenta,
            trail_width: Fixed::from_ratio(1, 4),
            emissive_intensity: Fixed::TWO,
            sfx: None,
        },
        traits: rw_types::WeaponTraitsProto {
            weapon_class,
            ..Default::default()
        },
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "declarative prototype constructor helper"
)]
fn make_unit(
    id: UnitTypeId,
    code_name: &str,
    display_name: &str,
    move_domain: MoveDomain,
    max_hp: i32,
    max_shield: i32,
    cost_credits: i32,
    build_time_ticks: u32,
    move_speed: Fixed,
    radius: Fixed,
    sight_range: Fixed,
    weapons: Vec<WeaponId>,
    abilities: Vec<AbilityId>,
    silhouette: ChassisSilhouette,
    strategic_icon: StrategicIcon,
) -> UnitProto {
    UnitProto {
        id,
        code_name: String::from(code_name),
        display_name: String::from(display_name),
        move_domain,
        max_hp,
        max_shield,
        cost_credits,
        build_time_ticks,
        move_speed,
        turn_rate_per_tick: 1_024,
        radius,
        sight_range,
        weapons,
        abilities,
        visual: UnitVisualProto {
            silhouette,
            primary_gunmetal: Rgba8::from_rgb(0x1E, 0x24, 0x30),
            secondary_plate: Rgba8::from_rgb(0x2F, 0x38, 0x4A),
            neon_accent: CYBERPUNK_HUD.accent_cyan,
            emissive_intensity: Fixed::ONE,
            trail_style: if move_speed == Fixed::ZERO {
                TrailStyle::None
            } else if move_domain == MoveDomain::Air {
                TrailStyle::ContrailCyan
            } else if move_domain == MoveDomain::Hover {
                TrailStyle::HoverPulse
            } else {
                TrailStyle::SlagSpark
            },
            strategic_icon,
            scale: Fixed::ONE,
            sprite: None,
        },
        traits: rw_types::UnitTraitsProto {
            footprint_tiles: match code_name {
                "command_center" | "land_factory" | "air_factory" | "repair_bay" | "nuke_silo"
                | "anti_nuke" | "radar_tower" | "fabricator_t1" | "fabricator_t2"
                | "fabricator_t3" => Some([3, 3]),
                "naval_factory" => Some([3, 4]),
                "aa_turret" | "laser_defense" => Some([2, 2]),
                _ => None,
            },
            footprint_anchor: match code_name {
                "aa_turret" | "laser_defense" => Some([0, 0]),
                "naval_factory" => Some([1, 1]),
                _ => None,
            },
            origin_half_tiles: match code_name {
                "aa_turret" | "laser_defense" => Some([2, 2]),
                "naval_factory" => Some([1, 1]),
                _ => None,
            },
            construction_padding: match code_name {
                "command_center" | "air_factory" => Some([0, 0, 0, 1]),
                "land_factory" => Some([0, 0, 0, 2]),
                "naval_factory" => Some([1, 0, 1, 2]),
                "nuke_silo" => Some([1, 0, 1, 1]),
                _ => None,
            },
            ..Default::default()
        },
    }
}
