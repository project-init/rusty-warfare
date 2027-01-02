//! Immutable render & inspection snapshot exported by [`crate::SimWorld::snapshot`].
//!
//! Consumed by `rw-render` for `60 Hz -> 144 Hz+` smooth visual interpolation,
//! `rw-ai` for tactical state perception, and `rw-headless` for MCP inspection.

use rw_types::{
    AngleFx, BiomeKind, Fixed, FogMode, MoveDomain, OrderId, PlayerId, ProjectileId,
    ProjectileKind, Rgba8, SimChecksums, Stance, TeamId, Tick, TilePos, UnitId, UnitTypeId, Vec2Fx,
    WeaponId, WeaponVisualStyle,
};

use crate::arena::WreckId;
use crate::commands::AiDirective;
use crate::fog::RememberedStructure;
pub use crate::map::{MapProp, MapPropKind};
use crate::unit::ModularSlotState;

/// Immutable tree state for rendering and inspection.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct TreeSnapshot {
    /// Stable index in map and spawn order.
    pub id: u32,
    /// World-space trunk position.
    pub pos: Vec2Fx,
    /// Remaining health, including any overkill.
    pub hp: i32,
    /// Initial health.
    pub max_hp: i32,
    /// Whether the trunk has stopped obstructing movement.
    pub felled: bool,
    /// Fall direction in degrees measured from positive X.
    pub fall_angle_deg: i16,
    /// Authored family.
    pub tree_type: u8,
    /// Optional authored variant.
    pub sub_type: Option<u8>,
}

/// Canonical [`UnitSnapshot::work_beam_kind`] enum-like constants for nano-lathe rendering.
pub mod work_beam_kind {
    /// No active nano-lathe work beam.
    pub const NONE: u8 = 0;
    /// Active construction / upgrade assist beam (cyan).
    pub const BUILD: u8 = 1;
    /// Active ally repair / heal beam (emerald).
    pub const REPAIR: u8 = 2;
    /// Active wreck / structure reclaim beam (amber).
    pub const RECLAIM: u8 = 3;
}

/// Visual scale/severity tier for [`VisualEffectKind::Explosion`].
#[derive(Copy, Clone, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum ExplosionTier {
    /// Light cannon / bullet / small unit detonation.
    Small,
    /// Medium shell splash / standard vehicle explosion.
    Medium,
    /// Heavy artillery / battleship / turret destruction.
    Large,
    /// Experimental titan / super-unit destruction.
    Experimental,
    /// Multi-stage strategic thermonuclear blast.
    Nuke,
    /// Mid-air Anti-Nuke EMP interception burst.
    AntiNukeIntercept,
    /// Point-defense Laser Defense projectile fizzle ring.
    LaserDeflect,
}

/// Command feedback ring kind for [`VisualEffectKind::OrderRipple`].
#[derive(Copy, Clone, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum OrderRippleKind {
    /// Standard move destination ping.
    Move,
    /// Attack-move or explicit attack target ping.
    Attack,
    /// Tactical smart-flank / avoid-threat route ping.
    SmartFlank,
}

/// Deterministic short-lived visual effect payload exported in [`WorldRenderSnapshot::active_effects`].
#[derive(Clone, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum VisualEffectKind {
    /// Per-weapon muzzle star/cone flash at barrel tip.
    MuzzleFlash {
        /// Muzzle world position.
        pos: Vec2Fx,
        /// Firing world angle.
        angle: AngleFx,
        /// Weapon visual archetype (cannon, railgun, plasma, missile, flak, etc.).
        style: WeaponVisualStyle,
    },
    /// Jagged electric Tesla / Lightning bolt arc.
    LightningArc {
        /// Arc origin world position.
        from: Vec2Fx,
        /// Arc impact world position.
        to: Vec2Fx,
        /// Deterministic per-strike jitter seed.
        seed: u32,
    },
    /// Expanding multi-puff flamethrower fire stream.
    FlameStream {
        /// Nozzle origin world position.
        from: Vec2Fx,
        /// Stream target world position.
        to: Vec2Fx,
    },
    /// Continuous or instant energy beam / point-defense intercept flash.
    BeamFlash {
        /// Beam origin world position.
        from: Vec2Fx,
        /// Beam impact world position.
        to: Vec2Fx,
        /// Primary outer neon beam color.
        color: Rgba8,
        /// Visual beam width in world units.
        width: Fixed,
    },
    /// Multi-stage explosion, nuke shockwave, anti-nuke burst, or laser deflect ring.
    Explosion {
        /// Detonation center world position.
        pos: Vec2Fx,
        /// Visual blast radius in world units.
        radius: Fixed,
        /// Explosion visual tier.
        tier: ExplosionTier,
    },
    /// Naval/hover/amphibious foam wake or submarine dive/surface ripple.
    WaterWake {
        /// Wake or ripple world position.
        pos: Vec2Fx,
        /// Movement heading angle.
        angle: AngleFx,
        /// `true` for expanding circular dive/submerge ripple, `false` for V-wake.
        is_dive: bool,
    },
    /// Ground/target click confirmation ripple.
    OrderRipple {
        /// Issuing team (visible only to the issuing team/allies, never suppressed by fog).
        team: TeamId,
        /// Target world position.
        pos: Vec2Fx,
        /// Order ring visual style.
        kind: OrderRippleKind,
    },
}

/// Active multi-frame visual effect tracked deterministically by [`crate::SimWorld`].
#[derive(Clone, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct VisualEffectSnapshot {
    /// Effect payload and geometry.
    pub kind: VisualEffectKind,
    /// Elapsed ticks since effect creation (`0` on creation tick).
    pub age_ticks: u16,
    /// Total lifetime in `60 Hz` ticks (`>= 1`).
    pub max_ticks: u16,
    /// Owning team of the actor that emitted this visual effect (if applicable).
    pub actor_team: Option<TeamId>,
    /// `true` if the emitting actor was stealth-cloaked (`is_stealth`), requiring active
    /// `stealth_detect` coverage before enemies may observe this effect.
    pub actor_stealth: bool,
    /// Optional body world position of the emitting actor at emission time (`V05`),
    /// used for cloaked-actor detection independent of muzzle overhang.
    pub actor_pos: Option<Vec2Fx>,
}

/// Snapshot of a single mounted turret on a unit.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TurretSnapshot {
    /// Weapon mounted on this turret.
    pub weapon_id: WeaponId,
    /// World-space turret pivot position.
    pub world_pos: Vec2Fx,
    /// World-space turret facing angle.
    pub world_angle: AngleFx,
    /// Current recoil barrel displacement.
    pub recoil_offset: Fixed,
}

/// Snapshot of a single visible/live unit for interpolation and AI/MCP inspection.
#[expect(
    clippy::struct_excessive_bools,
    reason = "unit snapshot exposes independent boolean animation and gameplay states"
)]
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct UnitSnapshot {
    /// Creation order independent of recycled handles.
    pub creation_seq: u64,
    /// Remaining updates of the laser defense firing visual.
    pub laser_active_ticks: u8,
    /// Generational unit handle.
    pub id: UnitId,
    /// Prototype ID.
    pub unit_type: UnitTypeId,
    /// Owning team.
    pub team: TeamId,
    /// Owning player slot (used in allied/2v2 matches to scope per-player unit control).
    pub owner: PlayerId,
    /// Current tick world position.
    pub pos: Vec2Fx,
    /// Previous tick world position (for interpolation).
    pub prev_pos: Vec2Fx,
    /// Current velocity vector.
    pub vel: Vec2Fx,
    /// Hull facing angle.
    pub heading: AngleFx,
    /// Display altitude above ground, including the optional visual height scale.
    pub altitude: Fixed,
    /// Current hull HP.
    pub hp: i32,
    /// Maximum hull HP.
    pub max_hp: i32,
    /// Current shield HP.
    pub shield: i32,
    /// Maximum shield HP.
    pub max_shield: i32,
    /// Construction completion percentage (`0..=100`).
    pub build_progress_pct: u8,
    /// `true` if immobile structure.
    pub is_structure: bool,
    /// `true` if stealth-cloaked.
    pub is_stealth: bool,
    /// `true` if submerged.
    pub is_submerged: bool,
    /// `true` if rooted in deployed siege mode (`Mobile Turret`, `Support Hovertank`).
    pub is_deployed: bool,
    /// `true` while afterburner boost is active (`AA Beam Gunship`).
    pub afterburner_active: bool,
    /// `true` if currently moving.
    pub is_moving: bool,
    /// Locomotion domain.
    pub move_domain: MoveDomain,
    /// Engagement stance.
    pub stance: Stance,
    /// Currently active order ID (for smart-pathing ghost route display).
    pub active_order_id: Option<OrderId>,
    /// `true` if this unit has any non-`Idle` active order or non-empty Shift order queue.
    pub has_active_order: bool,
    /// Mounted turret transforms.
    pub turrets: Vec<TurretSnapshot>,
    /// Per-turret barrel recoil kickback percentage (`0..=100`, up to 6 turrets incl. Modular Spider).
    pub turret_recoil_pct: [u8; 6],
    /// Deterministic gait/stride/wake phase in degrees (`0..360`).
    pub walk_phase_deg: u16,
    /// Continuous spinning rotor phase in degrees (`0..360`) for rotary air units.
    pub rotor_angle_deg: u16,
    /// Decaying energy shield hit flash intensity (`0..=100`).
    pub shield_hit_flash_pct: u8,
    /// World-space angle toward the incoming shield hit for directional ripples.
    pub shield_hit_angle: AngleFx,
    /// Active nano-lathe work beam world target (for builders, engineers, repair bays, carriers).
    pub work_beam_target: Option<Vec2Fx>,
    /// Active work beam kind (`0=none, 1=build, 2=repair, 3=reclaim`; see [`work_beam_kind`]).
    pub work_beam_kind: u8,
    /// Strategic warhead / anti-nuke charge or readiness percentage (`0..=100`).
    pub nuke_charge_pct: u8,
    /// Continuous energy pulse phase in degrees (`0..360`) for Extractors and Fabricators.
    pub extractor_pulse_deg: u16,
    /// Stored nuclear warheads (for Nuke Silos).
    pub stored_nukes: u16,
    /// Stored interceptors (for Anti-Nukes).
    pub stored_anti_nukes: u16,
    /// Number of embarked passengers (for Transports).
    pub passenger_count: u16,
    /// Deterministic fixed-wing bank/roll intensity (`-100..=100`, `0` for non-banking units).
    pub bank_angle_q8: i8,
    /// Continuous quantized altitude (`0..=255`: `0` ground/naval/submerged, `~16` hover, `~144` gunship, `~192` jet/dropship, `~240` bomber/fortress).
    pub altitude_q8: u8,
    /// Active + Shift-queued world-space waypoints for selected-unit waypoint chain rendering.
    pub queued_waypoints: Vec<Vec2Fx>,
    /// Total enemy units destroyed by this unit.
    pub kills: u32,
    /// Flat hull armor value (`0` on core units).
    pub armour: i32,
    /// Current internal energy / ammo pool (`Fixed::ZERO` if unused).
    pub energy: Fixed,
    /// Maximum internal energy / ammo pool (`Fixed::ZERO` if unlimited).
    pub energy_max: Fixed,
    /// Independent Modular Spider mounting slot states (`Empty` for non-Modular units).
    pub modular_slots: [ModularSlotState; 6],
}

/// Snapshot of an in-flight projectile or active beam.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ProjectileSnapshot {
    /// Creation order in the simulation's shared object sequence.
    pub creation_seq: u64,
    /// True through cruise and descent once a ballistic shot reaches its apex.
    pub apex_reached: bool,
    /// Generational projectile handle.
    pub id: ProjectileId,
    /// Weapon prototype ID.
    pub weapon_id: WeaponId,
    /// Projectile class.
    pub kind: ProjectileKind,
    /// Owning team.
    pub team: TeamId,
    /// Firing unit handle (used for stealth/submerged source-visibility checks).
    pub source: UnitId,
    /// `true` if the firing unit was stealth-cloaked at launch.
    pub source_stealth: bool,
    /// `true` if the firing unit was submerged at launch.
    pub source_submerged: bool,
    /// Firing unit body position at launch (used for dead-source cloak visibility checks).
    pub source_pos: Vec2Fx,
    /// Current world position.
    pub pos: Vec2Fx,
    /// Previous tick world position.
    pub prev_pos: Vec2Fx,
    /// Current velocity.
    pub vel: Vec2Fx,
    /// Target impact world position.
    pub target_pos: Vec2Fx,
    /// Splash radius (`Fixed::ZERO` if single-target).
    pub splash_radius: Fixed,
}

/// Snapshot of a reclaimable wreck.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WreckSnapshot {
    /// Generational wreck handle.
    pub id: WreckId,
    /// Original unit prototype ID.
    pub unit_type: UnitTypeId,
    /// World position.
    pub pos: Vec2Fx,
    /// Facing angle.
    pub heading: AngleFx,
    /// Remaining reclaimable credits.
    pub remaining_credits: i32,
    /// Maximum reclaimable credits.
    pub max_credits: i32,
}

/// Per-player economy and unit-cap summary (preserves independent allied player budgets and caps).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PlayerSnapshot {
    /// Player slot identifier.
    pub player: PlayerId,
    /// Owning team identifier.
    pub team: TeamId,
    /// Current player treasury credits.
    pub credits: i32,
    /// Current gross passive income per second for this player.
    pub income_per_sec: i32,
    /// Active live mobile unit count owned by this player (including embarked passengers).
    pub unit_count: u32,
    /// Active structure count owned by this player.
    pub structure_count: u32,
    /// Live mobile unit count plus non-upgrade queued factory items owned by this player.
    pub unit_and_queue_count: u32,
}

/// Per-team economy, unit count, and AI directive summary.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TeamSnapshot {
    /// Team identifier.
    pub team: TeamId,
    /// Current treasury credits.
    pub credits: i32,
    /// Current gross passive income per second.
    pub income_per_sec: i32,
    /// Active mobile unit count.
    pub unit_count: u32,
    /// Active structure count.
    pub structure_count: u32,
    /// Current stored AI directive.
    pub directive: AiDirective,
}

/// Per-team packed fog-of-war bitsets, reveal status, and remembered enemy structures.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TeamFogSnapshot {
    /// Team identifier.
    pub team: TeamId,
    /// `true` when fog-of-war is disabled (`FogMode::None`) OR `SandboxRevealFog` is enabled for `team`.
    pub reveal_all: bool,
    /// `true` ONLY when explicit omniscient reveal (`SandboxRevealFog`/observer) is active,
    /// distinct from `FogMode::None` so cloaked units/projectiles remain hidden without detectors (`V04`/`V14`).
    pub explicit_reveal_all: bool,
    /// Active 3-way fog mode (`None`, `Regular`, or `Los`).
    pub fog_mode: FogMode,
    /// Packed `u64` bitset of explored tiles.
    pub explored: Vec<u64>,
    /// Packed `u64` bitset of currently visible tiles (in `FogMode::Regular`, includes all explored tiles).
    pub visible: Vec<u64>,
    /// Packed `u64` bitset of radar-covered tiles.
    pub radar: Vec<u64>,
    /// Packed `u64` bitset of tiles covered by active true-sight/sonar stealth detectors.
    pub stealth_detect: Vec<u64>,
    /// Deterministic last-seen enemy structures ("fog memory") ordered by [`rw_types::TilePos`].
    pub remembered_structures: Vec<RememberedStructure>,
}

/// Complete deterministic snapshot exported by [`crate::SimWorld::snapshot`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WorldRenderSnapshot {
    /// Elapsed match milliseconds after binary32 rounding at each update.
    pub sim_clock_ms: i32,
    /// Timestamp of the most recent scheduled victory check.
    pub last_victory_check_ms: i32,
    /// Tick at which this snapshot was captured.
    pub tick: Tick,
    /// Map width in tiles.
    pub map_width: u16,
    /// Map height in tiles.
    pub map_height: u16,
    /// World units per tile.
    pub tile_size: Fixed,
    /// Map visual biome.
    pub biome: BiomeKind,
    /// Whether high-ground rules and optional radar and stealth sensors are enabled.
    pub elevation_tactics: bool,
    /// Row-major visual elevation tier (`0` = deep water .. `5` = mountain ridge/peak).
    pub elevation: Vec<u8>,
    /// Row-major visual road/pad mask (`0` = none, `1` = dirt path, `2` = paved road / concrete pad).
    pub road_mask: Vec<u8>,
    /// Optional row-major visual material override (`TerrainVisualMaterial` discriminant `0..=4`).
    pub visual_material: Vec<u8>,
    /// Deterministic visual map landmark props (rocks, peaks, ruins, vents, decorative landmarks).
    pub props: Vec<MapProp>,
    /// Live destructible simulation trees with standing/felled state (`MAP-005`).
    pub trees: Vec<TreeSnapshot>,
    /// All active non-embarked units and structures.
    pub units: Vec<UnitSnapshot>,
    /// All active projectiles and beams.
    pub projectiles: Vec<ProjectileSnapshot>,
    /// All active wrecks.
    pub wrecks: Vec<WreckSnapshot>,
    /// Active short-lived deterministic visual effects (muzzle flashes, arcs, flames, beams, explosions, wakes, ripples).
    pub active_effects: Vec<VisualEffectSnapshot>,
    /// Per-team economy and directive summaries.
    pub teams: Vec<TeamSnapshot>,
    /// Per-player economy and unit-cap summaries (for independent allied budgets and caps).
    pub players: Vec<PlayerSnapshot>,
    /// Per-team fog bitsets.
    pub fog: Vec<TeamFogSnapshot>,
    /// Configured maximum live non-structure units allowed per team (`0` = unlimited).
    pub unit_cap_per_team: u32,
    /// Active maximum tech level permitted by match/game-mode rules (`1..=4`).
    pub max_tech_level: u8,
    /// Active starting spawn tiles occupied on tick 0 (ordered by [`PlayerId`]).
    pub active_spawns: Vec<TilePos>,
    /// Per-subsystem and overall BLAKE3 checksums at `tick`.
    pub checksums: SimChecksums,
}
