//! Gameplay domains, terrain types, tactical policies, and desktop performance budgets.

use serde::{Deserialize, Serialize};

/// Locomotion and targeting layer of a unit.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
pub enum MoveDomain {
    /// Tracked, wheeled, or mech ground units.
    Land,
    /// Deep/shallow water surface ships and submarines.
    Naval,
    /// Hovercraft crossing land, shallow water, deep water, and acid/slag hazards.
    Hover,
    /// Dual-mode units traversing both land and water.
    Amphibious,
    /// VTOL gunships, interceptors, bombers, and dropships ignoring ground obstacles.
    Air,
}

/// Cyberpunk dystopian terrain classification for pathfinding and biome shading.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
pub enum TerrainKind {
    /// Reinforced megastructure ferro-concrete and steel decking.
    IndustrialFloor,
    /// Irradiated ash dunes and fractured tarmac.
    AshSand,
    /// Uncrossable to land units; navigable by naval, hover, and amphibious craft.
    DeepWater,
    /// Fordable shallow water channels.
    ShallowWater,
    /// Sheer urban cliff walls blocking all non-air locomotion.
    MegastructureCliff,
    /// Superheated molten slag pits damaging ground units without hover/thermal shielding.
    MoltenSlag,
    /// Corrosive chemical wetlands slowing land chassis and corroding light armor.
    AcidSwamp,
    /// Destructible or fortified elevated bridge deck spanning water/slag chasms.
    Bridge,
    /// High-yield credit/resource extraction node.
    ResourceNode,
}

/// Optional per-cell visual material override independent of movement/pathing [`TerrainKind`].
#[derive(
    Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize,
)]
#[repr(u8)]
pub enum TerrainVisualMaterial {
    /// Default biome + terrain visual presentation.
    #[default]
    Default = 0,
    /// Crystalline frozen ice obstacle (impassable barrier rendered as glacial ice rather than lava).
    FrozenIceBarrier = 1,
    /// Temperate grassland meadow surface (rendered as grass rather than snow in cold biomes).
    TemperateGrass = 2,
    /// Damp coastal sand-to-shallow transition (passable land rendered as sandy tidal flat rather than swamp).
    CoastalSandTransition = 3,
    /// Shallow turquoise water visual surface.
    ShallowWaterSurface = 4,
}

impl TerrainVisualMaterial {
    /// Maximum valid encoded discriminant value (`4`).
    pub const MAX_CODE: u8 = 4;

    /// Returns the compact `u8` code (`0..=4`).
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// Converts a compact `u8` code into a [`TerrainVisualMaterial`].
    #[must_use]
    pub const fn from_u8(code: u8) -> Self {
        match code {
            1 => Self::FrozenIceBarrier,
            2 => Self::TemperateGrass,
            3 => Self::CoastalSandTransition,
            4 => Self::ShallowWaterSurface,
            _ => Self::Default,
        }
    }
}

/// Ballistic and energy projectile simulation classes.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
pub enum ProjectileKind {
    /// Unguided ballistic shell or railgun slug with optional splash radius.
    Ballistic,
    /// Guided homing missile tracking a target [`crate::UnitId`].
    Homing,
    /// Continuous or pulsed laser/ion beam ray.
    Beam,
    /// Zero-travel-time hitscan discharge (e.g., rail snipers or point defense).
    InstantHit,
    /// Strategic thermonuclear warhead interceptable by [`Self::AntiNuke`].
    Nuke,
    /// Strategic interceptor missile neutralizing incoming [`Self::Nuke`] warheads.
    AntiNuke,
}

/// Tactical routing preference for both skirmish AI and player smart-pathing refinement.
#[derive(
    Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize,
)]
pub enum RoutePolicy {
    /// Shortest flow-field/A* path directly to destination.
    #[default]
    Direct,
    /// Avoids known enemy firing arcs, radar coverage, and ambush corridors.
    SafeFlank,
    /// Stages at a forward rally point to synchronize with escorting squads.
    StageEscort,
    /// Holds behind cover / out of enemy weapon range until cleared.
    HoldSafe,
    /// Immediate disengage toward nearest friendly repair bay or main base.
    Retreat,
    /// Explicit player-forced direct move (`Alt+RMB` / double-right-click) that automatic
    /// smart-pathing refinements and auto-micro retreats must never override.
    ForcedDirect,
}

impl RoutePolicy {
    /// Returns `true` for shortest-path direct routing (`Direct` or `ForcedDirect`).
    #[must_use]
    pub const fn is_direct(self) -> bool {
        matches!(self, Self::Direct | Self::ForcedDirect)
    }

    /// Returns `true` when this move carries an explicit player direct-route lock.
    #[must_use]
    pub const fn is_forced_direct(self) -> bool {
        matches!(self, Self::ForcedDirect)
    }
}

/// Multi-unit squad movement formation.
#[derive(
    Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize,
)]
pub enum Formation {
    /// Standard compact grid around destination.
    #[default]
    Default,
    /// Heavy armor/mechs screen in front; artillery and support trail behind.
    TanksFront,
    /// Wide spacing to minimize artillery, bomber, and nuclear splash casualties.
    SpreadAntiSplash,
    /// Narrow column optimized for bridges, chokepoints, and urban canyons.
    TightColumn,
}

/// Unit combat engagement stance.
#[derive(
    Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize,
)]
pub enum Stance {
    /// Actively pursue enemies within acquisition range (`+180 px`).
    Aggressive,
    /// Engage threats within guard-area acquisition range (`+150 px`, RW `guardArea`).
    Defensive,
    /// Stand ground and fire on any target within weapon range without breaking formation to chase
    /// (default `onlyInRange`). Explicit movement/attack orders execute normally.
    #[default]
    HoldPosition,
    /// Cease-fire stance (`returnFire`): suppresses weapon discharge and combat
    /// diversion, including on incoming damage and explicit attack orders.
    ReturnFire,
    /// Cease-fire stance (`holdFire`): suppresses weapon discharge and combat
    /// diversion, including on incoming damage and explicit attack orders.
    HoldFire,
    /// Maximize vision sweep while disengaging from superior threats.
    Scout,
}

/// High-level strategic posture selected by the AI Grand Strategy planner.
#[derive(
    Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize,
)]
pub enum AiPosture {
    /// Prioritize resource extractors and fabricators.
    #[default]
    Boom,
    /// Fast raiders probing enemy extractors and unguarded expansions.
    Harass,
    /// Fortify chokepoints with turrets, shields, anti-air, and anti-nuke silos.
    Turtle,
    /// Synchronized mid-game combined-arms push at a tech timing window.
    TimingPush,
    /// Full economic liquidation into decisive assault waves.
    AllIn,
    /// Rapid tier escalation toward experimentals or nuclear strike capability.
    TechRush,
    /// Shift production heavily into interceptors and SAM nets.
    CounterAir,
    /// Shift production into destroyers, submarines, and torpedo bombers.
    CounterNaval,
}

/// Target acquisition priority heuristic for squads and turrets.
#[derive(
    Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize,
)]
pub enum TargetPriority {
    /// Closest valid enemy unit.
    #[default]
    Nearest,
    /// Highest DPS / threat score within range.
    HighestThreat,
    /// Focus-fire wounded enemies to eliminate incoming DPS quickly.
    LowestHealth,
    /// Prioritize airborne units.
    AntiAir,
    /// Prioritize heavy armored chassis and mechs.
    AntiArmor,
    /// Prioritize economy, power, and production structures.
    Structure,
    /// Focus-fire super-heavy experimental titans.
    Experimental,
}

/// Semantic placement intent for construction planners and AI economy management.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
pub enum PlacementIntent {
    /// Snap onto an unclaimed resource node.
    Extractor,
    /// Safe rear-sector power/credit generator.
    PowerPlant,
    /// Accessible unit production facility with unobstructed rally egress.
    Factory,
    /// Forward chokepoint defensive turret line.
    TurretFrontline,
    /// Overlapping SAM/flak air-defense coverage.
    AntiAirNet,
    /// Strategic anti-nuke silo protecting core base infrastructure.
    AntiNukeSilo,
    /// High-visibility perimeter sensor/radar array.
    Radar,
    /// Forward staging repair bay behind frontline armor.
    RepairBay,
    /// Open staging sector for squad assembly before pushes.
    StagingRally,
}

/// Hard desktop ("okay-machine") performance budgets enforced across all waves.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct PerfBudgets {
    /// Maximum resident game RAM in megabytes (`< 250 MB`).
    pub max_game_ram_mb: u32,
    /// Maximum GPU VRAM footprint in megabytes (`< 150 MB`).
    pub max_vram_mb: u32,
    /// Maximum instanced draw calls per rendered frame (`< 20`).
    pub max_draw_calls_per_frame: u32,
    /// Target `p99` simulation tick time in milliseconds (`< 8 ms`).
    pub p99_sim_tick_ms: u32,
    /// Stress-test active unit count (`5_000` units).
    pub stress_unit_count: u32,
}

/// Frozen desktop performance budgets for Rusty Warfare.
pub const PERF_BUDGETS: PerfBudgets = PerfBudgets {
    max_game_ram_mb: 250,
    max_vram_mb: 150,
    max_draw_calls_per_frame: 20,
    p99_sim_tick_ms: 8,
    stress_unit_count: 5_000,
};
