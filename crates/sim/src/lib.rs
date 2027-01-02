//! Deterministic `60 Hz` lockstep simulation kernel for **Rusty Warfare**.
//!
//! Enforced compile-time invariants:
//! - `#![forbid(unsafe_code)]`
//! - `crates/sim/clippy.toml` bans `HashMap`, `HashSet`, `SystemTime`, and `Instant`.
//! - All world state uses deterministic ordered collections (`BTreeMap`), packed
//!   generational arenas, flat `Vec` spatial grids, and `Q16.16` fixed-point math (`rw_types::Fixed`).

#![forbid(unsafe_code)]

pub mod actions;
pub mod arena;
mod cargo;
pub mod combat;
pub mod commands;
pub mod economy;
pub mod events;
pub(crate) mod fast_math;
pub mod fog;
mod footprint;
pub mod hooks;
pub(crate) mod kinematics;
pub mod limbs;
pub mod map;
pub mod movement;
pub mod pathing;
mod pixel;
pub mod projectile;
pub mod scenario;
pub mod snapshot;
pub mod spatial;
pub mod specs;
pub mod survival;
pub mod tmx;
mod tmx_classic;
pub mod unit;
pub mod work;
pub mod world;
pub mod wreck;

use rw_types::{SIM_TICK_HZ, Tick};
use thiserror::Error;

pub use actions::{ActionWorkItem, ActionWorkKind, cooldown_duration_ms, is_cooldown_ready_ms};
pub use arena::{ArenaKey, PackedArena, ProjectileArena, UnitArena, WreckArena, WreckId};
pub use combat::compute_beam_sweep_kl_px;
pub use commands::{AiDirective, ModularSlotAction, RallyMode, SimCommand};
pub use economy::{BLUEPRINT_LOW_CREDIT_WAIT_TICKS, can_place_structure_terrain};
pub use events::{
    AbilityUsedEvent, CreditEarnedEvent, CreditEarningKind, DamageEvent, InterceptEvent,
    NukeDetonationEvent, ProductionCompletedEvent, SimNotification, TeamPingEvent, TickEvents,
    UnitCapturedEvent, UnitDeathEvent, UnitSpawnedEvent, WeaponFiredEvent,
};
pub use fog::{
    FogOfWar, FogState, REVEAL_ON_FIRE_TICKS, RememberedStructure, TempAreaReveal, UnitVisibility,
    is_projectile_visible_in_snapshot, is_projectile_visible_in_snapshot_with_seen,
};
pub use footprint::{EXTRACTOR_SNAP_RADIUS_TILES, StructureFootprint, StructureLayout};
pub use hooks::{ModEventSink, ModMutation, SimWorldView};
pub use map::{
    AuthoredStartingUnit, AuthoredUnitMeta, DEFAULT_TILE_SIZE, MAX_ELEVATION_TIER, MAX_ROAD_MASK,
    MapCategory, MapData, MapProp, MapPropKind, MapScenario, ScenarioPoint, ScenarioRect,
    ScenarioSetupAction, ScenarioTeamInfo, ScenarioTriggerDef, ScenarioTriggerKind,
    TriggerSpawnSpec, UnitDetectFilter, compute_water_bridge_mask, default_elevation_for_terrain,
    derive_default_elevation, synthesize_default_props,
};
pub use pathing::{PathingEngine, RouteCandidate, ThreatSource};
pub use projectile::ProjectileState;
pub use scenario::{
    ActiveMapText, ResolvedScenarioActor, ScenarioAiDifficulty, ScenarioMapPing, ScenarioRuntime,
    TriggerInstanceState,
};
pub use snapshot::{
    ExplosionTier, OrderRippleKind, PlayerSnapshot, ProjectileSnapshot, TeamFogSnapshot,
    TeamSnapshot, TreeSnapshot, TurretSnapshot, UnitSnapshot, VisualEffectKind,
    VisualEffectSnapshot, WorldRenderSnapshot, WreckSnapshot, work_beam_kind,
};
pub use spatial::{SpatialGrid, SpatialNode};
pub use specs::{
    AntiNukeSpec, CombatLayer, CombatLayerModel, ExtractorBranch, IdleSweepSpec, LaserDefenseSpec,
    MODULAR_SPIDER_ANTI_NUKE_SPEC, MODULAR_SPIDER_LASER_SPEC, NukeSiloSpec, TurretSpec, UnitRole,
    UnitSimProfile, WeaponSimProfile, default_cyberpunk_registry,
    modular_spider_attachment_idle_dir, scale_speed_pct, turret_specs_from_protos, unit_ids,
    weapon_ids,
};
pub use survival::{
    ComposedWave, CustomSurvivalWave, SURVIVAL_WAVE_ALLY_GROUP, SurvivalMinimapMarker,
    SurvivalRosterEntry, SurvivalSpawnRecord, SurvivalState, WaveGroup, not_rand_int,
    parse_custom_survival_waves, parse_roster_spec,
};
pub use unit::{
    FRACTIONAL_ACCUM_UNIT, LASER_ENERGY_UNIT, LazySlotArray, LazySlotElement, MAX_ORDER_QUEUE,
    MAX_PRODUCTION_QUEUE, ModularSlotActionQuote, ModularSlotChild, ModularSlotKind,
    ModularSlotPendingAction, ModularSlotQueueItem, ModularSlotQueueKind, ModularSlotState,
    ModularSlotWork, ProductionItem, QueuedOrder, REPAIR_BAY_STRAND_COUNT, ReclaimTarget,
    RepairBeamStrand, RepairBeamStrandsState, TurretState, UnitOrder, UnitState, UpgradeState,
    WaypointQueue,
};
pub use world::{
    ActionAvailability, CombatStateSnapshot, SimWorld, canonical_starting_units_for_preset,
};
pub use wreck::WreckState;

/// Errors returned while constructing or stepping a deterministic [`SimWorld`].
#[derive(Debug, Error, Eq, PartialEq)]
pub enum SimError {
    /// A match loadout could not resolve one of its required references.
    #[error("missing or ambiguous starting unit '{0}'")]
    InvalidStartingUnit(String),
    /// A validated unit could not be placed.
    #[error("could not spawn starting unit {0:?}")]
    StartingPlacementFailed(rw_types::UnitTypeId),
    /// Match setup or authored map starting geometry failed validation (`P02`/`P28`).
    #[error("invalid starting setup: {0}")]
    InvalidStartingSetup(String),
    /// Provided match configuration requested a tick rate other than `60 Hz`.
    #[error("unsupported simulation tick rate {found} Hz (locked to {SIM_TICK_HZ} Hz)")]
    InvalidTickRate {
        /// Tick rate supplied in [`rw_types::MatchConfig`].
        found: u32,
    },
    /// Command targeted a tick in the past relative to the world's current tick.
    #[error("cannot queue command for past tick {command_tick:?} at current tick {current_tick:?}")]
    StaleCommandTick {
        /// Command's stamped tick.
        command_tick: Tick,
        /// Current simulation tick.
        current_tick: Tick,
    },
}

#[cfg(test)]
mod tests {
    use rw_types::{
        MatchConfig, OrderId, PlayerCommand, PlayerId, RoutePolicy, StampedCommand, Vec2Fx,
    };

    use super::*;

    #[test]
    fn identical_seed_and_commands_yield_bit_identical_checksums() {
        let cfg = MatchConfig::default_skirmish(0xC0FF_EE42, "neon_ridge_1v1");
        let mut a = SimWorld::new(cfg.clone()).unwrap();
        let mut b = SimWorld::new(cfg).unwrap();

        let cmd = StampedCommand {
            tick: Tick(12),
            player: PlayerId(0),
            sequence: 1,
            command: PlayerCommand::Move {
                order_id: OrderId(1),
                units: vec![],
                destination: Vec2Fx::from_ints(12, 8),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        };
        a.queue_command(cmd.clone()).unwrap();
        b.queue_command(cmd).unwrap();

        let hash_a = a.step_ticks(180);
        let hash_b = b.step_ticks(180);
        assert_eq!(hash_a, hash_b);
        assert_eq!(a.tick(), Tick(180));
        assert_eq!(a.executed_commands(), 1);
    }

    #[test]
    fn rejects_non_60hz_config() {
        let mut cfg = MatchConfig::default_skirmish(1, "bad_hz");
        cfg.tick_hz = 20;
        assert_eq!(
            SimWorld::new(cfg).unwrap_err(),
            SimError::InvalidTickRate { found: 20 }
        );
    }

    #[test]
    fn movement_skips_under_construction_mobile_units() {
        let cfg = MatchConfig::default_skirmish(0x1108, "under_construction_freeze");
        let mut world = SimWorld::new(cfg).unwrap();
        let tank = world
            .spawn_unit(
                rw_types::TeamId(0),
                unit_ids::TANK,
                Vec2Fx::from_ints(10, 10),
            )
            .unwrap();
        let start_pos = world.unit(tank).unwrap().pos;
        world.units.get_mut(tank).unwrap().under_construction = true;

        let _ = world.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(11),
                units: vec![tank],
                destination: Vec2Fx::from_ints(24, 10),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        }]);
        world.step_ticks(30);
        let after = world.unit(tank).unwrap();
        assert_eq!(
            after.pos, start_pos,
            "under_construction mobile unit must never move during tick_movement"
        );
        assert_eq!(after.vel, Vec2Fx::ZERO);
    }
}
