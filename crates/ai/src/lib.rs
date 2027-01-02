//! Native deterministic skirmish AI, fog-fair perception,
//! smart-pathing advisor, and optional self-preservation micro helper.

#![forbid(unsafe_code)]

pub mod commander;
mod commander_parity;
pub mod intel;
pub mod micro_assist;
pub mod path_advisor;

pub use commander::{
    AiCommander, AiCommanderState, CatalogEntry, ECONOMY_LOOP_CADENCE_TICKS, RegistryCatalog,
    STRATEGY_LOOP_CADENCE_TICKS, TACTICS_LOOP_CADENCE_TICKS,
};
pub use commander_parity::{
    MODULAR_SPIDER_ANTI_NUKE_AI_UPGRADE_PRIORITY, MODULAR_SPIDER_EMPTY_SLOT_AI_UPGRADE_PRIORITY,
    StockUpgradeContext, stock_upgrade_gate_accepts, stock_upgrade_threshold,
};
pub use intel::{
    AiDifficulty, IntelMemory, MOBILE_INTEL_DECAY_TICKS, RadarBlipContact, RememberedContact,
    STRUCTURE_INTEL_DECAY_TICKS, TeamPerception, fog_tile_bit,
};
pub use micro_assist::{
    MAX_MICRO_ASSIST_BATCH_CANDIDATES, MICRO_ASSIST_SWEEP_CADENCE_TICKS, MicroAssist,
    PER_UNIT_PULLBACK_COOLDOWN_TICKS, SelfPreservationAction,
};
pub use path_advisor::{
    AMBUSH_RECHECK_COOLDOWN_TICKS, DEFAULT_AMBUSH_THREAT_DELTA, MoveOrderRequest,
    OptimisticMoveDispatch, PathAdvisorStats, PathRefinement, SmartPathAdvisor, SquadComposition,
    SquadTacticalContext, TransitAmbushCheck, squad_speed_tiles_per_sec, squad_supports_over_cliff,
};
