//! Reclaimable battle wreckage spawned on unit destruction.

use rw_types::{AngleFx, UnitTypeId, Vec2Fx};

use crate::arena::WreckId;

/// Runtime state of a reclaimable unit wreck on the battlefield.
#[derive(Clone, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct WreckState {
    /// Generational wreck handle.
    pub id: WreckId,
    /// Monotonic creation order.
    pub creation_seq: u64,
    /// Original destroyed unit's prototype ID.
    pub unit_type: UnitTypeId,
    /// World-space position of the wreck.
    pub pos: Vec2Fx,
    /// Orientation at death.
    pub heading: AngleFx,
    /// Remaining reclaimable credit value.
    pub remaining_credits: i32,
    /// Initial total reclaimable credit value.
    pub max_credits: i32,
    /// Remaining ticks before natural decay removes the wreck.
    pub decay_ticks: u32,
}
