//! Strongly typed simulation identifiers, generational handles, and `60 Hz` tick counter.

use serde::{Deserialize, Serialize};

use crate::math::SIM_TICK_HZ;

/// Generational handle referencing a live unit slot in the simulation arena.
#[derive(
    Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize,
)]
pub struct UnitId {
    /// Dense slot index.
    pub index: u32,
    /// Slot reuse generation counter.
    pub generation: u32,
}

impl UnitId {
    /// Creates a new [`UnitId`].
    #[must_use]
    pub const fn new(index: u32, generation: u32) -> Self {
        Self { index, generation }
    }
}

/// Generational handle referencing a live projectile slot in the simulation arena.
#[derive(
    Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize,
)]
pub struct ProjectileId {
    /// Dense slot index.
    pub index: u32,
    /// Slot reuse generation counter.
    pub generation: u32,
}

impl ProjectileId {
    /// Creates a new [`ProjectileId`].
    #[must_use]
    pub const fn new(index: u32, generation: u32) -> Self {
        Self { index, generation }
    }
}

/// Generational handle referencing a live wreckage slot in the simulation arena.
#[derive(
    Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize,
)]
pub struct WreckId {
    /// Sparse slot index.
    pub index: u32,
    /// Slot reuse generation counter.
    pub generation: u32,
}

impl WreckId {
    /// Creates a new [`WreckId`].
    #[must_use]
    pub const fn new(index: u32, generation: u32) -> Self {
        Self { index, generation }
    }
}

/// Stable baked prototype index for a unit type.
#[derive(
    Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize,
)]
#[repr(transparent)]
pub struct UnitTypeId(pub u16);

/// Stable baked prototype index for a weapon type.
#[derive(
    Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize,
)]
#[repr(transparent)]
pub struct WeaponId(pub u16);

/// Stable baked prototype index for an activated ability.
#[derive(
    Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize,
)]
#[repr(transparent)]
pub struct AbilityId(pub u16);

/// Alliance / team identifier (`0..=255`).
#[derive(
    Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize,
)]
#[repr(transparent)]
pub struct TeamId(pub u8);

/// Player slot identifier (`0..=255`).
#[derive(
    Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize,
)]
#[repr(transparent)]
pub struct PlayerId(pub u8);

/// Tactical squad grouping identifier (used by human control groups and skirmish AI).
#[derive(
    Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize,
)]
#[repr(transparent)]
pub struct SquadId(pub u32);

/// Monotonic player order identifier (used to bind optimistic dispatch to `RefineRoute`).
#[derive(
    Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize,
)]
#[repr(transparent)]
pub struct OrderId(pub u64);

/// Deterministic `60 Hz` simulation tick counter.
#[derive(
    Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize,
)]
#[repr(transparent)]
pub struct Tick(pub u64);

impl Tick {
    /// Initial match tick (`0`).
    pub const ZERO: Self = Self(0);

    /// Advances by one tick (`saturating_add(1)`).
    #[must_use]
    pub const fn next(self) -> Self {
        Self(self.0.saturating_add(1))
    }

    /// Advances by `delta` ticks.
    #[must_use]
    pub const fn advancing(self, delta: u64) -> Self {
        Self(self.0.saturating_add(delta))
    }

    /// Checked subtraction between ticks.
    #[must_use]
    pub const fn checked_sub(self, earlier: Self) -> Option<u64> {
        self.0.checked_sub(earlier.0)
    }

    /// Converts whole seconds into `60 Hz` simulation ticks.
    #[must_use]
    pub const fn from_secs(seconds: u64) -> Self {
        Self(seconds.saturating_mul(SIM_TICK_HZ as u64))
    }

    /// Elapsed simulation time in integer milliseconds at `60 Hz`.
    #[must_use]
    pub const fn elapsed_ms(self) -> u64 {
        self.0.saturating_mul(1_000) / (SIM_TICK_HZ as u64)
    }
}
