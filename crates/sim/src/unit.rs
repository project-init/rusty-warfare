//! Simulation unit state, hierarchical multi-turrets, orders, production queues, and upgrades.

use rw_types::{
    AngleFx, Fixed, Formation, MoveDomain, OrderId, PlayerId, RoutePolicy, Stance, TargetPriority,
    TeamId, Tick, TilePos, UnitId, UnitTypeId, Vec2Fx, WeaponId,
};

use crate::commands::RallyMode;
use crate::specs::UnitSimProfile;

/// Collision radius of a mounted modular weapon in tiles.
pub(crate) const MODULE_RADIUS: Fixed = Fixed::from_ratio(15, 20);

/// Maximum number of Shift-queued follow-up orders stored per unit (`28` queued + `1` active = `29`).
pub const MAX_ORDER_QUEUE: usize = 28;
/// Hard cap on queued items per factory production queue to prevent unbounded memory `DoS`.
pub const MAX_PRODUCTION_QUEUE: usize = 8_192;

/// Fixed-point accumulator threshold representing `1` whole HP/shield unit at `60 Hz`
/// (`Fixed::SCALE * 60 = 3_932_160`).
pub const FRACTIONAL_ACCUM_UNIT: i64 = FRACTIONAL_SCALE as i64;
pub(crate) const FRACTIONAL_SCALE: u32 = Fixed::SCALE.cast_unsigned() * 60;

/// Exact micro-unit scale for continuous Laser Defense capacitors (`1.0 = 1_000_000`).
pub const LASER_ENERGY_UNIT: i64 = 1_000_000;

/// Number of independent visual repair beam strands tracked on a Repair Bay (`P1-23`).
pub const REPAIR_BAY_STRAND_COUNT: usize = 6;

/// Visual-only per-strand current/desired offset in pixels for Repair Bay nano beams (`P1-23`).
/// Never hashed into lockstep simulation checksums.
#[derive(Copy, Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RepairBeamStrand {
    /// Current horizontal endpoint offset in pixels relative to target center.
    pub current_x_px: f32,
    /// Current vertical endpoint offset in pixels relative to target center.
    pub current_y_px: f32,
    /// Desired horizontal endpoint offset in pixels relative to target center.
    pub desired_x_px: f32,
    /// Desired vertical endpoint offset in pixels relative to target center.
    pub desired_y_px: f32,
}

/// Visual-only per-strand state and isolated deterministic PRNG stream for Repair Bays (`P1-23`).
/// Strictly presentation-only: never modifies authoritative RNG or lockstep hashes.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RepairBeamStrandsState {
    /// Per-strand offsets (`6` strands).
    pub strands: [RepairBeamStrand; REPAIR_BAY_STRAND_COUNT],
    /// Isolated deterministic visual PRNG state (`SplitMix64`).
    pub visual_rng_state: u64,
    /// Target unit currently tracked by the strands (if engaged).
    pub tracked_target: Option<UnitId>,
}

impl RepairBeamStrandsState {
    /// Creates a zeroed strand state seeded deterministically from the worker's `creation_seq`.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self {
            strands: [RepairBeamStrand {
                current_x_px: 0.0,
                current_y_px: 0.0,
                desired_x_px: 0.0,
                desired_y_px: 0.0,
            }; REPAIR_BAY_STRAND_COUNT],
            visual_rng_state: seed ^ 0x9E37_79B9_7F4A_7C15,
            tracked_target: None,
        }
    }

    #[inline]
    fn next_unit_f32(&mut self) -> f32 {
        self.visual_rng_state = self.visual_rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.visual_rng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        #[expect(
            clippy::cast_precision_loss,
            reason = "24-bit integer maps losslessly into binary32 mantissa"
        )]
        let frac = ((z >> 40) as u32) as f32 * (1.0_f32 / 16_777_216.0_f32);
        frac
    }

    #[inline]
    fn sample_signed_bound(&mut self, bound: f32) -> f32 {
        if bound <= 0.0_f32 {
            return 0.0_f32;
        }
        (self.next_unit_f32() * 2.0_f32 - 1.0_f32) * bound
    }

    /// Advances all 6 strands by `delta` ticks toward their desired offsets, resampling any axis
    /// whose post-integration residual is strictly `< 1.0 px` in `±0.75 * target_radius_px`.
    pub fn step_engaged(&mut self, target_id: UnitId, target_radius_px: f32, delta: f32) {
        self.tracked_target = Some(target_id);
        let bound = target_radius_px.max(0.0_f32) * 0.75_f32;
        let step_lin = 0.1_f32 * delta;
        let step_exp = 0.04_f32 * delta;
        for idx in 0..REPAIR_BAY_STRAND_COUNT {
            let mut cx = self.strands[idx].current_x_px;
            let mut cy = self.strands[idx].current_y_px;
            let dx = self.strands[idx].desired_x_px;
            let dy = self.strands[idx].desired_y_px;
            cx = if cx > dx + step_lin {
                cx - step_lin
            } else if cx < dx - step_lin {
                cx + step_lin
            } else {
                dx
            };
            cy = if cy > dy + step_lin {
                cy - step_lin
            } else if cy < dy - step_lin {
                cy + step_lin
            } else {
                dy
            };
            cx += (dx - cx) * step_exp;
            cy += (dy - cy) * step_exp;
            self.strands[idx].current_x_px = cx;
            self.strands[idx].current_y_px = cy;
            if (cx - dx).abs() < 1.0_f32 {
                self.strands[idx].desired_x_px = self.sample_signed_bound(bound);
            }
            if (cy - dy).abs() < 1.0_f32 {
                self.strands[idx].desired_y_px = self.sample_signed_bound(bound);
            }
        }
    }

    /// Resets all 6 strands back to `(0, 0)` on disengagement.
    pub fn clear_disengaged(&mut self) {
        self.tracked_target = None;
        for strand in &mut self.strands {
            *strand = RepairBeamStrand::default();
        }
    }
}

pub use rw_types::ModularSlotKind;

/// Integer operations on the finite, nonnegative values used by the simulation.
/// Keep the exact significands through each operation, then round once at its
/// destination precision. Subtraction saturates at zero for depleted pools.
pub(crate) mod precision {
    pub(crate) type Single = Binary<23, 127>;
    pub(crate) type Double = Binary<52, 1023>;

    pub(crate) struct Binary<const FRACTION: u32, const BIAS: i32>;

    impl<const FRACTION: u32, const BIAS: i32> Binary<FRACTION, BIAS> {
        const HIDDEN: u64 = 1 << FRACTION;

        // A value is significand * 2^scale, including the implicit leading bit.
        fn parts(bits: u64) -> (u128, i32) {
            let exponent = i32::try_from(bits >> FRACTION).unwrap_or_default();
            let significand =
                (bits & (Self::HIDDEN - 1)) | if exponent == 0 { 0 } else { Self::HIDDEN };
            (
                u128::from(significand),
                exponent.max(1) - BIAS - FRACTION.cast_signed(),
            )
        }

        pub(crate) fn pack(significand: u128, scale: i32) -> u64 {
            if significand == 0 {
                return 0;
            }
            let exponent = (significand.ilog2().cast_signed() + scale + BIAS).max(1);
            let shift = exponent - BIAS - FRACTION.cast_signed() - scale;
            let rounded = if shift > 0 {
                let shift = shift.cast_unsigned();
                if shift >= 128 {
                    return 0;
                }
                let kept = significand >> shift;
                let halfway = 1_u128 << (shift - 1);
                let lost = significand - (kept << shift);
                kept + u128::from(lost > halfway || (lost == halfway && kept & 1 != 0))
            } else {
                significand << shift.unsigned_abs()
            };
            // Adding the leading bit also handles a carry into the next exponent.
            (u64::from((exponent - 1).cast_unsigned()) << FRACTION)
                + u64::try_from(rounded).unwrap_or_default()
        }

        pub(crate) fn integer(value: u32) -> u64 {
            Self::pack(u128::from(value), 0)
        }

        pub(crate) fn whole(bits: u64) -> i32 {
            let (mantissa, scale) = Self::parts(bits);
            let value = if scale < 0 {
                mantissa
                    .checked_shr(scale.unsigned_abs())
                    .unwrap_or_default()
            } else {
                mantissa
                    .checked_shl(scale.cast_unsigned())
                    .unwrap_or(u128::MAX)
            };
            i32::try_from(value).unwrap_or(i32::MAX)
        }

        pub(crate) fn combine(left: u64, right: u64, subtract: bool) -> u64 {
            if subtract && left <= right {
                return 0;
            }
            let (large, small) = (left.max(right), left.min(right));
            if small == 0 {
                return large;
            }
            let (high, high_scale) = Self::parts(large);
            let (low, low_scale) = Self::parts(small);
            let gap = (high_scale - low_scale).cast_unsigned();
            // Even at a power-of-two boundary this is below half a step.
            if gap > FRACTION + 2 {
                return large;
            }
            let aligned = high << gap;
            Self::pack(
                if subtract {
                    aligned - low
                } else {
                    aligned + low
                },
                low_scale,
            )
        }
    }

    impl Single {
        pub(crate) fn from_int(value: i32) -> u32 {
            u32::try_from(Self::integer(value.max(0).cast_unsigned())).unwrap_or_default()
        }

        pub(crate) fn ratio(numerator: u32, denominator: u32) -> u32 {
            Self::scaled_ratio(u128::from(numerator), denominator, 0)
        }

        pub(crate) fn divide_by_int(bits: u32, denominator: u32) -> u32 {
            let (mantissa, scale) = Self::parts(u64::from(bits));
            Self::scaled_ratio(mantissa, denominator, scale)
        }

        fn scaled_ratio(numerator: u128, denominator: u32, scale: i32) -> u32 {
            // The quotient retains at least 32 significant bits for nonzero
            // inputs. Fold any nonzero tail into its low bit for halfway cases.
            let dividend = numerator << 64;
            let divisor = u128::from(denominator);
            let quotient = (dividend / divisor) | u128::from(!dividend.is_multiple_of(divisor));
            u32::try_from(Self::pack(quotient, scale - 64)).unwrap_or_default()
        }

        pub(crate) fn multiply(left: u32, right: u32) -> u32 {
            let (a, ea) = Self::parts(u64::from(left));
            let (b, eb) = Self::parts(u64::from(right));
            u32::try_from(Self::pack(a * b, ea + eb)).unwrap_or_default()
        }

        pub(crate) fn add(bits: u32, delta: u32) -> u32 {
            u32::try_from(Self::combine(
                u64::from(bits),
                u64::from(delta & 0x7fff_ffff),
                delta >> 31 != 0,
            ))
            .unwrap_or_default()
        }

        pub(crate) fn scaled_double(bits: u32, factor: u32) -> u64 {
            let (mantissa, scale) = Self::parts(u64::from(bits));
            Double::pack(mantissa * u128::from(factor), scale)
        }

        pub(crate) fn fractional_units(bits: u32) -> i64 {
            let (mantissa, scale) = Self::parts(u64::from(bits));
            if scale >= 0 {
                return 0;
            }
            let units = mantissa * u128::from(super::FRACTIONAL_SCALE);
            let scaled = units.checked_shr(scale.unsigned_abs()).unwrap_or_default();
            i64::try_from(scaled).unwrap_or_default() % super::FRACTIONAL_ACCUM_UNIT
        }
    }
}

use precision::Single;

/// Independent runtime state of one destructible Modular Spider mounting slot (`0..6`).
#[derive(Copy, Clone, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ModularSlotState {
    /// Installed module archetype (`ModularSlotKind::Empty` when unoccupied).
    pub kind: ModularSlotKind,
    /// Current module hull HP (reverts to `Empty` when reduced to `<= 0`).
    pub hp: i32,
    /// Maximum module hull HP.
    pub max_hp: i32,
    /// Total cumulative credits invested in this slot (for `50%` Reclaim Slot refunds).
    pub paid_cost: i32,
    /// Fractional self-regeneration accumulator (`0.2 HP/tick` = `12 HP/s`).
    pub hp_heal_accum: i64,
}

impl Default for ModularSlotState {
    fn default() -> Self {
        Self::empty()
    }
}

impl ModularSlotState {
    /// Creates an unoccupied mounting slot (`Empty`, `3000 HP`).
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            kind: ModularSlotKind::Empty,
            hp: 3_000,
            max_hp: 3_000,
            paid_cost: 0,
            hp_heal_accum: 0,
        }
    }

    /// Creates a freshly installed slot of `kind` with `paid_cost` credits invested.
    #[must_use]
    pub const fn installed(kind: ModularSlotKind, paid_cost: i32) -> Self {
        let max_hp = kind.max_hp();
        Self {
            kind,
            hp: max_hp,
            max_hp,
            paid_cost,
            hp_heal_accum: 0,
        }
    }

    /// Returns `true` if this slot is occupied by an active module.
    #[must_use]
    pub const fn is_occupied(&self) -> bool {
        !matches!(self.kind, ModularSlotKind::Empty)
    }
}

/// Queued operation in a Modular Spider child attachment's unified work queue (`S02`/`S04`).
#[derive(Copy, Clone, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum ModularSlotQueueKind {
    /// Timed upgrade to a T2/branch archetype.
    Upgrade(ModularSlotKind),
    /// Timed Anti-Nuke interceptor construction (`0.0007` per update).
    BuildInterceptor,
    /// Timed 3-second (`180`-update) slot reclaim.
    Reclaim,
    /// Zero-time high-priority Anti-Nuke online/offline toggle (flag 1).
    ToggleAntiNuke,
}

impl ModularSlotQueueKind {
    /// Returns `true` for high-priority queue actions inserted ahead of ordinary work.
    #[must_use]
    pub const fn is_priority(self) -> bool {
        matches!(self, Self::ToggleAntiNuke)
    }

    /// Returns `true` when the player may cancel this queued entry directly.
    #[must_use]
    pub const fn is_cancelable(self) -> bool {
        !matches!(self, Self::ToggleAntiNuke)
    }

    /// Binary32 per-update progress increment for timed work items.
    #[must_use]
    pub const fn progress_rate_f32(self) -> f32 {
        match self {
            Self::Upgrade(ModularSlotKind::FabricatorT2) => 1.0_f32 / (8.0_f32 * 60.0_f32),
            Self::Upgrade(_) => 1.0_f32 / (16.0_f32 * 60.0_f32),
            Self::BuildInterceptor => 0.0007_f32,
            Self::Reclaim => 1.0_f32 / 180.0_f32,
            Self::ToggleAntiNuke => 1.0_f32,
        }
    }

    /// Nominal duration in `60 Hz` ticks for UI progress projections.
    #[must_use]
    pub const fn nominal_ticks(self) -> u16 {
        match self {
            Self::Upgrade(ModularSlotKind::FabricatorT2) => 480,
            Self::Upgrade(_) => 961,
            Self::BuildInterceptor => 1_429,
            Self::Reclaim => ModularSlotKind::RECLAIM_TICKS,
            Self::ToggleAntiNuke => 1,
        }
    }
}

/// Pending Blink destination queued on an installing Modular Spider Blink socket (`B02`).
#[derive(Copy, Clone, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct QueuedModularBlink {
    /// Clamped destination coordinate persisted until installation completes.
    pub target: Vec2Fx,
    /// Resolved Blink ability ID used to start the parent cast and child cooldown.
    pub ability_id: rw_types::AbilityId,
}

/// One ordered entry in a Modular Spider child's unified work queue (`S04`).
#[derive(Copy, Clone, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ModularSlotQueueItem {
    /// Operation kind.
    pub kind: ModularSlotQueueKind,
    /// Upfront credits paid when queued (refunded once if cancelled, never on reclaim).
    pub paid_credits: i32,
    /// Saved binary32 progress (`0.0..=1.0`), preserved across priority preemption (`S02`).
    pub progress_bits: u32,
}

/// Independent child-attachment runtime state for one Modular Spider slot (`0..6`; `S01`–`S13`).
#[derive(Clone, Debug, Default, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ModularSlotChild {
    /// Binary32 fractional self-build progress (`0.0..=1.0`, `+0.001_f32` per update; `S05`).
    pub build_fraction_bits: u32,
    /// Binary32 generation timer (`1.0` on install, frozen while incomplete, `40.0` cadence; `S05`).
    pub income_timer_bits: u32,
    /// Child-local wildcard action cooldown expiry in `sim_clock_ms` (`expiry > sim_clock_ms`; `S03`).
    pub cooldown_until_ms: i32,
    /// Unified ordered work queue (`Upgrade`, `BuildInterceptor`, `Reclaim`, `ToggleAntiNuke`, `Blink`; `S04`/`B02`).
    pub work_queue: Vec<ModularSlotQueueItem>,
    /// Per-child stored Anti-Nuke interceptors (`0..=12`; `S02`/`S04`/`S08`).
    pub stored_interceptors: u16,
    /// Per-child Anti-Nuke disabled flag (flag 1: `true` = offline, `false` = online; `S02`).
    pub anti_nuke_disabled: bool,
    /// Per-child Laser Defense energy in micro-units (`max 1_000_000`, `regen 300`, `shot 50_000`; `S02`).
    pub laser_energy_micros: i64,
    /// Per-child Laser Defense shot cooldown in ticks.
    pub laser_cooldown: u32,
    /// Per-child Laser Defense beam active visual ticks.
    pub laser_active_ticks: u8,
    /// Per-child Laser Defense full-recharge lockout flag.
    pub laser_recharging_to_full: bool,
    /// Deferred `tookDamage` module kind recorded during damage and flushed after object updates (`S12`).
    pub took_damage_kind: Option<ModularSlotKind>,
    /// Pending Blink activation queued while this Blink socket is still installing (`B02`).
    pub queued_blink: Option<QueuedModularBlink>,
    /// Per-child 30 s Blink action cooldown expiry in `sim_clock_ms` (`B02`).
    pub blink_cooldown_until_ms: i32,
    /// Persistent per-child auto-trigger cooldown in ticks (`60` after firing, frozen while
    /// incomplete or empty; never cleared across slot conversions; `A01`).
    pub auto_trigger_cooldown: u16,
    /// Set on the `Install(ShieldGen)` command tick so the child runs its post-conversion
    /// auto-trigger check on that same update (`A01`).
    pub install_auto_trigger_pending: bool,
    /// Child attachment's own primary target (`A06`/`I10`).
    pub target: Option<UnitId>,
    /// Optional target attachment socket on [`Self::target`] (`A06`/`I10`).
    pub target_slot: Option<u8>,
    /// Child attachment's independent target scan countdown (`20 + x_px%5 + y_px%5`; `A06`/`I10`).
    pub scan_ticks: u8,
    /// Child attachment's independent turret target assignment countdown (`A06`/`I10`).
    pub assign_ticks: u8,
    /// Binary32 idle-sweep phase timer (`I10`).
    pub idle_sweep_timer_bits: u32,
    /// Binary32 idle-sweep signed angle offset target (`±angle` or `±inf` once reached; `I10`).
    pub idle_sweep_offset_bits: u32,
    /// Turret idle-recenter lock timer (`70` while engaging, decrements to `0` before idle sweep; `I10`).
    pub turret_lock_ticks: i16,
}

impl ModularSlotChild {
    /// Creates a default empty child slot in a `const` context.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            build_fraction_bits: 0,
            income_timer_bits: 0,
            cooldown_until_ms: 0,
            work_queue: Vec::new(),
            stored_interceptors: 0,
            anti_nuke_disabled: false,
            laser_energy_micros: 0,
            laser_cooldown: 0,
            laser_active_ticks: 0,
            laser_recharging_to_full: false,
            took_damage_kind: None,
            queued_blink: None,
            blink_cooldown_until_ms: 0,
            auto_trigger_cooldown: 0,
            install_auto_trigger_pending: false,
            target: None,
            target_slot: None,
            scan_ticks: 0,
            assign_ticks: 0,
            idle_sweep_timer_bits: 0,
            idle_sweep_offset_bits: 0,
            turret_lock_ticks: 0,
        }
    }

    /// Clears transient per-module queue, capacitor, targeting, and sweep state when a slot is
    /// emptied or freshly installed, while preserving cross-conversion cooldowns
    /// (`cooldown_until_ms`, `blink_cooldown_until_ms`, `auto_trigger_cooldown`).
    pub fn reset_module_runtime_state(&mut self) {
        self.build_fraction_bits = 0;
        self.income_timer_bits = 0;
        self.work_queue.clear();
        self.laser_energy_micros = 0;
        self.laser_cooldown = 0;
        self.laser_active_ticks = 0;
        self.laser_recharging_to_full = false;
        self.queued_blink = None;
        self.install_auto_trigger_pending = false;
        self.target = None;
        self.target_slot = None;
        self.scan_ticks = 0;
        self.assign_ticks = 0;
        self.idle_sweep_timer_bits = 0;
        self.idle_sweep_offset_bits = 0;
        self.turret_lock_ticks = 0;
    }
}

/// Authoritative quote describing one available or blocked action on a Modular Spider slot (`S01`).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct ModularSlotActionQuote {
    /// Action represented by this quote.
    pub action: rw_types::ModularSlotAction,
    /// Upfront credit debit required to enqueue/execute (`0` for reclaim/cancel/toggle).
    pub debit: i32,
    /// Credit payout returned on completion or immediate cancellation (`0` if none).
    pub refund: i32,
    /// Nominal execution duration in `60 Hz` ticks (`0` for immediate cancel).
    pub duration_ticks: u16,
    /// `true` when currently eligible given slot lifecycle, queue, credits, nukes, and cooldown.
    pub available: bool,
}

/// Pending timed operation on a completed Modular Spider slot.
#[derive(Copy, Clone, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum ModularSlotPendingAction {
    /// Timed T2/branch module upgrade (`480` ticks for Fabricator T2, `960` ticks for weapons).
    Upgrade(ModularSlotKind),
    /// Timed `180`-tick (`3.0 s`) reclaim of a completed slot.
    Reclaim,
}

/// Runtime construction and action queue progress for a Modular Spider mounting slot (`0..6`).
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ModularSlotWork {
    /// `true` once the installed module has finished its self-build.
    pub completed: bool,
    /// Accumulated self-build ticks (`0..=1_001` while `!completed`).
    pub build_progress_ticks: u16,
    /// Active timed upgrade or reclaim queued on this slot.
    pub pending_action: Option<ModularSlotPendingAction>,
    /// Accumulated ticks on `pending_action`.
    pub action_progress_ticks: u16,
    /// Total ticks required to finish `pending_action`.
    pub action_total_ticks: u16,
    /// Upfront credits paid for `pending_action`.
    pub action_paid_credits: i32,
    /// `true` on the command tick so progress stays `0` until the following simulation tick.
    pub just_started: bool,
}

impl ModularSlotWork {
    /// Creates an empty/idle slot work state.
    #[must_use]
    pub const fn idle() -> Self {
        Self {
            completed: false,
            build_progress_ticks: 0,
            pending_action: None,
            action_progress_ticks: 0,
            action_total_ticks: 0,
            action_paid_credits: 0,
            just_started: false,
        }
    }

    /// Creates a freshly installed slot work state that stays at `0` progress on its command tick.
    #[must_use]
    pub const fn starting() -> Self {
        Self {
            completed: false,
            build_progress_ticks: 0,
            pending_action: None,
            action_progress_ticks: 0,
            action_total_ticks: 0,
            action_paid_credits: 0,
            just_started: true,
        }
    }

    /// Creates a completed, idle slot work state.
    #[must_use]
    pub const fn completed() -> Self {
        Self {
            completed: true,
            build_progress_ticks: ModularSlotKind::SELF_BUILD_TICKS,
            pending_action: None,
            action_progress_ticks: 0,
            action_total_ticks: 0,
            action_paid_credits: 0,
            just_started: false,
        }
    }
}

/// Alias for an individual queued unit order inside a unit's Shift waypoint chain.
pub type QueuedOrder = UnitOrder;

/// A weapon stream owned by a persistent chassis attachment.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct AttachmentState {
    /// Creation order in the same sequence as units and projectiles.
    pub creation_seq: u64,
    /// Discharge and scatter draws made by this attachment.
    pub rng_counter: i32,
    /// Advances on installation, never on conversion of a surviving child.
    pub generation: u32,
}

/// A committed mount release. Waiting rounds have no projectile identity or flight age.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct PendingRelease {
    /// Updates until this emitter fires, including preparation and traverse.
    pub remaining_ticks: u32,
    /// Index of the individual emitter within the volley.
    pub emitter: u8,
    /// Target handle, including its generation.
    pub target: UnitId,
    /// Optional attachment on the target.
    pub target_slot: Option<u8>,
    pub(crate) aim_offset: Vec2Fx,
    pub(crate) lock: Option<crate::combat::WeaponDraw>,
    pub(crate) beam_life: u32,
    /// Whether this release's shot energy cost was already committed atomically at trigger time.
    pub(crate) energy_already_debited: bool,
    /// Alternating barrel parity latched when the firing cycle committed (`P1-17`).
    pub(crate) latched_barrel_odd: bool,
}

/// Active runtime state of a mounted hierarchical turret.
#[derive(Clone, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct TurretState {
    /// Weapon prototype mounted on this turret.
    pub weapon_id: WeaponId,
    /// Angle relative to parent (chassis or parent turret).
    pub local_angle: AngleFx,
    /// Cached world-space turret orientation.
    pub world_angle: AngleFx,
    /// Precise world-space orientation in binary32 degrees.
    pub world_angle_f32_bits: u32,
    /// Whether the precise orientation has been initialized.
    pub has_precise_angle: bool,
    /// Cached world-space turret pivot position.
    pub world_pos: Vec2Fx,
    /// Remaining ticks until next shot is allowed.
    pub reload_remaining: u32,
    /// Lossless binary32 remaining reload countdown (`G34`/`G55`).
    pub reload_remaining_f32_bits: u32,
    /// Accumulated warmup ticks (for pre-fire spin-up).
    pub warmup_progress: u16,
    /// Lossless binary32 warmup / retained charge (`G24`).
    pub warmup_f32_bits: u32,
    /// Lossless binary32 turret angular velocity in deg/tick (`G05`/`G33`).
    pub yaw_vel_f32_bits: u32,
    /// Idle recenter cooldown ticks raised on reverse-gear transitions (`M07`, tracked
    /// independently so reverse-gear transitions never delay weapon firing reload).
    pub idle_recenter_ticks: u16,
    /// Initial reload delay + transfer installed when recoil began (binary32 bits).
    pub recoil_delay_f32_bits: u32,
    /// Alternating odd-shot parity flag toggled on dispatch (`G32`).
    pub barrel_odd: bool,
    /// Gradual fire-rate ramp stage (`0..=6` for HUD telemetry).
    pub ramp_stage: u8,
    /// Deterministic `mod 100` fractional accumulator for RW `warmupCallDownRate` cooldown decay.
    pub ramp_decay_ticks: u16,
    /// Continuous RW `warmupNoReset` spin-up charge (`0..=200` ticks, decays `1/tick` when not firing).
    pub ramp_warmup_ticks: u16,
    /// Current visual/kinematic barrel recoil displacement.
    pub recoil_offset: Fixed,
    /// Barrel kickback intensity percentage (`0..=100`, peaks at `100` on fire and decays each tick).
    pub recoil_pct: u8,
    /// Physical attachment owning this mount, if separate from the chassis.
    pub attachment: Option<u8>,
    /// Shots scheduled by this mount that have yet to launch.
    pub pending_releases: Vec<PendingRelease>,
    pub(crate) aim_lock: Option<(UnitId, Option<u8>, crate::combat::WeaponDraw)>,
    /// Updates until a tracked order can be reassigned to a compatible mount.
    pub(crate) assignment_ticks: u8,
    /// Ground aim error held from acquisition to discharge, then redrawn.
    pub aim_offset: Vec2Fx,
    /// Optional per-mount override of the default 0.6 radius spread.
    pub(crate) aim_spread: Option<u32>,
    /// Initial age and age at full damage, in updates. A zero duration
    /// applies the full damage rate immediately.
    pub beam_ramp: Option<(u32, u32)>,
    /// Currently acquired enemy target handle.
    pub target: Option<UnitId>,
    /// Attachment on the tracked unit, or the chassis when absent.
    pub target_slot: Option<u8>,
    /// Generational handle of the mount's most recently reused live beam projectile (`P1-15`).
    pub last_beam_proj: Option<rw_types::ProjectileId>,
    /// Non-modular idle sweep timer in ticks (binary32 bits; `CB-010`).
    pub idle_sweep_timer_bits: u32,
    /// Non-modular idle sweep target angle offset in degrees (binary32 bits; `CB-010`).
    pub idle_sweep_offset_bits: u32,
}

impl TurretState {
    /// Installed attachments retain their socket even if the active weapon list is packed.
    pub(crate) fn socket(&self, index: usize) -> usize {
        self.attachment.map_or(index, usize::from)
    }

    /// Resolves the live world angle in signed binary32 degrees, honoring `has_precise_angle`
    /// while detecting external packed-angle resets (`CB-045`).
    #[inline]
    pub(crate) fn resolve_live_deg(&self, parent_angle: AngleFx) -> f32 {
        let local_world = AngleFx::from_raw(
            parent_angle
                .to_raw()
                .wrapping_add(self.local_angle.to_raw()),
        );
        if self.has_precise_angle {
            let precise = f32::from_bits(self.world_angle_f32_bits);
            if local_world == self.world_angle
                && self.world_angle != crate::combat::angle_bin(precise)
            {
                crate::combat::degrees(local_world)
            } else {
                precise
            }
        } else {
            crate::combat::degrees(self.world_angle)
        }
    }

    pub(crate) fn preparing(&self) -> bool {
        self.pending_releases
            .iter()
            .any(|release| release.emitter == 0)
    }

    pub(crate) fn new(
        weapon_id: WeaponId,
        local_angle: AngleFx,
        heading: AngleFx,
        world_pos: Vec2Fx,
    ) -> Self {
        Self {
            weapon_id,
            local_angle,
            world_angle: AngleFx::from_raw(heading.to_raw().wrapping_add(local_angle.to_raw())),
            world_angle_f32_bits: 0,
            has_precise_angle: false,
            world_pos,
            reload_remaining: 0,
            reload_remaining_f32_bits: 0,
            warmup_progress: 0,
            warmup_f32_bits: 0,
            yaw_vel_f32_bits: 0,
            idle_recenter_ticks: 0,
            recoil_delay_f32_bits: 0,
            barrel_odd: false,
            ramp_stage: 0,
            ramp_decay_ticks: 0,
            ramp_warmup_ticks: 0,
            recoil_offset: Fixed::ZERO,
            recoil_pct: 0,
            attachment: None,
            pending_releases: Vec::new(),
            aim_lock: None,
            assignment_ticks: 0,
            aim_offset: Vec2Fx::ZERO,
            aim_spread: None,
            beam_ramp: None,
            target: None,
            target_slot: None,
            last_beam_proj: None,
            idle_sweep_timer_bits: 0,
            idle_sweep_offset_bits: 0,
        }
    }
}

/// A reclaim command authorizes work on one object, including while queued.
/// The arena generation prevents a replacement from inheriting an old order.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum ReclaimTarget {
    /// Salvage the remaining credits from a wreck.
    Wreck(crate::WreckId),
    /// Mine a neutral resource deposit.
    Deposit(UnitId),
    /// Dismantle a controlled live unit or structure.
    Structure(UnitId),
}

/// Zero-dependency inline small-buffer waypoint queue (`PERF-2`).
///
/// Stores up to 2 [`Vec2Fx`] waypoints inline with zero heap allocation (`24` bytes total,
/// matching `Vec<Vec2Fx>`'s inline size) and spills to a boxed `Vec<Vec2Fx>` only for `> 2`
/// waypoints. Serializes and deserializes wire-identically to `Vec<Vec2Fx>`.
#[derive(Debug)]
pub enum WaypointQueue {
    /// Inline storage for `0..=2` waypoints (`len <= 2`).
    Inline {
        /// Active waypoint count (`0`, `1`, or `2`).
        len: u8,
        /// Inline waypoint slots; indices `0..len` are active.
        items: [Vec2Fx; 2],
    },
    /// Spilled heap storage for `> 2` waypoints (boxed to keep inline enum size at `24` bytes).
    Heap(Box<Vec<Vec2Fx>>),
}

impl WaypointQueue {
    /// Creates an empty inline waypoint queue with zero heap allocation.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self::Inline {
            len: 0,
            items: [Vec2Fx::ZERO; 2],
        }
    }

    /// Creates an inline single-waypoint queue with zero heap allocation.
    #[inline]
    #[must_use]
    pub const fn single(wp: Vec2Fx) -> Self {
        Self::Inline {
            len: 1,
            items: [wp, Vec2Fx::ZERO],
        }
    }

    /// Creates an inline two-waypoint queue with zero heap allocation.
    #[inline]
    #[must_use]
    pub const fn pair(a: Vec2Fx, b: Vec2Fx) -> Self {
        Self::Inline {
            len: 2,
            items: [a, b],
        }
    }

    /// Constructs a [`WaypointQueue`] from a `Vec<Vec2Fx>`, keeping `<= 2` items inline.
    #[inline]
    #[must_use]
    pub fn from_vec(v: Vec<Vec2Fx>) -> Self {
        match v.as_slice() {
            [] => Self::new(),
            [a] => Self::single(*a),
            [a, b] => Self::pair(*a, *b),
            _ => Self::Heap(Box::new(v)),
        }
    }

    /// Constructs a [`WaypointQueue`] from a slice, keeping `<= 2` items inline.
    #[inline]
    #[must_use]
    pub fn from_slice(slice: &[Vec2Fx]) -> Self {
        match slice {
            [] => Self::new(),
            [a] => Self::single(*a),
            [a, b] => Self::pair(*a, *b),
            _ => Self::Heap(Box::new(slice.to_vec())),
        }
    }

    /// Returns `true` when waypoints are stored inline without a heap allocation.
    #[inline]
    #[must_use]
    pub const fn is_inline(&self) -> bool {
        matches!(self, Self::Inline { .. })
    }

    /// Borrows the active waypoints as a contiguous slice.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[Vec2Fx] {
        match self {
            Self::Inline { len, items } => {
                let n = usize::from(*len).min(2);
                &items[..n]
            }
            Self::Heap(v) => v.as_slice(),
        }
    }

    /// Mutably borrows the active waypoints as a contiguous slice.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [Vec2Fx] {
        match self {
            Self::Inline { len, items } => {
                let n = usize::from(*len).min(2);
                &mut items[..n]
            }
            Self::Heap(v) => v.as_mut_slice(),
        }
    }

    /// Replaces the queue contents from `slice`, keeping `<= 2` elements inline.
    #[inline]
    pub fn replace_from_slice(&mut self, slice: &[Vec2Fx]) {
        match slice {
            [] => *self = Self::new(),
            [a] => *self = Self::single(*a),
            [a, b] => *self = Self::pair(*a, *b),
            _ => match self {
                Self::Heap(v) => {
                    v.clear();
                    v.extend_from_slice(slice);
                }
                Self::Inline { .. } => {
                    *self = Self::Heap(Box::new(slice.to_vec()));
                }
            },
        }
    }

    /// Appends a waypoint, spilling to the heap only when length exceeds 2.
    #[inline]
    pub fn push(&mut self, wp: Vec2Fx) {
        match self {
            Self::Inline { len, items } => match *len {
                0 => {
                    items[0] = wp;
                    *len = 1;
                }
                1 => {
                    items[1] = wp;
                    *len = 2;
                }
                _ => {
                    *self = Self::Heap(Box::new(vec![items[0], items[1], wp]));
                }
            },
            Self::Heap(v) => v.push(wp),
        }
    }

    /// Clears all waypoints and releases any heap buffer.
    #[inline]
    pub fn clear(&mut self) {
        *self = Self::new();
    }

    /// Inserts `wp` at `index` (clamped to `0..=len`), keeping `<= 2` items inline.
    #[inline]
    pub fn insert(&mut self, index: usize, wp: Vec2Fx) {
        match self {
            Self::Inline { len, items } => match *len {
                0 => {
                    items[0] = wp;
                    *len = 1;
                }
                1 => {
                    if index == 0 {
                        items[1] = items[0];
                        items[0] = wp;
                    } else {
                        items[1] = wp;
                    }
                    *len = 2;
                }
                _ => {
                    let mut v = Vec::with_capacity(4);
                    v.push(items[0]);
                    v.push(items[1]);
                    v.insert(index.min(2), wp);
                    *self = Self::Heap(Box::new(v));
                }
            },
            Self::Heap(v) => {
                let idx = index.min(v.len());
                v.insert(idx, wp);
            }
        }
    }

    /// Removes and returns the waypoint at `index` (returning `None` if out of bounds).
    #[inline]
    pub fn remove(&mut self, index: usize) -> Option<Vec2Fx> {
        match self {
            Self::Inline { len, items } => {
                let n = usize::from(*len).min(2);
                if index >= n {
                    return None;
                }
                let removed = items[index];
                if index == 0 && n == 2 {
                    items[0] = items[1];
                }
                *len = u8::try_from(n - 1).unwrap_or(0);
                Some(removed)
            }
            Self::Heap(v) => {
                if index >= v.len() {
                    return None;
                }
                let removed = v.remove(index);
                self.demote_if_small();
                Some(removed)
            }
        }
    }

    /// Removes the specified range of waypoints (clamped safely to `0..=len`).
    #[inline]
    pub fn drain<R: core::ops::RangeBounds<usize>>(&mut self, range: R) {
        let len = self.len();
        let (start, end) = Self::resolve_range(range, len);
        if start >= end {
            return;
        }
        match self {
            Self::Inline {
                len: cur_len,
                items,
            } => {
                let n = usize::from(*cur_len).min(2);
                let removed = end - start;
                let tail = n - end;
                if tail > 0 {
                    items[start] = items[end];
                }
                *cur_len = u8::try_from(n - removed).unwrap_or(0);
            }
            Self::Heap(v) => {
                v.drain(start..end);
                self.demote_if_small();
            }
        }
    }

    /// Replaces `range` with elements yielded by `replace_with`, demoting back to inline
    /// when the resulting length is `<= 2`.
    pub fn splice<R, I>(&mut self, range: R, replace_with: I)
    where
        R: core::ops::RangeBounds<usize>,
        I: IntoIterator<Item = Vec2Fx>,
    {
        let len = self.len();
        let (start, end) = Self::resolve_range(range, len);
        let mut iter = replace_with.into_iter();
        // Fast zero-allocation path when staying inline (`Inline` -> `Inline`, total <= 2).
        if let Self::Inline {
            len: cur_len,
            items,
        } = self
        {
            let n = usize::from(*cur_len).min(2);
            let removed = end - start;
            let remaining = n - removed;
            if remaining <= 2 {
                let first_rep = iter.next();
                let second_rep = iter.next();
                let third_rep = iter.next();
                let rep_count = usize::from(first_rep.is_some())
                    + usize::from(second_rep.is_some())
                    + usize::from(third_rep.is_some());
                if third_rep.is_none() && remaining + rep_count <= 2 {
                    let mut out = [Vec2Fx::ZERO; 2];
                    let mut out_len = 0_usize;
                    for &wp in &items[..start] {
                        out[out_len] = wp;
                        out_len += 1;
                    }
                    if let Some(wp) = first_rep {
                        out[out_len] = wp;
                        out_len += 1;
                    }
                    if let Some(wp) = second_rep {
                        out[out_len] = wp;
                        out_len += 1;
                    }
                    for &wp in &items[end..n] {
                        out[out_len] = wp;
                        out_len += 1;
                    }
                    *items = out;
                    *cur_len = u8::try_from(out_len).unwrap_or(0);
                    return;
                }
                let mut v = Vec::with_capacity(remaining + rep_count + iter.size_hint().0);
                v.extend_from_slice(&items[..start]);
                if let Some(wp) = first_rep {
                    v.push(wp);
                }
                if let Some(wp) = second_rep {
                    v.push(wp);
                }
                if let Some(wp) = third_rep {
                    v.push(wp);
                }
                v.extend(iter);
                v.extend_from_slice(&items[end..n]);
                *self = Self::from_vec(v);
                return;
            }
        }
        match self {
            Self::Heap(v) => {
                v.splice(start..end, iter);
                self.demote_if_small();
            }
            Self::Inline { .. } => {
                let mut v = self.as_slice().to_vec();
                v.splice(start..end, iter);
                *self = Self::from_vec(v);
            }
        }
    }

    #[inline]
    fn resolve_range<R: core::ops::RangeBounds<usize>>(range: R, len: usize) -> (usize, usize) {
        let start = match range.start_bound() {
            core::ops::Bound::Included(&s) => s.min(len),
            core::ops::Bound::Excluded(&s) => s.saturating_add(1).min(len),
            core::ops::Bound::Unbounded => 0,
        };
        let end = match range.end_bound() {
            core::ops::Bound::Included(&e) => e.saturating_add(1).min(len),
            core::ops::Bound::Excluded(&e) => e.min(len),
            core::ops::Bound::Unbounded => len,
        };
        (start, end.max(start))
    }

    #[inline]
    fn demote_if_small(&mut self) {
        if let Self::Heap(v) = self
            && v.len() <= 2
        {
            *self = match v.as_slice() {
                [] => Self::new(),
                [a] => Self::single(*a),
                [a, b] => Self::pair(*a, *b),
                _ => return,
            };
        }
    }
}

impl Default for WaypointQueue {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl Clone for WaypointQueue {
    #[inline]
    fn clone(&self) -> Self {
        match self {
            Self::Inline { len, items } => Self::Inline {
                len: *len,
                items: *items,
            },
            Self::Heap(v) => Self::from_slice(v.as_slice()),
        }
    }

    #[inline]
    fn clone_from(&mut self, source: &Self) {
        self.replace_from_slice(source.as_slice());
    }
}

impl PartialEq for WaypointQueue {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Eq for WaypointQueue {}

impl PartialEq<[Vec2Fx]> for WaypointQueue {
    #[inline]
    fn eq(&self, other: &[Vec2Fx]) -> bool {
        self.as_slice() == other
    }
}

impl PartialEq<&[Vec2Fx]> for WaypointQueue {
    #[inline]
    fn eq(&self, other: &&[Vec2Fx]) -> bool {
        self.as_slice() == *other
    }
}

impl<const N: usize> PartialEq<[Vec2Fx; N]> for WaypointQueue {
    #[inline]
    fn eq(&self, other: &[Vec2Fx; N]) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<const N: usize> PartialEq<&[Vec2Fx; N]> for WaypointQueue {
    #[inline]
    fn eq(&self, other: &&[Vec2Fx; N]) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl PartialEq<Vec<Vec2Fx>> for WaypointQueue {
    #[inline]
    fn eq(&self, other: &Vec<Vec2Fx>) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl core::ops::Deref for WaypointQueue {
    type Target = [Vec2Fx];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl core::ops::DerefMut for WaypointQueue {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.as_mut_slice()
    }
}

impl AsRef<[Vec2Fx]> for WaypointQueue {
    #[inline]
    fn as_ref(&self) -> &[Vec2Fx] {
        self.as_slice()
    }
}

impl From<Vec<Vec2Fx>> for WaypointQueue {
    #[inline]
    fn from(v: Vec<Vec2Fx>) -> Self {
        Self::from_vec(v)
    }
}

impl From<&[Vec2Fx]> for WaypointQueue {
    #[inline]
    fn from(slice: &[Vec2Fx]) -> Self {
        Self::from_slice(slice)
    }
}

impl From<[Vec2Fx; 1]> for WaypointQueue {
    #[inline]
    fn from(arr: [Vec2Fx; 1]) -> Self {
        Self::single(arr[0])
    }
}

impl From<[Vec2Fx; 2]> for WaypointQueue {
    #[inline]
    fn from(arr: [Vec2Fx; 2]) -> Self {
        Self::pair(arr[0], arr[1])
    }
}

impl FromIterator<Vec2Fx> for WaypointQueue {
    #[inline]
    fn from_iter<T: IntoIterator<Item = Vec2Fx>>(iter: T) -> Self {
        let mut q = Self::new();
        for wp in iter {
            q.push(wp);
        }
        q
    }
}

impl<'a> IntoIterator for &'a WaypointQueue {
    type Item = &'a Vec2Fx;
    type IntoIter = core::slice::Iter<'a, Vec2Fx>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

impl<'a> IntoIterator for &'a mut WaypointQueue {
    type Item = &'a mut Vec2Fx;
    type IntoIter = core::slice::IterMut<'a, Vec2Fx>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.as_mut_slice().iter_mut()
    }
}

impl serde::Serialize for WaypointQueue {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.as_slice().serialize(serializer)
    }
}

impl<'de> serde::Deserialize<'de> for WaypointQueue {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct WaypointQueueVisitor;

        impl<'de> serde::de::Visitor<'de> for WaypointQueueVisitor {
            type Value = WaypointQueue;

            fn expecting(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                formatter.write_str("a sequence of Vec2Fx waypoints")
            }

            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                let mut q = WaypointQueue::new();
                while let Some(wp) = seq.next_element::<Vec2Fx>()? {
                    q.push(wp);
                }
                Ok(q)
            }
        }

        deserializer.deserialize_seq(WaypointQueueVisitor)
    }
}

/// Active order executed by a mobile unit or builder.
#[derive(Clone, Debug, Default, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum UnitOrder {
    /// No active order; stand ready according to [`Stance`].
    #[default]
    Idle,
    /// Follow waypoints using `policy`, optionally bound to `order_id` for smooth `RefineRoute`.
    Move {
        /// Order identifier used by `RefineRoute`.
        order_id: Option<OrderId>,
        /// Remaining shared squad world-space waypoints.
        waypoints: WaypointQueue,
        /// Current waypoint index.
        waypoint_idx: usize,
        /// Per-unit formation offset applied at the terminal waypoint (allows squad flowfield sharing).
        formation_offset: Vec2Fx,
        /// Leader of a grouped order, including the leader's own handle.
        leader: Option<UnitId>,
        /// Tactical pathing policy.
        policy: RoutePolicy,
    },
    /// Attack-move along waypoints, engaging enemies within acquisition range.
    AttackMove {
        /// Order identifier used by `RefineRoute`.
        order_id: Option<OrderId>,
        /// Remaining shared squad world-space waypoints.
        waypoints: WaypointQueue,
        /// Current waypoint index.
        waypoint_idx: usize,
        /// Per-unit formation offset applied at the terminal waypoint (allows squad flowfield sharing).
        formation_offset: Vec2Fx,
        /// Leader of a grouped order, including the leader's own handle.
        leader: Option<UnitId>,
        /// Tactical pathing policy.
        policy: RoutePolicy,
    },
    /// Patrol continuously across ordered `waypoints` (ping-pong for 2 points, loop for 3+),
    /// engaging hostile targets encountered along the way and resuming patrol afterward.
    Patrol {
        /// Ordered patrol waypoints (`[origin, destination, ...]`).
        waypoints: Vec<Vec2Fx>,
        /// Active target waypoint index inside `waypoints`.
        waypoint_idx: usize,
    },
    /// Pursue and focus-fire a specific enemy unit.
    AttackTarget {
        /// Target enemy handle.
        target: UnitId,
    },
    /// Follow and protect a friendly unit (or repair/assist if builder).
    Guard {
        /// Guarded friendly handle.
        target: UnitId,
    },
    /// Move to and construct/assist a friendly structure under construction.
    Build {
        /// Target construction site handle.
        target: UnitId,
    },
    /// Queued construction blueprint not yet paid for until the builder arrives and begins work
    /// (supports the `15 s` low-credit wait before skipping).
    BuildBlueprint {
        /// Structure prototype to place.
        structure_type: UnitTypeId,
        /// Target grid placement tile.
        tile: TilePos,
        /// Accumulated ticks waiting for sufficient credits once at the site (`max 900` = `15 s`).
        wait_ticks: u16,
    },
    /// Move to and repair a damaged friendly unit or structure.
    Repair {
        /// Friendly target handle.
        target: UnitId,
    },
    /// Approach a reclaim point and work on the object selected at issue time.
    Reclaim {
        /// Clamped world-space command coordinate.
        point: Vec2Fx,
        /// Empty ground permits approach only, never later demolition.
        target: Option<ReclaimTarget>,
    },
    /// Move to a transport and embark into it.
    BoardTransport {
        /// Target friendly transport handle.
        transport: UnitId,
    },
    /// Carrier-issued order to move to a friendly passenger and embark them (`T14`).
    PickupPassenger {
        /// Target friendly passenger handle.
        passenger: UnitId,
    },
    /// Fly/move to `destination` and unload passengers safely.
    UnloadAt {
        /// Drop-zone coordinate.
        destination: Vec2Fx,
    },
    /// Follow one specific installation through motion and surviving upgrades.
    AttackAttachment {
        /// Enemy chassis.
        target: UnitId,
        /// Zero-based socket.
        slot: u8,
        /// Generation at issue time.
        generation: u32,
    },
}

/// Single queued unit or structure upgrade inside a factory/structure work queue.
#[derive(Copy, Clone, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ProductionItem {
    /// Prototype ID being constructed (or upgraded/reverted into when `is_upgrade == true`).
    pub unit_type: UnitTypeId,
    /// Credits paid upfront when queued (refunded 100% on cancel).
    pub paid_credits: i32,
    /// Whole build ticks for the progress display.
    pub progress_ticks: u32,
    /// Nominal build ticks at normal speed.
    pub total_ticks: u32,
    /// `true` when this queue entry represents a structure upgrade or revert action.
    pub is_upgrade: bool,
    /// Accumulated fraction of work as binary32 bits. Exact-duration orders use the tick counters.
    pub progress_bits: Option<u32>,
}

impl ProductionItem {
    /// Normalized progress for display, including any rounding accumulated across work ticks.
    #[must_use]
    #[expect(
        clippy::cast_precision_loss,
        reason = "display-only ratio of whole ticks"
    )]
    pub fn progress_fraction(&self) -> f32 {
        match self.progress_bits {
            Some(bits) => f32::from_bits(bits),
            None => self.progress_ticks as f32 / self.total_ticks.max(1) as f32,
        }
    }
}

/// In-progress structure upgrade state (e.g. Extractor T1 -> T2).
#[derive(Copy, Clone, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct UpgradeState {
    /// Target prototype ID upon completion.
    pub target_type: UnitTypeId,
    /// Credits paid upfront for the upgrade.
    pub paid_credits: i32,
    /// Accumulated upgrade ticks.
    pub progress_ticks: u32,
    /// Total ticks required to finish upgrading.
    pub total_ticks: u32,
}

/// Physical height is integrated in pixels to retain sub-tile precision during
/// the long approach to cruising altitude. A full hover cycle lasts 180 ticks.
#[derive(Clone, Copy, Debug, Default, serde::Serialize, serde::Deserialize)]
pub(crate) struct VerticalFlight {
    pub(crate) height_px: Fixed,
    pub(crate) height_bits: u32,
    pub(crate) fall_speed: Fixed,
    /// Lossless binary32 vertical fall velocity (`G35`: submerged-only dive acceleration `f`).
    pub(crate) fall_speed_bits: u32,
    pub(crate) phase: u8,
    pub(crate) idle_ticks: u8,
    /// Continuous phase in degrees for sinusoidal hover bobbing (`G07`: Landing Craft).
    pub(crate) bob_phase_deg_bits: u32,
    /// Pending final approach and time until a direct route can be refreshed.
    pub(crate) approach: Approach,
}

#[derive(Clone, Copy, Debug, Default, serde::Serialize, serde::Deserialize)]
pub(crate) struct Approach {
    pub(crate) refresh: u16,
    pub(crate) waypoint: bool,
    pub(crate) moving: bool,
}

impl VerticalFlight {
    pub(crate) fn at_altitude(altitude: Fixed) -> Self {
        Self {
            height_px: altitude * Fixed::from_int(20),
            height_bits: crate::pixel::pixels(altitude).to_bits(),
            ..Self::default()
        }
    }

    pub(crate) fn lift(
        &mut self,
        rules: crate::work::Lift,
        cruise: Fixed,
        move_req: bool,
        land_allowed: bool,
    ) -> Fixed {
        use crate::pixel::{direction_deg, fixed, pixels};
        self.phase = (self.phase + 1) % 180;
        let mut phase_deg = f32::from_bits(self.bob_phase_deg_bits) + 2.0_f32;
        if phase_deg > 360.0_f32 {
            phase_deg -= 360.0_f32;
        }
        self.bob_phase_deg_bits = phase_deg.to_bits();
        // G01/G06: Track idle settle ticks from movement intent regardless of terrain.
        self.idle_ticks = if move_req {
            0
        } else {
            self.idle_ticks.saturating_add(1)
        };
        let height = f32::from_bits(self.height_bits);
        let landing = land_allowed && !move_req && self.idle_ticks > 3;
        let target = if landing {
            2.0_f32
        } else {
            let wave = direction_deg(phase_deg)[1];
            pixels(cruise) + wave * rules.drift.unwrap_or(1.5_f32)
        };
        let gap = target - height;
        let mut rate = rules
            .speed
            .unwrap_or_else(|| (height - 2.0_f32).abs() * 0.05_f32 * 0.4_f32 + 0.2_f32);
        // G06: When flying (`!landing`), cap even authored lift speed by distance-scaled ceiling.
        if !landing {
            rate = rate.min(gap.abs() * 0.05_f32 * 0.3_f32 + 0.1_f32);
        }
        let next = if gap.abs() <= rate {
            target
        } else {
            height + rate.copysign(gap)
        };
        self.height_bits = next.to_bits();
        self.height_px = fixed(next);
        self.height_px / Fixed::from_int(20)
    }

    /// Advances custom submerged-only birth descent and underwater bobbing (`G35`).
    /// Returns `(depth_px_fixed, is_submerged)` where `is_submerged = (z <= -1.0)`.
    pub(crate) fn advance_submerge_bob(&mut self, bob: crate::work::SubmergeBob) -> (Fixed, bool) {
        use crate::pixel::{direction_deg, fixed};
        let mut z = f32::from_bits(self.height_bits);
        let floor = bob.target_px - bob.drift_px;
        if z < floor {
            z = (z + 0.2_f32).min(floor);
        }
        let mut goal = bob.target_px;
        if bob.drift_px != 0.0_f32 {
            let mut phase_deg = f32::from_bits(self.bob_phase_deg_bits) + 2.0_f32;
            if phase_deg > 360.0_f32 {
                phase_deg -= 360.0_f32;
            }
            self.bob_phase_deg_bits = phase_deg.to_bits();
            goal += direction_deg(phase_deg)[1] * bob.drift_px;
        }
        let base_rate = (z - 2.0_f32).abs() * 0.05_f32 * 0.4_f32 + 0.2_f32;
        let cap_rate = (z - goal).abs() * 0.05_f32 * 0.3_f32 + 0.1_f32;
        let rate = base_rate.min(cap_rate);
        let gap = goal - z;
        z = if gap.abs() <= rate {
            goal
        } else {
            z + rate.copysign(gap)
        };
        let mut fall = f32::from_bits(self.fall_speed_bits);
        let upper = bob.target_px + bob.drift_px + 1.0_f32;
        if z > upper {
            fall += bob.falling_accel;
            if z < 0.0_f32 {
                fall = fall.min(0.2_f32);
            }
            z -= fall;
            if z <= upper {
                z = z.max(bob.target_px + bob.drift_px);
                fall = 0.0_f32;
            }
        } else {
            fall = 0.0_f32;
        }
        self.height_bits = z.to_bits();
        self.height_px = fixed(z);
        self.fall_speed_bits = fall.to_bits();
        (self.height_px, z <= -1.0_f32)
    }

    /// Advances sinusoidal hover bobbing (`G07`: `phase += step`, wrap `> 360`, approach
    /// `unloading ? 0 : base + sin(phase) * amp` at `rate`).
    pub(crate) fn advance_hover_bob(
        &mut self,
        bob: crate::work::HoverBob,
        unloading: bool,
    ) -> Fixed {
        let mut phase = f32::from_bits(self.bob_phase_deg_bits) + bob.phase_step_deg;
        if phase > 360.0_f32 {
            phase -= 360.0_f32;
        }
        self.bob_phase_deg_bits = phase.to_bits();
        let target = if unloading {
            0.0_f32
        } else {
            let sin_val = crate::pixel::direction_deg(phase)[1];
            bob.base_px + sin_val * bob.amp_px
        };
        let height = f32::from_bits(self.height_bits);
        let gap = target - height;
        let next = if gap.abs() <= bob.rate_px {
            target
        } else {
            height + bob.rate_px.copysign(gap)
        };
        self.height_bits = next.to_bits();
        self.height_px = crate::pixel::fixed(next);
        self.height_px / Fixed::from_int(20)
    }

    fn drift(&mut self) -> Fixed {
        self.phase = (self.phase + 1) % 180;
        let sample = u16::try_from(u32::from(self.phase) * 8192 / 180).unwrap_or_default();
        AngleFx::from_raw(sample * 8 + 4).sin()
    }

    pub(crate) fn advance(
        &mut self,
        domain: MoveDomain,
        cruise_altitude: Fixed,
        settle: bool,
        deployed: bool,
    ) -> Fixed {
        let airborne = domain == MoveDomain::Air;
        self.idle_ticks = if airborne && settle {
            self.idle_ticks.saturating_add(1)
        } else {
            0
        };
        let default_rate = Fixed::from_ratio(1, 5)
            + (self.height_px - Fixed::TWO).saturating_abs() / Fixed::from_int(50);
        let cruise_px = cruise_altitude * Fixed::from_int(20);
        let (target, rate, ceiling, gravity) = match domain {
            MoveDomain::Air => {
                let cruise = (cruise_px + self.drift() * Fixed::from_ratio(3, 2)).max(Fixed::ZERO);
                let target = if self.idle_ticks > 3 {
                    Fixed::TWO
                } else {
                    cruise
                };
                (target, default_rate, Fixed::ZERO, Fixed::ZERO)
            }
            // The support carrier hovers at 5 ± 1 px and settles at 2 px when deployed.
            MoveDomain::Hover if deployed => (
                Fixed::TWO,
                Fixed::from_ratio(1, 25),
                Fixed::TWO,
                Fixed::from_ratio(1, 100),
            ),
            MoveDomain::Hover => (
                (cruise_px + self.drift()).max(Fixed::ZERO),
                Fixed::from_ratio(1, 50),
                cruise_px + Fixed::ONE,
                Fixed::from_ratio(3, 100),
            ),
            _ => (
                Fixed::ZERO,
                default_rate,
                Fixed::ZERO,
                Fixed::from_ratio(3, 100),
            ),
        };
        if domain == MoveDomain::Hover {
            let floor = if deployed {
                Fixed::TWO
            } else {
                (cruise_px - Fixed::ONE).max(Fixed::ZERO)
            };
            if self.height_px < floor {
                self.height_px = (self.height_px + Fixed::from_ratio(1, 5)).min(floor);
            }
        }
        let gap = target - self.height_px;
        let approach = Fixed::from_ratio(1, 10)
            + gap
                .saturating_abs()
                .mul_div(Fixed::from_int(3), Fixed::from_int(200));
        let step = if self.idle_ticks > 3 {
            rate
        } else {
            rate.min(approach)
        };
        self.height_px += gap.clamp(-step, step);
        // Switching to a lower form adds gravity until it reaches its new height.
        if !airborne && self.height_px > ceiling + Fixed::ONE {
            self.fall_speed += gravity;
            self.height_px = (self.height_px - self.fall_speed).max(ceiling);
        }
        if airborne || self.height_px <= ceiling + Fixed::ONE {
            self.fall_speed = Fixed::ZERO;
        }
        self.height_bits = crate::pixel::scalar(self.height_px).to_bits();
        self.height_px / Fixed::from_int(20)
    }
}

/// A silo preparing to fire a warhead at a fixed location.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct PendingNukeLaunch {
    /// Destination locked in when the launch order was issued.
    pub target: Vec2Fx,
    /// Preparation time remaining before the projectile is created.
    pub ticks_remaining: u16,
    /// Weapon selected by the launch order.
    pub weapon_id: WeaponId,
}

impl UnitOrder {
    /// Returns the formation leader for a grouped Move/AttackMove order, if any.
    #[must_use]
    pub const fn leader(&self) -> Option<UnitId> {
        match self {
            Self::Move { leader, .. } | Self::AttackMove { leader, .. } => *leader,
            _ => None,
        }
    }
}

/// Signed sub-coordinate residues. Each numerator is carried in the same
/// units as the next velocity sample, even when direction or speed changes.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub(crate) struct MotionRemainder {
    pub travel: [i32; 2],
    /// Tracked pixel coordinates and signed throttle, stored as binary32 bits.
    pub drive_pos: [u32; 2],
    pub throttle: u32,
    pub yaw: i32,
    pub lift: i32,
    /// Optional explicit signed heading angle in binary32 degrees preserving sign history (`M04`).
    pub signed_heading_bits: Option<u32>,
    /// Signed hull angular velocity in binary32 degrees per update (`M05`).
    pub yaw_vel_bits: u32,
    /// Desired movement bearing in binary32 degrees (`M05` / `M08`).
    pub move_dir_bits: u32,
    /// Binary32 velocity vector in pixels per update (`M15` / `M23`).
    pub vel_px_bits: [u32; 2],
    /// Whether reverse gear is currently engaged (`M07`).
    pub reversing: bool,
    /// Last unit contacted during physical separation (`M13`).
    pub last_contact_id: Option<UnitId>,
    /// Last standing tree index contacted during physical separation (`M13`).
    pub last_contact_tree: Option<usize>,
    /// Tick on which the last physical separation contact was recorded (`M13`, `RC5043`).
    pub last_contact_tick: Option<u64>,
}

/// Helper trait providing an immutable static all-default 6-slot array for [`LazySlotArray`].
pub trait LazySlotElement: Sized + Clone + PartialEq + 'static {
    /// Returns a shared static reference to an all-default 6-slot array without heap allocation.
    fn empty_array_ref() -> &'static [Self; 6];

    /// Constructs an owned all-default 6-slot array on first mutable access.
    fn default_array() -> [Self; 6];

    /// Returns `true` when every entry matches the static default array.
    fn is_all_default(arr: &[Self; 6]) -> bool {
        arr == Self::empty_array_ref()
    }
}

static EMPTY_MODULAR_SLOTS: [ModularSlotState; 6] = [ModularSlotState::empty(); 6];
static EMPTY_MODULAR_SLOT_WORK: [ModularSlotWork; 6] = [ModularSlotWork::idle(); 6];
static EMPTY_MODULAR_SLOT_CHILDREN: [ModularSlotChild; 6] =
    [const { ModularSlotChild::empty() }; 6];
static EMPTY_MODULAR_SLOT_TIMERS: [u16; 6] = [0; 6];
static EMPTY_MODULAR_HP_BITS: [u32; 6] = [0; 6];

impl LazySlotElement for ModularSlotState {
    #[inline]
    fn empty_array_ref() -> &'static [Self; 6] {
        &EMPTY_MODULAR_SLOTS
    }

    #[inline]
    fn default_array() -> [Self; 6] {
        [Self::empty(); 6]
    }
}

impl LazySlotElement for ModularSlotWork {
    #[inline]
    fn empty_array_ref() -> &'static [Self; 6] {
        &EMPTY_MODULAR_SLOT_WORK
    }

    #[inline]
    fn default_array() -> [Self; 6] {
        [Self::idle(); 6]
    }
}

impl LazySlotElement for ModularSlotChild {
    #[inline]
    fn empty_array_ref() -> &'static [Self; 6] {
        &EMPTY_MODULAR_SLOT_CHILDREN
    }

    #[inline]
    fn default_array() -> [Self; 6] {
        core::array::from_fn(|_| Self::empty())
    }
}

impl LazySlotElement for u16 {
    #[inline]
    fn empty_array_ref() -> &'static [Self; 6] {
        &EMPTY_MODULAR_SLOT_TIMERS
    }

    #[inline]
    fn default_array() -> [Self; 6] {
        [0; 6]
    }
}

impl LazySlotElement for u32 {
    #[inline]
    fn empty_array_ref() -> &'static [Self; 6] {
        &EMPTY_MODULAR_HP_BITS
    }

    #[inline]
    fn default_array() -> [Self; 6] {
        [0; 6]
    }
}

/// Lazily heap-boxed 6-slot Modular Spider array (`8` bytes inline on [`UnitState`]).
///
/// Read-only access returns a shared static all-default array with zero allocation; mutable
/// access allocates the boxed `[T; 6]` on demand. Serialization is wire-identical to `[T; 6]`.
pub struct LazySlotArray<T: LazySlotElement>(Option<Box<[T; 6]>>);

impl<T: LazySlotElement> LazySlotArray<T> {
    /// Creates an unallocated all-default 6-slot array.
    #[must_use]
    pub const fn empty() -> Self {
        Self(None)
    }

    /// Returns `true` if backing heap storage has been allocated for this unit.
    #[inline]
    #[must_use]
    pub const fn is_allocated(&self) -> bool {
        self.0.is_some()
    }

    /// Borrows the 6-slot array without allocating when empty.
    #[inline]
    #[must_use]
    pub fn as_array(&self) -> &[T; 6] {
        match self.0.as_deref() {
            Some(arr) => arr,
            None => T::empty_array_ref(),
        }
    }

    /// Mutably borrows the 6-slot array, allocating on demand if unallocated.
    #[inline]
    pub fn as_array_mut(&mut self) -> &mut [T; 6] {
        self.0.get_or_insert_with(|| Box::new(T::default_array()))
    }

    /// Drops any allocated backing array back to the unallocated default state.
    #[inline]
    pub fn clear_if_allocated(&mut self) {
        self.0 = None;
    }

    /// Returns an iterator over all 6 slots without allocating when empty.
    #[inline]
    pub fn iter(&self) -> core::slice::Iter<'_, T> {
        self.as_array().iter()
    }

    /// Returns a mutable iterator over all 6 slots, allocating on demand if unallocated.
    #[inline]
    pub fn iter_mut(&mut self) -> core::slice::IterMut<'_, T> {
        self.as_array_mut().iter_mut()
    }
}

impl<T: LazySlotElement> Default for LazySlotArray<T> {
    #[inline]
    fn default() -> Self {
        Self(None)
    }
}

impl<T: LazySlotElement> Clone for LazySlotArray<T> {
    #[inline]
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }

    #[inline]
    fn clone_from(&mut self, source: &Self) {
        self.0.clone_from(&source.0);
    }
}

impl<T: LazySlotElement + core::fmt::Debug> core::fmt::Debug for LazySlotArray<T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        self.as_array().fmt(f)
    }
}

impl<T: LazySlotElement> PartialEq for LazySlotArray<T> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_array() == other.as_array()
    }
}

impl<T: LazySlotElement + Eq> Eq for LazySlotArray<T> {}

impl<T: LazySlotElement> PartialEq<[T; 6]> for LazySlotArray<T> {
    #[inline]
    fn eq(&self, other: &[T; 6]) -> bool {
        self.as_array() == other
    }
}

impl<T: LazySlotElement> From<[T; 6]> for LazySlotArray<T> {
    #[inline]
    fn from(arr: [T; 6]) -> Self {
        if T::is_all_default(&arr) {
            Self(None)
        } else {
            Self(Some(Box::new(arr)))
        }
    }
}

impl<T: LazySlotElement> core::ops::Deref for LazySlotArray<T> {
    type Target = [T; 6];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_array()
    }
}

impl<T: LazySlotElement> core::ops::DerefMut for LazySlotArray<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.as_array_mut()
    }
}

impl<T: LazySlotElement> AsRef<[T]> for LazySlotArray<T> {
    #[inline]
    fn as_ref(&self) -> &[T] {
        self.as_array()
    }
}

impl<T: LazySlotElement> AsRef<[T; 6]> for LazySlotArray<T> {
    #[inline]
    fn as_ref(&self) -> &[T; 6] {
        self.as_array()
    }
}

impl<T: LazySlotElement, I: core::slice::SliceIndex<[T]>> core::ops::Index<I> for LazySlotArray<T> {
    type Output = I::Output;

    #[inline]
    fn index(&self, index: I) -> &Self::Output {
        &self.as_array()[index]
    }
}

impl<T: LazySlotElement, I: core::slice::SliceIndex<[T]>> core::ops::IndexMut<I>
    for LazySlotArray<T>
{
    #[inline]
    fn index_mut(&mut self, index: I) -> &mut Self::Output {
        &mut self.as_array_mut()[index]
    }
}

impl<'a, T: LazySlotElement> IntoIterator for &'a LazySlotArray<T> {
    type Item = &'a T;
    type IntoIter = core::slice::Iter<'a, T>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.as_array().iter()
    }
}

impl<'a, T: LazySlotElement> IntoIterator for &'a mut LazySlotArray<T> {
    type Item = &'a mut T;
    type IntoIter = core::slice::IterMut<'a, T>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.as_array_mut().iter_mut()
    }
}

impl<T: LazySlotElement + serde::Serialize> serde::Serialize for LazySlotArray<T> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.as_array().serialize(serializer)
    }
}

impl<'de, T: LazySlotElement + serde::Deserialize<'de>> serde::Deserialize<'de>
    for LazySlotArray<T>
{
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        <[T; 6]>::deserialize(deserializer).map(Self::from)
    }
}

/// Complete deterministic runtime state of a live unit or structure.
#[expect(
    clippy::struct_excessive_bools,
    reason = "unit runtime state stores independent RTS gameplay flags"
)]
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct UnitState {
    /// Generational handle.
    pub id: UnitId,
    /// Prototype ID in `BakedRegistry`.
    pub unit_type: UnitTypeId,
    /// Owning alliance team.
    pub team: TeamId,
    /// Owning player slot.
    pub owner: PlayerId,
    /// Current world-space position.
    pub pos: Vec2Fx,
    /// Previous tick world-space position (for smooth render interpolation).
    pub prev_pos: Vec2Fx,
    /// Current velocity vector in world units per second.
    pub vel: Vec2Fx,
    /// Hull facing orientation.
    pub heading: AngleFx,
    pub(crate) motion: MotionRemainder,
    /// Updates spent inside the active order's 41-pixel approach zone.
    pub near_goal_ticks: u16,
    /// Producer of the active automatic exit order.
    pub exit_producer: Option<UnitId>,
    /// Free steering time remaining before normal route planning.
    pub exit_grace_ticks: u16,
    /// Whether the first route after free steering is ready to follow.
    pub(crate) exit_planned: bool,
    /// Travel time on the current steering leg.
    pub(crate) leg_ticks: u16,
    /// Consecutive terrain obstructions while following a formation.
    pub(crate) blocked_ticks: u16,
    /// Time spent returning to a formation after a blockage.
    pub(crate) regroup_ticks: u8,
    /// Vertical altitude (`Fixed::ZERO` for ground/naval, positive for Air units).
    pub altitude: Fixed,
    /// Current hull hit points.
    pub hp: i32,
    /// Binary32 hull health, including fractional repair and damage.
    pub hp_f32_bits: u32,
    /// Maximum hull hit points.
    pub max_hp: i32,
    /// Current energy shield points.
    pub shield: i32,
    /// Maximum energy shield points.
    pub max_shield: i32,
    /// Fractional HP heal accumulator (`Q16.16` per-second rate summed per tick; `3_932_160` = `1 HP`).
    pub hp_heal_accum: i64,
    /// Fractional shield regeneration accumulator (`3_932_160` = `1 shield`).
    pub shield_regen_accum: i64,
    /// Current internal weapon energy / ammo pool (`Fixed::ZERO` if unused).
    pub energy: Fixed,
    /// Maximum internal weapon energy / ammo pool (`Fixed::ZERO` = unlimited).
    pub max_energy: Fixed,
    /// `true` when depleted energy pool must recharge fully before firing resumes.
    pub energy_recharging: bool,
    /// Last hostile damage, including hits during the opening update.
    pub last_damaged_tick: Option<u64>,
    /// Last enemy unit that damaged this unit (used by `Stance::ReturnFire`).
    pub last_attacker: Option<UnitId>,
    /// Total enemy units destroyed by this unit (exposed on `UnitSnapshot::kills`).
    pub kills: u32,
    /// Locomotion domain.
    pub move_domain: MoveDomain,
    /// Collision radius.
    pub radius: Fixed,
    /// Maximum speed in world units per second.
    pub move_speed: Fixed,
    /// Unmodified base movement speed restored after temporary modes (deploy/afterburner).
    pub base_move_speed: Fixed,
    /// Hull turn rate in `AngleFx` units per tick.
    pub turn_rate_per_tick: u16,
    /// Vision reveal radius.
    pub sight_range: Fixed,
    /// `true` if immobile structure.
    pub is_structure: bool,
    /// `true` if still being built (takes `1.75x` damage, no passive income/weapons until finished).
    pub under_construction: bool,
    /// Construction progress in build-power ticks.
    pub build_progress: u32,
    /// Binary32 work on mobile sites and partially dismantled foundations.
    pub build_progress_bits: u32,
    /// Per-power work fraction captured from the live target level at placement.
    pub(crate) construction_rate: Option<u32>,
    /// Total build-power ticks required for completion.
    pub build_time_ticks: u32,
    /// Whether this unit is currently stealth-cloaked.
    pub is_stealth: bool,
    /// Whether this submarine/amphibious unit is currently submerged (`submerge_depth < -1.0`).
    pub is_submerged: bool,
    /// Continuous submarine vertical depth (`+1.0` surfaced <-> `-8.0` submerged; crosses `-1.0` at ~37t dive / ~105t surface).
    pub submerge_depth: Fixed,
    /// Optional exact signed binary32 vertical height in pixels (used for boundary-exact layer checks).
    pub exact_height_px_bits: Option<u32>,
    /// Desired submarine submerge target (`true` = diving/submerged, `false` = surfacing/surfaced).
    pub submerge_target: bool,
    /// Sticky friendly unit handle currently tracked by Repair Bay or `auto_repair_aura`.
    pub sticky_repair_target: Option<UnitId>,
    /// Whether a deployable unit (`Mobile Turret`, `Support Hovertank`) is currently rooted in siege mode.
    pub is_deployed: bool,
    /// Remaining ticks in an active deploy / undeploy transition (`0` = stable).
    pub deploy_transition_ticks: u16,
    /// Target deployed state once `deploy_transition_ticks` reaches `0`.
    pub deploy_target_state: bool,
    /// Remaining ticks of active afterburner speed boost (disables weapons while `> 0`, e.g. `AA Beam Gunship`).
    pub afterburner_ticks: u16,
    /// Remaining cast ticks for a delayed Blink teleport (`210` ticks = `3.5 s`, `0` = idle).
    pub blink_cast_ticks: u16,
    /// Pending Blink destination coordinate while `blink_cast_ticks > 0`.
    pub blink_target: Option<Vec2Fx>,
    /// Remaining install ticks for timed Blink upgrades (`support_hovertank`: 1001 ticks).
    pub blink_install_ticks: u16,
    /// Whether this unit has unlocked its Blink upgrade (e.g. `support_hovertank` `$10,000` Blink upgrade).
    pub has_blink_upgrade: bool,
    /// Remaining ticks for Land <-> Air mode transformation (`flying_mech`: `112` ticks).
    pub transform_ticks: u16,
    /// Target airborne state once `transform_ticks` completes (`true` = Air, `false` = Land).
    pub transform_target_air: bool,
    /// Fractional factory production progress remainder (`0..100` for non-multiple-of-100 `speed_mult_pct`).
    pub production_progress_rem: u16,
    /// Remaining ticks of straight bomber overflight after ammo depletion (`30` ticks = `0.5 s`).
    pub bomber_overflight_ticks: u8,
    /// Independent destructible Modular Spider mounting slots (`0..6`).
    pub modular_slots: LazySlotArray<ModularSlotState>,
    /// Per-slot self-build, upgrade, and reclaim queue timers for Modular Spider (`0..6`).
    pub modular_slot_work: LazySlotArray<ModularSlotWork>,
    /// Per-slot periodic cycle timers for completed Modular Spider slots (`40` ticks for
    /// fabricator income; `60` ticks for `ShieldGen` `+30` shield pulses).
    pub modular_slot_income_timers: LazySlotArray<u16>,
    /// Per-unit passive income cycle timer (`10` ticks for Command Centers, `40` ticks for others).
    pub income_timer_ticks: u16,
    /// Idle target-acquisition scan timer for Repair Bays (acquires once `> 40` ticks).
    pub repair_scan_timer_ticks: u16,
    /// Accumulated nano-turret startup warmup ticks for mobile builders before beams advance work.
    pub nano_warmup_ticks: u16,
    /// Age of the active reclaim order, capped at the low-health delay.
    pub reclaim_order_ticks: u8,
    /// Whether this builder's nano beam was latched active on the prior tick (prevents warmup decay).
    pub nano_beam_active: bool,
    /// Independent construction mount angle and angular speed in degrees.
    pub(crate) tool_motion: Option<(f32, f32)>,
    /// Alternating launch side for custom producers.
    pub(crate) alternate_exit: bool,
    /// Remaining windup before launching scout pods.
    pub scout_bot_cast_ticks: u16,
    /// Pending target coordinate for a scout pod launch.
    pub scout_bot_target: Option<Vec2Fx>,
    /// Number of occupied module slots (`0..=6` on `Modular Spider`, synced from `modular_slots`).
    pub modular_slots_used: u8,
    /// Additional passive credits/cycle generated by installed `Modular Spider` fabricator modules.
    pub modular_bonus_income: i32,
    /// Cumulative percentage weapon damage bonus from installed `Modular Spider` turret modules.
    pub modular_damage_bonus_pct: u16,
    /// Number of installed ground cannon turret modules on `Modular Spider`.
    pub modular_turret_count: u8,
    /// Number of installed anti-air turret modules on `Modular Spider`.
    pub modular_aa_count: u8,
    /// Whether `Modular Spider` has installed a Laser Defense module.
    pub modular_has_laser: bool,
    /// Whether `Modular Spider` has installed an Anti-Nuke module.
    pub modular_has_anti_nuke: bool,
    /// Whether `Modular Spider` has installed a Blink module.
    pub modular_has_blink: bool,
    /// Number of installed speed/mobility modules on `Modular Spider`.
    pub modular_speed_modules: u8,
    /// Combat engagement stance.
    pub stance: Stance,
    /// Squad movement formation.
    pub formation: Formation,
    /// Target priority heuristic.
    pub target_priority: TargetPriority,
    /// Anchor position used for `Stance::Defensive` leash.
    pub anchor_pos: Vec2Fx,
    /// Active unit order.
    pub order: UnitOrder,
    /// Shift-queued follow-up orders.
    pub order_queue: Vec<UnitOrder>,
    /// Currently active order ID (for `RefineRoute` matching).
    pub active_order_id: Option<OrderId>,
    /// Hierarchical multi-turret runtime states.
    pub turrets: Vec<TurretState>,
    /// Factory production queue.
    pub production_queue: Vec<ProductionItem>,
    /// Factory rally destination and mode.
    pub rally_point: Option<(Vec2Fx, RallyMode)>,
    /// Optional entity-targeted factory rally (newly produced units Guard or Board this target).
    pub rally_target: Option<UnitId>,
    /// In-progress structure upgrade, if any.
    pub upgrade: Option<UpgradeState>,
    /// Available Laser Defense interception shots remaining (synced from `laser_energy_micros`).
    pub laser_charges: u16,
    /// Continuous Laser Defense capacitor energy in micro-units (`1_000_000 = 1.0`).
    pub laser_energy_micros: i64,
    /// Remaining ticks until Laser Defense can intercept again.
    pub laser_cooldown: u32,
    /// Remaining updates of the successful-intercept visual, independent of cooldown.
    pub laser_active_ticks: u8,
    /// Packed vertical state / recharge counter (used by Nautilus vertical motion).
    pub laser_recharge: u32,
    /// `true` while a depleted Laser Defense capacitor is locked out waiting for full recharge.
    pub laser_recharging_to_full: bool,
    /// Actual upfront credits paid when placing/spawning this entity (for exact cancel/reclaim refunds).
    pub paid_cost: i32,
    /// Cooldown ticks between staggered passenger disembarks (`RC1281`: full `u16` range).
    pub unload_cooldown_ticks: u16,
    /// Active unload latch blocking new boarding and driving retry countdowns (`T16`, `T22`).
    pub unloading_active: bool,
    /// Exact time left until the next cargo release attempt.
    pub unload_remaining_bits: u32,
    /// Ready nuclear warheads stored in this Nuke Silo.
    pub stored_nukes: u16,
    /// Launch currently being prepared by this silo.
    pub pending_nuke_launch: Option<PendingNukeLaunch>,
    /// Queued nuclear warheads awaiting construction.
    pub nuke_build_queue: u16,
    /// Build progress ticks on current nuclear warhead.
    pub nuke_build_progress: u32,
    /// Ready interceptors stored in this Anti-Nuke launcher.
    pub stored_anti_nukes: u16,
    /// Queued interceptors awaiting construction.
    pub anti_nuke_build_queue: u16,
    /// Build progress ticks on current anti-nuke interceptor.
    pub anti_nuke_build_progress: u32,
    /// Loaded passenger handles (if transport).
    pub passengers: Vec<UnitId>,
    /// Transport currently carrying this unit (`Some` = hidden from world/grid/combat).
    pub transported_by: Option<UnitId>,
    /// Remaining cooldown ticks parallel to `UnitProto::abilities`.
    pub ability_cooldowns: Vec<u32>,
    /// Resource node tile occupied by an extractor, if any.
    pub resource_tile: Option<TilePos>,
    /// Deterministic stagger phase (`0..6`) for movement effects.
    pub scan_phase: u8,
    /// Deterministic gait/stride/wake phase in degrees (`0..360`).
    pub walk_phase_deg: u16,
    /// Continuous spinning rotor phase in degrees (`0..360`) for rotary air units.
    pub rotor_angle_deg: u16,
    /// Decaying energy shield hit flash intensity (`0..=100`, projected from absorbed-damage accumulator).
    pub shield_hit_flash_pct: u8,
    /// Absorbed-damage shield flash accumulator in binary32 (`P1-24`: approaches 0 by 4/tick, capped at 50).
    pub shield_flash_accum_bits: u32,
    /// World-space angle toward the incoming shield hit for directional ripples.
    pub shield_hit_angle: AngleFx,
    /// Active nano-lathe work beam world target (build/repair/reclaim).
    pub work_beam_target: Option<Vec2Fx>,
    /// Active work beam kind (`0=none, 1=build, 2=repair, 3=reclaim`).
    pub work_beam_kind: u8,
    /// Visual-only per-strand Repair Bay beam offsets (`P1-23`; never hashed into lockstep state).
    pub repair_beam_strands: Option<Box<RepairBeamStrandsState>>,
    /// Continuous energy pulse phase in degrees (`0..360`) for Extractors and Fabricators.
    pub extractor_pulse_deg: u16,
    /// Deterministic fixed-wing bank/roll intensity (`-100..=100`, `0` for non-banking units).
    pub bank_angle_q8: i8,
    /// Deterministic fixed-wing orbit direction (`1` = CCW, `-1` = CW).
    pub orbit_dir: i8,
    /// Monotonic object number allocated on creation, independent of arena storage.
    pub creation_seq: u64,
    /// Attachment objects survive module installation, conversion and removal.
    pub attachments: Vec<AttachmentState>,
    /// Per-unit deterministic scatter sequence.
    pub rng_counter: i32,
    /// Separation impulse accumulated for the next movement tick.
    pub pending_sep_disp: Vec2Fx,
    /// Active boost's per-tick capacitor draw.
    pub boost_energy_drain_per_tick: Fixed,
    /// Payload and pod count captured when a launch starts.
    pub scout_bot_payload: Option<(UnitTypeId, u16)>,
    /// Autonomous searches first see this unit after its spawn update.
    pub spawn_tick: Tick,
    /// Time until the next search for an unassigned weapon target (`S`, `G20`).
    pub target_scan_ticks: u8,
    /// Time until the next primary-to-mount target assignment pass (`T`, `G20`).
    pub target_assign_ticks: u8,
    /// Optional child slot on [`Self::primary_target`].
    pub primary_target_slot: Option<u8>,
    /// Remaining ticks of a cancellable manual Bee explosion.
    pub bee_explode_ticks: u16,
    /// Unit-level primary combat target (`R`, `G20`, `G56`).
    pub primary_target: Option<UnitId>,
    /// Vertical physics for convertible walkers and experimental carriers.
    pub(crate) vertical_flight: Option<Box<VerticalFlight>>,
    /// Unpaid binary32 mining income stays with the worker between orders.
    pub(crate) mining_credit_bits: u32,
    /// Authoritative balances between updates. The public integer and fixed
    /// fields are synchronized projections for HUD and API consumers.
    pub(crate) shield_bits: u32,
    pub(crate) energy_bits: u32,
    pub(crate) module_hp_bits: LazySlotArray<u32>,
    /// Simulation clock timestamp (`sim_clock_ms`) of last hostile hit (`O08`, `< 2000 ms` window).
    pub last_damaged_ms: Option<i32>,
    /// Persisted Guard/Follow motion state (`guard_moving`, initialized `true`: `80 px` vs `100 px`, `O02`).
    pub guard_moving: bool,
    /// Persisted Guard return-to-ward hysteresis flag (`O07`).
    pub guard_returning: bool,
    /// Whether the previous tick issued a movement request (used by Patrol wide arrival `O01`).
    pub had_prev_move_req: bool,
    /// Simulation tick when the active Patrol leg was assigned or rotated (used by Patrol wide arrival `O01`).
    pub patrol_assigned_tick: u64,
    /// Independent per-slot child attachment state for Modular Spiders (`S01`–`S13`).
    pub modular_slot_children: LazySlotArray<ModularSlotChild>,
    /// Unified per-producer action/production work queue (`T01`–`T07`, `T19`, `T20`, `T23`).
    pub work_queue: Vec<crate::actions::ActionWorkItem>,
    /// Phase-latched movement lock for active `whenBuilding_cannotMove` actions (`T20`).
    pub action_move_locked: bool,
    /// Per-ability completion-time cooldown expiry timestamps in `sim_clock_ms` (`T04`).
    pub ability_cooldown_until_ms: Vec<i32>,
    /// Allocated only for forms with a bound limb rig.
    pub limbs: Option<Box<crate::limbs::LimbState>>,
    /// Consecutive ticks wedged against impassable terrain while moving (`SC-009`).
    pub wall_block_ticks: u16,
    /// Consecutive unobstructed movement ticks before resetting `wall_block_ticks` (`SC-009`).
    pub wall_clear_streak: u8,
    /// Elapsed ticks on the active order (`SC-057`, order-lifetime credit wait).
    pub order_age_ticks: u16,
    /// Whether solo/leader reverse gear is permitted for the active order (`SC-024`, `P4CM-004`).
    pub formation_leader_reverse_ok: bool,
    /// Previous leader-relative formation bearing in binary32 degrees (`SC-030`).
    pub formation_bearing_deg_bits: Option<u32>,
    /// Most recently completed squad order ID for same-group arrival contact cascades (`SC-010`).
    pub last_completed_order_id: Option<OrderId>,
}

impl UnitState {
    /// Returns the unit's signed heading angle in degrees, preserving explicit signed history
    /// when recorded (`M04`) and otherwise projecting `self.heading` into `(-180, 180]`.
    #[must_use]
    pub fn signed_heading_deg(&self) -> f32 {
        if let Some(bits) = self.motion.signed_heading_bits {
            let saved = f32::from_bits(bits);
            if crate::pixel::heading_bin(saved) == self.heading {
                return saved;
            }
        }
        let mut deg = f32::from(self.heading.to_raw()) * (360.0_f32 / 65_536.0_f32);
        if deg > 180.0_f32 {
            deg -= 360.0_f32;
        }
        deg
    }

    /// Sets the unit's explicit signed heading in degrees and synchronizes `self.heading` (`M04`, `SC-004`, `SC-028`).
    pub fn set_signed_heading_deg(&mut self, deg: f32) {
        let mut norm = if deg.is_finite() {
            if deg.abs() < 360.0_f32 {
                deg
            } else {
                deg % 360.0_f32
            }
        } else {
            0.0_f32
        };
        if norm > 180.0_f32 {
            norm -= 360.0_f32;
        } else if norm < -180.0_f32 {
            norm += 360.0_f32;
        }
        self.motion.signed_heading_bits = Some(norm.to_bits());
        self.heading = crate::pixel::heading_bin(norm);
    }
}

/// Recover decimal rates where the registry's fixed grid distinguishes
/// every adjacent decimal step. For finer rates the stored value is the
/// only unambiguous input. Round once, after conversion to a 60 Hz rate.
#[expect(
    clippy::cast_possible_truncation,
    reason = "per-update rates are binary32"
)]
fn rate_per_tick(rate: Fixed) -> f32 {
    let scale = f64::from(Fixed::SCALE);
    let grid = f64::from(10_i32.pow(Fixed::SCALE.ilog10()));
    let fixed = f64::from(rate.to_raw()) / scale;
    let decimal = (fixed * grid).round() / grid;
    let value = if (decimal * scale).round() as i32 == rate.to_raw() {
        decimal
    } else {
        fixed
    };
    (value / f64::from(rw_types::SIM_TICK_HZ)) as f32
}

fn pool_balance(bits: u32, whole: i32, fraction: i64) -> f32 {
    if Single::whole(u64::from(bits)) == whole && Single::fractional_units(bits) == fraction {
        return f32::from_bits(bits);
    }
    // A direct whole-point edit supersedes the cached binary32 view.
    let partial = Single::ratio(
        u32::try_from(fraction).unwrap_or_default(),
        FRACTIONAL_SCALE,
    );
    f32::from_bits(Single::add(Single::from_int(whole), partial))
}

fn project_energy(balance: f32) -> Fixed {
    let projected = crate::pixel::fixed(balance);
    if balance > 0.0 {
        projected.max(Fixed::from_raw(1))
    } else {
        Fixed::ZERO
    }
}

#[inline]
fn project_shield_flash_pct(accum: f32) -> u8 {
    let clamped = accum.clamp(0.0_f32, 50.0_f32);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "clamped ratio in [0, 100] fits cleanly in u8"
    )]
    {
        ((clamped / 50.0_f32) * 100.0_f32)
            .round()
            .clamp(0.0_f32, 100.0_f32) as u8
    }
}

impl UnitState {
    /// Shield charge including all fractional regeneration and hit costs.
    #[must_use]
    pub fn shield_balance(&self) -> f32 {
        pool_balance(self.shield_bits, self.shield, self.shield_regen_accum)
    }

    pub(crate) fn set_shield_balance(&mut self, value: f32) {
        let maximum = f32::from_bits(Single::from_int(self.max_shield));
        self.shield_bits = value.clamp(0.0, maximum).to_bits();
        self.shield = Single::whole(u64::from(self.shield_bits));
        self.shield_regen_accum = Single::fractional_units(self.shield_bits);
    }

    pub(crate) fn set_shield(&mut self, whole: i32) {
        self.set_shield_balance(f32::from_bits(Single::from_int(whole)));
    }

    /// Current binary32 hull HP of Modular Spider slot `index` (`0..6`).
    #[must_use]
    pub fn module_health(&self, index: usize) -> f32 {
        let slot = &self.modular_slots[index];
        pool_balance(self.module_hp_bits[index], slot.hp, slot.hp_heal_accum)
    }

    /// Sets the binary32 hull HP of Modular Spider slot `index` (`0..6`).
    pub fn set_module_health(&mut self, index: usize, health: f32) {
        let slot = &mut self.modular_slots[index];
        let bits = health
            .clamp(0.0, f32::from_bits(Single::from_int(slot.max_hp)))
            .to_bits();
        self.module_hp_bits[index] = bits;
        slot.hp = Single::whole(u64::from(bits));
        slot.hp_heal_accum = Single::fractional_units(bits);
    }

    /// Sets the exact signed binary32 vertical height in pixels and keeps quantized fields synchronized.
    pub fn set_live_height_px(&mut self, height_px: f32) {
        let z = if height_px.is_finite() {
            height_px
        } else {
            0.0_f32
        };
        self.exact_height_px_bits = Some(z.to_bits());
        if let Some(flight) = &mut self.vertical_flight {
            flight.height_bits = z.to_bits();
            flight.height_px = crate::pixel::fixed(z);
        }
        if z < 0.0_f32 {
            self.submerge_depth = crate::pixel::fixed(z);
            self.altitude = Fixed::ZERO;
        } else {
            self.altitude = crate::pixel::tiles(z);
            if self.submerge_depth < Fixed::ZERO {
                self.submerge_depth = Fixed::ZERO;
            }
        }
    }

    /// Returns the live signed binary32 vertical height in pixels, preserving unquantized
    /// float precision whenever synchronized with the quantized `altitude`/`submerge_depth` fields.
    #[must_use]
    pub fn live_height_px(&self) -> f32 {
        if let Some(bits) = self.exact_height_px_bits {
            let h = f32::from_bits(bits);
            let consistent = if h < 0.0_f32 {
                crate::pixel::fixed(h) == self.submerge_depth
            } else {
                crate::pixel::tiles(h) == self.altitude && self.submerge_depth >= Fixed::ZERO
            };
            if consistent {
                return h;
            }
        }
        if let Some(flight) = self.vertical_flight.as_deref() {
            let h = f32::from_bits(flight.height_bits);
            let consistent = crate::pixel::fixed(h) == flight.height_px
                && if h < 0.0_f32 {
                    flight.height_px == self.submerge_depth
                } else {
                    flight.height_px / Fixed::from_int(20) == self.altitude
                        && self.submerge_depth >= Fixed::ZERO
                };
            if consistent {
                return h;
            }
        }
        if self.submerge_depth < Fixed::ZERO || self.is_submerged {
            self.submerge_depth.to_f32()
        } else {
            crate::pixel::pixels(self.altitude)
        }
    }

    /// Remaining energy before projection to the fixed-point interface.
    #[must_use]
    pub fn energy_balance(&self) -> f32 {
        let value = f32::from_bits(self.energy_bits);
        if project_energy(value) == self.energy {
            value
        } else {
            self.energy.to_f32()
        }
    }

    /// Sets exact binary32 energy balance, keeping fixed-point projection synchronized.
    pub fn set_energy_balance(&mut self, value: f32) {
        let value = value.clamp(0.0, self.max_energy.to_f32());
        self.energy_bits = value.to_bits();
        self.energy = project_energy(value);
    }

    /// Current absorbed-damage shield flash accumulator (`0.0..=50.0` after decay clamp; `P1-24`).
    #[must_use]
    pub const fn shield_flash_accum(&self) -> f32 {
        f32::from_bits(self.shield_flash_accum_bits)
    }

    /// Adds absorbed shield damage to the flash accumulator and refreshes snapshot percentage.
    pub fn add_shield_flash_absorbed(&mut self, absorbed: f32) {
        if absorbed <= 0.0_f32 || !absorbed.is_finite() {
            return;
        }
        let next = self.shield_flash_accum() + absorbed;
        self.shield_flash_accum_bits = next.to_bits();
        self.shield_hit_flash_pct = project_shield_flash_pct(next);
    }

    /// Advances shield flash accumulator toward `0.0` by `4.0` per tick (plus optional `2%`
    /// exponential decay for custom shielded units; `CB-035`), capping at `50.0` (`P1-24`).
    #[inline]
    pub fn decay_shield_flash_with(&mut self, exponential_decay: bool) {
        if self.shield_flash_accum_bits == 0 && self.shield_hit_flash_pct == 0 {
            return;
        }
        let mut cur = self.shield_flash_accum();
        if cur == 0.0_f32 && self.shield_hit_flash_pct == 0 {
            return;
        }
        if exponential_decay {
            cur -= cur * 0.02_f32;
        }
        let mut next = if cur <= 4.0_f32 {
            0.0_f32
        } else {
            cur - 4.0_f32
        };
        if next > 50.0_f32 {
            next = 50.0_f32;
        }
        self.shield_flash_accum_bits = next.to_bits();
        self.shield_hit_flash_pct = project_shield_flash_pct(next);
    }

    /// Advances shield flash accumulator toward `0.0` by `4.0` per tick, capping at `50.0` (`P1-24`).
    #[inline]
    pub fn decay_shield_flash(&mut self) {
        self.decay_shield_flash_with(false);
    }

    pub(crate) fn recharge(&mut self, rate: Fixed) {
        let current = self.energy_balance();
        if current < self.max_energy.to_f32() || rate < Fixed::ZERO {
            self.set_energy_balance(current + rate_per_tick(rate));
        }
        if self.energy_balance() >= self.max_energy.to_f32() {
            self.energy_recharging = false;
        }
    }

    pub(crate) fn attachment_identity(&self, slot: Option<u8>) -> u64 {
        slot.and_then(|i| self.attachments.get(usize::from(i)))
            .map_or(0, |a| a.creation_seq)
    }

    pub(crate) fn cargo_release_position(&self) -> Vec2Fx {
        let [x, y] = crate::pixel::direction_deg(self.signed_heading_deg() + 180.0);
        Vec2Fx::new(
            crate::pixel::tiles(crate::pixel::pixels(self.pos.x) + x * 9.0),
            crate::pixel::tiles(crate::pixel::pixels(self.pos.y) + y * 9.0),
        )
    }

    pub(crate) fn end_unload(&mut self) {
        self.unloading_active = false;
        self.unload_cooldown_ticks = 0;
        self.unload_remaining_bits = 0;
    }

    pub(crate) fn clear_orders(&mut self) {
        self.reset_order_progress();
        self.formation_leader_reverse_ok = false;
        self.order = UnitOrder::Idle;
        self.order_queue.clear();
        self.active_order_id = None;
        self.sticky_repair_target = None;
    }

    pub(crate) fn reset_order_progress(&mut self) {
        self.reclaim_order_ticks = 0;
        self.order_age_ticks = 0;
        self.wall_block_ticks = 0;
        self.wall_clear_streak = 0;
        // P4CM-004: Freshly dispatched solo orders start reverse-eligible; grouped Move/AttackMove
        // followers, Patrol travel, AttackTarget auto-retarget, and Reclaim auto-chain clear this flag.
        self.formation_leader_reverse_ok = true;

        if let Some(flight) = &mut self.vertical_flight {
            flight.approach = Approach::default();
        }
        self.near_goal_ticks = 0;
        self.leg_ticks = 0;
        self.blocked_ticks = 0;
        self.regroup_ticks = 0;
        self.guard_returning = false;
        self.exit_producer = None;
        self.exit_planned = false;
    }

    /// Live arena entries can have positive fractional health below one whole point.
    /// A pending lethal hit has zero health even before arena removal.
    #[must_use]
    pub fn is_alive_hp(&self) -> bool {
        f32::from_bits(self.hp_f32_bits()) > 0.0
    }

    /// Returns the exact hull health, accepting direct integer edits when the
    /// precise field has not been synchronized.
    #[must_use]
    pub fn hp_f32_bits(&self) -> u32 {
        if Single::whole(u64::from(self.hp_f32_bits)) == self.hp {
            return self.hp_f32_bits;
        }
        let whole = Single::from_int(self.hp);
        let fraction = Single::ratio(
            u32::try_from(self.hp_heal_accum).unwrap_or_default(),
            FRACTIONAL_SCALE,
        );
        Single::add(whole, fraction)
    }

    /// Replaces hull health and synchronizes the integer and fractional views.
    pub fn set_hp_f32_bits(&mut self, bits: u32) {
        let maximum = Single::from_int(self.max_hp);
        let bits = if bits >> 31 == 0 {
            bits.min(maximum)
        } else {
            0
        };
        self.hp_f32_bits = bits;
        self.hp = Single::whole(u64::from(bits));
        self.hp_heal_accum = Single::fractional_units(bits);
    }

    /// Applies one signed binary32 hull delta, rounded before clamping.
    pub fn add_hp_f32_bits(&mut self, delta: u32) {
        self.set_hp_f32_bits(Single::add(self.hp_f32_bits(), delta));
    }

    pub(crate) fn set_hp(&mut self, hp: i32) {
        self.set_hp_f32_bits(Single::from_int(hp));
    }

    /// Returns `true` if this unit is loaded inside a transport and inactive on the battlefield.
    #[must_use]
    pub const fn is_embarked(&self) -> bool {
        self.transported_by.is_some()
    }

    /// Returns `true` if any completed Modular Spider slot currently holds a weapon module.
    #[must_use]
    pub fn modular_has_weapon(&self) -> bool {
        if !self.modular_slots.is_allocated() {
            return false;
        }
        self.modular_slots
            .iter()
            .zip(self.modular_slot_work.iter())
            .any(|(s, w)| s.kind.is_weapon() && w.completed)
    }

    /// Returns `true` if any occupied Modular Spider slot (including unfinished `built = 0`)
    /// carries the weapon attachment tag (`S13`).
    #[must_use]
    pub fn modular_has_weapon_tag(&self) -> bool {
        self.modular_slots.is_allocated() && self.modular_slots.iter().any(|s| s.kind.is_weapon())
    }

    pub(crate) fn target_radius(&self, slot: Option<u8>) -> Fixed {
        if slot.is_some() {
            MODULE_RADIUS
        } else {
            self.radius
        }
    }

    /// Drop locks and delayed releases together when a target becomes invalid.
    pub(crate) fn drop_locks(&mut self, invalid: impl Fn(UnitId, Option<u8>) -> bool) {
        if self
            .primary_target
            .is_some_and(|id| invalid(id, self.primary_target_slot))
        {
            self.primary_target = None;
            self.primary_target_slot = None;
        }
        for turret in &mut self.turrets {
            turret
                .pending_releases
                .retain(|r| !invalid(r.target, r.target_slot));
            if turret
                .target
                .is_some_and(|id| invalid(id, turret.target_slot))
            {
                turret.target = None;
                turret.target_slot = None;
            }
        }
        if self.modular_slot_children.is_allocated() {
            for child in &mut self.modular_slot_children {
                if child
                    .target
                    .is_some_and(|id| invalid(id, child.target_slot))
                {
                    child.target = None;
                    child.target_slot = None;
                    child.scan_ticks = 0;
                    child.assign_ticks = 0;
                }
            }
        }
    }

    /// The socket selected by this attacker for the specified opponent.
    pub(crate) fn ordered_socket(&self, opponent: UnitId) -> Option<u8> {
        match self.order {
            UnitOrder::AttackAttachment { target, slot, .. } if opponent == target => Some(slot),
            _ => None,
        }
    }

    /// World position of an occupied target (or hull center when `slot` is `None`).
    /// Used for target acquisition and occupancy checks.
    pub(crate) fn target_position(&self, slot: Option<u8>) -> Option<Vec2Fx> {
        let Some(index) = slot.map(usize::from) else {
            return Some(self.pos);
        };
        self.modular_slots
            .get(index)?
            .is_occupied()
            .then(|| self.modular_slot_world_pos(index))
    }

    /// World position of any persistent attachment socket `0..max_slots` (occupied or empty).
    /// Persistent sockets remain physically addressable for area blasts and in-flight hits so
    /// parent shield deflection still applies even if the socket is empty or cancelled.
    pub(crate) fn socket_world_position(&self, slot: Option<u8>, max_slots: u8) -> Option<Vec2Fx> {
        let Some(index) = slot.map(usize::from) else {
            return Some(self.pos);
        };
        (index < usize::from(max_slots).min(self.modular_slots.len()))
            .then(|| self.modular_slot_world_pos(index))
    }

    /// A blink can originate at any completed module. Other effects and
    /// chassis-mounted blink upgrades use the hull center.
    pub fn ability_origins(
        &self,
        effect: rw_types::AbilityEffect,
        max_slots: u8,
    ) -> impl Iterator<Item = Vec2Fx> + '_ {
        let mounted = effect == rw_types::AbilityEffect::Blink && max_slots > 0;
        (!mounted).then_some(self.pos).into_iter().chain(
            self.modular_slots
                .iter()
                .zip(&self.modular_slot_work)
                .enumerate()
                .take(if mounted { usize::from(max_slots) } else { 0 })
                .filter(|(_, (s, w))| s.kind == rw_types::ModularSlotKind::Blink && w.completed)
                .map(|(idx, _)| self.modular_slot_world_pos(idx)),
        )
    }

    /// World-space position of Modular Spider attachment slot `slot_idx` (`0..6`), rotated by
    /// the parent hull's current signed heading using exact binary32 pixel geometry (`S06`, `SC-045`).
    #[must_use]
    pub fn modular_slot_world_pos(&self, slot_idx: usize) -> Vec2Fx {
        let offset = crate::specs::modular_spider_attachment_offset(slot_idx);
        let fwd_px = crate::pixel::pixels(offset.x);
        let lat_px = crate::pixel::pixels(offset.y);
        let [cos_h, sin_h] = crate::pixel::direction_deg(self.signed_heading_deg());
        let px = crate::pixel::pixels(self.pos.x) + cos_h * fwd_px - sin_h * lat_px;
        let py = crate::pixel::pixels(self.pos.y) + sin_h * fwd_px + cos_h * lat_px;
        Vec2Fx::new(crate::pixel::tiles(px), crate::pixel::tiles(py))
    }

    /// Total additional continuous parent shield regeneration per second granted by completed slots.
    #[must_use]
    pub fn modular_shield_regen_bonus_per_sec(&self) -> Fixed {
        if !self.modular_slots.is_allocated() {
            return Fixed::ZERO;
        }
        let mut total = Fixed::ZERO;
        for (slot, work) in self.modular_slots.iter().zip(self.modular_slot_work.iter()) {
            if work.completed {
                total = total.saturating_add(slot.kind.shield_regen_bonus_per_sec());
            }
        }
        total
    }

    /// Synchronizes cached Modular Spider summary flags from [`Self::modular_slots`] and
    /// [`Self::modular_slot_work`] (only completed slots contribute active weapons, income,
    /// speed, laser defense, anti-nuke, or blink capabilities).
    pub fn sync_modular_slot_summary(&mut self) {
        let had_modular_laser = self.modular_has_laser;
        let had_modular_anti_nuke = self.modular_has_anti_nuke;
        let mut used = 0_u8;
        let mut bonus_income = 0_i32;
        let mut ground_weapons = 0_u8;
        let mut aa_weapons = 0_u8;
        let mut has_laser = false;
        let mut has_anti_nuke = false;
        let mut has_blink = false;
        let mut speed_modules = 0_u8;
        let mut total_interceptors = 0_u16;
        let mut total_interceptor_queue = 0_u16;
        let mut max_interceptor_progress = 0_u32;
        let mut total_laser_energy = 0_i64;
        let mut total_laser_charges = 0_u16;
        let mut max_laser_active_ticks = 0_u8;
        for s_idx in 0..6 {
            let slot = self.modular_slots[s_idx];
            let work = self.modular_slot_work[s_idx];
            let child = &self.modular_slot_children[s_idx];
            if !slot.is_occupied() {
                continue;
            }
            used = used.saturating_add(1);
            if !work.completed {
                continue;
            }
            bonus_income = bonus_income.saturating_add(slot.kind.income_per_cycle());
            if slot.kind.is_aa_weapon() {
                aa_weapons = aa_weapons.saturating_add(1);
            } else if slot.kind.is_weapon() {
                ground_weapons = ground_weapons.saturating_add(1);
            }
            match slot.kind {
                ModularSlotKind::LaserDefense => {
                    has_laser = true;
                    total_laser_energy = total_laser_energy.max(child.laser_energy_micros);
                    total_laser_charges = total_laser_charges.saturating_add(
                        crate::specs::MODULAR_SPIDER_LASER_SPEC
                            .remaining_shots(child.laser_energy_micros),
                    );
                    max_laser_active_ticks = max_laser_active_ticks.max(child.laser_active_ticks);
                }
                ModularSlotKind::AntiNuke => {
                    has_anti_nuke = true;
                    total_interceptors =
                        total_interceptors.saturating_add(child.stored_interceptors);
                    let queued = u16::try_from(
                        child
                            .work_queue
                            .iter()
                            .filter(|item| item.kind == ModularSlotQueueKind::BuildInterceptor)
                            .count(),
                    )
                    .unwrap_or(0);
                    total_interceptor_queue = total_interceptor_queue.saturating_add(queued);
                    if let Some(head) = child.work_queue.first()
                        && head.kind == ModularSlotQueueKind::BuildInterceptor
                    {
                        #[expect(
                            clippy::cast_possible_truncation,
                            clippy::cast_sign_loss,
                            clippy::cast_precision_loss,
                            reason = "clamped normalized interceptor build fraction scaled to ticks"
                        )]
                        let prog = (f32::from_bits(head.progress_bits).clamp(0.0, 1.0)
                            * (crate::specs::MODULAR_SPIDER_ANTI_NUKE_SPEC
                                .build_ticks
                                .max(1) as f32))
                            .round() as u32;
                        max_interceptor_progress = max_interceptor_progress.max(prog);
                    }
                }
                ModularSlotKind::Blink => has_blink = true,
                ModularSlotKind::Speed => speed_modules = speed_modules.saturating_add(1),
                _ => {}
            }
        }
        self.modular_slots_used = used;
        self.modular_bonus_income = bonus_income;
        self.modular_damage_bonus_pct = 0;
        self.modular_turret_count = ground_weapons;
        self.modular_aa_count = aa_weapons;
        self.modular_has_laser = has_laser;
        self.modular_has_anti_nuke = has_anti_nuke;
        self.modular_has_blink = has_blink;
        self.modular_speed_modules = speed_modules;
        if has_anti_nuke || had_modular_anti_nuke {
            self.stored_anti_nukes = total_interceptors;
            self.anti_nuke_build_queue = total_interceptor_queue;
            self.anti_nuke_build_progress = max_interceptor_progress;
        }
        if has_laser || had_modular_laser {
            self.laser_energy_micros = total_laser_energy;
            self.laser_charges = total_laser_charges;
            self.laser_active_ticks = max_laser_active_ticks;
        }
    }

    /// Applies one tick of hull repair using exact decimal-recovered binary32 per-tick rate (`CB-032`).
    pub fn apply_fractional_hp_heal(&mut self, rate_per_sec: Fixed) -> i32 {
        if rate_per_sec <= Fixed::ZERO || self.hp >= self.max_hp {
            return 0;
        }
        let before = self.hp;
        self.add_hp_f32_bits(rate_per_tick(rate_per_sec).to_bits());
        self.hp - before
    }

    /// Apply one update of shield recovery and report whole points gained.
    pub fn apply_fractional_shield_regen(&mut self, rate_per_sec: Fixed) -> i32 {
        if self.shield == self.max_shield && rate_per_sec >= Fixed::ZERO {
            return 0;
        }
        let previous = self.shield;
        self.set_shield_balance(self.shield_balance() + rate_per_tick(rate_per_sec));
        self.shield - previous
    }

    /// Returns physical altitude quantized to 32 steps per tile, capped at 255.
    #[must_use]
    pub fn altitude_q8(&self) -> u8 {
        Self::quantize_altitude(self.altitude)
    }

    pub(crate) fn quantize_altitude(altitude: Fixed) -> u8 {
        if altitude.to_raw() <= 0 {
            return 0;
        }
        let scaled =
            (u64::from(altitude.to_raw().unsigned_abs()).saturating_mul(32)) >> Fixed::FRAC_BITS;
        u8::try_from(scaled.min(255)).unwrap_or(255)
    }

    #[inline]
    fn rotate_mount_offset_precomputed(
        parent_pos: Vec2Fx,
        cos: Fixed,
        sin: Fixed,
        offset: Vec2Fx,
        y_axis_scaling_bits: u32,
    ) -> Vec2Fx {
        let rx = offset
            .x
            .saturating_mul(cos)
            .saturating_sub(offset.y.saturating_mul(sin));
        let mut ry = offset
            .x
            .saturating_mul(sin)
            .saturating_add(offset.y.saturating_mul(cos));
        if y_axis_scaling_bits != 1.0_f32.to_bits() {
            let scaled = crate::pixel::pixels(ry) * f32::from_bits(y_axis_scaling_bits);
            ry = crate::pixel::tiles(scaled);
        }
        Vec2Fx::new(
            parent_pos.x.saturating_add(rx),
            parent_pos.y.saturating_add(ry),
        )
    }

    #[inline]
    fn rotate_mount_offset(
        parent_pos: Vec2Fx,
        parent_angle: AngleFx,
        offset: Vec2Fx,
        y_axis_scaling_bits: u32,
    ) -> Vec2Fx {
        if offset == Vec2Fx::ZERO {
            return parent_pos;
        }
        Self::rotate_mount_offset_precomputed(
            parent_pos,
            parent_angle.cos(),
            parent_angle.sin(),
            offset,
            y_axis_scaling_bits,
        )
    }

    #[inline]
    fn sync_turret_world_angle(turret: &mut TurretState, parent_angle: AngleFx) {
        let local_world = AngleFx::from_raw(
            parent_angle
                .to_raw()
                .wrapping_add(turret.local_angle.to_raw()),
        );
        if turret.has_precise_angle {
            let projected = crate::combat::angle_bin(f32::from_bits(turret.world_angle_f32_bits));
            if local_world == turret.world_angle && turret.world_angle != projected {
                // Both packed projections agree on a new angle that differs from the cached
                // binary32 projection, meaning the packed angles were externally reset and
                // supersede the stale sub-bin remainder (matching `turn_mount`).
                turret.has_precise_angle = false;
                turret.world_angle = local_world;
            } else {
                turret.world_angle = projected;
                turret.local_angle =
                    AngleFx::from_raw(projected.to_raw().wrapping_sub(parent_angle.to_raw()));
            }
        } else {
            turret.world_angle = local_world;
        }
    }

    /// Recomputes world-space pivot positions and orientations for all hierarchical turrets.
    pub fn update_turret_world_transforms(&mut self, profile: &UnitSimProfile) {
        let has_hierarchy = profile
            .turrets
            .iter()
            .any(|s| s.parent_turret.is_some() || s.slave);
        let topo_ordered = !has_hierarchy
            || profile
                .turrets
                .iter()
                .enumerate()
                .all(|(idx, s)| s.parent_turret.is_none_or(|p| p < idx));
        self.update_turret_world_transforms_fast(profile, has_hierarchy, topo_ordered);
    }

    /// Recomputes world-space pivot positions and orientations using precomputed hierarchy flags.
    #[expect(
        clippy::too_many_lines,
        reason = "resolves multi-level turret hierarchy positions and angles in deterministic depth order"
    )]
    pub(crate) fn update_turret_world_transforms_fast(
        &mut self,
        profile: &UnitSimProfile,
        has_turret_hierarchy: bool,
        turrets_topo_ordered: bool,
    ) {
        // Fast path for all non-hierarchical, non-modular units regardless of turret count:
        // zero TurretSpec copies, at most one `(cos, sin)` evaluation per unit, single pass.
        if !has_turret_hierarchy && self.modular_slots_used == 0 {
            let pos = self.pos;
            let heading = self.heading;
            let mut trig: Option<(Fixed, Fixed)> = None;
            for (idx, turret) in self.turrets.iter_mut().enumerate() {
                let socket = turret.socket(idx);
                let Some(spec) = profile.turret_spec_ref(socket) else {
                    continue;
                };
                turret.world_pos = if spec.offset == Vec2Fx::ZERO {
                    pos
                } else {
                    let (cos, sin) = *trig.get_or_insert_with(|| (heading.cos(), heading.sin()));
                    Self::rotate_mount_offset_precomputed(
                        pos,
                        cos,
                        sin,
                        spec.offset,
                        spec.y_axis_scaling_bits,
                    )
                };
                Self::sync_turret_world_angle(turret, heading);
            }
            return;
        }
        // Single-pass zero-copy fast path for topologically ordered hierarchical/slaved units
        // (e.g. `heavy_tank`, `mammoth_tank`, `aa_missile_tank`, `turret_t2`) where every parent
        // precedes its child in turret index order.
        if self.modular_slots_used == 0 && turrets_topo_ordered {
            let pos = self.pos;
            let heading = self.heading;
            let mut hull_trig: Option<(Fixed, Fixed)> = None;
            let turret_count = self.turrets.len();
            for idx in 0..turret_count {
                let socket = self.turrets[idx].socket(idx);
                let Some(spec) = profile.turret_spec_ref(socket) else {
                    continue;
                };
                let (parent_pos, parent_angle, parent_precise, from_hull) = if let Some(p_idx) =
                    spec.parent_turret
                    && let Some(parent) = self.turrets.get(p_idx)
                {
                    (
                        parent.world_pos,
                        parent.world_angle,
                        parent
                            .has_precise_angle
                            .then_some(parent.world_angle_f32_bits),
                        false,
                    )
                } else {
                    (pos, heading, None, true)
                };
                let world_pos = if spec.offset == Vec2Fx::ZERO {
                    parent_pos
                } else if from_hull {
                    let (cos, sin) =
                        *hull_trig.get_or_insert_with(|| (heading.cos(), heading.sin()));
                    Self::rotate_mount_offset_precomputed(
                        parent_pos,
                        cos,
                        sin,
                        spec.offset,
                        spec.y_axis_scaling_bits,
                    )
                } else {
                    Self::rotate_mount_offset(
                        parent_pos,
                        parent_angle,
                        spec.offset,
                        spec.y_axis_scaling_bits,
                    )
                };
                let turret = &mut self.turrets[idx];
                turret.world_pos = world_pos;
                if spec.slave {
                    turret.world_angle = parent_angle;
                    if let Some(p_ang_bits) = parent_precise {
                        turret.world_angle_f32_bits = p_ang_bits;
                        turret.has_precise_angle = true;
                    } else {
                        turret.has_precise_angle = false;
                    }
                } else {
                    Self::sync_turret_world_angle(turret, parent_angle);
                }
            }
            return;
        }
        // Compute hierarchical turret depth (0 = hull-mounted, 1 = child, 2+ = grandchild...)
        // so arbitrary multi-level turret chains resolve in exact parent-before-child order even
        // when a child precedes its parent in source index (`P2SC-057`).
        let turret_count = self.turrets.len();
        let has_hierarchy = profile.turrets.iter().any(|s| s.parent_turret.is_some());
        let mut depths = [0_u8; 32];
        let mut max_depth = 0_u8;
        if has_hierarchy {
            for (idx, depth_slot) in depths.iter_mut().take(turret_count).enumerate() {
                let mut d = 0_u8;
                let mut cur = idx;
                while d < 8 {
                    let Some(weapon_id) = self.turrets.get(cur).map(|t| t.weapon_id) else {
                        break;
                    };
                    let socket = self.turrets[cur].socket(cur);
                    let Some(spec) = profile.turret_spec_for(socket, weapon_id) else {
                        break;
                    };
                    let Some(parent_idx) = spec.parent_turret else {
                        break;
                    };
                    if parent_idx == cur || parent_idx >= turret_count {
                        break;
                    }
                    cur = parent_idx;
                    d = d.saturating_add(1);
                }
                *depth_slot = d;
                if d > max_depth {
                    max_depth = d;
                }
            }
        }
        let passes = usize::from(max_depth).saturating_add(1);
        for pass in 0..passes {
            for idx in 0..turret_count {
                if has_hierarchy {
                    let d = if idx < depths.len() {
                        usize::from(depths[idx])
                    } else {
                        usize::from(max_depth)
                    };
                    if d != pass {
                        continue;
                    }
                }
                let Some(weapon_id) = self.turrets.get(idx).map(|t| t.weapon_id) else {
                    continue;
                };
                let socket = self.turrets[idx].socket(idx);
                let Some(spec) = profile.turret_spec_for(socket, weapon_id) else {
                    continue;
                };
                let (parent_pos, parent_angle) = if let Some(p_idx) = spec.parent_turret
                    && let Some(parent) = self.turrets.get(p_idx)
                {
                    (parent.world_pos, parent.world_angle)
                } else {
                    (self.pos, self.heading)
                };

                let world_pos = Self::rotate_mount_offset(
                    parent_pos,
                    parent_angle,
                    spec.offset,
                    spec.y_axis_scaling_bits,
                );

                if let Some(turret) = self.turrets.get_mut(idx) {
                    turret.world_pos = world_pos;
                    if spec.slave {
                        turret.world_angle = parent_angle;
                        let parent_precise = spec.parent_turret.and_then(|p_idx| {
                            self.turrets
                                .get(p_idx)
                                .filter(|p| p.has_precise_angle)
                                .map(|p| p.world_angle_f32_bits)
                        });
                        if let Some(turret) = self.turrets.get_mut(idx) {
                            if let Some(p_ang_bits) = parent_precise {
                                turret.world_angle_f32_bits = p_ang_bits;
                                turret.has_precise_angle = true;
                            } else {
                                turret.has_precise_angle = false;
                            }
                        }
                    } else {
                        Self::sync_turret_world_angle(turret, parent_angle);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod waypoint_queue_tests {
    use super::*;

    #[test]
    fn perf2_waypoint_queue_size_ops_and_postcard_wire_parity() {
        assert_eq!(core::mem::size_of::<WaypointQueue>(), 24);
        let p = |x: i16, y: i16| Vec2Fx::from_ints(x, y);

        let mut q = WaypointQueue::new();
        assert!(q.is_empty());
        assert_eq!(q.as_slice(), &[]);

        q.push(p(1, 2));
        assert_eq!(q.as_slice(), &[p(1, 2)]);
        q.push(p(3, 4));
        assert_eq!(q.as_slice(), &[p(1, 2), p(3, 4)]);
        assert!(matches!(q, WaypointQueue::Inline { len: 2, .. }));

        // Spill to heap on 3rd element and preserve canonical equality across inline/heap forms.
        q.push(p(5, 6));
        assert!(matches!(q, WaypointQueue::Heap(_)));
        assert_eq!(q.as_slice(), &[p(1, 2), p(3, 4), p(5, 6)]);

        let removed = q.remove(1);
        assert_eq!(removed, Some(p(3, 4)));
        assert_eq!(q.as_slice(), &[p(1, 2), p(5, 6)]);
        assert_eq!(q, WaypointQueue::from_vec(vec![p(1, 2), p(5, 6)]));

        q.insert(1, p(7, 8));
        assert_eq!(q.as_slice(), &[p(1, 2), p(7, 8), p(5, 6)]);

        q.splice(0..2, [p(9, 10)]);
        assert_eq!(q.as_slice(), &[p(9, 10), p(5, 6)]);

        q.splice(1..1, [p(11, 12), p(13, 14), p(15, 16)]);
        assert_eq!(
            q.as_slice(),
            &[p(9, 10), p(11, 12), p(13, 14), p(15, 16), p(5, 6)]
        );

        q.drain(1..4);
        assert_eq!(q.as_slice(), &[p(9, 10), p(5, 6)]);

        q.replace_from_slice(&[p(20, 21)]);
        assert!(matches!(q, WaypointQueue::Inline { len: 1, .. }));
        assert_eq!(q.as_slice(), &[p(20, 21)]);

        // Verify byte-for-byte postcard wire parity against `Vec<Vec2Fx>` across 0..=4 lengths.
        for items in [
            vec![],
            vec![p(1, 2)],
            vec![p(1, 2), p(3, 4)],
            vec![p(1, 2), p(3, 4), p(5, 6)],
            vec![p(1, 2), p(3, 4), p(5, 6), p(7, 8)],
        ] {
            let wq = WaypointQueue::from_vec(items.clone());
            let bytes_wq = postcard::to_allocvec(&wq).unwrap_or_default();
            let bytes_vec = postcard::to_allocvec(&items).unwrap_or_default();
            assert_eq!(bytes_wq, bytes_vec, "wire format must match Vec<Vec2Fx>");
            let decoded: WaypointQueue =
                postcard::from_bytes(&bytes_vec).unwrap_or_else(|_| WaypointQueue::new());
            assert_eq!(decoded.as_slice(), items.as_slice());
            if items.len() <= 2 {
                assert!(
                    matches!(decoded, WaypointQueue::Inline { .. }),
                    "deserialized <=2 waypoints must stay inline without heap allocation"
                );
            }
        }
    }
}
