//! Unified per-producer action work queue, millisecond-clock cooldowns,
//! conversions, ordnance construction, multi-launch silos, and phase-locked
//! movement holds (`T01`–`T08`, `T19`, `T20`, `T23`).

use rw_types::{
    AbilityId, Fixed, MoveDomain, PlayerId, TeamId, UnitId, UnitTypeId, Vec2Fx, WeaponId,
};
use serde::{Deserialize, Serialize};

use crate::VisualEffectKind;
use crate::events::TickEvents;
use crate::specs::DiveModel;
use crate::unit::UnitState;
use crate::world::SimWorld;

/// Kind of work entry scheduled in a producer's unified [`UnitState::work_queue`].
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum ActionWorkKind {
    /// Unit production or structure upgrade/revert (mirrored in `UnitState::production_queue`).
    ProduceUnit {
        unit_type: UnitTypeId,
        is_upgrade: bool,
    },
    /// Strategic nuclear warhead manufacturing (`T05`).
    BuildNuke,
    /// Strategic anti-nuke interceptor manufacturing (`T05`).
    BuildAntiNuke,
    /// High-priority nuclear launch preparation (`T07`, 3.5 s = 210 updates).
    LaunchNuke { target: Vec2Fx, weapon_id: WeaponId },
    /// Deploy / undeploy chassis conversion (`T01`: Mobile Turret, Support Hovertank).
    DeployConvert { target_deployed: bool },
    /// Air / ground transform conversion (`T01`: Flying Mech).
    TransformConvert { target_air: bool },
    /// Nautilus dive / surface conversion (`T02`, high priority).
    NautilusSubmerge { target_submerged: bool },
    /// Support Hovertank Blink installation (`T05`, 50 s at ×3 = 1001 updates).
    InstallBlink,
    /// Timed Blink teleport cast (`T04` / `T19` / `T20`).
    CastBlink {
        target: Vec2Fx,
        ability_id: AbilityId,
        cooldown_ms: i32,
        is_modular: bool,
    },
    /// Nautilus scout pod launch cast (`T03` / `T04` / `T19` / `T20`).
    LaunchScoutPod {
        target: Vec2Fx,
        payload: UnitTypeId,
        count: u16,
        ability_id: AbilityId,
        cooldown_ms: i32,
    },
    /// Bug Bee timed ground detonation (`T23`, 1 s = 61 updates, cancelable, survives Stop).
    BugBeeExplode { ability_id: AbilityId },
}

/// Returns `true` when queued `kind` matches explicit cancellation identity `action`.
#[must_use]
pub fn cancel_work_matches(action: rw_types::CancelWorkTarget, kind: &ActionWorkKind) -> bool {
    use rw_types::CancelWorkTarget as T;
    match (action, kind) {
        (
            T::ProduceUnit(ut),
            ActionWorkKind::ProduceUnit {
                unit_type,
                is_upgrade: false,
            },
        )
        | (
            T::Upgrade(ut),
            ActionWorkKind::ProduceUnit {
                unit_type,
                is_upgrade: true,
            },
        ) => *unit_type == ut,
        (T::BuildNuke, ActionWorkKind::BuildNuke)
        | (T::BuildAntiNuke, ActionWorkKind::BuildAntiNuke)
        | (T::BlinkUpgrade, ActionWorkKind::InstallBlink)
        | (T::BeeExplode, ActionWorkKind::BugBeeExplode { .. })
        | (T::LaunchNuke, ActionWorkKind::LaunchNuke { .. })
        | (T::LaunchScoutPod, ActionWorkKind::LaunchScoutPod { .. })
        | (T::CastBlink, ActionWorkKind::CastBlink { .. })
        | (T::DeployConvert, ActionWorkKind::DeployConvert { .. })
        | (T::TransformConvert, ActionWorkKind::TransformConvert { .. })
        | (T::NautilusSubmerge, ActionWorkKind::NautilusSubmerge { .. }) => true,
        _ => false,
    }
}

/// Returns `true` when queued `kind` matches explicit cancellation identity `action`
/// for a producer whose canonical revert target (if any) is `revert_target`.
#[must_use]
pub fn cancel_work_matches_for(
    action: rw_types::CancelWorkTarget,
    kind: &ActionWorkKind,
    revert_target: Option<UnitTypeId>,
) -> bool {
    if let (
        rw_types::CancelWorkTarget::Revert,
        ActionWorkKind::ProduceUnit {
            unit_type,
            is_upgrade: true,
        },
    ) = (action, kind)
    {
        return revert_target == Some(*unit_type);
    }
    cancel_work_matches(action, kind)
}

/// One committed work entry in a producer's shared FIFO / priority queue (`T05`, `T06`).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ActionWorkItem {
    /// Monotonic world-unique identifier for exact withdrawal (`T06`).
    pub id: u64,
    /// Action payload executed upon reaching `progress >= 1.0`.
    pub kind: ActionWorkKind,
    /// Upfront credits paid when queued (refunded once on withdrawal).
    pub paid_credits: i32,
    /// Player credited on withdrawal.
    pub payer: PlayerId,
    /// Raw binary32 per-update progress rate before applying producer factory speed multiplier.
    pub rate_bits: u32,
    /// Binary32 accumulated fraction (`-1.0` before first head update; completes at `>= 1.0`).
    pub progress_bits: u32,
    /// High-priority entries preempt normal entries without losing normal entries' progress.
    pub high_priority: bool,
    /// Whether the player may withdraw this committed entry (`T06`).
    pub cancelable: bool,
    /// Whether the unit is movement-locked while this entry is the active head (`T20`).
    pub cannot_move: bool,
    /// Cached whole remaining ticks for O(1) mirror sync (`CB-019`).
    pub cached_remaining_ticks: u16,
    /// Cached factory speed `cx` bits paired with `cached_remaining_ticks` (`CB-019`).
    pub cached_factory_speed_bits: u32,
}

impl ActionWorkItem {
    /// Creates a fresh work entry whose progress starts uninitialized (`-1.0`).
    #[must_use]
    #[expect(
        clippy::too_many_arguments,
        reason = "constructs explicit action queue metadata matching authored action properties"
    )]
    pub fn new(
        id: u64,
        kind: ActionWorkKind,
        paid_credits: i32,
        payer: PlayerId,
        rate: f32,
        high_priority: bool,
        cancelable: bool,
        cannot_move: bool,
    ) -> Self {
        let normalized_rate = if rate >= 1.0_f32 { 1_000.0_f32 } else { rate };
        Self {
            id,
            kind,
            paid_credits,
            payer,
            rate_bits: normalized_rate.to_bits(),
            progress_bits: (-1.0_f32).to_bits(),
            high_priority,
            cancelable,
            cannot_move,
            cached_remaining_ticks: 0,
            cached_factory_speed_bits: 0,
        }
    }

    /// Returns the accumulated binary32 fraction clamped to `[0.0, 1.0]`.
    #[must_use]
    pub fn progress_fraction(&self) -> f32 {
        let p = f32::from_bits(self.progress_bits);
        if p < 0.0_f32 { 0.0_f32 } else { p.min(1.0_f32) }
    }
}

/// Converts authored `cooldown_seconds` into the exact binary32-truncated millisecond
/// duration (`trunc((seconds * 60f) * 16.666666f)`) used by the simulation clock (`T04`).
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "intentional signed 32-bit saturating truncation matching binary32 clock arithmetic"
)]
pub fn cooldown_duration_ms(seconds: f32) -> i32 {
    if seconds <= 0.0_f32 {
        0
    } else {
        ((seconds * 60.0_f32) * 16.666_666_f32) as i32
    }
}

/// Returns `true` when an ability cooldown expiry timestamp has elapsed (`!(expiry > sim_clock_ms)`).
#[inline]
#[must_use]
pub const fn is_cooldown_ready_ms(expiry_ms: i32, sim_clock_ms: i32) -> bool {
    expiry_ms <= sim_clock_ms
}

impl SimWorld {
    /// Returns the live factory speed multiplier for `unit_type`.
    #[must_use]
    pub(crate) fn producer_factory_speed(&self, unit_type: UnitTypeId) -> f32 {
        if let Some(ov) = self.work_rules(unit_type).factory_speed {
            return ov.max(0.01_f32);
        }
        let pct = self.profile_for(unit_type).production_speed_mult_pct.max(1);
        f32::from(pct) / 100.0_f32
    }

    /// Allocates a monotonic work queue entry ID.
    pub(crate) fn allocate_work_item_id(&mut self) -> u64 {
        self.next_work_item_id = self.next_work_item_id.saturating_add(1);
        self.next_work_item_id
    }

    /// Enqueues `item` into `unit_id`'s unified work queue (`T05`), placing high-priority
    /// entries after existing high-priority entries and normal entries at the back.
    pub(crate) fn enqueue_work_item(&mut self, unit_id: UnitId, mut item: ActionWorkItem) -> u64 {
        let id = self.allocate_work_item_id();
        item.id = id;
        let (cx, nuke_total_ticks, anti_nuke_total_ticks) =
            self.units.get(unit_id).map_or((1.0_f32, 3334, 1429), |u| {
                let nuke_t = self
                    .profile_for(u.unit_type)
                    .nuke_spec
                    .map_or(3334, |s| s.build_ticks.max(1));
                let anti_t = self
                    .effective_anti_nuke_spec(u.unit_type, u.modular_has_anti_nuke)
                    .map_or(1429, |s| s.build_ticks.max(1));
                (self.producer_factory_speed(u.unit_type), nuke_t, anti_t)
            });
        if let Some(u) = self.units.get_mut(unit_id) {
            item.cached_factory_speed_bits = cx.max(0.01_f32).to_bits();
            item.cached_remaining_ticks =
                compute_remaining_work_ticks_exact(item.progress_bits, item.rate_bits, cx);
            let inserted_idx = if item.high_priority {
                let insert_at = u
                    .work_queue
                    .iter()
                    .take_while(|existing| existing.high_priority)
                    .count();
                u.work_queue.insert(insert_at, item);
                insert_at
            } else {
                let pos = u.work_queue.len();
                u.work_queue.push(item);
                pos
            };
            // CB-033: Multi-tick `cannot_move` actions latch in `tick_producer_work` after
            // `tick_movement` so cruising units complete their enqueue-tick movement step;
            // single-tick (`rate >= 1.0`) conversions latch immediately because they complete
            // on the enqueue tick itself.
            if inserted_idx == 0
                && u.work_queue[0].cannot_move
                && f32::from_bits(u.work_queue[0].rate_bits) >= 1.0_f32
            {
                u.action_move_locked = true;
            }
            sync_unit_work_mirrors_with_ordnance(u, cx, nuke_total_ticks, anti_nuke_total_ticks);
        }
        id
    }

    /// Records a completion-time cooldown expiry on `uid` for `ability_id` (`T04`).
    pub(crate) fn start_ability_cooldown_ms(
        &mut self,
        uid: UnitId,
        ability_id: AbilityId,
        cooldown_ms: i32,
    ) {
        if cooldown_ms <= 0 {
            return;
        }
        let Some(u_type) = self.units.get(uid).map(|u| u.unit_type) else {
            return;
        };
        let Some(slot_idx) = self.unit_abilities(u_type).position(|a| a.id == ability_id) else {
            return;
        };
        let expiry = self.sim_clock_ms.saturating_add(cooldown_ms);
        if let Some(u) = self.units.get_mut(uid) {
            if u.ability_cooldown_until_ms.len() <= slot_idx {
                u.ability_cooldown_until_ms.resize(slot_idx + 1, 0);
            }
            u.ability_cooldown_until_ms[slot_idx] = expiry;
            if let Some(cd) = u.ability_cooldowns.get_mut(slot_idx) {
                let rem = expiry.saturating_sub(self.sim_clock_ms).max(0);
                *cd = u32::try_from((i64::from(rem) * 60 + 999) / 1_000).unwrap_or(0);
            }
        }
    }

    /// Checks whether `ability_id` on `uid` is off cooldown according to `sim_clock_ms` (`T04`).
    #[must_use]
    pub(crate) fn is_unit_ability_ready_ms(&self, uid: UnitId, slot_idx: usize) -> bool {
        let Some(u) = self.units.get(uid) else {
            return false;
        };
        let expiry = u
            .ability_cooldown_until_ms
            .get(slot_idx)
            .copied()
            .unwrap_or(0);
        is_cooldown_ready_ms(expiry, self.sim_clock_ms)
    }

    /// Withdraws a committed work entry by its stable entry ID (`T06`), refunding its paid
    /// credits once to the paying player. Returns `true` if the entry was found and removed.
    pub fn cancel_work_item_by_id(
        &mut self,
        team: TeamId,
        producer_id: UnitId,
        entry_id: u64,
    ) -> bool {
        let Some(idx) = self.units.get(producer_id).and_then(|u| {
            if u.team != team || u.is_embarked() {
                return None;
            }
            u.work_queue
                .iter()
                .position(|item| item.id == entry_id && item.cancelable)
        }) else {
            return false;
        };
        self.remove_work_item_at(producer_id, idx)
    }

    /// Withdraws the newest (last) cancelable work entry matching `predicate` (`T06`),
    /// matching backward action-ID cancellation semantics.
    pub fn cancel_newest_work_item(
        &mut self,
        team: TeamId,
        producer_id: UnitId,
        predicate: impl Fn(&ActionWorkKind) -> bool,
    ) -> bool {
        let Some(idx) = self.units.get(producer_id).and_then(|u| {
            if u.team != team || u.is_embarked() {
                return None;
            }
            u.work_queue
                .iter()
                .rposition(|item| item.cancelable && predicate(&item.kind))
        }) else {
            return false;
        };
        self.remove_work_item_at(producer_id, idx)
    }

    /// Withdraws a committed cancelable work entry by queue index (`PlayerCommand::CancelProduction`).
    pub(crate) fn cancel_work_item_by_slot(
        &mut self,
        team: TeamId,
        producer_id: UnitId,
        slot_index: usize,
    ) -> bool {
        let Some(idx) = self.units.get(producer_id).and_then(|u| {
            if u.team != team || u.is_embarked() {
                return None;
            }
            if let Some(item) = u.work_queue.get(slot_index)
                && item.cancelable
            {
                return Some(slot_index);
            }
            None
        }) else {
            return false;
        };
        self.remove_work_item_at(producer_id, idx)
    }

    fn remove_work_item_at(&mut self, producer_id: UnitId, idx: usize) -> bool {
        let (cx, nuke_spec, anti_nuke_spec) = match self.units.get(producer_id) {
            Some(u) => (
                self.producer_factory_speed(u.unit_type),
                self.profile_for(u.unit_type).nuke_spec,
                self.effective_anti_nuke_spec(u.unit_type, u.modular_has_anti_nuke),
            ),
            None => return false,
        };
        let nuke_total_ticks = nuke_spec.map_or(3334, |s| s.build_ticks.max(1));
        let anti_nuke_total_ticks = anti_nuke_spec.map_or(1429, |s| s.build_ticks.max(1));
        let Some((payer, refund)) = self.units.get_mut(producer_id).and_then(|u| {
            if idx >= u.work_queue.len() || !u.work_queue[idx].cancelable {
                return None;
            }
            let removed = u.work_queue.remove(idx);
            match removed.kind {
                ActionWorkKind::ProduceUnit { is_upgrade, .. } => {
                    // Remove the corresponding entry from `production_queue`.
                    let prod_idx = u
                        .work_queue
                        .iter()
                        .take(idx)
                        .filter(|item| matches!(item.kind, ActionWorkKind::ProduceUnit { .. }))
                        .count();
                    if prod_idx < u.production_queue.len() {
                        let _ = u.production_queue.remove(prod_idx);
                        if prod_idx == 0 {
                            u.production_progress_rem = 0;
                        }
                    }
                    if is_upgrade {
                        u.upgrade = None;
                    }
                }
                ActionWorkKind::LaunchNuke { .. } => {
                    // CB-016 / P2SC-010: Refund consumed silo warhead ammo on launch cancellation
                    // without clamping away paid warheads.
                    u.stored_nukes = u.stored_nukes.saturating_add(1);
                }
                ActionWorkKind::NautilusSubmerge { .. } => {
                    // CB-016: Revert dive/surface target back to current live form.
                    u.submerge_target = crate::movement::nautilus_is_sub_form(u);
                }
                ActionWorkKind::DeployConvert { .. } => {
                    u.deploy_target_state = u.is_deployed;
                }
                ActionWorkKind::TransformConvert { .. } => {
                    u.transform_ticks = 0;
                    u.transform_target_air = u.move_domain == rw_types::MoveDomain::Air;
                }
                _ => {}
            }
            u.action_move_locked = u.work_queue.first().is_some_and(|w| w.cannot_move);
            sync_unit_work_mirrors_with_ordnance(u, cx, nuke_total_ticks, anti_nuke_total_ticks);
            Some((removed.payer, removed.paid_credits))
        }) else {
            return false;
        };
        if refund > 0 {
            self.add_player_credits(payer, refund);
        }
        true
    }

    /// Advances the unified per-producer work queue (`T01`–`T07`, `T19`, `T20`, `T23`)
    /// after movement so `action_move_locked` (`T20`) latches cleanly at the end of the update.
    #[expect(
        clippy::too_many_lines,
        reason = "single-pass deterministic head-only producer work advancement and completion dispatch"
    )]
    pub(crate) fn tick_producer_work(&mut self, events: &mut TickEvents) -> bool {
        struct Completion {
            unit_id: UnitId,
            kind: ActionWorkKind,
            payer: PlayerId,
            paid_credits: i32,
        }

        let sim_clock = self.sim_clock_ms;
        let mut completions: Vec<Completion> = Vec::new();
        let check_nautilus = self.nautilus_presence != 1;
        let mut any_nautilus_hull = false;
        let mut any_eligible_nautilus = false;
        let len = self.units.len();
        for idx in 0..len {
            let Some((uid, unit_type, under_construction, is_embarked)) =
                self.units.get_dense(idx).and_then(|u| {
                    if check_nautilus
                        && self.profile_for(u.unit_type).dive_model
                            == crate::specs::DiveModel::Nautilus
                    {
                        any_nautilus_hull = true;
                        if !u.under_construction && !u.is_embarked() {
                            any_eligible_nautilus = true;
                        }
                    }
                    if u.work_queue.is_empty()
                        && u.ability_cooldown_until_ms.is_empty()
                        && !u.action_move_locked
                    {
                        return None;
                    }
                    Some((u.id, u.unit_type, u.under_construction, u.is_embarked()))
                })
            else {
                continue;
            };
            // Keep display cooldown counters synchronized with millisecond expiries (`T04`).
            if let Some(u) = self.units.get_dense_mut(idx) {
                for (slot_idx, cd) in u.ability_cooldowns.iter_mut().enumerate() {
                    let expiry = u
                        .ability_cooldown_until_ms
                        .get(slot_idx)
                        .copied()
                        .unwrap_or(0);
                    let rem = expiry.saturating_sub(sim_clock).max(0);
                    *cd = if rem == 0 {
                        0
                    } else {
                        u32::try_from((i64::from(rem) * 60 + 999) / 1_000).unwrap_or(1)
                    };
                }
            }
            if under_construction || is_embarked {
                if let Some(u) = self.units.get_dense_mut(idx) {
                    u.action_move_locked = false;
                }
                continue;
            }
            let cx = self.producer_factory_speed(unit_type);
            let nuke_spec = self.profile_for(unit_type).nuke_spec;
            let anti_nuke_spec = self
                .units
                .get_dense(idx)
                .and_then(|u| self.effective_anti_nuke_spec(u.unit_type, u.modular_has_anti_nuke));
            let nuke_total_ticks = nuke_spec.map_or(3334, |s| s.build_ticks.max(1));
            let anti_nuke_total_ticks = anti_nuke_spec.map_or(1429, |s| s.build_ticks.max(1));
            let rules = *self.work_rules_ref(unit_type);

            let Some(u) = self.units.get_dense_mut(idx) else {
                continue;
            };
            if u.work_queue.is_empty() {
                u.action_move_locked = false;
                u.deploy_transition_ticks = 0;
                u.transform_ticks = 0;
                u.blink_install_ticks = 0;
                u.blink_cast_ticks = 0;
                u.scout_bot_cast_ticks = 0;
                u.bee_explode_ticks = 0;
                u.pending_nuke_launch = None;
                continue;
            }

            let head_kind = u.work_queue[0].kind;
            let head_cannot_move = u.work_queue[0].cannot_move;
            if matches!(
                head_kind,
                ActionWorkKind::DeployConvert {
                    target_deployed: true
                }
            ) && let (Some(goal), Some(form)) = (rules.deploy_heading, rules.motion)
            {
                let (heading, _, _) = crate::kinematics::step_yaw_m05(
                    u.signed_heading_deg(),
                    &mut u.motion,
                    form,
                    goal,
                    true,
                    true,
                    false,
                );
                u.set_signed_heading_deg(heading);
            }
            // CB-015: Never double-advance a producer whose queue head already stepped in
            // `tick_factories` earlier this tick (e.g. a `ProduceUnit` that just completed ahead
            // of a non-production action).
            if matches!(head_kind, ActionWorkKind::ProduceUnit { .. })
                || self.scratch_factory_stepped.contains(&uid)
            {
                u.action_move_locked = head_cannot_move;
                if u.action_move_locked {
                    u.vel = Vec2Fx::ZERO;
                    u.motion.throttle = 0;
                    u.motion.vel_px_bits = [0, 0];
                }
                continue;
            }

            // P2SC-010 / H1-01: `max_stored` is enforced at enqueue admission; never stall
            // an already-paid `BuildNuke`/`BuildAntiNuke` item in the queue.
            {
                let item = &mut u.work_queue[0];
                let mut e = f32::from_bits(item.progress_bits);
                if e < 0.0_f32 {
                    e = 0.0_f32;
                }
                let step = f32::from_bits(item.rate_bits) * cx;
                e += step;
                item.progress_bits = e.to_bits();
                let cx_bits = cx.max(0.01_f32).to_bits();
                if item.cached_factory_speed_bits == cx_bits && item.cached_remaining_ticks > 0 {
                    let dec = item.cached_remaining_ticks.saturating_sub(1);
                    item.cached_remaining_ticks = if e >= 1.0_f32 { 0 } else { dec.max(1) };
                } else {
                    item.cached_factory_speed_bits = cx_bits;
                    item.cached_remaining_ticks =
                        compute_remaining_work_ticks_exact(item.progress_bits, item.rate_bits, cx);
                }

                // Sync progress display mirrors for HUD/tests.
                let frac = e.clamp(0.0_f32, 1.0_f32);
                match head_kind {
                    ActionWorkKind::BuildNuke => {
                        #[expect(
                            clippy::cast_possible_truncation,
                            clippy::cast_sign_loss,
                            clippy::cast_precision_loss,
                            reason = "progress fraction scaled to display ticks"
                        )]
                        let disp = (frac * (nuke_total_ticks as f32)) as u32;
                        u.nuke_build_progress = disp;
                    }
                    ActionWorkKind::BuildAntiNuke => {
                        #[expect(
                            clippy::cast_possible_truncation,
                            clippy::cast_sign_loss,
                            clippy::cast_precision_loss,
                            reason = "progress fraction scaled to display ticks"
                        )]
                        let disp = (frac * (anti_nuke_total_ticks as f32)) as u32;
                        u.anti_nuke_build_progress = disp;
                    }
                    _ => {}
                }

                if e >= 1.0_f32 {
                    let done = u.work_queue.remove(0);
                    if matches!(done.kind, ActionWorkKind::BuildNuke) {
                        u.nuke_build_progress = 0;
                    } else if matches!(done.kind, ActionWorkKind::BuildAntiNuke) {
                        u.anti_nuke_build_progress = 0;
                    }
                    completions.push(Completion {
                        unit_id: uid,
                        kind: done.kind,
                        payer: done.payer,
                        paid_credits: done.paid_credits,
                    });
                }
            }

            // T20: Preserve active head lock through its completion update.
            u.action_move_locked = head_cannot_move;
            if u.action_move_locked {
                u.vel = Vec2Fx::ZERO;
                u.motion.throttle = 0;
                u.motion.vel_px_bits = [0, 0];
            }
            sync_unit_work_mirrors_with_ordnance(u, cx, nuke_total_ticks, anti_nuke_total_ticks);
        }

        // CB-015: Always clear per-tick factory-stepped tracking after producer work finishes
        // so stale IDs never persist into later ticks when `tick_factories` early-returns.
        self.scratch_factory_stepped.clear();

        let had_completions = !completions.is_empty();
        if check_nautilus {
            self.nautilus_presence = if any_nautilus_hull { 2 } else { 1 };
        }
        for comp in completions {
            self.nautilus_presence = 0;
            self.complete_action_work_item_with_payment(
                comp.unit_id,
                comp.kind,
                comp.payer,
                comp.paid_credits,
                events,
            );
        }

        // Advance Nautilus vertical physics immediately after producer work completion
        // so completed dive/surface conversions begin depth motion on the same tick.
        let nautilus_changed = if any_eligible_nautilus || had_completions {
            self.tick_nautilus_vertical()
        } else {
            false
        };
        had_completions || nautilus_changed
    }

    pub(crate) fn complete_action_work_item(
        &mut self,
        uid: UnitId,
        kind: ActionWorkKind,
        events: &mut TickEvents,
    ) {
        self.complete_action_work_item_with_payment(uid, kind, PlayerId(0), 0, events);
    }

    #[expect(
        clippy::too_many_lines,
        reason = "dispatches every unified action completion callback cleanly in one place"
    )]
    pub(crate) fn complete_action_work_item_with_payment(
        &mut self,
        uid: UnitId,
        kind: ActionWorkKind,
        payer: PlayerId,
        paid_credits: i32,
        events: &mut TickEvents,
    ) {
        let Some(unit_type) = self.units.get(uid).map(|u| u.unit_type) else {
            return;
        };
        // CB-020: Copy only the needed scalar fields instead of cloning the full 128-field
        // `UnitSimProfile` (including 7 heap `Vec`s) on every action completion.
        let (
            nuke_spec,
            deployed_radius,
            deployed_max_shield,
            deployed_reload_mult_pct,
            speed_scale_pct,
            max_module_slots,
        ) = {
            let p = self.profile_for(unit_type);
            (
                p.nuke_spec,
                p.deployed_radius,
                p.deployed_max_shield,
                p.deployed_reload_mult_pct,
                p.speed_scale_pct,
                p.max_module_slots,
            )
        };

        let cx = self.producer_factory_speed(unit_type);
        let anti_nuke_spec = self
            .units
            .get(uid)
            .and_then(|u| self.effective_anti_nuke_spec(u.unit_type, u.modular_has_anti_nuke));

        match kind {
            ActionWorkKind::ProduceUnit { .. } => {}
            ActionWorkKind::BuildNuke => {
                if nuke_spec.is_some()
                    && let Some(u) = self.units.get_mut(uid)
                {
                    u.stored_nukes = u.stored_nukes.saturating_add(1);
                    sync_unit_work_mirrors(u, cx);
                }
            }
            ActionWorkKind::BuildAntiNuke => {
                if anti_nuke_spec.is_some()
                    && let Some(u) = self.units.get_mut(uid)
                {
                    u.stored_anti_nukes = u.stored_anti_nukes.saturating_add(1);
                    sync_unit_work_mirrors(u, cx);
                }
            }
            ActionWorkKind::LaunchNuke { target, weapon_id } => {
                self.launch_warhead(
                    uid,
                    crate::unit::PendingNukeLaunch {
                        target,
                        ticks_remaining: 0,
                        weapon_id,
                    },
                    events,
                );
            }
            ActionWorkKind::DeployConvert { target_deployed } => {
                let (proto_shield, proto_radius, proto_is_structure, deployed_is_building) = self
                    .registry
                    .unit(unit_type)
                    .map_or((0, Fixed::ONE, false, false), |pr| {
                        (
                            pr.max_shield.max(0),
                            pr.radius,
                            pr.traits.is_structure.unwrap_or(false),
                            pr.traits.footprint_tiles.is_some(),
                        )
                    });
                let mut structure_changed = false;
                if let Some(u) = self.units.get_mut(uid) {
                    let prev_structure = u.is_structure;
                    u.is_deployed = target_deployed;
                    self.building_obstacles_dirty = true;
                    u.deploy_target_state = target_deployed;
                    u.deploy_transition_ticks = 0;
                    if deployed_is_building {
                        u.is_structure = if target_deployed {
                            true
                        } else {
                            proto_is_structure
                        };
                    }
                    structure_changed = u.is_structure != prev_structure;
                    if target_deployed {
                        u.move_speed = Fixed::ZERO;
                        u.vel = Vec2Fx::ZERO;
                        if let Some(dr) = deployed_radius {
                            u.radius = dr;
                        }
                        if deployed_max_shield > 0 && u.max_shield < deployed_max_shield {
                            u.max_shield = deployed_max_shield;
                            u.set_shield(0);
                        }
                    } else {
                        u.move_speed = u.base_move_speed;
                        u.radius = proto_radius;
                        u.max_shield = proto_shield;
                        u.set_shield_balance(u.shield_balance());
                    }
                    // CB-033: Re-evaluate movement lock against newly exposed queue head.
                    u.action_move_locked = u.work_queue.first().is_some_and(|w| w.cannot_move);
                    // G55: Clamp active mount reload and warmup to the new form's bounds.
                    let profile = self
                        .unit_profiles
                        .get(unit_type.0)
                        .unwrap_or(&self.default_unit_profile);
                    for (slot, t) in u.turrets.iter_mut().enumerate() {
                        let Some(spec) = profile.turret_spec_for(t.socket(slot), t.weapon_id)
                        else {
                            continue;
                        };
                        let w_proto = self.registry.weapon(t.weapon_id);
                        let w_prof = self
                            .weapon_profiles
                            .get(t.weapon_id.0)
                            .copied()
                            .unwrap_or(self.default_weapon_profile);
                        let max_delay = if target_deployed {
                            spec.deployed_delay_ticks_f32_bits.map(f32::from_bits)
                        } else {
                            None
                        }
                        .or_else(|| spec.reload_delay_ticks_f32_bits.map(f32::from_bits))
                        .or_else(|| w_prof.reload_delay_ticks_f32_bits.map(f32::from_bits))
                        .unwrap_or_else(|| {
                            let base = w_proto.map_or(1, |w| w.reload_ticks);
                            if target_deployed && deployed_reload_mult_pct != 100 {
                                let scaled = u32::try_from(
                                    u64::from(base)
                                        .saturating_mul(u64::from(deployed_reload_mult_pct))
                                        / 100,
                                )
                                .unwrap_or(base)
                                .max(1);
                                #[expect(
                                    clippy::cast_precision_loss,
                                    reason = "reload ticks are well within f32 exact integer range"
                                )]
                                {
                                    scaled as f32
                                }
                            } else {
                                #[expect(
                                    clippy::cast_precision_loss,
                                    reason = "reload ticks are well within f32 exact integer range"
                                )]
                                {
                                    base as f32
                                }
                            }
                        });
                        let cur_rem = if t.reload_remaining_f32_bits != 0 {
                            f32::from_bits(t.reload_remaining_f32_bits)
                        } else {
                            #[expect(
                                clippy::cast_precision_loss,
                                reason = "reload ticks are well within f32 exact integer range"
                            )]
                            {
                                t.reload_remaining as f32
                            }
                        };
                        if cur_rem > max_delay && cur_rem < 9_000.0_f32 {
                            t.reload_remaining_f32_bits = max_delay.to_bits();
                            #[expect(
                                clippy::cast_possible_truncation,
                                clippy::cast_sign_loss,
                                reason = "clamped nonnegative reload ticks"
                            )]
                            {
                                t.reload_remaining = max_delay.ceil().max(0.0_f32) as u32;
                            }
                        }
                        let max_warm = f32::from(spec.warmup_ticks);
                        let cur_warm = if t.warmup_f32_bits != 0 {
                            f32::from_bits(t.warmup_f32_bits)
                        } else {
                            f32::from(t.warmup_progress)
                        };
                        if cur_warm > max_warm {
                            t.warmup_f32_bits = max_warm.to_bits();
                            t.warmup_progress = spec.warmup_ticks;
                        }
                    }
                }
                // CB-034: Immediately synchronize pathing obstacles and clear overlapping wrecks
                // when a timed building deploy changes `is_structure`.
                if structure_changed {
                    self.sync_pathing_building_obstacles();
                }
                if target_deployed
                    && self
                        .units
                        .get(uid)
                        .is_some_and(|u| u.is_deployed && self.occupies_grid(u))
                    && let Some(clear_area) = self.units.get(uid).map(|u| {
                        let anchor = self.structure_anchor(u);
                        self.construction_footprint(u.unit_type, anchor)
                    })
                {
                    let overlapping_wrecks: Vec<_> = self
                        .wrecks
                        .dense_slice()
                        .iter()
                        .filter(|w| clear_area.contains(self.map.world_to_tile(w.pos)))
                        .map(|w| w.id)
                        .collect();
                    for wid in overlapping_wrecks {
                        let _ = self.wrecks.remove(wid);
                    }
                }
            }
            ActionWorkKind::TransformConvert { target_air } => {
                // P3SC-006: Re-validate `MoveDomain::Land` passability at completion so a cruising
                // Flying Mech (or one with a newly built structure beneath it) never lands onto
                // DeepWater, cliffs, or impassable building footprints.
                let landing_blocked = !target_air
                    && !self.units.get(uid).is_some_and(|u| {
                        self.map.tile_at(self.map.world_to_tile(u.pos)).is_some()
                            && self.is_pos_passable_ext(u.pos, MoveDomain::Land, false)
                    });
                if landing_blocked {
                    if paid_credits > 0 {
                        self.add_player_credits(payer, paid_credits);
                    }
                    if let Some(u) = self.units.get_mut(uid) {
                        u.transform_ticks = 0;
                        u.action_move_locked = u.work_queue.first().is_some_and(|w| w.cannot_move);
                    }
                } else {
                    let (domain, speed, turn, _) =
                        self.resolve_transform_form(unit_type, target_air);
                    if let Some(u) = self.units.get_mut(uid) {
                        u.move_domain = domain;
                        u.turn_rate_per_tick = turn;
                        u.base_move_speed = crate::specs::scale_speed_pct(speed, speed_scale_pct);
                        u.move_speed = u.base_move_speed;
                        u.transform_ticks = 0;
                        u.action_move_locked = u.work_queue.first().is_some_and(|w| w.cannot_move);
                    }
                    self.spatial_combat_clean = false;
                }
            }
            ActionWorkKind::NautilusSubmerge { target_submerged } => {
                // CB-054: Re-verify water before completing a queued dive so land displacement
                // never flips `sub_form = true` on dry terrain.
                let pos_over_water = self
                    .units
                    .get(uid)
                    .is_some_and(|u| self.is_water_or_under_bridge_at(u.pos));
                let effective_sub = target_submerged && pos_over_water;
                if let Some(u) = self.units.get_mut(uid) {
                    u.submerge_target = effective_sub;
                    crate::movement::set_nautilus_sub_form(u, effective_sub);
                    u.action_move_locked = u.work_queue.first().is_some_and(|w| w.cannot_move);
                }
            }
            ActionWorkKind::InstallBlink => {
                if let Some(u) = self.units.get_mut(uid) {
                    u.has_blink_upgrade = true;
                    u.blink_install_ticks = 0;
                }
            }
            ActionWorkKind::CastBlink {
                target,
                ability_id,
                cooldown_ms,
                is_modular,
            } => {
                if !is_modular {
                    self.start_ability_cooldown_ms(uid, ability_id, cooldown_ms);
                }
                let still_has_blink = self.units.get(uid).is_some_and(|u| {
                    max_module_slots > 0 || (u.has_blink_upgrade && !u.is_deployed)
                });
                if still_has_blink
                    && self.is_modular_blink_target_clear(uid, target)
                    && let Some((origin, team, owner)) =
                        self.units.get(uid).map(|u| (u.pos, u.team, u.owner))
                {
                    if let Some(u) = self.units.get_mut(uid) {
                        u.pos = target;
                        u.prev_pos = target;
                        u.anchor_pos = target;
                        u.vel = Vec2Fx::ZERO;
                        u.motion.drive_pos = [0, 0];
                        u.motion.vel_px_bits = [0, 0];
                        u.motion.throttle = 0;
                        let profile = self
                            .unit_profiles
                            .get(unit_type.0)
                            .unwrap_or(&self.default_unit_profile);
                        u.update_turret_world_transforms(profile);
                    }
                    // P3SC-011: Keep embarked cargo tree synchronized with teleported carrier.
                    self.sync_cargo_positions(uid, target, true);
                    self.fog.add_temp_area_reveal_for_viewer(
                        team,
                        Some(owner),
                        origin,
                        15,
                        360,
                        self.tick,
                    );
                    self.fog_dirty = true;
                }
            }
            ActionWorkKind::LaunchScoutPod {
                target,
                payload,
                count,
                ability_id,
                cooldown_ms,
            } => {
                self.start_ability_cooldown_ms(uid, ability_id, cooldown_ms);
                // Defer projectile spawn until after `tick_projectiles` in `tick_combat` so newly
                // released pods begin at age 0 without advancing on their launch tick.
                self.pending_scout_releases
                    .push((uid, target, payload, count));
            }
            ActionWorkKind::BugBeeExplode { .. } => {
                self.detonate_bee_ground(uid, events);
            }
        }
    }

    /// Unified dive/surface eligibility check shared by `SetSubmerged` and `SubmergeToggle` (`T02`/`T08`).
    #[must_use]
    pub(crate) fn can_request_submerge(&self, uid: UnitId, submerged: bool) -> bool {
        let Some(u) = self.units.get(uid) else {
            return false;
        };
        if u.under_construction || u.is_embarked() {
            return false;
        }
        let profile = self.profile_for(u.unit_type);
        if !profile.can_submerge {
            return false;
        }
        if !submerged && profile.submerged_only {
            return false;
        }
        match profile.dive_model {
            DiveModel::Submarine => {
                // T08: Attack Submarine toggles directly without DeepWater veto.
                u.submerge_target != submerged
            }
            DiveModel::AmphibiousJet => {
                // T02: Jet dives iff airborne (`!submerge_target`) over water; surfaces iff diving.
                if submerged {
                    !u.submerge_target && self.is_water_or_under_bridge_at(u.pos)
                } else {
                    u.submerge_target
                }
            }
            DiveModel::Nautilus => {
                // T02: Nautilus Dive only from surfaced water form; Surface only from submerged form.
                let form = self.transport_form(u);
                let already_queued = u
                    .work_queue
                    .iter()
                    .any(|item| matches!(item.kind, ActionWorkKind::NautilusSubmerge { .. }));
                if already_queued {
                    return false;
                }
                if submerged {
                    form == crate::world::TransportForm::Surface
                } else {
                    form == crate::world::TransportForm::Submerged
                }
            }
            DiveModel::SubmergedOnly => false,
            DiveModel::None => {
                if u.submerge_target == submerged {
                    return false;
                }
                if submerged {
                    self.is_water_or_under_bridge_at(u.pos)
                } else {
                    true
                }
            }
        }
    }

    /// Unified dive/surface request handler invoked by both `SetSubmerged` and `SubmergeToggle` (`T02`/`T08`).
    pub(crate) fn apply_submerge_request(
        &mut self,
        uid: UnitId,
        submerged: bool,
        events: &mut TickEvents,
    ) -> bool {
        if !self.can_request_submerge(uid, submerged) {
            return false;
        }
        let Some((u_type, u_owner, pos, heading, team, is_stealth)) = self
            .units
            .get(uid)
            .map(|u| (u.unit_type, u.owner, u.pos, u.heading, u.team, u.is_stealth))
        else {
            return false;
        };
        let dive_model = self.profile_for(u_type).dive_model;
        if dive_model == DiveModel::Nautilus {
            // T02: Nautilus Dive = 4.5s high-priority at ×2 (135 ticks); Surface = raw 1 (1 tick).
            let rate = if submerged {
                1.0_f32 / (4.5_f32 * 60.0_f32)
            } else {
                1_000.0_f32
            };
            self.enqueue_work_item(
                uid,
                ActionWorkItem::new(
                    0,
                    ActionWorkKind::NautilusSubmerge {
                        target_submerged: submerged,
                    },
                    0,
                    u_owner,
                    rate,
                    true,
                    true,
                    true,
                ),
            );
            if let Some(u) = self.units.get_mut(uid) {
                u.submerge_target = submerged;
            }
            return true;
        }
        if let Some(u) = self.units.get_mut(uid) {
            u.submerge_target = submerged;
        }
        if dive_model == DiveModel::Submarine {
            return true;
        }
        self.emit_visual_effect(
            VisualEffectKind::WaterWake {
                pos,
                angle: heading,
                is_dive: true,
            },
            24,
            Some(team),
            is_stealth,
            events,
        );
        true
    }
}

/// Computes exact remaining whole ticks once on enqueue / `cx` change (`CB-019`).
fn compute_remaining_work_ticks_exact(progress_bits: u32, rate_bits: u32, cx: f32) -> u16 {
    let mut e = f32::from_bits(progress_bits).max(0.0_f32);
    let step = f32::from_bits(rate_bits) * cx.max(0.01_f32);
    if step <= 0.0_f32 {
        return u16::MAX;
    }
    if e >= 1.0_f32 {
        return 0;
    }
    let approx = ((1.0_f32 - e) / step).ceil().max(1.0_f32);
    if approx <= 1200.0_f32 {
        let mut ticks = 0_u16;
        while e < 1.0_f32 && ticks < 2048 {
            e += step;
            ticks = ticks.saturating_add(1);
        }
        return ticks;
    }
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "clamped positive remaining ticks fit inside u16"
    )]
    {
        approx.min(f32::from(u16::MAX)) as u16
    }
}

/// Returns O(1) cached remaining ticks for `item`, refreshing only if `cx` changed (`CB-019`).
fn cached_or_compute_remaining_ticks(item: &mut ActionWorkItem, cx: f32) -> u16 {
    let cx_bits = cx.max(0.01_f32).to_bits();
    if item.cached_factory_speed_bits != cx_bits
        || (item.cached_remaining_ticks == 0 && f32::from_bits(item.progress_bits) < 1.0_f32)
    {
        item.cached_factory_speed_bits = cx_bits;
        item.cached_remaining_ticks =
            compute_remaining_work_ticks_exact(item.progress_bits, item.rate_bits, cx);
    }
    item.cached_remaining_ticks
}

/// Synchronizes legacy display counters from `u.work_queue` in `O(queue_len)` (`CB-019`).
pub(crate) fn sync_unit_work_mirrors(u: &mut UnitState, cx: f32) {
    sync_unit_work_mirrors_with_ordnance(u, cx, 0, 0);
}

#[expect(
    clippy::too_many_lines,
    reason = "projects all unified work queue items into legacy HUD mirror counters in one pass"
)]
fn sync_unit_work_mirrors_with_ordnance(
    u: &mut UnitState,
    cx: f32,
    nuke_total_ticks: u32,
    anti_nuke_total_ticks: u32,
) {
    let mut nukes = 0_u16;
    let mut anti_nukes = 0_u16;
    let mut deploy_ticks = 0_u16;
    let mut deploy_target = u.is_deployed;
    let mut transform_ticks = 0_u16;
    let mut transform_air = u.transform_target_air;
    let mut blink_install_ticks = 0_u16;
    let mut blink_cast_ticks = 0_u16;
    let mut scout_ticks = 0_u16;
    let mut bee_explode_ticks = 0_u16;
    let mut pending_nuke: Option<crate::unit::PendingNukeLaunch> = None;

    for item in &mut u.work_queue {
        match item.kind {
            ActionWorkKind::BuildNuke => nukes = nukes.saturating_add(1),
            ActionWorkKind::BuildAntiNuke => anti_nukes = anti_nukes.saturating_add(1),
            ActionWorkKind::LaunchNuke { target, weapon_id } => {
                if pending_nuke.is_none() {
                    let rem = cached_or_compute_remaining_ticks(item, cx);
                    pending_nuke = Some(crate::unit::PendingNukeLaunch {
                        target,
                        ticks_remaining: rem,
                        weapon_id,
                    });
                }
            }
            ActionWorkKind::DeployConvert { target_deployed } => {
                if deploy_ticks == 0 {
                    deploy_ticks = cached_or_compute_remaining_ticks(item, cx);
                    deploy_target = target_deployed;
                }
            }
            ActionWorkKind::TransformConvert { target_air } => {
                if transform_ticks == 0 {
                    transform_ticks = cached_or_compute_remaining_ticks(item, cx);
                    transform_air = target_air;
                }
            }
            ActionWorkKind::InstallBlink => {
                if blink_install_ticks == 0 {
                    blink_install_ticks = cached_or_compute_remaining_ticks(item, cx);
                }
            }
            ActionWorkKind::CastBlink { .. } => {
                if blink_cast_ticks == 0 {
                    blink_cast_ticks = cached_or_compute_remaining_ticks(item, cx);
                }
            }
            ActionWorkKind::LaunchScoutPod { .. } => {
                if scout_ticks == 0 {
                    scout_ticks = cached_or_compute_remaining_ticks(item, cx);
                }
            }
            ActionWorkKind::BugBeeExplode { .. } => {
                if bee_explode_ticks == 0 {
                    bee_explode_ticks = cached_or_compute_remaining_ticks(item, cx);
                }
            }
            ActionWorkKind::ProduceUnit { .. } | ActionWorkKind::NautilusSubmerge { .. } => {}
        }
    }
    u.nuke_build_queue = nukes;
    u.anti_nuke_build_queue = anti_nukes;
    // CB-054: Synchronize ordnance progress mirrors directly from the active head so head
    // cancellation never flickers progress to 0 for 1 tick when another build is exposed.
    if nuke_total_ticks > 0 {
        u.nuke_build_progress = match u.work_queue.first() {
            Some(head) if matches!(head.kind, ActionWorkKind::BuildNuke) => {
                #[expect(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    clippy::cast_precision_loss,
                    reason = "clamped progress fraction scaled to display ticks"
                )]
                {
                    (head.progress_fraction() * (nuke_total_ticks as f32)) as u32
                }
            }
            _ => 0,
        };
    }
    if anti_nuke_total_ticks > 0 {
        u.anti_nuke_build_progress = match u.work_queue.first() {
            Some(head) if matches!(head.kind, ActionWorkKind::BuildAntiNuke) => {
                #[expect(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    clippy::cast_precision_loss,
                    reason = "clamped progress fraction scaled to display ticks"
                )]
                {
                    (head.progress_fraction() * (anti_nuke_total_ticks as f32)) as u32
                }
            }
            _ => 0,
        };
    }
    u.pending_nuke_launch = pending_nuke;
    u.deploy_transition_ticks = deploy_ticks;
    if deploy_ticks > 0 {
        u.deploy_target_state = deploy_target;
    }
    u.transform_ticks = transform_ticks;
    if transform_ticks > 0 {
        u.transform_target_air = transform_air;
    }
    u.blink_install_ticks = blink_install_ticks;
    u.blink_cast_ticks = blink_cast_ticks;
    u.scout_bot_cast_ticks = scout_ticks;
    u.bee_explode_ticks = bee_explode_ticks;
}
