//! Deterministic economy, construction, builder assist, repair, reclaim, sell, upgrade,
//! factory production queues, rally points, and nuke/anti-nuke ordnance construction.

use rw_types::{
    AngleFx, Fixed, MoveDomain, OrderId, PlayerId, RoutePolicy, TeamId, TerrainKind, TilePos,
    UnitBehavior, UnitId, UnitProto, UnitTypeId, Vec2Fx,
};

use crate::StructureFootprint;
use crate::commands::RallyMode;
use crate::events::{ProductionCompletedEvent, TickEvents};
use crate::fog::{FogState, UnitVisibility};
use crate::snapshot::work_beam_kind;
use crate::specs::{UnitRole, advance_work, upgrade_ticks};
use crate::unit::precision::Single;
use crate::unit::{
    MAX_ORDER_QUEUE, MAX_PRODUCTION_QUEUE, ProductionItem, ReclaimTarget, UnitOrder, UnitState,
    UpgradeState,
};
use crate::world::{NEUTRAL_TEAM, SimWorld};

/// Maximum ticks (`16.67 s` at `60 Hz`) a builder waits on an order for sufficient credits (`SC-057`).
pub const BLUEPRINT_LOW_CREDIT_WAIT_TICKS: u16 = 1_000;

/// Retry interval in `60 Hz` ticks when a waiting blueprint lacks credits (`> 200 ms` = `13` ticks).
const BLUEPRINT_CREDIT_RETRY_CADENCE_TICKS: u16 = 13;

/// Completion threshold for Modular Spider slot self-build work ticks derived from single-precision
/// rate accumulation (`1 / 1000 -> 1001` work ticks after the command-tick zero step = `1002` total).
const MODULAR_SLOT_SELF_BUILD_COMPLETION_TICKS: u16 =
    crate::specs::accumulated_rate_ticks_u16(crate::unit::ModularSlotKind::SELF_BUILD_TICKS, 100);

/// Returns an authored structure upgrade progress rate when valid and finite.
pub(crate) fn upgrade_rate(proto: &UnitProto) -> Option<f32> {
    // Registry overrides can bypass the loader. A zero or subnormal
    // step would never finish accumulating a whole unit of work.
    proto
        .traits
        .upgrade_rate
        .filter(|rate| (0.000_001..=1.0).contains(rate))
}

/// The difficulty adjustment is applied to each producer before the global
/// income multiplier. Very Easy computes 1 - 2 * 0.3 at single precision,
/// one representable step below the nearest binary32 encoding of 0.4.
fn income_factor(percent: u16) -> u32 {
    match percent {
        40 => Single::add(1.0_f32.to_bits(), (-0.6_f32).to_bits()),
        _ => Single::ratio(u32::from(percent), 100),
    }
}

/// Single source of truth for whether a structure of `move_domain` (and optional resource-node
/// requirement) may be placed on `terrain`.
///
/// Matches the stock per-domain placement masks so simulation, HUD ghost placement preview,
/// and MCP validation always agree 100%.
#[must_use]
pub const fn can_place_structure_terrain(
    terrain: TerrainKind,
    move_domain: MoveDomain,
    requires_resource_node: bool,
) -> bool {
    // Keep deposits available for extraction, including for hover and airborne build types.
    if requires_resource_node || matches!(terrain, TerrainKind::ResourceNode) {
        return requires_resource_node && matches!(terrain, TerrainKind::ResourceNode);
    }
    crate::pathing::is_passable(terrain, move_domain)
}

struct ReclaimRequest {
    builder: UnitId,
    owner: PlayerId,
    target: ReclaimTarget,
    wreck_rate: i32,
    repair_rate: Fixed,
    order_ticks: u8,
}

/// Advances an under-construction site by `power` whole build power units without overwriting
/// hull HP (sites spawn at full `max_hp` and retain any damage taken while unfinished).
#[cfg(test)]
pub(crate) fn advance_site_construction(site: &mut UnitState, power: u32) -> bool {
    advance_site_construction_pct(site, power.saturating_mul(100))
}

/// Advances an under-construction site by `power_pct` hundredths of nominal build power
/// (`100` = standard builder, `40` = 0.4x micro-worker) using exact binary32 accumulation when
/// `site.construction_rate` is populated.
pub(crate) fn advance_site_construction_pct(site: &mut UnitState, power_pct: u32) -> bool {
    let total = site.build_time_ticks.max(1);
    let whole_power = (power_pct / 100).max(u32::from(power_pct > 0));
    site.build_progress = site.build_progress.saturating_add(whole_power);
    let complete = if let Some(rate) = site.construction_rate {
        let step = Single::multiply(rate, Single::ratio(power_pct, 100));
        site.build_progress_bits =
            Single::add(site.build_progress_bits, step).min(1.0_f32.to_bits());
        site.build_progress_bits >= 1.0_f32.to_bits()
    } else if site.is_structure && site.build_progress_bits == 0 {
        site.build_progress >= total
    } else {
        // Mobile sites and partially dismantled foundations retain fractional work.
        advance_work(&mut site.build_progress_bits, total, power_pct)
    };
    if complete {
        site.under_construction = false;
        site.build_progress = total;
        if site.construction_rate.is_some() {
            site.build_progress_bits = 1.0_f32.to_bits();
        }
        if site.hp < 1 || site.hp > site.max_hp {
            site.set_hp(site.hp.clamp(1, site.max_hp));
        }
        if !site.is_deployed {
            site.set_shield(site.max_shield);
        }
        true
    } else {
        if site.construction_rate.is_some() && !power_pct.is_multiple_of(100) {
            let work = Single::scaled_double(site.build_progress_bits, total);
            site.build_progress = crate::unit::precision::Double::whole(work)
                .cast_unsigned()
                .min(total - 1);
        } else {
            site.build_progress = site.build_progress.min(total - 1);
        }
        false
    }
}

impl SimWorld {
    /// Exact rational scale for normalizing custom `generation_delay_ticks` onto the 40-tick cycle
    /// (`720_720 = LCM(1..=16)`, exact for all common tick cadences including 10, 20, 30, 40, 60, 80, 120).
    const INCOME_CYCLE_SCALE: i128 = 720_720;

    /// Returns the raw (unmultiplied) nominal per-cycle (`40`-tick) positive income and
    /// negative upkeep totals scaled by [`Self::INCOME_CYCLE_SCALE`], normalizing custom
    /// `generation_delay_ticks` by `40 / cadence` (`SC-038`, `P3SC-013`).
    #[must_use]
    fn base_player_income_parts_scaled(&self, player: PlayerId) -> (i128, i128) {
        let mut positive = 0_i128;
        let mut negative = 0_i128;
        for u in self.units.dense_slice() {
            if u.owner == player && !u.under_construction && !u.is_embarked() {
                let prof = self.profile_for(u.unit_type);
                let base_inc = i128::from(prof.income_per_sec);
                let inc_scaled = if prof.generation_delay_ticks > 0 {
                    base_inc
                        .saturating_mul(40)
                        .saturating_mul(Self::INCOME_CYCLE_SCALE)
                        / i128::from(prof.generation_delay_ticks)
                } else {
                    base_inc.saturating_mul(Self::INCOME_CYCLE_SCALE)
                };
                if inc_scaled >= 0 {
                    positive = positive.saturating_add(inc_scaled);
                } else {
                    negative = negative.saturating_add(inc_scaled);
                }
                let mod_inc =
                    i128::from(u.modular_bonus_income).saturating_mul(Self::INCOME_CYCLE_SCALE);
                if mod_inc >= 0 {
                    positive = positive.saturating_add(mod_inc);
                } else {
                    negative = negative.saturating_add(mod_inc);
                }
            }
        }
        (positive, negative)
    }

    /// Returns the current effective passive income per real second (`60` ticks = `1.5x` nominal)
    /// for `player`, applying global and per-player income multipliers only to positive generation
    /// while leaving negative upkeep unscaled (`SC-038`, `P3SC-013`).
    #[must_use]
    pub fn player_income_per_sec(&self, player: PlayerId) -> i32 {
        let (pos_s, neg_s) = self.base_player_income_parts_scaled(player);
        let team = self.team_for_player(player);
        let mult = i128::from(self.config.effective_player_income_pct(player, team));
        let pos_scaled = if pos_s > 0 && mult > 0 {
            let scaled = pos_s.saturating_mul(mult).saturating_mul(3)
                / (200_i128 * Self::INCOME_CYCLE_SCALE);
            i32::try_from(scaled).unwrap_or(i32::MAX)
        } else {
            0
        };
        let neg_per_sec =
            i32::try_from(neg_s.saturating_mul(3) / (2_i128 * Self::INCOME_CYCLE_SCALE))
                .unwrap_or(i32::MIN);
        pos_scaled.saturating_add(neg_per_sec)
    }

    /// Returns the nominal effective passive income per `40`-tick cycle for `player` (`P3SC-013`).
    #[must_use]
    pub fn player_income_per_cycle(&self, player: PlayerId) -> i32 {
        let (pos_s, neg_s) = self.base_player_income_parts_scaled(player);
        let team = self.team_for_player(player);
        let mult = i128::from(self.config.effective_player_income_pct(player, team));
        let pos_scaled = if pos_s > 0 && mult > 0 {
            pos_s.saturating_mul(mult) / (100_i128 * Self::INCOME_CYCLE_SCALE)
        } else {
            0
        };
        let neg_cycle = neg_s / Self::INCOME_CYCLE_SCALE;
        let total = pos_scaled.saturating_add(neg_cycle);
        i32::try_from(total).unwrap_or(if total < 0 { i32::MIN } else { i32::MAX })
    }

    /// Returns the aggregate effective passive income per real second (`60` ticks) across all
    /// non-observer players on `team` (each scaled by its own per-player multiplier).
    #[must_use]
    pub fn team_income_per_sec(&self, team: TeamId) -> i32 {
        let mut total = 0_i32;
        for (&player, &pteam) in &self.player_teams {
            if pteam == team && !self.is_player_observer(player) {
                total = total.saturating_add(self.player_income_per_sec(player));
            }
        }
        total
    }

    /// Returns the aggregate effective passive income per `40`-tick cycle across all
    /// non-observer players on `team` (each scaled by its own per-player multiplier).
    #[must_use]
    pub fn team_income_per_cycle(&self, team: TeamId) -> i32 {
        let mut total = 0_i32;
        for (&player, &pteam) in &self.player_teams {
            if pteam == team && !self.is_player_observer(player) {
                total = total.saturating_add(self.player_income_per_cycle(player));
            }
        }
        total
    }

    /// Processes passive credit generation, Modular Spider slot queues, factory production &
    /// queued structure upgrades, nuke/anti-nuke ordnance construction, builder actions, and Repair Bays.
    #[expect(
        clippy::too_many_lines,
        reason = "single-pass economy scan fused with squad-leader discovery and scratch buffer reuse"
    )]
    pub(crate) fn tick_economy(&mut self, events: &mut TickEvents) -> bool {
        let mut any_income = false;
        let mut modular_ids = core::mem::take(&mut self.tick_scratch.modular_ids);
        modular_ids.clear();
        let mut builder_ids = core::mem::take(&mut self.tick_scratch.builder_ids);
        builder_ids.clear();
        let mut any_repair_bay = false;
        let mut any_upgrade = false;
        let mut any_factory_queue = false;
        let profiles = &self.unit_profiles;
        let default_profile = &self.default_unit_profile;
        // Fuse `multi_unit_leaders` discovery into `tick_economy`'s single arena pass so
        // `tick_movement` skips a second full-arena scan when economy doesn't mutate orders/units.
        let mut multi_unit_leaders = core::mem::take(&mut self.scratch_multi_unit_leaders);
        multi_unit_leaders.fill(false);

        for u in self.units.dense_slice_mut() {
            u.work_beam_target = None;
            u.work_beam_kind = work_beam_kind::NONE;
            u.reclaim_order_ticks = if matches!(u.order, UnitOrder::Reclaim { .. }) {
                u.reclaim_order_ticks.saturating_add(1).min(100)
            } else {
                0
            };
            if matches!(u.order, UnitOrder::Idle) {
                u.order_age_ticks = 0;
            } else {
                u.order_age_ticks = u.order_age_ticks.saturating_add(1);
                if let Some(lid) = u.order.leader()
                    && lid != u.id
                    && !u.under_construction
                    && !u.is_embarked()
                    && u.is_alive_hp()
                {
                    let l_idx = lid.index as usize;
                    if l_idx >= multi_unit_leaders.len() {
                        multi_unit_leaders.resize(l_idx.saturating_add(1), false);
                    }
                    multi_unit_leaders[l_idx] = true;
                }
            }

            let profile = profiles.get(u.unit_type.0).unwrap_or(default_profile);
            let mut is_builder_cand = u.under_construction;
            if u.is_embarked() {
                if is_builder_cand {
                    builder_ids.push(u.id);
                }
                continue;
            }
            if !u.under_construction {
                if profile.income_per_sec != 0 {
                    any_income = true;
                }
                if profile.max_module_slots > 0 {
                    modular_ids.push(u.id);
                }
                let is_bay = profile.role == UnitRole::RepairBay;
                if (!u.is_structure || is_bay)
                    && (profile.build_power > 0
                        || profile.deployed_build_power.is_some_and(|p| p > 0)
                        || profile.repair_per_sec > Fixed::ZERO
                        || profile
                            .deployed_repair_per_sec
                            .is_some_and(|r| r > Fixed::ZERO)
                        || u.nano_beam_active)
                {
                    is_builder_cand = true;
                }
            }
            if is_builder_cand {
                builder_ids.push(u.id);
            }
            // Check construction-agnostic flags for sub-passes running AFTER `tick_builder_actions`
            // so a site finished by a builder on this same tick still enters its sub-pass.
            if u.is_structure && profile.role == UnitRole::RepairBay {
                any_repair_bay = true;
            }
            if u.upgrade.is_some() {
                any_upgrade = true;
            }
            if !u.production_queue.is_empty() {
                any_factory_queue = true;
            }
        }
        self.scratch_multi_unit_leaders = multi_unit_leaders;
        let leaders_precomputed = builder_ids.is_empty() && !any_upgrade && !any_factory_queue;
        if any_income {
            self.tick_passive_income(events);
        }
        if !modular_ids.is_empty() {
            self.tick_modular_slots(&modular_ids, events);
        }
        if !builder_ids.is_empty() {
            self.tick_builder_actions(&builder_ids, events);
        }
        if any_repair_bay {
            self.tick_repair_bays(events);
        }
        if any_upgrade {
            self.tick_upgrades(events);
        }
        if any_factory_queue {
            self.tick_factories(events, None);
        }
        self.tick_scratch.modular_ids = modular_ids;
        self.tick_scratch.builder_ids = builder_ids;
        leaders_precomputed
    }

    fn tick_passive_income(&mut self, events: &mut TickEvents) {
        // Per-unit generation timers (starting from tick 0 so the first
        // payout triggers on the exact 10th or 40th active update):
        // - Command Centers pay `nominal / 4` (`4.5` credits) every `10` ticks.
        // - All other income-producing units (Extractors, Fabricators, Engineers, Experimentals)
        //   and completed Modular Spider Fabricator slots pay their full `nominal` amount every `40` ticks.
        // Every payout credits the owning player's independent wallet using their own multiplier.
        let mut payouts = Vec::new();
        let len = self.units.len();
        for idx in 0..len {
            let Some((utype, owner, team, under_c, embarked)) =
                self.units.get_dense(idx).map(|u| {
                    (
                        u.unit_type,
                        u.owner,
                        u.team,
                        u.under_construction,
                        u.is_embarked(),
                    )
                })
            else {
                continue;
            };
            if under_c || embarked {
                continue;
            }
            let (is_cc, base_inc, custom_cadence) = {
                let prof = self.profile_for(utype);
                (
                    prof.role == UnitRole::CommandCenter,
                    prof.income_per_sec,
                    prof.generation_delay_ticks,
                )
            };
            let Some(u) = self.units.get_dense_mut(idx) else {
                continue;
            };
            if base_inc != 0 {
                // P3SC-013: Only apply the built-in 10-tick `/ 4` split for stock Command Centers
                // without a custom `generation_delay_ticks` override.
                let (cadence, divisor) = if custom_cadence > 0 {
                    (custom_cadence, 1_u32)
                } else if is_cc {
                    (10_u16, 4_u32)
                } else {
                    (40_u16, 1_u32)
                };
                u.income_timer_ticks = u.income_timer_ticks.saturating_add(1);
                if u.income_timer_ticks >= cadence {
                    u.income_timer_ticks = 0;
                    payouts.push((owner, team, base_inc, divisor));
                }
            }
        }

        if payouts.is_empty() {
            return;
        }
        let global = Single::ratio(u32::from(self.config.income_multiplier_pct), 100);
        for (owner, team, amount, divisor) in payouts {
            let nominal = Single::ratio(amount.unsigned_abs(), divisor);
            let payout = if amount < 0 {
                // SC-038: Negative credit generation (upkeep) is never scaled by AI difficulty or global income multiplier.
                nominal
            } else {
                let percent = self
                    .config
                    .player_income_multiplier_pct
                    .get(&owner.0)
                    .or_else(|| self.config.team_income_multiplier_pct.get(&team.0))
                    .copied()
                    .unwrap_or(100);
                let adjusted = Single::multiply(nominal, income_factor(percent));
                Single::multiply(adjusted, global)
            };
            if payout != 0 {
                let wallet = self.player_credits.entry(owner).or_default();
                let before = wallet.whole();
                wallet.deposit_income(payout, amount < 0);
                let after = wallet.whole();
                if amount > 0 && after > before {
                    events
                        .credit_earnings
                        .push(crate::events::CreditEarnedEvent {
                            player: owner,
                            team,
                            amount: after.saturating_sub(before),
                            kind: crate::events::CreditEarningKind::PassiveIncome,
                        });
                }
            }
        }
        self.sync_team_credits();
    }

    #[expect(
        clippy::too_many_lines,
        reason = "runs exact per-child Modular Spider update phase: self-build, active regen, unified work queue, and income timer"
    )]
    fn tick_modular_slots(&mut self, modular_ids: &[UnitId], events: &mut TickEvents) {
        use crate::unit::{
            ModularSlotKind, ModularSlotPendingAction, ModularSlotQueueKind, ModularSlotState,
            ModularSlotWork,
        };

        let mut synced_spiders: Vec<UnitId> = Vec::new();
        let mut refunds: Vec<(PlayerId, i32)> = Vec::new();
        let mut income_payouts: Vec<(PlayerId, TeamId, i32)> = Vec::new();
        let mut pending_blinks: Vec<(UnitId, PlayerId, usize, Vec2Fx, rw_types::AbilityId)> =
            Vec::new();
        for &cand_uid in modular_ids {
            let Some(idx) = self.units.dense_index_of(cand_uid) else {
                continue;
            };
            let Some((uid, utype, owner, team, under_c, embarked)) =
                self.units.get_dense(idx).map(|u| {
                    (
                        u.id,
                        u.unit_type,
                        u.owner,
                        u.team,
                        u.under_construction,
                        u.is_embarked(),
                    )
                })
            else {
                continue;
            };
            if under_c || embarked {
                continue;
            }
            let max_slots = usize::from(self.profile_for(utype).max_module_slots).min(6);
            if max_slots == 0 {
                continue;
            }
            let Some(u) = self.units.get_dense_mut(idx) else {
                continue;
            };
            let mut changed = false;
            for s_idx in 0..max_slots {
                if !u.modular_slots[s_idx].is_occupied() {
                    let prev_work = u.modular_slot_work[s_idx];
                    if prev_work.completed
                        || prev_work.pending_action.is_some()
                        || prev_work.build_progress_ticks > 0
                    {
                        u.modular_slot_work[s_idx] = ModularSlotWork::idle();
                        u.modular_slot_income_timers[s_idx] = 0;
                        let child = &mut u.modular_slot_children[s_idx];
                        child.build_fraction_bits = 0;
                        child.work_queue.clear();
                        child.reset_module_runtime_state();
                    }
                    continue;
                }

                // 1. Self-build (`self_build_rate = 0.001_f32` per update).
                if !u.modular_slot_work[s_idx].completed {
                    if u.modular_slot_work[s_idx].just_started {
                        u.modular_slot_work[s_idx].just_started = false;
                        continue;
                    }
                    let next_frac =
                        f32::from_bits(u.modular_slot_children[s_idx].build_fraction_bits)
                            + 0.001_f32;
                    u.modular_slot_children[s_idx].build_fraction_bits = next_frac.to_bits();
                    u.modular_slot_work[s_idx].build_progress_ticks = u.modular_slot_work[s_idx]
                        .build_progress_ticks
                        .saturating_add(1);
                    if next_frac >= 1.0_f32
                        || u.modular_slot_work[s_idx].build_progress_ticks
                            >= MODULAR_SLOT_SELF_BUILD_COMPLETION_TICKS
                    {
                        u.modular_slot_work[s_idx].completed = true;
                        u.modular_slot_work[s_idx].build_progress_ticks =
                            ModularSlotKind::SELF_BUILD_TICKS;
                        u.modular_slot_children[s_idx].build_fraction_bits = 1.0_f32.to_bits();
                        // Classic self-build flips `completed` after the combat update check,
                        // so the child's first active target scan and idle sweep begin on the
                        // tick immediately following completion (`I10`/`A06`).
                        u.modular_slot_children[s_idx].scan_ticks = 2;
                        u.modular_slot_children[s_idx].turret_lock_ticks = 1;
                        if u.modular_slots[s_idx].kind == ModularSlotKind::LaserDefense {
                            u.modular_slot_children[s_idx].laser_energy_micros =
                                crate::specs::MODULAR_SPIDER_LASER_SPEC.max_energy_micros;
                            u.modular_slot_children[s_idx].laser_recharging_to_full = false;
                        }
                        changed = true;
                    } else {
                        // Incomplete child skips regen, work queue, and income generation (S05/S11).
                        continue;
                    }
                }

                // 2. Active-only child regeneration (`+0.2_f32` per update capped at max_hp; S11).
                let cur_hp = u.module_health(s_idx);
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "module max HP <= 3000 is exact in binary32"
                )]
                let max_hp_f = u.modular_slots[s_idx].max_hp as f32;
                if cur_hp < max_hp_f {
                    u.set_module_health(s_idx, (cur_hp + 0.2_f32).min(max_hp_f));
                }

                // 3. Unified per-slot work queue (`Upgrade`, `BuildInterceptor`, `Reclaim`,
                //    `ToggleAntiNuke`) plus early-queued Blink (`B02`/`I04`). Advances head only;
                //    no same-step spillover.
                if let Some(qb) = u.modular_slot_children[s_idx].queued_blink.take() {
                    pending_blinks.push((uid, owner, s_idx, qb.target, qb.ability_id));
                    changed = true;
                } else if let Some(head) = u.modular_slot_children[s_idx].work_queue.first_mut() {
                    if head.kind == ModularSlotQueueKind::ToggleAntiNuke {
                        u.modular_slot_children[s_idx].work_queue.remove(0);
                        u.modular_slot_children[s_idx].anti_nuke_disabled =
                            !u.modular_slot_children[s_idx].anti_nuke_disabled;
                        changed = true;
                    } else {
                        let next_prog =
                            f32::from_bits(head.progress_bits) + head.kind.progress_rate_f32();
                        head.progress_bits = next_prog.to_bits();
                        if next_prog >= 1.0_f32 {
                            let finished = u.modular_slot_children[s_idx].work_queue.remove(0);
                            match finished.kind {
                                ModularSlotQueueKind::Upgrade(target_kind) => {
                                    // S09: Proportional binary32 HP scaling (`cur / old_max * new_max`).
                                    let old_slot = u.modular_slots[s_idx];
                                    let cur_hp = u.module_health(s_idx);
                                    #[expect(
                                        clippy::cast_precision_loss,
                                        reason = "module max HP <= 3000 is exact in binary32"
                                    )]
                                    let old_max = old_slot.max_hp as f32;
                                    #[expect(
                                        clippy::cast_precision_loss,
                                        reason = "module max HP <= 3000 is exact in binary32"
                                    )]
                                    let new_max = target_kind.max_hp() as f32;
                                    let scaled_hp = if old_max > 0.0_f32 {
                                        (cur_hp / old_max) * new_max
                                    } else {
                                        new_max
                                    };
                                    let total_paid =
                                        old_slot.paid_cost.saturating_add(finished.paid_credits);
                                    u.modular_slots[s_idx] =
                                        ModularSlotState::installed(target_kind, total_paid);
                                    u.set_module_health(s_idx, scaled_hp);
                                    // I04: Revalidate queued work against the converted archetype's
                                    // action table; pre-upgrade Reclaim/action IDs no longer match
                                    // the upgraded form and are dropped with exact once-only refund.
                                    let dropped_refund = u.modular_slot_children[s_idx]
                                        .work_queue
                                        .drain(..)
                                        .fold(0_i32, |acc, item| {
                                            acc.saturating_add(item.paid_credits)
                                        });
                                    if dropped_refund > 0 {
                                        refunds.push((owner, dropped_refund));
                                    }
                                    changed = true;
                                }
                                ModularSlotQueueKind::BuildInterceptor => {
                                    let child = &mut u.modular_slot_children[s_idx];
                                    let cap =
                                        crate::specs::MODULAR_SPIDER_ANTI_NUKE_SPEC.max_stored;
                                    child.stored_interceptors =
                                        child.stored_interceptors.saturating_add(1).min(cap);
                                    changed = true;
                                }
                                ModularSlotQueueKind::Reclaim => {
                                    let s = u.modular_slots[s_idx];
                                    let base_refund = s.kind.reclaim_refund(s.paid_cost);
                                    let trailing_refund = u.modular_slot_children[s_idx]
                                        .work_queue
                                        .iter()
                                        .fold(0_i32, |acc, item| {
                                            acc.saturating_add(item.paid_credits)
                                        });
                                    let refund = base_refund.saturating_add(trailing_refund);
                                    u.modular_slots[s_idx] = ModularSlotState::empty();
                                    u.module_hp_bits[s_idx] = 0;
                                    u.modular_slot_work[s_idx] = ModularSlotWork::idle();
                                    u.modular_slot_income_timers[s_idx] = 0;
                                    let child = &mut u.modular_slot_children[s_idx];
                                    child.build_fraction_bits = 0;
                                    child.income_timer_bits = 0;
                                    child.work_queue.clear();
                                    child.laser_energy_micros = 0;
                                    child.laser_cooldown = 0;
                                    child.laser_active_ticks = 0;
                                    child.laser_recharging_to_full = false;
                                    child.reset_module_runtime_state();
                                    if refund > 0 {
                                        refunds.push((owner, refund));
                                    }
                                    changed = true;
                                    continue;
                                }
                                ModularSlotQueueKind::ToggleAntiNuke => {}
                            }
                        }
                    }
                }

                // Sync `ModularSlotWork` projection from head of unified queue.
                if let Some(head) = u.modular_slot_children[s_idx].work_queue.first() {
                    let w = &mut u.modular_slot_work[s_idx];
                    w.pending_action = match head.kind {
                        ModularSlotQueueKind::Upgrade(k) => {
                            Some(ModularSlotPendingAction::Upgrade(k))
                        }
                        ModularSlotQueueKind::Reclaim => Some(ModularSlotPendingAction::Reclaim),
                        ModularSlotQueueKind::BuildInterceptor
                        | ModularSlotQueueKind::ToggleAntiNuke => None,
                    };
                    let total = head.kind.nominal_ticks().max(1);
                    w.action_total_ticks = total;
                    #[expect(
                        clippy::cast_possible_truncation,
                        clippy::cast_sign_loss,
                        reason = "clamped progress fraction in 0..=1"
                    )]
                    let prog_ticks = (f32::from_bits(head.progress_bits).clamp(0.0, 1.0)
                        * f32::from(total))
                    .round() as u16;
                    w.action_progress_ticks = prog_ticks.min(total);
                    w.action_paid_credits = head.paid_credits;
                    w.just_started = false;
                } else {
                    let w = &mut u.modular_slot_work[s_idx];
                    w.pending_action = None;
                    w.action_progress_ticks = 0;
                    w.action_total_ticks = 0;
                    w.action_paid_credits = 0;
                    w.just_started = false;
                }

                // 4. Reload current slot definition and advance per-child income timer (`S05`).
                let slot_inc = u.modular_slots[s_idx].kind.income_per_cycle();
                if slot_inc != 0 {
                    let mut timer =
                        f32::from_bits(u.modular_slot_children[s_idx].income_timer_bits) + 1.0_f32;
                    if timer > 40.0_f32 - 0.1_f32 {
                        timer -= 40.0_f32;
                        income_payouts.push((owner, team, slot_inc));
                    }
                    u.modular_slot_children[s_idx].income_timer_bits = timer.to_bits();
                    #[expect(
                        clippy::cast_possible_truncation,
                        clippy::cast_sign_loss,
                        reason = "income timer is in 0..40"
                    )]
                    let proj_timer = timer.max(0.0).trunc() as u16;
                    u.modular_slot_income_timers[s_idx] = proj_timer;
                }
            }
            if changed {
                synced_spiders.push(uid);
            }
        }
        for (owner, refund) in refunds {
            self.add_player_credits(owner, refund);
        }
        if !income_payouts.is_empty() {
            let global = Single::ratio(u32::from(self.config.income_multiplier_pct), 100);
            for (owner, team, amount) in income_payouts {
                let nominal = Single::ratio(amount.unsigned_abs(), 1);
                let payout = if amount < 0 {
                    // SC-038: Negative credit generation (upkeep) is unscaled (1.0x).
                    nominal
                } else {
                    let percent = self
                        .config
                        .player_income_multiplier_pct
                        .get(&owner.0)
                        .or_else(|| self.config.team_income_multiplier_pct.get(&team.0))
                        .copied()
                        .unwrap_or(100);
                    let adjusted = Single::multiply(nominal, income_factor(percent));
                    Single::multiply(adjusted, global)
                };
                if payout != 0 {
                    let wallet = self.player_credits.entry(owner).or_default();
                    let before = wallet.whole();
                    wallet.deposit_income(payout, amount < 0);
                    let after = wallet.whole();
                    if amount > 0 && after > before {
                        events
                            .credit_earnings
                            .push(crate::events::CreditEarnedEvent {
                                player: owner,
                                team,
                                amount: after.saturating_sub(before),
                                kind: crate::events::CreditEarningKind::PassiveIncome,
                            });
                    }
                }
            }
            self.sync_team_credits();
        }
        for spider_id in synced_spiders {
            self.sync_modular_spider_state(spider_id);
        }
        for (spider_id, owner, s_idx, target, ability_id) in pending_blinks {
            self.dispatch_modular_blink_cast(spider_id, owner, s_idx, target, ability_id);
        }
    }

    fn automatic_work(&self, u: &UnitState, guard: Option<UnitId>, sticky: bool) -> Option<UnitId> {
        let valid = |id: UnitId| {
            self.units.get(id).is_some_and(|t| {
                self.can_repair_target(u, t)
                    && (t.under_construction || t.hp < t.max_hp)
                    && u.pos.distance(t.pos) <= self.work_reach(u, t.unit_type)
            })
        };
        if sticky && let Some(id) = u.sticky_repair_target.filter(|&id| valid(id)) {
            return Some(id);
        }
        if let Some(id) = guard {
            // O12/O13: A guarding worker only repairs its ward (if unembarked and damaged/constructing)
            // or the ward's active Build/Repair target — never unrelated nearby buildings or upgrades!
            let ally = self.units.get(id).filter(|a| a.team == u.team)?;
            if !ally.is_embarked() && valid(id) {
                return Some(id);
            }
            if !ally.is_embarked()
                && let UnitOrder::Repair { target } | UnitOrder::Build { target } = ally.order
                && valid(target)
            {
                return Some(target);
            }
            return None;
        }
        let (center, radius) = (u.pos, self.builder_range(u) + Self::continuation(u));
        let mut best = None;
        self.spatial.for_each_in_radius(center, radius, |node| {
            if node.team != u.team || !valid(node.unit_id) {
                return;
            }
            let Some(t) = self.units.get(node.unit_id) else {
                return;
            };
            if center.distance(t.pos) > radius {
                return;
            }
            // P2SC-037 / H1-05: When sticky, rank by lowest float HP across sites and wounded units;
            // rank sites and wounded allies together by lowest float HP; on patrol
            // (`sticky == false`, `h == true`), select the nearest eligible target.
            let rank = (
                0_u32,
                if sticky { t.hp_f32_bits() } else { 0 },
                u.pos.distance_sq_raw(t.pos),
                t.id,
            );
            if best.is_none_or(|old| rank < old) {
                best = Some(rank);
            }
        });
        best.map(|(_, _, _, id)| id)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "one deterministic collection and application pass for all construction tools"
    )]
    fn tick_builder_actions(&mut self, builder_ids: &[UnitId], events: &mut TickEvents) {
        let mut build_assists = Vec::new();
        let mut repairs = Vec::new();
        let mut reclaim_orders = Vec::new();
        let mut reclaim_requests = Vec::new();
        let mut blueprint_checks = Vec::new();
        let mut beam_updates = Vec::new();
        let mut finished_builders = Vec::new();
        let mut nano_updates = Vec::new();
        let mut sticky_updates = Vec::new();
        for &cand_uid in builder_ids {
            let Some(u) = self.units.get(cand_uid) else {
                continue;
            };
            if u.under_construction && self.unit_behavior(u.unit_type).self_builds() {
                build_assists.push((u.id, 100, None));
            }
            if u.under_construction || u.is_embarked() {
                continue;
            }
            let profile = self.profile_for(u.unit_type);
            let bay = profile.role == UnitRole::RepairBay;
            if u.is_structure && !bay {
                continue;
            }
            let (build_power, repair_rate) = if u.is_deployed {
                (
                    profile.deployed_build_power.unwrap_or(profile.build_power),
                    profile
                        .deployed_repair_per_sec
                        .unwrap_or(profile.repair_per_sec),
                )
            } else {
                (profile.build_power, profile.repair_per_sec)
            };
            if build_power == 0 && repair_rate == Fixed::ZERO && !u.nano_beam_active {
                continue;
            }
            if profile.auto_repair_aura && !bay {
                let timer = u.repair_scan_timer_ticks.saturating_add(1);
                let idle = matches!(u.order, UnitOrder::Idle);
                let scan = idle && timer > 40;
                let target = if scan {
                    self.automatic_work(u, None, true)
                } else if idle {
                    u.sticky_repair_target.filter(|&id| {
                        self.units.get(id).is_some_and(|t| {
                            self.can_repair_target(u, t)
                                && (t.under_construction || t.hp < t.max_hp)
                                && u.pos.distance(t.pos) <= self.work_reach(u, t.unit_type)
                        })
                    })
                } else {
                    None
                };
                sticky_updates.push((u.id, target, if scan { 0 } else { timer }));
            }
            let mut aim = None;
            let mut assist = None;
            match u.order {
                UnitOrder::BuildBlueprint {
                    structure_type,
                    tile,
                    wait_ticks,
                } => {
                    let center = self.build_target_center(structure_type, tile);
                    let reach = self.construction_range(u, structure_type);
                    if build_power == 0 || !self.immobile_builder_in_range(u, structure_type, tile)
                    {
                        finished_builders.push(u.id);
                    } else if u.pos.distance(center) <= reach {
                        if reach > Fixed::from_ratio(25, 20)
                            || u.altitude <= Fixed::from_ratio(4, 20)
                        {
                            let step = self.aim_tool(u, center, true);
                            if step.error <= 30.0 {
                                blueprint_checks.push((
                                    u.id,
                                    u.owner,
                                    u.team,
                                    structure_type,
                                    tile,
                                    wait_ticks,
                                ));
                            }
                            aim = Some(step);
                        }
                    } else if self.build_target_fog(u.team, structure_type, tile)
                        == FogState::Visible
                        && !self.can_place_build_target_at_ignoring_blueprint(
                            u.owner,
                            u.team,
                            structure_type,
                            tile,
                            Some((structure_type, tile)),
                            &[u.id],
                            !self.profile_for(structure_type).is_structure,
                        )
                        && self
                            .find_friendly_construction_site_at(u.team, structure_type, tile)
                            .is_none()
                    {
                        finished_builders.push(u.id);
                    }
                }
                UnitOrder::Reclaim { point, target } => {
                    if !self.can_reclaim_actor(u) {
                        finished_builders.push(u.id);
                    } else if let Some(target) = target {
                        let selected = self.reclaim_position(u, target);
                        let range = self.reclaim_reach(u, target);
                        reclaim_orders.push((u.id, target, selected));
                        if let Some(pos) = selected
                            && u.pos.distance(pos) <= range
                        {
                            let step = self.aim_tool(u, pos, false);
                            if step.ready {
                                let speed = build_power.saturating_mul(profile.reclaim_power_pct);
                                reclaim_requests.push(ReclaimRequest {
                                    builder: u.id,
                                    owner: u.owner,
                                    target,
                                    wreck_rate: i32::try_from(
                                        (speed.saturating_mul(5) / 100).max(1),
                                    )
                                    .unwrap_or(5),
                                    repair_rate,
                                    order_ticks: u.reclaim_order_ticks,
                                });
                            }
                            aim = Some(step);
                        } else if bay && selected.is_some() {
                            finished_builders.push(u.id);
                        }
                    } else if bay || u.pos.distance(point) <= self.builder_range(u) {
                        finished_builders.push(u.id);
                    }
                }
                UnitOrder::Build { target } | UnitOrder::Repair { target } => {
                    let direct_build = matches!(u.order, UnitOrder::Build { .. });
                    if let Some(t) = self.units.get(target)
                        && self.can_repair_target(u, t)
                        && (t.under_construction || (!direct_build && t.hp < t.max_hp))
                        && (!bay || u.pos.distance(t.pos) <= self.work_reach(u, t.unit_type))
                    {
                        assist = Some(target);
                    } else {
                        finished_builders.push(u.id);
                    }
                }
                UnitOrder::Guard { target } => assist = self.automatic_work(u, Some(target), false),
                UnitOrder::Patrol { .. } => {
                    assist = self.automatic_work(u, None, false);
                }
                UnitOrder::Idle if profile.auto_repair_aura && !bay => {
                    assist = u.sticky_repair_target.filter(|&id| {
                        self.units.get(id).is_some_and(|t| {
                            self.can_repair_target(u, t)
                                && (t.under_construction || t.hp < t.max_hp)
                        })
                    });
                }
                _ => {}
            }
            if let Some(id) = assist
                && let Some(t) = self.units.get(id)
                && u.pos.distance(t.pos) <= self.work_reach(u, t.unit_type)
            {
                let step = self.aim_tool(u, t.pos, false);
                if step.ready {
                    if t.under_construction {
                        build_assists.push((
                            id,
                            build_power.saturating_mul(profile.build_power_pct),
                            Some(u.id),
                        ));
                        beam_updates.push((u.id, t.pos, work_beam_kind::BUILD));
                    } else {
                        repairs.push((id, repair_rate));
                        beam_updates.push((u.id, t.pos, work_beam_kind::REPAIR));
                    }
                }
                aim = Some(step);
            }
            if aim.is_some() || u.nano_warmup_ticks > 0 || u.nano_beam_active {
                nano_updates.push((u.id, aim));
            }
        }
        for (id, target, timer) in sticky_updates {
            if let Some(u) = self.units.get_mut(id) {
                u.sticky_repair_target = target;
                u.repair_scan_timer_ticks = timer;
            }
        }
        for (id, step) in nano_updates {
            if let Some(u) = self.units.get_mut(id) {
                if let Some(step) = step {
                    u.heading = step.heading;
                    u.tool_motion = step.motion;
                    if let (Some(slot), Some((ang, vel))) = (step.mount_slot, step.motion)
                        && let Some(t) = u.turrets.get_mut(slot)
                    {
                        t.has_precise_angle = true;
                        t.world_angle_f32_bits = ang.to_bits();
                        t.yaw_vel_f32_bits = vel.to_bits();
                        t.world_angle = crate::combat::angle_bin(ang);
                        t.idle_recenter_ticks = t.idle_recenter_ticks.max(70);
                    }
                    u.nano_warmup_ticks = step.warmup;
                    u.nano_beam_active = step.engaged;
                } else {
                    u.nano_warmup_ticks = u.nano_warmup_ticks.saturating_sub(4);
                    u.nano_beam_active = false;
                    if let Some((_, speed)) = &mut u.tool_motion {
                        *speed = 0.0;
                    }
                }
            }
        }

        // Resolve arrived queued / deferred `BuildBlueprint` orders (deduct credits from the
        // acting builder's owner only upon starting work, join an already-placed co-dispatched
        // friendly site, or retry every 13 ticks while waiting up to 15 s = 900 ticks for credits).
        for (builder_id, owner, team, structure_type, tile, wait_ticks) in blueprint_checks {
            let consume = self
                .units
                .get(builder_id)
                .is_some_and(|b| self.unit_behavior(b.unit_type) == UnitBehavior::ConsumedBuilder);
            if let Some(existing_site) =
                self.find_friendly_construction_site_at(team, structure_type, tile)
            {
                if consume {
                    finished_builders.push(builder_id);
                } else if let Some(b) = self.units.get_mut(builder_id) {
                    b.order = UnitOrder::Build {
                        target: existing_site,
                    };
                }
                continue;
            }
            let allow_force_nano = !self.profile_for(structure_type).is_structure
                && self.units.get(builder_id).is_some_and(|b| {
                    self.profile_for(b.unit_type)
                        .can_force_nano_build
                        .contains(&structure_type)
                });
            if !self.can_place_build_target_at_ignoring_blueprint(
                owner,
                team,
                structure_type,
                tile,
                Some((structure_type, tile)),
                &[builder_id],
                allow_force_nano,
            ) {
                finished_builders.push(builder_id);
                continue;
            }
            let direct_cost = self.profile_for(structure_type).cumulative_cost.max(0);
            let retry_due = wait_ticks.is_multiple_of(BLUEPRINT_CREDIT_RETRY_CADENCE_TICKS);
            // P2SC-043 / H1-11: Do not expire a waiting blueprint during the 13-tick retry
            // cooldown without first checking live credits once the retry window elapses.
            if !retry_due {
                let next_wait = wait_ticks.saturating_add(1);
                if let Some(b) = self.units.get_mut(builder_id)
                    && let UnitOrder::BuildBlueprint {
                        wait_ticks: ref mut wt,
                        ..
                    } = b.order
                {
                    *wt = next_wait;
                }
                continue;
            }
            if self.player_credits(owner) < direct_cost {
                let next_wait = wait_ticks.saturating_add(1);
                let order_age = self
                    .units
                    .get(builder_id)
                    .map_or(next_wait, |b| b.order_age_ticks);
                let expired = order_age >= BLUEPRINT_LOW_CREDIT_WAIT_TICKS;
                if expired {
                    finished_builders.push(builder_id);
                } else if let Some(b) = self.units.get_mut(builder_id)
                    && let UnitOrder::BuildBlueprint {
                        wait_ticks: ref mut wt,
                        ..
                    } = b.order
                {
                    *wt = next_wait;
                }
                continue;
            }
            if let Some(site_id) =
                self.place_structure_site(owner, team, structure_type, tile, events)
            {
                if self.units.get(builder_id).is_some_and(|builder| {
                    self.profile_for(builder.unit_type)
                        .produces_deployed
                        .contains(&structure_type)
                }) {
                    self.apply_initial_deployed_state(site_id);
                }
                if consume {
                    self.consume_unit(builder_id, events);
                } else if let Some(b) = self.units.get_mut(builder_id) {
                    b.order = UnitOrder::Build { target: site_id };
                }
            } else {
                finished_builders.push(builder_id);
            }
        }

        // Apply multi-builder assist stacking cleanly (construction sites only; never upgrades).
        for (target, power_pct, worker_id) in build_assists {
            let mut completed_info: Option<(UnitId, UnitTypeId, TeamId, Vec2Fx)> = None;
            if let Some(site) = self.units.get_mut(target)
                && site.under_construction
                && advance_site_construction_pct(site, power_pct)
            {
                completed_info = Some((site.id, site.unit_type, site.team, site.pos));
            }
            if let Some((unit_id, unit_type, team, pos)) = completed_info {
                self.fog_dirty = true;
                self.pending_spawn_events
                    .push(crate::events::UnitSpawnedEvent {
                        unit: unit_id,
                        unit_type,
                        team,
                        pos,
                        under_construction: false,
                    });
                events.production_completed.push(ProductionCompletedEvent {
                    producer: unit_id,
                    builder: worker_id,
                    pos,
                    unit: unit_id,
                    unit_type,
                    team,
                    is_upgrade: false,
                });
            }
        }

        for (target, rate) in repairs {
            if let Some(ally) = self.units.get_mut(target) {
                let _ = ally.apply_fractional_hp_heal(rate);
            }
        }

        for request in &reclaim_requests {
            if let Some(pos) = self.perform_reclaim_step(request, events) {
                beam_updates.push((request.builder, pos, work_beam_kind::RECLAIM));
            }
        }

        // A peer can finish the target before or after our turn. Retire
        // exactly one order, even for workers still approaching or warming up.
        for (id, target, previous) in reclaim_orders {
            if self
                .units
                .get(id)
                .and_then(|b| self.reclaim_position(b, target))
                .is_none()
            {
                if let ReclaimTarget::Deposit(deposit) = target
                    && !self.units.contains(deposit)
                    && let Some(pos) = previous
                    && self.continue_gathering(id, pos)
                {
                    continue;
                }
                finished_builders.push(id);
            }
        }

        for (builder_id, target_pos, kind) in beam_updates {
            if let Some(b) = self.units.get_mut(builder_id) {
                b.work_beam_target = Some(target_pos);
                b.work_beam_kind = kind;
            }
        }

        for builder_id in finished_builders {
            self.advance_unit_order_queue(builder_id);
        }
    }

    pub(crate) fn builder_range(&self, builder: &UnitState) -> Fixed {
        let profile = self.profile_for(builder.unit_type);
        if builder.is_deployed {
            profile.deployed_build_range.unwrap_or(profile.build_range)
        } else {
            profile.build_range
        }
    }

    fn continue_gathering(&mut self, id: UnitId, origin: Vec2Fx) -> bool {
        let Some(worker) = self.units.get(id) else {
            return false;
        };
        if !worker.order_queue.is_empty() {
            return false;
        }
        let range = self.builder_range(worker);
        let limit = Fixed::from_int(25);
        let mut candidates = Vec::new();
        for other in self.units.dense_slice() {
            if other.team != NEUTRAL_TEAM
                || other.under_construction
                || other.is_embarked()
                || !matches!(
                    self.unit_behavior(other.unit_type),
                    UnitBehavior::Deposit { .. }
                )
                || origin.distance(other.pos) >= limit
                || self
                    .reclaim_position(worker, ReclaimTarget::Deposit(other.id))
                    .is_none()
            {
                continue;
            }
            candidates.push((origin.distance_sq_raw(other.pos), other.id, other.pos));
        }
        candidates.sort_by_key(|&(d, id, _)| (d, id));
        let over_cliff = self.profile_for(worker.unit_type).over_cliff;
        for (_, deposit, point) in candidates {
            if worker.pos.distance(point) > range
                && (worker.is_structure
                    || self
                        .pathing
                        .reachable_waypoint(worker.pos, point, worker.move_domain, over_cliff)
                        .distance(point)
                        > range)
            {
                continue;
            }
            let Some(worker) = self.units.get_mut(id) else {
                return false;
            };
            worker.order = UnitOrder::Reclaim {
                point,
                target: Some(ReclaimTarget::Deposit(deposit)),
            };
            worker.reset_order_progress();
            return true;
        }
        false
    }

    pub(crate) fn reclaim_reach(&self, worker: &UnitState, target: ReclaimTarget) -> Fixed {
        match target {
            ReclaimTarget::Structure(id) | ReclaimTarget::Deposit(id) => {
                self.units.get(id).map_or_else(
                    || self.builder_range(worker),
                    |t| self.work_reach(worker, t.unit_type),
                )
            }
            ReclaimTarget::Wreck(_) => self.builder_range(worker) + Self::continuation(worker),
        }
    }

    /// The point is a picking hint only. A directly selected deposit takes
    /// precedence, followed by visible wreckage (when `allow_wrecks`), then a friendly building.
    pub(crate) fn select_reclaim_target(
        &self,
        team: TeamId,
        point: Vec2Fx,
        range: Fixed,
        allow_wrecks: bool,
    ) -> Option<ReclaimTarget> {
        let tile = self.map.world_to_tile(point);
        let mut structure = None;
        let mut distance = u128::MAX;
        for u in self.units.dense_slice() {
            if u.is_embarked()
                || (if self.occupies_grid(u) {
                    !self.occupied_cells(u).contains(tile)
                } else {
                    point.distance(u.pos) > u.radius
                })
            {
                continue;
            }
            if u.team == NEUTRAL_TEAM
                && matches!(
                    self.unit_behavior(u.unit_type),
                    UnitBehavior::Deposit { .. }
                )
                && self.unit_visibility(team, u.id) == UnitVisibility::Visible
            {
                return Some(ReclaimTarget::Deposit(u.id));
            }
            let d = point.distance_sq_raw(u.pos);
            if u.team == team && d < distance {
                distance = d;
                structure = Some(ReclaimTarget::Structure(u.id));
            }
        }
        if !allow_wrecks {
            return structure;
        }
        let reach = u128::from(range.to_raw().unsigned_abs());
        self.wrecks
            .dense_slice()
            .iter()
            .filter(|w| {
                w.remaining_credits > 0
                    && w.decay_ticks > 0
                    && self
                        .fog
                        .is_tile_visible(team, self.map.world_to_tile(w.pos))
            })
            .filter_map(|w| {
                let d = point.distance_sq_raw(w.pos);
                (d <= reach * reach).then_some((d, w.id))
            })
            .min_by_key(|&(d, _)| d)
            .map(|(_, id)| ReclaimTarget::Wreck(id))
            .or(structure)
    }

    pub(crate) fn reclaim_position(
        &self,
        builder: &UnitState,
        target: ReclaimTarget,
    ) -> Option<Vec2Fx> {
        match target {
            ReclaimTarget::Wreck(id) => {
                let p = self.profile_for(builder.unit_type);
                if !p.can_reclaim || p.build_power == 0 {
                    return None;
                }
                let w = self.wrecks.get(id)?;
                (w.remaining_credits > 0
                    && w.decay_ticks > 0
                    && self
                        .fog
                        .is_tile_visible(builder.team, self.map.world_to_tile(w.pos)))
                .then_some(w.pos)
            }
            ReclaimTarget::Deposit(id) | ReclaimTarget::Structure(id) => {
                let u = self.units.get(id)?;
                if u.is_embarked()
                    || u.id == builder.id
                    || u.hp_f32_bits() == 0
                    || self.unit_visibility(builder.team, id) != UnitVisibility::Visible
                {
                    return None;
                }
                let deposit = matches!(
                    self.unit_behavior(u.unit_type),
                    UnitBehavior::Deposit { .. }
                );
                let allowed = if matches!(target, ReclaimTarget::Deposit(_)) {
                    deposit
                        && u.team == NEUTRAL_TEAM
                        && self.can_gather_resources(builder.unit_type)
                } else {
                    !deposit
                        && (u.is_structure || !self.work_rules(builder.unit_type).structures_only)
                        && !self.is_team_invincible(builder.team)
                        && self.player_can_control_unit(builder.owner, builder.team, u)
                };
                allowed.then_some(u.pos)
            }
        }
    }

    fn perform_reclaim_step(
        &mut self,
        request: &ReclaimRequest,
        events: &mut TickEvents,
    ) -> Option<Vec2Fx> {
        let builder = self.units.get(request.builder)?;
        let pos = self.reclaim_position(builder, request.target)?;
        if builder.pos.distance(pos) > self.reclaim_reach(builder, request.target) {
            return None;
        }
        match request.target {
            ReclaimTarget::Deposit(id) => self.reclaim_deposit(id, request, events),
            ReclaimTarget::Structure(id) => self.reclaim_structure(id, request, events),
            ReclaimTarget::Wreck(id) => {
                let wreck = self.wrecks.get_mut(id)?;
                let gained = wreck.remaining_credits.min(request.wreck_rate);
                wreck.remaining_credits -= gained;
                if wreck.remaining_credits == 0 {
                    self.wrecks.remove(id);
                }
                self.add_player_credits(request.owner, gained);
                if gained > 0 {
                    events
                        .credit_earnings
                        .push(crate::events::CreditEarnedEvent {
                            player: request.owner,
                            team: self.team_for_player(request.owner),
                            amount: gained,
                            kind: crate::events::CreditEarningKind::WreckReclaim,
                        });
                }
                Some(pos)
            }
        }
    }

    fn reclaim_deposit(
        &mut self,
        id: UnitId,
        request: &ReclaimRequest,
        events: &mut TickEvents,
    ) -> Option<Vec2Fx> {
        let ty = self.units.get(id)?.unit_type;
        let UnitBehavior::Deposit { milli_hp_per_tick } = self.unit_behavior(ty) else {
            return None;
        };
        let price = self.registry.unit(ty)?.cost_credits;
        let multiplier = self
            .work_rules(self.units.get(request.builder)?.unit_type)
            .resource_multiplier
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(1.0);
        let target = self.units.get_mut(id)?;
        let pos = target.pos;
        let max_hp = target.max_hp.cast_unsigned();
        // Round the hull subtraction separately from the nominal amount
        // mined. Only the final step is capped to the remaining hull.
        let rate = Single::multiply(
            Single::ratio(milli_hp_per_tick, 1_000),
            multiplier.to_bits(),
        );
        let remaining = target.hp_f32_bits();
        let mined = rate.min(remaining);
        target.add_hp_f32_bits(mined | (1 << 31));
        let fraction = Single::divide_by_int(mined, max_hp);
        let gain = Single::multiply(fraction, Single::from_int(price));
        let worker = self.units.get_mut(request.builder)?;
        let credit = Single::add(worker.mining_credit_bits, gain);
        worker.mining_credit_bits = credit;
        if credit > 1.0_f32.to_bits() {
            let payout = Single::whole(u64::from(credit));
            worker.mining_credit_bits = Single::add(credit, Single::from_int(payout) | (1 << 31));
            self.add_player_credits(request.owner, payout);
            if payout > 0 {
                events
                    .credit_earnings
                    .push(crate::events::CreditEarnedEvent {
                        player: request.owner,
                        team: self.team_for_player(request.owner),
                        amount: payout,
                        kind: crate::events::CreditEarningKind::MiningDeposit,
                    });
            }
        }
        let depleted = remaining == mined;
        if depleted {
            self.remove_unit_without_wreck(id);
        }
        Some(pos)
    }

    fn reclaim_structure(
        &mut self,
        id: UnitId,
        request: &ReclaimRequest,
        events: &mut TickEvents,
    ) -> Option<Vec2Fx> {
        let target = self.units.get_mut(id)?;
        let pos = target.pos;

        // A new order waits before dismantling an already damaged hull or
        // early foundation. Neither path pays anything while work is ongoing.
        if target.under_construction {
            let total = target.build_time_ticks.max(1);
            let progress = if target.build_progress_bits == 0 {
                Single::ratio(target.build_progress, total)
            } else {
                target.build_progress_bits
            };
            if request.order_ticks < 100
                && (progress < 0.5_f32.to_bits()
                    || target.hp_f32_bits() < Single::ratio(target.max_hp.cast_unsigned(), 2))
            {
                return Some(pos);
            }
            let drain = Single::multiply(0.001_f32.to_bits(), 5.1_f32.to_bits());
            target.build_progress_bits = Single::add(progress, drain | (1 << 31));
            if target.build_progress_bits != 0 {
                let work = Single::scaled_double(target.build_progress_bits, total);
                target.build_progress = crate::unit::precision::Double::whole(work).cast_unsigned();
                return Some(pos);
            }
        } else {
            let half = Single::ratio(target.max_hp.cast_unsigned(), 2);
            if request.order_ticks < 100 && target.hp_f32_bits() < half {
                return Some(pos);
            }
            let repair = Single::ratio(
                request.repair_rate.to_raw().max(0).cast_unsigned(),
                crate::unit::FRACTIONAL_SCALE,
            );
            let drain = Single::multiply(repair, 5.1_f32.to_bits());
            target.add_hp_f32_bits(drain | (1 << 31));
            if target.hp_f32_bits() != 0 {
                return Some(pos);
            }
        }
        self.finish_structure_reclaim(id, request.owner, events);
        Some(pos)
    }

    fn finish_structure_reclaim(
        &mut self,
        id: UnitId,
        builder_owner: PlayerId,
        events: &mut TickEvents,
    ) {
        let Some(target) = self.units.get(id) else {
            return;
        };
        let profile = self.profile_for(target.unit_type);
        // SC-017: Explicit `reclaim_price` pays 1.0x unconditionally (even on incomplete sites).
        // Only when `reclaim_price` is absent does reclaim fall back to 0.8x of paid/declared cost.
        let explicit_reclaim_price = self
            .registry
            .unit(target.unit_type)
            .and_then(|p| p.traits.reclaim_price);
        let fallback_price = if target.under_construction && target.paid_cost > 0 {
            target.paid_cost
        } else {
            profile.declared_price()
        };
        let queued_refunds = self.take_queued_work_refunds(id);
        if self.remove_unit_without_wreck(id) {
            let earned = if let Some(explicit_price) = explicit_reclaim_price {
                let flat = explicit_price.max(0);
                if flat > 0 {
                    self.add_player_credits(builder_owner, flat);
                }
                flat
            } else {
                self.pay_reclaim(builder_owner, fallback_price)
            };
            if earned > 0 {
                events
                    .credit_earnings
                    .push(crate::events::CreditEarnedEvent {
                        player: builder_owner,
                        team: self.team_for_player(builder_owner),
                        amount: earned,
                        kind: crate::events::CreditEarningKind::StructureReclaim,
                    });
            }
            for (payer, amount) in queued_refunds {
                if amount > 0 {
                    self.add_player_credits(payer, amount);
                }
            }
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "repair bay sticky target validation, lowest-HP selection, and assist/heal dispatch"
    )]
    fn tick_repair_bays(&mut self, events: &mut TickEvents) {
        let mut assists: Vec<(UnitId, u32, UnitId)> = Vec::new();
        let mut beam_updates: Vec<(UnitId, Option<UnitId>, Option<Vec2Fx>, u8)> = Vec::new();
        let mut scan_timer_updates: Vec<(UnitId, u16)> = Vec::new();
        let mut strand_updates: Vec<(UnitId, Option<(UnitId, f32)>)> = Vec::new();

        for index in 0..self.units.len() {
            let Some(u) = self.units.get_dense(index) else {
                continue;
            };
            if !u.is_structure || u.under_construction || u.is_embarked() {
                continue;
            }
            let profile = self.profile_for(u.unit_type);
            if profile.role != UnitRole::RepairBay {
                continue;
            }
            // A0100: Completed uncarried Repair Bays advance their scan timer on every tick even
            // while executing an explicit order or sticky work, so finishing a long explicit repair
            // scans immediately on the first idle update.
            let next_scan_timer = u.repair_scan_timer_ticks.saturating_add(1);
            if !matches!(u.order, UnitOrder::Idle) {
                scan_timer_updates.push((u.id, next_scan_timer));
                // P1-23: Advance per-strand presentation state even while busy on an explicit order.
                let explicit_target = if u.work_beam_target.is_some() {
                    match u.order {
                        UnitOrder::Repair { target } | UnitOrder::Build { target } => self
                            .units
                            .get(target)
                            .map(|ally| (ally.id, crate::pixel::pixels(ally.radius))),
                        _ => None,
                    }
                } else {
                    None
                };
                strand_updates.push((u.id, explicit_target));
                continue;
            }
            let range = profile.build_range;
            let range_raw = u128::from(range.to_raw().unsigned_abs());
            let range_sq = range_raw.saturating_mul(range_raw);
            let sticky_range = range.saturating_add(Fixed::from_ratio(1, 4));
            let sticky_range_raw = u128::from(sticky_range.to_raw().unsigned_abs());
            let sticky_range_sq = sticky_range_raw.saturating_mul(sticky_range_raw);
            let build_power = if u.is_deployed {
                profile.deployed_build_power.unwrap_or(profile.build_power)
            } else {
                profile.build_power
            };
            let build_power_pct = profile.build_power_pct;
            let repair_rate = profile.repair_per_sec;

            let (bay_id, team, pos, previous) = (u.id, u.team, u.pos, u.sticky_repair_target);
            // P2SC-037 / H1-05: Validate sticky target eligibility via `can_repair_target` and
            // exclude resource deposits before mutating the target.
            let sticky_can_repair = previous.is_some_and(|tid| {
                self.units.get(tid).is_some_and(|ally| {
                    let is_deposit = matches!(
                        self.unit_behavior(ally.unit_type),
                        rw_types::UnitBehavior::Deposit { .. }
                    );
                    !is_deposit
                        && self.can_repair_target(u, ally)
                        && pos.distance_sq_raw(ally.pos) <= sticky_range_sq
                })
            });
            // Check sticky repair/build target first (repair bays stick until healed/completed or
            // out of continuation range: acquire `< range`, continue `<= range + 5 px`).
            let sticky_valid = if sticky_can_repair {
                previous.and_then(|tid| {
                    let ally = self.units.get_mut(tid)?;
                    if ally.team != team
                        || ally.id == bay_id
                        || ally.is_embarked()
                        || pos.distance_sq_raw(ally.pos) > sticky_range_sq
                    {
                        return None;
                    }
                    let radius_px = crate::pixel::pixels(ally.radius);
                    if ally.under_construction && build_power > 0 {
                        Some((ally.id, ally.pos, true, radius_px))
                    } else if !ally.under_construction
                        && ally.hp < ally.max_hp
                        && repair_rate > Fixed::ZERO
                    {
                        // Complete the repair before scanning so an idle bay can
                        // release and retarget on the same update.
                        ally.apply_fractional_hp_heal(repair_rate);
                        (ally.hp < ally.max_hp).then_some((ally.id, ally.pos, false, radius_px))
                    } else {
                        None
                    }
                })
            } else {
                None
            };

            if let Some((tid, tpos, is_build, radius_px)) = sticky_valid {
                scan_timer_updates.push((bay_id, next_scan_timer));
                strand_updates.push((bay_id, Some((tid, radius_px))));
                if is_build {
                    assists.push((tid, build_power.saturating_mul(build_power_pct), bay_id));
                    beam_updates.push((bay_id, Some(tid), Some(tpos), work_beam_kind::BUILD));
                } else {
                    beam_updates.push((bay_id, Some(tid), Some(tpos), work_beam_kind::REPAIR));
                }
                continue;
            }
            strand_updates.push((bay_id, None));

            // Repair Bay auto-acquisition waits until its idle scan timer
            // strictly exceeds 40 ticks before acquiring a new target.
            if next_scan_timer <= 40 {
                scan_timer_updates.push((bay_id, next_scan_timer));
                if previous.is_some() {
                    beam_updates.push((bay_id, None, None, work_beam_kind::NONE));
                }
                continue;
            }
            scan_timer_updates.push((bay_id, 0));

            let mut best_combined: Option<(UnitId, Vec2Fx, u32, u128)> = None;
            self.spatial.for_each_in_radius(pos, range, |node| {
                if node.team != team || node.unit_id == bay_id {
                    return;
                }
                let Some(ally) = self.units.get(node.unit_id) else {
                    return;
                };
                if ally.is_embarked() {
                    return;
                }
                let is_deposit = matches!(
                    self.unit_behavior(ally.unit_type),
                    rw_types::UnitBehavior::Deposit { .. }
                );
                if is_deposit
                    || !self
                        .units
                        .get(bay_id)
                        .is_some_and(|bay| self.can_repair_target(bay, ally))
                {
                    return;
                }
                let d_sq = pos.distance_sq_raw(ally.pos);
                if d_sq >= range_sq {
                    return;
                }
                // Assist construction sites ONLY (Repair Bay does NOT speed up factory upgrades!).
                // SA013/SA014: Rank eligible sites and wounded allies together by current float HP.
                let eligible = (ally.under_construction && build_power > 0)
                    || (!ally.under_construction
                        && ally.hp < ally.max_hp
                        && repair_rate > Fixed::ZERO);
                if eligible
                    && best_combined.is_none_or(|(bid, _, bhp, bd)| {
                        (ally.hp_f32_bits(), d_sq, ally.id) < (bhp, bd, bid)
                    })
                {
                    best_combined = Some((ally.id, ally.pos, ally.hp_f32_bits(), d_sq));
                }
            });

            // Acquire target on the scan tick (tick 41) without applying work until the next
            // tick (tick 42), matching the post-work idle scan order.
            if let Some((chosen_id, _, _, _)) = best_combined {
                beam_updates.push((bay_id, Some(chosen_id), None, work_beam_kind::NONE));
            } else if previous.is_some() {
                beam_updates.push((bay_id, None, None, work_beam_kind::NONE));
            }
        }

        for (bay_id, timer) in scan_timer_updates {
            if let Some(bay) = self.units.get_mut(bay_id) {
                bay.repair_scan_timer_ticks = timer;
            }
        }

        for (bay_id, sticky, target_pos, kind) in beam_updates {
            if let Some(bay) = self.units.get_mut(bay_id) {
                bay.sticky_repair_target = sticky;
                bay.work_beam_target = target_pos;
                bay.work_beam_kind = kind;
            }
        }

        for (bay_id, active_target) in strand_updates {
            if let Some(bay) = self.units.get_mut(bay_id) {
                if let Some((tid, radius_px)) = active_target {
                    let seed = bay.creation_seq;
                    let strands = bay.repair_beam_strands.get_or_insert_with(|| {
                        Box::new(crate::unit::RepairBeamStrandsState::new(seed))
                    });
                    strands.step_engaged(tid, radius_px, 1.0_f32);
                } else if let Some(strands) = &mut bay.repair_beam_strands {
                    strands.clear_disengaged();
                }
            }
        }

        for (site_id, power_pct, bay_id) in assists {
            let mut completed_info: Option<(UnitId, UnitTypeId, TeamId, Vec2Fx)> = None;
            if let Some(site) = self.units.get_mut(site_id)
                && site.under_construction
                && advance_site_construction_pct(site, power_pct)
            {
                completed_info = Some((site.id, site.unit_type, site.team, site.pos));
            }
            if let Some((unit_id, unit_type, team, pos)) = completed_info {
                self.fog_dirty = true;
                self.pending_spawn_events
                    .push(crate::events::UnitSpawnedEvent {
                        unit: unit_id,
                        unit_type,
                        team,
                        pos,
                        under_construction: false,
                    });
                events.production_completed.push(ProductionCompletedEvent {
                    producer: unit_id,
                    builder: Some(bay_id),
                    pos,
                    unit: unit_id,
                    unit_type,
                    team,
                    is_upgrade: false,
                });
            }
        }
    }

    fn tick_upgrades(&mut self, events: &mut TickEvents) {
        // Upgrades queued through `handle_upgrade_structure` / `handle_revert_structure` live in
        // `production_queue` and advance in strict FIFO order inside `tick_factories` so upgrades
        // never interrupt an in-progress unit build. Only advance standalone legacy `u.upgrade`
        // entries when `production_queue` has no upgrade entry and no preceding units.
        let mut completed: Vec<(UnitId, UnitTypeId)> = Vec::new();
        for u in self.units.dense_slice_mut() {
            if u.under_construction || u.is_embarked() || !u.production_queue.is_empty() {
                continue;
            }
            if let Some(upg) = u.upgrade.as_mut() {
                upg.progress_ticks = upg.progress_ticks.saturating_add(1);
                if upg.progress_ticks >= upg.total_ticks.max(1) {
                    completed.push((u.id, upg.target_type));
                }
            }
        }

        for (unit_id, target_type) in completed {
            self.complete_structure_upgrade_or_revert(unit_id, target_type, events);
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "upgrade/revert transition preserves shield, energy, turret f32/warmup/reload, and revalidates trailing queues"
    )]
    pub(crate) fn complete_structure_upgrade_or_revert(
        &mut self,
        unit_id: UnitId,
        target_type: UnitTypeId,
        events: &mut TickEvents,
    ) {
        let prev_state = self.units.get(unit_id).map(|u| {
            let is_revert = self.is_revert_target(u.unit_type, target_type);
            let is_laser_t2 = self.profile_for(target_type).role == UnitRole::LaserDefense;
            let prev_turrets: Vec<_> = u
                .turrets
                .iter()
                .map(|t| {
                    (
                        t.local_angle,
                        t.world_angle,
                        t.world_angle_f32_bits,
                        t.has_precise_angle,
                        t.reload_remaining,
                        t.reload_remaining_f32_bits,
                        t.warmup_progress,
                        t.warmup_f32_bits,
                        t.target,
                        t.target_slot,
                    )
                })
                .collect();
            (
                is_revert,
                is_laser_t2,
                u.max_shield,
                u.energy_balance(),
                u.max_energy,
                prev_turrets,
            )
        });
        let Some((
            is_revert,
            is_laser_t2,
            old_max_shield,
            old_energy,
            old_max_energy,
            prev_turrets,
        )) = prev_state
        else {
            return;
        };
        let transformed_team = if is_revert {
            self.complete_structure_revert(unit_id, target_type)
        } else {
            // Construction work accounting (`SC-018`):
            // - Laser Defense T1->T2 adds `+900` flat HP while preserving capacitor energy & lockout.
            // - Other upgrades preserve proportional HP/energy ratios, grant full newly-unlocked
            //   shield/energy when `old_max == 0`, and carry over matching turret angles/reload/warmup
            //   clamped to the upgraded mount's delay and warmup caps.
            let proportional = !is_laser_t2;
            let res = self.transform_unit_type_with_hp_mode(unit_id, target_type, proportional);
            if res.is_some() {
                let mount_caps: Vec<(u16, f32, u16, f32)> = {
                    let target_profile = self.profile_for(target_type);
                    target_profile
                        .turrets
                        .iter()
                        .map(|spec| {
                            let wp_reload = self
                                .registry
                                .weapon(spec.weapon_id)
                                .map_or(0, |w| u16::try_from(w.reload_ticks).unwrap_or(u16::MAX));
                            let delay_f32 = spec
                                .reload_delay_ticks_f32_bits
                                .map_or(f32::from(wp_reload), f32::from_bits);
                            #[expect(
                                clippy::cast_possible_truncation,
                                clippy::cast_sign_loss,
                                reason = "non-negative weapon reload ticks fit in u16"
                            )]
                            let delay_ticks =
                                (delay_f32.ceil() as u32).min(u32::from(u16::MAX)) as u16;
                            let warmup_ticks = spec.warmup_ticks;
                            let warmup_f32 = f32::from(warmup_ticks);
                            (delay_ticks, delay_f32, warmup_ticks, warmup_f32)
                        })
                        .collect()
                };
                if let Some(u) = self.units.get_mut(unit_id) {
                    if proportional && old_max_shield == 0 && u.max_shield > 0 {
                        u.set_shield(u.max_shield);
                    }
                    if proportional && u.max_energy > Fixed::ZERO {
                        if old_max_energy <= Fixed::ZERO {
                            u.set_energy_balance(u.max_energy.to_f32());
                        } else {
                            u.set_energy_balance(
                                old_energy * u.max_energy.to_f32() / old_max_energy.to_f32(),
                            );
                        }
                    }
                    for (
                        (
                            t,
                            &(
                                local_ang,
                                world_ang,
                                world_ang_f32_bits,
                                has_precise,
                                reload_rem,
                                reload_f32_bits,
                                warmup_prog,
                                warmup_f32_bits,
                                target,
                                target_slot,
                            ),
                        ),
                        &(max_delay_u16, max_delay_f32, max_warmup_u16, max_warmup_f32),
                    ) in u
                        .turrets
                        .iter_mut()
                        .zip(prev_turrets.iter())
                        .zip(mount_caps.iter())
                    {
                        t.local_angle = local_ang;
                        t.world_angle = world_ang;
                        t.target = target;
                        t.world_angle_f32_bits = world_ang_f32_bits;
                        t.has_precise_angle = has_precise;
                        t.target_slot = target_slot;
                        let reload_ticks_clamped = reload_rem.min(u32::from(max_delay_u16));
                        t.reload_remaining = reload_ticks_clamped;
                        #[expect(
                            clippy::cast_precision_loss,
                            reason = "reload ticks are small non-negative integers"
                        )]
                        let prev_reload_f32 = if reload_f32_bits != 0 {
                            f32::from_bits(reload_f32_bits)
                        } else {
                            reload_rem as f32
                        };
                        let reload_float_clamped = prev_reload_f32.clamp(0.0_f32, max_delay_f32);
                        t.reload_remaining_f32_bits = if reload_float_clamped > 0.0_f32 {
                            reload_float_clamped.to_bits()
                        } else {
                            0
                        };
                        t.warmup_progress = warmup_prog.min(max_warmup_u16);
                        let prev_warmup_f32 = f32::from_bits(warmup_f32_bits);
                        let clamped_warmup_f32 = prev_warmup_f32.clamp(0.0_f32, max_warmup_f32);
                        t.warmup_f32_bits = if clamped_warmup_f32 > 0.0_f32 {
                            clamped_warmup_f32.to_bits()
                        } else {
                            0
                        };
                    }
                }
            }
            res
        };
        if let Some(team) = transformed_team {
            // SC-044: Revalidate trailing queue entries against the converted unit's capabilities,
            // refunding and pruning any items no longer admitted by `target_type`.
            let (can_produce, upgrade_to, revert_to) = {
                let p = self.profile_for(target_type);
                (p.can_produce.clone(), p.upgrade_to.clone(), p.revert_to)
            };
            let factory_speed = self.producer_factory_speed(target_type);
            let (
                has_nuke,
                has_anti_nuke,
                can_deploy,
                can_submerge,
                has_blink_ability,
                has_transform_ability,
                has_pods_ability,
            ) = {
                let np = self.profile_for(target_type);
                let mut blink = false;
                let mut transform = false;
                let mut pods = false;
                for ab in self.unit_abilities(target_type) {
                    match ab.effect_kind() {
                        rw_types::AbilityEffect::Blink | rw_types::AbilityEffect::InstallBlink => {
                            blink = true;
                        }
                        rw_types::AbilityEffect::Transform => transform = true,
                        rw_types::AbilityEffect::SpawnPods => pods = true,
                        _ => {}
                    }
                }
                (
                    np.nuke_spec.is_some(),
                    np.anti_nuke_spec.is_some(),
                    np.can_deploy,
                    np.can_submerge,
                    blink,
                    transform,
                    pods,
                )
            };
            let mut invalid_refunds: Vec<(PlayerId, i32)> = Vec::new();
            if let Some(u) = self.units.get_mut(unit_id) {
                let owner = u.owner;
                let item_valid = |item_type: UnitTypeId, is_upgrade: bool| -> bool {
                    if is_upgrade {
                        upgrade_to.contains(&item_type)
                            || revert_to.is_some_and(|(rt, _)| rt == item_type)
                    } else {
                        can_produce.contains(&item_type)
                    }
                };
                let mut kept_prod = Vec::with_capacity(u.production_queue.len());
                let mut pruned_prod_head = false;
                for (idx, item) in u.production_queue.drain(..).enumerate() {
                    if item_valid(item.unit_type, item.is_upgrade) {
                        kept_prod.push(item);
                    } else {
                        if idx == 0 {
                            pruned_prod_head = true;
                        }
                        if u.work_queue.is_empty() && item.paid_credits > 0 {
                            invalid_refunds.push((owner, item.paid_credits));
                        }
                    }
                }
                u.production_queue = kept_prod;
                if pruned_prod_head {
                    u.production_progress_rem = 0;
                }
                if !u.work_queue.is_empty() {
                    let mut kept_work = Vec::with_capacity(u.work_queue.len());
                    let mut pruned_work_head = false;
                    for (idx, item) in u.work_queue.drain(..).enumerate() {
                        use crate::actions::ActionWorkKind as K;
                        let valid = match item.kind {
                            K::ProduceUnit {
                                unit_type: ut,
                                is_upgrade,
                            } => item_valid(ut, is_upgrade),
                            K::BuildNuke | K::LaunchNuke { .. } => has_nuke,
                            K::BuildAntiNuke => has_anti_nuke || u.modular_has_anti_nuke,
                            K::DeployConvert { .. } => can_deploy,
                            K::NautilusSubmerge { .. } => can_submerge,
                            K::TransformConvert { .. } => has_transform_ability,
                            K::InstallBlink | K::CastBlink { .. } => {
                                has_blink_ability || u.modular_has_blink
                            }
                            K::LaunchScoutPod { .. } => has_pods_ability,
                            K::BugBeeExplode { .. } => true,
                        };
                        if valid {
                            kept_work.push(item);
                        } else {
                            if idx == 0 {
                                pruned_work_head = true;
                            }
                            // P3SC-015: Restore already-deducted warheads when pruning LaunchNuke.
                            if matches!(item.kind, K::LaunchNuke { .. }) {
                                u.stored_nukes = u.stored_nukes.saturating_add(1);
                            }
                            if item.paid_credits > 0 {
                                invalid_refunds.push((item.payer, item.paid_credits));
                            }
                        }
                    }
                    u.work_queue = kept_work;
                    if pruned_work_head {
                        u.production_progress_rem = 0;
                        u.action_move_locked = u.work_queue.first().is_some_and(|w| w.cannot_move);
                    }
                    crate::actions::sync_unit_work_mirrors(u, factory_speed);
                }
            }
            for (payer, amount) in invalid_refunds {
                self.add_player_credits(payer, amount);
            }
            let pos = self.units.get(unit_id).map_or(Vec2Fx::ZERO, |u| u.pos);
            events.production_completed.push(ProductionCompletedEvent {
                producer: unit_id,
                builder: Some(unit_id),
                pos,
                unit: unit_id,
                unit_type: target_type,
                team,
                is_upgrade: true,
            });
        }
    }

    pub(crate) fn finish_factory_queue(&mut self, factory: UnitId, events: &mut TickEvents) {
        while let Some(len) = self
            .units
            .get(factory)
            .map(|f| f.production_queue.len())
            .filter(|&len| len > 0)
        {
            self.tick_factories(events, Some(factory));
            if self
                .units
                .get(factory)
                .is_none_or(|f| f.production_queue.len() >= len)
            {
                break;
            }
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "handles production speed scaling, unit caps, embark-on-produce, and rally targets"
    )]
    fn tick_factories(&mut self, events: &mut TickEvents, force: Option<UnitId>) {
        struct FactorySpawn {
            factory_id: UnitId,
            team: TeamId,
            owner: PlayerId,
            unit_type: UnitTypeId,
            spawn_pos: Vec2Fx,
            exit_pos: Option<Vec2Fx>,
            launch_heading: Option<AngleFx>,
            embark_into_factory: bool,
            spawn_deployed: bool,
            rally: Option<(Vec2Fx, RallyMode)>,
            rally_target: Option<UnitId>,
        }
        let unit_cap = self.config.unit_cap_per_team;
        if force.is_none() {
            self.scratch_factory_stepped.clear();
        }
        // SC-003 + SC-059: Count mobile units via `unit_counts_toward_cap` (deployed mobiles
        // remain cap-counted) using a zero-allocation stack array indexed by PlayerId.
        let mut player_counts = [0_u32; 256];
        for u in self.units.dense_slice() {
            if self.unit_counts_toward_cap(u) {
                let slot = &mut player_counts[usize::from(u.owner.0)];
                *slot = slot.saturating_add(1);
            }
        }

        let mut spawns: Vec<FactorySpawn> = Vec::new();
        let mut completed_upgrades: Vec<(UnitId, UnitTypeId)> = Vec::new();
        let range = if let Some(id) = force {
            let Some(i) = self.units.dense_index_of(id) else {
                return;
            };
            i..i + 1
        } else {
            0..self.units.len()
        };
        for idx in range {
            let Some(factory) = self.units.get_dense(idx) else {
                continue;
            };
            let Some(item) = factory.production_queue.first() else {
                continue;
            };
            if factory.under_construction || factory.is_embarked() {
                continue;
            }
            if let Some(head) = factory.work_queue.first()
                && !matches!(
                    head.kind,
                    crate::actions::ActionWorkKind::ProduceUnit { .. }
                )
            {
                // T05: Shared producer queue advances strictly head-only.
                continue;
            }
            let (factory_type, factory_owner, factory_form) = (
                factory.unit_type,
                factory.owner,
                self.transport_form(factory),
            );
            let rules = self.work_rules(factory_type);
            let rate = if !item.is_upgrade {
                self.work_rules(item.unit_type)
                    .build_rate
                    .filter(|&rate| crate::work::valid_rate(rate))
            } else if self.is_revert_target(factory_type, item.unit_type) {
                rules.downgrade()
            } else {
                self.registry.unit(item.unit_type).and_then(upgrade_rate)
            };
            let tr_cap = self
                .units
                .get_dense(idx)
                .map_or(0, |f| self.cargo_capacity(f));
            let (speed_mult_pct, embark_on_produce) = {
                let fp = self.profile_for(factory_type);
                (
                    fp.production_speed_mult_pct.max(1),
                    fp.embark_on_produce
                        || (fp.embark_on_produce_when_submerged
                            && factory_form == crate::world::TransportForm::Submerged)
                        || (rules.embark_on_produce_on_land
                            && factory_form == crate::world::TransportForm::Land),
                )
            };

            let factory_speed = self.producer_factory_speed(factory_type);
            if force.is_none()
                && let Some(uid) = self.units.get_dense(idx).map(|u| u.id)
            {
                self.scratch_factory_stepped.push(uid);
            }
            let ready_candidate = {
                let Some(u) = self.units.get_dense_mut(idx) else {
                    continue;
                };
                let front_is_upgrade = u.production_queue[0].is_upgrade;
                let eff_speed_mult = u32::from(speed_mult_pct);
                let total_pct = u32::from(u.production_progress_rem).saturating_add(eff_speed_mult);
                u.production_progress_rem = u16::try_from(total_pct % 100).unwrap_or(0);
                let step_ticks = total_pct / 100;
                let Some(front) = u.production_queue.first_mut() else {
                    continue;
                };
                let total = front.total_ticks.max(1);
                front.progress_ticks = front.progress_ticks.saturating_add(step_ticks).min(total);
                let complete = force.is_some()
                    || match &mut front.progress_bits {
                        Some(bits) => {
                            if let Some(rate) = rate {
                                let step =
                                    crate::specs::scaled_rate(rate.to_bits(), eff_speed_mult);
                                *bits = Single::add(*bits, step).min(1.0_f32.to_bits());
                                *bits >= 1.0_f32.to_bits()
                            } else {
                                advance_work(bits, total, eff_speed_mult)
                            }
                        }
                        None => front.progress_ticks >= total,
                    };
                let synced_bits = front.progress_bits.unwrap_or_else(|| {
                    if complete {
                        1.0_f32.to_bits()
                    } else {
                        Single::ratio(front.progress_ticks, total)
                    }
                });
                if let Some(head) = u.work_queue.first_mut()
                    && matches!(
                        head.kind,
                        crate::actions::ActionWorkKind::ProduceUnit { .. }
                    )
                {
                    head.progress_bits = synced_bits;
                }
                if front_is_upgrade {
                    front.progress_ticks = if complete {
                        total
                    } else {
                        front.progress_ticks.min(total - 1)
                    };
                    if let Some(upg) = u.upgrade.as_mut() {
                        upg.progress_ticks = front.progress_ticks;
                    }
                    if complete {
                        let target = u.production_queue.remove(0).unit_type;
                        if matches!(
                            u.work_queue.first().map(|w| w.kind),
                            Some(crate::actions::ActionWorkKind::ProduceUnit { .. })
                        ) {
                            let _ = u.work_queue.remove(0);
                            crate::actions::sync_unit_work_mirrors(u, factory_speed);
                        }
                        u.upgrade = None;
                        completed_upgrades.push((u.id, target));
                    }
                    continue;
                }
                if !complete {
                    front.progress_ticks = front.progress_ticks.min(total - 1);
                    continue;
                }
                front.progress_ticks = total;
                u.production_progress_rem = 0;
                let exit = u.pos
                    + Vec2Fx::new(
                        u.radius.saturating_add(Fixed::from_ratio(7, 2)),
                        Fixed::ZERO,
                    );
                (
                    u.id,
                    u.team,
                    u.owner,
                    front.unit_type,
                    exit,
                    u.pos,
                    u.rally_point,
                    u.rally_target,
                )
            };

            let (factory_id, team, owner, unit_type, raw_pos, origin_pos, rally, rally_target) =
                ready_candidate;

            if player_counts[usize::from(factory_owner.0)] >= unit_cap {
                continue;
            }

            let Some(product) = self.registry.unit(unit_type) else {
                continue;
            };
            let domain = product.move_domain;
            let radius = product.radius;
            let over_cliff = self.profile_for(unit_type).over_cliff;
            let Some(factory) = self.units.get(factory_id) else {
                continue;
            };
            let mobile_exit = rules.exit.filter(|_| !self.occupies_grid(factory));
            let mobile_launch =
                mobile_exit.and_then(|exit| self.mobile_launch(factory, exit, domain, over_cliff));
            let airborne = factory.move_domain == MoveDomain::Air
                && factory.altitude >= Fixed::from_ratio(1, 5);
            if (embark_on_produce
                || (mobile_exit.is_some() && (airborne || mobile_launch.is_none())))
                && tr_cap > 0
            {
                let slot_cost = self.cargo_slot_cost_for_type(unit_type);
                let used_slots: u16 = self.units.get(factory_id).map_or(tr_cap, |f| {
                    f.passengers
                        .iter()
                        .filter_map(|&pid| self.units.get(pid))
                        .map(|p| self.cargo_slot_cost(p))
                        .fold(0_u16, u16::saturating_add)
                });
                if used_slots.saturating_add(slot_cost) > tr_cap {
                    // Bay full: hold production completion until passenger space frees up!
                    continue;
                }
                let speed = self.producer_factory_speed(factory_type);
                if let Some(u) = self.units.get_dense_mut(idx)
                    && !u.production_queue.is_empty()
                {
                    let _ = u.production_queue.remove(0);
                    if matches!(
                        u.work_queue.first().map(|w| w.kind),
                        Some(crate::actions::ActionWorkKind::ProduceUnit { .. })
                    ) {
                        let _ = u.work_queue.remove(0);
                        crate::actions::sync_unit_work_mirrors(u, speed);
                    }
                    let slot = &mut player_counts[usize::from(owner.0)];
                    *slot = slot.saturating_add(1);
                    spawns.push(FactorySpawn {
                        factory_id,
                        team,
                        owner,
                        unit_type,
                        spawn_pos: origin_pos,
                        exit_pos: None,
                        launch_heading: None,
                        embark_into_factory: true,
                        spawn_deployed: false,
                        rally: None,
                        rally_target: None,
                    });
                }
                continue;
            }

            let valid_target = rally_target.filter(|&id| {
                self.units
                    .get(id)
                    .is_some_and(|t| t.team == team && !t.is_embarked() && t.hp_f32_bits() > 0)
            });
            let alternate = factory.alternate_exit;
            let lane = if alternate {
                Fixed::ZERO
            } else {
                Fixed::from_ratio(1, 20)
            };
            let (spawn_pos, exit_pos, launch_heading) = if self.occupies_grid(factory) {
                let occupied = self.occupied_cells(factory);
                // The product starts inside its producer. Its own pad and parked
                // mobiles are traversable during launch, other buildings are not.
                let perimeter_open = |pos: Vec2Fx| {
                    if domain == MoveDomain::Air {
                        return true;
                    }
                    if !self.spatial.is_empty() {
                        let query_r = radius
                            .saturating_add(self.max_target_radius)
                            .saturating_add(Fixed::from_int(4));
                        let mut blocked = false;
                        self.spatial.for_each_in_radius_until(pos, query_r, |node| {
                            if node.unit_id != factory_id
                                && let Some(u) = self.units.get(node.unit_id)
                                && self.occupies_grid(u)
                                && self.occupied_cells(u).distance_to(pos, self.map.tile_size)
                                    < radius
                            {
                                blocked = true;
                                return false;
                            }
                            true
                        });
                        return !blocked;
                    }
                    !self.units.dense_slice().iter().any(|u| {
                        u.id != factory_id
                            && self.occupies_grid(u)
                            && self.occupied_cells(u).distance_to(pos, self.map.tile_size) < radius
                    })
                };
                let has_rally = rally.is_some() || valid_target.is_some();
                let distance = rules.exit.map_or_else(
                    || {
                        factory.radius.saturating_mul(Fixed::from_int(if has_rally {
                            2
                        } else {
                            3
                        }))
                    },
                    |exit| crate::pixel::tiles(exit.distance),
                );
                let heading = rules.exit.and_then(|exit| exit.direction).map_or(
                    AngleFx::QUARTER_TURN,
                    |angle| {
                        factory
                            .heading
                            .wrapping_add(crate::pixel::heading_bin(angle + 180.0).to_raw())
                    },
                );
                let axis = Vec2Fx::from_angle(AngleFx::from_raw((heading.to_raw() & !7) + 4));
                let mut exit = origin_pos + axis.scale(distance);
                if !has_rally {
                    exit += axis.perp().scale(lane);
                }
                // Try the actual departure leg first. Only search the perimeter
                // when another hull or impassable terrain obstructs that leg.
                let Some(exit) = self.find_passable_pos_where(
                    exit,
                    factory,
                    domain,
                    over_cliff,
                    radius,
                    perimeter_open,
                ) else {
                    continue;
                };
                let offset = if let Some(exit) = rules.exit {
                    Vec2Fx::new(
                        crate::pixel::fixed(exit.x) / Fixed::from_int(20),
                        crate::pixel::fixed(exit.y) / Fixed::from_int(20),
                    )
                } else if self.unit_behavior(factory_type) == UnitBehavior::Nest {
                    Vec2Fx::new(Fixed::ZERO, Fixed::from_ratio(-1, 20))
                } else {
                    let setback = if factory.move_domain == MoveDomain::Naval {
                        Fixed::ONE
                    } else {
                        Fixed::from_int(5)
                    };
                    Vec2Fx::new(
                        Fixed::ZERO,
                        Fixed::from_ratio(1, 4).max(radius.saturating_sub(setback)),
                    )
                };
                let launch = self.map.clamp_world_pos(origin_pos + offset);
                let tile = self.map.world_to_tile(launch);
                let center_spawn = if domain == MoveDomain::Air
                    || occupied.contains(tile)
                    || self.factory_lane_open(occupied, tile, domain, over_cliff)
                {
                    launch
                } else {
                    // Launch inside the producer when the hull offset would
                    // skip a closed face on the way to an alternate exit.
                    origin_pos
                };
                (
                    center_spawn,
                    (distance > Fixed::ZERO).then_some(exit),
                    Some(heading),
                )
            } else if let Some((pos, exit, heading)) = mobile_launch {
                (pos, Some(exit), Some(heading))
            } else if mobile_exit.is_some() {
                continue;
            } else {
                let clear = |pos: Vec2Fx| {
                    let overlaps =
                        |other: Vec2Fx, other_radius: Fixed, other_domain: MoveDomain| {
                            (domain == MoveDomain::Air) == (other_domain == MoveDomain::Air)
                                && pos.distance(other) < radius.saturating_add(other_radius)
                        };
                    let blocked_by_live = if self.spatial.is_empty() {
                        self.units.dense_slice().iter().any(|u| {
                            if u.is_embarked() {
                                return false;
                            }
                            if self.occupies_grid(u) {
                                domain != MoveDomain::Air
                                    && self.occupied_cells(u).distance_to(pos, self.map.tile_size)
                                        < radius
                            } else {
                                overlaps(u.pos, u.radius, u.move_domain)
                            }
                        })
                    } else {
                        let query_r = radius
                            .saturating_add(self.max_target_radius)
                            .saturating_add(Fixed::from_int(4));
                        let mut blocked = false;
                        self.spatial.for_each_in_radius_until(pos, query_r, |node| {
                            if let Some(u) = self.units.get(node.unit_id) {
                                if self.occupies_grid(u) {
                                    if domain != MoveDomain::Air
                                        && self
                                            .occupied_cells(u)
                                            .distance_to(pos, self.map.tile_size)
                                            < radius
                                    {
                                        blocked = true;
                                        return false;
                                    }
                                } else if overlaps(u.pos, u.radius, u.move_domain) {
                                    blocked = true;
                                    return false;
                                }
                            }
                            true
                        });
                        blocked
                    };
                    !blocked_by_live
                        && !spawns.iter().any(|spawn| {
                            !spawn.embark_into_factory
                                && self.registry.unit(spawn.unit_type).is_some_and(|p| {
                                    overlaps(spawn.spawn_pos, p.radius, p.move_domain)
                                })
                        })
                };
                let Some(pos) = self
                    .find_passable_pos_where(raw_pos, factory, domain, over_cliff, radius, clear)
                else {
                    continue;
                };
                (pos, None, None)
            };
            let spawn_deployed = self
                .profile_for(factory_type)
                .produces_deployed
                .contains(&unit_type);
            let speed = self.producer_factory_speed(factory_type);
            if let Some(u) = self.units.get_dense_mut(idx)
                && !u.production_queue.is_empty()
            {
                u.rally_target = valid_target;
                if rules.exit.is_some() {
                    u.alternate_exit = !alternate;
                }
                let _ = u.production_queue.remove(0);
                if matches!(
                    u.work_queue.first().map(|w| w.kind),
                    Some(crate::actions::ActionWorkKind::ProduceUnit { .. })
                ) {
                    let _ = u.work_queue.remove(0);
                    crate::actions::sync_unit_work_mirrors(u, speed);
                }
                let slot = &mut player_counts[usize::from(owner.0)];
                *slot = slot.saturating_add(1);
                spawns.push(FactorySpawn {
                    factory_id,
                    team,
                    owner,
                    unit_type,
                    spawn_pos,
                    exit_pos,
                    launch_heading,
                    embark_into_factory: false,
                    spawn_deployed,
                    rally: rally.map(|(pos, mode)| {
                        (
                            self.map
                                .clamp_world_pos(pos + Vec2Fx::new(lane, Fixed::ZERO)),
                            mode,
                        )
                    }),
                    rally_target: valid_target,
                });
            }
        }

        for (unit_id, target_type) in completed_upgrades {
            self.complete_structure_upgrade_or_revert(unit_id, target_type, events);
        }

        for FactorySpawn {
            factory_id,
            team,
            owner,
            unit_type,
            spawn_pos,
            exit_pos,
            launch_heading,
            embark_into_factory,
            spawn_deployed,
            rally,
            rally_target,
        } in spawns
        {
            if let Some(new_id) =
                self.spawn_unit_internal_owned(team, owner, unit_type, spawn_pos, false, events)
            {
                if self.profile_for(unit_type).dive_model == crate::specs::DiveModel::Nautilus
                    && self
                        .units
                        .get(factory_id)
                        .is_some_and(|factory| factory.move_domain == MoveDomain::Naval)
                    && let Some(child) = self.units.get_mut(new_id)
                {
                    crate::movement::launch_diving_form(child);
                }
                if let Some(heading) = launch_heading
                    && let Some(u) = self.units.get_mut(new_id)
                {
                    u.heading = heading;
                    let prof = self
                        .unit_profiles
                        .get(unit_type.0)
                        .unwrap_or(&self.default_unit_profile);
                    u.update_turret_world_transforms(prof);
                }
                if embark_into_factory {
                    if let Some(p) = self.units.get_mut(new_id) {
                        p.transported_by = Some(factory_id);
                        p.pos = spawn_pos;
                        p.prev_pos = spawn_pos;
                        p.anchor_pos = spawn_pos;
                    }
                    if let Some(f) = self.units.get_mut(factory_id) {
                        f.passengers.push(new_id);
                    }
                } else if spawn_deployed {
                    self.apply_initial_deployed_state(new_id);
                } else if (self.profile_for(unit_type).requires_liftoff_before_move
                    || self.profile_for(unit_type).starts_landed_over_land)
                    && let Some(u) = self.units.get_mut(new_id)
                {
                    // Air lift-off: newly produced rotary/fighter craft start on the pad
                    // (`altitude = 0`) and climb to lift-off height before moving horizontally.
                    u.altitude = Fixed::ZERO;
                }
                events.production_completed.push(ProductionCompletedEvent {
                    producer: factory_id,
                    builder: Some(factory_id),
                    pos: self.units.get(new_id).map_or(spawn_pos, |u| u.pos),
                    unit: new_id,
                    unit_type,
                    team,
                    is_upgrade: false,
                });
                if !embark_into_factory && !spawn_deployed {
                    if let Some(exit_dest) = exit_pos {
                        self.assign_unit_order(
                            new_id,
                            UnitOrder::Move {
                                order_id: None,
                                waypoints: crate::unit::WaypointQueue::single(exit_dest),
                                waypoint_idx: 0,
                                formation_offset: Vec2Fx::ZERO,
                                leader: None,
                                policy: RoutePolicy::Direct,
                            },
                            None,
                            false,
                        );
                    }
                    if let Some(target_id) = rally_target {
                        self.apply_entity_rally_order(new_id, team, target_id, exit_pos.is_some());
                    } else if let Some((dest, mode)) = rally {
                        self.apply_rally_order(new_id, dest, mode, exit_pos.is_some());
                    }
                    if launch_heading.is_some() {
                        self.start_factory_exit(new_id, factory_id, exit_pos.is_some());
                    }
                }
            }
        }
    }

    fn mobile_launch(
        &self,
        producer: &UnitState,
        exit: crate::work::Exit,
        domain: MoveDomain,
        over_cliff: bool,
    ) -> Option<(Vec2Fx, Vec2Fx, AngleFx)> {
        let heading = producer
            .heading
            .wrapping_add(crate::pixel::heading_bin(exit.direction.unwrap_or(180.0)).to_raw());
        let axis = Vec2Fx::from_angle(heading);
        let side = if producer.alternate_exit { -7.0 } else { 7.0 };
        let origin = producer.pos
            + axis.scale(crate::pixel::tiles(exit.y))
            + axis.perp().scale(crate::pixel::tiles(exit.x))
            + Vec2Fx::from_angle(producer.heading)
                .perp()
                .scale(crate::pixel::tiles(side));
        let pos = [(0, 0), (10, 0), (-10, 0), (-20, 10), (-20, -10)]
            .into_iter()
            .map(|(x, y)| origin + Vec2Fx::new(Fixed::from_ratio(x, 20), Fixed::from_ratio(y, 20)))
            .find(|&pos| self.is_pos_passable_ext(pos, domain, over_cliff))?;
        let direction =
            Vec2Fx::from_angle(heading.wrapping_add(crate::pixel::heading_bin(side).to_raw()));
        Some((
            pos,
            self.map
                .clamp_world_pos(pos + direction.scale(crate::pixel::tiles(exit.distance))),
            heading,
        ))
    }

    /// Finds an active friendly under-construction site of `structure_type` already placed at `tile`
    /// so multiple builders dispatched via `BuildBlueprint` smoothly assist the same site.
    fn find_friendly_construction_site_at(
        &self,
        team: TeamId,
        structure_type: UnitTypeId,
        tile: TilePos,
    ) -> Option<UnitId> {
        self.units
            .dense_slice()
            .iter()
            .find(|u| {
                u.team == team
                    && u.under_construction
                    && !u.is_embarked()
                    && u.unit_type == structure_type
                    && if u.is_structure {
                        self.structure_anchor(u) == tile
                    } else {
                        self.map.world_to_tile(u.pos) == tile
                    }
            })
            .map(|u| u.id)
    }

    pub(crate) fn build_target_center(&self, target_type: UnitTypeId, tile: TilePos) -> Vec2Fx {
        if self.profile_for(target_type).is_structure {
            self.structure_position(target_type, tile)
        } else {
            tile.to_world_center(self.map.tile_size)
        }
    }

    /// Extra placement/construction reach for cross-shore naval structures (e.g., coastal
    /// Naval Factory built by land builders, or land/coastal structures built by naval builders).
    fn build_target_fog(&self, team: TeamId, target_type: UnitTypeId, tile: TilePos) -> FogState {
        if self.profile_for(target_type).is_structure {
            self.placement_fog(team, target_type, tile)
        } else if self.fog.is_reveal_all(team) {
            FogState::Visible
        } else {
            self.fog.tile_state(team, tile)
        }
    }

    fn can_place_build_target_static_rules(
        &self,
        player: PlayerId,
        team: TeamId,
        target_type: UnitTypeId,
        tile: TilePos,
        allow_force_nano: bool,
    ) -> Option<StructureFootprint> {
        let profile = self.profile_for(target_type);
        if profile.is_structure {
            return self.can_place_structure_static_rules_for_player(
                Some(player),
                team,
                target_type,
                tile,
            );
        }
        if !allow_force_nano {
            return None;
        }
        let proto = self.registry.unit(target_type)?;
        if profile.sandbox_only && !self.is_sandbox() {
            return None;
        }
        if profile.starter_unit_only && !self.can_produce_starter_units() {
            return None;
        }
        let unit_cap = self.config.unit_cap_per_team;
        if self.player_unit_and_queue_count(player) >= unit_cap {
            return None;
        }
        let tile_in_bounds = self.map.tile_at(tile).is_some();
        if !tile_in_bounds {
            return None;
        }
        if !self
            .pathing
            .is_terrain_passable_ext(tile, proto.move_domain, profile.over_cliff)
        {
            return None;
        }
        Some(StructureFootprint {
            min: tile,
            max: tile,
        })
    }

    /// Returns `true` if `worker` is mobile or can reach `tile` for `target_type` while immobile.
    /// Immobile builders bypass distance only above `800_000 px` of reach; otherwise strict squared
    /// distance `<= reach^2` is enforced against the snapped target center.
    #[must_use]
    pub fn immobile_builder_in_range(
        &self,
        worker: &UnitState,
        target_type: UnitTypeId,
        tile: TilePos,
    ) -> bool {
        if worker.move_speed > Fixed::ZERO {
            return true;
        }
        let reach_px = crate::pixel::pixels(self.construction_range(worker, target_type));
        if reach_px > 800_000.0_f32 {
            return true;
        }
        let center = self.build_target_center(target_type, tile);
        let dx = crate::pixel::pixels(center.x) - crate::pixel::pixels(worker.pos.x);
        let dy = crate::pixel::pixels(center.y) - crate::pixel::pixels(worker.pos.y);
        dx * dx + dy * dy <= reach_px * reach_px
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal placement obstruction check takes viewer fog, site, and builder exclusions"
    )]
    fn is_build_target_blocked(
        &self,
        team: TeamId,
        target_type: UnitTypeId,
        tile: TilePos,
        footprint: StructureFootprint,
        visible_only_for: Option<TeamId>,
        ignore_blueprint: Option<(UnitTypeId, TilePos)>,
        ignore_builders: &[UnitId],
    ) -> bool {
        if self.profile_for(target_type).is_structure {
            return self.is_structure_footprint_blocked(
                team,
                target_type,
                footprint,
                visible_only_for,
                ignore_blueprint,
                ignore_builders,
            );
        }
        let Some(proto) = self.registry.unit(target_type) else {
            return true;
        };
        let domain = proto.move_domain;
        let radius = proto.radius.max(Fixed::from_ratio(1, 4));
        let site_pos = tile.to_world_center(self.map.tile_size);
        let blocked_by_unit = self.units.dense_slice().iter().any(|u| {
            if u.is_embarked() {
                return false;
            }
            // SC-037: Exclude placing mobile builders / consumed builders from blocking their own
            // force-nano mobile unit placement site.
            if ignore_builders.contains(&u.id)
                && (self.unit_behavior(u.unit_type) == UnitBehavior::ConsumedBuilder
                    || !u.is_structure)
            {
                return false;
            }
            if let Some(viewer) = visible_only_for
                && u.team != viewer
                && self.unit_visibility(viewer, u.id) != UnitVisibility::Visible
            {
                return false;
            }
            if self.occupies_grid(u) {
                domain != MoveDomain::Air && footprint.overlaps(self.occupied_cells(u))
            } else {
                (domain == MoveDomain::Air) == (u.move_domain == MoveDomain::Air)
                    && u.pos.distance(site_pos) < radius.saturating_add(u.radius)
            }
        });
        if blocked_by_unit {
            return true;
        }
        self.has_friendly_queued_blueprint_overlap(
            team,
            footprint,
            domain,
            false,
            ignore_blueprint,
            ignore_builders,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal placement check accepts builder exclusions alongside blueprint ignore"
    )]
    fn can_place_build_target_at_ignoring_blueprint(
        &self,
        player: PlayerId,
        team: TeamId,
        target_type: UnitTypeId,
        tile: TilePos,
        ignore_blueprint: Option<(UnitTypeId, TilePos)>,
        ignore_builders: &[UnitId],
        allow_force_nano: bool,
    ) -> bool {
        let Some(footprint) = self.can_place_build_target_static_rules(
            player,
            team,
            target_type,
            tile,
            allow_force_nano,
        ) else {
            return false;
        };
        !self.is_build_target_blocked(
            team,
            target_type,
            tile,
            footprint,
            None,
            ignore_blueprint,
            ignore_builders,
        )
    }

    /// Test a selected builder and tile with the same visibility and
    /// ownership rules used to dispatch a construction order.
    #[must_use]
    pub fn can_place_build_target(
        &self,
        builder: UnitId,
        target: UnitTypeId,
        tile: TilePos,
    ) -> bool {
        self.can_place_build_target_ignoring_builders(builder, target, tile, &[])
    }

    /// Same as [`Self::can_place_build_target`], excluding queued blueprints owned by
    /// `ignore_builders` (for unshifted replacement by the same worker) and checking immobile reach.
    #[must_use]
    pub fn can_place_build_target_ignoring_builders(
        &self,
        builder: UnitId,
        target: UnitTypeId,
        tile: TilePos,
        ignore_builders: &[UnitId],
    ) -> bool {
        let Some(worker) = self.units.get(builder) else {
            return false;
        };
        if worker.under_construction
            || worker.is_embarked()
            || self.build_action(worker.unit_type, target) != Some(crate::work::BuildAction::Place)
            || !self.immobile_builder_in_range(worker, target, tile)
            || (!self.fog.is_reveal_all(worker.team)
                && self.build_target_fog(worker.team, target, tile) == FogState::Unexplored)
        {
            return false;
        }
        let Some(area) =
            self.can_place_build_target_static_rules(worker.owner, worker.team, target, tile, true)
        else {
            return false;
        };
        let mut excluded = Vec::with_capacity(ignore_builders.len() + 1);
        excluded.extend_from_slice(ignore_builders);
        if !excluded.contains(&builder) {
            excluded.push(builder);
        }
        !self.is_build_target_blocked(
            worker.team,
            target,
            tile,
            area,
            Some(worker.team),
            None,
            &excluded,
        )
    }

    /// Shared structure placement header validation (structure flag, non-deposit, sandbox,
    /// nuke allowance, and HQ uniqueness scoped to `player` when provided; `SC-036`, `SC-040`).
    pub(crate) fn can_place_structure_header_rules(
        &self,
        player: Option<PlayerId>,
        team: TeamId,
        structure_type: UnitTypeId,
    ) -> Option<(MoveDomain, bool)> {
        let proto = self.registry.unit(structure_type)?;
        let profile = self.profile_for(structure_type);
        if !profile.is_structure || matches!(Self::behavior(proto), UnitBehavior::Deposit { .. }) {
            return None;
        }
        if profile.sandbox_only && !self.is_sandbox() {
            return None;
        }
        if (profile.nuke_spec.is_some() || profile.anti_nuke_spec.is_some())
            && !(self.nukes_allowed() && self.config.nukes_enabled)
        {
            return None;
        }
        // SC-040: Scope CommandCenter uniqueness to `player` (owner) when known so allied
        // teammates in 2v2/co-op can rebuild their own lost HQ; fall back to `team` for
        // team-only preview calls.
        if profile.role == UnitRole::CommandCenter && !self.is_sandbox() {
            let has_cc = self.units.dense_slice().iter().any(|u| {
                let matches_owner = if let Some(owner) = player {
                    u.owner == owner
                } else {
                    u.team == team
                };
                matches_owner
                    && !u.is_embarked()
                    && self.profile_for(u.unit_type).role == UnitRole::CommandCenter
            });
            if has_cc {
                return None;
            }
        }
        Some((proto.move_domain, profile.requires_resource_node))
    }

    /// Shared per-cell terrain and extra-move-cost validation (`SC-036`).
    #[must_use]
    pub(crate) fn can_place_structure_cell_terrain(
        &self,
        cell: TilePos,
        domain: MoveDomain,
        requires_resource_node: bool,
    ) -> bool {
        let Some(terrain) = self.map.tile_at(cell) else {
            return false;
        };
        if !can_place_structure_terrain(terrain, domain, requires_resource_node) {
            return false;
        }
        if !requires_resource_node
            && domain != MoveDomain::Air
            && (self.map.extra_move_cost_at(cell) < 0
                || self
                    .map
                    .tile_index(cell)
                    .and_then(|idx| self.map.block_buildings.get(idx).copied())
                    .unwrap_or(false))
        {
            return false;
        }
        true
    }

    /// Evaluates static map, terrain, tech, and HQ-uniqueness rules for placing `structure_type` at `tile`.
    fn can_place_structure_static_rules(
        &self,
        team: TeamId,
        structure_type: UnitTypeId,
        tile: TilePos,
    ) -> Option<StructureFootprint> {
        self.can_place_structure_static_rules_for_player(None, team, structure_type, tile)
    }

    fn can_place_structure_static_rules_for_player(
        &self,
        player: Option<PlayerId>,
        team: TeamId,
        structure_type: UnitTypeId,
        tile: TilePos,
    ) -> Option<StructureFootprint> {
        let (domain, requires_resource_node) =
            self.can_place_structure_header_rules(player, team, structure_type)?;
        let footprint = self.construction_footprint(structure_type, tile);
        let tile_allowed =
            |t: TilePos| self.can_place_structure_cell_terrain(t, domain, requires_resource_node);
        let valid = if requires_resource_node {
            tile_allowed(tile)
        } else {
            footprint.tiles().all(tile_allowed)
        };
        valid.then_some(footprint)
    }

    /// Returns `true` if any friendly builder on `team` holds an active or queued
    /// [`UnitOrder::BuildBlueprint`] whose blocking footprint overlaps `candidate`
    /// (matching placed-structure blocking rules for Extractors, Naval, and Hover; `SC-043`).
    fn has_friendly_queued_blueprint_overlap(
        &self,
        team: TeamId,
        candidate: StructureFootprint,
        domain: MoveDomain,
        requires_resource_node: bool,
        ignore_site: Option<(UnitTypeId, TilePos)>,
        ignore_builders: &[UnitId],
    ) -> bool {
        let check_order = |order: &UnitOrder| -> bool {
            if let UnitOrder::BuildBlueprint {
                structure_type: bp_type,
                tile: bp_tile,
                ..
            } = *order
            {
                if ignore_site == Some((bp_type, bp_tile)) {
                    return false;
                }
                let bp_area = if self.profile_for(bp_type).is_structure {
                    let layout = self.structure_layout(bp_type);
                    if requires_resource_node {
                        layout.occupied(bp_tile)
                    } else {
                        layout.blocking(bp_tile, domain)
                    }
                } else {
                    self.construction_footprint(bp_type, bp_tile)
                };
                return candidate.overlaps(bp_area);
            }
            false
        };
        self.units.dense_slice().iter().any(|u| {
            u.team == team
                && !u.is_embarked()
                && !ignore_builders.contains(&u.id)
                && (check_order(&u.order) || u.order_queue.iter().any(check_order))
        })
    }

    /// Placement previews ignore enemy structures hidden from the viewer.
    fn is_structure_footprint_blocked(
        &self,
        team: TeamId,
        structure_type: UnitTypeId,
        footprint: StructureFootprint,
        visible_only_for: Option<TeamId>,
        ignore_blueprint: Option<(UnitTypeId, TilePos)>,
        ignore_builders: &[UnitId],
    ) -> bool {
        let domain = self
            .registry
            .unit(structure_type)
            .map_or(MoveDomain::Land, |p| p.move_domain);
        let requires_resource_node = self.profile_for(structure_type).requires_resource_node;
        let blocked_by_unit = self.units.dense_slice().iter().any(|u| {
            if !self.occupies_grid(u) {
                return false;
            }
            if let Some(viewer) = visible_only_for
                && u.team != viewer
                && self.unit_visibility(viewer, u.id) != UnitVisibility::Visible
            {
                return false;
            }
            let layout = self.structure_layout(u.unit_type);
            let anchor = u
                .resource_tile
                .unwrap_or_else(|| layout.anchor_at(u.pos, self.map.tile_size));
            // Resource extractors check only
            // existing structures' solid `occupied` cells, never exit padding.
            let existing_area = if requires_resource_node {
                layout.occupied(anchor)
            } else {
                layout.blocking(anchor, domain)
            };
            footprint.overlaps(existing_area)
        });
        if blocked_by_unit {
            return true;
        }
        self.has_friendly_queued_blueprint_overlap(
            team,
            footprint,
            domain,
            requires_resource_node,
            ignore_blueprint,
            ignore_builders,
        )
    }

    fn can_place_structure_at_ignoring_blueprint(
        &self,
        team: TeamId,
        structure_type: UnitTypeId,
        tile: TilePos,
        ignore_blueprint: Option<(UnitTypeId, TilePos)>,
    ) -> bool {
        let Some(footprint) = self.can_place_structure_static_rules(team, structure_type, tile)
        else {
            return false;
        };
        !self.is_structure_footprint_blocked(
            team,
            structure_type,
            footprint,
            None,
            ignore_blueprint,
            &[],
        )
    }

    /// Returns `true` if `team` can physically place `structure_type` at `tile` (authoritative
    /// world check used when actually instantiating a construction site).
    #[must_use]
    pub fn can_place_structure_at(
        &self,
        team: TeamId,
        structure_type: UnitTypeId,
        tile: TilePos,
    ) -> bool {
        self.can_place_structure_at_ignoring_blueprint(team, structure_type, tile, None)
    }

    /// Fog-fair structure placement check for `team` (used identically by `SimWorld` command
    /// dispatch, client ghost previews, and headless MCP tools with zero fog-probing leaks).
    ///
    /// - Returns `false` on [`FogState::Unexplored`] tiles when fog is active.
    /// - On [`FogState::Explored`] tiles, validates static terrain/map/tech rules and friendly or
    ///   currently [`UnitVisibility::Visible`] structures only — never rejecting based on fogged
    ///   enemy structures.
    /// - On [`FogState::Visible`] tiles (or when fog is disabled/revealed), checks all visible
    ///   blocking structures cleanly.
    #[must_use]
    pub fn can_place_structure_for_team(
        &self,
        team: TeamId,
        structure_type: UnitTypeId,
        tile: TilePos,
    ) -> bool {
        self.can_place_structure_for_team_ignoring_builders(team, structure_type, tile, &[])
    }

    /// Same as [`Self::can_place_structure_for_team`], excluding queued blueprints owned by
    /// `ignore_builders` (for unshifted replacement by the same worker).
    #[must_use]
    pub fn can_place_structure_for_team_ignoring_builders(
        &self,
        team: TeamId,
        structure_type: UnitTypeId,
        tile: TilePos,
        ignore_builders: &[UnitId],
    ) -> bool {
        if self.placement_fog(team, structure_type, tile) == FogState::Unexplored {
            return false;
        }
        let Some(footprint) = self.can_place_structure_static_rules(team, structure_type, tile)
        else {
            return false;
        };
        !self.is_structure_footprint_blocked(
            team,
            structure_type,
            footprint,
            Some(team),
            None,
            ignore_builders,
        )
    }

    /// Fog-fair structure placement check for `player` on `team`, honoring per-player HQ
    /// uniqueness in 2v2 / co-op matches (`P2SC-060` / `H1-15`).
    #[must_use]
    pub fn can_place_structure_for_player(
        &self,
        player: PlayerId,
        team: TeamId,
        structure_type: UnitTypeId,
        tile: TilePos,
        ignore_builders: &[UnitId],
    ) -> bool {
        if self.placement_fog(team, structure_type, tile) == FogState::Unexplored {
            return false;
        }
        let Some(footprint) = self.can_place_structure_static_rules_for_player(
            Some(player),
            team,
            structure_type,
            tile,
        ) else {
            return false;
        };
        !self.is_structure_footprint_blocked(
            team,
            structure_type,
            footprint,
            Some(team),
            None,
            ignore_builders,
        )
    }

    /// Deducts `cumulative_cost` from `player`, auto-clears overlapping wrecks (for structures),
    /// and places an under-construction structure or nano-built mobile unit site.
    fn place_structure_site(
        &mut self,
        player: PlayerId,
        team: TeamId,
        structure_type: UnitTypeId,
        tile: TilePos,
        events: &mut TickEvents,
    ) -> Option<UnitId> {
        let (is_structure, direct_cost, requires_resource_node) = {
            let p = self.profile_for(structure_type);
            (
                p.is_structure,
                p.cumulative_cost.max(0),
                p.requires_resource_node,
            )
        };
        if !is_structure {
            let unit_cap = self.config.unit_cap_per_team;
            if self.player_unit_and_queue_count(player) >= unit_cap {
                return None;
            }
        }
        if !self.try_spend_player_credits(player, direct_cost) {
            return None;
        }
        let pos = if is_structure {
            self.structure_position(structure_type, tile)
        } else {
            tile.to_world_center(self.map.tile_size)
        };
        let Some(site_id) =
            self.spawn_unit_internal_owned(team, player, structure_type, pos, true, events)
        else {
            self.add_player_credits(player, direct_cost);
            return None;
        };
        if is_structure {
            // SC-019: Once accepted, clear wrecks and fell overlapping standing destructible trees
            // across `construction_footprint` expanded by the 10 px (`0.5` tile) perimeter margin.
            let clear_area = self.construction_footprint(structure_type, tile);
            let tile_size = self.map.tile_size;
            let margin = crate::pixel::tiles(10.0_f32);
            let to_fx = |v: i32| Fixed::from_int(i16::try_from(v).unwrap_or(i16::MAX));
            let min_x = to_fx(clear_area.min.x)
                .saturating_mul(tile_size)
                .saturating_sub(margin);
            let min_y = to_fx(clear_area.min.y)
                .saturating_mul(tile_size)
                .saturating_sub(margin);
            let max_x = to_fx(clear_area.max.x.saturating_add(1))
                .saturating_mul(tile_size)
                .saturating_add(margin);
            let max_y = to_fx(clear_area.max.y.saturating_add(1))
                .saturating_mul(tile_size)
                .saturating_add(margin);
            let in_rect = |p: Vec2Fx| p.x >= min_x && p.x <= max_x && p.y >= min_y && p.y <= max_y;
            let overlapping_wrecks: Vec<_> = self
                .wrecks
                .dense_slice()
                .iter()
                .filter(|w| in_rect(w.pos))
                .map(|w| w.id)
                .collect();
            for wid in overlapping_wrecks {
                let _ = self.wrecks.remove(wid);
            }
            self.fell_trees_in_rect(clear_area, min_x, min_y, max_x, max_y);
        }
        if let Some(site) = self.units.get_mut(site_id) {
            site.paid_cost = direct_cost;
            if requires_resource_node {
                site.resource_tile = Some(tile);
            }
        }
        Some(site_id)
    }

    /// Handles `BuildStructure`: validates fog, builder eligibility, static terrain/tech rules,
    /// and visible clearance, then dispatches `BuildBlueprint` so the acting builder's own owner
    /// pays credits, checks unit cap, and owns the site once in center range (with 0 progress on
    /// the placement tick).
    #[expect(
        clippy::too_many_arguments,
        reason = "structure placement command validates player authorization, builders, queue capacity, and blueprints"
    )]
    pub(crate) fn handle_build_structure(
        &mut self,
        _player: PlayerId,
        team: TeamId,
        builders: &[UnitId],
        structure_type: UnitTypeId,
        tile: TilePos,
        queued: bool,
        _events: &mut TickEvents,
    ) {
        let is_force_nano_mobile = !self.profile_for(structure_type).is_structure;
        let tile_fog = self.build_target_fog(team, structure_type, tile);
        if !self.fog.is_reveal_all(team) && tile_fog == FogState::Unexplored {
            return;
        }

        // Verify at least one valid mobile builder with queue capacity (rejecting stationary
        // structures like RepairBay and enforcing tech-tree `can_build` / `can_force_nano_build`).
        let valid_builders: Vec<UnitId> = builders
            .iter()
            .copied()
            .filter(|&bid| {
                self.units.get(bid).is_some_and(|b| {
                    if b.team != team || b.under_construction || b.is_embarked() || b.is_structure {
                        return false;
                    }
                    if queued
                        && !matches!(b.order, UnitOrder::Idle)
                        && b.order_queue.len() >= MAX_ORDER_QUEUE
                    {
                        return false;
                    }
                    if !self.immobile_builder_in_range(b, structure_type, tile) {
                        return false;
                    }
                    self.build_action(b.unit_type, structure_type)
                        == Some(crate::work::BuildAction::Place)
                })
            })
            .collect();

        if valid_builders.is_empty() {
            return;
        }

        // Check static terrain/tech/unit-cap rules against acting builder ownership (never the
        // command issuer) plus friendly or currently-visible structures ONLY — never reject due to
        // a fogged enemy structure on `Explored` tiles.
        let Some(footprint) = valid_builders.iter().find_map(|&bid| {
            let owner = self.units.get(bid)?.owner;
            self.can_place_build_target_static_rules(
                owner,
                team,
                structure_type,
                tile,
                is_force_nano_mobile,
            )
        }) else {
            return;
        };
        let ignore_builders: &[UnitId] = if queued { &[] } else { &valid_builders };
        if self.is_build_target_blocked(
            team,
            structure_type,
            tile,
            footprint,
            Some(team),
            None,
            ignore_builders,
        ) {
            return;
        }

        // Dispatch `BuildBlueprint` to every valid builder. On the same tick (when idle and within
        // center-based `build_range`) or upon arrival, `tick_builder_actions` places the site
        // funded and owned by the acting builder's owner with `build_progress = 0` on placement tick.
        for bid in valid_builders {
            self.assign_unit_order(
                bid,
                UnitOrder::BuildBlueprint {
                    structure_type,
                    tile,
                    wait_ticks: 0,
                },
                None,
                queued,
            );
        }
    }

    /// Handles `QueueProduction` on a completed factory or command center.
    pub(crate) fn handle_queue_production(
        &mut self,
        team: TeamId,
        factory_id: UnitId,
        unit_type: UnitTypeId,
        count: u16,
    ) {
        let Some((factory_type, factory_team, factory_owner, admitted)) = self
            .units
            .get(factory_id)
            .map(|u| (u.unit_type, u.team, u.owner, self.can_admit_queued_work(u)))
        else {
            return;
        };
        if factory_team != team || !admitted || count == 0 {
            return;
        }
        // An explicit production command may still queue a dual-capability
        // entry. Default controls should resolve the action before dispatch.
        if !self.can_queue_product(factory_type, unit_type) {
            return;
        }
        let Some(prod_proto) = self.registry.unit(unit_type).cloned() else {
            return;
        };
        let prod_profile = self.profile_for(unit_type);
        if prod_profile.is_structure {
            return;
        }
        if prod_profile.sandbox_only && !self.is_sandbox() {
            return;
        }
        if prod_profile.starter_unit_only && !self.can_produce_starter_units() {
            return;
        }

        let current_len = self
            .units
            .get(factory_id)
            .map_or(MAX_PRODUCTION_QUEUE, |f| f.production_queue.len());
        let mut to_queue = usize::from(count).min(MAX_PRODUCTION_QUEUE.saturating_sub(current_len));

        // Per-player unit-cap queue accounting: count the producer owner's
        // live mobile units (including embarked passengers) PLUS queued non-upgrade items.
        let unit_cap = self.config.unit_cap_per_team;
        let used = self.player_unit_and_queue_count(factory_owner);
        let cap_room = usize::try_from(unit_cap.saturating_sub(used)).unwrap_or(0);
        to_queue = to_queue.min(cap_room);

        let exact_ticks = prod_profile.production_time_ticks_override;
        let has_work_rate = self
            .work_rules(unit_type)
            .build_rate
            .is_some_and(crate::work::valid_rate);
        let prod_ticks = exact_ticks.unwrap_or(prod_proto.build_time_ticks).max(1);
        for _ in 0..to_queue {
            if !self.try_spend_player_credits(factory_owner, prod_proto.cost_credits) {
                break;
            }
            if let Some(factory) = self.units.get_mut(factory_id) {
                factory.production_queue.push(ProductionItem {
                    unit_type,
                    paid_credits: prod_proto.cost_credits,
                    progress_ticks: 0,
                    total_ticks: prod_ticks,
                    is_upgrade: false,
                    progress_bits: (exact_ticks.is_none() || has_work_rate).then_some(0),
                });
            }
            #[expect(
                clippy::cast_precision_loss,
                reason = "nominal build durations fit within binary32 mantissa"
            )]
            let rate = self
                .work_rules(unit_type)
                .build_rate
                .filter(|&r| crate::work::valid_rate(r))
                .unwrap_or_else(|| 1.0_f32 / (prod_ticks.max(1) as f32));
            self.enqueue_work_item(
                factory_id,
                crate::actions::ActionWorkItem::new(
                    0,
                    crate::actions::ActionWorkKind::ProduceUnit {
                        unit_type,
                        is_upgrade: false,
                    },
                    prod_proto.cost_credits,
                    factory_owner,
                    rate,
                    false,
                    true,
                    false,
                ),
            );
        }
    }

    /// Returns `true` if `unit_type` can only reclaim structures (not friendly mobile units).
    #[must_use]
    pub fn work_rules_structures_only(&self, unit_type: UnitTypeId) -> bool {
        self.work_rules(unit_type).structures_only
    }

    /// Handles `CancelWorkAction`: cancels the last queued cancelable item matching `action`
    /// with 100% upfront credit refund to the producer's owner.
    pub(crate) fn handle_cancel_work_action(
        &mut self,
        team: TeamId,
        factory_id: UnitId,
        action: rw_types::CancelWorkTarget,
    ) {
        let revert_target = self.units.get(factory_id).and_then(|u| {
            self.profile_for(u.unit_type)
                .revert_to
                .map(|(base, _)| base)
        });
        let _ = self.cancel_newest_work_item(team, factory_id, |kind| {
            crate::actions::cancel_work_matches_for(action, kind, revert_target)
        });
    }

    /// Handles `CancelProduction` with 100% upfront credit refund to the producer's owner.
    pub(crate) fn handle_cancel_production(
        &mut self,
        team: TeamId,
        factory_id: UnitId,
        slot_index: u16,
    ) {
        let idx = usize::from(slot_index);
        if self
            .units
            .get(factory_id)
            .is_some_and(|u| !u.work_queue.is_empty())
        {
            let _ = self.cancel_work_item_by_slot(team, factory_id, idx);
            return;
        }
        let (owner, refund) = {
            let Some(factory) = self.units.get_mut(factory_id) else {
                return;
            };
            if factory.team == team && idx == 0 && factory.bee_explode_ticks > 0 {
                factory.bee_explode_ticks = 0;
                return;
            }
            if factory.team != team
                || factory.is_embarked()
                || idx >= factory.production_queue.len()
            {
                return;
            }
            let removed = factory.production_queue.remove(idx);
            if idx == 0 {
                factory.production_progress_rem = 0;
            }
            if removed.is_upgrade {
                factory.upgrade = None;
            }
            (factory.owner, removed.paid_credits)
        };
        if refund > 0 {
            self.add_player_credits(owner, refund);
        }
    }

    /// Handles `UpgradeStructure` (e.g. Extractor T1 -> T2, Factory T1 -> T2).
    /// Appends the upgrade behind any existing items in the structure's production queue so
    /// in-progress unit production is never interrupted.
    pub(crate) fn handle_upgrade_structure(
        &mut self,
        team: TeamId,
        structure_id: UnitId,
        target_type: UnitTypeId,
    ) {
        let Some((cur_type, cur_team, cur_owner, admitted, already_upgrading, q_len)) =
            self.units.get(structure_id).map(|u| {
                (
                    u.unit_type,
                    u.team,
                    u.owner,
                    self.can_admit_queued_work(u),
                    u.upgrade.is_some() || u.production_queue.iter().any(|item| item.is_upgrade),
                    u.production_queue.len(),
                )
            })
        else {
            return;
        };
        if cur_team != team || !admitted || already_upgrading || q_len >= MAX_PRODUCTION_QUEUE {
            return;
        }
        let cur_profile = self.profile_for(cur_type);
        if !cur_profile.upgrade_to.contains(&target_type) {
            return;
        }
        let Some(target_proto) = self.registry.unit(target_type).cloned() else {
            return;
        };
        if self.profile_for(target_type).tech_level > self.max_tech_level() {
            return;
        }
        if !self.try_spend_player_credits(cur_owner, target_proto.cost_credits) {
            return;
        }
        let duration = upgrade_rate(&target_proto).map(upgrade_ticks);
        let total_ticks = duration.unwrap_or(target_proto.build_time_ticks.max(1));
        if let Some(u) = self.units.get_mut(structure_id) {
            u.production_queue.push(ProductionItem {
                unit_type: target_type,
                paid_credits: target_proto.cost_credits,
                progress_ticks: 0,
                total_ticks,
                is_upgrade: true,
                progress_bits: duration.map(|_| 0),
            });
            u.upgrade = Some(UpgradeState {
                target_type,
                paid_credits: target_proto.cost_credits,
                progress_ticks: 0,
                total_ticks,
            });
        }
        #[expect(
            clippy::cast_precision_loss,
            reason = "nominal upgrade durations fit within binary32 mantissa"
        )]
        let rate =
            upgrade_rate(&target_proto).unwrap_or_else(|| 1.0_f32 / (total_ticks.max(1) as f32));
        self.enqueue_work_item(
            structure_id,
            crate::actions::ActionWorkItem::new(
                0,
                crate::actions::ActionWorkKind::ProduceUnit {
                    unit_type: target_type,
                    is_upgrade: true,
                },
                target_proto.cost_credits,
                cur_owner,
                rate,
                false,
                true,
                self.work_rules(target_type).upgrade_cannot_move,
            ),
        );
    }

    /// Places a newly produced unit immediately into its canonical deployed state
    /// (e.g. `mech_engineer` producing `mobile_turret` -> RW `mechBunkerDeployed`:
    /// `is_deployed = true`, `is_structure = true` when deployed form has a footprint,
    /// `max_shield = 500`, `shield = 0` matching `startShieldAtZero: true`,
    /// `move_speed = 0`, preserving `base_move_speed` so it can undeploy cleanly later; `P3SC-004`).
    pub(crate) fn apply_initial_deployed_state(&mut self, unit_id: UnitId) {
        let Some(unit_type) = self.units.get(unit_id).map(|u| u.unit_type) else {
            return;
        };
        let (can_deploy, deployed_radius, deployed_max_shield) = {
            let p = self.profile_for(unit_type);
            (p.can_deploy, p.deployed_radius, p.deployed_max_shield)
        };
        if !can_deploy {
            return;
        }
        let deployed_is_building = self
            .registry
            .unit(unit_type)
            .is_some_and(|pr| pr.traits.footprint_tiles.is_some());
        let mut structure_changed = false;
        if let Some(u) = self.units.get_mut(unit_id) {
            let prev_structure = u.is_structure;
            u.is_deployed = true;
            if deployed_is_building {
                u.is_structure = true;
            }
            structure_changed = u.is_structure != prev_structure;
            self.building_obstacles_dirty = true;
            self.spatial_combat_clean = false;
            u.deploy_target_state = true;
            u.deploy_transition_ticks = 0;
            u.move_speed = Fixed::ZERO;
            u.vel = Vec2Fx::ZERO;
            u.clear_orders();
            if let Some(deployed_r) = deployed_radius {
                u.radius = deployed_r;
            }
            if deployed_max_shield > 0 && u.max_shield < deployed_max_shield {
                u.max_shield = deployed_max_shield;
                u.set_shield(0);
            }
        }
        if structure_changed {
            self.sync_pathing_building_obstacles();
        }
    }

    /// Returns `true` if `target_type` is the canonical revert target for `cur_type`.
    #[inline]
    pub(crate) fn is_revert_target(&self, cur_type: UnitTypeId, target_type: UnitTypeId) -> bool {
        self.profile_for(cur_type)
            .revert_to
            .is_some_and(|(base_type, _)| base_type == target_type)
    }

    /// Completes a structure revert (proportional HP scaling and flat/pct refund).
    pub(crate) fn complete_structure_revert(
        &mut self,
        structure_id: UnitId,
        base_type: UnitTypeId,
    ) -> Option<TeamId> {
        let (cur_type, owner) = self
            .units
            .get(structure_id)
            .map(|u| (u.unit_type, u.owner))?;
        let profile = self.profile_for(cur_type);
        let (expected_base, refund_pct) = profile.revert_to?;
        if expected_base != base_type {
            return None;
        }
        let refund = if let Some(flat) = profile.revert_flat_refund {
            flat.max(0)
        } else {
            let cur_cost = self.registry.unit(cur_type).map_or(0, |p| p.cost_credits);
            i32::try_from(i64::from(cur_cost).saturating_mul(i64::from(refund_pct)) / 100)
                .unwrap_or(0)
                .max(0)
        };
        let transformed_team =
            self.transform_unit_type_with_hp_mode(structure_id, base_type, true)?;
        if refund > 0 {
            self.add_player_credits(owner, refund);
        }
        Some(transformed_team)
    }

    /// Handles `RevertStructure` (e.g. Reinforced/Overclocked Extractor -> T3 with timed revert).
    pub(crate) fn handle_revert_structure(&mut self, team: TeamId, structure_id: UnitId) {
        self.handle_revert_structure_with_events(team, structure_id, None);
    }

    pub(crate) fn handle_revert_structure_with_events(
        &mut self,
        team: TeamId,
        structure_id: UnitId,
        events: Option<&mut TickEvents>,
    ) {
        let Some((cur_type, cur_team, under_construction, embarked, already_upgrading, q_len)) =
            self.units.get(structure_id).map(|u| {
                (
                    u.unit_type,
                    u.team,
                    u.under_construction,
                    u.is_embarked(),
                    u.upgrade.is_some() || u.production_queue.iter().any(|item| item.is_upgrade),
                    u.production_queue.len(),
                )
            })
        else {
            return;
        };
        if cur_team != team
            || under_construction
            || embarked
            || already_upgrading
            || q_len >= MAX_PRODUCTION_QUEUE
        {
            return;
        }
        let profile = self.profile_for(cur_type);
        let Some((base_type, _refund_pct)) = profile.revert_to else {
            return;
        };
        let rate = (profile.revert_ticks == 0)
            .then(|| self.work_rules(cur_type).downgrade())
            .flatten();
        let revert_ticks = rate.map_or(profile.revert_ticks, upgrade_ticks);
        if revert_ticks == 0 {
            // P2SC-039 / H1-07: Route instant revert through `complete_structure_upgrade_or_revert`
            // so `SC-044` queue revalidation and `ProductionCompletedEvent` always execute.
            let mut scratch_events = TickEvents::new(self.tick);
            let ev = events.unwrap_or(&mut scratch_events);
            self.complete_structure_upgrade_or_revert(structure_id, base_type, ev);
        } else {
            let owner = self
                .units
                .get(structure_id)
                .map_or(PlayerId(0), |u| u.owner);
            if let Some(u) = self.units.get_mut(structure_id) {
                u.production_queue.push(ProductionItem {
                    unit_type: base_type,
                    paid_credits: 0,
                    progress_ticks: 0,
                    total_ticks: revert_ticks,
                    is_upgrade: true,
                    progress_bits: rate.map(|_| 0),
                });
                u.upgrade = Some(UpgradeState {
                    target_type: base_type,
                    paid_credits: 0,
                    progress_ticks: 0,
                    total_ticks: revert_ticks,
                });
            }
            #[expect(
                clippy::cast_precision_loss,
                reason = "nominal revert durations fit within binary32 mantissa"
            )]
            let r = rate.unwrap_or_else(|| 1.0_f32 / (revert_ticks.max(1) as f32));
            self.enqueue_work_item(
                structure_id,
                crate::actions::ActionWorkItem::new(
                    0,
                    crate::actions::ActionWorkKind::ProduceUnit {
                        unit_type: base_type,
                        is_upgrade: true,
                    },
                    0,
                    owner,
                    r,
                    false,
                    true,
                    false,
                ),
            );
        }
    }

    /// Sums 100% of upfront credits tied up in queued production, upgrades, nukes, anti-nukes,
    /// and all attached modular slot work queues.
    pub(crate) fn queued_upfront_refund(&self, u: &UnitState) -> i32 {
        let child_refund: i32 = u
            .modular_slot_children
            .iter()
            .flat_map(|c| c.work_queue.iter())
            .map(|item| item.paid_credits)
            .fold(0_i32, i32::saturating_add);
        if !u.work_queue.is_empty() {
            let hull_refund = u
                .work_queue
                .iter()
                .map(|item| item.paid_credits)
                .fold(0_i32, i32::saturating_add);
            return hull_refund.saturating_add(child_refund);
        }
        let prod_refund: i32 = u
            .production_queue
            .iter()
            .map(|item| item.paid_credits)
            .fold(0_i32, i32::saturating_add);
        let has_queued_upgrade = u.production_queue.iter().any(|item| item.is_upgrade);
        let upg_refund = if has_queued_upgrade {
            0
        } else {
            u.upgrade.map_or(0, |upg| upg.paid_credits)
        };
        let profile = self.profile_for(u.unit_type);
        let nuke_refund = profile.nuke_spec.map_or(0, |spec| {
            i32::from(u.nuke_build_queue).saturating_mul(spec.missile_cost)
        });
        let anti_nuke_refund = if profile.max_module_slots > 0 {
            0
        } else {
            self.effective_anti_nuke_spec(u.unit_type, u.modular_has_anti_nuke)
                .map_or(0, |spec| {
                    i32::from(u.anti_nuke_build_queue).saturating_mul(spec.interceptor_cost)
                })
        };
        prod_refund
            .saturating_add(upg_refund)
            .saturating_add(nuke_refund)
            .saturating_add(anti_nuke_refund)
            .saturating_add(child_refund)
    }

    /// Collects per-payer refunds for every queued upfront work entry on `u`.
    pub(crate) fn collect_queued_work_refunds(&self, u: &UnitState) -> Vec<(PlayerId, i32)> {
        let mut out = Vec::new();
        if !u.work_queue.is_empty() {
            for item in &u.work_queue {
                if item.paid_credits > 0 {
                    out.push((item.payer, item.paid_credits));
                }
            }
            for child in &u.modular_slot_children {
                for item in &child.work_queue {
                    if item.paid_credits > 0 {
                        out.push((u.owner, item.paid_credits));
                    }
                }
            }
            return out;
        }
        let total = self.queued_upfront_refund(u);
        if total > 0 {
            out.push((u.owner, total));
        }
        out
    }

    /// Collects and clears all queued work entries on `id` without immediately crediting players,
    /// so callers can credit exactly once after confirming removal or team transfer.
    pub(crate) fn take_queued_work_refunds(&mut self, id: UnitId) -> Vec<(PlayerId, i32)> {
        let Some((refunds, cx)) = self.units.get(id).map(|u| {
            (
                self.collect_queued_work_refunds(u),
                self.producer_factory_speed(u.unit_type),
            )
        }) else {
            return Vec::new();
        };
        if let Some(u) = self.units.get_mut(id) {
            u.work_queue.clear();
            u.production_queue.clear();
            u.upgrade = None;
            u.nuke_build_queue = 0;
            u.nuke_build_progress = 0;
            u.anti_nuke_build_queue = 0;
            u.anti_nuke_build_progress = 0;
            u.production_progress_rem = 0;
            u.action_move_locked = false;
            u.blink_target = None;
            if u.modular_slot_children.is_allocated() {
                for (s_idx, child) in u.modular_slot_children.iter_mut().enumerate() {
                    child.work_queue.clear();
                    child.queued_blink = None;
                    if u.modular_slot_work.is_allocated()
                        && let Some(work) = u.modular_slot_work.get_mut(s_idx)
                    {
                        work.pending_action = None;
                        work.action_progress_ticks = 0;
                        work.action_total_ticks = 0;
                        work.action_paid_credits = 0;
                    }
                }
            }
            crate::actions::sync_unit_work_mirrors(u, cx);
        }
        refunds
    }

    /// Refunds and clears all queued work entries on `id` immediately.
    pub(crate) fn refund_and_clear_queued_work(&mut self, id: UnitId) {
        let refunds = self.take_queued_work_refunds(id);
        for (payer, amount) in refunds {
            if amount > 0 {
                self.add_player_credits(payer, amount);
            }
        }
    }

    /// Refunds any remaining unrefunded queued work entries on an already-removed unit snapshot.
    pub(crate) fn refund_removed_unit_queued_work(&mut self, u: &UnitState) {
        let refunds = self.collect_queued_work_refunds(u);
        for (payer, amount) in refunds {
            if amount > 0 {
                self.add_player_credits(payer, amount);
            }
        }
    }

    /// Immediate sale refund and whether recent combat denied the base amount.
    /// This port policy is independent of a worker's reclaim order timer.
    #[must_use]
    pub fn sale_quote(&self, u: &UnitState) -> (i32, bool) {
        let denied = !u.under_construction
            && u.hp.saturating_mul(2) < u.max_hp
            && u.last_damaged_tick
                .is_some_and(|hit| self.tick.0.saturating_sub(hit) < 100);
        let base = if denied {
            0
        } else if !u.under_construction {
            self.structure_sell_refund(u.unit_type)
        } else if u.paid_cost > 0 {
            u.paid_cost
        } else {
            self.profile_for(u.unit_type).cumulative_cost
        };
        let net = base.max(0);
        (net.saturating_add(self.queued_upfront_refund(u)), denied)
    }

    /// Sell a friendly structure and refund any prepaid queue entries.
    pub(crate) fn handle_sell_structure(&mut self, team: TeamId, structure_id: UnitId) {
        let Some(u) = self.units.get(structure_id) else {
            return;
        };
        if u.team == NEUTRAL_TEAM || u.team != team || !u.is_structure {
            return;
        }
        let owner = u.owner;
        let (total_refund, _) = self.sale_quote(u);
        let queued_total = self.queued_upfront_refund(u);
        let base_refund = total_refund.saturating_sub(queued_total);
        let queued_refunds = self.take_queued_work_refunds(structure_id);
        if self.remove_unit_without_wreck(structure_id) {
            if base_refund > 0 {
                self.add_player_credits(owner, base_refund);
            }
            for (payer, amount) in queued_refunds {
                if amount > 0 {
                    self.add_player_credits(payer, amount);
                }
            }
        }
    }

    /// Handles `CancelUpgrade`: clears in-progress or queued upgrade and refunds 100% of upfront credits (`SC-041`).
    pub(crate) fn handle_cancel_upgrade(&mut self, team: TeamId, structure_id: UnitId) {
        let has_work_upgrade = self.units.get(structure_id).is_some_and(|u| {
            u.team == team
                && !u.is_embarked()
                && u.work_queue.iter().any(|w| {
                    matches!(
                        w.kind,
                        crate::actions::ActionWorkKind::ProduceUnit {
                            is_upgrade: true,
                            ..
                        }
                    )
                })
        });
        if has_work_upgrade {
            let _ = self.cancel_newest_work_item(team, structure_id, |k| {
                matches!(
                    k,
                    crate::actions::ActionWorkKind::ProduceUnit {
                        is_upgrade: true,
                        ..
                    }
                )
            });
            return;
        }
        let factory_speed = self
            .units
            .get(structure_id)
            .map_or(1.0_f32, |u| self.producer_factory_speed(u.unit_type));
        let (owner, refund) = {
            let Some(u) = self.units.get_mut(structure_id) else {
                return;
            };
            if u.team != team || !u.is_structure || u.is_embarked() {
                return;
            }
            let queued_refund =
                if let Some(pos) = u.production_queue.iter().position(|item| item.is_upgrade) {
                    let removed_paid = u.production_queue.remove(pos).paid_credits;
                    if pos == 0 {
                        u.production_progress_rem = 0;
                    }
                    if let Some(wpos) = u.work_queue.iter().position(|w| {
                        matches!(
                            w.kind,
                            crate::actions::ActionWorkKind::ProduceUnit {
                                is_upgrade: true,
                                ..
                            }
                        )
                    }) {
                        let _ = u.work_queue.remove(wpos);
                    }
                    Some(removed_paid)
                } else {
                    None
                };
            let upg_refund = u.upgrade.take().map(|upg| upg.paid_credits);
            let Some(refund) = queued_refund.or(upg_refund) else {
                return;
            };
            crate::actions::sync_unit_work_mirrors(u, factory_speed);
            (u.owner, refund)
        };
        if refund > 0 {
            self.add_player_credits(owner, refund);
        }
    }

    /// Handles `CancelConstruction`: removes an incomplete structure and refunds 100% of upfront cost,
    /// or cancels an in-progress timed structure revert on a completed structure without destroying it.
    pub(crate) fn handle_cancel_construction(&mut self, team: TeamId, structure_id: UnitId) {
        let Some((
            unit_type,
            unit_team,
            unit_owner,
            is_structure,
            under_construction,
            paid_cost,
            upgrade_target,
        )) = self.units.get(structure_id).map(|u| {
            (
                u.unit_type,
                u.team,
                u.owner,
                u.is_structure,
                u.under_construction,
                u.paid_cost,
                u.upgrade.map(|upg| upg.target_type),
            )
        })
        else {
            return;
        };
        if unit_team != team {
            return;
        }
        if !under_construction {
            if !is_structure {
                return;
            }
            let factory_speed = self.producer_factory_speed(unit_type);
            if let Some(target_type) = upgrade_target
                && self.is_revert_target(unit_type, target_type)
                && let Some(u) = self.units.get_mut(structure_id)
            {
                let removed_prod_head = u
                    .production_queue
                    .first()
                    .is_some_and(|item| item.is_upgrade);
                let removed_work_head = u.work_queue.first().is_some_and(|w| {
                    matches!(
                        w.kind,
                        crate::actions::ActionWorkKind::ProduceUnit {
                            is_upgrade: true,
                            ..
                        }
                    )
                });
                u.upgrade = None;
                u.production_queue.retain(|item| !item.is_upgrade);
                // REG-05: Keep unified work_queue synchronized when cancelling a timed revert.
                u.work_queue.retain(|w| {
                    !matches!(
                        w.kind,
                        crate::actions::ActionWorkKind::ProduceUnit {
                            is_upgrade: true,
                            ..
                        }
                    )
                });
                // P3SC-015: Clear stale head fractional progress & re-evaluate movement lock.
                if removed_prod_head || removed_work_head {
                    u.production_progress_rem = 0;
                }
                u.action_move_locked = u.work_queue.first().is_some_and(|w| w.cannot_move);
                crate::actions::sync_unit_work_mirrors(u, factory_speed);
            }
            return;
        }
        let base_refund = if paid_cost > 0 {
            paid_cost
        } else {
            self.profile_for(unit_type).cumulative_cost
        };
        let refund = base_refund.max(0);
        let queued_refunds = self.take_queued_work_refunds(structure_id);
        if self.remove_unit_without_wreck(structure_id) {
            if refund > 0 {
                self.add_player_credits(unit_owner, refund);
            }
            for (payer, amount) in queued_refunds {
                if amount > 0 {
                    self.add_player_credits(payer, amount);
                }
            }
        }
    }

    /// Handles `QueueNukeMissile`.
    pub(crate) fn handle_queue_nuke_missile(&mut self, team: TeamId, silo_id: UnitId, count: u16) {
        if !(self.nukes_allowed() && self.config.nukes_enabled) {
            return;
        }
        let Some((unit_type, unit_team, unit_owner, admitted)) = self
            .units
            .get(silo_id)
            .map(|u| (u.unit_type, u.team, u.owner, self.can_admit_queued_work(u)))
        else {
            return;
        };
        if unit_team != team || !admitted {
            return;
        }
        let Some(spec) = self.profile_for(unit_type).nuke_spec else {
            return;
        };
        #[expect(
            clippy::cast_precision_loss,
            reason = "ordnance build durations fit cleanly in binary32"
        )]
        let nuke_rate = self
            .work_rules(unit_type)
            .nuke_build_rate
            .unwrap_or_else(|| {
                1.0_f32
                    / ((spec.build_ticks.max(1) as f32) * self.producer_factory_speed(unit_type))
            });
        for _ in 0..count {
            let can_queue = self.units.get(silo_id).is_some_and(|u| {
                u.stored_nukes.saturating_add(u.nuke_build_queue) < spec.max_stored
            });
            if !can_queue || !self.try_spend_player_credits(unit_owner, spec.missile_cost) {
                break;
            }
            self.enqueue_work_item(
                silo_id,
                crate::actions::ActionWorkItem::new(
                    0,
                    crate::actions::ActionWorkKind::BuildNuke,
                    spec.missile_cost,
                    unit_owner,
                    nuke_rate,
                    false,
                    true,
                    false,
                ),
            );
        }
    }

    /// Handles `QueueAntiNuke`.
    pub(crate) fn handle_queue_anti_nuke(&mut self, team: TeamId, launcher_id: UnitId, count: u16) {
        if !(self.nukes_allowed() && self.config.nukes_enabled) {
            return;
        }
        let Some((unit_type, unit_team, unit_owner, admitted, mod_anti_nuke)) =
            self.units.get(launcher_id).map(|u| {
                (
                    u.unit_type,
                    u.team,
                    u.owner,
                    self.can_admit_queued_work(u),
                    u.modular_has_anti_nuke,
                )
            })
        else {
            return;
        };
        if unit_team != team || !admitted {
            return;
        }
        let max_slots = usize::from(self.profile_for(unit_type).max_module_slots).min(6);
        if max_slots > 0 {
            // S04: Route hull-level QueueAntiNuke to the first eligible completed Anti-Nuke slot.
            for _ in 0..count {
                let target_slot = self.units.get(launcher_id).and_then(|u| {
                    (0..max_slots).find(|&s_idx| {
                        u.modular_slots[s_idx].kind == crate::unit::ModularSlotKind::AntiNuke
                            && u.modular_slot_work[s_idx].completed
                            && Self::modular_slot_interceptor_total(u, s_idx)
                                < crate::specs::MODULAR_SPIDER_ANTI_NUKE_SPEC.max_stored
                    })
                });
                let Some(s_idx) = target_slot else {
                    break;
                };
                if !self.handle_modular_slot_action(
                    team,
                    launcher_id,
                    u8::try_from(s_idx).unwrap_or(0),
                    rw_types::ModularSlotAction::BuildInterceptor,
                ) {
                    break;
                }
            }
            return;
        }
        let Some(spec) = self.effective_anti_nuke_spec(unit_type, mod_anti_nuke) else {
            return;
        };
        #[expect(
            clippy::cast_precision_loss,
            reason = "ordnance build durations fit cleanly in binary32"
        )]
        let anti_nuke_rate = self
            .work_rules(unit_type)
            .anti_nuke_build_rate
            .unwrap_or_else(|| {
                1.0_f32
                    / ((spec.build_ticks.max(1) as f32) * self.producer_factory_speed(unit_type))
            });
        for _ in 0..count {
            let can_queue = self.units.get(launcher_id).is_some_and(|u| {
                u.stored_anti_nukes.saturating_add(u.anti_nuke_build_queue) < spec.max_stored
            });
            if !can_queue || !self.try_spend_player_credits(unit_owner, spec.interceptor_cost) {
                break;
            }
            self.enqueue_work_item(
                launcher_id,
                crate::actions::ActionWorkItem::new(
                    0,
                    crate::actions::ActionWorkKind::BuildAntiNuke,
                    spec.interceptor_cost,
                    unit_owner,
                    anti_nuke_rate,
                    false,
                    true,
                    false,
                ),
            );
        }
    }

    fn structure_sell_refund(&self, unit_type: UnitTypeId) -> i32 {
        let profile = self.profile_for(unit_type);
        let cost = profile.cumulative_cost;
        let pct = profile.sell_refund_pct;
        i32::try_from(i64::from(cost).saturating_mul(i64::from(pct)) / 100).unwrap_or(0)
    }

    pub(crate) fn apply_entity_rally_order(
        &mut self,
        unit_id: UnitId,
        team: TeamId,
        target_id: UnitId,
        queued: bool,
    ) {
        let Some((t_team, t_embarked)) =
            self.units.get(target_id).map(|t| (t.team, t.is_embarked()))
        else {
            return;
        };
        if t_team != team || t_embarked || target_id == unit_id {
            return;
        }
        if self.can_transport_unit(target_id, unit_id, false) {
            self.assign_unit_order(
                unit_id,
                UnitOrder::BoardTransport {
                    transport: target_id,
                },
                None,
                queued,
            );
            return;
        }
        self.assign_unit_order(
            unit_id,
            UnitOrder::Guard { target: target_id },
            None,
            queued,
        );
    }

    pub(crate) fn apply_rally_order(
        &mut self,
        unit_id: UnitId,
        dest: Vec2Fx,
        mode: RallyMode,
        queued: bool,
    ) {
        let (order, order_id) = match mode {
            RallyMode::Move => {
                let id = OrderId(self.next_internal_order_id);
                self.next_internal_order_id = self.next_internal_order_id.saturating_add(1);
                let oid = Some(id);
                (
                    UnitOrder::Move {
                        order_id: oid,
                        waypoints: crate::unit::WaypointQueue::single(dest),
                        waypoint_idx: 0,
                        formation_offset: Vec2Fx::ZERO,
                        leader: None,
                        policy: RoutePolicy::Direct,
                    },
                    oid,
                )
            }
            RallyMode::AttackMove => {
                let oid = OrderId(self.next_internal_order_id);
                self.next_internal_order_id = self.next_internal_order_id.saturating_add(1);
                (
                    UnitOrder::AttackMove {
                        order_id: Some(oid),
                        waypoints: crate::unit::WaypointQueue::single(dest),
                        waypoint_idx: 0,
                        formation_offset: Vec2Fx::ZERO,
                        leader: None,
                        policy: RoutePolicy::Direct,
                    },
                    Some(oid),
                )
            }
            RallyMode::Patrol => (
                UnitOrder::Patrol {
                    waypoints: vec![dest],
                    waypoint_idx: 0,
                },
                None,
            ),
        };
        self.assign_unit_order(unit_id, order, order_id, queued);
    }
}

#[cfg(test)]
mod work_tests {
    use super::*;

    #[test]
    fn a_fresh_reclaim_checks_both_completion_and_health() {
        for (progress, damaged) in [(0.75_f32, true), (0.49, false), (0.5, false)] {
            let mut world =
                SimWorld::new(rw_types::MatchConfig::default_skirmish(19, "salvage")).unwrap();
            let team = TeamId(0);
            let at = Vec2Fx::from_ints(16, 16);
            let actor = world
                .spawn_unit(team, crate::specs::unit_ids::BUILDER, at)
                .unwrap();
            let id = world
                .spawn_unit(
                    team,
                    crate::specs::unit_ids::LAND_FACTORY,
                    at + Vec2Fx::from_ints(3, 0),
                )
                .unwrap();
            let site = world.units.get_mut(id).unwrap();
            site.under_construction = true;
            site.build_progress_bits = progress.to_bits();
            site.set_hp(if damaged {
                site.max_hp / 2 - 1
            } else {
                site.max_hp / 2
            });
            let mut request = ReclaimRequest {
                builder: actor,
                owner: PlayerId(0),
                target: ReclaimTarget::Structure(id),
                wreck_rate: 5,
                repair_rate: Fixed::from_int(12),
                order_ticks: 99,
            };
            let mut events = TickEvents::new(world.tick());
            world.reclaim_structure(id, &request, &mut events).unwrap();
            let waiting = damaged || progress < 0.5;
            let step = 0.001_f32 * 5.1;
            let expected = if waiting { progress } else { progress - step };
            assert_eq!(
                world.unit(id).unwrap().build_progress_bits,
                expected.to_bits()
            );
            request.order_ticks = 100;
            world.reclaim_structure(id, &request, &mut events).unwrap();
            assert_eq!(
                world.unit(id).unwrap().build_progress_bits,
                (expected - step).to_bits()
            );
        }
    }
}
