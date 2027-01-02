//! Project only command-phase changes. A projection lives for one tick and is
//! rebuilt in insertion order from pending orders, including after save/load.
use std::collections::{BTreeMap, BTreeSet};

use rw_net::replay::{FogAdmissionState, ReplayCommand};
use rw_sim::fog::{FogState, UnitVisibility};
use rw_sim::{ProductionItem, SimWorld, UnitState};
use rw_types::{
    AbilityId, PlayerCommand, PlayerControl, PlayerId, StampedCommand, TeamId, Tick, TilePos,
    UnitBehavior, UnitId, UnitTypeId, Vec2Fx,
};

use super::{CommandRejection, HeadlessCommand, validate_replay};

pub(crate) fn active_player_team(
    world: &SimWorld,
    player: PlayerId,
) -> Result<TeamId, CommandRejection> {
    let slot = world
        .config()
        .players
        .iter()
        .find(|p| p.id == player)
        .ok_or_else(|| {
            CommandRejection::new(
                "unknown_player",
                format!("player {} is absent from the roster", player.0),
            )
        })?;
    if slot.control == PlayerControl::Observer {
        return Err(CommandRejection::new(
            "spectator_forbidden",
            format!(
                "player {} is a spectator/observer and cannot issue gameplay commands",
                player.0
            ),
        ));
    }
    if world.has_surrendered(player) {
        return Err(CommandRejection::new(
            "player_surrendered",
            format!("player {} has already surrendered", player.0),
        ));
    }
    Ok(slot.team)
}

pub(crate) fn can_control(
    world: &SimWorld,
    player: PlayerId,
    unit: &UnitState,
    opted_out: bool,
) -> bool {
    unit.team != rw_sim::world::NEUTRAL_TEAM
        && !world.has_surrendered(player)
        && world
            .config()
            .players
            .iter()
            .any(|p| p.id == player && p.control != PlayerControl::Observer && p.team == unit.team)
        && (unit.owner == player || (world.config().shared_control && !opted_out))
}

pub(crate) struct Admission<'a> {
    pub(super) world: &'a SimWorld,
    pub(super) fog_state: FogAdmissionState,
    pub(super) credits: BTreeMap<u8, i32>,
    pub(super) units: BTreeMap<UnitId, UnitState>,
    pub(super) population: BTreeMap<PlayerId, u32>,
    pub(super) opt_out: BTreeMap<PlayerId, bool>,
    pub(super) casts: BTreeSet<(UnitId, AbilityId)>,
    pub(super) boarding: BTreeSet<UnitId>,
    pub(super) reserved_cargo: BTreeMap<UnitId, u16>,
    pub(super) surrendered: BTreeSet<PlayerId>,
    pub(super) has_pending_spawn: bool,
    has_mod_sink: bool,
}

impl<'a> Admission<'a> {
    pub(crate) fn new(world: &'a SimWorld, has_mod_sink: bool) -> Self {
        Self {
            world,
            fog_state: FogAdmissionState::new(),
            has_mod_sink,
            credits: BTreeMap::new(),
            units: BTreeMap::new(),
            population: BTreeMap::new(),
            opt_out: BTreeMap::new(),
            casts: BTreeSet::new(),
            boarding: BTreeSet::new(),
            reserved_cargo: BTreeMap::new(),
            surrendered: world.surrendered_players().clone(),
            has_pending_spawn: false,
        }
    }

    pub(super) fn is_removed(&self, id: UnitId) -> bool {
        self.fog_state.is_removed(id)
    }

    pub(super) fn has_removed_units(&self) -> bool {
        self.fog_state.has_removed_units()
    }

    pub(super) fn mark_removed(&mut self, id: UnitId) {
        self.fog_state.mark_removed(id);
        self.units.remove(&id);
    }

    pub(super) fn unit(&self, id: UnitId) -> Option<&UnitState> {
        if self.fog_state.is_removed(id) {
            return None;
        }
        self.units.get(&id).or_else(|| self.world.unit(id))
    }

    pub(super) fn visible(&self, team: TeamId, id: UnitId, fog: bool) -> Option<&UnitState> {
        if !self.fog_state.is_unit_visible(self.world, team, id, fog) {
            return None;
        }
        self.unit(id)
    }

    /// Queries unit visibility honoring isolated per-player fog (`!world.shares_fog_with_allies()`)
    /// when `player` is supplied (`P4AH-001`).
    pub(super) fn is_unit_visible_for(
        &self,
        player: Option<PlayerId>,
        team: TeamId,
        id: UnitId,
        fog: bool,
    ) -> bool {
        if !fog || self.world.shares_fog_with_allies() {
            return self.fog_state.is_unit_visible(self.world, team, id, fog);
        }
        let Some(vp) = player else {
            return self.fog_state.is_unit_visible(self.world, team, id, fog);
        };
        let Some((_, effective_owner)) = self.fog_state.unit_ownership(self.world, id) else {
            return false;
        };
        if effective_owner == vp {
            return true;
        }
        if self.fog_state.is_unit_embarked(self.world, id) {
            return false;
        }
        if self.fog_state.is_reveal_all(self.world, team) {
            return true;
        }
        self.world.unit_visibility_for_player(vp, id) == UnitVisibility::Visible
    }

    /// Looks up a unit visible to `(player, team)`, honoring isolated per-player fog (`P4AH-001`).
    pub(super) fn visible_for(
        &self,
        player: Option<PlayerId>,
        team: TeamId,
        id: UnitId,
        fog: bool,
    ) -> Option<&UnitState> {
        if !self.is_unit_visible_for(player, team, id, fog) {
            return None;
        }
        self.unit(id)
    }

    /// Queries tile exploration honoring isolated per-player fog (`P4AH-001`).
    pub(super) fn is_tile_explored_for(
        &self,
        player: Option<PlayerId>,
        team: TeamId,
        tile: TilePos,
    ) -> bool {
        if self.world.shares_fog_with_allies() {
            return self.fog_state.is_tile_explored(self.world, team, tile);
        }
        let Some(vp) = player else {
            return self.fog_state.is_tile_explored(self.world, team, tile);
        };
        self.fog_state.is_reveal_all(self.world, team)
            || self.world.player_fog_tile_state(vp, tile) != FogState::Unexplored
    }

    /// Queries placement footprint exploration honoring isolated per-player fog (`P4AH-001`).
    pub(super) fn is_placement_explored_for(
        &self,
        player: Option<PlayerId>,
        team: TeamId,
        structure_type: UnitTypeId,
        tile: TilePos,
    ) -> bool {
        if self.world.shares_fog_with_allies() {
            return self
                .fog_state
                .is_placement_explored(self.world, team, structure_type, tile);
        }
        let Some(vp) = player else {
            return self
                .fog_state
                .is_placement_explored(self.world, team, structure_type, tile);
        };
        if self.fog_state.is_reveal_all(self.world, team) {
            return true;
        }
        if self.world.unit_profile(structure_type).is_structure {
            self.world
                .construction_footprint(structure_type, tile)
                .tiles()
                .all(|t| self.world.player_fog_tile_state(vp, t) != FogState::Unexplored)
        } else {
            self.world.player_fog_tile_state(vp, tile) != FogState::Unexplored
        }
    }

    /// Queries wreck visibility honoring isolated per-player fog (`P4AH-001`).
    pub(super) fn is_wreck_visible_for(
        &self,
        player: Option<PlayerId>,
        team: TeamId,
        pos: Vec2Fx,
    ) -> bool {
        if self.world.shares_fog_with_allies() {
            return self.fog_state.is_wreck_visible(self.world, team, pos);
        }
        let Some(vp) = player else {
            return self.fog_state.is_wreck_visible(self.world, team, pos);
        };
        self.fog_state.is_reveal_all(self.world, team)
            || self
                .world
                .player_fog_tile_state(vp, self.world.map().world_to_tile(pos))
                == FogState::Visible
    }

    /// Queries hostile attachment-target visibility honoring isolated per-player fog (`P4AH-001`).
    pub(super) fn is_attachment_target_visible_for(
        &self,
        player: Option<PlayerId>,
        team: TeamId,
        target: UnitId,
        slot: u8,
        generation: u32,
    ) -> bool {
        if self.world.shares_fog_with_allies() {
            return self
                .fog_state
                .is_attachment_target_visible(self.world, team, target, slot, generation);
        }
        let Some(vp) = player else {
            return self
                .fog_state
                .is_attachment_target_visible(self.world, team, target, slot, generation);
        };
        let Some(u) = self.world.unit(target) else {
            return false;
        };
        let Some((effective_team, _)) = self.fog_state.unit_ownership(self.world, target) else {
            return false;
        };
        if self.fog_state.is_unit_embarked(self.world, target)
            || !SimWorld::are_teams_hostile(team, effective_team)
            || u.attachments
                .get(usize::from(slot))
                .is_none_or(|a| a.generation != generation)
            || !self.is_unit_visible_for(Some(vp), team, target, true)
        {
            return false;
        }
        let slot_idx = usize::from(slot);
        let Some(pos) = u
            .modular_slots
            .get(slot_idx)
            .filter(|s| s.is_occupied())
            .map(|_| u.modular_slot_world_pos(slot_idx))
        else {
            return false;
        };
        if self.fog_state.is_reveal_all(self.world, team) {
            return true;
        }
        let slot_tile = self.world.map().world_to_tile(pos);
        if self.world.player_fog_tile_state(vp, slot_tile) != FogState::Visible {
            return false;
        }
        !u.is_stealth
            || crate::render_frame::is_tile_stealth_detected_for_player(self.world, team, vp, pos)
    }

    fn default_owner_effective(&self, team: TeamId) -> Result<PlayerId, CommandRejection> {
        self.world
            .config()
            .players
            .iter()
            .find(|p| {
                p.control != PlayerControl::Observer
                    && self
                        .fog_state
                        .resolve_player_team(self.world, p.id)
                        .unwrap_or(p.team)
                        == team
            })
            .map(|p| p.id)
            .ok_or_else(|| {
                CommandRejection::new(
                    "invalid_team",
                    format!("team {} has no active player", team.0),
                )
            })
    }

    pub(super) fn controls(&self, actor: PlayerId, unit: &UnitState) -> bool {
        let opted_out = self
            .opt_out
            .get(&unit.owner)
            .copied()
            .unwrap_or_else(|| self.world.is_player_share_opt_out(unit.owner));
        let actor_team = self.fog_state.resolve_player_team(self.world, actor);
        unit.team != rw_sim::world::NEUTRAL_TEAM
            && !self.world.has_surrendered(actor)
            && !self.world.is_player_observer(actor)
            && actor_team == Some(unit.team)
            && (unit.owner == actor || (self.world.config().shared_control && !opted_out))
    }

    fn sync_units_from_fog_state(&mut self) {
        self.units.retain(|id, _| !self.fog_state.is_removed(*id));
        let mut updates = Vec::new();
        for (&uid, &(team, owner)) in self.fog_state.unit_ownership_overrides() {
            let needs_sync = self
                .units
                .get(&uid)
                .is_none_or(|u| u.team != team || u.owner != owner);
            if needs_sync {
                updates.push((uid, team, owner));
            }
        }
        for (uid, team, owner) in updates {
            if let Some(mut u) = self.unit(uid).cloned() {
                u.team = team;
                u.owner = owner;
                self.units.insert(uid, u);
            }
        }
    }

    pub(super) fn balance(&self, owner: PlayerId) -> i32 {
        self.credits
            .get(&owner.0)
            .copied()
            .unwrap_or_else(|| self.world.player_credits(owner))
    }

    pub(super) fn adjust(&mut self, owner: PlayerId, amount: i32) {
        self.credits
            .insert(owner.0, self.balance(owner).saturating_add(amount).max(0));
    }

    pub(super) fn check_cost(&self, owner: PlayerId, cost: i32) -> Result<(), CommandRejection> {
        let avail = self.balance(owner);
        if cost > avail {
            return Err(CommandRejection::new(
                "insufficient_credits",
                format!(
                    "order costs {cost} credits, but player {} only has {avail}",
                    owner.0
                ),
            ));
        }
        Ok(())
    }

    pub(super) fn count(&self, owner: PlayerId) -> u32 {
        self.population
            .get(&owner)
            .copied()
            .unwrap_or_else(|| self.world.player_unit_and_queue_count(owner))
    }

    pub(super) fn queue(
        &mut self,
        mut unit: UnitState,
        ty: UnitTypeId,
        cost: i32,
        count: u16,
        upgrade: bool,
    ) {
        let total_ticks = self
            .world
            .registry()
            .unit(ty)
            .map_or(1, |p| p.build_time_ticks.max(1));
        let item = ProductionItem {
            unit_type: ty,
            paid_credits: cost,
            progress_ticks: 0,
            total_ticks,
            is_upgrade: upgrade,
            progress_bits: None,
        };
        unit.production_queue
            .extend(std::iter::repeat_n(item, usize::from(count)));
        #[expect(
            clippy::cast_precision_loss,
            reason = "production duration fits exact binary32 range"
        )]
        let rate = 1.0_f32 / (total_ticks.max(1) as f32);
        for _ in 0..count {
            unit.work_queue.push(rw_sim::actions::ActionWorkItem::new(
                0,
                rw_sim::actions::ActionWorkKind::ProduceUnit {
                    unit_type: ty,
                    is_upgrade: upgrade,
                },
                cost,
                unit.owner,
                rate,
                false,
                true,
                false,
            ));
        }
        if upgrade {
            unit.upgrade = Some(rw_sim::UpgradeState {
                target_type: ty,
                paid_credits: cost,
                progress_ticks: 0,
                total_ticks,
            });
        } else {
            self.population.insert(
                unit.owner,
                self.count(unit.owner).saturating_add(count.into()),
            );
        }
        self.adjust(unit.owner, -cost.saturating_mul(count.into()));
        self.units.insert(unit.id, unit);
    }

    fn rollback_removed_work_item(
        &mut self,
        unit: &mut UnitState,
        removed: &rw_sim::actions::ActionWorkItem,
        removed_pos: usize,
    ) {
        use rw_sim::actions::ActionWorkKind as K;
        match removed.kind {
            K::ProduceUnit { is_upgrade, .. } => {
                let prod_idx = unit
                    .work_queue
                    .iter()
                    .take(removed_pos)
                    .filter(|w| matches!(w.kind, K::ProduceUnit { .. }))
                    .count();
                if prod_idx < unit.production_queue.len() {
                    unit.production_queue.remove(prod_idx);
                }
                if is_upgrade {
                    unit.upgrade = None;
                } else {
                    self.population
                        .insert(unit.owner, self.count(unit.owner).saturating_sub(1));
                }
            }
            K::BuildNuke => {
                unit.nuke_build_queue = unit.nuke_build_queue.saturating_sub(1);
            }
            K::BuildAntiNuke => {
                unit.anti_nuke_build_queue = unit.anti_nuke_build_queue.saturating_sub(1);
            }
            K::InstallBlink => {
                unit.blink_install_ticks = 0;
            }
            K::BugBeeExplode { .. } => {
                unit.bee_explode_ticks = 0;
            }
            K::LaunchScoutPod { .. } => {
                unit.scout_bot_cast_ticks = 0;
            }
            K::LaunchNuke { .. } => {
                unit.stored_nukes = unit.stored_nukes.saturating_add(1);
                unit.pending_nuke_launch = None;
            }
            K::CastBlink { .. } => {
                unit.blink_cast_ticks = 0;
            }
            K::DeployConvert { .. } => {
                unit.deploy_transition_ticks = 0;
                unit.deploy_target_state = unit.is_deployed;
            }
            K::TransformConvert { .. } => {
                unit.transform_ticks = 0;
            }
            K::NautilusSubmerge { .. } => {
                unit.submerge_target = unit.is_submerged;
            }
        }
        self.adjust(removed.payer, removed.paid_credits.max(0));
    }

    pub(super) fn cancel_work_slot(
        &mut self,
        mut unit: UnitState,
        slot_index: usize,
    ) -> Result<(), CommandRejection> {
        if !unit.work_queue.is_empty() {
            if slot_index >= unit.work_queue.len() {
                return Err(CommandRejection::new(
                    "invalid_queue_slot",
                    format!(
                        "slot_index {slot_index} out of range (work queue length is {})",
                        unit.work_queue.len()
                    ),
                ));
            }
            if !unit.work_queue[slot_index].cancelable {
                return Err(CommandRejection::new(
                    "not_cancelable",
                    format!("work queue slot {slot_index} is not cancelable"),
                ));
            }
            let removed = unit.work_queue.remove(slot_index);
            self.rollback_removed_work_item(&mut unit, &removed, slot_index);
            self.units.insert(unit.id, unit);
            return Ok(());
        }
        if slot_index >= unit.production_queue.len() {
            return Err(CommandRejection::new(
                "invalid_queue_slot",
                format!(
                    "slot_index {slot_index} out of range (queue length is {})",
                    unit.production_queue.len()
                ),
            ));
        }
        self.cancel(unit, slot_index);
        Ok(())
    }

    pub(super) fn cancel(&mut self, mut unit: UnitState, index: usize) {
        let item = unit.production_queue.remove(index);
        if let Some(work_idx) = unit
            .work_queue
            .iter()
            .enumerate()
            .filter(|(_, w)| matches!(w.kind, rw_sim::actions::ActionWorkKind::ProduceUnit { .. }))
            .nth(index)
            .map(|(i, _)| i)
        {
            unit.work_queue.remove(work_idx);
        }
        if item.is_upgrade {
            unit.upgrade = None;
        } else {
            self.population
                .insert(unit.owner, self.count(unit.owner).saturating_sub(1));
        }
        self.adjust(unit.owner, item.paid_credits.max(0));
        self.units.insert(unit.id, unit);
    }

    pub(super) fn cancel_work_action(
        &mut self,
        mut unit: UnitState,
        action: rw_types::CancelWorkTarget,
    ) -> bool {
        let Some(pos) = unit.work_queue.iter().rposition(|item| {
            item.cancelable && rw_sim::actions::cancel_work_matches(action, &item.kind)
        }) else {
            return false;
        };
        let removed = unit.work_queue.remove(pos);
        self.rollback_removed_work_item(&mut unit, &removed, pos);
        self.units.insert(unit.id, unit);
        true
    }

    fn spawn(
        &mut self,
        team: TeamId,
        owner: Option<PlayerId>,
        ty: UnitTypeId,
        count: u16,
        now: bool,
    ) -> Result<(), CommandRejection> {
        let proto = self.world.registry().unit(ty).ok_or_else(|| {
            CommandRejection::new("unknown_unit_type", format!("unknown unit_type {}", ty.0))
        })?;
        if matches!(proto.traits.behavior, Some(UnitBehavior::Deposit { .. })) {
            return Ok(());
        }
        let owner = match owner {
            None => self.default_owner_effective(team)?,
            Some(id) => {
                // P4AH-010: Honor same-tick `SandboxCycleAlliance` team mutations recorded in
                // `self.fog_state` after verifying `id` is an active non-observer seat.
                let base_team = active_player_team(self.world, id)?;
                let effective_team = self
                    .fog_state
                    .resolve_player_team(self.world, id)
                    .unwrap_or(base_team);
                if effective_team == team {
                    id
                } else {
                    return Err(CommandRejection::new(
                        "invalid_owner",
                        format!("player {} does not belong to team {}", id.0, team.0),
                    ));
                }
            }
        };
        if now && !self.world.unit_profile(ty).is_structure {
            self.population
                .insert(owner, self.count(owner).saturating_add(count.into()));
        }
        Ok(())
    }

    /// Projects an already-queued world command (`world.pending_commands`) scheduled for `tick`
    /// into this same-tick admission overlay without re-queueing or recording it.
    pub(crate) fn project_pre_queued(&mut self, tick: Tick, sc: &StampedCommand) {
        if sc.tick != tick
            || active_player_team(self.world, sc.player).is_err()
            || self.surrendered.contains(&sc.player)
        {
            return;
        }
        let replay_entry = ReplayCommand::EnqueuePending(sc.clone());
        let is_surrender = matches!(sc.command, PlayerCommand::Surrender);
        if validate_replay(self, &replay_entry, false, self.has_mod_sink).is_ok() || is_surrender {
            if is_surrender {
                self.surrendered.insert(sc.player);
            }
            self.fog_state
                .record_admitted_command(self.world, &replay_entry);
            self.sync_units_from_fog_state();
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "validates stamped, direct, surrender, nuke, and sandbox commands atomically across admission state"
    )]
    pub(crate) fn admit(
        &mut self,
        tick: Tick,
        cmd: &HeadlessCommand,
        fog: bool,
    ) -> Result<(), CommandRejection> {
        if fog && cmd.is_sandbox_command() {
            return Err(CommandRejection::new(
                "sandbox_forbidden_under_fog",
                "sandbox cheat commands are forbidden when respect_fog is true",
            ));
        }
        let converted;
        let rc = match cmd {
            HeadlessCommand::Replay(rc) => rc,
            HeadlessCommand::Direct(sc) => {
                converted = ReplayCommand::from_sim_command(tick, PlayerId(0), 0, sc);
                &converted
            }
        };
        let now = tick == self.world.tick();
        match rc {
            ReplayCommand::Stamped(sc) | ReplayCommand::EnqueuePending(sc) => {
                active_player_team(self.world, sc.player)?;
                if self.surrendered.contains(&sc.player) {
                    return Err(CommandRejection::new(
                        "player_surrendered",
                        format!("player {} has already surrendered", sc.player.0),
                    ));
                }
                if sc.tick != tick {
                    return Err(CommandRejection::new(
                        "tick_mismatch",
                        "command stamp differs from scheduled tick",
                    ));
                }
                if !(self.world.nukes_allowed() && self.world.config().nukes_enabled)
                    && (matches!(
                        sc.command,
                        PlayerCommand::QueueNukeMissile { .. }
                            | PlayerCommand::LaunchNuke { .. }
                            | PlayerCommand::QueueAntiNuke { .. }
                            | PlayerCommand::ModularSlotAction {
                                action: rw_sim::ModularSlotAction::Install(
                                    rw_sim::ModularSlotKind::AntiNuke
                                ) | rw_sim::ModularSlotAction::BuildInterceptor,
                                ..
                            }
                    ) || matches!(
                        sc.command,
                        PlayerCommand::UseAbility { ability, .. }
                            if self.world.ability(ability).is_some_and(|ab| matches!(
                                ab.effect_kind(),
                                rw_types::AbilityEffect::LaunchNuke
                                    | rw_types::AbilityEffect::ModularInstallAntiNuke
                            ))
                    ))
                {
                    return Err(nukes_disabled());
                }
            }
            ReplayCommand::QueueNukeMissile { .. }
            | ReplayCommand::QueueAntiNuke { .. }
            | ReplayCommand::ModularSlotAction {
                action:
                    rw_sim::ModularSlotAction::Install(rw_sim::ModularSlotKind::AntiNuke)
                    | rw_sim::ModularSlotAction::BuildInterceptor,
                ..
            } if !(self.world.nukes_allowed() && self.world.config().nukes_enabled) => {
                return Err(nukes_disabled());
            }
            ReplayCommand::MoveSquad { .. }
            | ReplayCommand::RefineRoute { .. }
            | ReplayCommand::UpgradeStructure { .. }
            | ReplayCommand::RevertStructure { .. }
            | ReplayCommand::SellStructure { .. }
            | ReplayCommand::CancelUpgrade { .. }
            | ReplayCommand::CancelConstruction { .. }
            | ReplayCommand::RepairQueued { .. }
            | ReplayCommand::ReclaimQueued { .. }
            | ReplayCommand::GuardQueued { .. }
            | ReplayCommand::LoadTransportQueued { .. }
            | ReplayCommand::UnloadTransportQueued { .. }
            | ReplayCommand::SetRallyMode { .. }
            | ReplayCommand::SetRallyTarget { .. }
            | ReplayCommand::QueueNukeMissile { .. }
            | ReplayCommand::QueueAntiNuke { .. }
            | ReplayCommand::SetSubmerged { .. }
            | ReplayCommand::ModularSlotAction { .. }
            | ReplayCommand::AiDirectiveUpdate { .. } => {
                return Err(CommandRejection::new(
                    "unstamped_command_forbidden",
                    "non-sandbox gameplay commands must be issued as StampedCommand with an active controlling player",
                ));
            }
            ReplayCommand::SandboxSpawnUnit {
                team,
                unit_type,
                count,
                ..
            } => self.spawn(*team, None, *unit_type, *count, now)?,
            ReplayCommand::SandboxSpawnUnitOwned {
                team,
                owner,
                unit_type,
                count,
                ..
            } => self.spawn(*team, Some(*owner), *unit_type, *count, now)?,
            ReplayCommand::SandboxGrantCredits { team, delta } => {
                let owner = self.default_owner_effective(*team)?;
                if now {
                    self.adjust(owner, *delta);
                }
            }
            ReplayCommand::SandboxSetTeam { new_team, .. }
            | ReplayCommand::SandboxSetUnitTeamAt { new_team, .. } => {
                self.default_owner_effective(*new_team)?;
            }
            _ => {}
        }
        if !now {
            return Ok(());
        }
        // A spawn may introduce handles during this tick. Continue checking
        // known units, permissions and costs instead of disabling all checks.
        match validate_replay(self, rc, fog, self.has_mod_sink) {
            Err(e) if self.has_pending_spawn && !fog && e.code == "unknown_unit_id" => (),
            other => other?,
        }
        self.has_pending_spawn |= cmd.may_spawn_units();
        self.fog_state.record_admitted_command(self.world, rc);
        self.sync_units_from_fog_state();
        if let ReplayCommand::SandboxStockpileOrdnance { unit, count } = rc
            && let Some(mut u) = self.unit(*unit).cloned()
        {
            let profile = self.world.unit_profile(u.unit_type);
            if let Some(spec) = profile.nuke_spec {
                u.stored_nukes = u.stored_nukes.saturating_add(*count).min(spec.max_stored);
            }
            let anti_spec = profile.anti_nuke_spec.or(if u.modular_has_anti_nuke {
                Some(rw_sim::MODULAR_SPIDER_ANTI_NUKE_SPEC)
            } else {
                None
            });
            if let Some(spec) = anti_spec {
                u.stored_anti_nukes = u
                    .stored_anti_nukes
                    .saturating_add(*count)
                    .min(spec.max_stored);
            }
            self.units.insert(u.id, u);
        }
        Ok(())
    }
}

fn nukes_disabled() -> CommandRejection {
    CommandRejection::new(
        "nukes_disabled",
        "nuclear weapons and anti-nuke launchers are disabled in this match",
    )
}
