//! Stock editor tools. Bulk administrative commands remain separately replayable.
use super::{SimWorld, TickEvents};
use rw_types::{Fixed, PlayerId, SandboxBrush, TeamId, Vec2Fx};

impl SimWorld {
    pub(super) fn apply_sandbox_brush(
        &mut self,
        pos: Vec2Fx,
        tool: SandboxBrush,
        events: &mut TickEvents,
    ) {
        let radius = u128::from(Fixed::from_ratio(5, 2).to_raw().unsigned_abs());
        let inside = |point| pos.distance_sq_raw(point) < radius * radius;
        if tool == SandboxBrush::FinishQueue {
            for u in self.units.dense_slice_mut() {
                if u.is_embarked() || u.under_construction {
                    continue;
                }
                if inside(u.pos)
                    && let Some(head) = u.work_queue.first_mut()
                {
                    head.progress_bits = 1.0_f32.to_bits();
                    if matches!(
                        head.kind,
                        crate::actions::ActionWorkKind::ProduceUnit { .. }
                    ) && let Some(item) = u.production_queue.first_mut()
                    {
                        item.progress_ticks = item.total_ticks;
                        if let Some(bits) = &mut item.progress_bits {
                            *bits = 1.0_f32.to_bits();
                        }
                    }
                }
                for idx in 0..u.attachments.len().min(6) {
                    if u.modular_slot_work[idx].completed
                        && inside(u.modular_slot_world_pos(idx))
                        && let Some(head) = u.modular_slot_children[idx].work_queue.first_mut()
                    {
                        head.progress_bits = 1.0_f32.to_bits();
                    }
                }
            }
            return;
        }
        let mut sources: Vec<_> = self
            .units
            .dense_slice()
            .iter()
            .filter(|u| {
                (!u.is_structure || tool != SandboxBrush::Clone)
                    && !u.is_embarked()
                    && u.is_alive_hp()
                    && inside(u.pos)
            })
            .map(|u| (u.creation_seq, u.id))
            .collect();
        sources.sort_unstable();
        if tool == SandboxBrush::Clone {
            sources.truncate(5);
        }
        let mut deleted_any = false;
        for (_, id) in sources {
            match tool {
                SandboxBrush::Clone => self.clone_parent(id, events),
                SandboxBrush::Kill => self.destroy_unit(id, None, events),
                SandboxBrush::Delete => {
                    deleted_any = true;
                    let mut pending = vec![id];
                    while let Some(current) = pending.pop() {
                        if let Some(unit) = self.units.get(current) {
                            pending.extend(unit.passengers.iter().copied());
                        }
                        self.remove_unit_without_wreck(current);
                    }
                }
                SandboxBrush::FinishQueue => {}
            }
        }
        if deleted_any {
            self.sync_pathing_building_obstacles();
            self.rebuild_spatial_grid();
            self.fog_dirty = true;
        }
    }

    fn clone_parent(&mut self, id: rw_types::UnitId, events: &mut TickEvents) {
        let Some(u) = self.units.get(id) else {
            return;
        };
        let (team, owner, ty, center) = (u.team, u.owner, u.unit_type, u.pos);
        let draw = crate::combat::WeaponDraw::new(self, u);
        let deployed = u.is_deployed;
        let transformed = self
            .registry
            .unit(ty)
            .is_some_and(|p| p.move_domain != u.move_domain);
        let air = u.move_domain == rw_types::MoveDomain::Air;
        let diving = self.profile_for(ty).dive_model == crate::specs::DiveModel::Nautilus
            && self.submerged_form(u);
        for i in -25..25 {
            let delta = Fixed::from_ratio(i + 2, 40);
            let point = self.map.clamp_world_pos(center + Vec2Fx::new(delta, delta));
            if let Some(copy) =
                self.spawn_unit_internal_owned(team, owner, ty, point, false, events)
                && let Some(child) = self.units.get_mut(copy)
            {
                let heading = draw.draw(-180, 180, i32::try_from(i + 25).unwrap_or_default());
                child.set_signed_heading_deg(f32::from(i16::try_from(heading).unwrap_or_default()));
                if diving {
                    crate::movement::launch_diving_form(child);
                }
                if transformed {
                    self.complete_action_work_item(
                        copy,
                        crate::actions::ActionWorkKind::TransformConvert { target_air: air },
                        events,
                    );
                }
                if deployed {
                    self.complete_action_work_item(
                        copy,
                        crate::actions::ActionWorkKind::DeployConvert {
                            target_deployed: true,
                        },
                        events,
                    );
                }
            }
        }
    }

    pub(super) fn cycle_alliance(&mut self, player: PlayerId) {
        if self.is_player_observer(player) {
            return;
        }
        let Some(slot) = self.config.players.iter_mut().find(|p| p.id == player) else {
            return;
        };
        let team = TeamId(if slot.team.0 >= 4 { 0 } else { slot.team.0 + 1 });
        slot.team = team;
        self.player_teams.insert(player, team);
        let count = usize::from(team.0) + 1;
        if self.team_credits.len() < count {
            self.team_credits.resize(count, 0);
            self.team_invincible.resize(count, false);
            self.team_ai_freeze_ticks.resize(count, 0);
            self.ai_directives
                .resize(count, super::AiDirective::default());
            self.pending_death_heat.resize(count, Vec::new());
            self.eliminated_teams.resize(count, false);
            self.out_of_production_teams.resize(count, false);
            self.ever_had_units.resize(count, false);
            self.ever_had_command_center.resize(count, false);
            self.fog.ensure_team_count(count);
        }
        let mut transferred_ids = Vec::new();
        let mut transferred_has_cc = false;
        for u in self.units.dense_slice_mut() {
            if u.owner == player {
                u.team = team;
                transferred_ids.push(u.id);
                if !u.under_construction
                    && self
                        .unit_profiles
                        .get(u.unit_type.0)
                        .is_some_and(|p| p.role == crate::specs::UnitRole::CommandCenter)
                {
                    transferred_has_cc = true;
                }
            }
        }
        if !transferred_ids.is_empty() {
            if let Some(slot) = self.ever_had_units.get_mut(usize::from(team.0)) {
                *slot = true;
            }
            if transferred_has_cc
                && let Some(slot) = self.ever_had_command_center.get_mut(usize::from(team.0))
            {
                *slot = true;
            }
            for uid in transferred_ids {
                self.fog.clear_unit_sight_stamp(uid);
            }
        }
        // P3SC-014: Disembark any cross-owner passenger whose alliance team now differs from its
        // carrier (either a carrier owned by `player` holding an ally's unit, or `player`'s unit
        // riding an ally's carrier) so hostile units are never stranded inside enemy transports.
        let mismatched_cargo: Vec<(rw_types::UnitId, rw_types::UnitId, Vec2Fx)> = self
            .units
            .dense_slice()
            .iter()
            .filter_map(|p| {
                let carrier_id = p.transported_by?;
                let carrier = self.units.get(carrier_id)?;
                (carrier.team != p.team).then_some((carrier_id, p.id, carrier.pos))
            })
            .collect();
        for (carrier_id, pass_id, carrier_pos) in mismatched_cargo {
            if let Some(carrier) = self.units.get_mut(carrier_id) {
                carrier.passengers.retain(|&pid| pid != pass_id);
                if carrier.passengers.is_empty() {
                    carrier.end_unload();
                }
            }
            let domain = self
                .units
                .get(pass_id)
                .map_or(rw_types::MoveDomain::Land, |p| p.move_domain);
            let drop_pos = if self.is_pos_passable(carrier_pos, domain) {
                carrier_pos
            } else {
                self.find_nearest_passable_pos_near(carrier_pos, carrier_pos, domain, 4)
                    .unwrap_or(carrier_pos)
            };
            self.detach_cargo(pass_id, drop_pos);
            if let Some(p) = self.units.get_mut(pass_id) {
                p.vel = Vec2Fx::ZERO;
            }
        }
        self.scrub_cross_team_references();
        self.sync_team_credits();
        self.rebuild_spatial_grid();
        self.refresh_fog_of_war(true);
    }
}
