//! Multi-domain movement, true per-unit fixed-point physics (acceleration, deceleration,
//! hovercraft inertial drift, turn-before-move, fixed-wing banking/orbit-strafe vs rotary hover),
//! soft unit-unit separation with bridge anti-deadlock yielding, smooth `RefineRoute` steering,
//! formations, transports, and `DangerMap` updates.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use rw_types::{
    AngleFx, Fixed, MoveDomain, OrderId, ProjectileKind, RoutePolicy, Stance, SteeringModel,
    TeamId, TerrainKind, TilePos, UnitId, Vec2Fx,
};

use crate::events::TickEvents;
use crate::fast_math::{
    vec_angle, vec_clamp_length, vec_distance, vec_distance_le, vec_distance_lt, vec_length,
    vec_length_sq_u64, vec_normalized_from_len_u64, vec_normalized_or_zero,
};
use crate::fog::UnitVisibility;
use crate::pathing::classic_path::MAX_WAYPOINTS;
use crate::pathing::{
    ClassicCostView, ClassicPathRequest, ClassicPathResult, ClassicPathSolver, PathingEngine,
    ThreatSource, signed_heading_sector,
};
use crate::pixel::{self, heading as hull_bearing};
use crate::snapshot::{OrderRippleKind, VisualEffectKind};
use crate::specs::{DiveModel, UnitRole};
use crate::unit::{UnitOrder, UnitState};
use crate::world::SimWorld;

/// Cadence (in `60 Hz` ticks) for rebuilding per-team `@pathing` `DangerMaps` (`15` ticks = `250 ms`).
const DANGER_MAP_UPDATE_INTERVAL: u64 = 15;
/// Tile cluster size (`4x4`) used when aggregating dense armies into `ThreatSource`s.
const THREAT_CLUSTER_SHIFT: i32 = 2;
/// Mobile transports accept passengers strictly inside 21 pixels, center to center.
const BOARDING_RANGE: Fixed = Fixed::from_ratio(21, 20);
/// Dropships below four pixels participate in ground contacts.
const LANDING_HEIGHT: Fixed = Fixed::from_ratio(4, 20);

/// Navigation directive produced per unit for one movement tick without cloning `UnitOrder`.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
enum ApproachKind {
    #[default]
    Single,
    Group,
    Follow,
}

#[derive(Copy, Clone)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "internal zero-alloc navigation flags for terminal steer, braking, unload hover, and aggro chase"
)]
struct NavGoal {
    /// Shared squad waypoint tile used to index `@pathing`'s bounded LRU flowfield cache.
    flow_goal: Vec2Fx,
    /// Exact world-space target (including `formation_offset` at terminal approach).
    precise_target: Vec2Fx,
    /// Active routing policy.
    policy: RoutePolicy,
    /// True when close enough to the terminal waypoint to steer directly to `precise_target`.
    direct_terminal_steer: bool,
    /// True when approaching the final resting waypoint (enables terminal px^2 braking bands).
    is_terminal_waypoint: bool,
    /// Approach throttle profile (`Single`, `Group` formation/attack-move, or `Follow` escort).
    approach_kind: ApproachKind,
    /// True when a transport craft is slowing to hover/unload at its drop zone.
    hover_for_unload: bool,
    /// True when temporarily pursuing an aggro/assist detour inside `AttackMove` or `Patrol`
    /// (must never delete the underlying `AttackMove` order if a shore/obstacle is hit).
    is_aggro_chase: bool,
}

impl SimWorld {
    /// Applies smooth velocity-preserving mid-flight route refinement by `order_id`.
    ///
    /// Never zeros velocity or stops moving units: only updates remaining waypoints and
    /// `RoutePolicy` so momentum blends seamlessly onto the refined flank path.
    pub(crate) fn handle_refine_route(
        &mut self,
        team: TeamId,
        order_id: OrderId,
        units: &[UnitId],
        waypoints: &[Vec2Fx],
        policy: RoutePolicy,
    ) {
        let clamped_waypoints: Vec<Vec2Fx> = waypoints
            .iter()
            .map(|&wp| self.map.clamp_world_pos(wp))
            .collect();
        let apply = |u: &mut UnitState| {
            if u.team != team || u.is_structure || u.is_embarked() {
                return;
            }
            if u.active_order_id != Some(order_id) {
                return;
            }
            match &mut u.order {
                UnitOrder::Move {
                    waypoints: cur_wp,
                    waypoint_idx,
                    policy: cur_pol,
                    ..
                }
                | UnitOrder::AttackMove {
                    waypoints: cur_wp,
                    waypoint_idx,
                    policy: cur_pol,
                    ..
                } => {
                    // SA005/SA030/AIZ025: Never allow automatic refinements to override an
                    // explicit player-forced direct order.
                    if cur_pol.is_forced_direct() {
                        return;
                    }
                    if !clamped_waypoints.is_empty() {
                        u.leg_ticks = 0;
                        if cur_wp.last() != clamped_waypoints.last() {
                            u.near_goal_ticks = 0;
                        }
                        cur_wp.replace_from_slice(&clamped_waypoints);
                        *waypoint_idx = 0;
                    }
                    if *cur_pol != policy && *waypoint_idx != 0 {
                        cur_wp.drain(..*waypoint_idx);
                        *waypoint_idx = 0;
                    }
                    *cur_pol = policy;
                    // Deliberately preserve `u.vel` and `u.heading` for zero-stop smooth reroute!
                }
                _ => {}
            }
        };
        // P2CM-025: O(M) direct lookup when an explicit unit list is supplied instead of O(N*M).
        if units.is_empty() {
            for u in self.units.dense_slice_mut() {
                apply(u);
            }
        } else {
            for &uid in units {
                if let Some(u) = self.units.get_mut(uid) {
                    apply(u);
                }
            }
        }
    }

    /// Extracts clustered danger-map threat stats `(radius_tiles, tile, ground_dps, air_dps, naval_dps)`
    /// for a single combat-capable unit.
    fn extract_unit_threat(
        &self,
        u: &UnitState,
        unit_tile_is_one: bool,
    ) -> Option<(u16, TilePos, u16, u16, u16)> {
        let profile = self.profile_for(u.unit_type);
        let shooter_sub = self.submerged_form(u);
        let (max_range, ground_dps, air_dps, naval_dps) = if !shooter_sub
            && u.modular_slots_used == 0
            && let Some(hot) = self.unit_hot_cache.get(u.unit_type.0)
            && !hot.has_water_only_weapon
            && Self::turrets_match_hot_cache(u, profile, hot)
        {
            (
                hot.base_threat_range,
                hot.base_ground_dps,
                hot.base_air_dps,
                hot.base_naval_dps,
            )
        } else {
            let mut mr = Fixed::ZERO;
            let mut gd: u32 = 0;
            let mut ad: u32 = 0;
            let mut nd: u32 = 0;
            let mut water_checked: Option<bool> = None;
            for (t_idx, t) in u.turrets.iter().enumerate() {
                let sock = t.socket(t_idx);
                if t.attachment.is_none()
                    && profile.turret_spec_ref(sock).is_some_and(|s| !s.can_shoot)
                {
                    continue;
                }
                let eff_wid =
                    crate::combat::effective_turret_weapon_id(profile, t, t_idx, shooter_sub);
                let Some(info) = self.weapon_threat_info.get(eff_wid.0) else {
                    continue;
                };
                if info.is_strategic {
                    continue;
                }
                let wp = self.weapon_profile_for(eff_wid);
                if !crate::combat::weapon_usable_in_submerge_state(shooter_sub, wp) {
                    continue;
                }
                if wp.requires_shooter_in_water {
                    let in_water = *water_checked
                        .get_or_insert_with(|| self.is_water_or_under_bridge_at(u.pos));
                    if !in_water {
                        continue;
                    }
                }
                if info.effective_range > mr {
                    mr = info.effective_range;
                }
                gd = gd.saturating_add(info.ground_dps);
                ad = ad.saturating_add(info.air_dps);
                nd = nd.saturating_add(info.naval_dps);
            }
            (mr, gd, ad, nd)
        };
        if ground_dps == 0 && air_dps == 0 && naval_dps == 0 {
            return None;
        }
        let radius_i32 = if unit_tile_is_one {
            max_range.to_int_round()
        } else {
            max_range.saturating_div(self.map.tile_size).to_int_round()
        };
        let radius_tiles = u16::try_from(radius_i32.clamp(1, 64)).unwrap_or(1);
        let tile = self.map.world_to_tile(u.pos);
        Some((
            radius_tiles,
            tile,
            u16::try_from(ground_dps).unwrap_or(u16::MAX),
            u16::try_from(air_dps).unwrap_or(u16::MAX),
            u16::try_from(naval_dps).unwrap_or(u16::MAX),
        ))
    }

    /// Updates `@pathing::PathingEngine`'s per-team `DangerMap` from scouted enemy threats
    /// (deterministically clustered in `4x4`-tile buckets so 5,000-unit battles remain sub-ms)
    /// and accumulated friendly unit death heat.
    #[expect(
        clippy::too_many_lines,
        reason = "single-pass threat clustering and danger-map submission per team"
    )]
    pub(crate) fn tick_danger_maps(&mut self) {
        if self.tick.0 != 0 && !self.tick.0.is_multiple_of(DANGER_MAP_UPDATE_INTERVAL) {
            return;
        }
        let team_count = self.team_credits.len();
        let cluster_cols = usize::from(self.map.width.max(1)).div_ceil(1 << THREAT_CLUSTER_SHIFT);
        let cluster_rows = usize::from(self.map.height.max(1)).div_ceil(1 << THREAT_CLUSTER_SHIFT);
        let cluster_len = cluster_cols.saturating_mul(cluster_rows);
        let unit_tile_is_one = self.map.tile_size.to_raw() == Fixed::ONE.to_raw();

        if team_count == 2 {
            let mut flat_clusters = core::mem::take(&mut self.scratch_danger_clusters);
            let pair_len = cluster_len.saturating_mul(2);
            if flat_clusters.len() != pair_len {
                flat_clusters.resize(pair_len, None);
            }
            let mut threats0 = core::mem::take(&mut self.scratch_danger_threats);
            threats0.clear();
            let mut threats1 = core::mem::take(&mut self.scratch_danger_threats1);
            threats1.clear();
            let mut overflow0: BTreeMap<(i32, i32), ThreatSource> = BTreeMap::new();
            let mut overflow1: BTreeMap<(i32, i32), ThreatSource> = BTreeMap::new();
            let mut bounds = [(usize::MAX, 0_usize, usize::MAX, 0_usize); 2];

            for u in self.units.dense_slice() {
                if u.team == crate::world::NEUTRAL_TEAM
                    || u.under_construction
                    || u.is_embarked()
                    || u.turrets.is_empty()
                {
                    continue;
                }
                let mut vis_mask = 0_u8;
                if Self::are_teams_hostile(TeamId(0), u.team)
                    && self.fog.unit_visibility_with_id(
                        TeamId(0),
                        u.id,
                        u.team,
                        u.pos,
                        u.is_stealth,
                        u.is_submerged,
                    ) == UnitVisibility::Visible
                {
                    vis_mask |= 1;
                }
                if Self::are_teams_hostile(TeamId(1), u.team)
                    && self.fog.unit_visibility_with_id(
                        TeamId(1),
                        u.id,
                        u.team,
                        u.pos,
                        u.is_stealth,
                        u.is_submerged,
                    ) == UnitVisibility::Visible
                {
                    vis_mask |= 2;
                }
                if vis_mask == 0 {
                    continue;
                }

                let Some((radius_tiles, tile, g16, a16, n16)) =
                    self.extract_unit_threat(u, unit_tile_is_one)
                else {
                    continue;
                };

                for (t_idx, b) in bounds.iter_mut().enumerate() {
                    if (vis_mask & (1 << t_idx)) == 0 {
                        continue;
                    }
                    if u.is_structure {
                        let dst = if t_idx == 0 {
                            &mut threats0
                        } else {
                            &mut threats1
                        };
                        dst.push(ThreatSource {
                            pos: tile,
                            radius_tiles,
                            ground_dps: g16,
                            air_dps: a16,
                            naval_dps: n16,
                        });
                    } else {
                        let cl_col_i32 = tile.x >> THREAT_CLUSTER_SHIFT;
                        let cl_row_i32 = tile.y >> THREAT_CLUSTER_SHIFT;
                        if let (Ok(cx), Ok(cy)) =
                            (usize::try_from(cl_col_i32), usize::try_from(cl_row_i32))
                            && cx < cluster_cols
                            && cy < cluster_rows
                        {
                            let slot_idx = t_idx * cluster_len + cx * cluster_rows + cy;
                            if let Some(slot) = flat_clusters.get_mut(slot_idx) {
                                if let Some(existing) = slot.as_mut() {
                                    existing.radius_tiles = existing.radius_tiles.max(radius_tiles);
                                    existing.ground_dps = existing.ground_dps.saturating_add(g16);
                                    existing.air_dps = existing.air_dps.saturating_add(a16);
                                    existing.naval_dps = existing.naval_dps.saturating_add(n16);
                                } else {
                                    *slot = Some(ThreatSource {
                                        pos: tile,
                                        radius_tiles,
                                        ground_dps: g16,
                                        air_dps: a16,
                                        naval_dps: n16,
                                    });
                                    if cx < b.0 {
                                        b.0 = cx;
                                    }
                                    if cx > b.1 {
                                        b.1 = cx;
                                    }
                                    if cy < b.2 {
                                        b.2 = cy;
                                    }
                                    if cy > b.3 {
                                        b.3 = cy;
                                    }
                                }
                            }
                        } else {
                            let ov = if t_idx == 0 {
                                &mut overflow0
                            } else {
                                &mut overflow1
                            };
                            ov.entry((cl_col_i32, cl_row_i32))
                                .and_modify(|existing| {
                                    existing.radius_tiles = existing.radius_tiles.max(radius_tiles);
                                    existing.ground_dps = existing.ground_dps.saturating_add(g16);
                                    existing.air_dps = existing.air_dps.saturating_add(a16);
                                    existing.naval_dps = existing.naval_dps.saturating_add(n16);
                                })
                                .or_insert(ThreatSource {
                                    pos: tile,
                                    radius_tiles,
                                    ground_dps: g16,
                                    air_dps: a16,
                                    naval_dps: n16,
                                });
                        }
                    }
                }
            }

            for (team_idx, (threats_ref, overflow_ref)) in [
                (&mut threats0, &mut overflow0),
                (&mut threats1, &mut overflow1),
            ]
            .into_iter()
            .enumerate()
            {
                let (col_lo, col_hi, row_lo, row_hi) = bounds[team_idx];
                let base_off = team_idx * cluster_len;
                if overflow_ref.is_empty() {
                    if col_lo <= col_hi && row_lo <= row_hi {
                        for cx in col_lo..=col_hi {
                            let col_base = base_off + cx * cluster_rows;
                            for cy in row_lo..=row_hi {
                                if let Some(slot) = flat_clusters.get_mut(col_base + cy)
                                    && let Some(src) = slot.take()
                                    && threats_ref.len() < 128
                                {
                                    threats_ref.push(src);
                                }
                            }
                        }
                    }
                } else {
                    if col_lo <= col_hi && row_lo <= row_hi {
                        for cx in col_lo..=col_hi {
                            let col_base = base_off + cx * cluster_rows;
                            for cy in row_lo..=row_hi {
                                if let Some(slot) = flat_clusters.get_mut(col_base + cy)
                                    && let Some(src) = slot.take()
                                {
                                    overflow_ref.insert(
                                        (
                                            i32::try_from(cx).unwrap_or(0),
                                            i32::try_from(cy).unwrap_or(0),
                                        ),
                                        src,
                                    );
                                }
                            }
                        }
                    }
                    for src in overflow_ref.values() {
                        if threats_ref.len() >= 128 {
                            break;
                        }
                        threats_ref.push(*src);
                    }
                }
                let death_heat = self
                    .pending_death_heat
                    .get_mut(team_idx)
                    .map(core::mem::take)
                    .unwrap_or_default();
                let Ok(team_byte) = u8::try_from(team_idx) else {
                    continue;
                };
                if !threats_ref.is_empty() || !death_heat.is_empty() || self.tick.0 > 0 {
                    self.pathing
                        .update_danger_map(TeamId(team_byte), threats_ref, &death_heat);
                }
            }
            self.scratch_danger_clusters = flat_clusters;
            self.scratch_danger_threats = threats0;
            self.scratch_danger_threats1 = threats1;
            return;
        }

        let mut flat_clusters = core::mem::take(&mut self.scratch_danger_clusters);
        if flat_clusters.len() != cluster_len {
            flat_clusters.resize(cluster_len, None);
        }
        let mut threats = core::mem::take(&mut self.scratch_danger_threats);
        let mut overflow_clusters: BTreeMap<(i32, i32), ThreatSource> = BTreeMap::new();

        for team_idx in 0..team_count {
            let Ok(team_byte) = u8::try_from(team_idx) else {
                continue;
            };
            let team = TeamId(team_byte);
            threats.clear();
            overflow_clusters.clear();
            let mut col_lo = usize::MAX;
            let mut col_hi = 0_usize;
            let mut row_lo = usize::MAX;
            let mut row_hi = 0_usize;

            for u in self.units.dense_slice() {
                if !Self::are_teams_hostile(team, u.team)
                    || u.under_construction
                    || u.is_embarked()
                    || u.turrets.is_empty()
                {
                    continue;
                }
                let vis = self.fog.unit_visibility_with_id(
                    team,
                    u.id,
                    u.team,
                    u.pos,
                    u.is_stealth,
                    u.is_submerged,
                );
                if vis != UnitVisibility::Visible {
                    continue;
                }

                let Some((radius_tiles, tile, g16, a16, n16)) =
                    self.extract_unit_threat(u, unit_tile_is_one)
                else {
                    continue;
                };

                if u.is_structure {
                    threats.push(ThreatSource {
                        pos: tile,
                        radius_tiles,
                        ground_dps: g16,
                        air_dps: a16,
                        naval_dps: n16,
                    });
                } else {
                    let cl_col_i32 = tile.x >> THREAT_CLUSTER_SHIFT;
                    let cl_row_i32 = tile.y >> THREAT_CLUSTER_SHIFT;
                    if let (Ok(cx), Ok(cy)) =
                        (usize::try_from(cl_col_i32), usize::try_from(cl_row_i32))
                        && cx < cluster_cols
                        && cy < cluster_rows
                    {
                        // Store in column-major order `(cx * cluster_rows + cy)` so scanning
                        // `cx` outer, `cy` inner matches `BTreeMap<(i32, i32), _>` order identically!
                        let slot_idx = cx * cluster_rows + cy;
                        if let Some(slot) = flat_clusters.get_mut(slot_idx) {
                            if let Some(existing) = slot.as_mut() {
                                existing.radius_tiles = existing.radius_tiles.max(radius_tiles);
                                existing.ground_dps = existing.ground_dps.saturating_add(g16);
                                existing.air_dps = existing.air_dps.saturating_add(a16);
                                existing.naval_dps = existing.naval_dps.saturating_add(n16);
                            } else {
                                *slot = Some(ThreatSource {
                                    pos: tile,
                                    radius_tiles,
                                    ground_dps: g16,
                                    air_dps: a16,
                                    naval_dps: n16,
                                });
                                if cx < col_lo {
                                    col_lo = cx;
                                }
                                if cx > col_hi {
                                    col_hi = cx;
                                }
                                if cy < row_lo {
                                    row_lo = cy;
                                }
                                if cy > row_hi {
                                    row_hi = cy;
                                }
                            }
                        }
                    } else {
                        overflow_clusters
                            .entry((cl_col_i32, cl_row_i32))
                            .and_modify(|existing| {
                                existing.radius_tiles = existing.radius_tiles.max(radius_tiles);
                                existing.ground_dps = existing.ground_dps.saturating_add(g16);
                                existing.air_dps = existing.air_dps.saturating_add(a16);
                                existing.naval_dps = existing.naval_dps.saturating_add(n16);
                            })
                            .or_insert(ThreatSource {
                                pos: tile,
                                radius_tiles,
                                ground_dps: g16,
                                air_dps: a16,
                                naval_dps: n16,
                            });
                    }
                }
            }

            if overflow_clusters.is_empty() {
                if col_lo <= col_hi && row_lo <= row_hi {
                    for cx in col_lo..=col_hi {
                        let col_base = cx * cluster_rows;
                        for cy in row_lo..=row_hi {
                            if let Some(slot) = flat_clusters.get_mut(col_base + cy)
                                && let Some(src) = slot.take()
                                && threats.len() < 128
                            {
                                threats.push(src);
                            }
                        }
                    }
                }
            } else {
                // Rare out-of-bounds unit fallback: merge flat grid into `overflow_clusters` in exact key order.
                if col_lo <= col_hi && row_lo <= row_hi {
                    for cx in col_lo..=col_hi {
                        let col_base = cx * cluster_rows;
                        for cy in row_lo..=row_hi {
                            if let Some(slot) = flat_clusters.get_mut(col_base + cy)
                                && let Some(src) = slot.take()
                            {
                                overflow_clusters.insert(
                                    (
                                        i32::try_from(cx).unwrap_or(0),
                                        i32::try_from(cy).unwrap_or(0),
                                    ),
                                    src,
                                );
                            }
                        }
                    }
                }
                for src in overflow_clusters.values() {
                    if threats.len() >= 128 {
                        break;
                    }
                    threats.push(*src);
                }
            }

            let death_heat = self
                .pending_death_heat
                .get_mut(team_idx)
                .map(core::mem::take)
                .unwrap_or_default();

            if !threats.is_empty() || !death_heat.is_empty() || self.tick.0 > 0 {
                self.pathing.update_danger_map(team, &threats, &death_heat);
            }
        }
        self.scratch_danger_clusters = flat_clusters;
        self.scratch_danger_threats = threats;
    }

    /// Advances all mobile units across all 5 `MoveDomain`s with per-unit acceleration,
    /// deceleration, hover inertial drift, turn-before-move, fixed-wing banking/orbiting,
    /// soft separation + bridge anti-deadlock, executes transport embark/unload, and updates
    /// hierarchical turret world transforms with zero per-unit heap allocations.
    #[expect(
        clippy::too_many_lines,
        reason = "hot-path movement loop fuses pathing, physics, separation, terrain slide, and altitude updates"
    )]
    pub(crate) fn tick_movement(
        &mut self,
        events: &mut TickEvents,
        multi_unit_leaders_precomputed: bool,
    ) {
        let mut embarks = core::mem::take(&mut self.tick_scratch.embarks);
        embarks.clear();
        if !self.recent_transport_exits.is_empty() {
            // PXC010: Keep newly-ejected passengers suppressed through their 45th contact pass
            // by pruning entries that already spent their final (`ticks == 0`) pass last tick.
            self.recent_transport_exits.retain_mut(|(pid, _, ticks)| {
                if *ticks == 0 || self.units.get(*pid).is_none() {
                    return false;
                }
                *ticks = ticks.saturating_sub(1);
                true
            });
        }
        let mut unloads = core::mem::take(&mut self.tick_scratch.unloads);
        unloads.clear();
        let mut moved_transports = core::mem::take(&mut self.tick_scratch.moved_transports);
        moved_transports.clear();
        let mut air_neighbors = core::mem::take(&mut self.scratch_air_neighbors);
        air_neighbors.clear();
        let mut solver = core::mem::take(&mut self.scratch_classic_solver);
        // In-place builds finish at their site. Their first movement update
        // is next tick, unlike units launched by a separate producer.
        let completed_sites: BTreeSet<_> = if events.production_completed.is_empty() {
            BTreeSet::new()
        } else {
            events
                .production_completed
                .iter()
                .filter(|event| !event.is_upgrade && event.producer == event.unit)
                .map(|event| event.unit)
                .collect()
        };

        // Collect multi-unit squad leaders once per tick in O(N) using a reusable flat index bitset.
        let mut multi_unit_leaders = core::mem::take(&mut self.scratch_multi_unit_leaders);
        if !multi_unit_leaders_precomputed {
            multi_unit_leaders.fill(false);
            for p in self.units.dense_slice() {
                if let Some(lid) = p.order.leader()
                    && lid != p.id
                    && !p.under_construction
                    && !p.is_embarked()
                    && p.is_alive_hp()
                {
                    let l_idx = lid.index as usize;
                    if l_idx >= multi_unit_leaders.len() {
                        multi_unit_leaders.resize(l_idx.saturating_add(1), false);
                    }
                    multi_unit_leaders[l_idx] = true;
                }
            }
        }

        // Precompute compact 128-byte `32x32` (`4x4`-tile) fog+shooter visibility bitmasks and
        // pre-intersected visible-enemy masks for teams 0..2 once per tick.
        let mut vis_4x4_masks: [[u64; 16]; 2] = [[0; 16]; 2];
        let mut vis_4x4_valid = [false; 2];
        let mut vis_enemy_masks: [Option<crate::spatial::VisibleEnemyMask>; 2] = [None, None];
        if self.passive_requires_sight() {
            for t in 0..2_usize {
                if t < self.team_credits.len() {
                    #[expect(clippy::cast_possible_truncation, reason = "t is 0 or 1")]
                    let tid = TeamId(t as u8);
                    vis_4x4_valid[t] =
                        self.fog
                            .build_visible_4x4_mask(tid, &self.units, &mut vis_4x4_masks[t]);
                    if vis_4x4_valid[t] {
                        vis_enemy_masks[t] = self
                            .spatial
                            .build_visible_enemy_mask(tid, &vis_4x4_masks[t]);
                    }
                }
            }
        }
        let unit_count = self.units.len();
        let mut aggro_candidates = core::mem::take(&mut self.tick_scratch.aggro_candidates);
        aggro_candidates.clear();
        for dense_idx in 0..unit_count {
            let Some(unit_id) = self.units.dense_keys().get(dense_idx).copied() else {
                continue;
            };
            let Some((
                unit_type,
                team,
                pos,
                vel,
                heading,
                altitude,
                move_domain,
                move_speed,
                turn_rate,
                radius,
                is_structure,
                under_construction,
                is_embarked,
                is_submerged,
                submerge_depth,
                submerge_target,
                stance,
                anchor_pos,
                bank_angle_q8,
                orbit_dir,
                afterburner_ticks,
            )) = self.units.get_dense(dense_idx).map(|u| {
                (
                    u.unit_type,
                    u.team,
                    u.pos,
                    u.vel,
                    u.heading,
                    u.altitude,
                    u.move_domain,
                    u.move_speed,
                    u.turn_rate_per_tick,
                    u.radius,
                    u.is_structure,
                    u.under_construction,
                    u.is_embarked(),
                    u.is_submerged,
                    u.submerge_depth,
                    u.submerge_target,
                    u.stance,
                    u.anchor_pos,
                    u.bank_angle_q8,
                    u.orbit_dir,
                    u.afterburner_ticks,
                )
            })
            else {
                continue;
            };

            let u = &mut self.units.dense_slice_mut()[dense_idx];
            let plan_exit_route = u.exit_grace_ticks == 1;
            u.exit_grace_ticks = u.exit_grace_ticks.saturating_sub(1);
            let free_exit = u.exit_grace_ticks != 0;
            let action_move_locked = u.action_move_locked;
            if is_embarked {
                continue;
            }
            let pending = if action_move_locked {
                let _ = core::mem::take(&mut u.pending_sep_disp);
                Vec2Fx::ZERO
            } else {
                core::mem::take(&mut u.pending_sep_disp)
            };
            let mut motion = u.motion;
            let (mut aged_near_goal, arrived) =
                if !under_construction && !is_structure && !action_move_locked {
                    age_approach(u, &self.map)
                } else {
                    (false, false)
                };
            if arrived {
                // M14/P2CM-012: Evaluate Move completion against the active explicit waypoint;
                // advance just that leg on multi-waypoint orders instead of popping the whole order.
                let pop_order = match &mut self.units.dense_slice_mut()[dense_idx].order {
                    UnitOrder::Move {
                        waypoints,
                        waypoint_idx,
                        ..
                    } => {
                        if *waypoint_idx + 1 < waypoints.len() {
                            waypoints.drain(0..=*waypoint_idx);
                            *waypoint_idx = 0;
                            let u_mut = &mut self.units.dense_slice_mut()[dense_idx];
                            u_mut.near_goal_ticks = 0;
                            u_mut.leg_ticks = 0;
                            aged_near_goal = false;
                            false
                        } else {
                            true
                        }
                    }
                    _ => false,
                };
                if pop_order {
                    self.advance_unit_order_queue(unit_id);
                }
            }
            if is_structure
                || under_construction
                || completed_sites.contains(&unit_id)
                || move_speed <= Fixed::ZERO
            {
                if let Some(u) = self.units.get_dense_mut(dense_idx) {
                    u.prev_pos = u.pos;
                    u.vel = Vec2Fx::ZERO;
                    u.bank_angle_q8 = 0;
                }
                if !under_construction
                    && !completed_sites.contains(&unit_id)
                    && let Some((alive, deploying, unloading_active, unload_dest)) =
                        self.units.get_dense(dense_idx).map(|u| {
                            (
                                u.is_alive_hp(),
                                u.deploy_transition_ticks != 0,
                                u.unloading_active,
                                match u.order {
                                    UnitOrder::UnloadAt { destination } => Some(destination),
                                    _ => None,
                                },
                            )
                        })
                    && alive
                    && !deploying
                {
                    if let Some(dest) = unload_dest {
                        let unload_dist = self
                            .map
                            .tile_size
                            .saturating_mul(Fixed::from_ratio(3, 4))
                            .max(radius)
                            .saturating_add(Fixed::ONE);
                        if is_structure || unloading_active || pos.distance(dest) <= unload_dist {
                            unloads.push(unit_id);
                        }
                    } else if unloading_active {
                        unloads.push(unit_id);
                    }
                }
                continue;
            }

            let (
                accel_per_sec,
                decel_per_sec,
                lateral_drag_q8,
                turn_before_move,
                is_fixed_wing,
                is_bomber_overflight,
                cruise_altitude,
                min_airspeed_ratio_q8,
                is_transport,
                is_builder_role,
                is_fixed_firing,
                over_cliff,
                can_submerge,
                submerged_only,
                water_move_speed,
                submerged_move_speed,
                water_turn_rate_per_tick,
                submerged_turn_rate_per_tick,
                has_restricted_hull_arc,
                requires_liftoff_before_move,
                land_on_ground,
                starts_landed_over_land,
                dive_model,
                steering_model,
            ) = {
                let p = self.profile_for(unit_type);
                (
                    p.accel_per_sec,
                    p.decel_per_sec,
                    p.lateral_drag_q8,
                    p.turn_before_move,
                    p.is_fixed_wing,
                    p.is_bomber_overflight,
                    p.cruise_altitude,
                    p.min_airspeed_ratio_q8,
                    p.role == UnitRole::Transport || p.transport_capacity > 0,
                    p.role == UnitRole::Builder,
                    p.is_fixed_firing,
                    p.over_cliff,
                    p.can_submerge,
                    p.submerged_only,
                    p.water_move_speed,
                    p.submerged_move_speed,
                    p.water_turn_rate_per_tick,
                    p.submerged_turn_rate_per_tick,
                    p.turrets
                        .first()
                        .is_some_and(|t| t.max_traverse_half < 16_384),
                    p.requires_liftoff_before_move,
                    p.land_on_ground,
                    p.starts_landed_over_land,
                    p.dive_model,
                    p.steering_model,
                )
            };
            let is_nautilus_dive = dive_model == DiveModel::Nautilus;
            let is_attack_submarine = dive_model == DiveModel::Submarine;
            let is_amphibious_jet = dive_model == DiveModel::AmphibiousJet;
            let low_landing = move_domain == MoveDomain::Air && starts_landed_over_land;
            let sliding_aircraft =
                move_domain == MoveDomain::Air && steering_model == SteeringModel::SlidingAircraft;

            let current_order = &self.units.dense_slice()[dense_idx].order;
            let work_order = matches!(
                current_order,
                UnitOrder::BuildBlueprint { .. }
                    | UnitOrder::Repair { .. }
                    | UnitOrder::Build { .. }
                    | UnitOrder::Reclaim { .. }
            );
            let air_construction =
                sliding_aircraft && matches!(current_order, UnitOrder::BuildBlueprint { .. });
            let vertical_state_packed = self
                .units
                .get_dense(dense_idx)
                .map_or(0_u32, |u| u.laser_recharge);
            let nautilus_state = if is_nautilus_dive {
                Some(decode_nautilus_vertical_state(
                    vertical_state_packed,
                    is_submerged,
                ))
            } else {
                None
            };
            let nautilus_sub_form = nautilus_state.is_some_and(|s| s.sub_form);
            let nautilus_submerge_locked =
                nautilus_state.is_some_and(|s| s.conv_timer > 0) || action_move_locked;

            // Submerged (or actively diving) amphibious aircraft (`amphibious_jet`) and submerged
            // Nautilus (`P2CM-016`) behave as naval submarines confined strictly to water tiles.
            let effective_move_domain = if ((is_submerged || submerge_target)
                && move_domain == MoveDomain::Air)
                || (is_nautilus_dive && nautilus_sub_form)
            {
                MoveDomain::Naval
            } else {
                move_domain
            };
            let over_cliff = over_cliff && !(is_nautilus_dive && nautilus_sub_form);
            let airborne_fixed_wing = effective_move_domain == MoveDomain::Air
                && is_fixed_wing
                && !is_submerged
                && !submerge_target;

            let cur_tile = self.map.clamp_tile(self.map.world_to_tile(pos));
            let cur_tile_idx = self.map.tile_index(cur_tile);
            let cur_terrain = cur_tile_idx
                .and_then(|idx| self.map.tiles.get(idx).copied())
                .unwrap_or(TerrainKind::IndustrialFloor);
            let use_submerged_speed = if is_nautilus_dive {
                nautilus_sub_form
            } else {
                is_submerged
            };
            let domain_speed = if use_submerged_speed {
                submerged_move_speed.unwrap_or(move_speed)
            } else if is_water_terrain(cur_terrain) {
                water_move_speed.unwrap_or(move_speed)
            } else {
                move_speed
            };
            let turn_rate = if afterburner_ticks > 0 {
                turn_rate
            } else if is_submerged {
                submerged_turn_rate_per_tick.unwrap_or(turn_rate)
            } else if is_water_terrain(cur_terrain) {
                water_turn_rate_per_tick.unwrap_or(turn_rate)
            } else {
                turn_rate
            };
            // Stock physical movement uses the active form's speed directly with no road,
            // wetland, shallow-water, or minimum-speed distortions (`M09`, `M11`, `M12`).
            let effective_max_speed = domain_speed;

            // The active ability has already set the unit's speed and turn rate.
            let (accel_per_sec, decel_per_sec) = if afterburner_ticks > 0 {
                let ab_accel = effective_max_speed.saturating_mul(Fixed::from_ratio(39, 5));
                (ab_accel, ab_accel)
            } else {
                (accel_per_sec, decel_per_sec)
            };

            // Tick bomber post-drop overflight timer; independent untargeted unload
            // (`A0059`/`A0063`/`A0067`) runs concurrently with travel.
            if let Some(u) = self.units.get_dense_mut(dense_idx) {
                if u.bomber_overflight_ticks > 0 {
                    u.bomber_overflight_ticks = u.bomber_overflight_ticks.saturating_sub(1);
                }
                if u.unloading_active && !matches!(u.order, UnitOrder::UnloadAt { .. }) {
                    unloads.push(unit_id);
                }
            }

            // Detect air transport landing descent at its unload zone (descend to `< 4/35`
            // of cruise altitude while stationary before disembarking 1 passenger every 30 ticks).
            let descending_for_unload = effective_move_domain == MoveDomain::Air
                && is_transport
                && self
                    .units
                    .get_dense(dense_idx)
                    .and_then(|u| match u.order {
                        UnitOrder::UnloadAt { destination } => Some(destination),
                        _ if u.unloading_active && u.vel == Vec2Fx::ZERO => Some(pos),
                        _ => None,
                    })
                    .is_some_and(|destination| {
                        let unload_r = self
                            .map
                            .tile_size
                            .saturating_mul(Fixed::from_ratio(3, 4))
                            .max(radius)
                            .saturating_add(Fixed::ONE);
                        let exit = self.effective_cargo_exit(unit_type);
                        pos.distance(destination) <= unload_r
                            && self
                                .unload_terrain_permits(&self.units.dense_slice()[dense_idx], exit)
                    });

            // Compute desired navigation target + shared squad flowfield goal without cloning.
            let u = &self.units.dense_slice()[dense_idx];
            let factory_exit = u.exit_producer.is_some() && move_domain == MoveDomain::Land;
            let air_exit = u.exit_producer.is_some() && move_domain == MoveDomain::Air;
            let boarding = matches!(u.order, UnitOrder::BoardTransport { .. });
            let course = !factory_exit
                && !air_exit
                && self.has_drive_course(u, effective_move_domain, over_cliff);
            let coasting = matches!(u.order, UnitOrder::Idle) && vel != Vec2Fx::ZERO;
            let patrol =
                matches!(&u.order, UnitOrder::Patrol { waypoints, .. } if waypoints.len() == 1);
            let nav = if course {
                self.drive_move_goal(
                    dense_idx,
                    effective_move_domain,
                    over_cliff,
                    &mut solver,
                    &multi_unit_leaders,
                )
            } else if factory_exit {
                self.factory_exit_goal(dense_idx, over_cliff, &mut solver)
            } else if effective_move_domain == MoveDomain::Land
                && matches!(
                    self.units.dense_slice()[dense_idx].order,
                    UnitOrder::Move {
                        order_id: Some(_),
                        policy: RoutePolicy::Direct,
                        ..
                    }
                )
                && self
                    .pathing
                    .is_tile_passable_ext(cur_tile, MoveDomain::Land, over_cliff)
            {
                self.classic_move_goal(
                    dense_idx,
                    MoveDomain::Land,
                    over_cliff,
                    &mut solver,
                    &multi_unit_leaders,
                )
            } else {
                self.compute_navigation_goal(
                    dense_idx,
                    unit_id,
                    team,
                    pos,
                    radius,
                    effective_move_domain,
                    over_cliff,
                    stance,
                    aged_near_goal,
                    airborne_fixed_wing,
                    is_bomber_overflight,
                    has_restricted_hull_arc,
                    is_transport,
                    orbit_dir,
                    &mut embarks,
                    &mut unloads,
                    &mut solver,
                    &vis_4x4_masks,
                    vis_4x4_valid,
                    &vis_enemy_masks,
                    &mut aggro_candidates,
                )
            };
            if let Some(u) = self.units.get_dense_mut(dense_idx) {
                u.had_prev_move_req = nav.is_some();
                u.guard_moving = nav.is_some();
                // P4CM-004: Patrol travel and `continue_gathering` Reclaim auto-chains clear
                // solo reverse-gear eligibility (`reclaim_order_ticks == 0` after `tick_economy`
                // uniquely identifies an auto-chain reset vs fresh player Reclaim commands).
                if matches!(u.order, UnitOrder::Patrol { .. })
                    || (matches!(u.order, UnitOrder::Reclaim { .. }) && u.reclaim_order_ticks == 0)
                {
                    u.formation_leader_reverse_ok = false;
                }
            }

            // Air ground-landing retention (`flying_fortress` / `dropship`): automatically descend
            // and remain landed while idle or unloading over passable non-water land, lifting off
            // only when given a movement/combat order or positioned over water.
            let lift = (move_domain == MoveDomain::Air)
                .then(|| self.effective_lift(unit_type))
                .flatten();
            let want_land_on_ground = effective_move_domain == MoveDomain::Air
                && lift.is_none()
                && (land_on_ground || low_landing)
                && !is_submerged
                && !descending_for_unload
                && nav.is_none()
                && !self.is_water_or_under_bridge_at(pos)
                && self.is_pos_passable_ext(pos, MoveDomain::Land, false);
            let descending = descending_for_unload || want_land_on_ground;

            // Landing aircraft accelerate along the departure bearing and
            // coast after the final waypoint, even during descent.
            let air_throttle = (low_landing || lift.is_some_and(|rules| rules.only_idle))
                && (air_exit || (motion.throttle != 0 && nav.is_none()));
            let liftoff_threshold = match lift {
                Some(r) => crate::pixel::tiles(r.move_height),
                None => cruise_altitude.saturating_mul(Fixed::from_ratio(3, 7)),
            };
            let climbing_liftoff = effective_move_domain == MoveDomain::Air
                && requires_liftoff_before_move
                && !is_submerged
                && !descending
                && nav.is_some()
                && liftoff_threshold > Fixed::ZERO
                && cruise_altitude > Fixed::ZERO
                && altitude < liftoff_threshold;
            let awaiting_liftoff =
                climbing_liftoff && (!low_landing || lift.is_some_and(|r| r.move_height > 0.0));

            let use_unified_kinematics = !(factory_exit || air_exit || nautilus_submerge_locked);

            // Sample steering direction from `@pathing::PathingEngine` shared squad flowfields.
            // Unified kinematics on direct/air targets steers directly from `goal.precise_target`
            // without needing fixed-point `desired_vel` normalization or approach throttling.
            let steer_directly_in_kinematics = use_unified_kinematics
                && !awaiting_liftoff
                && !descending
                && nav.is_some_and(|g| {
                    free_exit
                        || g.direct_terminal_steer
                        || effective_move_domain == MoveDomain::Air
                        || cur_tile == self.map.clamp_tile(self.map.world_to_tile(g.flow_goal))
                });
            let mut desired_vel = if steer_directly_in_kinematics {
                Vec2Fx::ZERO
            } else if let Some(goal) = nav {
                let dir = if (free_exit || goal.direct_terminal_steer)
                    && goal.policy != RoutePolicy::HoldSafe
                {
                    vec_normalized_or_zero(goal.precise_target - pos)
                } else {
                    let goal_tile = self.map.clamp_tile(self.map.world_to_tile(goal.flow_goal));
                    if cur_tile == goal_tile && goal.policy != RoutePolicy::HoldSafe {
                        vec_normalized_or_zero(goal.precise_target - pos)
                    } else if goal.policy.is_direct()
                        && (goal.is_aggro_chase
                            || cur_tile
                                .x
                                .abs_diff(goal_tile.x)
                                .max(cur_tile.y.abs_diff(goal_tile.y))
                                <= 24)
                        && (self
                            .pathing
                            .is_domain_uniformly_passable(effective_move_domain, over_cliff)
                            || self.is_grid_line_passable_ext(
                                cur_tile,
                                goal_tile,
                                effective_move_domain,
                                over_cliff,
                            ))
                    {
                        // Fast zero-Dijkstra direct line-of-sight steering when the path to a
                        // nearby target or aggro enemy is completely clear of obstacles.
                        vec_normalized_or_zero(goal.precise_target - pos)
                    } else {
                        // Obstacle-blocked aggro chases toward adjacent enemy tiles across a river
                        // or cliff share the same bridge/detour macro flowfield; coalesce blocked
                        // aggro flow goals to a connected 8x8 (or 4x4 fallback) macro center so
                        // FlowFieldCache stays hot instead of thrashing 100+ single-unit Dijkstras.
                        let flow_goal_tile = if goal.is_aggro_chase
                            && goal.policy.is_direct()
                            && cur_tile
                                .x
                                .abs_diff(goal_tile.x)
                                .max(cur_tile.y.abs_diff(goal_tile.y))
                                > 2
                        {
                            let snap8 = self.map.clamp_tile(TilePos::new(
                                (goal_tile.x & !7) + 4,
                                (goal_tile.y & !7) + 4,
                            ));
                            if self.pathing.are_tiles_connected_ext(
                                snap8,
                                goal_tile,
                                effective_move_domain,
                                over_cliff,
                            ) == Some(true)
                            {
                                snap8
                            } else {
                                let snap4 = self.map.clamp_tile(TilePos::new(
                                    (goal_tile.x & !3) + 2,
                                    (goal_tile.y & !3) + 2,
                                ));
                                if self.pathing.are_tiles_connected_ext(
                                    snap4,
                                    goal_tile,
                                    effective_move_domain,
                                    over_cliff,
                                ) == Some(true)
                                {
                                    snap4
                                } else {
                                    goal_tile
                                }
                            }
                        } else {
                            goal_tile
                        };
                        let sampled = self.pathing.sample_flow_unit_dir_ext(
                            effective_move_domain,
                            team,
                            pos,
                            flow_goal_tile,
                            goal.policy,
                            over_cliff,
                        );
                        if sampled == Vec2Fx::ZERO && effective_move_domain == MoveDomain::Air {
                            vec_normalized_or_zero(goal.precise_target - pos)
                        } else if sampled == Vec2Fx::ZERO
                            && goal.policy != RoutePolicy::HoldSafe
                            && self
                                .units
                                .get_dense(dense_idx)
                                .is_some_and(|u| matches!(u.order, UnitOrder::UnloadAt { .. }))
                        {
                            // Non-air transport hit a zero-flow unreachable destination (`RC1280`):
                            // never drop while moving or bypass configured exit rules/interval;
                            // brake cleanly until stationary and share the exact water/altitude/interval
                            // gates with normal `UnloadAt`.
                            unloads.push(unit_id);
                            Vec2Fx::ZERO
                        } else if sampled == Vec2Fx::ZERO
                            && !goal.is_aggro_chase
                            && goal.policy != RoutePolicy::HoldSafe
                            && !self.pathing.is_tile_passable_ext(
                                goal_tile,
                                effective_move_domain,
                                over_cliff,
                            )
                        {
                            if self.units.get_dense(dense_idx).is_some_and(|u| {
                                matches!(
                                    u.order,
                                    UnitOrder::Move { .. } | UnitOrder::AttackMove { .. }
                                )
                            }) {
                                // Arrived at the nearest passable shore/edge tile for an impassable Move goal.
                                self.advance_unit_order_queue(unit_id);
                            } else if let Some(u) = self.units.get_dense_mut(dense_idx)
                                && let UnitOrder::Patrol {
                                    waypoints,
                                    waypoint_idx,
                                } = &mut u.order
                                && waypoints.len() > 1
                            {
                                // Patrol waypoint became obstructed (e.g. building constructed on it):
                                // advance to the next patrol waypoint instead of freezing forever.
                                *waypoint_idx = (*waypoint_idx + 1) % waypoints.len();
                            }
                            Vec2Fx::ZERO
                        } else {
                            sampled
                        }
                    }
                };
                let goal_speed = if !airborne_fixed_wing
                    && (goal.is_terminal_waypoint || goal.approach_kind != ApproachKind::Single)
                    && goal.policy != RoutePolicy::HoldSafe
                {
                    // Fixed-point px^2 arrival throttle bands:
                    // base throttle 1.0, group/follow adjustments, zero inside 3 px
                    // (d^2 < 9 px^2), low-decel halving inside 324 / 169 px^2, and fast-unit
                    // caps inside 324 / 81 px^2.
                    let braking_pos =
                        if (sliding_aircraft && !air_construction) || afterburner_ticks > 0 {
                            pos + preview_travel(&self.units.dense_slice()[dense_idx])
                        } else {
                            pos
                        };
                    let d_sq_tiles_q32 = braking_pos.distance_sq_raw(goal.precise_target);
                    let throttle = terminal_approach_throttle(
                        d_sq_tiles_q32,
                        effective_max_speed,
                        decel_per_sec,
                        goal.approach_kind,
                        goal.is_terminal_waypoint,
                    );
                    effective_max_speed.saturating_mul(throttle)
                } else {
                    effective_max_speed
                };
                dir.scale(goal_speed)
            } else {
                Vec2Fx::ZERO
            };

            if nautilus_submerge_locked {
                desired_vel = Vec2Fx::ZERO;
            }

            let hover_for_unload = nav.is_some_and(|g| g.hover_for_unload);
            if awaiting_liftoff || descending {
                desired_vel = Vec2Fx::ZERO;
            }

            // Air steering uses velocity. Surface contacts are resolved after integration.
            // Mid-dive `amphibious_jet` stays on the air separation layer while still airborne
            // (`altitude > Fixed::ONE`) so surface ships underneath do not shove it mid-descent.
            let mut idle_sep_push = Vec2Fx::ZERO;
            let use_air_separation = effective_move_domain == MoveDomain::Air
                || (move_domain == MoveDomain::Air && altitude > Fixed::ONE);
            if use_air_separation {
                let skip_idle_air_sep =
                    desired_vel == Vec2Fx::ZERO && (is_transport || stance == Stance::HoldPosition);
                if !(skip_idle_air_sep
                    || awaiting_liftoff
                    || descending
                    || (use_unified_kinematics && nav.is_some()))
                {
                    air_neighbors.clear();
                    let sep_r = radius.saturating_mul(Fixed::from_int(3));
                    // Steer around nearby aircraft. Overlapping hulls use the
                    // same paired impulses as all other physical contacts.
                    if self.spatial.has_air_table() {
                        self.spatial
                            .for_each_air_in_radius_until(pos, sep_r, |uid, npos| {
                                if uid != unit_id
                                    && let Some(other) = self.units.get(uid)
                                    && !vec_distance_lt(pos, npos, radius + other.radius)
                                {
                                    air_neighbors.push(npos);
                                }
                                air_neighbors.len() < 8
                            });
                    } else {
                        self.spatial.for_each_in_radius_until(pos, sep_r, |node| {
                            if node.unit_id != unit_id
                                && let Some(other) = self.units.get_dense(node.dense_idx as usize)
                                && other.id == node.unit_id
                                && crate::spatial::unit_is_air_sep(other)
                                && !vec_distance_lt(pos, node.pos, radius + other.radius)
                            {
                                air_neighbors.push(node.pos);
                            }
                            air_neighbors.len() < 8
                        });
                    }
                    let sep = self.pathing.air_separation_seeded(
                        pos,
                        &air_neighbors,
                        sep_r,
                        unit_id.index,
                    );
                    if sep != Vec2Fx::ZERO {
                        let sep_vec = sep.scale(effective_max_speed.saturating_mul(Fixed::HALF));
                        if desired_vel == Vec2Fx::ZERO {
                            idle_sep_push = sep_vec.scale(Fixed::HALF);
                        } else {
                            desired_vel += sep_vec;
                        }
                    }
                }
            } else if !steer_directly_in_kinematics
                && desired_vel == Vec2Fx::ZERO
                && !self
                    .pathing
                    .is_tile_passable_ext(cur_tile, effective_move_domain, over_cliff)
                && let Some(esc) = self.pathing.escape_building_dir_at(
                    pos,
                    cur_tile,
                    effective_move_domain,
                    over_cliff,
                )
            {
                // A building may have been placed over a stationary unit.
                let gentle = effective_max_speed.saturating_mul(Fixed::HALF);
                idle_sep_push = vec_normalized_or_zero(esc).scale(gentle);
            }

            if action_move_locked {
                // T20: Locked actions zero propulsion and block push while retaining orders.
                desired_vel = Vec2Fx::ZERO;
                idle_sep_push = Vec2Fx::ZERO;
            }
            // Sliding craft steer the velocity vector directly. Their acceleration
            // is in pixels per tick squared, independent of the speed cap.
            let sliding_builder = !turn_before_move
                && ((move_domain == MoveDomain::Hover && is_builder_role)
                    || (work_order && self.work_rules_ref(unit_type).tool.is_some()));
            let clamped_desired = if steer_directly_in_kinematics || desired_vel == Vec2Fx::ZERO {
                Vec2Fx::ZERO
            } else {
                vec_clamp_length(desired_vel, effective_max_speed)
            };
            let (accel_step, decel_step, turn_rate, yaw_state, drive_input) =
                if use_unified_kinematics {
                    (Fixed::ZERO, Fixed::ZERO, turn_rate, 0_i8, None)
                } else {
                    let sliding = sliding_builder || sliding_aircraft || afterburner_ticks > 0;
                    let velocity_step = |rate: Fixed| {
                        let step = if sliding {
                            rate.saturating_div(effective_max_speed)
                                .saturating_mul(Fixed::from_ratio(141, 2000))
                        } else {
                            rate.saturating_div(Fixed::from_int(60))
                        };
                        step.max(Fixed::from_ratio(1, 256))
                    };
                    let accel_step = velocity_step(accel_per_sec);
                    let decel_step = velocity_step(decel_per_sec);

                    // Non-wing craft use the signed banking state for their yaw ramp.
                    let yaw_accel = if is_nautilus_dive {
                        if is_water_terrain(cur_terrain) { 5 } else { 20 }
                    } else if afterburner_ticks > 0 {
                        10
                    } else if sliding_aircraft {
                        4
                    } else {
                        0
                    };
                    let (turn_rate, yaw_state) = if yaw_accel > 0 && clamped_desired != Vec2Fx::ZERO
                    {
                        yaw_step(
                            heading,
                            vec_angle(clamped_desired),
                            turn_rate,
                            yaw_accel,
                            bank_angle_q8,
                            &mut motion.yaw,
                        )
                    } else {
                        (turn_rate, 0)
                    };
                    let drive_input = if air_throttle {
                        // Direct steering ends when the pad clearance expires. The
                        // newly requested route supplies its first node next update.
                        let target = nav.filter(|_| !plan_exit_route);
                        let bearing = target.map_or(heading, |goal| {
                            heading.step_toward(hull_bearing(goal.precise_target - pos), turn_rate)
                        });
                        let desired = target.map_or(0.0, |goal| {
                            if free_exit {
                                1.0
                            } else {
                                pixel::scalar(terminal_approach_throttle(
                                    pos.distance_sq_raw(goal.precise_target),
                                    effective_max_speed,
                                    decel_per_sec,
                                    goal.approach_kind,
                                    goal.is_terminal_waypoint,
                                ))
                            }
                        });
                        Some((bearing, 0, desired))
                    } else {
                        None
                    };
                    (accel_step, decel_step, turn_rate, yaw_state, drive_input)
                };
            let mut drive_travel = 0.0;
            let mut unified_step_delta: Option<Vec2Fx> = None;
            let mut unified_throttle_positive = false;
            let (next_vel, next_heading, next_bank_q8) = if use_unified_kinematics {
                // Unified stock binary32 kinematics (`M05`, `M06`, `M07`, `M08`, `M10`, `M15`, `M16`, `M23`).
                let u_ref = &self.units.dense_slice()[dense_idx];
                let mut form = self.active_motion_form(u_ref, cur_terrain, nautilus_sub_form);
                if matches!(
                    cur_terrain,
                    TerrainKind::ShallowWater | TerrainKind::DeepWater
                ) && !form.gliding
                {
                    let water_prof = self.profile_for(unit_type);
                    if water_prof.dive_model == crate::specs::DiveModel::None
                        && water_prof.over_cliff
                        && water_prof.water_move_speed.is_some()
                        && water_prof.water_turn_rate_per_tick.is_none()
                    {
                        form.turn_accel_deg = 0.2_f32;
                    }
                }
                // Preserve momentum when handing off from factory exit into unified kinematics.
                if motion.throttle == 0
                    && motion.vel_px_bits == [0, 0]
                    && vel != Vec2Fx::ZERO
                    && form.speed_px > 0.0_f32
                {
                    if form.gliding {
                        motion.vel_px_bits = [
                            (pixel::scalar(vel.x) / 3.0_f32).to_bits(),
                            (pixel::scalar(vel.y) / 3.0_f32).to_bits(),
                        ];
                    } else {
                        let spd = pixel::scalar(vec_length(vel)) / 3.0_f32;
                        motion.throttle = (spd / form.speed_px).clamp(-1.0_f32, 1.0_f32).to_bits();
                    }
                }
                let held = awaiting_liftoff || descending;
                // SC-024 / P4CM-004: Solo/single-leader units may reverse on initial Move,
                // AttackMove, BoardTransport, AttackTarget, AttackAttachment, Build,
                // BuildBlueprint, Repair, Reclaim, Guard, PickupPassenger, and UnloadAt orders.
                // Patrol travel, AttackTarget auto-retarget, Reclaim auto-chain, and multi-unit
                // followers clear/deny solo reverse eligibility.
                let (active_wp_count, is_solo_or_single_leader) = match &u_ref.order {
                    UnitOrder::Move {
                        waypoints,
                        waypoint_idx,
                        leader,
                        ..
                    }
                    | UnitOrder::AttackMove {
                        waypoints,
                        waypoint_idx,
                        leader,
                        ..
                    } => {
                        let solo = leader.is_none()
                            || (*leader == Some(unit_id)
                                && !multi_unit_leaders
                                    .get(unit_id.index as usize)
                                    .copied()
                                    .unwrap_or(false));
                        let wp_count = if !solo {
                            1
                        } else if matches!(u_ref.order, UnitOrder::Move { .. }) && *waypoint_idx > 0
                        {
                            *waypoint_idx
                        } else if let Some(&dest) = waypoints.get(*waypoint_idx) {
                            let (_, count) = steering_range(dest - pos);
                            usize::try_from(count.max(1)).unwrap_or(1)
                        } else {
                            1
                        };
                        (wp_count, solo)
                    }
                    UnitOrder::Idle | UnitOrder::Patrol { .. } => (0, false),
                    UnitOrder::BoardTransport { .. } => (1, true),
                    UnitOrder::AttackTarget { .. } | UnitOrder::AttackAttachment { .. } => {
                        let solo = u_ref.formation_leader_reverse_ok;
                        let wp_count = if !solo {
                            1
                        } else if let Some((_, ap)) = self
                            .attack_paths
                            .get(unit_id.index as usize)
                            .and_then(|entry| entry.as_ref())
                            .filter(|(id, state)| *id == unit_id && !state.nodes.is_empty())
                        {
                            ap.nodes.len()
                        } else if let Some(goal) = nav.as_ref() {
                            let (_, count) = steering_range(goal.precise_target - pos);
                            usize::try_from(count.max(1)).unwrap_or(1)
                        } else {
                            1
                        };
                        (wp_count, solo)
                    }
                    UnitOrder::Build { .. }
                    | UnitOrder::BuildBlueprint { .. }
                    | UnitOrder::Repair { .. }
                    | UnitOrder::Reclaim { .. }
                    | UnitOrder::Guard { .. }
                    | UnitOrder::PickupPassenger { .. }
                    | UnitOrder::UnloadAt { .. } => {
                        let solo = u_ref.formation_leader_reverse_ok;
                        let wp_count = if !solo {
                            1
                        } else if let Some(goal) = nav.as_ref() {
                            let (_, count) = steering_range(goal.precise_target - pos);
                            usize::try_from(count.max(1)).unwrap_or(1)
                        } else {
                            1
                        };
                        (wp_count, solo)
                    }
                };
                let (steer_target_px, is_last, kin_approach) = if held {
                    (None, true, crate::kinematics::KinematicApproach::Single)
                } else if clamped_desired == Vec2Fx::ZERO && idle_sep_push != Vec2Fx::ZERO {
                    // Trapped inside a building footprint or gentle idle air separation.
                    let cur_x = pixel::pixels(pos.x);
                    let cur_y = pixel::pixels(pos.y);
                    let dir = vec_normalized_or_zero(idle_sep_push);
                    (
                        Some((
                            cur_x + pixel::scalar(dir.x) * 100.0_f32,
                            cur_y + pixel::scalar(dir.y) * 100.0_f32,
                        )),
                        false,
                        crate::kinematics::KinematicApproach::Single,
                    )
                } else if let Some(goal) = nav {
                    let cur_x = pixel::pixels(pos.x);
                    let cur_y = pixel::pixels(pos.y);
                    let precise_steer = if patrol
                        && !goal.is_aggro_chase
                        && self.is_straight_segment_passable_ext(
                            pos,
                            goal.precise_target,
                            effective_move_domain,
                            over_cliff,
                        ) {
                        patrol_target(anchor_pos, pos, goal.precise_target)
                    } else if boarding
                        && vec_distance_lt(pos, goal.precise_target, Fixed::from_int(3))
                    {
                        self.parked_detour(u_ref, goal.precise_target, over_cliff, &mut solver)
                            .into_iter()
                            .find(|&point| {
                                !vec_distance_lt(u_ref.prev_pos, point, Fixed::from_ratio(4, 5))
                            })
                            .unwrap_or(goal.precise_target)
                    } else {
                        goal.precise_target
                    };
                    let tgt_px = if free_exit
                        || goal.direct_terminal_steer
                        || patrol
                        || boarding
                        || effective_move_domain == MoveDomain::Air
                        || cur_tile == self.map.clamp_tile(self.map.world_to_tile(goal.flow_goal))
                    {
                        (order_pixel(precise_steer.x), order_pixel(precise_steer.y))
                    } else if clamped_desired != Vec2Fx::ZERO {
                        let dir_v = vec_normalized_or_zero(clamped_desired);
                        let dist_px = pixel::pixels(vec_distance(pos, precise_steer));
                        (
                            cur_x + pixel::scalar(dir_v.x) * dist_px,
                            cur_y + pixel::scalar(dir_v.y) * dist_px,
                        )
                    } else {
                        (order_pixel(precise_steer.x), order_pixel(precise_steer.y))
                    };
                    let app = match goal.approach_kind {
                        ApproachKind::Single => crate::kinematics::KinematicApproach::Single,
                        ApproachKind::Group => crate::kinematics::KinematicApproach::Group,
                        ApproachKind::Follow => crate::kinematics::KinematicApproach::Follow,
                    };
                    let steer_is_last = if patrol {
                        precise_steer == goal.precise_target
                    } else {
                        goal.is_terminal_waypoint
                    };
                    (Some(tgt_px), steer_is_last, app)
                } else if idle_sep_push != Vec2Fx::ZERO {
                    let cur_x = pixel::pixels(pos.x);
                    let cur_y = pixel::pixels(pos.y);
                    let dir = vec_normalized_or_zero(idle_sep_push);
                    (
                        Some((
                            cur_x + pixel::scalar(dir.x) * 100.0_f32,
                            cur_y + pixel::scalar(dir.y) * 100.0_f32,
                        )),
                        false,
                        crate::kinematics::KinematicApproach::Single,
                    )
                } else {
                    (None, true, crate::kinematics::KinematicApproach::Single)
                };

                let cg_start = u_ref.signed_heading_deg();
                // SC-026: Gliding aircraft always integrate post-steer velocity so Move->Idle
                // transitions never skip velocity v(T-1).
                let use_prior_step =
                    !(factory_exit || course || coasting || air_throttle || air_construction)
                        && (move_domain == MoveDomain::Land
                            || afterburner_ticks > 0
                            || (matches!(
                                u_ref.order,
                                UnitOrder::AttackTarget { .. } | UnitOrder::AttackAttachment { .. }
                            ) && !form.gliding
                                && nav.is_some())
                            || ((sliding_builder || work_order) && nav.is_some()));
                // SC-025: Fixed-firing independent-bearing units engaged in combat keep hull aimed
                // at their combat target instead of pulling hull toward movement bearing.
                let hold_hull_for_combat =
                    is_fixed_firing && form.independent_bearing && u_ref.primary_target.is_some();
                let mut kstep = crate::kinematics::step_kinematics(
                    pos,
                    cg_start,
                    &mut motion,
                    form,
                    steer_target_px,
                    is_last,
                    kin_approach,
                    is_solo_or_single_leader,
                    active_wp_count,
                    held,
                    use_prior_step,
                    hold_hull_for_combat,
                );
                unified_throttle_positive = kstep.active_throttle_positive;
                // Stationary restricted-hull-arc chassis aiming (e.g. Artillery or nose-mount fighter facing target).
                if steer_target_px.is_none()
                    && !held
                    && has_restricted_hull_arc
                    && let Some(turret) = u_ref.turrets.first()
                    && let Some(target_id) = match u_ref.order {
                        UnitOrder::AttackTarget { target }
                        | UnitOrder::AttackAttachment { target, .. } => Some(target),
                        _ => turret
                            .target
                            .or_else(|| u_ref.turrets.iter().find_map(|t| t.target))
                            .or(u_ref.primary_target),
                    }
                    && let Some(victim) = self.units.get(target_id)
                {
                    let slot = match u_ref.order {
                        UnitOrder::AttackAttachment { slot, .. } => Some(slot),
                        _ => turret.target_slot.or(u_ref.primary_target_slot),
                    };
                    let center = victim.target_position(slot).unwrap_or(victim.pos);
                    let flight = self.weapon_profile_for(turret.weapon_id).flight_spec;
                    let aim = if flight.is_some_and(|spec| spec.vertical_speed_px > Fixed::ZERO) {
                        center + self.ground_aim_offset(u_ref, 0, victim, slot)
                    } else {
                        center
                    };
                    let aim_deg = pixel::bearing_degrees(
                        pixel::pixels(aim.x - pos.x),
                        pixel::pixels(aim.y - pos.y),
                    );
                    let (new_cg, _, _) = crate::kinematics::step_yaw_m05(
                        cg_start,
                        &mut motion,
                        form,
                        aim_deg,
                        false,
                        false,
                        false,
                    );
                    motion.signed_heading_bits = Some(new_cg.to_bits());
                    kstep.next_heading_deg = new_cg;
                }
                if kstep.reverse_edge
                    && let Some(u_mut) = self.units.get_dense_mut(dense_idx)
                {
                    // M07/REG-02: Reverse gear transition raises turret idle-recenter delay (`< 25`)
                    // without delaying active weapon firing reload.
                    for t in &mut u_mut.turrets {
                        if t.idle_recenter_ticks < 25 {
                            t.idle_recenter_ticks = 25;
                        }
                    }
                }
                unified_step_delta = Some(kstep.step_delta);
                (
                    kstep.next_vel,
                    pixel::heading_bin(kstep.next_heading_deg),
                    0,
                )
            } else if let Some((heading, yaw, desired)) = drive_input {
                let u = &self.units.dense_slice()[dense_idx];
                let top = pixel::scalar(effective_max_speed);
                let traits = self.unit_proto(unit_type).map(|proto| &proto.traits);
                let prior = if vel == Vec2Fx::ZERO {
                    0.0
                } else if motion.throttle == 0 {
                    pixel::scalar(dot_fx(vel, Vec2Fx::from_angle(u.heading))) / top
                } else {
                    f32::from_bits(motion.throttle)
                };
                let throttle = if prior < desired {
                    let accel = traits
                        .and_then(|t| t.move_acceleration)
                        .unwrap_or_else(|| pixel::scalar(accel_step) / top);
                    (prior + accel).min(desired)
                } else {
                    let brake = traits
                        .and_then(|t| t.move_deceleration)
                        .unwrap_or_else(|| pixel::scalar(decel_step) / top);
                    (prior - brake).max(desired)
                };
                motion.throttle = throttle.to_bits();
                drive_travel = (top / 3.0)
                    * if course || coasting || air_throttle {
                        throttle
                    } else {
                        prior
                    };
                let speed = pixel::fixed(top * throttle);
                (
                    scaled_direction(travel_direction(heading), speed, 1),
                    heading,
                    yaw,
                )
            } else if nautilus_submerge_locked {
                (Vec2Fx::ZERO, heading, 0)
            } else if factory_exit {
                exit_velocity(
                    &self.units.dense_slice()[dense_idx],
                    nav,
                    clamped_desired,
                    accel_step,
                    decel_step,
                )
            } else if airborne_fixed_wing {
                let min_airspeed = effective_max_speed
                    .saturating_mul(Fixed::from_ratio(i64::from(min_airspeed_ratio_q8), 255));
                if clamped_desired != Vec2Fx::ZERO && hover_for_unload {
                    // VTOL final-approach steering for fixed-wing transports (`dropship`, `flying_fortress`):
                    // slow smoothly while continuing straight into `unload_dist` without stalling mid-air
                    // or orbiting around the drop zone at `min_airspeed`.
                    let hover_speed = effective_max_speed
                        .saturating_mul(Fixed::HALF)
                        .max(Fixed::ONE);
                    let hover_vel = vec_clamp_length(clamped_desired, hover_speed);
                    let new_heading = heading.step_toward(vec_angle(clamped_desired), turn_rate);
                    let new_vel = step_vec_toward(vel, hover_vel, decel_step.max(accel_step));
                    let new_bank = step_i8_toward(bank_angle_q8, 0, 10);
                    (new_vel, new_heading, new_bank)
                } else if clamped_desired != Vec2Fx::ZERO {
                    let desired_angle = vec_angle(clamped_desired);
                    let new_heading = heading.step_toward(desired_angle, turn_rate);
                    let actual_turn = heading.shortest_delta(new_heading);
                    let target_bank = i8::try_from(
                        (i32::from(actual_turn).saturating_mul(100) / 220).clamp(-100, 100),
                    )
                    .unwrap_or(0);
                    let new_bank = step_i8_toward(bank_angle_q8, target_bank, 10);
                    let target_speed = vec_length(clamped_desired).max(min_airspeed);
                    let cur_speed = vec_length(vel);
                    let next_speed = step_fixed_toward(
                        cur_speed,
                        target_speed,
                        if target_speed >= cur_speed {
                            accel_step
                        } else {
                            decel_step
                        },
                    );
                    let new_vel = Vec2Fx::from_angle(new_heading).scale(next_speed);
                    (new_vel, new_heading, new_bank)
                } else {
                    // Dropship hovering at base/unload zone or HoldPosition: brake smoothly and level wings.
                    let new_vel = step_vec_toward(vel, idle_sep_push, decel_step);
                    let new_bank = step_i8_toward(bank_angle_q8, 0, 10);
                    (new_vel, heading, new_bank)
                }
            } else if turn_before_move {
                if clamped_desired != Vec2Fx::ZERO {
                    let desired_angle = vec_angle(clamped_desired);
                    let new_heading = heading.step_toward(desired_angle, turn_rate);
                    let angle_err = new_heading.shortest_delta(desired_angle).unsigned_abs();
                    let throttle = if is_nautilus_dive && angle_err > 5_661 {
                        Fixed::ZERO
                    } else if effective_move_domain == MoveDomain::Naval {
                        if angle_err <= 5_461 {
                            Fixed::ONE
                        } else if angle_err <= 13_653 {
                            Fixed::from_ratio(13, 20)
                        } else {
                            Fixed::from_ratio(7, 20)
                        }
                    } else if angle_err <= 4_096 {
                        Fixed::ONE
                    } else if angle_err <= 10_922 {
                        Fixed::from_ratio(18, 25)
                    } else if angle_err <= 16_384 {
                        Fixed::from_ratio(7, 25)
                    } else {
                        Fixed::ZERO
                    };
                    let fwd = Vec2Fx::from_angle(new_heading);
                    let target_speed = vec_length(clamped_desired).saturating_mul(throttle);
                    let target_vel = fwd.scale(target_speed);
                    let step_limit = if vec_length_sq_u64(target_vel) >= vec_length_sq_u64(vel) {
                        accel_step
                    } else {
                        decel_step
                    };
                    let stepped = step_vec_toward(vel, target_vel, step_limit);
                    // Damp lateral slip according to `lateral_drag_q8` (high grip for treads, mild keel drift for ships).
                    let damped = damp_lateral_velocity(stepped, fwd, lateral_drag_q8);
                    (
                        vec_clamp_length(damped, effective_max_speed),
                        new_heading,
                        yaw_state,
                    )
                } else if idle_sep_push != Vec2Fx::ZERO {
                    let new_vel = step_vec_toward(vel, idle_sep_push, accel_step);
                    (new_vel, heading, 0)
                } else {
                    let new_vel = step_vec_toward(vel, Vec2Fx::ZERO, decel_step);
                    // Fixed-hull units (`artillery`) rotate their chassis toward their target
                    // when stationary so narrow forward arcs can acquire and engage enemies.
                    let shooter = &self.units.dense_slice()[dense_idx];
                    let (aimed_heading, yaw) = if has_restricted_hull_arc
                        && let Some(turret) = shooter.turrets.first()
                        && let Some(target) = match shooter.order {
                            UnitOrder::AttackTarget { target }
                            | UnitOrder::AttackAttachment { target, .. } => Some(target),
                            _ => turret.target,
                        }
                        && let Some(victim) = self.units.get(target)
                    {
                        let slot = match shooter.order {
                            UnitOrder::AttackAttachment { slot, .. } => Some(slot),
                            _ => turret.target_slot.or(shooter.primary_target_slot),
                        };
                        let center = victim.target_position(slot).unwrap_or(victim.pos);
                        let flight = self.weapon_profile_for(turret.weapon_id).flight_spec;
                        if flight.is_some_and(|spec| spec.vertical_speed_px > Fixed::ZERO) {
                            let aim = center + self.ground_aim_offset(shooter, 0, victim, slot);
                            turn_hull(shooter, hull_bearing(aim - pos), 1)
                        } else {
                            (heading.step_toward(vec_angle(center - pos), turn_rate), 0)
                        }
                    } else {
                        (heading, 0)
                    };
                    (new_vel, aimed_heading, yaw)
                }
            } else {
                // Hovercraft (authentic inertial drift!) & Rotary Air (agile hover/strafe).
                let target = if clamped_desired == Vec2Fx::ZERO {
                    idle_sep_push
                } else {
                    clamped_desired
                };
                let new_heading = if clamped_desired == Vec2Fx::ZERO {
                    // Hovering gunships face their active combat target if engaging while stationary.
                    let combat_angle = self
                        .units
                        .get_dense(dense_idx)
                        .and_then(|u| u.turrets.first().and_then(|t| t.target))
                        .and_then(|tid| self.units.get(tid))
                        .map(|t| vec_angle(t.pos - pos));
                    if let Some(ca) = combat_angle {
                        heading.step_toward(ca, turn_rate)
                    } else {
                        heading
                    }
                } else {
                    heading.step_toward(vec_angle(clamped_desired), turn_rate)
                };
                let step_limit = if target == Vec2Fx::ZERO {
                    decel_step
                } else {
                    accel_step
                };
                let stepped = step_vec_toward(vel, target, step_limit);
                let final_v = if move_domain == MoveDomain::Hover && target != Vec2Fx::ZERO {
                    // Preserve genuine sideways hover momentum (low `lateral_drag_q8` = wide drift curve!).
                    damp_lateral_velocity(stepped, vec_normalized_or_zero(target), lateral_drag_q8)
                } else {
                    stepped
                };
                (
                    vec_clamp_length(final_v, effective_max_speed),
                    new_heading,
                    yaw_state,
                )
            };

            // Ground courses plan on the command tick, then turn and travel in the same update.
            let travel_velocity = if factory_exit || course || coasting || air_construction {
                next_vel
            } else if move_domain == MoveDomain::Land
                || sliding_aircraft
                || afterburner_ticks > 0
                || ((sliding_builder || work_order) && nav.is_some())
            {
                vel
            } else {
                next_vel
            };
            let mut step_delta = if let Some(delta) = unified_step_delta {
                delta
            } else if drive_input.is_some() {
                drive_step(
                    pos,
                    drive_travel,
                    if course || coasting || air_throttle {
                        next_heading
                    } else {
                        heading
                    },
                    &mut motion.drive_pos,
                )
            } else {
                motion.drive_pos = [0; 2];
                motion.throttle = 0;
                integrate_travel(travel_velocity, &mut motion.travel)
            };
            if pending != Vec2Fx::ZERO {
                let limit = Fixed::from_ratio(9, 20);
                step_delta += Vec2Fx::new(
                    pending.x.clamp(-limit, limit),
                    pending.y.clamp(-limit, limit),
                );
            }
            let candidate_pos = self.map.clamp_world_pos(pos + step_delta);

            let next_tile = self.map.clamp_tile(self.map.world_to_tile(candidate_pos));
            let next_terrain = if next_tile == cur_tile {
                cur_terrain
            } else {
                self.map
                    .tile_at(next_tile)
                    .unwrap_or(TerrainKind::MegastructureCliff)
            };
            let cur_in_building = effective_move_domain != MoveDomain::Air
                && self.pathing.is_building_blocked(cur_tile);
            let tile_passable = |tile: TilePos| -> bool {
                // Trapped-unit escape: staying within the
                // current tile is never blocked so a displaced/trapped unit can walk out.
                if tile == cur_tile {
                    return true;
                }
                if self
                    .pathing
                    .is_domain_uniformly_passable(effective_move_domain, over_cliff)
                {
                    return true;
                }
                if cur_in_building {
                    // Already overlapping a building tile (e.g. newly placed blueprint or exit):
                    // allow moving across passable terrain so the unit escapes cleanly without trapping.
                    self.pathing
                        .is_terrain_passable_ext(tile, effective_move_domain, over_cliff)
                } else {
                    self.pathing
                        .is_tile_passable_ext(tile, effective_move_domain, over_cliff)
                }
            };
            // Preserve A*-validated diagonal water/cliff hops on live courses while
            // preventing diagonal corner clipping on direct non-course steering.
            let passable = free_exit
                || tile_passable(next_tile)
                    && (course
                        || effective_move_domain == MoveDomain::Air
                        || next_tile.x == cur_tile.x
                        || next_tile.y == cur_tile.y
                        || (tile_passable(TilePos::new(next_tile.x, cur_tile.y))
                            && tile_passable(TilePos::new(cur_tile.x, next_tile.y))));

            let (final_pos, final_vel, final_tile, final_terrain) = if passable {
                (candidate_pos, next_vel, next_tile, next_terrain)
            } else if cur_tile.x == next_tile.x || cur_tile.y == next_tile.y {
                // SC-048: Slide cleanly along the crossed tile edge while retaining tangential velocity.
                let edge = |from: i32, to: i32| {
                    let hundredths =
                        i64::from(from.max(to)) * 100 + i64::from((from - to).signum());
                    Fixed::from_ratio(hundredths, 100).saturating_mul(self.map.tile_size)
                };
                let mut clipped = candidate_pos;
                if cur_tile.x == next_tile.x {
                    clipped.y = edge(cur_tile.y, next_tile.y);
                } else {
                    clipped.x = edge(cur_tile.x, next_tile.x);
                }
                (clipped, next_vel, cur_tile, cur_terrain)
            } else {
                let slide_x = self
                    .map
                    .clamp_world_pos(Vec2Fx::new(candidate_pos.x, pos.y));
                let slide_y = self
                    .map
                    .clamp_world_pos(Vec2Fx::new(pos.x, candidate_pos.y));
                let tx = self.map.clamp_tile(self.map.world_to_tile(slide_x));
                let ty = self.map.clamp_tile(self.map.world_to_tile(slide_y));
                let x_ter = self
                    .map
                    .tile_at(tx)
                    .unwrap_or(TerrainKind::MegastructureCliff);
                let y_ter = self
                    .map
                    .tile_at(ty)
                    .unwrap_or(TerrainKind::MegastructureCliff);
                if tile_passable(tx) {
                    (slide_x, next_vel, tx, x_ter)
                } else if tile_passable(ty) {
                    (slide_y, next_vel, ty, y_ter)
                } else {
                    (pos, Vec2Fx::ZERO, cur_tile, cur_terrain)
                }
            };

            // Auto-surface any non-submerged-only unit that exits water onto dry land/cliffs
            // (submarines passing underneath water-bridges stay cleanly submerged!).
            // P2CM-045: Amphibious Jet only cancels dive over land once it actually reaches
            // underwater depth (`z < -1.0`).
            let auto_surfaced = !submerged_only
                && if is_amphibious_jet {
                    is_submerged || submerge_depth < Fixed::NEG_ONE
                } else {
                    is_submerged || submerge_target
                }
                && !(is_water_terrain(final_terrain)
                    || self.pathing.is_water_bridge_tile(final_tile));
            let mut next_vertical_packed = vertical_state_packed;
            let mut amphibious_jet_alt: Option<Fixed> = None;
            let (next_submerge_target, next_submerge_depth, next_is_submerged) = if is_nautilus_dive
            {
                // Nautilus vertical physics runs immediately after producer work completion
                // (`tick_nautilus_vertical`), matching the unit-update phase order.
                (submerge_target, submerge_depth, is_submerged)
            } else if auto_surfaced {
                if is_attack_submarine {
                    next_vertical_packed = 0;
                    // P4CM-006: Synchronize `vertical_flight` on dry-land auto-surface so
                    // subsequent water re-entry does not snap back to stale underwater depth.
                    if let Some(vf) = self
                        .units
                        .get_mut(unit_id)
                        .and_then(|unit| unit.vertical_flight.as_deref_mut())
                    {
                        vf.height_bits = 1.0_f32.to_bits();
                        vf.height_px = Fixed::ONE;
                        vf.fall_speed_bits = 0;
                        vf.fall_speed = Fixed::ZERO;
                    }
                    (false, Fixed::ONE, false)
                } else if is_amphibious_jet {
                    let (next_height, next_sub, next_packed) =
                        step_amphibious_jet_vertical(submerge_depth, false, vertical_state_packed);
                    next_vertical_packed = next_packed;
                    amphibious_jet_alt =
                        Some(amphibious_jet_altitude(next_height, cruise_altitude));
                    (false, next_height, next_sub)
                } else {
                    (false, Fixed::ONE, false)
                }
            } else if is_attack_submarine {
                // A0097: Exact binary32 Attack Submarine vertical ramp (`0.003/t` toward `0.08`
                // when `|d - target| > 2.0` else `0.02`, strict `< -1.0` underwater crossing).
                let (cur_depth_px, cur_vel_px) = self
                    .units
                    .get(unit_id)
                    .and_then(|unit| unit.vertical_flight.as_deref())
                    .map_or((submerge_depth.to_f32(), 0.0_f32), |vf| {
                        (
                            f32::from_bits(vf.height_bits),
                            f32::from_bits(vf.fall_speed_bits),
                        )
                    });
                let (next_depth_px, next_sub, next_vel_px) =
                    step_attack_submarine_depth_f32(cur_depth_px, submerge_target, cur_vel_px);
                if let Some(unit) = self.units.get_mut(unit_id) {
                    let vf = unit.vertical_flight.get_or_insert_with(|| {
                        Box::new(crate::unit::VerticalFlight {
                            height_px: submerge_depth,
                            height_bits: cur_depth_px.to_bits(),
                            fall_speed: Fixed::ZERO,
                            fall_speed_bits: 0,
                            phase: 0,
                            idle_ticks: 0,
                            bob_phase_deg_bits: 0,
                            approach: crate::unit::Approach::default(),
                        })
                    });
                    vf.height_bits = next_depth_px.to_bits();
                    vf.height_px = crate::pixel::fixed(next_depth_px);
                    vf.fall_speed_bits = next_vel_px.to_bits();
                    vf.fall_speed = crate::pixel::fixed(next_vel_px);
                }
                next_vertical_packed = next_vel_px.to_bits();
                (
                    submerge_target,
                    crate::pixel::fixed(next_depth_px),
                    next_sub,
                )
            } else if is_amphibious_jet {
                // Amphibious Jet dedicated vertical height/depth controller: climbs/bobs around
                // 20.0 in flight and dives to -8.0 (rate ramps 0.006/t toward 0.6 above water /
                // 0.1 underwater when > 3 away, else 0.07), crossing -1.0 in 70t dive / 71t fly.
                let (next_height, next_sub, next_packed) = step_amphibious_jet_vertical(
                    submerge_depth,
                    submerge_target,
                    vertical_state_packed,
                );
                next_vertical_packed = next_packed;
                amphibious_jet_alt = Some(amphibious_jet_altitude(next_height, cruise_altitude));
                (submerge_target, next_height, next_sub)
            } else if self.unit_hot_cache.get(unit_type.0).map_or_else(
                || self.work_rules_ref(unit_type).submerge_bob.is_some(),
                |hot| hot.has_submerge_bob,
            ) {
                // G35: Custom submerged-only dive bobbing advances in the vertical height pass
                // (`tick_shields_and_self_repair`) so factory-spawned units step on their birth tick.
                (submerge_target, submerge_depth, is_submerged)
            } else if can_submerge {
                let target_depth = if submerge_target {
                    Fixed::from_int(-8)
                } else {
                    Fixed::ONE
                };
                let next_d = if submerge_target {
                    submerge_depth
                        .saturating_sub(Fixed::from_ratio(2, 37))
                        .max(target_depth)
                } else {
                    submerge_depth
                        .saturating_add(Fixed::from_ratio(1, 15))
                        .min(target_depth)
                };
                (submerge_target, next_d, next_d <= Fixed::NEG_ONE)
            } else {
                (submerge_target, submerge_depth, is_submerged)
            };
            let submerge_state_flipped = next_is_submerged != is_submerged;
            let effective_submerged = next_is_submerged;
            let hot_opt = self.unit_hot_cache.get(unit_type.0);
            let has_hover_bob = hot_opt.map_or_else(
                || self.work_rules_ref(unit_type).hover_bob.is_some(),
                |hot| hot.has_hover_bob,
            );
            let target_alt = if effective_submerged
                || submerge_target
                || descending
                || !matches!(move_domain, MoveDomain::Air | MoveDomain::Hover)
            {
                Fixed::ZERO
            } else {
                cruise_altitude
            };
            let next_alt = if lift.is_some() || has_hover_bob {
                altitude
            } else if let Some(jet_alt) = amphibious_jet_alt {
                jet_alt
            } else if low_landing {
                // A common denominator preserves the fraction across reversals.
                let target = if descending {
                    Fixed::from_ratio(1, 10)
                } else {
                    cruise_altitude
                };
                let current = altitude.min(cruise_altitude);
                let direction = (target - current).to_raw().signum();
                let rate = if descending { 8 } else { 7 };
                let delta = integrate(
                    i64::from(direction * rate * Fixed::SCALE),
                    400,
                    &mut motion.lift,
                );
                let height = step_fixed_toward(current, target, Fixed::from_raw(delta.abs()));
                if height == target {
                    motion.lift = 0;
                }
                height
            } else if descending {
                // Flying Fortress landing descent (`0.4 / 35` of cruise altitude per tick).
                let step = cruise_altitude
                    .saturating_mul(Fixed::from_ratio(2, 175))
                    .max(Fixed::from_ratio(1, 32));
                altitude.saturating_sub(step).max(Fixed::ZERO)
            } else if climbing_liftoff {
                let step = cruise_altitude
                    .saturating_mul(Fixed::from_ratio(1, 35))
                    .max(Fixed::from_ratio(1, 16));
                altitude.saturating_add(step).min(cruise_altitude)
            } else if altitude == target_alt {
                altitude
            } else {
                altitude.lerp(target_alt, Fixed::from_ratio(1, 8))
            };

            // Detect amphibious water-entry / shore-exit transition for splash ripple VFX.
            let amphib_water_transition = effective_move_domain == MoveDomain::Amphibious
                && is_water_terrain(cur_terrain) != is_water_terrain(final_terrain);

            // A sliding constructor can travel independently of its hull.
            // Retain angular velocity on the approach and into the alignment cone.
            let worker = &self.units.dense_slice()[dense_idx];
            let has_body_tool = hot_opt.map_or_else(
                || {
                    self.work_rules_ref(unit_type)
                        .tool
                        .is_some_and(|tool| tool.body)
                },
                |hot| hot.has_body_tool,
            );
            let approach = if let Some(goal) = nav
                && !turn_before_move
                && work_order
                && has_body_tool
            {
                let direction = goal.precise_target - worker.pos;
                let angle = worker
                    .heading
                    .shortest_delta(pixel::heading(direction))
                    .unsigned_abs();
                let reverse = air_construction
                    && worker.pos.distance(goal.precise_target) < Fixed::from_int(5)
                    && angle > pixel::heading_bin(100.0).to_raw();
                let target = if reverse {
                    worker.pos - direction
                } else {
                    goal.precise_target
                };
                if worker.leg_ticks == 0 && !air_construction {
                    Some(self.aim_tool(worker, worker.pos, true))
                } else {
                    Some(self.aim_tool(worker, target, true))
                }
            } else {
                None
            };
            let mut wake_emit: Option<(Vec2Fx, AngleFx, bool, TeamId, bool)> = None;
            let moved = final_pos != pos || vec_length_sq_u64(final_vel) > 16;
            let rotate_with_body = hot_opt.map_or_else(
                || self.work_rules_ref(unit_type).turret_rotate_with_body(),
                |hot| hot.turret_rotate_with_body,
            );
            let unit_fixed_firing = hot_opt.map_or_else(
                || self.profile_for(unit_type).is_fixed_firing,
                |hot| hot.is_fixed_firing,
            );
            let hull_synced_mask = if rotate_with_body {
                hot_opt.map_or_else(
                    || {
                        let profile = self.profile_for(unit_type);
                        let mut m = 0_u16;
                        for (i, spec) in profile.turrets.iter().enumerate().take(16) {
                            if unit_fixed_firing
                                || (spec.max_traverse_half < 32_768
                                    && !spec.slave
                                    && spec.parent_turret.is_none())
                            {
                                m |= 1_u16 << i;
                            }
                        }
                        m
                    },
                    |hot| hot.hull_synced_turret_mask,
                )
            } else {
                0_u16
            };
            if let Some(u) = self.units.get_dense_mut(dense_idx) {
                let prev_heading = u.heading;
                let prev_cg_deg = u.signed_heading_deg();
                u.prev_pos = pos;
                u.pos = final_pos;
                if final_pos.x != pos.x + step_delta.x {
                    motion.travel[0] = 0;
                }
                if final_pos.y != pos.y + step_delta.y {
                    motion.travel[1] = 0;
                }
                u.motion = motion;
                // SC-008: Increment `leg_ticks` whenever unified-kinematics throttle is positive
                // (or `desired_vel != ZERO`), enabling 5.0x allied contact priority & stuck recovery.
                if (use_unified_kinematics && unified_throttle_positive)
                    || (!use_unified_kinematics && nav.is_some() && desired_vel != Vec2Fx::ZERO)
                {
                    u.leg_ticks = u.leg_ticks.saturating_add(1);
                }
                // SC-009: Track wall-block timer (`b`) with 3-tick unobstructed reset streak (`a`).
                if !passable && (step_delta != Vec2Fx::ZERO || unified_throttle_positive) {
                    u.wall_block_ticks = u.wall_block_ticks.saturating_add(1);
                    u.wall_clear_streak = 0;
                } else {
                    u.wall_clear_streak = u.wall_clear_streak.saturating_add(1);
                    if u.wall_clear_streak >= 3 {
                        u.wall_block_ticks = 0;
                    }
                }
                if u.order.leader().is_some_and(|id| id != u.id) {
                    if final_vel != Vec2Fx::ZERO {
                        u.regroup_ticks = u.regroup_ticks.saturating_sub(1);
                    }
                    u.blocked_ticks = if passable {
                        0
                    } else {
                        u.blocked_ticks.saturating_add(1)
                    };
                    if u.blocked_ticks > 10 || (u.blocked_ticks > 1 && u.regroup_ticks != 0) {
                        u.regroup_ticks = 90;
                    }
                }
                u.vel = final_vel;
                if let Some(turn) = approach {
                    u.heading = turn.heading;
                    u.tool_motion = turn.motion;
                } else {
                    u.heading = next_heading;
                }
                let next_cg_deg = u.signed_heading_deg();
                if !u.turrets.is_empty()
                    && (next_cg_deg.to_bits() != prev_cg_deg.to_bits() || u.heading != prev_heading)
                {
                    let mut delta_cg = next_cg_deg - prev_cg_deg;
                    if delta_cg > 180.0_f32 {
                        delta_cg -= 360.0_f32;
                    }
                    if delta_cg < -180.0_f32 {
                        delta_cg += 360.0_f32;
                    }
                    if rotate_with_body {
                        if delta_cg != 0.0_f32 {
                            let new_hdg = u.heading;
                            for (t_idx, t) in u.turrets.iter_mut().enumerate() {
                                let socket = t.socket(t_idx);
                                let synced_in_combat = unit_fixed_firing
                                    || (socket < 16 && (hull_synced_mask & (1_u16 << socket)) != 0);
                                if t.has_precise_angle && !synced_in_combat {
                                    let mut next =
                                        f32::from_bits(t.world_angle_f32_bits) + delta_cg;
                                    if next > 180.0_f32 {
                                        next -= 360.0_f32;
                                    }
                                    if next < -180.0_f32 {
                                        next += 360.0_f32;
                                    }
                                    t.world_angle_f32_bits = next.to_bits();
                                    t.world_angle = crate::combat::angle_bin(next);
                                    t.local_angle = AngleFx::from_raw(
                                        t.world_angle.to_raw().wrapping_sub(new_hdg.to_raw()),
                                    );
                                }
                            }
                        }
                    } else {
                        let new_hdg = u.heading;
                        for t in &mut u.turrets {
                            if !t.has_precise_angle {
                                #[expect(
                                    clippy::cast_possible_wrap,
                                    reason = "Q0.16 world angle projects to signed binary32 degrees"
                                )]
                                let held_deg = if t.world_angle == prev_heading
                                    && t.local_angle == AngleFx::ZERO
                                {
                                    prev_cg_deg
                                } else {
                                    f32::from(t.world_angle.to_raw() as i16)
                                        * (360.0_f32 / 65_536.0_f32)
                                };
                                t.has_precise_angle = true;
                                t.world_angle_f32_bits = held_deg.to_bits();
                                t.world_angle = crate::combat::angle_bin(held_deg);
                            }
                            t.local_angle = AngleFx::from_raw(
                                t.world_angle.to_raw().wrapping_sub(new_hdg.to_raw()),
                            );
                        }
                    }
                }
                u.altitude = next_alt;
                u.bank_angle_q8 = next_bank_q8;
                u.submerge_target = next_submerge_target;
                u.submerge_depth = next_submerge_depth;
                if is_nautilus_dive || is_attack_submarine || is_amphibious_jet {
                    u.laser_recharge = next_vertical_packed;
                }
                if submerge_state_flipped || auto_surfaced {
                    u.is_submerged = next_is_submerged;
                    let has_sub_swap = self.unit_hot_cache.get(unit_type.0).map_or_else(
                        || {
                            self.unit_profiles
                                .get(unit_type.0)
                                .unwrap_or(&self.default_unit_profile)
                                .turrets
                                .iter()
                                .any(|ts| ts.submerged_weapon_id.is_some())
                        },
                        |hot| hot.has_submerged_weapon_swap,
                    );
                    if has_sub_swap {
                        let profile = self
                            .unit_profiles
                            .get(unit_type.0)
                            .unwrap_or(&self.default_unit_profile);
                        let eff_sub = profile.submerged_form(u);
                        crate::combat::sync_submerged_turret_weapons(
                            profile,
                            &mut u.turrets,
                            eff_sub,
                        );
                    }
                    self.fog_dirty = true;
                    wake_emit = Some((final_pos, next_heading, true, u.team, u.is_stealth));
                }
                if moved {
                    let speed_approx = u64::from(final_vel.x.to_raw().unsigned_abs())
                        .saturating_add(u64::from(final_vel.y.to_raw().unsigned_abs()));
                    let step_deg = u16::try_from((speed_approx.saturating_mul(11)) >> 16)
                        .unwrap_or(8)
                        .clamp(6, 32);
                    let next_walk = u.walk_phase_deg.wrapping_add(step_deg);
                    u.walk_phase_deg = if next_walk >= 360 {
                        next_walk - 360
                    } else {
                        next_walk
                    };
                    if amphib_water_transition {
                        wake_emit = Some((final_pos, next_heading, true, u.team, u.is_stealth));
                    } else if wake_emit.is_none()
                        && matches!(
                            effective_move_domain,
                            MoveDomain::Naval | MoveDomain::Hover | MoveDomain::Amphibious
                        )
                        && (self.tick.0.wrapping_add(u64::from(u.scan_phase))) % 6 == 0
                    {
                        wake_emit = Some((
                            final_pos,
                            next_heading,
                            u.is_submerged,
                            u.team,
                            u.is_stealth,
                        ));
                    }
                }
                if final_pos != pos {
                    self.fog_dirty = true;
                    if !u.passengers.is_empty() {
                        moved_transports.push((u.id, final_pos));
                    }
                }
            }
            if let Some((w_pos, w_ang, is_dive, w_team, w_stealth)) = wake_emit
                && (auto_surfaced || amphib_water_transition || is_water_terrain(final_terrain))
            {
                self.emit_visual_effect(
                    VisualEffectKind::WaterWake {
                        pos: w_pos,
                        angle: w_ang,
                        is_dive,
                    },
                    if amphib_water_transition { 22 } else { 18 },
                    Some(w_team),
                    w_stealth,
                    events,
                );
            }
        }

        // Keep embarked passengers' coordinates synced with their moving transport so wrecks,
        // death-nukes, and position queries always resolve at the transport's live location.
        for &(transport_id, tr_pos) in &moved_transports {
            self.sync_cargo_positions(transport_id, tr_pos, false);
        }

        // Execute deferred transport boarding & disembarking cleanly.
        for &(passenger_id, transport_id, carrier_initiated) in &embarks {
            self.embark_passenger(passenger_id, transport_id);
            if carrier_initiated {
                self.advance_unit_order_queue(transport_id);
            }
        }
        for &transport_id in &unloads {
            if self.advance_unload(transport_id) {
                self.disembark_all(transport_id);
            }
        }

        self.tick_scratch.aggro_candidates = aggro_candidates;
        self.tick_scratch.moved_transports = moved_transports;
        self.tick_scratch.embarks = embarks;
        self.tick_scratch.unloads = unloads;
        self.scratch_multi_unit_leaders = multi_unit_leaders;
        self.scratch_classic_solver = solver;
        self.scratch_air_neighbors = air_neighbors;

        // Resolves pairwise contacts in L2-resident scratch, projects bridge/choke separation,
        // handles standing trees, and updates turret world transforms in one fused writeback pass.
        self.buffer_contacts_and_update_turrets();
    }

    /// The launch timer follows the hull across order changes. One pixel per update is
    /// three tiles per second. The first movement update consumes one tick.
    pub(crate) fn start_factory_exit(&mut self, id: UnitId, producer: UnitId, automatic: bool) {
        let extra = self
            .units
            .get(producer)
            .and_then(|factory| self.unit_proto(factory.unit_type))
            .and_then(|proto| proto.traits.extra_exit_ticks)
            .unwrap_or_default();
        if let Some(u) = self.units.get_mut(id) {
            u.exit_producer = automatic.then_some(producer);
            u.exit_grace_ticks = exit_duration(u.move_speed, extra);
            u.exit_planned = false;
        }
    }

    fn factory_exit_goal(
        &mut self,
        i: usize,
        over_cliff: bool,
        solver: &mut ClassicPathSolver,
    ) -> Option<NavGoal> {
        let u = &self.units.dense_slice()[i];
        let UnitOrder::Move { waypoints, .. } = &u.order else {
            return None;
        };
        let (id, pos, vel) = (u.id, u.pos, u.vel);
        let end = *waypoints.last()?;
        if within_goal(
            pos,
            u.motion.drive_pos,
            end,
            arrival_radius(u.near_goal_ticks),
        ) {
            if vel == Vec2Fx::ZERO {
                self.advance_unit_order_queue(id);
            }
            return None;
        }
        let free = u.exit_grace_ticks != 0;
        if !free && !u.exit_planned {
            // Plan once from the actual release point. Route delivery costs
            // one movement update and a turn into a blocked lane requires braking.
            if waypoints.len() == 1 {
                let detour = self.parked_detour(u, end, over_cliff, solver);
                let u = &mut self.units.dense_slice_mut()[i];
                if detour.is_empty() {
                    u.exit_planned = true;
                } else if let UnitOrder::Move { waypoints, .. } = &mut u.order {
                    waypoints.splice(0..0, detour);
                }
                return None;
            }
            if vel != Vec2Fx::ZERO {
                return None;
            }
            self.units.dense_slice_mut()[i].exit_planned = true;
        }
        let u = &mut self.units.dense_slice_mut()[i];
        let UnitOrder::Move {
            waypoints,
            waypoint_idx,
            ..
        } = &mut u.order
        else {
            return None;
        };
        let target = *waypoints.get(*waypoint_idx)?;
        let terminal = !free && *waypoint_idx + 1 == waypoints.len();
        if !free && !terminal && vec_distance_lt(pos, target, Fixed::from_ratio(4, 5)) {
            *waypoint_idx += 1;
            u.leg_ticks = 0;
        }
        Some(NavGoal {
            flow_goal: target,
            precise_target: target,
            policy: RoutePolicy::Direct,
            direct_terminal_steer: true,
            is_terminal_waypoint: terminal,
            approach_kind: ApproachKind::Single,
            hover_for_unload: false,
            is_aggro_chase: false,
        })
    }

    /// Replan short launches and boarding approaches against parked hulls. They contribute soft
    /// costs, so a fully occupied lane remains traversable.
    fn parked_detour(
        &self,
        u: &UnitState,
        end: Vec2Fx,
        over_cliff: bool,
        solver: &mut ClassicPathSolver,
    ) -> Vec<Vec2Fx> {
        let mut parked = Vec::new();
        let producer = u
            .exit_producer
            .and_then(|id| self.units.get(id))
            .map(|factory| self.occupied_cells(factory));
        let carrier = match u.order {
            UnitOrder::BoardTransport { transport } => Some(transport),
            UnitOrder::PickupPassenger { passenger } => Some(passenger),
            _ => None,
        };
        let lane = end - u.pos;
        let length = vec_length(lane);
        let forward = vec_normalized_or_zero(lane);
        self.spatial
            .for_each_in_radius_until(u.pos, length + Fixed::from_int(3), |node| {
                if node.unit_id != u.id
                    && !node.is_structure
                    && (node.domain != MoveDomain::Air || carrier == Some(node.unit_id))
                    && self
                        .units
                        .get(node.unit_id)
                        .is_some_and(|other| other.vel == Vec2Fx::ZERO)
                {
                    let along = dot_fx(node.pos - u.pos, forward).clamp(Fixed::ZERO, length);
                    if vec_distance_lt(
                        node.pos,
                        u.pos + forward.scale(along),
                        u.radius + node.radius,
                    ) {
                        parked.push((node.pos, node.radius));
                    }
                }
                true
            });
        if parked.is_empty() {
            return Vec::new();
        }
        let start = self.map.world_to_tile(u.pos);
        let goal = self.map.world_to_tile(end);
        let offset = TilePos::new(start.x.min(goal.x) - 4, start.y.min(goal.y) - 4);
        let width = u16::try_from(start.x.abs_diff(goal.x) + 9).unwrap_or_default();
        let height = u16::try_from(start.y.abs_diff(goal.y) + 9).unwrap_or_default();
        let cells = usize::from(width) * usize::from(height);
        // Tiles intersecting the launch cross section leave room to turn
        // out of the producer, independent of the direction of the lane.
        let half_span = (forward.x.saturating_abs() + forward.y.saturating_abs())
            .saturating_mul(self.map.tile_size)
            .saturating_mul(Fixed::HALF);
        let mut terrain = Vec::with_capacity(cells);
        let mut density = Vec::with_capacity(cells);
        for y in 0..height {
            for x in 0..width {
                let tile = TilePos::new(offset.x + i32::from(x), offset.y + i32::from(y));
                let center = tile.to_world_center(self.map.tile_size);
                let free = self
                    .pathing
                    .is_tile_passable_ext(tile, MoveDomain::Land, over_cliff)
                    || (producer.is_some_and(|p| p.contains(tile))
                        && dot_fx(center - start.to_world_center(self.map.tile_size), forward)
                            .saturating_abs()
                            <= half_span
                        && self.pathing.is_terrain_passable_ext(
                            tile,
                            MoveDomain::Land,
                            over_cliff,
                        ));
                terrain.push(if free { 0 } else { -1 });
                density.push(parked_cost(center, &parked));
            }
        }
        let Some(view) = crate::pathing::ClassicCostView::from_layers(
            width,
            height,
            &terrain,
            &vec![0; terrain.len()],
            &density,
        ) else {
            return Vec::new();
        };
        let local = |p: TilePos| TilePos::new(p.x - offset.x, p.y - offset.y);
        let mut route = solver.solve(
            &view,
            &ClassicPathRequest {
                start: local(start),
                goal: local(goal),
                heading: u.heading,
                ..Default::default()
            },
        );
        if !route.reached {
            return Vec::new();
        }
        route.waypoints.pop();
        route
            .waypoints
            .into_iter()
            .map(|p| {
                TilePos::new(p.x + offset.x, p.y + offset.y).to_world_center(self.map.tile_size)
            })
            .collect()
    }

    /// Rebuilds the cached non-air parked-unit density layer according to the original
    /// refresh cadence (`M18`): forced requests refresh when `last + 30 < tick`, non-forced
    /// refresh when `last + 50 < tick`. Units actively steering (`guard_moving`) are excluded.
    pub(crate) fn refresh_parked_density(&mut self, force: bool) {
        let tile_count = self.map.tile_count();
        let tick = self.tick.0;
        let needs_rebuild = self.parked_density.len() != tile_count
            || match self.parked_density_tick {
                None => true,
                Some(last) if force => last.saturating_add(30) < tick,
                Some(last) => last.saturating_add(50) < tick,
            };
        if !needs_rebuild {
            return;
        }
        self.parked_density_tick = Some(if force { tick } else { tick.saturating_sub(40) });
        self.parked_density.clear();
        self.parked_density.resize(tile_count, 0);
        let width = i32::from(self.map.width);
        let height = i32::from(self.map.height);
        for u in self.units.dense_slice() {
            if !u.is_alive_hp()
                || u.is_structure
                || u.guard_moving
                || u.is_embarked()
                || u.is_submerged
                || u.move_domain == MoveDomain::Air
            {
                continue;
            }
            let r_px = pixel::pixels(u.radius);
            let r5 = r_px + 5.0_f32;
            let r10 = r_px + 10.0_f32;
            let scan = if r10 < 10.0_f32 {
                0
            } else if r10 < 20.0_f32 {
                1
            } else {
                2
            };
            let center = self.map.world_to_tile(u.pos);
            let ux = pixel::pixels(u.pos.x);
            let uy = pixel::pixels(u.pos.y);
            for tx in (center.x - scan)..=(center.x + scan) {
                if tx < 0 || tx >= width {
                    continue;
                }
                for ty in (center.y - scan)..=(center.y + scan) {
                    if ty < 0 || ty >= height {
                        continue;
                    }
                    let Some(idx) = self.map.tile_index(TilePos::new(tx, ty)) else {
                        continue;
                    };
                    #[expect(
                        clippy::cast_precision_loss,
                        reason = "map tile coordinates are bounded by u16 width/height"
                    )]
                    let cx = (tx as f32) * 20.0_f32 + 10.0_f32;
                    #[expect(
                        clippy::cast_precision_loss,
                        reason = "map tile coordinates are bounded by u16 width/height"
                    )]
                    let cy = (ty as f32) * 20.0_f32 + 10.0_f32;
                    let dx = cx - ux;
                    let dy = cy - uy;
                    let sq = dx * dx + dy * dy;
                    let mut val = self.parked_density[idx];
                    if sq < r5 * r5 {
                        val = val.wrapping_add(6);
                    } else if sq < r10 * r10 {
                        #[expect(
                            clippy::cast_possible_truncation,
                            reason = "matches exact d2i then i2b truncation for outer ring density"
                        )]
                        let next = ((f64::from(val) + 6.0_f64 * 0.333_f64) as i32) as i8;
                        val = next;
                    }
                    if val < -1 {
                        val = 127;
                    }
                    self.parked_density[idx] = val;
                }
            }
        }
    }

    /// Builds a live [`ClassicPathRequest`] populating signed start sector (`M04`),
    /// reverse start permission, leader clearance avoidance, and threshold (`M20`).
    fn build_live_classic_request(
        &self,
        u: &UnitState,
        start: TilePos,
        goal: TilePos,
        goal_radius: u16,
        avoid_low_clearance: bool,
    ) -> ClassicPathRequest {
        let rules = self.work_rules_ref(u.unit_type);
        let reversing = f32::from_bits(u.motion.throttle) < 0.0_f32;
        ClassicPathRequest {
            start,
            goal,
            heading: u.heading,
            start_sector: Some(signed_heading_sector(u.signed_heading_deg())),
            goal_radius,
            allow_reverse_start: rules.reverse_speed_pct() > 0.95_f32 || reversing,
            avoid_low_clearance,
            clearance_threshold: rules.clearance_threshold,
        }
    }

    /// Inclusive tile-line walk accumulating terrain, building, and parked-unit density costs
    /// (`M02`, `M18`, `M20`). Checks start cell passability/clearance while skipping only the
    /// start cell's cost, and rejects once accumulated cost reaches `80`.
    fn clear_drive_line_on_map(
        map: &crate::map::MapData,
        view: &ClassicCostView,
        from: Vec2Fx,
        to: Vec2Fx,
        min_clearance: u8,
    ) -> bool {
        let mut tile = map.world_to_tile(from);
        let goal = map.world_to_tile(to);
        if view.tile_cost(tile).is_none()
            || (min_clearance > 0 && view.clearance_at(tile) < min_clearance)
        {
            return false;
        }
        let dx = (goal.x - tile.x).abs();
        let dy = (goal.y - tile.y).abs();
        let sx = (goal.x - tile.x).signum();
        let sy = (goal.y - tile.y).signum();
        let mut error = dx - dy;
        let mut acc_cost: u32 = 0;
        while tile != goal {
            let prev = tile;
            let step_x = error >= 0;
            let step_y = error <= 0;
            if step_x {
                tile.x += sx;
                error -= 2 * dy;
            }
            if step_y {
                tile.y += sy;
                error += 2 * dx;
            }
            if step_x
                && step_y
                && view.tile_cost(TilePos::new(tile.x, prev.y)).is_none()
                && view.tile_cost(TilePos::new(prev.x, tile.y)).is_none()
            {
                return false;
            }
            let Some(cost) = view.tile_cost(tile) else {
                return false;
            };
            if min_clearance > 0 && view.clearance_at(tile) < min_clearance {
                return false;
            }
            acc_cost = acc_cost.saturating_add(u32::from(cost));
            if acc_cost >= 80 {
                return false;
            }
        }
        true
    }

    fn has_drive_course(&self, u: &UnitState, domain: MoveDomain, over_cliff: bool) -> bool {
        let UnitOrder::Move {
            order_id: Some(_),
            waypoints,
            waypoint_idx,
            formation_offset: Vec2Fx::ZERO,
            policy: RoutePolicy::Direct,
            ..
        } = &u.order
        else {
            return false;
        };
        let Some(&end) = waypoints.get(*waypoint_idx) else {
            return false;
        };
        if *waypoint_idx + 1 != waypoints.len() {
            return false;
        }
        let planning = *waypoint_idx == 0;
        if domain == MoveDomain::Air
            || self
                .pathing
                .is_domain_uniformly_passable(domain, over_cliff)
        {
            return true;
        }
        if planning {
            [u.pos, end].into_iter().all(|pos| {
                self.pathing
                    .is_tile_passable_ext(self.map.world_to_tile(pos), domain, over_cliff)
            })
        } else {
            // A new building can invalidate a point on a planned route.
            !self
                .pathing
                .is_building_blocked(self.map.world_to_tile(waypoints[0]))
        }
    }

    /// Returns `true` when the last body contacted during physical separation (`M13`) within
    /// `{tick, tick - 1}` covers `point` strictly inside `(body_radius + 2 px)²`.
    fn contact_covers_point(&self, u: &UnitState, point: Vec2Fx) -> bool {
        let Some(recency) = u.motion.last_contact_tick else {
            return false;
        };
        if recency != self.tick.0 && recency.saturating_add(1) != self.tick.0 {
            return false;
        }
        if let Some(other_id) = u.motion.last_contact_id
            && let Some(other) = self.units.get(other_id)
        {
            // Fast Q16.16 Chebyshev reject before binary32 `order_pixel` reconstruction:
            // `r = pixels(other.radius) + 2 px` is strictly `< other.radius + 1 tile`.
            let bound_raw = other.radius.to_raw().unsigned_abs().saturating_add(65_536);
            if other.pos.x.to_raw().abs_diff(point.x.to_raw()) > bound_raw
                || other.pos.y.to_raw().abs_diff(point.y.to_raw()) > bound_raw
            {
                return false;
            }
            let px_x = order_pixel(point.x);
            let px_y = order_pixel(point.y);
            let dx = pixel::pixels(other.pos.x) - px_x;
            let dy = pixel::pixels(other.pos.y) - px_y;
            let r = pixel::pixels(other.radius) + 2.0_f32;
            return dx * dx + dy * dy < r * r;
        }
        if let Some(tree_idx) = u.motion.last_contact_tree
            && let Some(tree) = self.trees().get(tree_idx)
        {
            let px_x = order_pixel(point.x);
            let px_y = order_pixel(point.y);
            let tx = pixel::pixels(tree.pos.x);
            let ty = pixel::pixels(tree.pos.y);
            let dx = tx - px_x;
            let dy = ty - px_y;
            // Standing trees have collision radius 3 px (`al.<init>:88`), so reach is 5 px.
            let r = 3.0_f32 + 2.0_f32;
            return dx * dx + dy * dy < r * r;
        }
        false
    }

    #[expect(
        clippy::too_many_lines,
        reason = "direct move goal coordinates parked density line-budget check, planning, and contact completion"
    )]
    fn drive_move_goal(
        &mut self,
        i: usize,
        domain: MoveDomain,
        over_cliff: bool,
        solver: &mut ClassicPathSolver,
        multi_unit_leaders: &[bool],
    ) -> Option<NavGoal> {
        let planning_target = match &self.units.dense_slice()[i].order {
            UnitOrder::Move {
                waypoint_idx: 0,
                waypoints,
                ..
            } => Some(waypoints[0]),
            _ => None,
        };
        if let Some(goal_pos) = planning_target
            && domain != MoveDomain::Air
        {
            // Mark the requesting unit active before refreshing parked density (`M18`).
            self.units.dense_slice_mut()[i].guard_moving = true;
            self.refresh_parked_density(true);
            let (u_pos, u_is_submerged, avoid_low_clearance) = {
                let u = &self.units.dense_slice()[i];
                (
                    u.pos,
                    u.is_submerged,
                    multi_unit_leaders
                        .get(u.id.index as usize)
                        .copied()
                        .unwrap_or(false),
                )
            };
            let min_clearance = if avoid_low_clearance { 3 } else { 0 };
            let (density, stamp): (&[i8], u64) = if u_is_submerged {
                (&[], 0)
            } else {
                (
                    &self.parked_density,
                    self.parked_density_tick.map_or(1, |t| t.saturating_add(1)),
                )
            };
            let clear = {
                let map = &self.map;
                let view = self
                    .pathing
                    .classic_cost_view_cached_density(domain, over_cliff, density, stamp);
                Self::clear_drive_line_on_map(map, view, u_pos, goal_pos, min_clearance)
            };
            if !clear {
                // Both direct and routed courses plan on the command update,
                // then steer and consume at most one point per update.
                self.prepare_classic_move(i, domain, over_cliff, solver, true, multi_unit_leaders)?;
                return None;
            }
        }
        let u_ro = &self.units.dense_slice()[i];
        let (target_peek, terminal_peek, is_planning, leader_none, contact_hit) = match &u_ro.order
        {
            UnitOrder::Move {
                waypoints,
                waypoint_idx,
                leader,
                ..
            } => {
                let end = waypoints[*waypoint_idx];
                let tgt = waypoints[0];
                let term = *waypoint_idx == 1 && tgt == end;
                let hit = *waypoint_idx > 0 && self.contact_covers_point(u_ro, tgt);
                (tgt, term, *waypoint_idx == 0, leader.is_none(), hit)
            }
            _ => return None,
        };
        let u = &mut self.units.dense_slice_mut()[i];
        let UnitOrder::Move {
            waypoints,
            waypoint_idx,
            ..
        } = &mut u.order
        else {
            return None;
        };
        let end = waypoints[*waypoint_idx];
        if within_goal(
            u.pos,
            u.motion.drive_pos,
            end,
            arrival_radius(u.near_goal_ticks),
        ) {
            let id = u.id;
            self.advance_unit_order_queue(id);
            return None;
        }
        if is_planning {
            if domain == MoveDomain::Air {
                // Air orders steer directly toward the goal starting next update (`M08`).
                waypoints.insert(0, end);
                *waypoint_idx = 1;
                return None;
            }
            let delta = end - u.pos;
            let (first, count) = steering_range(delta);
            let direction = travel_direction(hull_bearing(delta));
            let points =
                (first..=count).map(|n| u.pos + direction.scale(Fixed::from_raw(n * Fixed::SCALE)));
            // The last slot always belongs to the explicit order. A full
            // prefix can end before the terminal steering point. Once consumed
            // it is planned again from the live position, including new obstacles.
            waypoints.splice(0..0, points.chain([end]).take(MAX_WAYPOINTS - 1));
            *waypoint_idx = waypoints.len() - 1;
            return None;
        }
        let mut target = target_peek;
        let mut terminal = terminal_peek;
        // SC-009: Stuck-recovery and overshot-waypoint skip (W > 40 / 80 / 200 / 600 & wall_block > 30).
        // Wall-blocked replanning (`W > 80 && b > 30`) applies on any active steering leg (`>= 1`),
        // including the final leg, while the remaining recovery rules require `>= 2` waypoints.
        if *waypoint_idx >= 1 && u.leg_ticks > 80 && u.wall_block_ticks > 30 {
            waypoints.drain(0..*waypoint_idx);
            *waypoint_idx = 0;
            u.leg_ticks = 0;
            u.wall_block_ticks = 0;
            return None;
        }
        if *waypoint_idx >= 2 {
            let cur_dist_sq_px = {
                let dx = pixel::pixels(target.x - u.pos.x);
                let dy = pixel::pixels(target.y - u.pos.y);
                dx * dx + dy * dy
            };
            if u.leg_ticks > 600 && leader_none {
                waypoints.drain(0..*waypoint_idx);
                *waypoint_idx = 0;
                u.leg_ticks = 0;
                u.wall_block_ticks = 0;
                return None;
            }
            let mut skip_first = u.leg_ticks > 200 && cur_dist_sq_px < 3_600.0_f32;
            if !skip_first && u.leg_ticks > 40 && leader_none {
                let next_wp = waypoints[1];
                let ndx = pixel::pixels(next_wp.x - u.pos.x);
                let ndy = pixel::pixels(next_wp.y - u.pos.y);
                if ndx * ndx + ndy * ndy < cur_dist_sq_px {
                    skip_first = true;
                }
            }
            if skip_first {
                waypoints.remove(0);
                *waypoint_idx -= 1;
                target = waypoints[0];
                terminal =
                    *waypoint_idx == 1 && *waypoint_idx + 1 == waypoints.len() && target == end;
            }
        }
        // M13/P2CM-044: Consume steering waypoint on ordinary reach or recent physical contact coverage.
        if (!terminal && vec_distance_lt(u.pos, target, Fixed::from_ratio(4, 5)))
            || (terminal && vec_distance_lt(u.pos, target, Fixed::from_ratio(1, 5)))
            || contact_hit
        {
            waypoints.remove(0);
            u.leg_ticks = 0;
            *waypoint_idx -= 1;
            if terminal && leader_none && target == end {
                let id = u.id;
                self.advance_unit_order_queue(id);
                return None;
            }
        }
        Some(NavGoal {
            flow_goal: target,
            precise_target: target,
            policy: RoutePolicy::Direct,
            direct_terminal_steer: true,
            is_terminal_waypoint: terminal,
            approach_kind: ApproachKind::Single,
            hover_for_unload: false,
            is_aggro_chase: false,
        })
    }

    /// Only explicit destinations belong in the Shift queue and its snapshots.
    /// The prefix before the active destination holds its remaining grid hops,
    /// in traversal order. It travels with the order through save and replay.
    #[expect(
        clippy::too_many_lines,
        reason = "classic grid routing coordinates parked density refresh, solver request flags, and prefix splicing"
    )]
    fn prepare_classic_move(
        &mut self,
        i: usize,
        domain: MoveDomain,
        over_cliff: bool,
        solver: &mut ClassicPathSolver,
        drive_course: bool,
        multi_unit_leaders: &[bool],
    ) -> Option<Vec2Fx> {
        let u = &self.units.dense_slice()[i];
        let UnitOrder::Move {
            waypoints,
            waypoint_idx,
            formation_offset,
            ..
        } = &u.order
        else {
            return None;
        };
        let pos = u.pos;
        let start = self.map.world_to_tile(pos);
        let last = *waypoint_idx + 1 == waypoints.len();
        let offset = if last {
            *formation_offset
        } else {
            Vec2Fx::ZERO
        };
        let target = self
            .map
            .clamp_world_pos(*waypoints.get(*waypoint_idx)? + offset);
        let goal = self.map.world_to_tile(target);
        // Intermediate points have a 16 px handoff, independent of the
        // tighter radius used to complete the order at its destination.
        let reach = Fixed::from_ratio(4, 5);
        let hops = &waypoints[..*waypoint_idx];
        let consumed = hops
            .iter()
            .take_while(|&&wp| vec_distance_lt(pos, wp, reach))
            .count();
        let next = hops.get(consumed).copied().unwrap_or(target);

        if !drive_course && hops.is_empty() && u.order.leader().is_none() {
            let detour = self.parked_detour(u, target, over_cliff, solver);
            if !detour.is_empty() {
                insert_hops(&mut self.units.dense_slice_mut()[i], detour);
                return Some(target);
            }
        }

        // A capped prefix ends early. Solve its continuation from the live
        // position, also checking both side cells on newly obstructed diagonals.
        let needs_route = (consumed == hops.len() && start.chebyshev_distance(goal) > 1)
            || !self.is_straight_segment_passable_ext(pos, next, domain, over_cliff);
        let route = if needs_route {
            self.units.dense_slice_mut()[i].guard_moving = true;
            self.refresh_parked_density(true);
            let u_ref = &self.units.dense_slice()[i];
            let u_is_submerged = u_ref.is_submerged;
            let avoid_low_clearance = multi_unit_leaders
                .get(u_ref.id.index as usize)
                .copied()
                .unwrap_or(false);
            let request =
                self.build_live_classic_request(u_ref, start, goal, 0, avoid_low_clearance);
            let (density, stamp): (&[i8], u64) = if u_is_submerged {
                (&[], 0)
            } else {
                (
                    &self.parked_density,
                    self.parked_density_tick.map_or(1, |t| t.saturating_add(1)),
                )
            };
            let view = self
                .pathing
                .classic_cost_view_cached_density(domain, over_cliff, density, stamp);
            Some(solver.solve(view, &request))
        } else {
            None
        };

        let u = &mut self.units.dense_slice_mut()[i];
        let UnitOrder::Move {
            waypoints,
            waypoint_idx,
            formation_offset,
            ..
        } = &mut u.order
        else {
            return None;
        };
        let mut endpoint = target;
        if consumed > 0 || route.is_some() {
            u.leg_ticks = 0;
        }
        if let Some(route) = route {
            let Some(&end) = route.waypoints.last() else {
                let id = u.id;
                self.advance_unit_order_queue(id);
                return None;
            };
            if !route.reached && end == start {
                // Already on the nearest reachable tile. Finish this leg locally.
                endpoint = end.to_world_center(self.map.tile_size);
                waypoints[*waypoint_idx] = endpoint;
                if last {
                    *formation_offset = Vec2Fx::ZERO;
                }
            }
            // Keep the requested goal while travelling to a substitute. A
            // closed passage can reopen before the unit gets there.
            // A complete drive course includes its terminal steering point
            // ahead of the explicit destination, just like a clear course.
            // Truncated solver results keep all 120 tile centers (`M21`).
            let count = if route.truncated || (route.reached && drive_course) {
                route.waypoints.len()
            } else if route.reached || end == start {
                route.waypoints.len() - 1
            } else {
                route.waypoints.len()
            }
            .min(MAX_WAYPOINTS);
            let steps = classic_hops(&route, pos, endpoint, self.map.tile_size).take(count);
            waypoints.splice(..*waypoint_idx, steps);
            *waypoint_idx = count;
        } else if consumed > 0 {
            waypoints.drain(..consumed);
            *waypoint_idx -= consumed;
        }

        Some(endpoint)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "classic grid goal tracks arrival, contact handoff, and SC-009 stuck-recovery node skips"
    )]
    fn classic_move_goal(
        &mut self,
        i: usize,
        domain: MoveDomain,
        over_cliff: bool,
        solver: &mut ClassicPathSolver,
        multi_unit_leaders: &[bool],
    ) -> Option<NavGoal> {
        let endpoint =
            self.prepare_classic_move(i, domain, over_cliff, solver, false, multi_unit_leaders)?;
        let u_ro = &self.units.dense_slice()[i];
        let contact_hit = match &u_ro.order {
            UnitOrder::Move {
                waypoints,
                waypoint_idx,
                ..
            } => {
                let tgt = if *waypoint_idx == 0 {
                    endpoint
                } else {
                    waypoints[0]
                };
                self.contact_covers_point(u_ro, tgt)
            }
            _ => false,
        };
        let u = &mut self.units.dense_slice_mut()[i];
        let UnitOrder::Move {
            waypoints,
            waypoint_idx,
            formation_offset,
            leader,
            ..
        } = &mut u.order
        else {
            return None;
        };
        let (pos, id) = (u.pos, u.id);
        let last = *waypoint_idx + 1 == waypoints.len();
        let terminal = last && *waypoint_idx == 0;
        let group = terminal && *formation_offset != Vec2Fx::ZERO;
        let mut precise = if *waypoint_idx == 0 {
            endpoint
        } else {
            waypoints[0]
        };
        let arrived = if terminal && !group {
            // M14 + M13: Current-position arrival without preview, plus contact coverage.
            within_goal(
                pos,
                u.motion.drive_pos,
                precise,
                arrival_radius(u.near_goal_ticks),
            ) || (contact_hit && leader.is_none())
        } else {
            let reach = self
                .map
                .tile_size
                .saturating_mul(Fixed::from_ratio(3, 4))
                .max(u.radius);
            vec_distance_le(pos, precise, reach) || contact_hit
        };
        if *waypoint_idx == 0 && arrived {
            if last {
                self.advance_unit_order_queue(id);
            } else {
                waypoints.remove(0);
                u.leg_ticks = 0;
            }
            return None;
        }
        if *waypoint_idx > 0 && contact_hit {
            waypoints.remove(0);
            u.leg_ticks = 0;
            *waypoint_idx -= 1;
            precise = if *waypoint_idx == 0 {
                endpoint
            } else {
                waypoints[0]
            };
        }
        // SC-009: Stuck-recovery and overshot-waypoint skip on classic grid routes (`W > 40/80/200/600` & `b > 30`).
        // Wall-blocked replanning (`W > 80 && b > 30`) applies on any active steering leg (`>= 1`),
        // including the final leg, while the remaining recovery rules require `>= 2` waypoints.
        if *waypoint_idx >= 1 && u.leg_ticks > 80 && u.wall_block_ticks > 30 {
            waypoints.drain(0..*waypoint_idx);
            *waypoint_idx = 0;
            u.leg_ticks = 0;
            u.wall_block_ticks = 0;
            return None;
        }
        if *waypoint_idx >= 2 {
            let cur_dist_sq_px = {
                let dx = pixel::pixels(precise.x - pos.x);
                let dy = pixel::pixels(precise.y - pos.y);
                dx * dx + dy * dy
            };
            if u.leg_ticks > 600 && leader.is_none() {
                waypoints.drain(0..*waypoint_idx);
                *waypoint_idx = 0;
                u.leg_ticks = 0;
                u.wall_block_ticks = 0;
                return None;
            }
            let mut skip_first = u.leg_ticks > 200 && cur_dist_sq_px < 3_600.0_f32;
            if !skip_first && u.leg_ticks > 40 && leader.is_none() {
                let next_wp = waypoints[1];
                let ndx = pixel::pixels(next_wp.x - pos.x);
                let ndy = pixel::pixels(next_wp.y - pos.y);
                if ndx * ndx + ndy * ndy < cur_dist_sq_px {
                    skip_first = true;
                }
            }
            if skip_first {
                waypoints.remove(0);
                *waypoint_idx -= 1;
                precise = waypoints[0];
            }
        }
        Some(NavGoal {
            flow_goal: precise,
            precise_target: precise,
            policy: RoutePolicy::Direct,
            direct_terminal_steer: true,
            is_terminal_waypoint: terminal,
            approach_kind: if group {
                ApproachKind::Group
            } else {
                ApproachKind::Single
            },
            hover_for_unload: false,
            is_aggro_chase: false,
        })
    }

    fn rebuild_spatial_grid_for_contacts(&mut self) {
        let has_non_air_jet_model = self.has_non_air_jet_model;
        let profiles = &self.unit_profiles;
        let default_profile = &self.default_unit_profile;
        let work_rules = &self.work_rules;
        self.spatial.rebuild_from_units_classified_with_landed(
            self.units.dense_slice(),
            true,
            |u| {
                if !has_non_air_jet_model
                    && u.move_domain != MoveDomain::Air
                    && !u.is_submerged
                    && u.altitude == Fixed::ZERO
                    && u.submerge_depth == Fixed::ZERO
                    && u.exact_height_px_bits.is_none()
                    && u.vertical_flight.is_none()
                {
                    (u.move_domain, false)
                } else {
                    let profile = profiles.get(u.unit_type.0).unwrap_or(default_profile);
                    let rules = work_rules.get(u.unit_type.0);
                    crate::combat::classify_unit_for_spatial(u, profile, rules)
                }
            },
            |u| {
                if u.move_domain != MoveDomain::Air
                    || u.altitude >= LANDING_HEIGHT
                    || u.is_submerged
                {
                    return false;
                }
                let profile = profiles.get(u.unit_type.0).unwrap_or(default_profile);
                profile.starts_landed_over_land || profile.land_on_ground
            },
        );
        self.spatial_combat_clean = true;
    }

    /// Resolves each mobile pair once after travel inside an L2-resident `ContactScratch` array,
    /// then fuses writeback, bridge/choke projection, tree contact, and turret transform refresh
    /// into a single sequential arena pass.
    #[expect(
        clippy::too_many_lines,
        clippy::cast_precision_loss,
        reason = "L2-resident pairwise contact resolution fused with choke projection and turret world transforms"
    )]
    fn buffer_contacts_and_update_turrets(&mut self) {
        let len = self.units.len();
        let tick_now = self.tick.0;
        let mut scratch = core::mem::take(&mut self.scratch_contact_bodies);
        let mut last_contacts = core::mem::take(&mut self.scratch_contact_last);

        let mut arrival_cascades = core::mem::take(&mut self.tick_scratch.arrival_cascades);
        arrival_cascades.clear();
        if len > 1 {
            self.rebuild_spatial_grid_for_contacts();
            self.spatial.reset_cell_pending_slack();
            scratch.clear();
            scratch.reserve(len.saturating_sub(scratch.capacity()));
            last_contacts.clear();
            last_contacts.resize(len, u32::MAX);
            // SC-031: Reuse sparse boarding targets buffer instead of allocating 40KB per tick.
            let mut boarding_targets = core::mem::take(&mut self.scratch_boarding_targets);
            boarding_targets.clear();
            let profiles = &self.unit_profiles;
            let default_profile = &self.default_unit_profile;
            let work_rules = &self.work_rules;
            let mut max_pending_l1_raw: i32 = 0;
            let mut max_air_pending_l1_raw: i32 = 0;
            for (idx, u) in self.units.dense_slice().iter().enumerate() {
                let profile = profiles.get(u.unit_type.0).unwrap_or(default_profile);
                let pushable = can_be_pushed(u);
                let landed = u.move_domain == MoveDomain::Air
                    && (profile.starts_landed_over_land || profile.land_on_ground)
                    && u.altitude < LANDING_HEIGHT
                    && !u.is_submerged;
                let air_layer = crate::spatial::unit_is_air_sep(u);
                let boarding = match u.order {
                    UnitOrder::BoardTransport { transport } => Some(transport),
                    UnitOrder::PickupPassenger { passenger } => Some(passenger),
                    _ => None,
                };
                if let Some(target_id) = boarding {
                    boarding_targets.push((idx, target_id));
                }
                let softness = work_rules
                    .get(u.unit_type.0)
                    .map_or(0, |r| r.soft_collision_on_all);
                let leader_opt = u.order.leader();
                let is_idle_completed =
                    matches!(u.order, UnitOrder::Idle) && u.last_completed_order_id.is_some();
                let is_group_mover = matches!(
                    u.order,
                    UnitOrder::Move { .. } | UnitOrder::AttackMove { .. }
                ) && u.active_order_id.is_some();
                let order_group_id = if is_idle_completed {
                    u.last_completed_order_id.map_or(0, |oid| oid.0)
                } else if is_group_mover {
                    u.active_order_id.map_or(0, |oid| oid.0)
                } else {
                    0
                };
                let flags = u8::from(pushable)
                    | (u8::from(landed) << 1)
                    | (u8::from(air_layer) << 2)
                    | (u8::from(u.is_submerged) << 3)
                    | (u8::from(u.regroup_ticks != 0) << 4)
                    | (u8::from(leader_opt.is_some()) << 5)
                    | (u8::from(boarding.is_some()) << 6);
                let order_flags = u8::from(is_idle_completed) | (u8::from(is_group_mover) << 1);
                let p_l1 = u
                    .pending_sep_disp
                    .x
                    .to_raw()
                    .saturating_abs()
                    .saturating_add(u.pending_sep_disp.y.to_raw().saturating_abs());
                if p_l1 > max_pending_l1_raw {
                    max_pending_l1_raw = p_l1;
                }
                if air_layer && p_l1 > max_air_pending_l1_raw {
                    max_air_pending_l1_raw = p_l1;
                }
                let (sep_cell, sep_row) = self.spatial.sep_cell_and_row_for(u.pos);
                if p_l1 > 0 && (!air_layer || landed) {
                    self.spatial.record_cell_pending_slack_idx(
                        sep_cell,
                        sep_row,
                        p_l1.unsigned_abs(),
                    );
                }
                let sep_cell_u16 = u16::try_from(sep_cell).unwrap_or(u16::MAX);
                let sep_slot = if air_layer {
                    self.spatial.air_slot_for_dense(idx)
                } else {
                    self.spatial.sep_slot_for_dense(idx)
                };
                scratch.push(ContactScratch {
                    id: u.id,
                    pos: u.pos,
                    pending: u.pending_sep_disp,
                    creation_seq: u.creation_seq,
                    leader: leader_opt.unwrap_or(UnitId::new(0, 0)),
                    order_group_id,
                    radius: u.radius,
                    mass: profile.mass(u.is_deployed) as f32,
                    sep_cell_u16,
                    sep_slot,
                    leg_ticks: u.leg_ticks,
                    team: u.team,
                    softness,
                    flags,
                    order_flags,
                });
            }

            let has_recent_exits = !self.recent_transport_exits.is_empty();
            let has_any_boarding = !boarding_targets.is_empty();
            let max_target_radius = self.max_target_radius;
            let max_air = self.spatial.max_air_radius();
            let recent_exits = &self.recent_transport_exits;
            let lookup_boarding = |idx: usize| -> Option<UnitId> {
                boarding_targets
                    .binary_search_by_key(&idx, |&(k, _)| k)
                    .ok()
                    .map(|p| boarding_targets[p].1)
            };
            let mut sep_overflow = core::mem::take(&mut self.tick_scratch.sep_overflow);
            sep_overflow.clear();

            for i in 0..len {
                let me = scratch[i];
                if !me.can_be_pushed() {
                    continue;
                }
                let Ok(i_u32) = u32::try_from(i) else {
                    continue;
                };
                let id = me.id;
                let pos = me.pos;
                let radius = me.radius;
                let team = me.team;
                let air_layer = me.air_layer();
                let landed = me.landed();
                let submerged = me.is_submerged();
                let boarding = if has_any_boarding && me.has_boarding() {
                    lookup_boarding(i)
                } else {
                    None
                };
                let recent_carrier = has_recent_exits
                    .then(|| {
                        recent_exits
                            .iter()
                            .find(|(pid, _, _)| *pid == id)
                            .map(|(_, cid, _)| *cid)
                    })
                    .flatten();
                let owner = me.creation_seq;
                let my_softness = me.softness;
                let mine = ContactBody {
                    id,
                    leader: me.leader(),
                    regrouping: me.regrouping(),
                    leg_ticks: me.leg_ticks,
                    mass: me.mass,
                };
                let mut pending = me.pending;
                let my_eff = pos + pending;
                let (my_sep_cell, my_sep_row) = if me.sep_cell_u16 == u16::MAX {
                    self.spatial.sep_cell_and_row_for(pos)
                } else {
                    let c = usize::from(me.sep_cell_u16);
                    (c, self.spatial.sep_row_of_cell(c))
                };
                let my_l1_raw = pending
                    .x
                    .to_raw()
                    .saturating_abs()
                    .saturating_add(pending.y.to_raw().saturating_abs());
                let my_old_q7 = crate::spatial::pending_l1_to_q7(my_l1_raw.unsigned_abs());
                let other_disp_slack = Fixed::from_raw(max_pending_l1_raw);
                let query = radius + max_target_radius + other_disp_slack;
                let mut last_contact: u32 = u32::MAX;

                // SC-012: Collect up to 10 nearest eligible separation candidates in a fixed stack
                // buffer (overlapping pairs prioritized at priority 0) before applying impulses.
                // When more than 10 candidates overlap a single unit, collect into `sep_overflow`
                // and replay the canonical coarse-grid `(air_first, coarse_cell, Reverse(dense_idx))`
                // cutoff order so fine separation sub-cells stay bit-identical on cutoff ties.
                let mut top10: [(u64, u32, bool); 10] = [(u64::MAX, 0, false); 10];
                let mut top10_len = 0_usize;
                let mut overflow_active = false;
                let mut consider = |other_dense_idx: u32,
                                    from_air_index: bool,
                                    exact_d_sq: Option<u64>,
                                    pre_filtered_seq: bool| {
                    if other_dense_idx == i_u32 {
                        return;
                    }
                    let o_idx = other_dense_idx as usize;
                    let key = if let Some(ed_sq) = exact_d_sq {
                        ed_sq
                    } else {
                        let Some(other) = scratch.get(o_idx) else {
                            return;
                        };
                        if from_air_index && landed != other.landed() {
                            return;
                        }
                        let delta = my_eff - (other.pos + other.pending);
                        let sum_r = radius + other.radius;
                        let dx = i64::from(delta.x.to_raw());
                        let dy = i64::from(delta.y.to_raw());
                        let d_sq = dx.saturating_mul(dx).saturating_add(dy.saturating_mul(dy));
                        let sr = i64::from(sum_r.to_raw());
                        if d_sq >= sr.saturating_mul(sr) {
                            return;
                        }
                        u64::try_from(d_sq.max(0)).unwrap_or(u64::MAX)
                    };
                    if has_any_boarding || has_recent_exits || !pre_filtered_seq {
                        let Some(other) = scratch.get(o_idx) else {
                            return;
                        };
                        let neighbor = other.id;
                        if neighbor == id
                            || boarding == Some(neighbor)
                            || recent_carrier == Some(neighbor)
                        {
                            return;
                        }
                        if air_layer == from_air_index
                            && other.creation_seq < owner
                            && other.can_be_pushed()
                        {
                            return;
                        }
                        if (has_any_boarding
                            && other.has_boarding()
                            && lookup_boarding(o_idx) == Some(id))
                            || (has_recent_exits
                                && recent_exits
                                    .iter()
                                    .any(|&(pid, cid, _)| pid == neighbor && cid == id))
                        {
                            return;
                        }
                    }
                    if !overflow_active && top10_len < 10 {
                        top10[top10_len] = (key, other_dense_idx, from_air_index);
                        top10_len += 1;
                    } else {
                        if !overflow_active {
                            overflow_active = true;
                            sep_overflow.clear();
                            sep_overflow.extend_from_slice(&top10[..top10_len]);
                        }
                        sep_overflow.push((key, other_dense_idx, from_air_index));
                    }
                };

                if air_layer {
                    let air_other_slack = Fixed::from_raw(max_air_pending_l1_raw);
                    let air_query = if max_air > Fixed::ZERO {
                        radius
                            .saturating_add(max_air)
                            .saturating_add(air_other_slack)
                            .min(query)
                    } else {
                        query
                    };
                    self.spatial.for_each_air_sep_exact_until(
                        my_eff,
                        radius,
                        air_query,
                        i_u32,
                        owner,
                        landed,
                        |didx, exact_d_sq, has_exact_seq| {
                            consider(didx, true, exact_d_sq, has_exact_seq);
                            true
                        },
                    );
                }
                if !air_layer || landed {
                    self.spatial.for_each_surface_sep_exact_until(
                        my_eff,
                        radius,
                        query,
                        other_disp_slack,
                        i_u32,
                        !air_layer,
                        owner,
                        submerged,
                        |node, exact_d_sq| {
                            if air_layer && landed && node.is_landed_air() {
                                return true;
                            }
                            consider(
                                node.dense_idx(),
                                false,
                                exact_d_sq,
                                !air_layer && node.has_exact_seq(),
                            );
                            true
                        },
                    );
                }

                if top10_len == 0 {
                    continue;
                }

                if overflow_active {
                    top10_len = resolve_sep_overflow(
                        &mut sep_overflow,
                        &scratch,
                        &self.spatial,
                        &mut top10,
                    );
                }

                // Sort selected nearest contacts deterministically by `(key, dense_idx)`.
                // Inline insertion sort avoids out-of-line driftsort calls for `len <= 10`.
                let slice = &mut top10[..top10_len];
                if slice.len() == 2 {
                    if (slice[1].0, slice[1].1) < (slice[0].0, slice[0].1) {
                        slice.swap(0, 1);
                    }
                } else if slice.len() > 2 {
                    for s_i in 1..slice.len() {
                        let cur = slice[s_i];
                        let cur_key = (cur.0, cur.1);
                        let mut s_j = s_i;
                        while s_j > 0 && (slice[s_j - 1].0, slice[s_j - 1].1) > cur_key {
                            slice[s_j] = slice[s_j - 1];
                            s_j -= 1;
                        }
                        slice[s_j] = cur;
                    }
                }
                for &(_, other_dense_idx, _) in slice.iter() {
                    let o_idx = other_dense_idx as usize;
                    let Some(other) = scratch.get_mut(o_idx) else {
                        continue;
                    };
                    let neighbor = other.id;
                    let delta = (pos + pending) - (other.pos + other.pending);
                    let softness = my_softness.max(other.softness);
                    let Some(push) = contact_push(delta, radius + other.radius, softness) else {
                        continue;
                    };
                    // SC-010: Same-group (`ac`) arrival cascade: when an arrived teammate (`Idle`
                    // with `last_completed_order_id == group_id`) touches a moving squadmate on
                    // that same squad order, mark the moving unit arrived.
                    if team == other.team
                        && me.order_group_id != 0
                        && me.order_group_id == other.order_group_id
                    {
                        if me.is_group_mover() && other.is_idle_completed() {
                            arrival_cascades.push(id);
                        } else if other.is_group_mover() && me.is_idle_completed() {
                            arrival_cascades.push(neighbor);
                        }
                    }
                    if other.can_be_pushed() {
                        let theirs = ContactBody {
                            id: other.id,
                            leader: other.leader(),
                            regrouping: other.regrouping(),
                            leg_ticks: other.leg_ticks,
                            mass: other.mass,
                        };
                        let other_old_l1 = other
                            .pending
                            .x
                            .to_raw()
                            .saturating_abs()
                            .saturating_add(other.pending.y.to_raw().saturating_abs());
                        let fraction = mine.share(theirs, team == other.team);
                        pending += push.scaled(1.0 - fraction);
                        other.pending -= push.scaled(fraction);
                        let other_eff = other.pos + other.pending;
                        let other_l1 = other
                            .pending
                            .x
                            .to_raw()
                            .saturating_abs()
                            .saturating_add(other.pending.y.to_raw().saturating_abs());
                        if other_l1 > max_pending_l1_raw {
                            max_pending_l1_raw = other_l1;
                        }
                        if other.air_layer() {
                            if other_l1 > max_air_pending_l1_raw {
                                max_air_pending_l1_raw = other_l1;
                            }
                            self.spatial
                                .update_air_eff_pos_slot(other.sep_slot, other_eff);
                        } else {
                            self.spatial
                                .update_sep_eff_pos_slot(other.sep_slot, other_eff);
                        }
                        if (!other.air_layer() || other.landed())
                            && crate::spatial::pending_l1_to_q7(other_l1.unsigned_abs())
                                > crate::spatial::pending_l1_to_q7(other_old_l1.unsigned_abs())
                        {
                            let (other_sep_cell, other_sep_row) = if other.sep_cell_u16 == u16::MAX
                            {
                                self.spatial.sep_cell_and_row_for(other.pos)
                            } else {
                                let c = usize::from(other.sep_cell_u16);
                                (c, self.spatial.sep_row_of_cell(c))
                            };
                            self.spatial.record_cell_pending_slack_idx(
                                other_sep_cell,
                                other_sep_row,
                                other_l1.unsigned_abs(),
                            );
                        }
                        other.mark_touched();
                        last_contacts[o_idx] = i_u32;
                    } else {
                        pending += push.scaled(1.0);
                    }
                    last_contact = other_dense_idx;
                }
                let my_new_l1 = pending
                    .x
                    .to_raw()
                    .saturating_abs()
                    .saturating_add(pending.y.to_raw().saturating_abs());
                if my_new_l1 > max_pending_l1_raw {
                    max_pending_l1_raw = my_new_l1;
                }
                let my_new_eff = pos + pending;
                if air_layer {
                    if my_new_l1 > max_air_pending_l1_raw {
                        max_air_pending_l1_raw = my_new_l1;
                    }
                    self.spatial
                        .update_air_eff_pos_slot(me.sep_slot, my_new_eff);
                } else {
                    self.spatial
                        .update_sep_eff_pos_slot(me.sep_slot, my_new_eff);
                }
                if (!air_layer || landed)
                    && crate::spatial::pending_l1_to_q7(my_new_l1.unsigned_abs()) > my_old_q7
                {
                    self.spatial.record_cell_pending_slack_idx(
                        my_sep_cell,
                        my_sep_row,
                        my_new_l1.unsigned_abs(),
                    );
                }
                let my_slot = &mut scratch[i];
                my_slot.pending = pending;
                if last_contact != u32::MAX {
                    my_slot.mark_touched();
                    last_contacts[i] = last_contact;
                }
            }
            self.tick_scratch.sep_overflow = sep_overflow;
            self.scratch_boarding_targets = boarding_targets;
        }

        if !arrival_cascades.is_empty() {
            arrival_cascades.sort_unstable();
            arrival_cascades.dedup();
            for &cid in &arrival_cascades {
                let near_dest = self.units.get(cid).is_some_and(|u| {
                    let (waypoints, waypoint_idx, formation_offset) = match &u.order {
                        UnitOrder::Move {
                            waypoints,
                            waypoint_idx,
                            formation_offset,
                            ..
                        }
                        | UnitOrder::AttackMove {
                            waypoints,
                            waypoint_idx,
                            formation_offset,
                            ..
                        } => (waypoints, *waypoint_idx, *formation_offset),
                        _ => return false,
                    };
                    let Some(&wp) = waypoints.get(waypoint_idx) else {
                        return false;
                    };
                    let is_last = waypoint_idx + 1 >= waypoints.len();
                    if !is_last {
                        return false;
                    }
                    let goal = self.map.clamp_world_pos(wp + formation_offset);
                    // Only cascade arrival when the mover is actually within the destination
                    // clearing (`<= 100 px`) and unobstructed to the goal, so congested columns
                    // crossing a narrow bridge never halt prematurely on the bridge.
                    vec_distance_le(u.pos, goal, Fixed::from_int(5))
                        && self.is_straight_segment_passable_ext(
                            u.pos,
                            wp,
                            u.move_domain,
                            self.profile_for(u.unit_type).over_cliff,
                        )
                });
                if near_dest {
                    self.advance_unit_order_queue(cid);
                }
            }
        }

        // Single fused sequential pass: write back contact impulses, apply bridge/choke lateral
        // projection, resolve standing trees, and update hierarchical turret world transforms.
        let has_trees = !self.trees().is_empty();
        let has_scratch = len > 1 && scratch.len() == len;
        let has_any_bridge = self.pathing.has_any_bridge();
        for i in 0..len {
            let (check_choke, u_pos, u_domain, u_over_cliff, u_vel) = {
                let u_mut = &mut self.units.dense_slice_mut()[i];
                if has_scratch {
                    let sc = scratch[i];
                    if u_mut.pending_sep_disp != sc.pending {
                        u_mut.pending_sep_disp = sc.pending;
                    }
                    if sc.is_touched() {
                        let lc_idx = last_contacts[i];
                        u_mut.motion.last_contact_id = if lc_idx == u32::MAX {
                            None
                        } else {
                            scratch.get(lc_idx as usize).map(|s| s.id)
                        };
                        u_mut.motion.last_contact_tree = None;
                        u_mut.motion.last_contact_tick = Some(tick_now);
                    }
                }
                let profile = self
                    .unit_profiles
                    .get(u_mut.unit_type.0)
                    .unwrap_or(&self.default_unit_profile);
                if !u_mut.is_embarked() && !u_mut.turrets.is_empty() {
                    if let Some(hot) = self.unit_hot_cache.get(u_mut.unit_type.0) {
                        u_mut.update_turret_world_transforms_fast(
                            profile,
                            hot.has_turret_hierarchy,
                            hot.turrets_topo_ordered,
                        );
                    } else {
                        u_mut.update_turret_world_transforms(profile);
                    }
                }
                let over_cliff = profile.over_cliff;
                let need_choke = u_mut.order.leader().is_some()
                    && u_mut.pending_sep_disp != Vec2Fx::ZERO
                    && u_mut.vel != Vec2Fx::ZERO
                    && (has_any_bridge
                        || !self
                            .pathing
                            .is_domain_uniformly_passable(u_mut.move_domain, over_cliff));
                (
                    need_choke,
                    u_mut.pos,
                    u_mut.move_domain,
                    over_cliff,
                    u_mut.vel,
                )
            };
            if check_choke {
                let tile = self.map.world_to_tile(u_pos);
                if (has_any_bridge && self.map.tile_at(tile) == Some(TerrainKind::Bridge))
                    || self.pathing.is_choke_tile(tile, u_domain, u_over_cliff)
                {
                    // Let convoys advance through narrow gaps while yielding laterally.
                    let forward = vec_normalized_or_zero(u_vel);
                    let u_mut = &mut self.units.dense_slice_mut()[i];
                    let along = dot_fx(u_mut.pending_sep_disp, forward);
                    if along < Fixed::ZERO {
                        u_mut.pending_sep_disp -= forward.scale(along);
                    }
                }
            }
            if has_trees {
                self.buffer_tree_contacts(i);
            }
        }
        self.tick_scratch.arrival_cascades = arrival_cascades;
        self.scratch_contact_bodies = scratch;
        self.scratch_contact_last = last_contacts;
    }

    fn buffer_tree_contacts(&mut self, i: usize) {
        let u = &self.units.dense_slice()[i];
        if !matches!(
            u.move_domain,
            MoveDomain::Land | MoveDomain::Hover | MoveDomain::Amphibious
        ) || u.is_submerged
            || !can_be_pushed(u)
        {
            return;
        }
        let (pos, radius) = (u.pos, u.radius);
        let mut pending = u.pending_sep_disp;
        let mut last_tree_contact: Option<usize> = None;
        let tile = self.map.world_to_tile(pos + pending);
        let reach = radius + Fixed::from_ratio(3, 20);
        let cells = reach
            .to_raw()
            .unsigned_abs()
            .div_ceil(self.map.tile_size.to_raw().unsigned_abs().max(1))
            .cast_signed();
        let mass = self.profile_for(u.unit_type).mass(u.is_deployed);
        let my_softness = self.work_rules_ref(u.unit_type).soft_collision_on_all;
        for ty in tile.y - cells..=tile.y + cells {
            for tx in tile.x - cells..=tile.x + cells {
                for n in 0..self.tree_indices_in_tile(tx, ty).len() {
                    let idx = self.tree_indices_in_tile(tx, ty)[n];
                    let tree = self.trees()[idx];
                    if !tree.felled
                        && let Some(push) =
                            contact_push((pos + pending) - tree.pos, reach, my_softness)
                    {
                        let damage =
                            f32::from_bits(crate::unit::precision::Single::ratio(mass, 3_000))
                                * f32::from_bits(crate::unit::precision::Single::from_int(
                                    tree.max_hp,
                                ))
                                * 0.06;
                        if !self.hit_tree(idx, damage, tree.pos - pos) {
                            pending += push.scaled(1.0);
                            last_tree_contact = Some(idx);
                        }
                    }
                }
            }
        }
        let tick_now = self.tick.0;
        let u_mut = &mut self.units.dense_slice_mut()[i];
        u_mut.pending_sep_disp = pending;
        if let Some(tidx) = last_tree_contact {
            u_mut.motion.last_contact_id = None;
            u_mut.motion.last_contact_tree = Some(tidx);
            u_mut.motion.last_contact_tick = Some(tick_now);
        }
    }

    /// Picks the orbit direction (`+1` CW or `-1` CCW) around `center` whose tangent aligns
    /// with the aircraft's current heading, falling back to `fallback_dir` when nearly radial
    /// or centered. This keeps circle-strafing and engagement entries strictly mirror-symmetric
    /// across North/South (and arbitrary heading reflections) instead of biasing one side.
    fn natural_orbit_dir(
        &self,
        unit_id: UnitId,
        pos: Vec2Fx,
        center: Vec2Fx,
        fallback_dir: i8,
    ) -> i8 {
        let from_center = pos - center;
        if vec_length(from_center) <= Fixed::from_ratio(1, 8) {
            return fallback_dir;
        }
        let radial = vec_normalized_or_zero(from_center);
        let fwd = Vec2Fx::from_angle(self.units.get(unit_id).map_or(AngleFx::ZERO, |u| u.heading));
        let cw_tangent = Vec2Fx::new(radial.y.saturating_neg(), radial.x);
        let cw_dot = dot_fx(fwd, cw_tangent);
        if cw_dot > Fixed::from_ratio(1, 16) {
            1
        } else if cw_dot < Fixed::from_ratio(-1, 16) {
            -1
        } else {
            fallback_dir
        }
    }

    /// Computes a deterministic circle-strafe / orbit steering goal around `center` for fixed-wing aircraft.
    fn compute_orbit_goal(
        &self,
        pos: Vec2Fx,
        center: Vec2Fx,
        orbit_radius: Fixed,
        orbit_dir: i8,
    ) -> NavGoal {
        let from_center = pos - center;
        let dist = vec_length(from_center);
        let radial = if dist > Fixed::from_ratio(1, 8) {
            vec_normalized_or_zero(from_center)
        } else {
            Vec2Fx::new(Fixed::ONE, Fixed::ZERO)
        };
        let tangent = if orbit_dir >= 0 {
            Vec2Fx::new(radial.y.saturating_neg(), radial.x)
        } else {
            Vec2Fx::new(radial.y, radial.x.saturating_neg())
        };
        // Blend tangent orbit with smooth radial correction so jets converge cleanly onto `orbit_radius`.
        let radial_err = orbit_radius.saturating_sub(dist);
        let radial_pull = radial_err
            .saturating_div(orbit_radius.max(Fixed::ONE))
            .clamp(Fixed::NEG_ONE, Fixed::ONE);
        let steer_dir = vec_normalized_or_zero(tangent + radial.scale(radial_pull));
        let mut target = self
            .map
            .clamp_world_pos(pos + steer_dir.scale(Fixed::from_int(6)));
        if vec_distance_lt(target, pos, Fixed::ONE) {
            let map_center = Vec2Fx::new(
                self.map.world_width().saturating_mul(Fixed::HALF),
                self.map.world_height().saturating_mul(Fixed::HALF),
            );
            let inward = vec_normalized_or_zero(map_center - pos);
            if inward != Vec2Fx::ZERO {
                target = self
                    .map
                    .clamp_world_pos(pos + inward.scale(Fixed::from_int(6)));
            }
        }
        NavGoal {
            flow_goal: target,
            precise_target: target,
            policy: RoutePolicy::Direct,
            direct_terminal_steer: true,
            is_terminal_waypoint: false,
            approach_kind: ApproachKind::Single,
            hover_for_unload: false,
            is_aggro_chase: false,
        }
    }

    /// Builds tile-by-tile steering nodes for a non-air `AttackTarget` approach (`G02`/`G03`/`G08`).
    #[expect(
        clippy::too_many_arguments,
        reason = "path planning requires live unit, domain, clearance, range tolerance, and shared solver"
    )]
    fn plan_attack_approach_nodes(
        &mut self,
        dense_idx: usize,
        pos: Vec2Fx,
        t_pos: Vec2Fx,
        move_domain: MoveDomain,
        over_cliff: bool,
        goal_radius: u16,
        solver: &mut ClassicPathSolver,
    ) -> Vec<Vec2Fx> {
        let mut new_nodes = Vec::new();
        let clear_line = self
            .pathing
            .is_domain_uniformly_passable(move_domain, over_cliff)
            || self.is_straight_segment_passable_ext(pos, t_pos, move_domain, over_cliff);
        if clear_line {
            let delta = t_pos - pos;
            let (first, count) = steering_range(delta);
            let direction = travel_direction(hull_bearing(delta));
            new_nodes.extend(
                (first..=count)
                    .map(|n| pos + direction.scale(Fixed::from_raw(n * Fixed::SCALE)))
                    .chain([t_pos])
                    .take(MAX_WAYPOINTS - 1),
            );
        } else if let Some(u_live) = self.units.get_dense(dense_idx) {
            let start_tile = self.map.world_to_tile(pos);
            let goal_tile = self.map.clamp_tile(self.map.world_to_tile(t_pos));
            let req =
                self.build_live_classic_request(u_live, start_tile, goal_tile, goal_radius, false);
            let (density, stamp): (&[i8], u64) = if u_live.is_submerged {
                (&[], 0)
            } else {
                (
                    &self.parked_density,
                    self.parked_density_tick.map_or(1, |t| t.saturating_add(1)),
                )
            };
            let view = self.pathing.classic_cost_view_cached_density(
                move_domain,
                over_cliff,
                density,
                stamp,
            );
            let result = solver.solve(view, &req);
            if result.reached && !result.waypoints.is_empty() {
                new_nodes.extend(
                    result
                        .waypoints
                        .into_iter()
                        .take(MAX_WAYPOINTS - 1)
                        .map(|tile| self.map.tile_to_world_center(tile)),
                );
            }
        }
        if new_nodes.is_empty() {
            new_nodes.push(t_pos);
        }
        new_nodes
    }

    /// Advances tile-by-tile steering nodes for non-air `AttackTarget` approach (`G02`/`G03`/`G08`),
    /// preserving the exact 1-tile steering distance for yaw limits and 1-tick path-planning
    /// readiness for non-melee ground/naval units.
    #[expect(
        clippy::too_many_arguments,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "attack approach mirrors classic path planning with range tolerance"
    )]
    fn step_attack_approach_goal(
        &mut self,
        dense_idx: usize,
        unit_id: UnitId,
        pos: Vec2Fx,
        t_pos: Vec2Fx,
        move_domain: MoveDomain,
        over_cliff: bool,
        max_weapon_range: Fixed,
        solver: &mut ClassicPathSolver,
    ) -> Option<NavGoal> {
        let u_ref = self.units.get_dense(dense_idx)?;
        let is_melee = self.profile_for(u_ref.unit_type).is_melee;
        let range_px = pixel::pixels(max_weapon_range);
        let goal_radius = if range_px > 58.0_f32 {
            ((range_px - 41.0_f32) / (20.0_f32 * 1.414_f32)).max(0.0_f32) as u16
        } else {
            0
        };
        let delta_x = pixel::pixels(t_pos.x) - pixel::pixels(pos.x);
        let delta_y = pixel::pixels(t_pos.y) - pixel::pixels(pos.y);
        let d_sq_px = delta_x * delta_x + delta_y * delta_y;

        let wall_stuck = self
            .units
            .get_dense(dense_idx)
            .is_some_and(|u| u.leg_ticks > 80 && u.wall_block_ticks > 30);
        if wall_stuck && let Some(u_mut) = self.units.get_dense_mut(dense_idx) {
            u_mut.leg_ticks = 0;
            u_mut.wall_block_ticks = 0;
        }
        let (had_nodes, needs_plan, pending_before) = {
            let state = self.attack_path_mut(unit_id);
            let pending = state.pending_first_tick;
            state.pending_first_tick = false;
            state.refresh_ticks = state.refresh_ticks.saturating_sub(1).min(90);
            while let Some(&front) = state.nodes.first() {
                let reach = if state.nodes.len() == 1 {
                    Fixed::from_ratio(1, 5)
                } else {
                    Fixed::from_ratio(4, 5)
                };
                if vec_distance_lt(pos, front, reach) {
                    state.nodes.remove(0);
                } else {
                    break;
                }
            }
            let drift_px = (pixel::pixels(t_pos.x) - pixel::pixels(state.planned_target.x))
                .abs()
                .max((pixel::pixels(t_pos.y) - pixel::pixels(state.planned_target.y)).abs());
            let replan_thresh = if is_melee {
                (range_px - 1.0_f32).max(12.0_f32)
            } else {
                12.0_f32
            };
            // P2CM-039: Replan immediately if target jumped (e.g. Shift-queued AttackTarget transition).
            let jumped_target = drift_px > (replan_thresh * 4.0_f32).max(80.0_f32);
            let need = state.nodes.is_empty()
                || wall_stuck
                || jumped_target
                || (state.refresh_ticks == 0 && drift_px > replan_thresh);
            (!state.nodes.is_empty(), need, pending)
        };

        if needs_plan {
            let new_nodes = self.plan_attack_approach_nodes(
                dense_idx,
                pos,
                t_pos,
                move_domain,
                over_cliff,
                goal_radius,
                solver,
            );
            let state = self.attack_path_mut(unit_id);
            state.nodes = new_nodes;
            state.planned_target = t_pos;
            state.refresh_ticks = 90;
            // Non-melee ground/naval units wait 1 update for freshly submitted path nodes to arrive.
            let direct_immediate = d_sq_px < 810_000.0_f32 && is_melee;
            if !had_nodes && !pending_before && !direct_immediate {
                state.pending_first_tick = true;
                return None;
            }
        }

        let (target_node, is_terminal) = {
            let state = self.attack_path_mut(unit_id);
            let node = *state.nodes.first()?;
            (node, state.nodes.len() == 1)
        };
        Some(NavGoal {
            flow_goal: self.map.clamp_world_pos(target_node),
            precise_target: target_node,
            policy: RoutePolicy::Direct,
            direct_terminal_steer: true,
            is_terminal_waypoint: is_terminal,
            approach_kind: ApproachKind::Single,
            hover_for_unload: false,
            is_aggro_chase: false,
        })
    }

    /// Resolves the active target (or post-kill retreat continuation) for a Bomber attack run (`G27`).
    /// Returns `Some((active_target, live_target_pos))` to continue the run, or `None` if the order ended.
    fn resolve_bomber_attack_target(
        &mut self,
        unit_id: UnitId,
        team: TeamId,
        pos: Vec2Fx,
        target: UnitId,
        binding: Option<(u8, u32)>,
    ) -> Option<(UnitId, Option<Vec2Fx>)> {
        let bound_pos = match binding {
            Some((slot, generation)) => self.attachment_target(team, target, slot, generation),
            None => None,
        };
        let valid_pos = if binding.is_some() && bound_pos.is_none() {
            None
        } else {
            self.units.get(target).and_then(|t| {
                let center = bound_pos.or_else(|| {
                    t.target_position(self.units.get(unit_id)?.ordered_socket(target))
                })?;
                let hostile_visible = Self::are_teams_hostile(team, t.team)
                    && !t.is_embarked()
                    && self.fog.unit_visibility_with_id(
                        team,
                        t.id,
                        t.team,
                        center,
                        t.is_stealth,
                        t.is_submerged,
                    ) == UnitVisibility::Visible;
                (hostile_visible && self.unit_can_engage_target(unit_id, target)).then_some(center)
            })
        };
        if let Some(t_pos) = valid_pos {
            let bstate = self.bomber_state_mut(unit_id);
            bstate.last_target_pos = t_pos;
            bstate.has_last_target_pos = true;
            return Some((target, Some(t_pos)));
        }

        let exhausted = self
            .get_bomber_state(unit_id)
            .is_some_and(|s| s.search_exhausted);
        if !exhausted {
            let clear_dead_primary = self
                .units
                .get(unit_id)
                .and_then(|u| u.primary_target)
                .is_some_and(|pt| self.units.get(pt).is_none());
            if clear_dead_primary && let Some(u) = self.units.get_mut(unit_id) {
                u.primary_target = None;
                u.primary_target_slot = None;
            }
            let scan_range = self
                .unit_max_weapon_range(unit_id)
                .saturating_add(Fixed::from_int(10));
            if let Some((new_id, new_pos)) =
                self.find_nearest_enemy_for_bomber_retarget(unit_id, team, pos, scan_range)
            {
                if let Some(u) = self.units.get_mut(unit_id) {
                    u.order = UnitOrder::AttackTarget { target: new_id };
                    u.primary_target = Some(new_id);
                    u.primary_target_slot = None;
                    u.reset_order_progress();
                    u.formation_leader_reverse_ok = false;
                }
                let bstate = self.bomber_state_mut(unit_id);
                bstate.last_target_pos = new_pos;
                bstate.has_last_target_pos = true;
                return Some((new_id, Some(new_pos)));
            }
            let bstate = self.bomber_state_mut(unit_id);
            bstate.search_exhausted = true;
            bstate.retreating = true;
        }

        let keep_retreating = self
            .get_bomber_state(unit_id)
            .is_some_and(|s| s.has_last_target_pos && s.retreating);
        if !keep_retreating {
            self.advance_unit_order_queue(unit_id);
            return None;
        }
        Some((target, None))
    }

    /// Advances the Bomber attack-run state machine (`G27`): caches approach bearing,
    /// enters the 600 px turnaround leg once within 100 px while energy-locked, exits at
    /// `energy >= 0.6 * max` and (`d_sq >= 40_000` or `energy >= max`), and rescans within
    /// `global_range + 200 px` on target death before retreating.
    fn step_bomber_attack_goal(
        &mut self,
        unit_id: UnitId,
        team: TeamId,
        pos: Vec2Fx,
        _stance: rw_types::Stance,
        target: UnitId,
        binding: Option<(u8, u32)>,
    ) -> Option<NavGoal> {
        let (active_target, live_target_pos) =
            self.resolve_bomber_attack_target(unit_id, team, pos, target, binding)?;
        if live_target_pos.is_some()
            && self.unit_max_weapon_range_for_target(unit_id, active_target) <= Fixed::ZERO
        {
            self.advance_unit_order_queue(unit_id);
            return None;
        }

        let (energy_f32, max_energy_f32, locked) =
            self.units
                .get(unit_id)
                .map_or((0.0_f32, 0.0_f32, false), |u| {
                    (
                        u.energy_balance(),
                        u.max_energy.to_f32(),
                        u.energy_recharging,
                    )
                });
        let t_pos = live_target_pos.unwrap_or_else(|| {
            self.get_bomber_state(unit_id)
                .map_or(pos, |s| s.last_target_pos)
        });
        let ux = pixel::pixels(pos.x);
        let uy = pixel::pixels(pos.y);
        let tx = pixel::pixels(t_pos.x);
        let ty = pixel::pixels(t_pos.y);
        let d_sq = (tx - ux) * (tx - ux) + (ty - uy) * (ty - uy);

        let bstate = self.bomber_state_mut(unit_id);
        let mut aq = f32::from_bits(bstate.approach_bearing_bits);
        if aq < -900.0_f32 {
            aq = pixel::bearing_degrees(tx - ux, ty - uy);
            bstate.approach_bearing_bits = aq.to_bits();
        }
        if d_sq < 10_000.0_f32 && locked {
            bstate.retreating = true;
        }
        let mut goal_px = [tx, ty];
        let mut cleared_retreat = false;
        if bstate.retreating {
            if f64::from(energy_f32) < f64::from(max_energy_f32) * 0.6_f64
                || (d_sq < 40_000.0_f32 && energy_f32 < max_energy_f32)
            {
                let [cos_back, sin_back] = pixel::direction_deg(aq + 180.0_f32);
                goal_px[0] += cos_back * 600.0_f32;
                goal_px[1] += sin_back * 600.0_f32;
            } else {
                bstate.retreating = false;
                bstate.approach_bearing_bits = (-999.0_f32).to_bits();
                cleared_retreat = true;
            }
        }
        if cleared_retreat && let Some(u) = self.units.get_mut(unit_id) {
            u.reset_order_progress();
        }
        let goal = Vec2Fx::new(pixel::tiles(goal_px[0]), pixel::tiles(goal_px[1]));
        Some(NavGoal {
            flow_goal: self.map.clamp_world_pos(goal),
            precise_target: goal,
            policy: RoutePolicy::Direct,
            direct_terminal_steer: true,
            is_terminal_waypoint: true,
            approach_kind: ApproachKind::Single,
            hover_for_unload: false,
            is_aggro_chase: false,
        })
    }

    fn find_nearest_enemy_for_bomber_retarget(
        &self,
        unit_id: UnitId,
        team: TeamId,
        pos: Vec2Fx,
        scan_range: Fixed,
    ) -> Option<(UnitId, Vec2Fx)> {
        // SC-031: Use ring-ordered spatial lookup instead of O(N) `dense_slice()` scan.
        let range_px = pixel::pixels(scan_range);
        let mut best_d_sq = range_px * range_px + 1.0_f32;
        let mut best: Option<(UnitId, Vec2Fx)> = None;
        let ux = pixel::pixels(pos.x);
        let uy = pixel::pixels(pos.y);
        let u = self.units.get(unit_id)?;
        let domain_mask = self.unit_aggro_domain_mask(u, pos);
        if domain_mask == 0 {
            return None;
        }
        let max_d_sq_raw = {
            let r_raw = u64::from(scan_range.to_raw().unsigned_abs());
            r_raw.saturating_mul(r_raw)
        };
        if !self.spatial.is_empty() {
            let mut cur_limit = max_d_sq_raw;
            self.spatial.for_each_enemy_nearest_ring(
                pos,
                scan_range,
                team,
                domain_mask,
                |node, d_sq| {
                    if !Self::are_teams_hostile(team, node.team) {
                        return cur_limit;
                    }
                    if self.fog.unit_visibility_with_id(
                        team,
                        node.unit_id,
                        node.team,
                        node.pos,
                        node.is_stealth,
                        node.is_submerged,
                    ) != UnitVisibility::Visible
                    {
                        return cur_limit;
                    }
                    if !self.unit_can_engage_target(unit_id, node.unit_id) {
                        return cur_limit;
                    }
                    let dx = pixel::pixels(node.pos.x) - ux;
                    let dy = pixel::pixels(node.pos.y) - uy;
                    let px_sq = dx * dx + dy * dy;
                    if px_sq < best_d_sq {
                        best_d_sq = px_sq;
                        best = Some((node.unit_id, node.pos));
                        cur_limit = d_sq;
                    }
                    cur_limit
                },
            );
            return best;
        }
        for other in self.units.dense_slice() {
            if !Self::are_teams_hostile(team, other.team) || other.is_embarked() {
                continue;
            }
            if self.fog.unit_visibility_with_id(
                team,
                other.id,
                other.team,
                other.pos,
                other.is_stealth,
                other.is_submerged,
            ) != UnitVisibility::Visible
            {
                continue;
            }
            if !self.unit_can_engage_target(unit_id, other.id) {
                continue;
            }
            let dx = pixel::pixels(other.pos.x) - ux;
            let dy = pixel::pixels(other.pos.y) - uy;
            let d_sq = dx * dx + dy * dy;
            if d_sq < best_d_sq {
                best_d_sq = d_sq;
                best = Some((other.id, other.pos));
            }
        }
        best
    }

    /// Computes fixed-wing combat steering:
    /// - Carpet bombers fly directly across the target and pull away while recharging payload.
    /// - Fixed-forward nose-cannon fighters (`interceptor`, `heavy_interceptor`) execute nose-on
    ///   strafing passes (`<= ±60°` firing cone) with banked spiral loops.
    /// - Turreted fixed-wing aircraft circle-strafe around `target_pos`.
    #[expect(
        clippy::too_many_arguments,
        reason = "fixed-wing attack steering bundles bomber overflight, nose-cannon strafe, and circle-strafe modes"
    )]
    fn compute_fixed_wing_attack_goal(
        &self,
        unit_id: UnitId,
        pos: Vec2Fx,
        target_pos: Vec2Fx,
        max_r: Fixed,
        is_bomber_overflight: bool,
        has_restricted_hull_arc: bool,
        orbit_dir: i8,
    ) -> NavGoal {
        if is_bomber_overflight {
            return self.compute_bomber_overflight_goal(unit_id, pos, target_pos, orbit_dir);
        }
        if has_restricted_hull_arc {
            let to_target = target_pos - pos;
            let dist = to_target.length();
            let heading = self.units.get(unit_id).map_or(AngleFx::ZERO, |u| u.heading);
            let fwd = Vec2Fx::from_angle(heading);
            let to_dir = to_target.normalized_or_zero();
            let approaching =
                dist > Fixed::from_ratio(3, 2) && dot_fx(fwd, to_dir) >= Fixed::from_ratio(1, 10);
            if dist >= Fixed::from_int(4) || approaching {
                // Only bank off-axis into the spiral strafe once the fighter's nose is aligned
                // within ~45° of the target; while still turning in, steer directly at `target_pos`
                // so N/S and mirror approaches are strictly symmetric regardless of `orbit_dir`.
                let nose_aligned = dot_fx(fwd, to_dir) >= Fixed::from_ratio(7, 10);
                let aim_pt = if nose_aligned && dist <= max_r && dist >= Fixed::from_ratio(3, 2) {
                    let side = if orbit_dir < 0 {
                        Vec2Fx::new(to_dir.y, to_dir.x.saturating_neg())
                    } else {
                        Vec2Fx::new(to_dir.y.saturating_neg(), to_dir.x)
                    };
                    self.map.clamp_world_pos(
                        pos + (to_dir.scale(Fixed::from_ratio(13, 20))
                            + side.scale(Fixed::from_ratio(3, 4)))
                        .normalized_or_zero()
                        .scale(dist),
                    )
                } else {
                    target_pos
                };
                return NavGoal {
                    flow_goal: aim_pt,
                    precise_target: aim_pt,
                    policy: RoutePolicy::Direct,
                    direct_terminal_steer: true,
                    is_terminal_waypoint: false,
                    approach_kind: ApproachKind::Single,
                    hover_for_unload: false,
                    is_aggro_chase: false,
                };
            }
            // Close pass complete: tight banked peel-out to set up the next strafing pass!
            let side = if orbit_dir < 0 {
                Vec2Fx::new(fwd.y, fwd.x.saturating_neg())
            } else {
                Vec2Fx::new(fwd.y.saturating_neg(), fwd.x)
            };
            let break_dir =
                (fwd.scale(Fixed::HALF) + side.scale(Fixed::from_ratio(4, 5))).normalized_or_zero();
            let mut break_pt = self
                .map
                .clamp_world_pos(pos + break_dir.scale(Fixed::from_int(4)));
            if break_pt.distance(pos) < Fixed::TWO {
                break_pt = self.reflect_inward_from_border(pos, orbit_dir);
            }
            return NavGoal {
                flow_goal: break_pt,
                precise_target: break_pt,
                policy: RoutePolicy::Direct,
                direct_terminal_steer: true,
                is_terminal_waypoint: false,
                approach_kind: ApproachKind::Single,
                hover_for_unload: false,
                is_aggro_chase: false,
            };
        }
        let orbit_r = max_r
            .saturating_mul(Fixed::from_ratio(3, 5))
            .clamp(Fixed::from_int(3), Fixed::from_int(8));
        let eff_dir = self.natural_orbit_dir(unit_id, pos, target_pos, orbit_dir);
        self.compute_orbit_goal(pos, target_pos, orbit_r, eff_dir)
    }

    fn reflect_inward_from_border(&self, pos: Vec2Fx, orbit_dir: i8) -> Vec2Fx {
        let map_center = Vec2Fx::new(
            self.map.world_width().saturating_mul(Fixed::HALF),
            self.map.world_height().saturating_mul(Fixed::HALF),
        );
        let to_center = (map_center - pos).normalized_or_zero();
        let perp = if orbit_dir >= 0 {
            Vec2Fx::new(to_center.y.saturating_neg(), to_center.x)
        } else {
            Vec2Fx::new(to_center.y, to_center.x.saturating_neg())
        };
        let bank_dir = (to_center.scale(Fixed::from_ratio(4, 5))
            + perp.scale(Fixed::from_ratio(3, 5)))
        .normalized_or_zero();
        let reflected = if bank_dir == Vec2Fx::ZERO {
            Vec2Fx::new(Fixed::NEG_ONE, Fixed::ZERO)
        } else {
            bank_dir
        };
        let mut goal = self
            .map
            .clamp_world_pos(pos + reflected.scale(Fixed::from_int(8)));
        if goal.distance(pos) < Fixed::TWO && to_center != Vec2Fx::ZERO {
            goal = self
                .map
                .clamp_world_pos(pos + to_center.scale(Fixed::from_int(8)));
        }
        goal
    }

    fn compute_bomber_overflight_goal(
        &self,
        unit_id: UnitId,
        pos: Vec2Fx,
        target_pos: Vec2Fx,
        orbit_dir: i8,
    ) -> NavGoal {
        let (overflight_ticks, heading, is_recharging) =
            self.units
                .get(unit_id)
                .map_or((0_u8, AngleFx::ZERO, false), |u| {
                    let low_ammo = u.max_energy > Fixed::ZERO
                        && u.energy < u.max_energy.saturating_mul(Fixed::from_ratio(3, 5));
                    (
                        u.bomber_overflight_ticks,
                        u.heading,
                        u.energy_recharging || low_ammo,
                    )
                });
        // Bomber overflight (`30` ticks straight past target after ammo depletion).
        if overflight_ticks > 0 {
            let fwd = Vec2Fx::from_angle(heading);
            let mut straight = self
                .map
                .clamp_world_pos(pos + fwd.scale(Fixed::from_int(8)));
            if straight.distance(pos) < Fixed::TWO {
                straight = self.reflect_inward_from_border(pos, orbit_dir);
            }
            return NavGoal {
                flow_goal: straight,
                precise_target: straight,
                policy: RoutePolicy::Direct,
                direct_terminal_steer: true,
                is_terminal_waypoint: false,
                approach_kind: ApproachKind::Single,
                hover_for_unload: false,
                is_aggro_chase: false,
            };
        }
        if is_recharging {
            let eff_dir = self.natural_orbit_dir(unit_id, pos, target_pos, orbit_dir);
            return self.compute_orbit_goal(pos, target_pos, Fixed::from_int(8), eff_dir);
        }
        let to_target = target_pos - pos;
        let pass_dir = if to_target.length() > Fixed::HALF {
            to_target.normalized_or_zero()
        } else {
            let heading = self.units.get(unit_id).map_or(AngleFx::ZERO, |u| u.heading);
            Vec2Fx::from_angle(heading)
        };
        let mut overshoot = self
            .map
            .clamp_world_pos(target_pos + pass_dir.scale(Fixed::from_int(6)));
        if overshoot.distance(pos) < Fixed::TWO {
            // Near a map border or corner: reflect inward toward map center with a smooth
            // tangential bank so bombers never clamp `overshoot == pos` and freeze mid-air.
            overshoot = self.reflect_inward_from_border(pos, orbit_dir);
        }
        NavGoal {
            flow_goal: overshoot,
            precise_target: overshoot,
            policy: RoutePolicy::Direct,
            direct_terminal_steer: true,
            is_terminal_waypoint: false,
            approach_kind: ApproachKind::Single,
            hover_for_unload: false,
            is_aggro_chase: false,
        }
    }

    /// Checks whether every tile along the grid line from `start` to `end` (including diagonal
    /// corner tiles) is passable for `(domain, over_cliff)` without invoking flowfield builds.
    #[inline]
    fn is_grid_line_passable_ext(
        &self,
        start: TilePos,
        end: TilePos,
        domain: MoveDomain,
        over_cliff: bool,
    ) -> bool {
        self.pathing
            .is_grid_line_passable_ext(start, end, domain, over_cliff)
    }

    /// Returns `true` if a unit in `(domain, over_cliff)` at `pos` can path to `target_pos`.
    fn is_target_reachable_for_aggro(
        &mut self,
        team: TeamId,
        pos: Vec2Fx,
        target_pos: Vec2Fx,
        domain: MoveDomain,
        over_cliff: bool,
    ) -> bool {
        if domain == MoveDomain::Air
            || self
                .pathing
                .is_domain_uniformly_passable(domain, over_cliff)
        {
            return true;
        }
        let target_tile = self.map.clamp_tile(self.map.world_to_tile(target_pos));
        if !self
            .pathing
            .is_tile_passable_ext(target_tile, domain, over_cliff)
        {
            return false;
        }
        let cur_tile = self.map.clamp_tile(self.map.world_to_tile(pos));
        if cur_tile == target_tile {
            return true;
        }
        if let Some(connected) =
            self.pathing
                .are_tiles_connected_ext(cur_tile, target_tile, domain, over_cliff)
        {
            return connected;
        }
        if self.is_grid_line_passable_ext(cur_tile, target_tile, domain, over_cliff) {
            return true;
        }
        self.pathing.sample_flow_velocity_ext(
            domain,
            team,
            pos,
            target_tile,
            RoutePolicy::Direct,
            over_cliff,
        ) != Vec2Fx::ZERO
    }

    /// Scans `sight_range` for either an engageable hostile target (armed units) or a friendly
    /// under-construction/upgrading/wounded unit to assist (builders) during `AttackMove`/`Patrol`.
    ///
    /// Path goal tolerance in tiles derived from target-specific weapon range (`O03`).
    #[must_use]
    pub fn path_goal_tolerance_tiles(range_px: f32, tile_width_px: f32) -> i32 {
        if range_px > 58.0 && tile_width_px > 0.0 {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "truncated non-negative tile radius fits comfortably in i32"
            )]
            {
                ((range_px - 41.0) / (tile_width_px * 1.414_f32))
                    .trunc()
                    .max(0.0) as i32
            }
        } else {
            0
        }
    }

    /// Coordinate-seeded target acquisition scan interval (`20 + x%5 + y%5` updates, `O05`).
    #[must_use]
    pub fn target_scan_cooldown_ticks(pos: Vec2Fx) -> u16 {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "stock pixel coordinates fit comfortably in i32"
        )]
        let x_px = (f64::from(pos.x.to_raw()) * 20.0 / 65_536.0).round() as i32;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "stock pixel coordinates fit comfortably in i32"
        )]
        let y_px = (f64::from(pos.y.to_raw()) * 20.0 / 65_536.0).round() as i32;
        u16::try_from(20 + x_px.rem_euclid(5) + y_px.rem_euclid(5)).unwrap_or(20)
    }

    #[inline]
    pub(crate) fn order_stance_scan_radius_px_ref(&self, u: &UnitState) -> f32 {
        let base_px = pixel::pixels(self.unit_max_weapon_range_ref(u));
        let after_order_px = match u.order {
            UnitOrder::AttackMove { .. } => (base_px + 20.0_f32).max(190.0_f32),
            UnitOrder::Patrol { .. } => (base_px + 110.0_f32).max(190.0_f32),
            UnitOrder::Guard { .. } => (base_px + 90.0_f32).max(190.0_f32),
            _ => base_px,
        };
        let bonus_px = match u.stance {
            Stance::Defensive => 150.0_f32,
            Stance::Aggressive => 180.0_f32,
            Stance::HoldPosition | Stance::ReturnFire | Stance::HoldFire | Stance::Scout => {
                self.profile_for(u.unit_type).melee_engage_range_px()
            }
        };
        after_order_px + bonus_px
    }

    #[inline]
    pub(crate) fn order_stance_scan_radius_ref(&self, u: &UnitState) -> Fixed {
        pixel::tiles(self.order_stance_scan_radius_px_ref(u))
    }

    /// Order- and stance-dependent target acquisition scan radius in binary32 pixels (`P1-20`).
    #[must_use]
    pub fn order_stance_scan_radius_px(&self, unit_id: UnitId) -> f32 {
        let Some(u) = self.units.get(unit_id) else {
            return 0.0_f32;
        };
        self.order_stance_scan_radius_px_ref(u)
    }

    /// Order- and stance-dependent target acquisition scan radius in tiles (`O05` / `O07` / `P1-20`).
    #[must_use]
    pub fn order_stance_scan_radius(&self, unit_id: UnitId) -> Fixed {
        let Some(u) = self.units.get(unit_id) else {
            return Fixed::ZERO;
        };
        self.order_stance_scan_radius_ref(u)
    }

    /// Shared idle pursuit eligibility (`P1-20`): inherited stance permission OR melee, while
    /// preserving fire-restriction stances (`HoldFire`, `ReturnFire`).
    #[inline]
    pub(crate) fn stance_allows_idle_pursuit(&self, u: &UnitState) -> bool {
        if !Self::stance_allows_combat(u.stance) {
            return false;
        }
        let inherited_permission = matches!(u.stance, Stance::Aggressive | Stance::Defensive);
        let melee_permission = self.profile_for(u.unit_type).is_melee;
        inherited_permission || melee_permission
    }

    /// Resolves a domain-reachable firing approach point around `target_pos` (`O03`, `SC-013`).
    ///
    /// Permits immediate in-range attacks, direct traversal to passable target centers, and
    /// cached firing-standoff tiles around blocked building footprints without O(R²) per-tick allocs.
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "firing standoff cache lookup with O(1) dynamic connectivity fast path and building-overlap fallback"
    )]
    fn resolve_firing_approach_pos(
        &mut self,
        attacker_id: UnitId,
        target_id: UnitId,
        team: TeamId,
        pos: Vec2Fx,
        target_pos: Vec2Fx,
        weapon_range: Fixed,
        move_domain: MoveDomain,
        over_cliff: bool,
    ) -> Option<(Vec2Fx, Fixed)> {
        if weapon_range <= Fixed::ZERO {
            return None;
        }
        if vec_distance_le(pos, target_pos, weapon_range) {
            return Some((target_pos, weapon_range));
        }
        let stop_r = weapon_range.saturating_mul(Fixed::from_ratio(4, 5));
        let target_tile = self.map.clamp_tile(self.map.world_to_tile(target_pos));
        let cur_tile = self.map.clamp_tile(self.map.world_to_tile(pos));
        // SC-013: Fast O(1) cache hit for repeated ticks approaching the same blocked building/target.
        let slot = attacker_id.index as usize;
        if let Some(Some((cid, ctarget, ctile, cpos))) =
            self.cached_firing_approach.get(slot).copied()
            && cid == attacker_id
            && ctarget == target_id
            && ctile == target_tile
        {
            let cached_tile = self.map.clamp_tile(self.map.world_to_tile(cpos));
            let connected = match self.pathing.are_tiles_connected_ext(
                cur_tile,
                cached_tile,
                move_domain,
                over_cliff,
            ) {
                Some(ok) => ok,
                None => {
                    self.is_target_reachable_for_aggro(team, pos, cpos, move_domain, over_cliff)
                }
            };
            if self
                .pathing
                .is_tile_passable_ext(cached_tile, move_domain, over_cliff)
                && vec_distance_lt(cpos, target_pos, weapon_range)
                && connected
            {
                return Some((cpos, Fixed::from_ratio(1, 4)));
            }
            if let Some(entry) = self.cached_firing_approach.get_mut(slot) {
                *entry = None;
            }
        }
        if self.is_target_reachable_for_aggro(team, pos, target_pos, move_domain, over_cliff) {
            return Some((target_pos, stop_r));
        }
        // Center tile may be blocked by a structure footprint or shore edge. Search passable
        // tiles within the weapon's firing reach / goal tolerance around the target using a
        // reusable scratch buffer (zero per-call heap allocations).
        let range_px = weapon_range.to_f32() * 20.0;
        let tol_tiles = Self::path_goal_tolerance_tiles(range_px, 20.0);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "weapon range in tiles is small and positive"
        )]
        let max_search = (weapon_range.to_f32().ceil() as i32)
            .max(tol_tiles)
            .clamp(1, 20);
        let inner_r = weapon_range.saturating_sub(Fixed::HALF).max(Fixed::ZERO);
        let inner_r_raw = u128::from(inner_r.to_raw().unsigned_abs());
        let inner_r_sq = inner_r_raw.saturating_mul(inner_r_raw);
        let max_r_raw = u128::from(weapon_range.to_raw().unsigned_abs());
        let max_r_sq = max_r_raw.saturating_mul(max_r_raw);

        let fast_connect =
            self.pathing
                .are_tiles_connected_ext(cur_tile, cur_tile, move_domain, over_cliff)
                == Some(true);
        let mut chosen: Option<Vec2Fx> = None;
        if fast_connect {
            // O(1) per-tile exact dynamic connectivity lets us pick the exact minimum-key
            // reachable standoff tile in a single zero-allocation, zero-sort pass.
            let mut best: Option<(u64, u64, TilePos)> = None;
            for dy in -max_search..=max_search {
                let ny = target_tile.y + dy;
                if ny < 0 || ny >= i32::from(self.map.height) {
                    continue;
                }
                for dx in -max_search..=max_search {
                    let nx = target_tile.x + dx;
                    if nx < 0 || nx >= i32::from(self.map.width) {
                        continue;
                    }
                    let tile = TilePos::new(nx, ny);
                    if self
                        .pathing
                        .are_tiles_connected_ext(cur_tile, tile, move_domain, over_cliff)
                        != Some(true)
                    {
                        continue;
                    }
                    let cpos = self.map.tile_to_world_center(tile);
                    let d_target_sq = cpos.distance_sq_raw(target_pos);
                    if d_target_sq >= max_r_sq {
                        continue;
                    }
                    let tier_bit = u64::from(d_target_sq >= inner_r_sq) << 63;
                    let d_pos_u64 =
                        u64::try_from(pos.distance_sq_raw(cpos)).unwrap_or(u64::MAX >> 1);
                    let d_tgt_u64 = u64::try_from(d_target_sq).unwrap_or(u64::MAX);
                    let k0 = tier_bit | (d_pos_u64 & !(1_u64 << 63));
                    let cand = (k0, d_tgt_u64, tile);
                    if best.is_none_or(|b| {
                        (cand.0, cand.1, cand.2.x, cand.2.y) < (b.0, b.1, b.2.x, b.2.y)
                    }) {
                        best = Some(cand);
                    }
                }
            }
            if let Some((_, _, tile)) = best {
                chosen = Some(self.map.tile_to_world_center(tile));
            }
        } else {
            let mut candidates = core::mem::take(&mut self.scratch_approach_candidates);
            candidates.clear();
            for dy in -max_search..=max_search {
                for dx in -max_search..=max_search {
                    let nx = target_tile.x + dx;
                    let ny = target_tile.y + dy;
                    if nx < 0
                        || ny < 0
                        || nx >= i32::from(self.map.width)
                        || ny >= i32::from(self.map.height)
                    {
                        continue;
                    }
                    let tile = TilePos::new(nx, ny);
                    if !self
                        .pathing
                        .is_tile_passable_ext(tile, move_domain, over_cliff)
                    {
                        continue;
                    }
                    let cpos = self.map.tile_to_world_center(tile);
                    let d_target_sq = cpos.distance_sq_raw(target_pos);
                    if d_target_sq >= max_r_sq {
                        continue;
                    }
                    let tier_bit = u64::from(d_target_sq >= inner_r_sq) << 63;
                    let d_pos_u64 =
                        u64::try_from(pos.distance_sq_raw(cpos)).unwrap_or(u64::MAX >> 1);
                    let d_tgt_u64 = u64::try_from(d_target_sq).unwrap_or(u64::MAX);
                    candidates.push((tier_bit | (d_pos_u64 & !(1_u64 << 63)), d_tgt_u64, tile));
                }
            }
            candidates.sort_unstable_by_key(|&(k0, k1, tile)| (k0, k1, tile.x, tile.y));
            for &(_, _, tile) in candidates.iter().take(24) {
                let cpos = self.map.tile_to_world_center(tile);
                if self.is_target_reachable_for_aggro(team, pos, cpos, move_domain, over_cliff) {
                    chosen = Some(cpos);
                    break;
                }
            }
            self.scratch_approach_candidates = candidates;
        }
        if let Some(cpos) = chosen {
            if self.cached_firing_approach.len() <= slot {
                self.cached_firing_approach.resize(slot + 1, None);
            }
            self.cached_firing_approach[slot] = Some((attacker_id, target_id, target_tile, cpos));
            return Some((cpos, Fixed::from_ratio(1, 4)));
        }
        None
    }

    /// Computes the exact `SpatialGrid` domain/submerged bitmask engageable by `u` at `pos`.
    ///
    /// Returns `0` when no non-strategic turret can engage from `pos`, allowing callers to skip
    /// the spatial scan entirely in `O(1)`.
    fn unit_aggro_domain_mask(&self, u: &UnitState, pos: Vec2Fx) -> u8 {
        let profile = self.profile_for(u.unit_type);
        let shooter_sub = self.submerged_form(u);
        if !shooter_sub
            && u.modular_slots_used == 0
            && let Some(hot) = self.unit_hot_cache.get(u.unit_type.0)
            && !hot.has_water_only_weapon
            && Self::turrets_match_hot_cache(u, profile, hot)
        {
            return hot.base_aggro_domain_mask;
        }
        let mut mask = 0_u8;
        let mut water_checked: Option<bool> = None;
        for (slot_idx, t) in u.turrets.iter().enumerate() {
            let sock = t.socket(slot_idx);
            if t.attachment.is_none() && profile.turret_spec_ref(sock).is_some_and(|s| !s.can_shoot)
            {
                continue;
            }
            let eff_wid =
                crate::combat::effective_turret_weapon_id(profile, t, slot_idx, shooter_sub);
            let Some(w) = self.weapon_proto(eff_wid) else {
                continue;
            };
            if matches!(w.kind, ProjectileKind::Nuke | ProjectileKind::AntiNuke) {
                continue;
            }
            let wp = self.weapon_profile_for(eff_wid);
            if !crate::combat::weapon_usable_in_submerge_state(shooter_sub, wp) {
                continue;
            }
            if wp.requires_shooter_in_water {
                let in_water =
                    *water_checked.get_or_insert_with(|| self.is_water_or_under_bridge_at(pos));
                if !in_water {
                    continue;
                }
            }
            for &domain in &w.can_target_domains {
                mask |= 1_u8 << (domain as u8);
            }
            if wp.hits_submerged {
                mask |= crate::spatial::SUBMERGED_MASK_BIT;
            }
        }
        mask
    }

    /// Returns `true` when `node` is a hostile, visible, weapon-engageable target for `u` at `pos`.
    /// When `self.spatial.is_packed()` and `fast_engage_mask` is `Some(dmask)`, evaluates both
    /// fog visibility and weapon domain compatibility strictly from `SpatialNode` without touching
    /// cold `UnitState` memory.
    #[expect(
        clippy::too_many_lines,
        reason = "packed fast-path evaluates fog visibility and domain mask before fallback unit inspection"
    )]
    fn can_unit_engage_spatial_node(
        &self,
        u: &UnitState,
        pos: Vec2Fx,
        team: TeamId,
        node: &crate::spatial::SpatialNode,
        fast_engage_mask: Option<u8>,
    ) -> bool {
        if !Self::are_teams_hostile(team, node.team) {
            return false;
        }
        if self.spatial.is_packed() {
            let cand_sub = node.is_submerged;
            let visible_ok = if node.is_stealth {
                let tile = self.map.world_to_tile(node.pos);
                self.fog.is_explicit_reveal_all(team)
                    || self.fog.is_tile_stealth_detected(team, tile)
            } else if self.passive_requires_sight() {
                self.fog.unit_visibility_with_id(
                    team,
                    node.unit_id,
                    node.team,
                    node.pos,
                    node.is_stealth,
                    cand_sub,
                ) == UnitVisibility::Visible
            } else {
                true
            };
            if !visible_ok {
                return false;
            }
            if !cand_sub && let Some(dmask) = fast_engage_mask {
                return (dmask & (1_u8 << (node.domain as u8))) != 0;
            }
        }
        let Some(cand_u) = self
            .units
            .get_dense(node.dense_idx as usize)
            .filter(|cand| cand.id == node.unit_id)
            .or_else(|| self.units.get(node.unit_id))
        else {
            return false;
        };
        let cand_layer = self.live_combat_layer(cand_u);
        let cand_sub = cand_layer == crate::specs::CombatLayer::Underwater;
        if !self.spatial.is_packed() {
            let visible_ok = if node.is_stealth {
                let tile = self.map.world_to_tile(node.pos);
                self.fog.is_explicit_reveal_all(team)
                    || self.fog.is_tile_stealth_detected(team, tile)
            } else if self.passive_requires_sight() {
                self.fog.unit_visibility_with_id(
                    team,
                    node.unit_id,
                    node.team,
                    node.pos,
                    node.is_stealth,
                    cand_sub,
                ) == UnitVisibility::Visible
            } else {
                true
            };
            if !visible_ok {
                return false;
            }
        }
        let unit_profile = self.profile_for(u.unit_type);
        let shooter_sub = self.submerged_form(u);
        if !shooter_sub
            && !cand_sub
            && let Some(dmask) = fast_engage_mask
        {
            let target_domain = match cand_layer {
                crate::specs::CombatLayer::Air => MoveDomain::Air,
                crate::specs::CombatLayer::Underwater => MoveDomain::Naval,
                crate::specs::CombatLayer::Surface => {
                    if cand_u.move_domain == MoveDomain::Air {
                        MoveDomain::Land
                    } else {
                        cand_u.move_domain
                    }
                }
            };
            return (dmask & (1_u8 << (target_domain as u8))) != 0;
        }
        u.turrets.iter().enumerate().any(|(slot_idx, t)| {
            let sock = t.socket(slot_idx);
            if t.attachment.is_none()
                && unit_profile
                    .turret_spec_ref(sock)
                    .is_some_and(|s| !s.can_shoot)
            {
                return false;
            }
            let eff_wid =
                crate::combat::effective_turret_weapon_id(unit_profile, t, slot_idx, shooter_sub);
            let Some(w) = self.weapon_proto(eff_wid) else {
                return false;
            };
            if matches!(w.kind, ProjectileKind::Nuke | ProjectileKind::AntiNuke) {
                return false;
            }
            let wp = self.weapon_profile_for(eff_wid);
            if !crate::combat::weapon_usable_in_submerge_state(shooter_sub, wp) {
                return false;
            }
            if wp.requires_shooter_in_water && !self.is_water_or_under_bridge_at(pos) {
                return false;
            }
            let can_attack_not_touching_water = unit_profile
                .turret_spec_ref(sock)
                .and_then(|s| s.can_attack_not_touching_water)
                .unwrap_or(unit_profile.can_attack_not_touching_water);
            self.can_weapon_engage_unit(
                shooter_sub,
                can_attack_not_touching_water,
                cand_u,
                node.pos,
                w,
                wp,
            )
        })
    }

    /// Only selects targets that are already within weapon/build range OR domain-reachable so
    /// land units never abort `AttackMove` on water enemies or freeze on island/cliff enemies.
    #[expect(
        clippy::too_many_lines,
        clippy::too_many_arguments,
        reason = "single-pass spatial aggro and builder auto-assist scan with reachability and fog cell pruning"
    )]
    fn find_attack_move_aggro_or_assist(
        &mut self,
        dense_idx: usize,
        unit_id: UnitId,
        team: TeamId,
        pos: Vec2Fx,
        leash_center: Option<(Vec2Fx, Fixed)>,
        allow_builder_assist: bool,
        vis_4x4_mask: Option<&[u64; 16]>,
        vis_enemy_mask: Option<&crate::spatial::VisibleEnemyMask>,
        candidates: &mut Vec<(UnitId, Vec2Fx, u64)>,
    ) -> Option<(Vec2Fx, Fixed, bool)> {
        if !allow_builder_assist && vis_enemy_mask.is_some_and(|vm| !vm.any) {
            return None;
        }
        let (
            scan_r,
            builder_scan_r,
            move_domain,
            over_cliff,
            has_turrets,
            allows_combat,
            build_power,
            repair_per_sec,
            pre_dmask,
            pre_fast_mask,
        ) = {
            let u = self
                .units
                .get_dense(dense_idx)
                .filter(|u| u.id == unit_id)?;
            let hot_opt = self.unit_hot_cache.get(u.unit_type.0);
            let allows_combat = Self::stance_allows_combat(u.stance);
            if !allow_builder_assist && (u.turrets.is_empty() || !allows_combat) {
                return None;
            }
            let eff_domain = if u.is_submerged && u.move_domain == MoveDomain::Air {
                MoveDomain::Naval
            } else {
                u.move_domain
            };
            // Single fused `UnitHotCache` fast path for standard non-deployed, non-submerged units
            // avoids redundant `profile_for`, `submerged_form`, `live_range_override`, and `/ 20.0`
            // pixel conversion on every AttackMove unit every tick.
            if !allow_builder_assist
                && u.modular_slots_used == 0
                && !u.is_deployed
                && !u.is_submerged
                && let Some(hot) = hot_opt
                && !hot.is_nautilus
                && !hot.has_live_range_override
                && matches!(u.order, UnitOrder::AttackMove { .. })
                && let profile = self.profile_for(u.unit_type)
                && Self::turrets_match_hot_cache(u, profile, hot)
            {
                let scan_r = match u.stance {
                    Stance::Defensive => hot.attack_move_scan_r[1],
                    Stance::Aggressive => hot.attack_move_scan_r[2],
                    Stance::HoldPosition
                    | Stance::ReturnFire
                    | Stance::HoldFire
                    | Stance::Scout => hot.attack_move_scan_r[0],
                };
                (
                    scan_r,
                    Fixed::ZERO,
                    eff_domain,
                    profile.over_cliff,
                    true,
                    true,
                    0,
                    Fixed::ZERO,
                    (!hot.has_water_only_weapon).then_some(hot.base_aggro_domain_mask),
                    hot.aggro_fast_engage_ok
                        .then_some(hot.base_aggro_domain_mask),
                )
            } else {
                let profile = self.profile_for(u.unit_type);
                let eff_repair = if u.is_deployed {
                    profile
                        .deployed_repair_per_sec
                        .unwrap_or(profile.repair_per_sec)
                } else {
                    profile.repair_per_sec
                };
                let eff_build_power = if u.is_deployed {
                    profile.deployed_build_power.unwrap_or(profile.build_power)
                } else {
                    profile.build_power
                };
                let hot_ok = if u.modular_slots_used == 0
                    && !u.is_deployed
                    && !self.submerged_form(u)
                    && self.live_range_override(u).is_none()
                    && let Some(hot) = hot_opt
                    && Self::turrets_match_hot_cache(u, profile, hot)
                {
                    Some(hot)
                } else {
                    None
                };
                let scan_r = if let Some(hot) = hot_ok {
                    if matches!(u.order, UnitOrder::AttackMove { .. }) {
                        match u.stance {
                            Stance::Defensive => hot.attack_move_scan_r[1],
                            Stance::Aggressive => hot.attack_move_scan_r[2],
                            Stance::HoldPosition
                            | Stance::ReturnFire
                            | Stance::HoldFire
                            | Stance::Scout => hot.attack_move_scan_r[0],
                        }
                    } else {
                        let base_px = pixel::pixels(hot.base_max_weapon_range);
                        let after_order_px = match u.order {
                            UnitOrder::AttackMove { .. } => (base_px + 20.0_f32).max(190.0_f32),
                            UnitOrder::Patrol { .. } => (base_px + 110.0_f32).max(190.0_f32),
                            UnitOrder::Guard { .. } => (base_px + 90.0_f32).max(190.0_f32),
                            _ => base_px,
                        };
                        let bonus_px = match u.stance {
                            Stance::Defensive => 150.0_f32,
                            Stance::Aggressive => 180.0_f32,
                            Stance::HoldPosition
                            | Stance::ReturnFire
                            | Stance::HoldFire
                            | Stance::Scout => profile.melee_engage_range_px(),
                        };
                        pixel::tiles(after_order_px + bonus_px)
                    }
                } else {
                    self.order_stance_scan_radius_ref(u)
                };
                let pre_dmask = hot_ok
                    .filter(|h| !h.has_water_only_weapon)
                    .map(|h| h.base_aggro_domain_mask);
                let pre_fast_mask = hot_ok
                    .filter(|h| h.aggro_fast_engage_ok)
                    .map(|h| h.base_aggro_domain_mask);
                (
                    scan_r,
                    u.sight_range.max(Fixed::from_int(10)),
                    eff_domain,
                    profile.over_cliff,
                    !u.turrets.is_empty(),
                    allows_combat,
                    eff_build_power,
                    eff_repair,
                    pre_dmask,
                    pre_fast_mask,
                )
            }
        };

        // 1. Armed units (when stance permits combat) intercept hostile engageable targets within
        // the exact order+stance acquisition radius (O03/O04/O05/O06/O07).
        if has_turrets && allows_combat && scan_r > Fixed::ZERO {
            let scan_raw = u128::from(scan_r.to_raw().unsigned_abs());
            // Acquisition boundary seeds best² = R² + 1 px² (`1 px² = (65536/20)² = 10_737_418` raw²).
            let max_d_sq = scan_raw.saturating_mul(scan_raw).saturating_add(10_737_418);
            let query_r = scan_r.saturating_add(Fixed::from_ratio(1, 20));

            // Fast zero-allocation nearest-ring scan using per-cell enemy-team, domain, and fog
            // bitmasks. Preserves exact `(d_sq, unit_id)` tie-breaking because
            // `for_each_enemy_nearest_ring_filtered` visits all eligible nodes with `d_sq <= best_d_sq`.
            let (domain_mask, fast_engage_mask, nearest) = if let Some(u) =
                self.units.get_dense(dense_idx)
            {
                let dmask = pre_dmask.unwrap_or_else(|| self.unit_aggro_domain_mask(u, pos));
                let fast_mask = pre_fast_mask;
                let mut best: Option<(UnitId, Vec2Fx, u64)> = None;
                if dmask != 0 {
                    self.spatial.for_each_enemy_nearest_ring_vis(
                        pos,
                        query_r,
                        team,
                        dmask,
                        vis_enemy_mask,
                        vis_4x4_mask,
                        |node, d_sq| {
                            let cur_limit = best.map_or(u64::MAX, |(_, _, bd)| bd);
                            if u128::from(d_sq) >= max_d_sq {
                                return cur_limit;
                            }
                            if let Some((bid, _, bd)) = best
                                && (d_sq > bd || (d_sq == bd && node.unit_id >= bid))
                            {
                                return cur_limit;
                            }
                            if let Some((lc, max_leash)) = leash_center
                                && !vec_distance_le(lc, node.pos, max_leash)
                            {
                                return cur_limit;
                            }
                            if !self.can_unit_engage_spatial_node(u, pos, team, node, fast_mask) {
                                return cur_limit;
                            }
                            best = Some((node.unit_id, node.pos, d_sq));
                            d_sq
                        },
                    );
                }
                (dmask, fast_mask, best)
            } else {
                (0, None, None)
            };

            if let Some((first_eid, first_epos, _)) = nearest {
                let max_r = self.unit_max_weapon_range_for_target(unit_id, first_eid);
                if let Some((approach_pos, stop_r)) = self.resolve_firing_approach_pos(
                    unit_id,
                    first_eid,
                    team,
                    pos,
                    first_epos,
                    max_r,
                    move_domain,
                    over_cliff,
                ) {
                    return Some((approach_pos, stop_r, true));
                }

                // Nearest eligible enemy was unreachable (e.g., behind a cliff or across water);
                // fall back to full enemy-masked collection in exact `(d_sq, unit_id)` order.
                candidates.clear();
                if let Some(u) = self.units.get(unit_id) {
                    self.spatial.for_each_enemy_in_radius_dsq(
                        pos,
                        query_r,
                        team,
                        domain_mask,
                        |node, d_sq| {
                            if node.unit_id == first_eid || u128::from(d_sq) >= max_d_sq {
                                return;
                            }
                            if let Some((lc, max_leash)) = leash_center
                                && !vec_distance_le(lc, node.pos, max_leash)
                            {
                                return;
                            }
                            if !self.can_unit_engage_spatial_node(
                                u,
                                pos,
                                team,
                                node,
                                fast_engage_mask,
                            ) {
                                return;
                            }
                            candidates.push((node.unit_id, node.pos, d_sq));
                        },
                    );
                }
                candidates.sort_by_key(|&(eid, _, d_sq)| (d_sq, eid));
                for &(eid, epos, _) in candidates.iter() {
                    let max_r = self.unit_max_weapon_range_for_target(unit_id, eid);
                    if let Some((approach_pos, stop_r)) = self.resolve_firing_approach_pos(
                        unit_id,
                        eid,
                        team,
                        pos,
                        epos,
                        max_r,
                        move_domain,
                        over_cliff,
                    ) {
                        return Some((approach_pos, stop_r, true));
                    }
                }
            }
        }

        // 2. SA010/SA011: Builders on Patrol auto-repair wounded allies and assist construction
        // (never on AttackMove, checking passable work_reach tiles).
        if allow_builder_assist && (build_power > 0 || repair_per_sec > Fixed::ZERO) {
            let mut allies: Vec<(UnitId, Vec2Fx, Fixed, u128)> = Vec::new();
            self.spatial
                .for_each_in_radius(pos, builder_scan_r, |node| {
                    if node.team != team || node.unit_id == unit_id {
                        return;
                    }
                    if let Some((lc, max_leash)) = leash_center
                        && lc.distance(node.pos) > max_leash
                    {
                        return;
                    }
                    let Some(ally) = self.units.get(node.unit_id) else {
                        return;
                    };
                    if ally.is_embarked() {
                        return;
                    }
                    let needs_build = build_power > 0 && ally.under_construction;
                    let needs_repair = repair_per_sec > Fixed::ZERO
                        && !ally.under_construction
                        && ally.hp < ally.max_hp;
                    if !needs_build && !needs_repair {
                        return;
                    }
                    let d_sq = pos.distance_sq_raw(ally.pos);
                    let Some(worker) = self.units.get(unit_id) else {
                        return;
                    };
                    if self.can_repair_target(worker, ally) {
                        allies.push((
                            ally.id,
                            ally.pos,
                            self.work_reach(worker, ally.unit_type),
                            d_sq,
                        ));
                    }
                });
            allies.sort_by_key(|&(aid, _, _, d_sq)| (d_sq, aid));
            for (aid, apos, reach, _) in allies {
                if pos.distance(apos) <= reach {
                    return Some((apos, reach, false));
                }
                if let Some((approach_pos, stop_r)) = self.resolve_firing_approach_pos(
                    unit_id,
                    aid,
                    team,
                    pos,
                    apos,
                    reach,
                    move_domain,
                    over_cliff,
                ) {
                    return Some((approach_pos, stop_r, false));
                }
            }
        }
        None
    }

    /// Guard builder assist (`O12` / `O13`): only repairs the unembarked guarded ward itself or
    /// assists the ward's active `Build`/`Repair` target — never unrelated nearby sites or upgrades.
    fn find_guard_builder_assist(
        &mut self,
        unit_id: UnitId,
        team: TeamId,
        pos: Vec2Fx,
        ward_id: UnitId,
    ) -> Option<(Vec2Fx, Fixed)> {
        let (move_domain, over_cliff, build_power, repair_per_sec) = {
            let u = self.units.get(unit_id)?;
            let profile = self.profile_for(u.unit_type);
            let eff_domain = if u.is_submerged && u.move_domain == MoveDomain::Air {
                MoveDomain::Naval
            } else {
                u.move_domain
            };
            let eff_repair = if u.is_deployed {
                profile
                    .deployed_repair_per_sec
                    .unwrap_or(profile.repair_per_sec)
            } else {
                profile.repair_per_sec
            };
            let eff_build_power = if u.is_deployed {
                profile.deployed_build_power.unwrap_or(profile.build_power)
            } else {
                profile.build_power
            };
            (eff_domain, profile.over_cliff, eff_build_power, eff_repair)
        };
        if build_power == 0 && repair_per_sec <= Fixed::ZERO {
            return None;
        }
        let worker = self.units.get(unit_id)?;
        let ward = self.units.get(ward_id)?;
        if ward.team != team || ward.is_embarked() {
            return None;
        }
        let eligible_target = |ally: &crate::unit::UnitState| -> Option<(Vec2Fx, Fixed)> {
            if ally.team != team || ally.is_embarked() || ally.id == unit_id {
                return None;
            }
            let needs_build = build_power > 0 && ally.under_construction;
            let needs_repair =
                repair_per_sec > Fixed::ZERO && !ally.under_construction && ally.hp < ally.max_hp;
            if (!needs_build && !needs_repair) || !self.can_repair_target(worker, ally) {
                return None;
            }
            Some((ally.pos, self.work_reach(worker, ally.unit_type)))
        };
        let candidate = eligible_target(ward).or_else(|| {
            let (UnitOrder::Build { target } | UnitOrder::Repair { target }) = ward.order else {
                return None;
            };
            self.units.get(target).and_then(eligible_target)
        })?;
        let (apos, reach) = candidate;
        if pos.distance(apos) <= reach
            || self.is_target_reachable_for_aggro(team, pos, apos, move_domain, over_cliff)
        {
            Some((apos, reach))
        } else {
            None
        }
    }

    /// Returns `true` when `guard_id` can legally pursue and engage `target_id` under Guard rules
    /// (`O04` hostility, `O06` stance, `O08` centralized candidate predicate).
    fn is_guard_threat_eligible(
        &self,
        guard_id: UnitId,
        team: TeamId,
        target_id: UnitId,
        ignore_distance: bool,
    ) -> Option<Vec2Fx> {
        let guard = self.units.get(guard_id)?;
        if guard.turrets.is_empty() || !Self::stance_allows_combat(guard.stance) {
            return None;
        }
        let target = self.units.get(target_id)?;
        if target.is_embarked() || !Self::are_teams_hostile(team, target.team) {
            return None;
        }
        let visible_ok = if target.is_stealth {
            let tile = self.map.world_to_tile(target.pos);
            self.fog.is_explicit_reveal_all(team) || self.fog.is_tile_stealth_detected(team, tile)
        } else if self.passive_requires_sight() {
            self.fog.unit_visibility_with_id(
                team,
                target.id,
                target.team,
                target.pos,
                target.is_stealth,
                target.is_submerged,
            ) == UnitVisibility::Visible
        } else {
            true
        };
        if !visible_ok {
            return None;
        }
        if !ignore_distance {
            let scan_r = self.order_stance_scan_radius(guard_id);
            let scan_raw = u128::from(scan_r.to_raw().unsigned_abs());
            let max_d_sq = scan_raw.saturating_mul(scan_raw).saturating_add(10_737_418);
            if guard.pos.distance_sq_raw(target.pos) >= max_d_sq {
                return None;
            }
        }
        if !self.unit_can_engage_target(guard_id, target_id) {
            return None;
        }
        Some(target.pos)
    }

    /// Finds the nearest hostile threat within the guard's order/stance acquisition radius (`O04`/`O05`/`O06`/`O07`/`O08`).
    fn find_guard_intercept_target(
        &self,
        guard_id: UnitId,
        team: TeamId,
        guard_pos: Vec2Fx,
    ) -> Option<(UnitId, Vec2Fx)> {
        let guard = self.units.get(guard_id)?;
        if guard.turrets.is_empty() || !Self::stance_allows_combat(guard.stance) {
            return None;
        }
        let scan_r = self.order_stance_scan_radius(guard_id);
        if scan_r <= Fixed::ZERO {
            return None;
        }
        let domain_mask = self.unit_aggro_domain_mask(guard, guard_pos);
        if domain_mask == 0 {
            return None;
        }
        let scan_raw = u128::from(scan_r.to_raw().unsigned_abs());
        let max_d_sq = scan_raw.saturating_mul(scan_raw).saturating_add(10_737_418);
        let query_r = scan_r.saturating_add(Fixed::from_ratio(1, 20));
        let mut best: Option<(UnitId, Vec2Fx, u64)> = None;

        self.spatial.for_each_enemy_nearest_ring(
            guard_pos,
            query_r,
            team,
            domain_mask,
            |node, d_sq| {
                let cur_limit = best.map_or(u64::MAX, |(_, _, bd)| bd);
                if u128::from(d_sq) >= max_d_sq {
                    return cur_limit;
                }
                if let Some((bid, _, bd)) = best
                    && (d_sq > bd || (d_sq == bd && node.unit_id >= bid))
                {
                    return cur_limit;
                }
                if !self.can_unit_engage_spatial_node(guard, guard_pos, team, node, None) {
                    return cur_limit;
                }
                best = Some((node.unit_id, node.pos, d_sq));
                d_sq
            },
        );

        best.map(|(id, p, _)| (id, p))
    }

    /// Returns `true` if `unit_id` has at least one non-strategic turret whose domain and
    /// submergence rules permit engaging `target_id`.
    pub(crate) fn unit_can_engage_target(&self, unit_id: UnitId, target_id: UnitId) -> bool {
        let (Some(u), Some(t)) = (self.units.get(unit_id), self.units.get(target_id)) else {
            return false;
        };
        let unit_profile = self.profile_for(u.unit_type);
        let shooter_sub = self.submerged_form(u);
        u.turrets.iter().enumerate().any(|(slot_idx, turret)| {
            let sock = turret.socket(slot_idx);
            if turret.attachment.is_none()
                && unit_profile
                    .turret_spec_ref(sock)
                    .is_some_and(|s| !s.can_shoot)
            {
                return false;
            }
            let eff_wid = crate::combat::effective_turret_weapon_id(
                unit_profile,
                turret,
                slot_idx,
                shooter_sub,
            );
            let Some(w) = self.weapon_proto(eff_wid) else {
                return false;
            };
            if matches!(w.kind, ProjectileKind::Nuke | ProjectileKind::AntiNuke) {
                return false;
            }
            let w_prof = self.weapon_profile_for(eff_wid);
            if !crate::combat::weapon_usable_in_submerge_state(shooter_sub, w_prof) {
                return false;
            }
            let can_attack_not_touching_water = unit_profile
                .turret_spec_for(sock, eff_wid)
                .and_then(|s| s.can_attack_not_touching_water)
                .unwrap_or(unit_profile.can_attack_not_touching_water);
            self.can_weapon_engage_unit(
                shooter_sub,
                can_attack_not_touching_water,
                t,
                t.target_position(u.ordered_socket(target_id))
                    .unwrap_or(t.pos),
                w,
                w_prof,
            )
        })
    }

    /// Returns the maximum air-capable weapon range for `unit_id` when `target_id` is a
    /// non-submerged `MoveDomain::Air` unit that has not yet climbed into `CombatLayer::Air`
    /// (for example, a freshly spawned helicopter or drone still lifting off below 4 px).
    fn unit_air_range_for_rising_target(
        &self,
        unit_id: UnitId,
        target_id: UnitId,
    ) -> Option<Fixed> {
        let (Some(u), Some(t)) = (self.units.get(unit_id), self.units.get(target_id)) else {
            return None;
        };
        if t.move_domain != MoveDomain::Air
            || t.is_submerged
            || self.live_combat_layer(t) == crate::CombatLayer::Air
            || u.is_submerged
        {
            return None;
        }
        let unit_profile = self.profile_for(u.unit_type);
        let deployed_bonus = if u.is_deployed {
            unit_profile.deployed_range_bonus
        } else {
            Fixed::ZERO
        };
        let mut max_r = Fixed::ZERO;
        for (turret_idx, turret) in u.turrets.iter().enumerate() {
            let sock = turret.socket(turret_idx);
            if turret.attachment.is_none()
                && unit_profile
                    .turret_spec_ref(sock)
                    .is_some_and(|s| !s.can_shoot)
            {
                continue;
            }
            let Some(w) = self.weapon_proto(turret.weapon_id) else {
                continue;
            };
            if matches!(w.kind, ProjectileKind::Nuke | ProjectileKind::AntiNuke) {
                continue;
            }
            let w_prof = self.weapon_profile_for(turret.weapon_id);
            if w_prof.submerged_target_only
                || w_prof.requires_shooter_submerged
                || (w_prof.requires_shooter_in_water && !self.is_water_or_under_bridge_at(u.pos))
                || !w.can_target_domains.contains(&MoveDomain::Air)
            {
                continue;
            }
            let turret_deployed_bonus = if unit_profile
                .turrets
                .get(sock)
                .is_none_or(|ts| ts.applies_deployed_range_bonus)
            {
                deployed_bonus
            } else {
                Fixed::ZERO
            };
            let reach = w_prof.effective_range.saturating_add(turret_deployed_bonus);
            let eff_r = if unit_profile.is_melee {
                reach.saturating_add(u.radius.saturating_add(t.radius))
            } else {
                reach
            };
            if eff_r > max_r {
                max_r = eff_r;
            }
        }
        (max_r > Fixed::ZERO).then_some(max_r)
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        clippy::fn_params_excessive_bools,
        reason = "zero-allocation order state machine evaluates each UnitOrder variant by reference"
    )]
    fn compute_navigation_goal(
        &mut self,
        dense_idx: usize,
        unit_id: UnitId,
        team: TeamId,
        pos: Vec2Fx,
        radius: Fixed,
        move_domain: MoveDomain,
        over_cliff: bool,
        stance: Stance,
        aged_near_goal: bool,
        airborne_fixed_wing: bool,
        is_bomber_overflight: bool,
        has_restricted_hull_arc: bool,
        is_transport: bool,
        orbit_dir: i8,
        embarks: &mut Vec<(UnitId, UnitId, bool)>,
        unloads: &mut Vec<UnitId>,
        solver: &mut ClassicPathSolver,
        vis_4x4_masks: &[[u64; 16]; 2],
        vis_4x4_valid: [bool; 2],
        vis_enemy_masks: &[Option<crate::spatial::VisibleEnemyMask>; 2],
        aggro_candidates: &mut Vec<(UnitId, Vec2Fx, u64)>,
    ) -> Option<NavGoal> {
        // Borrow `u.order` immutably and extract copyable scalars without allocating/cloning `Vec`s.
        enum OrderStep {
            Idle {
                engaged_target: Option<UnitId>,
            },
            Waypoint {
                is_attack_move: bool,
                wp: Vec2Fx,
                is_last: bool,
                formation_offset: Vec2Fx,
                policy: RoutePolicy,
            },
            AdvanceQueue,
            Patrol {
                wp: Vec2Fx,
                engaged_target: Option<UnitId>,
            },
            AttackTarget(UnitId, Option<(u8, u32)>),
            Guard(UnitId),
            BuildOrRepair(UnitId),
            BuildBlueprint(rw_types::UnitTypeId, TilePos),
            Reclaim(Vec2Fx),
            BoardTransport(UnitId),
            PickupPassenger(UnitId),
            UnloadAt(Vec2Fx),
        }

        let vis_mask = (usize::from(team.0) < 2 && vis_4x4_valid[usize::from(team.0)])
            .then(|| &vis_4x4_masks[usize::from(team.0)]);
        let vis_enemy_mask = (usize::from(team.0) < 2)
            .then(|| vis_enemy_masks[usize::from(team.0)].as_ref())
            .flatten();

        let arrive_dist = self
            .map
            .tile_size
            .saturating_mul(Fixed::from_ratio(3, 4))
            .max(radius);

        let step = {
            let u = self.units.get_dense(dense_idx)?;
            let find_engaged = || {
                if !Self::stance_allows_combat(u.stance) {
                    return None;
                }
                u.turrets.iter().filter_map(|t| t.target).find(|&tid| {
                    self.units
                        .get(tid)
                        .is_some_and(|t| !t.is_embarked() && Self::are_teams_hostile(team, t.team))
                })
            };
            match &u.order {
                UnitOrder::Idle => OrderStep::Idle {
                    engaged_target: find_engaged(),
                },
                UnitOrder::Move {
                    waypoints,
                    waypoint_idx,
                    formation_offset,
                    policy,
                    ..
                } => {
                    if *policy == RoutePolicy::HoldSafe {
                        return Some(NavGoal {
                            flow_goal: pos,
                            precise_target: pos,
                            policy: RoutePolicy::HoldSafe,
                            direct_terminal_steer: false,
                            is_terminal_waypoint: false,
                            approach_kind: ApproachKind::Single,
                            hover_for_unload: false,
                            is_aggro_chase: false,
                        });
                    }
                    if let Some(&wp) = waypoints.get(*waypoint_idx) {
                        OrderStep::Waypoint {
                            is_attack_move: false,
                            wp,
                            is_last: *waypoint_idx + 1 >= waypoints.len(),
                            formation_offset: *formation_offset,
                            policy: *policy,
                        }
                    } else {
                        OrderStep::AdvanceQueue
                    }
                }
                UnitOrder::AttackMove {
                    waypoints,
                    waypoint_idx,
                    formation_offset,
                    policy,
                    ..
                } => {
                    if let Some(tid) = find_engaged() {
                        if airborne_fixed_wing
                            && is_bomber_overflight
                            && let Some(t_pos) = self.units.get(tid).map(|t| t.pos)
                        {
                            let max_r = self.unit_max_weapon_range(unit_id);
                            return Some(self.compute_fixed_wing_attack_goal(
                                unit_id,
                                pos,
                                t_pos,
                                max_r,
                                is_bomber_overflight,
                                has_restricted_hull_arc,
                                orbit_dir,
                            ));
                        }
                        return None;
                    }
                    if let Some(&wp) = waypoints.get(*waypoint_idx) {
                        OrderStep::Waypoint {
                            is_attack_move: true,
                            wp,
                            is_last: *waypoint_idx + 1 >= waypoints.len(),
                            formation_offset: *formation_offset,
                            policy: *policy,
                        }
                    } else {
                        OrderStep::AdvanceQueue
                    }
                }
                UnitOrder::Patrol {
                    waypoints,
                    waypoint_idx,
                } => {
                    if let Some(&wp) = waypoints.get(*waypoint_idx).or_else(|| waypoints.first()) {
                        OrderStep::Patrol {
                            wp,
                            engaged_target: find_engaged(),
                        }
                    } else {
                        OrderStep::AdvanceQueue
                    }
                }
                UnitOrder::AttackTarget { target } => OrderStep::AttackTarget(*target, None),
                UnitOrder::AttackAttachment {
                    target,
                    slot,
                    generation,
                } => OrderStep::AttackTarget(*target, Some((*slot, *generation))),
                UnitOrder::Guard { target } => OrderStep::Guard(*target),
                UnitOrder::Build { target } | UnitOrder::Repair { target } => {
                    OrderStep::BuildOrRepair(*target)
                }
                UnitOrder::BuildBlueprint {
                    structure_type,
                    tile,
                    ..
                } => OrderStep::BuildBlueprint(*structure_type, *tile),
                UnitOrder::Reclaim { point, target } => {
                    let pos = match target {
                        Some(t) => self.reclaim_position(u, *t)?,
                        None => *point,
                    };
                    OrderStep::Reclaim(pos)
                }
                UnitOrder::BoardTransport { transport } => OrderStep::BoardTransport(*transport),
                UnitOrder::PickupPassenger { passenger } => OrderStep::PickupPassenger(*passenger),
                UnitOrder::UnloadAt { destination } => OrderStep::UnloadAt(*destination),
            }
        };

        match step {
            OrderStep::Idle { engaged_target } => {
                if airborne_fixed_wing && !is_transport && is_bomber_overflight {
                    if let Some(tid) = engaged_target
                        && let Some(t_pos) = self.units.get(tid).map(|t| t.pos)
                    {
                        let max_r = self.unit_max_weapon_range_for_target(unit_id, tid);
                        return Some(self.compute_fixed_wing_attack_goal(
                            unit_id,
                            pos,
                            t_pos,
                            max_r,
                            is_bomber_overflight,
                            has_restricted_hull_arc,
                            orbit_dir,
                        ));
                    }
                    // Check for an immediately engageable hostile before staying idle so
                    // idle fixed-wing aircraft align symmetrically on tick 0 (before `tick_combat`
                    // populates `turret.target`) and honor Aggressive/Defensive/melee interception (`P1-20`).
                    let allows_air_pursuit = self
                        .units
                        .get_dense(dense_idx)
                        .is_some_and(|u| self.stance_allows_idle_pursuit(u));
                    let aggro_leash = if allows_air_pursuit {
                        Some(None)
                    } else {
                        match stance {
                            Stance::Aggressive | Stance::Defensive => Some(None),
                            Stance::HoldPosition | Stance::Scout => {
                                let max_r = self.unit_max_weapon_range(unit_id);
                                if max_r > Fixed::ZERO {
                                    Some(Some((pos, max_r)))
                                } else {
                                    None
                                }
                            }
                            Stance::HoldFire | Stance::ReturnFire => None,
                        }
                    };
                    if let Some(leash) = aggro_leash
                        && let Some((target_pos, stop_r, true)) = self
                            .find_attack_move_aggro_or_assist(
                                dense_idx,
                                unit_id,
                                team,
                                pos,
                                leash,
                                false,
                                vis_mask,
                                vis_enemy_mask,
                                aggro_candidates,
                            )
                    {
                        let max_r = self.unit_max_weapon_range(unit_id).max(stop_r);
                        if vec_distance_le(pos, target_pos, max_r)
                            || is_bomber_overflight
                            || has_restricted_hull_arc
                        {
                            return Some(self.compute_fixed_wing_attack_goal(
                                unit_id,
                                pos,
                                target_pos,
                                max_r,
                                is_bomber_overflight,
                                has_restricted_hull_arc,
                                orbit_dir,
                            ));
                        }
                        return Some(NavGoal {
                            flow_goal: target_pos,
                            precise_target: target_pos,
                            policy: RoutePolicy::Direct,
                            direct_terminal_steer: true,
                            is_terminal_waypoint: false,
                            approach_kind: ApproachKind::Single,
                            hover_for_unload: false,
                            is_aggro_chase: true,
                        });
                    }
                    // G06: Idle aircraft stay in place without orbiting.
                    return None;
                }
                let allows_idle_pursuit = self
                    .units
                    .get_dense(dense_idx)
                    .is_some_and(|u| self.stance_allows_idle_pursuit(u));
                if allows_idle_pursuit {
                    if engaged_target.is_none()
                        && let Some((target_pos, stop_r, true)) = self
                            .find_attack_move_aggro_or_assist(
                                dense_idx,
                                unit_id,
                                team,
                                pos,
                                None,
                                false,
                                vis_mask,
                                vis_enemy_mask,
                                aggro_candidates,
                            )
                        && pos.distance(target_pos) > stop_r
                    {
                        return Some(NavGoal {
                            flow_goal: target_pos,
                            precise_target: target_pos,
                            policy: RoutePolicy::Direct,
                            direct_terminal_steer: false,
                            is_terminal_waypoint: false,
                            approach_kind: ApproachKind::Single,
                            hover_for_unload: false,
                            is_aggro_chase: true,
                        });
                    }
                    None
                } else {
                    // Default `HoldPosition`, `ReturnFire`, `HoldFire`, and `Scout` stand ground
                    // when idle without breaking formation to chase.
                    None
                }
            }
            OrderStep::AdvanceQueue => {
                self.advance_unit_order_queue(unit_id);
                None
            }
            OrderStep::Waypoint {
                is_attack_move,
                wp,
                is_last,
                formation_offset,
                policy,
            } => {
                if is_attack_move
                    && let Some((target_pos, stop_r, is_enemy)) = self
                        .find_attack_move_aggro_or_assist(
                            dense_idx,
                            unit_id,
                            team,
                            pos,
                            None,
                            false,
                            vis_mask,
                            vis_enemy_mask,
                            aggro_candidates,
                        )
                {
                    if is_enemy && airborne_fixed_wing && is_bomber_overflight {
                        return Some(self.compute_fixed_wing_attack_goal(
                            unit_id,
                            pos,
                            target_pos,
                            stop_r,
                            is_bomber_overflight,
                            has_restricted_hull_arc,
                            orbit_dir,
                        ));
                    }
                    if vec_distance_le(pos, target_pos, stop_r) {
                        return None;
                    }
                    return Some(NavGoal {
                        flow_goal: target_pos,
                        precise_target: target_pos,
                        policy: RoutePolicy::Direct,
                        direct_terminal_steer: false,
                        is_terminal_waypoint: false,
                        approach_kind: ApproachKind::Single,
                        hover_for_unload: false,
                        is_aggro_chase: true,
                    });
                }
                // Resolve from the current position, including for queued and
                // refined orders, without overwriting the requested waypoint.
                let wp = self.pathing.reachable_waypoint(
                    pos,
                    self.map.clamp_world_pos(wp),
                    move_domain,
                    over_cliff,
                );
                // SC-010: Dynamic formation follower tracking & regroup (`leader.pos + offset`
                // while leader is moving in transit, switching to leader-rejoin on `regroup_ticks > 0`
                // or > 500 px lag, and widening arrival after the leader has arrived).
                let follower_leader = self
                    .units
                    .dense_slice()
                    .get(dense_idx)
                    .and_then(|u| u.order.leader())
                    .filter(|&lid| lid != unit_id);
                if let Some(lid) = follower_leader {
                    let leader_info = self.units.get(lid).and_then(|l| {
                        (!l.is_embarked() && l.is_alive_hp()).then_some((
                            l.pos,
                            matches!(
                                l.order,
                                UnitOrder::Move { .. } | UnitOrder::AttackMove { .. }
                            ),
                        ))
                    });
                    if let Some((leader_pos, leader_moving)) = leader_info {
                        if leader_moving && !vec_distance_le(leader_pos, wp, Fixed::from_int(3)) {
                            let (regroup, leg_ticks, blocked_ticks) = {
                                let u_f = &self.units.dense_slice()[dense_idx];
                                (u_f.regroup_ticks > 0, u_f.leg_ticks, u_f.blocked_ticks)
                            };
                            let desired_slot =
                                self.map.clamp_world_pos(leader_pos + formation_offset);
                            let dx = pixel::pixels(desired_slot.x - pos.x);
                            let dy = pixel::pixels(desired_slot.y - pos.y);
                            let lag_sq = dx * dx + dy * dy;
                            let trigger_regroup =
                                (lag_sq > 250_000.0_f32 && leg_ticks > 300) || blocked_ticks > 300;
                            if trigger_regroup
                                && let Some(u_mut) = self.units.get_dense_mut(dense_idx)
                            {
                                u_mut.regroup_ticks = 90;
                            }
                            let target_pos = if regroup || trigger_regroup {
                                leader_pos
                            } else if self.is_pos_passable_ext(
                                desired_slot,
                                move_domain,
                                over_cliff,
                            ) {
                                desired_slot
                            } else {
                                leader_pos
                            };
                            // Only steer directly to the dynamic leader slot when unobstructed;
                            // across chokes/bridges share the squad's cached flowfield to `wp`.
                            if self.is_straight_segment_passable_ext(
                                pos,
                                target_pos,
                                move_domain,
                                over_cliff,
                            ) {
                                return Some(NavGoal {
                                    flow_goal: target_pos,
                                    precise_target: target_pos,
                                    policy,
                                    direct_terminal_steer: true,
                                    is_terminal_waypoint: false,
                                    approach_kind: ApproachKind::Follow,
                                    hover_for_unload: false,
                                    is_aggro_chase: false,
                                });
                            }
                        } else if !leader_moving {
                            // Leader has already arrived: once the follower is within the
                            // unobstructed arrival zone (`<= 260 px`), age its widened arrival
                            // radius (`50/70/140/260 px`) so outer members settle smoothly instead
                            // of grinding against arrived squadmates.
                            let raw_precise = self.map.clamp_world_pos(wp + formation_offset);
                            let in_arrival_zone = vec_distance_le(pos, wp, Fixed::from_int(13))
                                && self.is_straight_segment_passable_ext(
                                    pos,
                                    wp,
                                    move_domain,
                                    over_cliff,
                                );
                            let widened_arrived = if in_arrival_zone
                                && let Some(u_mut) = self.units.get_dense_mut(dense_idx)
                            {
                                if !aged_near_goal {
                                    u_mut.near_goal_ticks = u_mut.near_goal_ticks.saturating_add(1);
                                }
                                let rad = follower_arrival_radius(u_mut.near_goal_ticks);
                                within_goal(pos, u_mut.motion.drive_pos, raw_precise, rad)
                            } else {
                                false
                            };
                            if widened_arrived && is_last {
                                self.advance_unit_order_queue(unit_id);
                                return None;
                            }
                        }
                    }
                }
                let raw_precise = if is_last {
                    self.map.clamp_world_pos(wp + formation_offset)
                } else {
                    wp
                };
                // Never steer straight into impassable water/cliffs when a formation offset lands off-domain!
                let precise_passable =
                    self.is_pos_passable_ext(raw_precise, move_domain, over_cliff);
                let precise = if precise_passable {
                    raw_precise
                } else if self.is_pos_passable_ext(wp, move_domain, over_cliff) {
                    wp
                } else {
                    self.find_nearest_passable_pos_near_ext(
                        raw_precise,
                        wp,
                        move_domain,
                        over_cliff,
                        6,
                    )
                    .unwrap_or(wp)
                };
                let precise = if precise == wp {
                    wp
                } else {
                    self.pathing
                        .reachable_waypoint(pos, precise, move_domain, over_cliff)
                };
                let u = &self.units.dense_slice()[dense_idx];
                let idle_landing = airborne_fixed_wing
                    && self
                        .work_rules_ref(u.unit_type)
                        .lift
                        .is_some_and(|lift| lift.only_idle);
                let arrived = if airborne_fixed_wing && !idle_landing {
                    vec_distance_le(pos, precise, arrive_dist.saturating_add(Fixed::ONE))
                } else if (move_domain != MoveDomain::Air
                    || u.afterburner_ticks > 0
                    || idle_landing
                    || (u.exit_producer.is_some()
                        && self.profile_for(u.unit_type).starts_landed_over_land))
                    && is_last
                    && formation_offset == Vec2Fx::ZERO
                {
                    within_goal(
                        pos,
                        u.motion.drive_pos,
                        precise,
                        arrival_radius(u.near_goal_ticks),
                    )
                } else {
                    vec_distance_le(pos, precise, arrive_dist)
                };
                if arrived {
                    if !is_last {
                        let next_wp =
                            self.units
                                .get_dense_mut(dense_idx)
                                .and_then(|u| match &mut u.order {
                                    UnitOrder::Move {
                                        waypoints,
                                        waypoint_idx,
                                        ..
                                    }
                                    | UnitOrder::AttackMove {
                                        waypoints,
                                        waypoint_idx,
                                        ..
                                    } => {
                                        u.leg_ticks = 0;
                                        u.near_goal_ticks = 0;
                                        // P2CM-013: Drain completed prefix + completed destination
                                        // so `waypoints[..waypoint_idx]` is never corrupted by past legs.
                                        waypoints.drain(0..=*waypoint_idx);
                                        *waypoint_idx = 0;
                                        waypoints.first().copied()
                                    }
                                    _ => None,
                                });
                        if let Some(next) = next_wp {
                            return Some(NavGoal {
                                flow_goal: next,
                                precise_target: next,
                                policy,
                                direct_terminal_steer: false,
                                is_terminal_waypoint: false,
                                approach_kind: ApproachKind::Single,
                                hover_for_unload: false,
                                is_aggro_chase: false,
                            });
                        }
                    }
                    self.advance_unit_order_queue(unit_id);
                    return None;
                }
                let direct_terminal = is_last
                    && formation_offset != Vec2Fx::ZERO
                    && {
                        // Fast L1 Chebyshev bound (`|v|_2 <= |v|_1`) avoids `isqrt` when far from `wp`.
                        let l1_bound = formation_offset
                            .x
                            .to_raw()
                            .unsigned_abs()
                            .saturating_add(formation_offset.y.to_raw().unsigned_abs())
                            .saturating_add(3_u32 * (Fixed::SCALE as u32));
                        pos.x.to_raw().abs_diff(wp.x.to_raw()) <= l1_bound
                            && pos.y.to_raw().abs_diff(wp.y.to_raw()) <= l1_bound
                    }
                    && vec_distance_le(
                        pos,
                        wp,
                        vec_length(formation_offset).saturating_add(Fixed::from_int(3)),
                    )
                    && self.is_straight_segment_passable_ext(pos, precise, move_domain, over_cliff);
                Some(NavGoal {
                    flow_goal: if self.is_pos_passable_ext(wp, move_domain, over_cliff) {
                        wp
                    } else {
                        precise
                    },
                    precise_target: precise,
                    policy,
                    direct_terminal_steer: direct_terminal,
                    is_terminal_waypoint: is_last,
                    approach_kind: if is_last && formation_offset != Vec2Fx::ZERO {
                        ApproachKind::Group
                    } else {
                        ApproachKind::Single
                    },
                    hover_for_unload: false,
                    is_aggro_chase: false,
                })
            }
            OrderStep::Patrol { wp, engaged_target } => {
                // Engage enemies encountered along the patrol route (respecting O04/O05/O06).
                if let Some(tid) = engaged_target {
                    if airborne_fixed_wing
                        && is_bomber_overflight
                        && let Some(t_pos) = self.units.get(tid).map(|t| t.pos)
                    {
                        let max_r = self.unit_max_weapon_range(unit_id);
                        return Some(self.compute_fixed_wing_attack_goal(
                            unit_id,
                            pos,
                            t_pos,
                            max_r,
                            is_bomber_overflight,
                            has_restricted_hull_arc,
                            orbit_dir,
                        ));
                    }
                    return None;
                }
                if let Some((target_pos, stop_r, is_enemy)) = self.find_attack_move_aggro_or_assist(
                    dense_idx,
                    unit_id,
                    team,
                    pos,
                    None,
                    true,
                    vis_mask,
                    vis_enemy_mask,
                    aggro_candidates,
                ) {
                    if is_enemy && airborne_fixed_wing && is_bomber_overflight {
                        return Some(self.compute_fixed_wing_attack_goal(
                            unit_id,
                            pos,
                            target_pos,
                            stop_r,
                            is_bomber_overflight,
                            has_restricted_hull_arc,
                            orbit_dir,
                        ));
                    }
                    if vec_distance_le(pos, target_pos, stop_r) {
                        return None;
                    }
                    return Some(NavGoal {
                        flow_goal: target_pos,
                        precise_target: target_pos,
                        policy: RoutePolicy::Direct,
                        direct_terminal_steer: false,
                        is_terminal_waypoint: false,
                        approach_kind: ApproachKind::Single,
                        hover_for_unload: false,
                        is_aggro_chase: true,
                    });
                }
                // Patrol recent attacker exception (`q(3)` -> < 3000 ms, O05) when stance allows combat.
                if Self::stance_allows_combat(stance)
                    && let Some((att_id, damaged_ms)) = self
                        .units
                        .get_dense(dense_idx)
                        .and_then(|u| Some((u.last_attacker?, u.last_damaged_ms?)))
                    && self.sim_clock_ms.saturating_sub(damaged_ms) < 3_000
                    && let Some(att_pos) =
                        self.is_guard_threat_eligible(unit_id, team, att_id, true)
                {
                    let max_r = self.unit_max_weapon_range_for_target(unit_id, att_id);
                    if let Some((approach_pos, stop_r)) = self.resolve_firing_approach_pos(
                        unit_id,
                        att_id,
                        team,
                        pos,
                        att_pos,
                        max_r,
                        move_domain,
                        over_cliff,
                    ) {
                        if vec_distance_le(pos, approach_pos, stop_r) {
                            return None;
                        }
                        return Some(NavGoal {
                            flow_goal: approach_pos,
                            precise_target: approach_pos,
                            policy: RoutePolicy::Direct,
                            direct_terminal_steer: false,
                            is_terminal_waypoint: false,
                            approach_kind: ApproachKind::Single,
                            hover_for_unload: false,
                            is_aggro_chase: true,
                        });
                    }
                }
                let wp = self.pathing.reachable_waypoint(
                    pos,
                    self.map.clamp_world_pos(wp),
                    move_domain,
                    over_cliff,
                );
                let (
                    has_waiting_orders,
                    has_multi_wps,
                    had_prev_req,
                    last_contact_tick,
                    wall_block_ticks,
                ) = self
                    .units
                    .get_dense(dense_idx)
                    .map_or((false, false, false, None, 0), |u| {
                        let multi_wps = matches!(
                            u.order,
                            UnitOrder::Patrol { ref waypoints, .. } if waypoints.len() > 1
                        );
                        (
                            !u.order_queue.is_empty(),
                            multi_wps,
                            u.had_prev_move_req,
                            u.motion.last_contact_tick,
                            u.wall_block_ticks,
                        )
                    });
                let recent_contact = last_contact_tick
                    .is_some_and(|t| t == self.tick.0 || t.saturating_add(1) == self.tick.0);
                // P2CM-029: When a patrol waypoint lies inside a dynamic building or obstacle and
                // the patroller has pushed into it, widen the arrival radius to the obstructed band
                // so patrol rotates cleanly past the blocked leg instead of wedging at ~30.2 px.
                let obstructed_stuck = wall_block_ticks > 15
                    && !self.pathing.is_tile_passable_ext(
                        self.map.clamp_tile(self.map.world_to_tile(wp)),
                        move_domain,
                        over_cliff,
                    );
                let wide = !had_prev_req || recent_contact || obstructed_stuck;
                let is_multi_leg = has_waiting_orders || has_multi_wps;
                // O01/REG-04: Multi-leg Patrol rotates strictly at d² < (wide ? 70 : 30)² px;
                // lone Patrol holds strictly within d² < (wide ? 80 : 30)² px against current position.
                let tol = if airborne_fixed_wing {
                    arrive_dist.saturating_add(Fixed::ONE)
                } else if is_multi_leg {
                    if wide {
                        Fixed::from_ratio(7, 2) // 70 px = 3.5 t
                    } else {
                        Fixed::from_ratio(3, 2) // 30 px = 1.5 t
                    }
                } else if wide {
                    Fixed::from_int(4) // 80 px = 4.0 t
                } else {
                    Fixed::from_ratio(3, 2) // 30 px = 1.5 t
                };
                let tol_raw = u128::from(tol.to_raw().unsigned_abs());
                // Land lone-waypoint Patrol uses `use_prior_step = true` so arrival evaluates at
                // `pos + preview_travel` to align with post-steer integration (`F36`).
                let arrival_pos = if !is_multi_leg && move_domain == MoveDomain::Land {
                    pos + preview_travel(&self.units.dense_slice()[dense_idx])
                } else {
                    pos
                };
                let within_tol = arrival_pos.distance_sq_raw(wp) < tol_raw.saturating_mul(tol_raw);
                if within_tol {
                    if has_multi_wps {
                        let tick = self.tick.0;
                        let next_pt =
                            self.units
                                .get_dense_mut(dense_idx)
                                .and_then(|u| match &mut u.order {
                                    UnitOrder::Patrol {
                                        waypoints,
                                        waypoint_idx,
                                    } if waypoints.len() > 1 => {
                                        *waypoint_idx = (*waypoint_idx + 1) % waypoints.len();
                                        u.patrol_assigned_tick = tick;
                                        waypoints.get(*waypoint_idx).copied()
                                    }
                                    _ => None,
                                });
                        if let Some(next_pt) = next_pt {
                            return Some(NavGoal {
                                flow_goal: next_pt,
                                precise_target: next_pt,
                                policy: RoutePolicy::Direct,
                                direct_terminal_steer: false,
                                is_terminal_waypoint: false,
                                approach_kind: ApproachKind::Single,
                                hover_for_unload: false,
                                is_aggro_chase: false,
                            });
                        }
                    } else if has_waiting_orders {
                        // O01: Rotate flattened Patrol leg to tail unless saturated at 29 (1+28),
                        // in which case advancing drops the rotated copy (leaving 28).
                        let tick = self.tick.0;
                        if let Some(u) = self.units.get_dense_mut(dense_idx) {
                            let rotated = u.order.clone();
                            let was_saturated = u.order_queue.len() >= crate::unit::MAX_ORDER_QUEUE;
                            u.reset_order_progress();
                            let next = u.order_queue.remove(0);
                            if !was_saturated {
                                u.order_queue.push(rotated);
                            }
                            if matches!(next, UnitOrder::Patrol { .. }) {
                                u.patrol_assigned_tick = tick;
                            }
                            u.active_order_id = match &next {
                                UnitOrder::Move { order_id, .. }
                                | UnitOrder::AttackMove { order_id, .. } => *order_id,
                                _ => None,
                            };
                            u.order = next;
                        }
                        return None;
                    }
                    // Lone Patrol holds indefinitely without dequeuing.
                    None
                } else {
                    Some(NavGoal {
                        flow_goal: wp,
                        precise_target: wp,
                        policy: RoutePolicy::Direct,
                        direct_terminal_steer: false,
                        is_terminal_waypoint: !is_multi_leg,
                        approach_kind: ApproachKind::Single,
                        hover_for_unload: false,
                        is_aggro_chase: false,
                    })
                }
            }
            OrderStep::AttackTarget(target, binding) => {
                // P2CM-015: Dispatch bomber overflight BEFORE attachment-death early return so
                // socket death mid-pass runs bomber rescan and 600 px turnaround retreat.
                if is_bomber_overflight {
                    return self
                        .step_bomber_attack_goal(unit_id, team, pos, stance, target, binding);
                }
                let socket_pos = if let Some((slot, generation)) = binding {
                    let Some(p) = self.attachment_target(team, target, slot, generation) else {
                        self.clear_attack_path(unit_id);
                        self.advance_unit_order_queue(unit_id);
                        return None;
                    };
                    Some(p)
                } else {
                    None
                };
                let mut active_target = target;
                let t_pos = if let Some(p) = self
                    .units
                    .get(target)
                    .filter(|t| {
                        Self::are_teams_hostile(team, t.team)
                            && !t.is_embarked()
                            && ((!t.is_stealth && !t.is_submerged)
                                || self.fog.unit_visibility_with_id(
                                    team,
                                    t.id,
                                    t.team,
                                    t.pos,
                                    t.is_stealth,
                                    t.is_submerged,
                                ) == UnitVisibility::Visible)
                    })
                    .map(|t| socket_pos.unwrap_or(t.pos))
                {
                    p
                } else {
                    // P2CM-043: When an explicit AttackTarget dies with an empty queue, adopt live
                    // `primary_target` if valid, or scan within stance radius when `S == 0`.
                    let (queue_empty, scan_ready, existing_primary) = self
                        .units
                        .get_dense(dense_idx)
                        .map_or((false, false, None), |u| {
                            (
                                u.order_queue.is_empty(),
                                u.target_scan_ticks == 0,
                                u.primary_target,
                            )
                        });
                    let can_chain = Self::stance_allows_combat(stance) && queue_empty;
                    let chained = if can_chain {
                        existing_primary
                            .filter(|&pid| pid != target)
                            .and_then(|pid| {
                                let p_pos = self
                                    .units
                                    .get(pid)
                                    .filter(|t| {
                                        Self::are_teams_hostile(team, t.team) && !t.is_embarked()
                                    })?
                                    .pos;
                                self.unit_can_engage_target(unit_id, pid)
                                    .then_some((pid, p_pos))
                            })
                            .or_else(|| {
                                if scan_ready {
                                    self.find_guard_intercept_target(unit_id, team, pos)
                                } else {
                                    None
                                }
                            })
                    } else {
                        None
                    };
                    if let Some((new_id, new_pos)) = chained {
                        self.clear_attack_path(unit_id);
                        if let Some(u_mut) = self.units.get_dense_mut(dense_idx) {
                            u_mut.order = UnitOrder::AttackTarget { target: new_id };
                            u_mut.primary_target = Some(new_id);
                            u_mut.primary_target_slot = None;
                            u_mut.target_assign_ticks = 0;
                            u_mut.reset_order_progress();
                            u_mut.formation_leader_reverse_ok = false;
                        }
                        active_target = new_id;
                        new_pos
                    } else {
                        self.clear_attack_path(unit_id);
                        self.advance_unit_order_queue(unit_id);
                        return None;
                    }
                };
                let target = active_target;
                let rising_air_range = self.unit_air_range_for_rising_target(unit_id, target);
                if !self.unit_can_engage_target(unit_id, target) && rising_air_range.is_none() {
                    self.advance_unit_order_queue(unit_id);
                    return None;
                }
                // Explicit attack orders approach their victim regardless of passive stance;
                // firing remains gated by `stance_allows_combat` in combat.rs.
                let mut max_weapon_range = self.unit_max_weapon_range_for_target(unit_id, target);
                if max_weapon_range <= Fixed::ZERO
                    && let Some(air_r) = rising_air_range
                {
                    max_weapon_range = air_r;
                }
                if max_weapon_range <= Fixed::ZERO {
                    self.advance_unit_order_queue(unit_id);
                    return None;
                }
                // G08: Inside global range, non-fixed stop radius subtracts 1 px, another 2 px
                // if `is_melee`, and another 3 px if slot 0 warmup > 5.
                let stop_sub_px = {
                    let u_ref = self.units.get(unit_id);
                    let prof = u_ref.map(|u| self.profile_for(u.unit_type));
                    if prof.is_some_and(|p| p.is_fixed_firing) {
                        0_i64
                    } else {
                        let mut sub = 1_i64;
                        if prof.is_some_and(|p| p.is_melee) {
                            sub += 2;
                        }
                        if prof
                            .and_then(|p| p.turrets.first())
                            .is_some_and(|t| t.warmup_ticks > 5)
                        {
                            sub += 3;
                        }
                        sub
                    }
                };
                let stop_range = max_weapon_range
                    .saturating_sub(Fixed::from_ratio(stop_sub_px, 20))
                    .max(Fixed::ZERO);
                let in_stop_range = {
                    let dx = pixel::pixels(t_pos.x) - pixel::pixels(pos.x);
                    let dy = pixel::pixels(t_pos.y) - pixel::pixels(pos.y);
                    let r_px = pixel::pixels(stop_range);
                    dx * dx + dy * dy < r_px * r_px
                };
                if in_stop_range {
                    self.clear_attack_path(unit_id);
                    None
                } else if move_domain != MoveDomain::Air {
                    self.step_attack_approach_goal(
                        dense_idx,
                        unit_id,
                        pos,
                        t_pos,
                        move_domain,
                        over_cliff,
                        max_weapon_range,
                        solver,
                    )
                } else {
                    Some(NavGoal {
                        flow_goal: t_pos,
                        precise_target: t_pos,
                        policy: RoutePolicy::Direct,
                        direct_terminal_steer: false,
                        is_terminal_waypoint: false,
                        approach_kind: ApproachKind::Single,
                        hover_for_unload: false,
                        is_aggro_chase: false,
                    })
                }
            }
            OrderStep::Guard(target) => {
                // O11: Keep Guard alive while living ward is embarked; end only on death/removal
                // or (!ward.can_be_guarded && hostile).
                let Some((
                    ally_pos,
                    ally_radius,
                    ally_team,
                    ally_embarked,
                    ally_can_be_guarded,
                    ally_last_attacker,
                    ally_last_damaged_ms,
                )) = self.units.get(target).map(|a| {
                    (
                        a.pos,
                        a.radius,
                        a.team,
                        a.is_embarked(),
                        self.unit_can_be_guarded(a.unit_type),
                        a.last_attacker,
                        a.last_damaged_ms,
                    )
                })
                else {
                    self.advance_unit_order_queue(unit_id);
                    return None;
                };
                if !ally_can_be_guarded && Self::are_teams_hostile(team, ally_team) {
                    self.advance_unit_order_queue(unit_id);
                    return None;
                }

                let d_ward_sq = pos.distance_sq_raw(ally_pos);
                let raw_sq = |tiles: Fixed| -> u128 {
                    let r = u128::from(tiles.to_raw().unsigned_abs());
                    r.saturating_mul(r)
                };
                let clear_w_sq = raw_sq(Fixed::from_ratio(15, 2)); // 150 px = 7.5 t
                let unready_ret_sq = raw_sq(Fixed::from_ratio(35, 2)); // 350 px = 17.5 t
                let returning_abort_sq = raw_sq(Fixed::from_ratio(45, 2)); // 450 px = 22.5 t
                let hard_ret_sq = raw_sq(Fixed::from_ratio(55, 2)); // 550 px = 27.5 t

                let (
                    mut guard_returning,
                    guard_moving,
                    self_last_attacker,
                    self_last_damaged_ms,
                    current_turret_target,
                ) = self
                    .units
                    .get_dense(dense_idx)
                    .map_or((false, true, None, None, None), |u| {
                        let cur_r = u.turrets.iter().find_map(|t| t.target);
                        (
                            u.guard_returning,
                            u.guard_moving,
                            u.last_attacker,
                            u.last_damaged_ms,
                            cur_r,
                        )
                    });

                // O07 / O08: Threat handling runs BEFORE builder assist.
                if Self::stance_allows_combat(stance) {
                    // 1. Live current target R, or scanned enemy within order/stance acquisition radius.
                    let active_threat = current_turret_target
                        .and_then(|rid| {
                            self.is_guard_threat_eligible(unit_id, team, rid, false)
                                .map(|rpos| (rid, rpos, true))
                        })
                        .or_else(|| {
                            self.find_guard_intercept_target(unit_id, team, pos)
                                .map(|(tid, tpos)| (tid, tpos, false))
                        });
                    if let Some((threat_id, threat_pos, has_turret_lock)) = active_threat {
                        let max_r = self.unit_max_weapon_range_for_target(unit_id, threat_id);
                        let ready =
                            has_turret_lock && pos.distance_sq_raw(threat_pos) < raw_sq(max_r);
                        if d_ward_sq < clear_w_sq {
                            guard_returning = false;
                        }
                        let must_return = (!ready
                            && (guard_returning || d_ward_sq > unready_ret_sq))
                            || d_ward_sq > hard_ret_sq
                            || (guard_returning && d_ward_sq > returning_abort_sq);
                        if must_return {
                            guard_returning = true;
                            if let Some(u) = self.units.get_dense_mut(dense_idx) {
                                u.guard_returning = true;
                            }
                        } else {
                            guard_returning = false;
                            if let Some(u) = self.units.get_dense_mut(dense_idx) {
                                u.guard_returning = false;
                            }
                            if is_bomber_overflight && airborne_fixed_wing {
                                return Some(self.compute_bomber_overflight_goal(
                                    unit_id, pos, threat_pos, orbit_dir,
                                ));
                            }
                            if ready {
                                return None;
                            }
                            let (shortest, _) = self.weapon_ranges_for_target(unit_id, threat_id);
                            let stop_r = max_r.saturating_mul(Fixed::from_ratio(4, 5)).min(
                                shortest
                                    .saturating_sub(Fixed::from_ratio(1, 20))
                                    .max(Fixed::ZERO),
                            );
                            if pos.distance(threat_pos) <= stop_r {
                                return None;
                            }
                            if let Some((approach_pos, _)) = self.resolve_firing_approach_pos(
                                unit_id,
                                threat_id,
                                team,
                                pos,
                                threat_pos,
                                max_r,
                                move_domain,
                                over_cliff,
                            ) {
                                return Some(NavGoal {
                                    flow_goal: approach_pos,
                                    precise_target: approach_pos,
                                    policy: RoutePolicy::Direct,
                                    direct_terminal_steer: false,
                                    is_terminal_waypoint: false,
                                    approach_kind: ApproachKind::Single,
                                    hover_for_unload: false,
                                    is_aggro_chase: true,
                                });
                            }
                        }
                    }

                    // 2. Recent attacker fallback (< 2000 ms, exact 2000 ms is stale; O08):
                    //    ward's recent attacker first, then escort's own recent attacker if !w.
                    let recent_ward_att = ally_last_attacker
                        .filter(|_| {
                            ally_last_damaged_ms
                                .is_some_and(|ms| self.sim_clock_ms.saturating_sub(ms) < 2_000)
                        })
                        .and_then(|aid| {
                            self.is_guard_threat_eligible(unit_id, team, aid, true)
                                .map(|apos| (aid, apos))
                        });
                    let recent_self_att = if recent_ward_att.is_none() && !guard_returning {
                        self_last_attacker
                            .filter(|_| {
                                self_last_damaged_ms
                                    .is_some_and(|ms| self.sim_clock_ms.saturating_sub(ms) < 2_000)
                            })
                            .and_then(|aid| {
                                self.is_guard_threat_eligible(unit_id, team, aid, true)
                                    .map(|apos| (aid, apos))
                            })
                    } else {
                        None
                    };
                    if let Some((att_id, att_pos)) = recent_ward_att.or(recent_self_att) {
                        let max_r = self.unit_max_weapon_range_for_target(unit_id, att_id);
                        if let Some((approach_pos, stop_r)) = self.resolve_firing_approach_pos(
                            unit_id,
                            att_id,
                            team,
                            pos,
                            att_pos,
                            max_r,
                            move_domain,
                            over_cliff,
                        ) {
                            if pos.distance(approach_pos) <= stop_r {
                                return None;
                            }
                            return Some(NavGoal {
                                flow_goal: approach_pos,
                                precise_target: approach_pos,
                                policy: RoutePolicy::Direct,
                                direct_terminal_steer: false,
                                is_terminal_waypoint: false,
                                approach_kind: ApproachKind::Single,
                                hover_for_unload: false,
                                is_aggro_chase: true,
                            });
                        }
                    }
                }

                // O12 / O13: After threat handling, builders on Guard assist ONLY the unembarked
                // guarded ward itself or the ward's active Build/Repair target (never unrelated
                // buildings or upgrades).
                let is_builder = self.units.get_dense(dense_idx).is_some_and(|u| {
                    let bp = self.profile_for(u.unit_type);
                    let eff_rep = if u.is_deployed {
                        bp.deployed_repair_per_sec.unwrap_or(bp.repair_per_sec)
                    } else {
                        bp.repair_per_sec
                    };
                    !bp.is_structure && (bp.build_power > 0 || eff_rep > Fixed::ZERO)
                });
                if is_builder
                    && !ally_embarked
                    && ally_team == team
                    && let Some((assist_pos, reach)) =
                        self.find_guard_builder_assist(unit_id, team, pos, target)
                {
                    if pos.distance(assist_pos) > reach {
                        return Some(NavGoal {
                            flow_goal: assist_pos,
                            precise_target: assist_pos,
                            policy: RoutePolicy::Direct,
                            direct_terminal_steer: false,
                            is_terminal_waypoint: false,
                            approach_kind: ApproachKind::Single,
                            hover_for_unload: false,
                            is_aggro_chase: true,
                        });
                    }
                    return None;
                }

                // O02: Stateful Guard follow threshold = r1 + r2 + (guard_moving ? 80 : 100) px.
                // Equality or less skips movement and resets `guard_returning = false`.
                let follow_pad = if guard_moving {
                    Fixed::from_int(4) // 80 px
                } else {
                    Fixed::from_int(5) // 100 px
                };
                let desired_gap = ally_radius
                    .saturating_add(radius)
                    .saturating_add(follow_pad);
                if d_ward_sq > raw_sq(desired_gap) {
                    Some(NavGoal {
                        flow_goal: ally_pos,
                        precise_target: ally_pos,
                        policy: RoutePolicy::Direct,
                        direct_terminal_steer: false,
                        is_terminal_waypoint: false,
                        approach_kind: ApproachKind::Follow,
                        hover_for_unload: false,
                        is_aggro_chase: false,
                    })
                } else {
                    if let Some(u) = self.units.get_dense_mut(dense_idx) {
                        u.guard_returning = false;
                    }
                    None
                }
            }
            OrderStep::BuildOrRepair(target) => {
                let Some(ally) = self
                    .units
                    .get(target)
                    .filter(|a| a.team == team && !a.is_embarked())
                else {
                    self.advance_unit_order_queue(unit_id);
                    return None;
                };
                let worker = self.units.get_dense(dense_idx)?;
                if pos.distance(ally.pos) > self.work_reach(worker, ally.unit_type) {
                    Some(NavGoal {
                        flow_goal: ally.pos,
                        precise_target: ally.pos,
                        policy: RoutePolicy::Direct,
                        direct_terminal_steer: false,
                        is_terminal_waypoint: false,
                        approach_kind: ApproachKind::Single,
                        hover_for_unload: false,
                        is_aggro_chase: false,
                    })
                } else {
                    None
                }
            }
            OrderStep::BuildBlueprint(structure_type, tile) => {
                let worker = self.units.get_dense(dense_idx)?;
                let center = self.build_target_center(structure_type, tile);
                let reach = self.construction_range(worker, structure_type);
                let landing = reach <= Fixed::from_ratio(25, 20)
                    && worker.altitude > Fixed::from_ratio(4, 20);
                let distance = pos.distance(center);
                let requested = distance > reach || landing;
                let approach = if move_domain == MoveDomain::Air
                    && let Some(flight) = &mut self.units.get_dense_mut(dense_idx)?.vertical_flight
                {
                    // A fresh direct route supplies its waypoint on the next
                    // update. A short-reach order can still be waiting for
                    // landing when the route expires, even at zero velocity.
                    let path = &mut flight.approach;
                    path.refresh = path.refresh.saturating_sub(1).min(90);
                    path.moving = requested && path.waypoint;
                    if requested && !path.waypoint && path.refresh == 0 {
                        path.waypoint = true;
                        path.refresh = 500;
                    } else if !requested || distance < Fixed::from_ratio(4, 20) {
                        path.waypoint = false;
                    }
                    path.moving && path.waypoint
                } else {
                    requested
                };
                if approach {
                    Some(NavGoal {
                        flow_goal: center,
                        precise_target: center,
                        policy: RoutePolicy::Direct,
                        direct_terminal_steer: move_domain == MoveDomain::Air,
                        is_terminal_waypoint: true,
                        approach_kind: ApproachKind::Single,
                        hover_for_unload: false,
                        is_aggro_chase: false,
                    })
                } else {
                    None
                }
            }
            OrderStep::Reclaim(point) => {
                let worker = self.units.get_dense(dense_idx)?;
                let reach = if let UnitOrder::Reclaim {
                    target: Some(target),
                    ..
                } = worker.order
                {
                    self.reclaim_reach(worker, target)
                } else {
                    self.builder_range(worker)
                };
                if pos.distance(point) > reach {
                    Some(NavGoal {
                        flow_goal: point,
                        precise_target: point,
                        policy: RoutePolicy::Direct,
                        direct_terminal_steer: move_domain == MoveDomain::Air,
                        is_terminal_waypoint: true,
                        approach_kind: ApproachKind::Single,
                        hover_for_unload: false,
                        is_aggro_chase: false,
                    })
                } else {
                    None
                }
            }
            OrderStep::BoardTransport(transport) => {
                let Some((tr_pos, tr_is_struct, tr_radius)) = self
                    .units
                    .get(transport)
                    .filter(|t| t.team == team && !t.is_embarked())
                    .map(|t| (t.pos, t.is_structure, t.radius))
                else {
                    self.advance_unit_order_queue(unit_id);
                    return None;
                };
                if !self.can_transport_unit(transport, unit_id, false) {
                    self.advance_unit_order_queue(unit_id);
                    return None;
                }
                let dx = crate::pixel::pixels(tr_pos.x) - crate::pixel::pixels(pos.x);
                let dy = crate::pixel::pixels(tr_pos.y) - crate::pixel::pixels(pos.y);
                let dist_sq_px = dx * dx + dy * dy;
                if tr_is_struct {
                    // SC-007/P2CM-041: Structure transport reach envelope:
                    // embark inside `21 px` (or `tr_radius + 31 px` when wall-blocked),
                    // and age `near_goal_ticks` inside `31 px` with 240-tick fallback.
                    let tr_r_px = crate::pixel::pixels(tr_radius);
                    let wall_blocked = self.units.dense_slice()[dense_idx].wall_block_ticks > 0;
                    let reach_px = if wall_blocked {
                        tr_r_px + 31.0_f32
                    } else {
                        21.0_f32
                    };
                    let near_px = 31.0_f32;
                    let mut fallback_ready = false;
                    if dist_sq_px < near_px * near_px
                        && let Some(u_mut) = self.units.get_dense_mut(dense_idx)
                    {
                        u_mut.near_goal_ticks = u_mut.near_goal_ticks.saturating_add(1);
                        fallback_ready = u_mut.near_goal_ticks > 240;
                    }
                    if dist_sq_px < reach_px * reach_px || fallback_ready {
                        embarks.push((unit_id, transport, false));
                        return None;
                    }
                } else if vec_distance_lt(pos, tr_pos, BOARDING_RANGE) {
                    embarks.push((unit_id, transport, false));
                    return None;
                }
                let direct_near = dist_sq_px < 48_400.0_f32
                    && (move_domain == MoveDomain::Air
                        || tr_is_struct
                        || self.is_pos_passable_ext(tr_pos, move_domain, over_cliff));
                Some(NavGoal {
                    flow_goal: tr_pos,
                    precise_target: tr_pos,
                    policy: RoutePolicy::Direct,
                    direct_terminal_steer: direct_near,
                    is_terminal_waypoint: false,
                    approach_kind: ApproachKind::Single,
                    hover_for_unload: false,
                    is_aggro_chase: false,
                })
            }
            OrderStep::PickupPassenger(passenger) => {
                let Some(p_pos) = self
                    .units
                    .get(passenger)
                    .filter(|p| !p.under_construction && !p.is_embarked())
                    .map(|p| p.pos)
                else {
                    self.advance_unit_order_queue(unit_id);
                    return None;
                };
                if !self.can_transport_unit(unit_id, passenger, false) {
                    self.advance_unit_order_queue(unit_id);
                    return None;
                }
                let dx = crate::pixel::pixels(p_pos.x) - crate::pixel::pixels(pos.x);
                let dy = crate::pixel::pixels(p_pos.y) - crate::pixel::pixels(pos.y);
                let dist_sq_px = dx * dx + dy * dy;
                let boarding_sq_raw = {
                    let r = u128::from(BOARDING_RANGE.to_raw().unsigned_abs());
                    r.saturating_mul(r)
                };
                if pos.distance_sq_raw(p_pos) <= boarding_sq_raw {
                    embarks.push((passenger, unit_id, true));
                    None
                } else {
                    let direct_near = dist_sq_px < 72_900.0_f32
                        && (move_domain == MoveDomain::Air
                            || self.is_pos_passable_ext(p_pos, move_domain, over_cliff));
                    Some(NavGoal {
                        flow_goal: p_pos,
                        precise_target: p_pos,
                        policy: RoutePolicy::Direct,
                        direct_terminal_steer: direct_near,
                        is_terminal_waypoint: false,
                        approach_kind: ApproachKind::Single,
                        hover_for_unload: false,
                        is_aggro_chase: false,
                    })
                }
            }
            OrderStep::UnloadAt(destination) => {
                let unload_dist = arrive_dist.saturating_add(Fixed::ONE);
                let dist = pos.distance(destination);
                let dropping = self.units.dense_slice()[dense_idx].unloading_active;
                if dist <= unload_dist || dropping {
                    unloads.push(unit_id);
                    None
                } else {
                    let can_direct_steer = move_domain == MoveDomain::Air
                        || self.is_pos_passable_ext(destination, move_domain, over_cliff);
                    Some(NavGoal {
                        flow_goal: destination,
                        precise_target: destination,
                        policy: RoutePolicy::Direct,
                        direct_terminal_steer: can_direct_steer && dist <= Fixed::from_int(4),
                        is_terminal_waypoint: false,
                        approach_kind: ApproachKind::Single,
                        hover_for_unload: dist <= unload_dist.saturating_add(Fixed::ONE),
                        is_aggro_chase: false,
                    })
                }
            }
        }
    }

    /// Computes squad formation offsets using `@pathing::PathingEngine::compute_formation_offsets`
    /// and assigns each member a destination to resolve when the order becomes active.
    #[expect(
        clippy::too_many_arguments,
        reason = "forwards full squad move parameters to handle_squad_move_ext"
    )]
    pub(crate) fn handle_squad_move(
        &mut self,
        team: TeamId,
        order_id: OrderId,
        units: &[UnitId],
        destination: Vec2Fx,
        policy: RoutePolicy,
        formation: rw_types::Formation,
        attack_move: bool,
        queued: bool,
        events: &mut TickEvents,
    ) {
        self.handle_squad_move_ext(
            team,
            order_id,
            units,
            destination,
            policy,
            formation,
            attack_move,
            queued,
            false,
            events,
        );
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "squad move dispatch carries explicit near-tail provenance flag alongside order fields"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "squad order dispatch partitions mixed domains, sorts TanksFront roles, and clamps formation offsets"
    )]
    pub(crate) fn handle_squad_move_ext(
        &mut self,
        team: TeamId,
        order_id: OrderId,
        units: &[UnitId],
        destination: Vec2Fx,
        policy: RoutePolicy,
        formation: rw_types::Formation,
        attack_move: bool,
        queued: bool,
        replace_near_tail: bool,
        events: &mut TickEvents,
    ) {
        let valid: Vec<UnitId> = crate::world::selection(units)
            .filter(|&uid| {
                self.units.get(uid).is_some_and(|u| {
                    u.team == team
                        && !u.is_structure
                        && !u.is_embarked()
                        && !u.is_deployed
                        && u.deploy_transition_ticks == 0
                })
            })
            .collect();
        if valid.is_empty() {
            return;
        }

        let clamped_dest = self.map.clamp_world_pos(destination);
        let ripple_kind = if !policy.is_direct() {
            OrderRippleKind::SmartFlank
        } else if attack_move {
            OrderRippleKind::Attack
        } else {
            OrderRippleKind::Move
        };
        self.emit_visual_effect(
            VisualEffectKind::OrderRipple {
                team,
                pos: clamped_dest,
                kind: ripple_kind,
            },
            22,
            Some(team),
            false,
            events,
        );

        // M22/RC5224: Stock Default formation chooses leaders strictly among units whose new
        // order becomes their active head (`!queued` or currently `Idle`); units appending behind
        // an active order keep independent ungrouped waypoints without stealing leader slots.
        if formation == rw_types::Formation::Default {
            let (head_units, queued_units): (Vec<UnitId>, Vec<UnitId>) =
                valid.into_iter().partition(|&uid| {
                    !queued
                        || self
                            .units
                            .get(uid)
                            .is_some_and(|u| matches!(u.order, UnitOrder::Idle))
                });
            let mut sum_x = 0.0_f32;
            let mut sum_y = 0.0_f32;
            let mut cnt = 0_u32;
            for &uid in &head_units {
                if let Some(u) = self.units.get(uid) {
                    sum_x += pixel::pixels(u.pos.x);
                    sum_y += pixel::pixels(u.pos.y);
                    cnt += 1;
                }
            }
            #[expect(
                clippy::cast_precision_loss,
                reason = "squad size fits accurately in f32"
            )]
            let group_bearing = if cnt > 0 {
                pixel::bearing_degrees(
                    pixel::pixels(clamped_dest.x) - sum_x / (cnt as f32),
                    pixel::pixels(clamped_dest.y) - sum_y / (cnt as f32),
                )
            } else {
                0.0_f32
            };
            // P4CM-003: Wide-spread formation grouping is enabled exclusively for AI squad
            // attack commands (never for human player selections).
            let wide_spread = attack_move
                && !head_units.is_empty()
                && head_units.iter().all(|&uid| {
                    self.units.get(uid).is_some_and(|u| {
                        self.config.players.iter().any(|slot| {
                            slot.id == u.owner
                                && matches!(
                                    slot.control,
                                    rw_types::PlayerControl::Ai
                                        | rw_types::PlayerControl::DeterministicAi
                                )
                        })
                    })
                });
            let mut assigned =
                self.compute_leader_relative_formations(&head_units, clamped_dest, wide_spread);
            for uid in queued_units {
                assigned.push((uid, None, Vec2Fx::ZERO));
            }
            for (uid, leader, raw_offset) in assigned {
                let (domain, over_cliff) =
                    self.units.get(uid).map_or((MoveDomain::Land, false), |u| {
                        let eff_domain = if u.is_submerged && u.move_domain == MoveDomain::Air {
                            MoveDomain::Naval
                        } else {
                            u.move_domain
                        };
                        (eff_domain, self.profile_for(u.unit_type).over_cliff)
                    });
                let classic = domain == MoveDomain::Land && !attack_move && policy.is_direct();
                let unit_dest =
                    if classic || self.is_pos_passable_ext(clamped_dest, domain, over_cliff) {
                        clamped_dest
                    } else {
                        self.find_nearest_passable_pos_near_ext(
                            clamped_dest,
                            clamped_dest,
                            domain,
                            over_cliff,
                            16,
                        )
                        .unwrap_or(clamped_dest)
                    };
                let offset =
                    self.clamp_formation_offset_passable(unit_dest, raw_offset, domain, over_cliff);
                let order = if attack_move {
                    UnitOrder::AttackMove {
                        order_id: Some(order_id),
                        waypoints: crate::unit::WaypointQueue::single(unit_dest),
                        waypoint_idx: 0,
                        formation_offset: offset,
                        leader,
                        policy,
                    }
                } else {
                    UnitOrder::Move {
                        order_id: Some(order_id),
                        waypoints: crate::unit::WaypointQueue::single(unit_dest),
                        waypoint_idx: 0,
                        formation_offset: offset,
                        leader,
                        policy,
                    }
                };
                if self.assign_unit_order_with_near_replace(
                    uid,
                    order,
                    Some(order_id),
                    queued,
                    replace_near_tail,
                ) && let Some(u) = self.units.get_mut(uid)
                {
                    u.formation = formation;
                    u.formation_bearing_deg_bits = Some(group_bearing.to_bits());
                    u.formation_leader_reverse_ok = leader.is_none() || leader == Some(uid);
                }
            }
            return;
        }

        // Partition mixed-domain selections cleanly (Surface / Naval / Air) so air wings,
        // fleets, and ground armies each form tight, gap-free formations without leaving holes
        // for units in other movement domains.
        let mut surface_group: Vec<UnitId> = Vec::new();
        let mut naval_group: Vec<UnitId> = Vec::new();
        let mut air_group: Vec<UnitId> = Vec::new();
        for uid in valid {
            let eff_domain = self.units.get(uid).map_or(MoveDomain::Land, |u| {
                if u.is_submerged && u.move_domain == MoveDomain::Air {
                    MoveDomain::Naval
                } else {
                    u.move_domain
                }
            });
            match eff_domain {
                MoveDomain::Air => air_group.push(uid),
                MoveDomain::Naval => naval_group.push(uid),
                MoveDomain::Land | MoveDomain::Hover | MoveDomain::Amphibious => {
                    surface_group.push(uid);
                }
            }
        }

        for mut group in [surface_group, naval_group, air_group] {
            if group.is_empty() {
                continue;
            }
            if formation == rw_types::Formation::TanksFront && group.len() > 1 {
                // Sort deterministically so heavy frontline armor screens midline units,
                // long-range artillery sits behind, and support/builders trail in the rear.
                group.sort_by_key(|&uid| {
                    let Some(u) = self.units.get(uid) else {
                        return (3_u8, 0_i32, uid);
                    };
                    let prof = self.profile_for(u.unit_type);
                    let max_r = self.unit_max_weapon_range(uid);
                    let has_min_range = prof
                        .turrets
                        .iter()
                        .any(|t| self.weapon_profile_for(t.weapon_id).min_range > Fixed::ZERO);
                    let rank = if prof.role == UnitRole::Builder
                        || prof.role == UnitRole::Transport
                        || u.turrets.is_empty()
                    {
                        3_u8
                    } else if has_min_range || max_r >= Fixed::from_int(11) {
                        2_u8
                    } else {
                        u8::from(u.max_hp.saturating_add(u.max_shield) < 500)
                    };
                    let durability_desc = -u.max_hp.saturating_add(u.max_shield);
                    (rank, durability_desc, uid)
                });
            }

            let mut sum_x: i128 = 0;
            let mut sum_y: i128 = 0;
            let mut max_radius = Fixed::ZERO;
            for &uid in &group {
                if let Some(u) = self.units.get(uid) {
                    sum_x += i128::from(u.pos.x.to_raw());
                    sum_y += i128::from(u.pos.y.to_raw());
                    if u.radius > max_radius {
                        max_radius = u.radius;
                    }
                }
            }
            let count_i128 = i128::try_from(group.len()).unwrap_or(1).max(1);
            let centroid = Vec2Fx::new(
                Fixed::from_raw_clamped_i128(sum_x / count_i128),
                Fixed::from_raw_clamped_i128(sum_y / count_i128),
            );
            let heading = (destination - centroid).angle();
            let base_spacing = self.map.tile_size.saturating_mul(Fixed::TWO);
            let radius_spacing = max_radius
                .saturating_mul(Fixed::TWO)
                .saturating_add(self.map.tile_size.saturating_mul(Fixed::HALF));
            let spacing = base_spacing
                .max(radius_spacing)
                .min(self.map.tile_size.saturating_mul(Fixed::from_int(5)));
            let offsets =
                PathingEngine::compute_formation_offsets(group.len(), formation, heading, spacing);

            // The closest member leads each domain group toward its destination.
            let leader = group
                .iter()
                .copied()
                .filter(|_| group.len() > 1)
                .filter_map(|id| self.units.get(id))
                .min_by_key(|u| (u.pos.distance_sq_raw(clamped_dest), u.creation_seq))
                .map(|u| u.id);
            for (idx, uid) in group.into_iter().enumerate() {
                let (domain, over_cliff) =
                    self.units.get(uid).map_or((MoveDomain::Land, false), |u| {
                        let eff_domain = if u.is_submerged && u.move_domain == MoveDomain::Air {
                            MoveDomain::Naval
                        } else {
                            u.move_domain
                        };
                        (eff_domain, self.profile_for(u.unit_type).over_cliff)
                    });
                // Direct ground orders resolve blocked goals against the active
                // cost view, including for commands queued behind other moves.
                let classic = domain == MoveDomain::Land && !attack_move && policy.is_direct();
                let unit_dest =
                    if classic || self.is_pos_passable_ext(clamped_dest, domain, over_cliff) {
                        clamped_dest
                    } else {
                        self.find_nearest_passable_pos_near_ext(
                            clamped_dest,
                            clamped_dest,
                            domain,
                            over_cliff,
                            16,
                        )
                        .unwrap_or(clamped_dest)
                    };
                let raw_offset = offsets.get(idx).copied().unwrap_or(Vec2Fx::ZERO);
                let offset =
                    self.clamp_formation_offset_passable(unit_dest, raw_offset, domain, over_cliff);
                let order = if attack_move {
                    UnitOrder::AttackMove {
                        order_id: Some(order_id),
                        waypoints: crate::unit::WaypointQueue::single(unit_dest),
                        waypoint_idx: 0,
                        formation_offset: offset,
                        leader,
                        policy,
                    }
                } else {
                    UnitOrder::Move {
                        order_id: Some(order_id),
                        waypoints: crate::unit::WaypointQueue::single(unit_dest),
                        waypoint_idx: 0,
                        formation_offset: offset,
                        leader,
                        policy,
                    }
                };
                if self.assign_unit_order_with_near_replace(
                    uid,
                    order,
                    Some(order_id),
                    queued,
                    replace_near_tail,
                ) && let Some(u) = self.units.get_mut(uid)
                {
                    u.formation = formation;
                    u.formation_leader_reverse_ok = leader.is_none() || leader == Some(uid);
                }
            }
        }
    }

    /// Handles carrier-issued pickup (`T14`): assigns `PickupPassenger` only to selected carriers
    /// eligible to embark `passenger_id`.
    pub(crate) fn handle_pickup_passenger(
        &mut self,
        team: TeamId,
        transports: &[UnitId],
        passenger_id: UnitId,
        queued: bool,
    ) {
        if !self
            .units
            .get(passenger_id)
            .is_some_and(|p| p.is_alive_hp() && !p.under_construction && !p.is_embarked())
        {
            return;
        }
        let ordered: Vec<UnitId> = crate::world::selection(transports).collect();
        let any_valid = ordered.iter().any(|&cid| {
            cid != passenger_id
                && self.units.get(cid).is_some_and(|c| c.team == team)
                && self.can_transport_unit(cid, passenger_id, false)
        });
        if !any_valid {
            return;
        }
        for cid in ordered {
            if cid == passenger_id {
                continue;
            }
            let Some((c_team, c_struct, c_embarked)) = self
                .units
                .get(cid)
                .map(|c| (c.team, c.is_structure, c.is_embarked()))
            else {
                continue;
            };
            if c_team != team || c_embarked {
                continue;
            }
            if !self.can_transport_unit(cid, passenger_id, false) {
                if !queued && !c_struct {
                    self.assign_unit_order(cid, UnitOrder::Idle, None, false);
                }
                continue;
            }
            self.assign_unit_order(
                cid,
                UnitOrder::PickupPassenger {
                    passenger: passenger_id,
                },
                None,
                queued,
            );
        }
    }

    /// Handles `LoadTransport`: validates slot capacity upfront (preventing excess units crowding
    /// a full transport), domain, non-nested transport rules, and Shift-queuing.
    pub(crate) fn handle_load_transport(
        &mut self,
        team: TeamId,
        transport_id: UnitId,
        passengers: &[UnitId],
        queued: bool,
    ) {
        let Some(tr) = self.units.get(transport_id) else {
            return;
        };
        if tr.team != team
            || tr.under_construction
            || tr.is_embarked()
            || tr.deploy_transition_ticks != 0
            || tr.unloading_active
            || self.cargo_capacity(tr) == 0
        {
            return;
        }
        let mut reserved = 0;
        for pid in crate::world::selection(passengers) {
            if pid == transport_id {
                continue;
            }
            let Some(p) = self.units.get(pid) else {
                continue;
            };
            if p.team != team
                || p.is_embarked()
                || p.is_structure
                || p.is_deployed
                || p.deploy_transition_ticks > 0
            {
                continue;
            }
            let Some(cost) = self.boarding_cost(transport_id, pid, false, reserved) else {
                if !queued {
                    self.assign_unit_order(pid, UnitOrder::Idle, None, false);
                }
                continue;
            };
            reserved += cost;
            self.assign_unit_order(
                pid,
                UnitOrder::BoardTransport {
                    transport: transport_id,
                },
                None,
                queued,
            );
        }
    }

    fn unload_terrain_permits(&self, tr: &UnitState, exit: crate::work::CargoExit) -> bool {
        if self.profile_for(tr.unit_type).dive_model == crate::specs::DiveModel::Nautilus {
            return exit.enabled != Some(false)
                && self.transport_form(tr) == crate::world::TransportForm::Surface;
        }
        !self.submerged_form(tr)
            && exit.enabled != Some(false)
            && (!exit.forbid_water || !self.is_over_liquid_at(tr.pos))
            && (!exit.require_water || self.is_over_liquid_at(tr.pos))
    }

    /// Start or cancel a carrier action without replacing its navigation queue.
    pub(crate) fn set_unloading(&mut self, id: UnitId, start: bool) {
        let Some(tr) = self.units.get(id) else { return };
        if !start {
            let advance = matches!(tr.order, UnitOrder::UnloadAt { .. });
            if let Some(tr) = self.units.get_mut(id) {
                tr.end_unload();
            }
            if advance {
                self.advance_unit_order_queue(id);
            }
        } else if !tr.unloading_active
            && !tr.is_embarked()
            && tr.is_alive_hp()
            && !tr.under_construction
            && tr.deploy_transition_ticks == 0
            && !tr.passengers.is_empty()
            && self.unload_terrain_permits(tr, self.effective_cargo_exit(tr.unit_type))
            && let Some(tr) = self.units.get_mut(id)
        {
            tr.unloading_active = true;
            tr.unload_cooldown_ticks = 30;
            tr.unload_remaining_bits = 30.0_f32.to_bits();
        }
    }

    /// A reached waypoint and a running in-place action share a single countdown.
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "whole tick countdown is a saturating display projection"
    )]
    fn advance_unload(&mut self, id: UnitId) -> bool {
        let Some(tr) = self.units.get(id) else {
            return false;
        };
        if tr.deploy_transition_ticks != 0 {
            return false;
        }
        if tr.passengers.is_empty() {
            self.set_unloading(id, false);
            return false;
        }
        let exit = self.effective_cargo_exit(tr.unit_type);
        if !self.unload_terrain_permits(tr, exit) {
            if !tr.unloading_active {
                self.set_unloading(id, false);
            }
            return false;
        }
        let can_progress = (exit.allow_moving_unload || tr.vel == Vec2Fx::ZERO)
            && (!exit.require_low_altitude || tr.altitude < Fixed::from_ratio(4, 20));
        self.set_unloading(id, true);
        let Some(tr) = self.units.get_mut(id) else {
            return false;
        };
        if !tr.unloading_active || !can_progress {
            return false;
        }
        let left = f32::from_bits(tr.unload_remaining_bits) - 1.0;
        let ready = left <= 0.0;
        let next = if ready {
            exit.repeat_delay
                .filter(|v| v.is_finite() && *v > 0.0)
                .unwrap_or_else(|| f32::from(exit.interval_ticks.max(1)))
        } else {
            left
        };
        tr.unload_remaining_bits = next.to_bits();
        tr.unload_cooldown_ticks = next.ceil() as u16;
        ready
    }

    /// Handles `UnloadTransport` with optional Shift-queue support.
    pub(crate) fn handle_unload_transport(
        &mut self,
        team: TeamId,
        transport_id: UnitId,
        destination: Vec2Fx,
        queued: bool,
    ) {
        let clamped_dest = self.map.clamp_world_pos(destination);
        let tr_info = self.units.get(transport_id).and_then(|t| {
            // Allow queued unload even if passengers are still boarding before the unload waypoint!
            (t.team == team && (!t.passengers.is_empty() || queued)).then_some((
                t.pos,
                !t.passengers.is_empty(),
                t.move_domain,
                self.profile_for(t.unit_type).over_cliff,
                matches!(t.order, UnitOrder::Idle | UnitOrder::UnloadAt { .. }),
            ))
        });
        if let Some((tr_pos, has_cargo, domain, over_cliff, idle_or_unload)) = tr_info {
            // A0059/A0063/A0067: An untargeted in-place unload while another order (e.g. Move) is
            // active arms the independent unload state without interrupting travel, gated by the
            // carrier's live terrain predicate.
            if !queued
                && has_cargo
                && !idle_or_unload
                && clamped_dest.distance(tr_pos) <= Fixed::from_ratio(1, 2)
            {
                self.set_unloading(transport_id, true);
                return;
            }
            let unload_dest = if domain == MoveDomain::Air
                || self.is_pos_passable_ext(clamped_dest, domain, over_cliff)
            {
                clamped_dest
            } else {
                self.find_nearest_passable_pos_near_ext(
                    clamped_dest,
                    clamped_dest,
                    domain,
                    over_cliff,
                    16,
                )
                .unwrap_or(clamped_dest)
            };
            self.assign_unit_order(
                transport_id,
                UnitOrder::UnloadAt {
                    destination: unload_dest,
                },
                None,
                queued,
            );
        }
    }

    fn embark_passenger(&mut self, passenger_id: UnitId, transport_id: UnitId) {
        if !self.can_transport_unit(transport_id, passenger_id, false) {
            if self.units.get(passenger_id).is_some_and(|p| {
                matches!(
                    p.order,
                    UnitOrder::BoardTransport { transport } if transport == transport_id
                )
            }) {
                self.advance_unit_order_queue(passenger_id);
            }
            return;
        }
        let Some(tr_pos) = self.units.get(transport_id).map(|t| t.pos) else {
            return;
        };
        let completed_board = self.units.get(passenger_id).is_some_and(|p| {
            matches!(
                p.order,
                UnitOrder::BoardTransport { transport } if transport == transport_id
            )
        });
        if let Some(p) = self.units.get_mut(passenger_id) {
            p.transported_by = Some(transport_id);
            p.pos = tr_pos;
            p.prev_pos = tr_pos;
            p.anchor_pos = tr_pos;
            p.vel = Vec2Fx::ZERO;
        }
        // SC-011: Advance only the completed `BoardTransport` waypoint instead of wiping
        // Shift-queued follow-up orders (preserving orders across rides and non-lethal carrier death).
        if completed_board {
            self.advance_unit_order_queue(passenger_id);
        }
        if let Some(tr) = self.units.get_mut(transport_id)
            && !tr.passengers.contains(&passenger_id)
        {
            tr.passengers.push(passenger_id);
        }
        self.sync_cargo_positions(passenger_id, tr_pos, true);
        self.fog.clear_unit_sight_stamp(passenger_id);
        self.fog_dirty = true;
    }

    /// Resolves per-form transport unload rules, falling back cleanly to profile flags for
    /// custom/synthetic transports without an explicit `work.toml` `cargo_exit` block.
    fn effective_cargo_exit(&self, unit_type: rw_types::UnitTypeId) -> crate::work::CargoExit {
        if let Some(exit) = self.work_rules(unit_type).cargo_exit {
            return exit;
        }
        let prof = self.profile_for(unit_type);
        let domain = self
            .registry
            .unit(unit_type)
            .map_or(MoveDomain::Land, |u| u.move_domain);
        crate::work::CargoExit {
            require_water: prof.transport_requires_water,
            forbid_water: prof.transport_forbids_water_unload
                || (!prof.transport_requires_water && domain != MoveDomain::Naval),
            require_low_altitude: domain == MoveDomain::Air && prof.starts_landed_over_land,
            ..crate::work::CargoExit::default()
        }
    }

    /// Returns `true` when `world_pos` is inside map bounds, terrain-passable for `domain`
    /// (`over_cliff`), and (for non-structure carriers) not blocked by any live building footprint (`T22`, `SC-007`, `SC-031`).
    fn is_unload_pos_passable(
        &self,
        world_pos: Vec2Fx,
        domain: MoveDomain,
        over_cliff: bool,
        carrier_is_structure: bool,
    ) -> bool {
        let tile = self.map.world_to_tile(world_pos);
        if self.map.tile_at(tile).is_none() {
            return false;
        }
        if carrier_is_structure {
            self.pathing
                .is_terrain_passable_ext(tile, domain, over_cliff)
        } else {
            self.pathing.is_tile_passable_ext(tile, domain, over_cliff)
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "staggered transport disembark with per-form geometry and exact 5-offset retry"
    )]
    fn disembark_all(&mut self, transport_id: UnitId) {
        let Some((tr_type, passengers, tr_pos, tr_signed_deg, tr_is_struct)) =
            self.units.get(transport_id).map(|t| {
                (
                    t.unit_type,
                    t.passengers.clone(),
                    t.pos,
                    t.signed_heading_deg(),
                    t.is_structure,
                )
            })
        else {
            return;
        };
        let exit = self.effective_cargo_exit(tr_type);
        if passengers.is_empty() {
            let mut should_advance = false;
            if let Some(tr) = self.units.get_mut(transport_id) {
                tr.end_unload();
                should_advance = matches!(tr.order, UnitOrder::UnloadAt { .. });
            }
            if should_advance {
                self.advance_unit_order_queue(transport_id);
            }
            return;
        }
        let even_count = passengers.len().is_multiple_of(2);
        let p_sign = if even_count { -1.0_f32 } else { 1.0_f32 };
        let mut remaining = passengers;
        let Some(pid) = remaining.pop() else {
            return;
        };
        let Some((domain, over_cliff)) = self
            .units
            .get(pid)
            .map(|p| (p.move_domain, self.profile_for(p.unit_type).over_cliff))
        else {
            let mut should_advance = false;
            if let Some(tr) = self.units.get_mut(transport_id) {
                tr.passengers = remaining;
                if tr.passengers.is_empty() {
                    tr.end_unload();
                    should_advance = matches!(tr.order, UnitOrder::UnloadAt { .. });
                }
            }
            if should_advance {
                self.advance_unit_order_queue(transport_id);
            }
            return;
        };

        let cx = crate::pixel::pixels(tr_pos.x);
        let cy = crate::pixel::pixels(tr_pos.y);
        // SC-028: Derive carrier heading from exact `signed_heading_deg()` instead of quantized [0,360).
        let heading_deg = tr_signed_deg;
        let (base_x, base_y) = if exit.dropship_x_both {
            let [ch, sh] = crate::pixel::direction_deg(heading_deg);
            let [c90, s90] = crate::pixel::direction_deg(heading_deg + 90.0_f32);
            let side = p_sign * exit.alternating_side;
            (
                cx + ch * (-exit.forward) + c90 * side + s90 * side,
                cy + sh * (-exit.forward),
            )
        } else {
            let dir = heading_deg + exit.facing_delta;
            let [cf, sf] = crate::pixel::direction_deg(dir);
            let [c90, s90] = crate::pixel::direction_deg(heading_deg + 90.0_f32);
            let side = p_sign * exit.alternating_side;
            (
                cx + cf * exit.forward - sf * exit.right + c90 * side,
                cy + sf * exit.forward + cf * exit.right + s90 * side,
            )
        };

        let tr_altitude = self
            .units
            .get(transport_id)
            .map_or(Fixed::ZERO, |t| t.altitude);
        let chosen: Option<(f32, f32, Vec2Fx)> = if tr_is_struct {
            // Structure carriers bypass the 5-offset rejection, clamped to map bounds.
            let base_pos = self.map.clamp_world_pos(Vec2Fx::new(
                crate::pixel::tiles(base_x),
                crate::pixel::tiles(base_y),
            ));
            Some((
                crate::pixel::pixels(base_pos.x),
                crate::pixel::pixels(base_pos.y),
                base_pos,
            ))
        } else {
            let offsets = [
                (0.0_f32, 0.0_f32),
                (10.0, 0.0),
                (-10.0, 0.0),
                (-20.0, 10.0),
                (-20.0, -10.0),
            ];
            let mut found = None;
            for (ox, oy) in offsets {
                let cand_x = base_x + ox;
                let cand_y = base_y + oy;
                let cand_pos =
                    Vec2Fx::new(crate::pixel::tiles(cand_x), crate::pixel::tiles(cand_y));
                if self.is_unload_pos_passable(cand_pos, domain, over_cliff, tr_is_struct) {
                    found = Some((cand_x, cand_y, cand_pos));
                    break;
                }
            }
            found
        };

        let Some((drop_x, drop_y, drop_pos)) = chosen else {
            // T22: All 5 candidate offsets failed; restore the exact popped passenger,
            // keep unloading active with the refreshed cooldown, and do not advance queue.
            remaining.push(pid);
            if let Some(tr) = self.units.get_mut(transport_id) {
                tr.passengers = remaining;
                tr.unloading_active = true;
            }
            return;
        };

        let passenger_facing_deg = heading_deg + exit.facing_delta;
        let exit_dest = if exit.move_distance == 0.0_f32 {
            None
        } else if exit.move_from_carrier {
            let [ch, sh] = crate::pixel::direction_deg(heading_deg);
            Some(self.map.clamp_world_pos(Vec2Fx::new(
                crate::pixel::tiles(cx + ch * (-exit.move_distance)),
                crate::pixel::tiles(cy + sh * (-exit.move_distance)),
            )))
        } else {
            let move_deg = passenger_facing_deg + p_sign * exit.fan_angle;
            let [cm, sm] = crate::pixel::direction_deg(move_deg);
            Some(self.map.clamp_world_pos(Vec2Fx::new(
                crate::pixel::tiles(drop_x + cm * exit.move_distance),
                crate::pixel::tiles(drop_y + sm * exit.move_distance),
            )))
        };

        let mut preserved_existing_order = false;
        if let Some(p) = self.units.get_mut(pid) {
            // The exit impulse is a one-shot displacement in world coordinates.
            if !exit.additive_exit {
                p.vel = Vec2Fx::ZERO;
                p.motion.vel_px_bits = [0; 2];
                p.motion.throttle = 0;
                p.motion.travel = [0; 2];
                p.pending_sep_disp = Vec2Fx::ZERO;
            }
            p.pending_sep_disp.x += pixel::tiles(0.1);
            p.transported_by = None;
            p.pos = drop_pos;
            p.prev_pos = drop_pos;
            // Sync disembarked passenger altitude from carrier unconditionally, including
            // when carrier altitude is 0 so airborne passengers start at carrier height.
            if p.altitude != tr_altitude {
                p.exact_height_px_bits = None;
            }
            p.altitude = tr_altitude;
            if let Some(vf) = p.vertical_flight.as_mut() {
                vf.height_px = tr_altitude * Fixed::from_int(20);
                vf.height_bits = crate::pixel::pixels(tr_altitude).to_bits();
            }
            p.set_signed_heading_deg(passenger_facing_deg);
            let norm_facing_deg = p.signed_heading_deg();
            let passenger_heading = p.heading;
            p.anchor_pos = exit_dest.unwrap_or(drop_pos);
            if exit.reset_turrets {
                for turret in &mut p.turrets {
                    turret.local_angle = AngleFx::ZERO;
                    turret.world_angle = passenger_heading;
                    turret.world_angle_f32_bits = norm_facing_deg.to_bits();
                    turret.has_precise_angle = true;
                }
            }
            if exit.keep_waypoints
                && (!matches!(p.order, UnitOrder::Idle) || !p.order_queue.is_empty())
            {
                // P2CM-042: Drain stale classic-path prefixes when preserving waypoints (`y3.aH()`).
                if let UnitOrder::Move {
                    waypoints,
                    waypoint_idx,
                    ..
                }
                | UnitOrder::AttackMove {
                    waypoints,
                    waypoint_idx,
                    ..
                } = &mut p.order
                    && *waypoint_idx > 0
                    && *waypoint_idx < waypoints.len()
                {
                    waypoints.drain(0..*waypoint_idx);
                    *waypoint_idx = 0;
                }
                p.leg_ticks = 0;
                preserved_existing_order = true;
            } else {
                p.clear_orders();
            }
        }
        if preserved_existing_order {
            self.clear_attack_path(pid);
        }
        if let Some(entry) = self
            .recent_transport_exits
            .iter_mut()
            .find(|(p, _, _)| *p == pid)
        {
            entry.1 = transport_id;
            entry.2 = 45;
        } else {
            self.recent_transport_exits.push((pid, transport_id, 45));
        }
        if !preserved_existing_order && let Some(exit_pos) = exit_dest {
            self.assign_unit_order(
                pid,
                UnitOrder::Move {
                    order_id: None,
                    waypoints: crate::unit::WaypointQueue::single(exit_pos),
                    waypoint_idx: 0,
                    formation_offset: Vec2Fx::ZERO,
                    policy: RoutePolicy::Direct,
                    leader: None,
                },
                None,
                false,
            );
        }

        let finished = remaining.is_empty();
        let mut should_advance = false;
        if let Some(tr) = self.units.get_mut(transport_id) {
            tr.passengers = remaining;
            if finished {
                tr.end_unload();
                should_advance = matches!(tr.order, UnitOrder::UnloadAt { .. });
            }
        }
        if should_advance {
            self.advance_unit_order_queue(transport_id);
        }
        self.sync_cargo_positions(pid, drop_pos, true);
        self.fog.clear_unit_sight_stamp(pid);
        self.fog_dirty = true;
    }

    pub(crate) fn find_nearest_passable_tile_within_ext(
        &self,
        center_tile: TilePos,
        domain: MoveDomain,
        over_cliff: bool,
        max_radius: i32,
    ) -> Option<TilePos> {
        if self
            .pathing
            .is_tile_passable_ext(center_tile, domain, over_cliff)
        {
            return Some(center_tile);
        }
        for r in 1..=max_radius {
            let mut best: Option<(TilePos, i32)> = None;
            for dy in -r..=r {
                for dx in -r..=r {
                    if dx.abs() != r && dy.abs() != r {
                        continue;
                    }
                    let tile = TilePos::new(center_tile.x + dx, center_tile.y + dy);
                    if self.pathing.is_tile_passable_ext(tile, domain, over_cliff) {
                        let d2 = dx * dx + dy * dy;
                        if best.is_none_or(|(_, bd2)| d2 < bd2) {
                            best = Some((tile, d2));
                        }
                    }
                }
            }
            if let Some((tile, _)) = best {
                return Some(tile);
            }
        }
        None
    }

    #[inline]
    pub(crate) fn is_pos_passable(&self, pos: Vec2Fx, domain: MoveDomain) -> bool {
        self.is_pos_passable_ext(pos, domain, false)
    }

    #[inline]
    pub(crate) fn is_pos_passable_ext(
        &self,
        pos: Vec2Fx,
        domain: MoveDomain,
        over_cliff: bool,
    ) -> bool {
        if domain == MoveDomain::Air
            || self
                .pathing
                .is_domain_uniformly_passable(domain, over_cliff)
        {
            return true;
        }
        let tile = self.map.clamp_tile(self.map.world_to_tile(pos));
        self.pathing.is_tile_passable_ext(tile, domain, over_cliff)
    }

    pub(crate) fn is_straight_segment_passable_ext(
        &self,
        from: Vec2Fx,
        to: Vec2Fx,
        domain: MoveDomain,
        over_cliff: bool,
    ) -> bool {
        if domain == MoveDomain::Air
            || self
                .pathing
                .is_domain_uniformly_passable(domain, over_cliff)
        {
            return true;
        }
        let from_tile = self.map.clamp_tile(self.map.world_to_tile(from));
        let to_tile = self.map.clamp_tile(self.map.world_to_tile(to));
        self.is_grid_line_passable_ext(from_tile, to_tile, domain, over_cliff)
    }

    fn clamp_formation_offset_passable(
        &self,
        base_dest: Vec2Fx,
        raw_offset: Vec2Fx,
        domain: MoveDomain,
        over_cliff: bool,
    ) -> Vec2Fx {
        if raw_offset == Vec2Fx::ZERO || domain == MoveDomain::Air {
            return raw_offset;
        }
        let candidate = self.map.clamp_world_pos(base_dest + raw_offset);
        if self.is_pos_passable_ext(candidate, domain, over_cliff) {
            return candidate - base_dest;
        }
        let half_cand = self
            .map
            .clamp_world_pos(base_dest + raw_offset.scale(Fixed::HALF));
        if self.is_pos_passable_ext(half_cand, domain, over_cliff) {
            return half_cand - base_dest;
        }
        if let Some(snapped) =
            self.find_nearest_passable_pos_near_ext(candidate, base_dest, domain, over_cliff, 3)
        {
            return snapped - base_dest;
        }
        Vec2Fx::ZERO
    }

    pub(crate) fn find_nearest_passable_pos_near(
        &self,
        preferred: Vec2Fx,
        fallback_origin: Vec2Fx,
        domain: MoveDomain,
        max_radius: i32,
    ) -> Option<Vec2Fx> {
        self.find_nearest_passable_pos_near_ext(
            preferred,
            fallback_origin,
            domain,
            false,
            max_radius,
        )
    }

    pub(crate) fn find_nearest_passable_pos_near_ext(
        &self,
        preferred: Vec2Fx,
        fallback_origin: Vec2Fx,
        domain: MoveDomain,
        over_cliff: bool,
        max_radius: i32,
    ) -> Option<Vec2Fx> {
        let clamped_pref = self.map.clamp_world_pos(preferred);
        if self.is_pos_passable_ext(clamped_pref, domain, over_cliff) {
            return Some(clamped_pref);
        }
        let clamped_orig = self.map.clamp_world_pos(fallback_origin);
        let orig_tile = self.map.clamp_tile(self.map.world_to_tile(clamped_orig));
        let pref_tile = self.map.clamp_tile(self.map.world_to_tile(clamped_pref));

        for r in 0..=max_radius {
            let mut best: Option<(TilePos, i64)> = None;
            for dy in -r..=r {
                for dx in -r..=r {
                    if r > 0 && dx.abs() != r && dy.abs() != r {
                        continue;
                    }
                    let tile = TilePos::new(orig_tile.x + dx, orig_tile.y + dy);
                    if self.pathing.is_tile_passable_ext(tile, domain, over_cliff) {
                        let px = i64::from(tile.x - pref_tile.x);
                        let py = i64::from(tile.y - pref_tile.y);
                        let d2 = px * px + py * py;
                        if best.is_none_or(|(_, bd2)| d2 < bd2) {
                            best = Some((tile, d2));
                        }
                    }
                }
            }
            if let Some((tile, _)) = best {
                return Some(self.map.tile_to_world_center(tile));
            }
        }
        None
    }

    /// Check the entire lane outside the producer, including the first
    /// tile. The launch offset itself can extend beyond that tile.
    pub(crate) fn factory_lane_open(
        &self,
        fp: crate::StructureFootprint,
        end: TilePos,
        domain: MoveDomain,
        over_cliff: bool,
    ) -> bool {
        let first = TilePos::new(
            end.x.clamp(fp.min.x - 1, fp.max.x + 1),
            end.y.clamp(fp.min.y - 1, fp.max.y + 1),
        );
        fp.adjacent(first)
            && self.pathing.is_tile_passable_ext(first, domain, over_cliff)
            && self.is_grid_line_passable_ext(first, end, domain, over_cliff)
    }

    /// Look for an exit connected to the actual producer. Mobile producers
    /// drop units nearby, while buildings release them through a footprint face.
    #[expect(
        clippy::too_many_lines,
        reason = "bounded passable-tile BFS prevents boxed-in factories from teleporting units through walls"
    )]
    pub(crate) fn find_passable_pos_where(
        &self,
        preferred: Vec2Fx,
        producer: &UnitState,
        domain: MoveDomain,
        over_cliff: bool,
        product_radius: Fixed,
        clear: impl Fn(Vec2Fx) -> bool,
    ) -> Option<Vec2Fx> {
        const MOBILE_SEARCH_RADIUS: i32 = 4;
        let clamped_pref = self.map.clamp_world_pos(preferred);
        let orig_tile = self.map.clamp_tile(self.map.world_to_tile(producer.pos));
        let pref_tile = self.map.clamp_tile(self.map.world_to_tile(clamped_pref));
        let producer_fp = (domain != MoveDomain::Air && self.occupies_grid(producer))
            .then(|| self.occupied_cells(producer));
        let pref_reachable_from_producer =
            producer_fp.is_none_or(|fp| self.factory_lane_open(fp, pref_tile, domain, over_cliff));
        if pref_reachable_from_producer
            && self.is_pos_passable_ext(clamped_pref, domain, over_cliff)
            && clear(clamped_pref)
        {
            return Some(clamped_pref);
        }

        if domain == MoveDomain::Air {
            for r in 0..=MOBILE_SEARCH_RADIUS {
                let mut best: Option<(TilePos, i64)> = None;
                for dy in -r..=r {
                    for dx in -r..=r {
                        if r > 0 && dx.abs() != r && dy.abs() != r {
                            continue;
                        }
                        let tile = TilePos::new(orig_tile.x + dx, orig_tile.y + dy);
                        if self.pathing.is_tile_passable_ext(tile, domain, over_cliff)
                            && clear(self.map.tile_to_world_center(tile))
                        {
                            let px = i64::from(tile.x - pref_tile.x);
                            let py = i64::from(tile.y - pref_tile.y);
                            let d2 = px * px + py * py;
                            if best.is_none_or(|(_, bd2)| d2 < bd2) {
                                best = Some((tile, d2));
                            }
                        }
                    }
                }
                if let Some((tile, _)) = best {
                    return Some(self.map.tile_to_world_center(tile));
                }
            }
            return None;
        }

        // Non-air spawn clearance: seed a bounded BFS from the immediate passable perimeter of
        // the producer's own occupied footprint (or `orig_tile` for mobile producers), expanding
        // strictly through passable non-building-blocked tiles so walled-in factories pause
        // production instead of teleporting units over solid walls.
        let bounds = if let Some(fp) = producer_fp {
            fp.exit_bounds(pref_tile, product_radius, self.map.tile_size)
        } else {
            let r = MOBILE_SEARCH_RADIUS;
            crate::StructureFootprint {
                min: TilePos::new(orig_tile.x - r, orig_tile.y - r),
                max: TilePos::new(orig_tile.x + r, orig_tile.y + r),
            }
        };
        let min = self.map.clamp_tile(bounds.min);
        let max = self.map.clamp_tile(bounds.max);
        let width = usize::try_from(max.x - min.x + 1).ok()?;
        let height = usize::try_from(max.y - min.y + 1).ok()?;
        let mut visited = vec![false; width.checked_mul(height)?];
        let mut queue = VecDeque::new();
        let to_local = |t: TilePos| -> Option<usize> {
            let x = usize::try_from(t.x - min.x).ok()?;
            let y = usize::try_from(t.y - min.y).ok()?;
            (x < width && y < height).then(|| y * width + x)
        };

        if let Some(fp) = producer_fp {
            // Seed every passable tile adjacent to the producer's occupied rectangle.
            for y in (fp.min.y - 1)..=(fp.max.y + 1) {
                for x in (fp.min.x - 1)..=(fp.max.x + 1) {
                    let cand = TilePos::new(x, y);
                    if !fp.adjacent(cand) {
                        continue;
                    }
                    if let Some(li) = to_local(cand)
                        && !visited[li]
                        && self.pathing.is_tile_passable_ext(cand, domain, over_cliff)
                    {
                        visited[li] = true;
                        queue.push_back((cand, 0));
                    }
                }
            }
        } else if let Some(li) = to_local(orig_tile)
            && self
                .pathing
                .is_tile_passable_ext(orig_tile, domain, over_cliff)
        {
            visited[li] = true;
            queue.push_back((orig_tile, 0));
        }

        let mut best: Option<(TilePos, i32, i64)> = None;
        // Rank by travel from an open face, not distance through the
        // producer. An off-center origin can be closer to a closed wall.
        while let Some((cur, steps)) = queue.pop_front() {
            let ring = if producer_fp.is_some() {
                steps
            } else {
                (cur.x - orig_tile.x).abs().max((cur.y - orig_tile.y).abs())
            };
            if let Some((_, best_ring, _)) = best
                && ring > best_ring
            {
                continue;
            }
            if clear(self.map.tile_to_world_center(cur)) {
                let px = i64::from(cur.x - pref_tile.x);
                let py = i64::from(cur.y - pref_tile.y);
                let d2 = px * px + py * py;
                if best.is_none_or(|(_, br, bd2)| ring < br || (ring == br && d2 < bd2)) {
                    best = Some((cur, ring, d2));
                }
                continue;
            }
            for &(dx, dy, is_diag) in &crate::pathing::NEIGHBORS_8 {
                let next = TilePos::new(cur.x + dx, cur.y + dy);
                let Some(li) = to_local(next) else {
                    continue;
                };
                if visited[li] || !self.pathing.is_tile_passable_ext(next, domain, over_cliff) {
                    continue;
                }
                if is_diag {
                    let c1 = TilePos::new(cur.x + dx, cur.y);
                    let c2 = TilePos::new(cur.x, cur.y + dy);
                    if !self.pathing.is_tile_passable_ext(c1, domain, over_cliff)
                        || !self.pathing.is_tile_passable_ext(c2, domain, over_cliff)
                    {
                        continue;
                    }
                }
                visited[li] = true;
                queue.push_back((next, steps + 1));
            }
        }

        best.map(|(tile, _, _)| self.map.tile_to_world_center(tile))
    }
}

/// Keep the original lane on straight routes between tile boundaries.
/// Snapping to the center here would add a turn before the first hop.
fn classic_hops(
    route: &ClassicPathResult,
    pos: Vec2Fx,
    endpoint: Vec2Fx,
    tile_size: Fixed,
) -> impl Iterator<Item = Vec2Fx> {
    let start = TilePos::from_world(pos, tile_size);
    let horizontal = pos.y == endpoint.y && route.waypoints.iter().all(|p| p.y == start.y);
    let vertical = pos.x == endpoint.x && route.waypoints.iter().all(|p| p.x == start.x);
    route
        .world_waypoints(tile_size, endpoint)
        .map(move |mut wp| {
            if horizontal {
                wp.y = pos.y;
            }
            if vertical {
                wp.x = pos.x;
            }
            wp
        })
}

/// Install steering points ahead of the requested destination without
/// changing its position in the order queue.
fn insert_hops(u: &mut UnitState, detour: Vec<Vec2Fx>) {
    if let UnitOrder::Move {
        waypoints,
        waypoint_idx,
        ..
    } = &mut u.order
    {
        let count = detour.len().min(MAX_WAYPOINTS - 1);
        waypoints.splice(..0, detour.into_iter().take(count));
        *waypoint_idx = count;
        u.leg_ticks = 0;
    }
}

fn parked_cost(center: Vec2Fx, parked: &[(Vec2Fx, Fixed)]) -> i8 {
    let mut cost = 0_i8;
    for &(pos, radius) in parked {
        if vec_distance_lt(center, pos, radius + Fixed::from_ratio(1, 4)) {
            cost = cost.saturating_add(6);
        } else if vec_distance_lt(center, pos, radius + Fixed::HALF) {
            cost = cost.saturating_add(1);
        }
    }
    cost
}

fn exit_duration(speed: Fixed, extra: u8) -> u16 {
    30 + 30 * u16::from(speed < Fixed::from_ratio(9, 4))
        + 20 * u16::from(speed < Fixed::from_ratio(33, 20))
        + u16::from(extra)
}

const fn arrival_radius(near_ticks: u16) -> u16 {
    match near_ticks {
        0..=240 => 7,
        241..=340 => 16,
        _ => 36,
    }
}

/// Post-leader follower arrival widening bands (`SC-010`: `50/70/140/260 px` after `120/180/360/600` ticks).
const fn follower_arrival_radius(near_ticks: u16) -> u16 {
    match near_ticks {
        0..=120 => 16,
        121..=180 => 50,
        181..=360 => 70,
        361..=600 => 140,
        _ => 260,
    }
}

/// Only time spent near the active order destination counts, including time blocked
/// by another hull. Intermediate path nodes never restart this timer (`P2CM-012`).
fn age_approach(u: &mut UnitState, map: &crate::MapData) -> (bool, bool) {
    let (UnitOrder::Move {
        waypoints,
        waypoint_idx,
        formation_offset,
        policy,
        ..
    }
    | UnitOrder::AttackMove {
        waypoints,
        waypoint_idx,
        formation_offset,
        policy,
        ..
    }) = &u.order
    else {
        return (false, false);
    };
    let Some(&active) = waypoints.get(*waypoint_idx) else {
        return (false, false);
    };
    let is_last = *waypoint_idx + 1 == waypoints.len();
    let raw = if is_last {
        active + *formation_offset
    } else {
        active
    };
    let target = map.clamp_world_pos(raw);
    if *policy == RoutePolicy::HoldSafe || !within_goal(u.pos, u.motion.drive_pos, target, 41) {
        return (false, false);
    }
    u.near_goal_ticks = u.near_goal_ticks.saturating_add(1);
    (
        true,
        within_goal(
            u.pos,
            u.motion.drive_pos,
            target,
            arrival_radius(u.near_goal_ticks),
        ),
    )
}

/// Round signed components to nearest, including negative travel and impulses.
fn rounded_ratio(numerator: i64, denominator: i64) -> i64 {
    (numerator + numerator.signum() * (denominator / 2)) / denominator
}

/// Signed hull speed and acceleration are in twentieths of a degree per tick.
fn turn_hull(u: &UnitState, angle: AngleFx, acceleration: i8) -> (AngleFx, i8) {
    let error = u.heading.shortest_delta(angle);
    let cap =
        i8::try_from((u32::from(u.turn_rate_per_tick) * 7200 + 32768) / 65536).unwrap_or(i8::MAX);
    let direction = i8::try_from(error.signum()).unwrap_or_default();
    let braking = i32::from(error).abs() * 360 * i32::from(acceleration)
        < i32::from(u.bank_angle_q8).abs() * 65536;
    let yaw = step_i8_toward(
        u.bank_angle_q8,
        direction * if braking { acceleration } else { cap },
        acceleration,
    );
    // On a sustained turn, advance the accumulated angle in twentieths of a
    // degree. Rounding each individual step loses part of the yaw rate.
    let raw = i32::from(u.heading.to_raw().cast_signed());
    let base = (raw * 7200 + raw.signum() * 32768) / 65536;
    let binary = |units: i32| units * 65536 / 7200;
    let step = if binary(base) == raw {
        binary(base + i32::from(yaw)) - raw
    } else {
        binary(i32::from(yaw))
    };
    if step.abs() >= i32::from(error).abs() {
        return (angle, 0);
    }
    let heading = AngleFx::from_raw(
        u.heading
            .to_raw()
            .wrapping_add_signed(i16::try_from(step).unwrap_or_default()),
    );
    (heading, yaw)
}

/// Bearings index 8192 sectors, truncating signed angles toward zero.
/// Travel follows the center of the sector, even on a cardinal heading.
fn travel_direction(heading: AngleFx) -> Vec2Fx {
    let sector = i32::from(heading.to_raw().cast_signed()) / 8;
    let sample = |angle: i32| {
        let angle = usize::try_from(angle.rem_euclid(8192)).unwrap_or_default();
        let start = rw_types::SIN_LUT[angle / 8];
        let end = rw_types::SIN_LUT[(angle / 8 + 1) % 1024];
        let offset = i32::try_from(angle % 8).unwrap_or_default() * 2 + 1;
        Fixed::from_raw(start + (((end - start) * offset + 8) >> 4))
    };
    Vec2Fx::new(sample(sector + 2048), sample(sector))
}

fn patrol_target(origin: Vec2Fx, pos: Vec2Fx, end: Vec2Fx) -> Vec2Fx {
    let delta = end - origin;
    let direction = travel_direction(hull_bearing(delta));
    let (first, count) = steering_range(delta);
    let progress = dot_fx(pos - origin, direction) + Fixed::from_ratio(4, 5);
    let next = (progress.to_raw() / Fixed::SCALE + 1).max(first);
    if next <= count {
        origin + direction.scale(Fixed::from_raw(next * Fixed::SCALE))
    } else {
        end
    }
}

/// Leave the last tile for the exact destination. Long routes skip the first hop.
fn steering_range(delta: Vec2Fx) -> (i32, i32) {
    let count = vec_length(delta).to_raw() / Fixed::SCALE - 1;
    (if count >= 4 { 2 } else { 1 }, count)
}

/// Maximum bearing error before turning in place, measured before this tick's turn.
fn turn_limit(distance: Fixed) -> u16 {
    let degrees = if distance > Fixed::from_int(3) {
        89
    } else if distance > Fixed::from_ratio(19, 20) {
        46
    } else {
        20
    };
    AngleFx::from_degrees_int(degrees).to_raw()
}

/// Treaded launches accelerate the hull by a quarter degree per update.
/// Store signed yaw velocity in twentieths of a degree in the turn state.
fn exit_velocity(
    u: &UnitState,
    nav: Option<NavGoal>,
    desired: Vec2Fx,
    accel: Fixed,
    brake: Fixed,
) -> (Vec2Fx, AngleFx, i8) {
    let mut heading = u.heading;
    let mut yaw = 0;
    let mut speed = Fixed::ZERO;
    if let Some(goal) = nav {
        let delta = goal.precise_target - u.pos;
        let angle = hull_bearing(delta);
        let error = heading.shortest_delta(angle);
        (heading, yaw) = turn_hull(u, angle, 5);
        if error.unsigned_abs() <= turn_limit(vec_length(delta)) {
            speed = vec_length(desired);
        }
    }
    let current = vec_length(u.vel);
    speed = step_fixed_toward(current, speed, if speed > current { accel } else { brake });
    (
        scaled_direction(travel_direction(heading), speed, 1),
        heading,
        yaw,
    )
}

pub(crate) fn can_be_pushed(u: &UnitState) -> bool {
    !u.is_structure
        && !u.is_embarked()
        && !u.under_construction
        && !u.action_move_locked
        && u.move_speed > Fixed::ZERO
        && u.blink_cast_ticks == 0
        && u.transform_ticks == 0
}

/// Replays the canonical coarse-grid `(air_first, coarse_cell, Reverse(dense_idx))`
/// 10-slot cutoff selection when more than 10 overlapping contacts hit a single unit.
#[cold]
#[inline(never)]
fn resolve_sep_overflow(
    sep_overflow: &mut [(u64, u32, bool)],
    scratch: &[ContactScratch],
    spatial: &crate::spatial::SpatialGrid,
    top10: &mut [(u64, u32, bool); 10],
) -> usize {
    sep_overflow.sort_unstable_by_key(|&(_, didx, from_air)| {
        let coarse_cell = scratch
            .get(didx as usize)
            .map_or(usize::MAX, |s| spatial.cell_index_for(s.pos));
        (!from_air, coarse_cell, core::cmp::Reverse(didx))
    });
    let mut top10_len = 0_usize;
    let mut top10_max_idx = 0_usize;
    let mut top10_max_key = 0_u64;
    for &(key, other_dense_idx, from_air_index) in sep_overflow.iter() {
        if top10_len < 10 {
            top10[top10_len] = (key, other_dense_idx, from_air_index);
            if key > top10_max_key {
                top10_max_key = key;
                top10_max_idx = top10_len;
            }
            top10_len += 1;
        } else if key < top10_max_key {
            top10[top10_max_idx] = (key, other_dense_idx, from_air_index);
            top10_max_key = 0;
            top10_max_idx = 0;
            for (slot_i, &(k, _, _)) in top10.iter().enumerate() {
                if k > top10_max_key {
                    top10_max_key = k;
                    top10_max_idx = slot_i;
                }
            }
        }
    }
    top10_len
}

/// Cold contact snapshot touched only for actual overlapping separation pairs.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ContactScratch {
    id: UnitId,
    pos: Vec2Fx,
    pending: Vec2Fx,
    creation_seq: u64,
    leader: UnitId,
    order_group_id: u64,
    radius: Fixed,
    mass: f32,
    sep_cell_u16: u16,
    sep_slot: u16,
    leg_ticks: u16,
    team: TeamId,
    softness: u8,
    flags: u8,
    order_flags: u8,
}

impl ContactScratch {
    #[inline]
    const fn is_idle_completed(self) -> bool {
        (self.order_flags & 1) != 0
    }
    #[inline]
    const fn is_group_mover(self) -> bool {
        (self.order_flags & (1 << 1)) != 0
    }
    #[inline]
    const fn can_be_pushed(self) -> bool {
        (self.flags & 1) != 0
    }
    #[inline]
    const fn landed(self) -> bool {
        (self.flags & (1 << 1)) != 0
    }
    #[inline]
    const fn air_layer(self) -> bool {
        (self.flags & (1 << 2)) != 0
    }
    #[inline]
    const fn is_submerged(self) -> bool {
        (self.flags & (1 << 3)) != 0
    }
    #[inline]
    const fn regrouping(self) -> bool {
        (self.flags & (1 << 4)) != 0
    }
    #[inline]
    const fn leader(self) -> Option<UnitId> {
        if (self.flags & (1 << 5)) != 0 {
            Some(self.leader)
        } else {
            None
        }
    }
    #[inline]
    const fn has_boarding(self) -> bool {
        (self.flags & (1 << 6)) != 0
    }
    #[inline]
    const fn is_touched(self) -> bool {
        (self.flags & (1 << 7)) != 0
    }
    #[inline]
    const fn mark_touched(&mut self) {
        self.flags |= 1 << 7;
    }
}

#[derive(Clone, Copy)]
struct ContactBody {
    id: UnitId,
    leader: Option<UnitId>,
    regrouping: bool,
    leg_ticks: u16,
    mass: f32,
}

impl ContactBody {
    /// Fraction delivered to the other body. Formation followers yield to
    /// their leader first, then to other leaders and units still in position.
    #[inline]
    fn share(self, other: Self, allied: bool) -> f32 {
        let (mut a, mut b) = (self.mass, other.mass);
        if allied {
            let factor = if self.leg_ticks.max(other.leg_ticks) > 200 {
                5.0
            } else {
                1.7
            };
            let follows = self.leader == Some(other.id);
            let leads = other.leader == Some(self.id);
            if follows || leads {
                if follows {
                    b *= factor;
                }
                if leads {
                    a *= factor;
                }
            } else if self.leader == Some(self.id) && other.leader.is_some_and(|l| l != other.id) {
                a *= factor;
            } else if other.leader == Some(other.id) && self.leader.is_some_and(|l| l != self.id) {
                b *= factor;
            } else if self.regrouping != other.regrouping {
                if self.regrouping {
                    b *= factor;
                } else {
                    a *= factor;
                }
            }
        }
        a / (a + b)
    }
}

struct ContactPush {
    axis: [f32; 2],
    distance: f32,
}

impl ContactPush {
    #[inline]
    fn scaled(&self, fraction: f32) -> Vec2Fx {
        let d = self.distance * fraction;
        Vec2Fx::new(
            pixel::tiles(self.axis[0] * d),
            pixel::tiles(self.axis[1] * d),
        )
    }
}

/// Resolve along the owner's bearing to its neighbor, including the first
/// angular sector for coincident centers. Apply pair softness (`M19`) and each taper in pixel space.
#[inline]
fn contact_push(delta: Vec2Fx, reach: Fixed, softness: u8) -> Option<ContactPush> {
    let limit = u64::from(reach.to_raw().unsigned_abs());
    if vec_length_sq_u64(delta) >= limit * limit {
        return None;
    }
    let dx = pixel::pixels(-delta.x);
    let dy = pixel::pixels(-delta.y);
    let mut depth = pixel::pixels(reach) - (dx * dx + dy * dy).sqrt() + 0.001;
    if depth <= 0.0 {
        return None;
    }
    if softness != 0 {
        depth = depth.min(depth / f32::from(softness));
    }
    let mut push = depth * 0.95;
    if push > 1.0 {
        push *= 0.7;
    }
    for threshold in [3.0, 6.0, 10.0] {
        if push > threshold {
            push = threshold + (push - threshold) * 0.7;
        }
    }
    Some(ContactPush {
        axis: pixel::direction(pixel::bearing(dx, dy)),
        distance: -push,
    })
}

fn scaled_direction(direction: Vec2Fx, speed: Fixed, divisor: i64) -> Vec2Fx {
    let component = |v: Fixed| {
        let product = i64::from(v.to_raw()) * i64::from(speed.to_raw());
        let scale = i64::from(Fixed::SCALE) * divisor;
        Fixed::from_raw_clamped_i64(rounded_ratio(product, scale))
    };
    Vec2Fx::new(component(direction.x), component(direction.y))
}

#[inline]
const fn is_water_terrain(terrain: TerrainKind) -> bool {
    matches!(terrain, TerrainKind::ShallowWater | TerrainKind::DeepWater)
}

/// World points supplied in whole pixels use a truncated Q16.16 tile
/// coordinate. Restore the pixel when it maps to that exact coordinate.
#[inline]
fn order_pixel(v: Fixed) -> f32 {
    let raw = v.to_raw();
    let px = i64::from(raw) * 20;
    let integer = rounded_ratio(px, i64::from(Fixed::SCALE));
    // Exact `Fixed::from_ratio(integer, 20)` without 128-bit division:
    // `(integer * 65536) / 20 == (integer * 16384) / 5`, which never overflows `i64` for any `i32` raw.
    if (integer * 16_384) / 5 == i64::from(raw) {
        pixel::round_f32(pixel::pixels(v))
    } else {
        pixel::pixels(v)
    }
}

#[inline]
fn drive_axis(current: Fixed, saved: u32) -> f32 {
    let previous = f32::from_bits(saved);
    if pixel::tiles(previous) == current {
        previous
    } else {
        order_pixel(current)
    }
}

#[inline]
fn within_goal(pos: Vec2Fx, saved: [u32; 2], target: Vec2Fx, radius: u16) -> bool {
    // Fast conservative Q16.16 Chebyshev reject before binary32 pixel reconstruction:
    // `drive_axis` and `order_pixel` differ from `pos`/`target` by < 1 px, so `+ 4 px`
    // (`ceil(65536 / 20) = 3277` raw/px) guarantees zero false rejections.
    let bound_raw = u32::from(radius).saturating_add(4).saturating_mul(3_277);
    if pos.x.to_raw().abs_diff(target.x.to_raw()) > bound_raw
        || pos.y.to_raw().abs_diff(target.y.to_raw()) > bound_raw
    {
        return false;
    }
    let x = drive_axis(pos.x, saved[0]) - order_pixel(target.x);
    let y = drive_axis(pos.y, saved[1]) - order_pixel(target.y);
    x * x + y * y < f32::from(radius) * f32::from(radius)
}

/// Tracked motion advances in binary32 pixels. The rounded public position
/// is only read back when an external displacement has replaced an axis.
fn drive_step(pos: Vec2Fx, signed: f32, heading: AngleFx, saved: &mut [u32; 2]) -> Vec2Fx {
    if signed == 0.0 {
        return Vec2Fx::ZERO;
    }
    let [x, y] = pixel::direction(i32::from(heading.to_raw().cast_signed()) / 8);
    let axis = |current: Fixed, previous: &mut u32, direction: f32| {
        let mut px = drive_axis(current, *previous);
        px += signed * direction;
        *previous = px.to_bits();
        pixel::tiles(px) - current
    };
    Vec2Fx::new(axis(pos.x, &mut saved[0], x), axis(pos.y, &mut saved[1], y))
}

/// Round the running sum to the nearest representable coordinate. Keeping
/// the signed error makes the next integration independent of match age.
#[inline]
fn integrate(sample: i64, denominator: i64, remainder: &mut i32) -> i32 {
    let total = sample + i64::from(*remainder);
    let step = (total + denominator / 2).div_euclid(denominator);
    *remainder = i32::try_from(total - step * denominator).unwrap_or_default();
    i32::try_from(step).unwrap_or_default()
}

#[inline]
fn integrate_travel(velocity: Vec2Fx, remainder: &mut [i32; 2]) -> Vec2Fx {
    let component = |v: Fixed, residual: &mut i32| {
        Fixed::from_raw(integrate(i64::from(v.to_raw()), 60, residual))
    };
    Vec2Fx::new(
        component(velocity.x, &mut remainder[0]),
        component(velocity.y, &mut remainder[1]),
    )
}

fn preview_travel(u: &UnitState) -> Vec2Fx {
    let mut remainder = u.motion.travel;
    integrate_travel(u.vel, &mut remainder)
}

/// Integrate the previous turn velocity, then accelerate in hundredths of a
/// degree per tick. Keep the fractional part of the cruise rate over a turn.
fn yaw_step(
    heading: AngleFx,
    goal: AngleFx,
    cap: u16,
    acceleration: i32,
    state: i8,
    remainder: &mut i32,
) -> (u16, i8) {
    let sign = heading.shortest_delta(goal).signum();
    let limit = (i64::from(cap) * 36_000 + 32_768) / 65_536;
    let acceleration = i64::from(acceleration);
    let velocity = (i64::from(state).abs() * acceleration).min(limit);
    let rate = if state.signum() == i8::try_from(sign).unwrap_or_default() {
        let step = integrate(i64::from(sign) * velocity * 65_536, 36_000, remainder);
        u16::try_from(step.unsigned_abs()).unwrap_or(cap)
    } else {
        0
    };
    if rate >= heading.shortest_delta(goal).unsigned_abs() {
        *remainder = 0;
    }
    let steps = i8::try_from((limit + acceleration - 1) / acceleration).unwrap_or(i8::MAX);
    let target = steps * i8::try_from(sign).unwrap_or_default();
    (rate, step_i8_toward(state, target, 1))
}

#[inline]
fn dot_fx(a: Vec2Fx, b: Vec2Fx) -> Fixed {
    a.x.saturating_mul(b.x)
        .saturating_add(a.y.saturating_mul(b.y))
}

#[inline]
fn step_fixed_toward(cur: Fixed, target: Fixed, max_delta: Fixed) -> Fixed {
    let diff = target.saturating_sub(cur);
    if diff.saturating_abs() <= max_delta {
        target
    } else if diff > Fixed::ZERO {
        cur.saturating_add(max_delta)
    } else {
        cur.saturating_sub(max_delta)
    }
}

#[inline]
fn step_vec_toward(cur: Vec2Fx, target: Vec2Fx, max_delta: Fixed) -> Vec2Fx {
    let diff = target - cur;
    let max_raw = u64::from(max_delta.to_raw().unsigned_abs());
    let max_sq = max_raw.saturating_mul(max_raw);
    let diff_sq = vec_length_sq_u64(diff);
    if diff_sq <= max_sq {
        target
    } else {
        cur + vec_normalized_from_len_u64(diff, diff_sq.isqrt()).scale(max_delta)
    }
}

#[inline]
fn step_i8_toward(cur: i8, target: i8, max_step: i8) -> i8 {
    let diff = i16::from(target) - i16::from(cur);
    let step = i16::from(max_step.max(1));
    let next = if diff.abs() <= step {
        i16::from(target)
    } else if diff > 0 {
        i16::from(cur) + step
    } else {
        i16::from(cur) - step
    };
    i8::try_from(next.clamp(-100, 100)).unwrap_or(0)
}

/// Evaluates fixed-point `px^2` arrival throttle bands (`1 tile = 20 px`, `1 px/tick = 3 t/s`):
/// - Base throttle is `1.0`.
/// - Group/formation approaches subtract `0.15 / 0.15 / 0.30` inside `d^2 < 2500 / 900 / 225 px^2`.
/// - Follow-target approaches add `0.20` when `d^2 > 400 px^2` and subtract `0.15 / 0.15` inside
///   `d^2 < 49 / 9 px^2`.
/// - Throttle drops to `0.0` inside `d^2 < 9 px^2` (`3 px`).
/// - On a terminal waypoint with `throttle > 0`:
///   - Halved inside `d^2 < 324 px^2` when `decel < 0.13/tick` and `speed > 1.0 px/tick`.
///   - Halved again inside `d^2 < 169 px^2` when `decel < 0.15/tick` and `speed > 0.9 px/tick`.
///   - Fast units (`speed > 5.0 px/tick`) cap throttle to `0.5` inside `324 px^2` and `0.25`
///     inside `81 px^2`.
#[inline]
fn terminal_approach_throttle(
    d_sq_tiles_q32: u128,
    effective_max_speed: Fixed,
    decel_per_sec: Fixed,
    approach_kind: ApproachKind,
    is_terminal_waypoint: bool,
) -> Fixed {
    const PX_SQ_9: u128 = 9_u128 << 32;
    const PX_SQ_49: u128 = 49_u128 << 32;
    const PX_SQ_81: u128 = 81_u128 << 32;
    const PX_SQ_169: u128 = 169_u128 << 32;
    const PX_SQ_225: u128 = 225_u128 << 32;
    const PX_SQ_324: u128 = 324_u128 << 32;
    const PX_SQ_400: u128 = 400_u128 << 32;
    const PX_SQ_900: u128 = 900_u128 << 32;
    const PX_SQ_2500: u128 = 2_500_u128 << 32;

    let d_px_sq = d_sq_tiles_q32.saturating_mul(400);

    let mut throttle = Fixed::ONE;
    match approach_kind {
        ApproachKind::Group => {
            if d_px_sq < PX_SQ_2500 {
                throttle = throttle.saturating_sub(Fixed::from_ratio(3, 20));
            }
            if d_px_sq < PX_SQ_900 {
                throttle = throttle.saturating_sub(Fixed::from_ratio(3, 20));
            }
            if d_px_sq < PX_SQ_225 {
                throttle = throttle.saturating_sub(Fixed::from_ratio(3, 10));
            }
        }
        ApproachKind::Follow => {
            if d_px_sq > PX_SQ_400 {
                throttle = throttle.saturating_add(Fixed::from_ratio(1, 5));
            }
            if d_px_sq < PX_SQ_49 {
                throttle = throttle.saturating_sub(Fixed::from_ratio(3, 20));
            }
            if d_px_sq < PX_SQ_9 {
                throttle = throttle.saturating_sub(Fixed::from_ratio(3, 20));
            }
        }
        ApproachKind::Single => {}
    }

    if d_px_sq < PX_SQ_9 {
        throttle = Fixed::ZERO;
    }

    if is_terminal_waypoint && throttle > Fixed::ZERO {
        // `decel_per_sec = effective_max_speed * decel_rate_per_tick * 60`:
        //   decel_rate < 0.13  <=>  decel_per_sec < effective_max_speed * 7.8  (39 / 5)
        //   decel_rate < 0.15  <=>  decel_per_sec < effective_max_speed * 9.0
        let decel_lt_013 =
            decel_per_sec < effective_max_speed.saturating_mul(Fixed::from_ratio(39, 5));
        let decel_lt_015 = decel_per_sec < effective_max_speed.saturating_mul(Fixed::from_int(9));

        if d_px_sq < PX_SQ_324 && decel_lt_013 && effective_max_speed > Fixed::from_int(3) {
            throttle = throttle.saturating_mul(Fixed::HALF);
        }
        if d_px_sq < PX_SQ_169 && decel_lt_015 && effective_max_speed > Fixed::from_ratio(27, 10) {
            throttle = throttle.saturating_mul(Fixed::HALF);
        }
        if effective_max_speed > Fixed::from_int(15) {
            if d_px_sq < PX_SQ_324 && throttle > Fixed::HALF {
                throttle = Fixed::HALF;
            }
            if d_px_sq < PX_SQ_81 && throttle > Fixed::from_ratio(1, 4) {
                throttle = Fixed::from_ratio(1, 4);
            }
        }
    }

    throttle.max(Fixed::ZERO)
}

#[inline]
fn damp_lateral_velocity(vel: Vec2Fx, forward_unit: Vec2Fx, lateral_drag_q8: u8) -> Vec2Fx {
    if vel == Vec2Fx::ZERO || forward_unit == Vec2Fx::ZERO || lateral_drag_q8 == 0 {
        return vel;
    }
    let fwd_comp = dot_fx(vel, forward_unit);
    let fwd_vec = forward_unit.scale(fwd_comp);
    let lat_vec = vel - fwd_vec;
    if lateral_drag_q8 == 255 {
        return fwd_vec;
    }
    let retain = Fixed::from_ratio(i64::from(255_u8.saturating_sub(lateral_drag_q8)), 255);
    fwd_vec + lat_vec.scale(retain)
}

/// Converts a phase angle in integer degrees (`0..360`) to [`AngleFx`] for vertical bobbing.
#[inline]
fn bob_angle_from_deg(deg: u16) -> AngleFx {
    let raw = (u32::from(deg % 360).saturating_mul(65_536)) / 360;
    AngleFx::from_raw(u16::try_from(raw & 0xFFFF).unwrap_or(0))
}

/// Packed per-unit vertical form-conversion, bob phase, and falling-velocity state for Nautilus.
///
/// Bit layout (`32` bits): `fall_vel_raw` (`0..14`, Q16.16 `0..=16_383`), `conv_timer` (`14..22`,
/// `0..=135`), `bob_step` (`22..30`, `0..180` representing `deg / 2`), `sub_form` (`30`),
/// `initialized` (`31`).
#[derive(Copy, Clone)]
struct NautilusVerticalState {
    fall_vel_raw: u16,
    conv_timer: u8,
    bob_step: u8,
    sub_form: bool,
    initialized: bool,
}

impl NautilusVerticalState {
    const FALL_VEL_MASK: u32 = 0x3FFF;
    const SUB_FORM_BIT: u32 = 1 << 30;
    const INITIALIZED_BIT: u32 = 1 << 31;

    #[inline]
    const fn unpack(packed: u32) -> Self {
        Self {
            fall_vel_raw: (packed & Self::FALL_VEL_MASK) as u16,
            conv_timer: ((packed >> 14) & 0xFF) as u8,
            bob_step: ((packed >> 22) & 0xFF) as u8,
            sub_form: (packed & Self::SUB_FORM_BIT) != 0,
            initialized: (packed & Self::INITIALIZED_BIT) != 0,
        }
    }

    #[inline]
    const fn pack(self) -> u32 {
        (self.fall_vel_raw as u32 & Self::FALL_VEL_MASK)
            | ((self.conv_timer as u32) << 14)
            | ((self.bob_step as u32) << 22)
            | if self.sub_form { Self::SUB_FORM_BIT } else { 0 }
            | if self.initialized {
                Self::INITIALIZED_BIT
            } else {
                0
            }
    }
}

/// A submerged recipe starts descending immediately from the waterline.
/// Targetability changes separately when the hull crosses the depth threshold.
pub(crate) fn launch_diving_form(child: &mut UnitState) {
    child.submerge_target = true;
    child.is_submerged = false;
    child.submerge_depth = Fixed::ZERO;
    child.laser_recharge = NautilusVerticalState {
        fall_vel_raw: 0,
        conv_timer: 0,
        bob_step: 0,
        sub_form: true,
        initialized: true,
    }
    .pack();
}

/// Returns whether a Nautilus unit is currently in its submerged form (`T02`).
pub(crate) fn nautilus_is_sub_form(u: &UnitState) -> bool {
    let state = NautilusVerticalState::unpack(u.laser_recharge);
    if state.initialized {
        state.sub_form
    } else {
        u.is_submerged
    }
}

/// Switches a Nautilus unit's active form upon conversion completion (`T02`).
pub(crate) fn set_nautilus_sub_form(u: &mut UnitState, sub_form: bool) {
    let mut state = NautilusVerticalState::unpack(u.laser_recharge);
    let form_changed = !state.initialized || state.sub_form != sub_form;
    if !state.initialized {
        state.fall_vel_raw = 0;
        state.bob_step = 0;
        state.initialized = true;
    }
    state.conv_timer = 0;
    state.sub_form = sub_form;
    u.laser_recharge = state.pack();
    if form_changed {
        u.limbs = None;
    }
}

/// Advances Nautilus vertical depth physics after producer work completion (`T02`).
impl SimWorld {
    pub(crate) fn tick_nautilus_vertical(&mut self) -> bool {
        let mut any_changed = false;
        let count = self.units.len();
        for dense_idx in 0..count {
            let (unit_type, pos, is_submerged, submerge_target, submerge_depth, packed) = {
                let u = &self.units.dense_slice()[dense_idx];
                if u.under_construction || u.transported_by.is_some() {
                    continue;
                }
                (
                    u.unit_type,
                    u.pos,
                    u.is_submerged,
                    u.submerge_target,
                    u.submerge_depth,
                    u.laser_recharge,
                )
            };
            if self.profile_for(unit_type).dive_model != DiveModel::Nautilus {
                continue;
            }
            let tile = self.map.clamp_tile(self.map.world_to_tile(pos));
            let terrain = self
                .map
                .tile_index(tile)
                .and_then(|idx| self.map.tiles.get(idx).copied())
                .unwrap_or(TerrainKind::IndustrialFloor);
            let on_water = is_water_terrain(terrain) || self.pathing.is_water_bridge_tile(tile);
            let state = decode_nautilus_vertical_state(packed, is_submerged);
            let (next_target, next_depth, next_sub, next_packed) =
                if !on_water && (is_submerged || submerge_target || state.sub_form) {
                    let cleared = NautilusVerticalState {
                        fall_vel_raw: 0,
                        conv_timer: 0,
                        bob_step: 0,
                        sub_form: false,
                        initialized: true,
                    };
                    (false, Fixed::ZERO, false, cleared.pack())
                } else {
                    let (d, sub, p) =
                        step_nautilus_vertical(submerge_depth, submerge_target, state, on_water);
                    (submerge_target, d, sub, p)
                };
            let prev_sub_form = state.sub_form;
            let next_sub_form = NautilusVerticalState::unpack(next_packed).sub_form;
            if next_sub != is_submerged || next_depth != submerge_depth {
                any_changed = true;
            }
            let u = &mut self.units.dense_slice_mut()[dense_idx];
            u.submerge_target = next_target;
            u.submerge_depth = next_depth;
            u.is_submerged = next_sub;
            u.laser_recharge = next_packed;
            if prev_sub_form != next_sub_form {
                u.limbs = None;
            }
            // P4CM-001: Synchronize dual-weapon submersible mounts unconditionally in
            // `tick_nautilus_vertical` (immediately after `tick_producer_work` may have
            // flipped `sub_form` via `set_nautilus_sub_form`) so every `tick_combat` scan
            // observes live weapon IDs regardless of entity iteration order.
            let has_sub_swap = self.unit_hot_cache.get(unit_type.0).map_or_else(
                || {
                    self.unit_profiles
                        .get(unit_type.0)
                        .unwrap_or(&self.default_unit_profile)
                        .turrets
                        .iter()
                        .any(|ts| ts.submerged_weapon_id.is_some())
                },
                |hot| hot.has_submerged_weapon_swap,
            );
            if has_sub_swap {
                let profile = self
                    .unit_profiles
                    .get(unit_type.0)
                    .unwrap_or(&self.default_unit_profile);
                crate::combat::sync_submerged_turret_weapons(
                    profile,
                    &mut u.turrets,
                    next_sub_form,
                );
            }
        }
        any_changed
    }
}

/// Decodes Nautilus's vertical state without auto-arming conversion timers (`T02`).
#[inline]
fn decode_nautilus_vertical_state(packed: u32, is_submerged: bool) -> NautilusVerticalState {
    let mut state = NautilusVerticalState::unpack(packed);
    if !state.initialized {
        state.sub_form = is_submerged;
        state.conv_timer = 0;
        state.fall_vel_raw = 0;
        state.bob_step = 0;
    }
    state
}

/// Advances Nautilus's form-conversion timer and continuous vertical depth physics for one tick.
#[inline]
fn step_nautilus_vertical(
    cur_depth: Fixed,
    submerge_target: bool,
    mut state: NautilusVerticalState,
    on_water: bool,
) -> (Fixed, bool, u32) {
    // Normalize initial surfaced spawn depth (+1.0) to the water surface baseline (0.0).
    let mut depth = if !state.initialized && !state.sub_form && cur_depth == Fixed::ONE {
        Fixed::ZERO
    } else {
        cur_depth
    };
    state.initialized = true;

    if state.conv_timer > 0 {
        state.conv_timer -= 1;
        if state.conv_timer == 0 {
            state.sub_form = submerge_target;
        }
    }

    state.bob_step = (state.bob_step.wrapping_add(1)) % 180;
    let next_bob_deg = u16::from(state.bob_step).saturating_mul(2);
    // P2CM-016: Land-form Nautilus targets `target_height = 2.0 px, drift = 0.0`.
    let (target_base, drift) = if state.sub_form {
        (Fixed::from_int(-8), Fixed::from_raw(6_554))
    } else if !on_water {
        (Fixed::TWO, Fixed::ZERO)
    } else {
        (Fixed::from_raw(6_554), Fixed::from_raw(6_554))
    };
    let height_rate = Fixed::from_raw(328); // 0.005/tick
    let rise_boost = Fixed::from_raw(13_107); // +0.2/tick while below target - drift
    let fall_accel = Fixed::from_raw(1_966); // +0.03/tick
    let underwater_fall_cap = Fixed::from_raw(13_107); // 0.2/tick cap underwater

    let rise_floor = target_base.saturating_sub(drift);
    if depth < rise_floor {
        depth = depth.saturating_add(rise_boost).min(rise_floor);
    }

    let bob_offset = bob_angle_from_deg(next_bob_deg).sin().saturating_mul(drift);
    let bob_target = target_base.saturating_add(bob_offset);
    depth = step_fixed_toward(depth, bob_target, height_rate);

    let fall_stop = target_base.saturating_add(drift).saturating_add(Fixed::ONE);
    let mut fall_vel = Fixed::from_raw(i32::from(state.fall_vel_raw));
    if depth > fall_stop {
        fall_vel = fall_vel.saturating_add(fall_accel);
        if depth < Fixed::ZERO {
            fall_vel = fall_vel.min(underwater_fall_cap);
        }
        depth = depth.saturating_sub(fall_vel);
        if depth <= fall_stop {
            let floor_clamp = target_base.saturating_add(drift);
            if depth < floor_clamp {
                depth = floor_clamp;
            }
            fall_vel = Fixed::ZERO;
        }
    } else {
        fall_vel = Fixed::ZERO;
    }

    state.fall_vel_raw = u16::try_from(fall_vel.to_raw().clamp(0, 16_383)).unwrap_or(0);
    let is_submerged = depth <= Fixed::NEG_ONE;
    (depth, is_submerged, state.pack())
}

#[inline]
fn step_f32_toward(cur: f32, target: f32, max_delta: f32) -> f32 {
    if cur < target {
        (cur + max_delta).min(target)
    } else if cur > target {
        (cur - max_delta).max(target)
    } else {
        target
    }
}

/// Binary32 Attack Submarine vertical speed ramp (`A0097`): rate approaches `0.08/t` when
/// `|depth - target| > 2.0` else `0.02/t` by `0.003/t`, crossing strict `< -1.0`.
#[inline]
fn step_attack_submarine_depth_f32(
    cur_depth: f32,
    submerge_target: bool,
    cur_rate: f32,
) -> (f32, bool, f32) {
    let target = if submerge_target { -8.0_f32 } else { 1.0_f32 };
    let target_rate = if (cur_depth - target).abs() > 2.0_f32 {
        0.08_f32
    } else {
        0.02_f32
    };
    let next_rate = step_f32_toward(cur_rate, target_rate, 0.003_f32);
    let next_depth = step_f32_toward(cur_depth, target, next_rate);
    (next_depth, next_depth < -1.0_f32, next_rate)
}

/// Advances Amphibious Jet's dedicated airborne/submerged vertical height controller for one tick.
///
/// Bit layout (`u32`): `rate_raw` (`0..16`, Q16.16 `0..=65_535`), `bob_step` (`16..24`, `0..180`
/// representing `deg / 2`), `initialized` (`24`).
#[inline]
fn step_amphibious_jet_vertical(
    cur_depth: Fixed,
    submerge_target: bool,
    packed: u32,
) -> (Fixed, bool, u32) {
    const RATE_MASK: u32 = 0xFFFF;
    const INIT_BIT: u32 = 1 << 24;

    let initialized = (packed & INIT_BIT) != 0;
    let cur_height = if !initialized && cur_depth == Fixed::ONE {
        Fixed::ZERO
    } else {
        cur_depth
    };
    // Recover the rate in thousandths before adding the next 0.006 step.
    // Adding a rounded Q16 increment repeatedly loses lift during the ramp.
    let cur_rate = rounded_ratio(
        i64::from(packed & RATE_MASK) * 1000,
        i64::from(Fixed::SCALE),
    );
    let bob_step = ((packed >> 16) & 0xFF) as u8;
    let next_bob_step = (bob_step.wrapping_add(1)) % 180;
    let next_bob_deg = u16::from(next_bob_step).saturating_mul(2);

    let target_height = if submerge_target {
        Fixed::from_int(-8)
    } else {
        let bob = bob_angle_from_deg(next_bob_deg)
            .sin()
            .saturating_mul(Fixed::from_ratio(3, 2));
        Fixed::from_int(20).saturating_add(bob)
    };
    let dist = cur_height.saturating_sub(target_height).saturating_abs();
    let rate = if dist > Fixed::from_int(3) {
        let max_rate = if cur_height < Fixed::NEG_ONE {
            100
        } else {
            600
        };
        let clamped = cur_rate.clamp(-max_rate, max_rate);
        (clamped + 6).min(max_rate)
    } else {
        cur_rate + (70 - cur_rate).clamp(-6, 6)
    };
    let next_rate =
        Fixed::from_raw_clamped_i64(rounded_ratio(rate * i64::from(Fixed::SCALE), 1000));
    let next_height = step_fixed_toward(cur_height, target_height, next_rate);
    let next_sub = next_height < Fixed::NEG_ONE;
    let packed_rate = u32::try_from(next_rate.to_raw().clamp(0, 65_535)).unwrap_or(0);
    let next_packed = INIT_BIT | (u32::from(next_bob_step) << 16) | (packed_rate & RATE_MASK);
    (next_height, next_sub, next_packed)
}

/// Maps Amphibious Jet vertical height (`0..=20+`) into world altitude scaled to `cruise_altitude`.
#[inline]
fn amphibious_jet_altitude(height: Fixed, cruise_altitude: Fixed) -> Fixed {
    if height <= Fixed::ZERO {
        Fixed::ZERO
    } else {
        height
            .saturating_mul(cruise_altitude)
            .saturating_div(Fixed::from_int(20))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use rw_types::{Fixed, MatchConfig, TeamId, Vec2Fx};

    use crate::{MapData, SimWorld, UnitOrder, default_cyberpunk_registry, unit_ids};

    fn steering_world() -> SimWorld {
        let mut cfg = MatchConfig::default_skirmish(370, "steering");
        cfg.set_fog_mode(rw_types::FogMode::None);
        SimWorld::with_world(
            MapData::flat_industrial(40, 40),
            Arc::new(default_cyberpunk_registry()),
            370,
            2,
            cfg,
        )
    }

    fn move_to(goal: Vec2Fx) -> UnitOrder {
        UnitOrder::Move {
            order_id: None,
            waypoints: crate::unit::WaypointQueue::single(goal),
            waypoint_idx: 0,
            formation_offset: Vec2Fx::ZERO,
            leader: None,
            policy: rw_types::RoutePolicy::Direct,
        }
    }

    fn restore_unit(world: &mut SimWorld, id: rw_types::UnitId) {
        let encoded = postcard::to_stdvec(world.unit(id).unwrap()).unwrap();
        *world.units.get_mut(id).unwrap() = postcard::from_bytes(&encoded).unwrap();
    }

    #[test]
    fn coincident_aircraft_use_reciprocal_impulses_independent_of_arena_slots() {
        let trace = |extra| {
            let mut world = steering_world();
            let pos = Vec2Fx::from_ints(10, 20);
            if extra {
                world
                    .spawn_unit(TeamId(0), unit_ids::GUNSHIP, Vec2Fx::from_ints(32, 5))
                    .unwrap();
            }
            let a = world.spawn_unit(TeamId(0), unit_ids::GUNSHIP, pos).unwrap();
            let b = world.spawn_unit(TeamId(0), unit_ids::GUNSHIP, pos).unwrap();
            world.step_tick();
            let push = world.unit(a).unwrap().pending_sep_disp;
            assert!(push.x < Fixed::ZERO && push.y < Fixed::ZERO);
            assert_eq!(push, -world.unit(b).unwrap().pending_sep_disp);
            world.step_ticks(40);
            let pa = world.unit(a).unwrap().pos;
            let pb = world.unit(b).unwrap().pos;
            assert!(pa.distance(pb) > Fixed::HALF);
            (push, pa, pb)
        };
        assert_eq!(trace(false), trace(true));
    }

    #[test]
    fn formation_weights_apply_only_to_allied_contacts() {
        use super::ContactBody;
        let a = rw_types::UnitId::new(1, 0);
        let b = rw_types::UnitId::new(2, 0);
        let mut leader = ContactBody {
            id: a,
            leader: Some(a),
            regrouping: false,
            leg_ticks: 0,
            mass: 3000.0,
        };
        let mut follower = ContactBody { id: b, ..leader };
        let check = |a: ContactBody, b: ContactBody, factor: f32| {
            assert!((a.share(b, true) - factor / (factor + 1.0)).abs() < f32::EPSILON);
            assert!((b.share(a, true) - 1.0 / (factor + 1.0)).abs() < f32::EPSILON);
            assert_eq!(a.share(b, false).to_bits(), 0.5_f32.to_bits());
        };
        follower.leg_ticks = 200;
        check(leader, follower, 1.7);
        follower.leg_ticks += 1;
        check(leader, follower, 5.0);
        follower.leader = Some(rw_types::UnitId::new(3, 0));
        check(leader, follower, 5.0);
        leader.leader = None;
        check(leader, follower, 1.0);
        follower.regrouping = true;
        check(leader, follower, 5.0);
    }

    #[test]
    fn exit_duration_uses_launch_speed_and_producer_delay() {
        let fast = Fixed::from_ratio(9, 4);
        let slow = Fixed::from_ratio(33, 20);
        let quantum = Fixed::from_raw(1);
        for (speed, expected) in [
            (fast, 30),
            (fast - quantum, 60),
            (slow, 60),
            (slow - quantum, 80),
        ] {
            assert_eq!(super::exit_duration(speed, 0), expected);
            assert_eq!(super::exit_duration(speed, 40), expected + 40);
        }
    }

    #[test]
    fn arrival_bands_exclude_the_boundary_in_each_direction() {
        let start = Vec2Fx::from_ints(10, 10);
        for (age, pixels) in [(0, 7), (240, 7), (241, 16), (340, 16), (341, 36)] {
            let radius = super::arrival_radius(age);
            assert_eq!(i64::from(radius), pixels);
            for sign in [-1, 1] {
                let edge = Vec2Fx::new(Fixed::from_ratio(200 + pixels * sign, 20), start.y);
                assert!(!super::within_goal(start, [0; 2], edge, radius));
                let inside = Vec2Fx::new(Fixed::from_ratio(200 + (pixels - 1) * sign, 20), start.y);
                assert!(super::within_goal(start, [0; 2], inside, radius));
            }
        }
    }

    #[test]
    fn rotated_factory_exit_uses_elapsed_time_even_when_blocked() {
        let origin = Vec2Fx::from_ints(20, 20);
        for delta in [
            Vec2Fx::from_ints(0, 3),
            Vec2Fx::from_ints(3, 0),
            Vec2Fx::from_ints(0, -3),
            Vec2Fx::from_ints(-3, -3),
            Vec2Fx::new(Fixed::HALF, Fixed::from_int(3)),
            Vec2Fx::new(Fixed::from_ratio(5_001, 10_000), Fixed::from_int(3)),
        ] {
            for blocked in [false, true] {
                let mut world = steering_world();
                let producer = world
                    .spawn_unit(TeamId(0), unit_ids::LAND_FACTORY, origin)
                    .unwrap();
                let tank = world.spawn_unit(TeamId(0), unit_ids::TANK, origin).unwrap();
                let goal = origin + delta;
                let u = world.units.get_mut(tank).unwrap();
                u.heading = super::hull_bearing(delta);
                u.move_speed = Fixed::from_int(3);
                world.assign_unit_order(tank, move_to(goal), None, false);
                world.start_factory_exit(tank, producer, true);
                if blocked {
                    let ahead = origin + delta.normalized_or_zero().scale(Fixed::ONE);
                    let obstacle = world
                        .spawn_unit(TeamId(0), unit_ids::HEAVY_TANK, ahead)
                        .unwrap();
                    world.units.get_mut(obstacle).unwrap().move_speed = Fixed::ZERO;
                }
                for remaining in (1..30).rev() {
                    world.step_tick();
                    if remaining == 15 {
                        restore_unit(&mut world, tank);
                        world.units.get_mut(tank).unwrap().move_speed = Fixed::ONE;
                    }
                    let u = world.unit(tank).unwrap();
                    assert_eq!(
                        (u.exit_producer, u.exit_grace_ticks),
                        (Some(producer), remaining)
                    );
                    assert!(!u.exit_planned);
                    assert!(
                        matches!(&u.order,UnitOrder::Move{waypoints,..} if waypoints == &[goal])
                    );
                }
                let u = world.unit(tank).unwrap();
                let travel = super::dot_fx(u.pos - origin, delta.normalized_or_zero());
                assert_eq!(travel > Fixed::ZERO, !blocked, "{delta:?} {travel:?}");
                world.step_tick();
                let u = world.unit(tank).unwrap();
                assert_eq!(u.exit_grace_ticks, 0);
                assert!(
                    u.exit_planned
                        || matches!(&u.order,UnitOrder::Move{waypoints,..} if waypoints.len()>1)
                );
            }
        }
    }

    #[test]
    fn arrival_widens_only_after_qualifying_updates_on_the_active_order() {
        let start = Vec2Fx::from_ints(10, 10);
        for (pixels, held) in [(12, 240_u16), (20, 340)] {
            let mut world = steering_world();
            let tank = world.spawn_unit(TeamId(0), unit_ids::TANK, start).unwrap();
            world.units.get_mut(tank).unwrap().move_speed = Fixed::ZERO;
            let goal = start + Vec2Fx::new(Fixed::from_ratio(pixels, 20), Fixed::ZERO);
            world.assign_unit_order(tank, move_to(goal), None, false);
            world.step_ticks(70);
            assert_eq!(world.unit(tank).unwrap().near_goal_ticks, 70);
            world.assign_unit_order(tank, move_to(goal), None, false);
            assert_eq!(world.unit(tank).unwrap().near_goal_ticks, 0);
            world.step_ticks(40);
            let outside = Vec2Fx::new(Fixed::from_ratio(200 + pixels - 41, 20), start.y);
            world.units.get_mut(tank).unwrap().pos = outside;
            world.step_ticks(10);
            assert_eq!(world.unit(tank).unwrap().near_goal_ticks, 40);
            world.units.get_mut(tank).unwrap().pos = start;
            world.step_ticks(u64::from(held - 40));
            restore_unit(&mut world, tank);
            let u = world.unit(tank).unwrap();
            assert_eq!(u.near_goal_ticks, held);
            assert!(matches!(u.order, UnitOrder::Move { .. }));
            let next = Vec2Fx::from_ints(15, 15);
            world.assign_unit_order(tank, move_to(next), None, true);
            assert_eq!(world.unit(tank).unwrap().near_goal_ticks, held);
            world.step_tick();
            let u = world.unit(tank).unwrap();
            assert_eq!(u.near_goal_ticks, 0);
            assert!(matches!(&u.order,UnitOrder::Move{waypoints,..} if waypoints==&[next]));
        }
    }

    #[test]
    fn single_point_patrol_moves_to_destination_and_holds_without_returning() {
        let mut cfg = MatchConfig::default_skirmish(0xF036_0001, "single_point_patrol_hold");
        cfg.set_fog_mode(rw_types::FogMode::None);
        let mut world = SimWorld::with_world(
            MapData::flat_industrial(32, 32),
            Arc::new(default_cyberpunk_registry()),
            3601,
            2,
            cfg,
        );
        let origin = Vec2Fx::from_ints(5, 10);
        let dest = Vec2Fx::from_ints(15, 10);
        let tank = world
            .spawn_unit(TeamId(0), unit_ids::HEAVY_TANK, origin)
            .expect("spawn tank");
        world.units.get_mut(tank).expect("tank").order = UnitOrder::Patrol {
            waypoints: vec![dest],
            waypoint_idx: 0,
        };

        // Advance long enough for the tank to arrive and verify it never reverses back to origin.
        let mut arrived = false;
        for _ in 0..700 {
            world.step_tick();
            let pos = world.unit(tank).expect("tank").pos;
            if pos.distance(dest) <= Fixed::from_ratio(3, 2) {
                arrived = true;
            }
            if arrived {
                assert!(
                    pos.distance(dest) <= Fixed::from_int(2),
                    "single-point patrol must hold destination instead of returning to origin (pos={pos:?}, dest={dest:?})"
                );
            }
        }
        assert!(arrived, "single-point patrol unit must reach destination");
        let u = world.unit(tank).expect("tank");
        assert_eq!(u.vel, Vec2Fx::ZERO, "holding patroller must come to a stop");
        assert!(
            matches!(u.order, UnitOrder::Patrol { ref waypoints, waypoint_idx: 0 } if waypoints.len() == 1),
            "single-point patrol order must persist so the unit defends the point"
        );
    }

    #[test]
    fn attack_submarine_vertical_ramp_crosses_on_tick_26_dive_and_tick_95_surface() {
        use rw_types::{MoveDomain, TerrainKind, UnitTypeId};

        let mut reg = default_cyberpunk_registry();
        let sub_ty = UnitTypeId(249);
        let mut proto = reg.unit(unit_ids::SUBMARINE).expect("sub").clone();
        proto.id = sub_ty;
        proto.code_name = String::from("core:attack_submarine");
        proto.move_domain = MoveDomain::Naval;
        proto.traits.can_submerge = Some(true);
        proto.traits.submerged_only = Some(false);
        proto.traits.dive_model = Some("submarine".into());
        reg.units.push(proto);

        let mut cfg = MatchConfig::default_skirmish(0xF051_0002, "f51_attack_sub_tick26_95");
        cfg.set_fog_mode(rw_types::FogMode::None);
        let mut world = SimWorld::with_world(
            MapData::new(24, 24, TerrainKind::DeepWater),
            Arc::new(reg),
            5102,
            2,
            cfg,
        );
        let sub = world
            .spawn_unit(TeamId(0), sub_ty, Vec2Fx::from_ints(12, 12))
            .expect("spawn attack_sub");
        // Simulate F51 spawn state (depth = 0.0, target = submerged, not yet submerged).
        {
            let u = world.units.get_mut(sub).expect("sub");
            u.submerge_depth = Fixed::ZERO;
            u.submerge_target = true;
            u.is_submerged = false;
            u.laser_recharge = 0;
        }

        for tick in 1..=25 {
            world.step_tick();
            let u = world.unit(sub).expect("sub");
            assert!(
                !u.is_submerged,
                "Attack Submarine must not cross < -1.0 before tick 26 (tick {tick}, depth={})",
                u.submerge_depth
            );
        }
        world.step_tick(); // exact tick 26
        let u26 = world.unit(sub).expect("sub");
        assert!(
            u26.is_submerged,
            "Attack Submarine must cross < -1.0 on exact tick 26 (depth={})",
            u26.submerge_depth
        );

        // Settle at -8.0 through tick 300, then surface and check exact tick 95!
        world.step_ticks(300 - 26);
        assert_eq!(
            world.unit(sub).expect("sub").submerge_depth,
            Fixed::from_int(-8)
        );
        world.units.get_mut(sub).expect("sub").submerge_target = false;
        for tick in 1..=94 {
            world.step_tick();
            let u = world.unit(sub).expect("sub");
            assert!(
                u.is_submerged,
                "Attack Submarine must stay submerged through surface tick 94 (tick {tick}, depth={})",
                u.submerge_depth
            );
        }
        world.step_tick(); // exact tick 95
        let u95 = world.unit(sub).expect("sub");
        assert!(
            !u95.is_submerged,
            "Attack Submarine must clear < -1.0 on exact surface tick 95 (depth={})",
            u95.submerge_depth
        );
    }

    #[test]
    fn terminal_approach_throttle_matches_px_sq_bands() {
        use super::{ApproachKind, terminal_approach_throttle};
        let px_sq = |p: i64| {
            let t = Fixed::from_ratio(p, 20);
            Vec2Fx::new(t, Fixed::ZERO).distance_sq_raw(Vec2Fx::ZERO)
        };
        // Tank: speed = 1.1 px/f (3.3 t/s), decel = 0.17/t (decel_per_sec = 3.3 * 10.2) -> untapered until < 3 px.
        let tank_spd = Fixed::from_ratio(33, 10);
        let tank_decel = tank_spd.saturating_mul(Fixed::from_ratio(102, 10));
        assert_eq!(
            terminal_approach_throttle(px_sq(15), tank_spd, tank_decel, ApproachKind::Single, true),
            Fixed::ONE
        );
        assert_eq!(
            terminal_approach_throttle(px_sq(4), tank_spd, tank_decel, ApproachKind::Single, true),
            Fixed::ONE
        );
        assert_eq!(
            terminal_approach_throttle(px_sq(2), tank_spd, tank_decel, ApproachKind::Single, true),
            Fixed::ZERO
        );

        // Low-decel unit (speed = 1.2 px/f = 3.6 t/s, decel = 0.10/t = 6.0x):
        // halved inside 18 px (d^2 < 324) and halved again inside 13 px (d^2 < 169).
        let slow_spd = Fixed::from_ratio(36, 10);
        let slow_decel = slow_spd.saturating_mul(Fixed::from_int(6));
        assert_eq!(
            terminal_approach_throttle(px_sq(19), slow_spd, slow_decel, ApproachKind::Single, true),
            Fixed::ONE
        );
        assert_eq!(
            terminal_approach_throttle(px_sq(16), slow_spd, slow_decel, ApproachKind::Single, true),
            Fixed::HALF
        );
        assert_eq!(
            terminal_approach_throttle(px_sq(10), slow_spd, slow_decel, ApproachKind::Single, true),
            Fixed::from_ratio(1, 4)
        );

        // Group approach bands: -0.15 (<50 px), -0.15 (<30 px), -0.30 (<15 px), 0 (<3 px).
        let sub15 = Fixed::from_ratio(3, 20);
        let sub30 = Fixed::from_ratio(3, 10);
        assert_eq!(
            terminal_approach_throttle(px_sq(60), tank_spd, tank_decel, ApproachKind::Group, true),
            Fixed::ONE
        );
        assert_eq!(
            terminal_approach_throttle(px_sq(40), tank_spd, tank_decel, ApproachKind::Group, true),
            Fixed::ONE.saturating_sub(sub15)
        );
        assert_eq!(
            terminal_approach_throttle(px_sq(20), tank_spd, tank_decel, ApproachKind::Group, true),
            Fixed::ONE.saturating_sub(sub15).saturating_sub(sub15)
        );
        assert_eq!(
            terminal_approach_throttle(px_sq(10), tank_spd, tank_decel, ApproachKind::Group, true),
            Fixed::ONE
                .saturating_sub(sub15)
                .saturating_sub(sub15)
                .saturating_sub(sub30)
        );

        // Follow-target bands: +0.20 (>20 px), -0.15 (<7 px), 0 (<3 px).
        assert_eq!(
            terminal_approach_throttle(
                px_sq(25),
                tank_spd,
                tank_decel,
                ApproachKind::Follow,
                false
            ),
            Fixed::ONE.saturating_add(Fixed::from_ratio(1, 5))
        );
        assert_eq!(
            terminal_approach_throttle(px_sq(5), tank_spd, tank_decel, ApproachKind::Follow, false),
            Fixed::ONE.saturating_sub(sub15)
        );
        assert_eq!(
            terminal_approach_throttle(px_sq(2), tank_spd, tank_decel, ApproachKind::Follow, false),
            Fixed::ZERO
        );

        // Fast unit (> 5.0 px/f = 15 t/s): capped at 0.5 inside 18 px and 0.25 inside 9 px.
        let fast_spd = Fixed::from_int(18);
        let fast_decel = fast_spd.saturating_mul(Fixed::from_int(12));
        assert_eq!(
            terminal_approach_throttle(px_sq(16), fast_spd, fast_decel, ApproachKind::Single, true),
            Fixed::HALF
        );
        assert_eq!(
            terminal_approach_throttle(px_sq(8), fast_spd, fast_decel, ApproachKind::Single, true),
            Fixed::from_ratio(1, 4)
        );
    }
}

#[test]
fn signed_bearings_preserve_boundary_sectors() {
    for (x, y, sector) in [(867, 1024, 1132), (1024, -108, -137), (1024, -85, -107)] {
        let vector = Vec2Fx::from_ints(x, y);
        let heading = hull_bearing(vector);
        assert_eq!(i32::from(heading.to_raw().cast_signed()) / 8, sector);
        assert_eq!(pixel::bearing(f32::from(x), f32::from(y)), sector);
        assert_eq!(
            i32::from(
                crate::projectile::sight_bearing(vector)
                    .to_raw()
                    .cast_signed()
            ) / 8,
            sector
        );
    }
}
