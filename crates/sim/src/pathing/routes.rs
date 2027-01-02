//! Candidate route scoring and threat checks for tactical pathing.
//!
//! Direct land routes share the movement solver. Other route policies use
//! generation-stamped A* scratch arrays so results are independent of flowfield
//! cache residency.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, VecDeque};

use rw_types::{MoveDomain, RoutePolicy, TeamId, TilePos};

use super::{ClassicCostView, ClassicPathRequest, ClassicPathSolver, domain_pass_bit};
use crate::pathing::danger_map::DangerMapStore;
use crate::pathing::flowfield::offset_coords;
use crate::pathing::{
    BASE_MOVE_COST, NEIGHBORS_8, SAFE_FLANK_DANGER_WEIGHT, STAGE_ESCORT_DANGER_WEIGHT, TerrainGrid,
};

/// Evaluated tactical route summary returned by [`crate::pathing::PathingEngine::score_candidate_routes`].
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct RouteCandidate {
    /// Policy evaluated (`Direct`, `SafeFlank`, `StageEscort`, or `HoldSafe`).
    pub policy: RoutePolicy,
    /// Estimated travel time in deterministic `60 Hz` simulation ticks.
    pub eta_ticks: u32,
    /// Peak domain-specific threat encountered on any single tile along the route.
    pub max_threat: u32,
    /// Cumulative domain-specific threat exposure across the route.
    pub sum_threat: u32,
    /// Cumulative anti-air (`air_dps`) threat exposure across the route.
    pub aa_exposure: u32,
    /// Chokepoint constriction score in `[0, 1000]` (higher = narrower bridge/canyon).
    pub choke_score: u16,
    /// `true` if a valid passable route exists for the requested locomotion domain.
    pub reachable: bool,
}

impl RouteCandidate {
    /// Constructs an unreachable candidate result for `policy`.
    #[must_use]
    pub const fn unreachable(policy: RoutePolicy) -> Self {
        Self {
            policy,
            eta_ticks: u32::MAX,
            max_threat: 0,
            sum_threat: 0,
            aa_exposure: 0,
            choke_score: 0,
            reachable: false,
        }
    }
}

/// Reusable search state for route previews and threat scoring.
#[derive(Clone, Debug)]
pub struct RouteScratch {
    pub(super) classic_costs: BTreeMap<u8, ClassicCostView>,
    pub(super) static_classic_costs: BTreeMap<u8, ClassicCostView>,
    classic: ClassicPathSolver,
    seen_gen: Vec<u32>,
    g_score: Vec<u32>,
    parent: Vec<u32>,
    current_gen: u32,
    heap: BinaryHeap<Reverse<(u32, u32, u32)>>,
    bfs_queue: VecDeque<(usize, u16)>,
    direct_path: Vec<usize>,
    flank_path: Vec<usize>,
    aux_path: Vec<usize>,
}

impl RouteScratch {
    /// Preallocates generation-stamped scratch arrays for `tile_count` tiles.
    #[must_use]
    pub fn new(tile_count: usize) -> Self {
        Self {
            classic_costs: BTreeMap::new(),
            static_classic_costs: BTreeMap::new(),
            classic: ClassicPathSolver::default(),
            seen_gen: vec![0; tile_count],
            g_score: vec![u32::MAX; tile_count],
            parent: vec![u32::MAX; tile_count],
            current_gen: 0,
            heap: BinaryHeap::new(),
            bfs_queue: VecDeque::with_capacity(256),
            direct_path: Vec::with_capacity(256),
            flank_path: Vec::with_capacity(256),
            aux_path: Vec::with_capacity(64),
        }
    }

    /// Returns the static (zero-density) [`ClassicCostView`] for `bit` without thrashing
    /// the dynamic unit-density cost cache (`P2CM-051`).
    pub(super) fn static_classic_cost_view(
        &mut self,
        grid: &TerrainGrid,
        bit: u8,
    ) -> &ClassicCostView {
        self.static_classic_costs
            .entry(bit)
            .or_insert_with(|| grid.classic_cost_view(bit))
    }

    /// A fresh preview starts facing east. Preserve the incoming heading across
    /// capped segments and leave disconnected or partial routes to the caller.
    pub(super) fn trace_land(
        &mut self,
        grid: &TerrainGrid,
        start: TilePos,
        goal: TilePos,
        over_cliff: bool,
    ) -> Option<&[usize]> {
        let bit = domain_pass_bit(MoveDomain::Land, over_cliff);
        let view = self
            .static_classic_costs
            .entry(bit)
            .or_insert_with(|| grid.classic_cost_view(bit));
        let mut request = ClassicPathRequest {
            start,
            goal,
            ..Default::default()
        };
        self.direct_path.clear();
        self.direct_path.push(view.index(start)?);
        loop {
            let segment = self.classic.solve(view, &request);
            self.direct_path
                .extend(segment.waypoints.iter().filter_map(|&p| view.index(p)));
            if segment.reached {
                return Some(&self.direct_path);
            }
            if segment.waypoints.len() < 120 || self.direct_path.len() >= grid.tile_count() {
                return None;
            }
            let &[.., prev, next] = segment.waypoints.as_slice() else {
                return None;
            };
            request.start = next;
            request.heading = crate::fast_math::vec_angle(
                next.to_world_center(grid.tile_size) - prev.to_world_center(grid.tile_size),
            );
        }
    }

    fn next_gen(&mut self) -> u32 {
        self.current_gen = self.current_gen.wrapping_add(1);
        if self.current_gen == 0 {
            self.seen_gen.fill(0);
            self.current_gen = 1;
        }
        self.current_gen
    }
}

/// Compact query parameters passed to internal route scoring helpers.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) struct RouteQuery {
    pub(crate) domain: MoveDomain,
    pub(crate) team: TeamId,
    pub(crate) start: TilePos,
    pub(crate) goal: TilePos,
    pub(crate) over_cliff: bool,
}

/// Resolves a route endpoint tile index: returns it directly if passable, or if blocked solely
/// by a dynamic building on passable terrain (e.g. a unit emerging from a factory or overlapping
/// a Command Center footprint), snaps to the nearest passable tile within radius 4 toward
/// `prefer_toward`.
fn resolve_building_overlap_endpoint(
    grid: &TerrainGrid,
    tile: TilePos,
    prefer_toward: TilePos,
    domain: MoveDomain,
    over_cliff: bool,
) -> Option<usize> {
    let idx = grid.tile_index(tile)?;
    if grid.is_passable_idx_ext(idx, domain, over_cliff) {
        return Some(idx);
    }
    if domain == MoveDomain::Air
        || !grid.is_building_blocked_idx(idx)
        || !grid.is_terrain_passable_idx_ext(idx, domain, over_cliff)
    {
        return None;
    }
    for r in 1..=4_i32 {
        let mut best: Option<(i64, usize)> = None;
        for dy in -r..=r {
            for dx in -r..=r {
                if dx.abs().max(dy.abs()) != r {
                    continue;
                }
                let cand = TilePos::new(tile.x + dx, tile.y + dy);
                let Some(c_idx) = grid.tile_index(cand) else {
                    continue;
                };
                if !grid.is_passable_idx_ext(c_idx, domain, over_cliff) {
                    continue;
                }
                let tx = i64::from(cand.x - prefer_toward.x);
                let ty = i64::from(cand.y - prefer_toward.y);
                let score = tx * tx + ty * ty;
                if best.is_none_or(|(b_score, _)| score < b_score) {
                    best = Some((score, c_idx));
                }
            }
        }
        if let Some((_, best_idx)) = best {
            return Some(best_idx);
        }
    }
    None
}

/// Evaluates `[Direct, SafeFlank, StageEscort, HoldSafe]` candidate routes from `query.start`
/// to `query.goal`.
#[must_use]
pub(crate) fn score_candidate_routes(
    grid: &TerrainGrid,
    danger: &DangerMapStore,
    scratch: &mut RouteScratch,
    query: RouteQuery,
) -> [RouteCandidate; 4] {
    scratch.flank_path.clear();
    let Some(start_idx) = resolve_building_overlap_endpoint(
        grid,
        query.start,
        query.goal,
        query.domain,
        query.over_cliff,
    ) else {
        return all_unreachable();
    };

    let hold_safe = evaluate_hold_safe(
        grid,
        danger,
        scratch,
        query.domain,
        query.over_cliff,
        query.team,
        start_idx,
    );

    let Some(goal_idx) = resolve_building_overlap_endpoint(
        grid,
        query.goal,
        query.start,
        query.domain,
        query.over_cliff,
    ) else {
        return unreachable_except_hold(hold_safe);
    };

    if start_idx == goal_idx {
        return score_trivial_same_tile(grid, danger, scratch, query, start_idx, hold_safe);
    }

    let direct_found = trace_route_path(
        grid,
        danger,
        scratch,
        query.domain,
        query.over_cliff,
        query.team,
        start_idx,
        goal_idx,
        RoutePolicy::Direct,
        0,
        PathTarget::Direct,
    );
    if !direct_found {
        return unreachable_except_hold(hold_safe);
    }

    let direct = summarize_path(
        grid,
        danger,
        query.domain,
        query.over_cliff,
        query.team,
        RoutePolicy::Direct,
        &scratch.direct_path,
    );

    let safe_flank =
        score_safe_flank_candidate(grid, danger, scratch, query, start_idx, goal_idx, direct);

    let stage_escort = evaluate_stage_escort(
        grid,
        danger,
        scratch,
        query.domain,
        query.over_cliff,
        query.team,
        start_idx,
        goal_idx,
        direct.sum_threat,
    );

    [direct, safe_flank, stage_escort, hold_safe]
}

const fn all_unreachable() -> [RouteCandidate; 4] {
    [
        RouteCandidate::unreachable(RoutePolicy::Direct),
        RouteCandidate::unreachable(RoutePolicy::SafeFlank),
        RouteCandidate::unreachable(RoutePolicy::StageEscort),
        RouteCandidate::unreachable(RoutePolicy::HoldSafe),
    ]
}

const fn unreachable_except_hold(hold_safe: RouteCandidate) -> [RouteCandidate; 4] {
    [
        RouteCandidate::unreachable(RoutePolicy::Direct),
        RouteCandidate::unreachable(RoutePolicy::SafeFlank),
        RouteCandidate::unreachable(RoutePolicy::StageEscort),
        hold_safe,
    ]
}

fn score_trivial_same_tile(
    grid: &TerrainGrid,
    danger: &DangerMapStore,
    scratch: &mut RouteScratch,
    query: RouteQuery,
    start_idx: usize,
    hold_safe: RouteCandidate,
) -> [RouteCandidate; 4] {
    scratch.direct_path.clear();
    scratch.direct_path.push(start_idx);
    let direct = summarize_path(
        grid,
        danger,
        query.domain,
        query.over_cliff,
        query.team,
        RoutePolicy::Direct,
        &scratch.direct_path,
    );
    let safe_flank = RouteCandidate {
        policy: RoutePolicy::SafeFlank,
        ..direct
    };
    let stage_escort = RouteCandidate {
        policy: RoutePolicy::StageEscort,
        ..direct
    };
    [direct, safe_flank, stage_escort, hold_safe]
}

#[allow(clippy::too_many_arguments)]
fn score_safe_flank_candidate(
    grid: &TerrainGrid,
    danger: &DangerMapStore,
    scratch: &mut RouteScratch,
    query: RouteQuery,
    start_idx: usize,
    goal_idx: usize,
    direct: RouteCandidate,
) -> RouteCandidate {
    scratch.flank_path.clear();
    if direct.sum_threat == 0 || !danger.has_any_threat(query.team, query.domain) {
        return RouteCandidate {
            policy: RoutePolicy::SafeFlank,
            ..direct
        };
    }

    let flank_found = trace_route_path(
        grid,
        danger,
        scratch,
        query.domain,
        query.over_cliff,
        query.team,
        start_idx,
        goal_idx,
        RoutePolicy::SafeFlank,
        SAFE_FLANK_DANGER_WEIGHT,
        PathTarget::Flank,
    );
    if flank_found {
        summarize_path(
            grid,
            danger,
            query.domain,
            query.over_cliff,
            query.team,
            RoutePolicy::SafeFlank,
            &scratch.flank_path,
        )
    } else {
        RouteCandidate::unreachable(RoutePolicy::SafeFlank)
    }
}

/// Fast `0 ms` check: returns `true` iff the shortest direct path for `(domain, team)`
/// from `start` to `goal` crosses any tile with positive threat.
#[must_use]
pub(crate) fn has_threat_on_direct_path(
    grid: &TerrainGrid,
    danger: &DangerMapStore,
    scratch: &mut RouteScratch,
    query: RouteQuery,
) -> bool {
    if !danger.has_any_threat(query.team, query.domain) {
        return false;
    }

    let Some(start_idx) = resolve_building_overlap_endpoint(
        grid,
        query.start,
        query.goal,
        query.domain,
        query.over_cliff,
    ) else {
        return false;
    };
    let Some(goal_idx) = resolve_building_overlap_endpoint(
        grid,
        query.goal,
        query.start,
        query.domain,
        query.over_cliff,
    ) else {
        return false;
    };
    let start_tile = grid.tile_from_idx(start_idx);
    let goal_tile = grid.tile_from_idx(goal_idx);

    let dx = start_tile.x.abs_diff(goal_tile.x);
    let dy = start_tile.y.abs_diff(goal_tile.y);
    // An unobstructed straight-line scan is identical to the octile direct route
    // only along axis-aligned or exact 45-degree lines where the shortest octile
    // path is unique; other slopes fall through to the exact direct solver.
    if query.domain != MoveDomain::Land && (dx == 0 || dy == 0 || dx == dy) {
        match scan_straight_line_threat(
            grid,
            danger,
            query.domain,
            query.over_cliff,
            query.team,
            start_tile,
            goal_tile,
        ) {
            LineScanResult::ClearNoObstacles => return false,
            LineScanResult::ThreatHitNoObstacles => return true,
            LineScanResult::BlockedByTerrain => {}
        }
    }

    let found = trace_route_path(
        grid,
        danger,
        scratch,
        query.domain,
        query.over_cliff,
        query.team,
        start_idx,
        goal_idx,
        RoutePolicy::Direct,
        0,
        PathTarget::Direct,
    );
    if !found {
        return false;
    }

    scratch.direct_path.iter().any(|&idx| {
        let terrain = grid.terrain_at_idx(idx);
        danger.threat_at_idx(query.team, idx, query.domain, terrain) > 0
    })
}

#[derive(Copy, Clone, Eq, PartialEq)]
enum PathTarget {
    Direct,
    Flank,
    Aux,
}

#[derive(Copy, Clone, Eq, PartialEq)]
enum LineScanResult {
    ClearNoObstacles,
    ThreatHitNoObstacles,
    BlockedByTerrain,
}

fn scan_straight_line_threat(
    grid: &TerrainGrid,
    danger: &DangerMapStore,
    domain: MoveDomain,
    over_cliff: bool,
    team: TeamId,
    start: TilePos,
    goal: TilePos,
) -> LineScanResult {
    let mut x0 = start.x;
    let mut y0 = start.y;
    let x1 = goal.x;
    let y1 = goal.y;

    let dx = (x1 - x0).abs();
    let dy = -(y1 - y0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;
    let mut saw_threat = false;

    loop {
        let Some(idx) = grid.tile_index(TilePos::new(x0, y0)) else {
            return LineScanResult::BlockedByTerrain;
        };
        let terrain = grid.terrain_at_idx(idx);
        if !grid.is_passable_idx_ext(idx, domain, over_cliff) {
            return LineScanResult::BlockedByTerrain;
        }
        // If terrain carries extra pathing cost (e.g. small-rock), the optimal route may curve.
        if domain != MoveDomain::Air
            && grid.tile_cost_ext(idx, domain, over_cliff) != BASE_MOVE_COST
        {
            return LineScanResult::BlockedByTerrain;
        }
        if danger.threat_at_idx(team, idx, domain, terrain) > 0 {
            saw_threat = true;
        }
        if x0 == x1 && y0 == y1 {
            break;
        }
        let e2 = err.saturating_mul(2);
        let step_x = e2 >= dy;
        let step_y = e2 <= dx;
        if step_x && step_y && domain != MoveDomain::Air {
            // Check corner tiles for diagonal step.
            let c1_ok = grid
                .tile_index(TilePos::new(x0 + sx, y0))
                .is_some_and(|i| grid.is_passable_idx_ext(i, domain, over_cliff));
            let c2_ok = grid
                .tile_index(TilePos::new(x0, y0 + sy))
                .is_some_and(|i| grid.is_passable_idx_ext(i, domain, over_cliff));
            if !c1_ok || !c2_ok {
                return LineScanResult::BlockedByTerrain;
            }
        }
        if step_x {
            err += dy;
            x0 += sx;
        }
        if step_y {
            err += dx;
            y0 += sy;
        }
    }

    if saw_threat {
        LineScanResult::ThreatHitNoObstacles
    } else {
        LineScanResult::ClearNoObstacles
    }
}

#[allow(clippy::too_many_arguments)]
fn trace_route_path(
    grid: &TerrainGrid,
    danger: &DangerMapStore,
    scratch: &mut RouteScratch,
    domain: MoveDomain,
    over_cliff: bool,
    team: TeamId,
    start_idx: usize,
    goal_idx: usize,
    policy: RoutePolicy,
    danger_weight: u32,
    target: PathTarget,
) -> bool {
    let goal_tile = grid.tile_from_idx(goal_idx);
    if policy.is_direct() && domain == MoveDomain::Land {
        return scratch
            .trace_land(grid, grid.tile_from_idx(start_idx), goal_tile, over_cliff)
            .is_some();
    }

    run_astar(
        grid,
        danger,
        scratch,
        domain,
        over_cliff,
        team,
        start_idx,
        goal_idx,
        danger_weight,
        target,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_astar(
    grid: &TerrainGrid,
    danger: &DangerMapStore,
    scratch: &mut RouteScratch,
    domain: MoveDomain,
    over_cliff: bool,
    team: TeamId,
    start_idx: usize,
    goal_idx: usize,
    danger_weight: u32,
    target: PathTarget,
) -> bool {
    let w = grid.width;
    let goal_col = goal_idx % w;
    let goal_row = goal_idx / w;

    let epoch = scratch.next_gen();
    scratch.heap.clear();
    if let Some(slot) = scratch.seen_gen.get_mut(start_idx) {
        *slot = epoch;
    }
    if let Some(slot) = scratch.g_score.get_mut(start_idx) {
        *slot = 0;
    }
    if let Some(slot) = scratch.parent.get_mut(start_idx) {
        *slot = u32::MAX;
    }

    let min_step = u32::from(BASE_MOVE_COST);
    let start_h = octile_heuristic(start_idx % w, start_idx / w, goal_col, goal_row, min_step);
    if let Ok(start_u32) = u32::try_from(start_idx) {
        scratch.heap.push(Reverse((start_h, start_u32, 0)));
    }

    let mut reached = false;
    while let Some(Reverse((_, cur_u32, queued_g))) = scratch.heap.pop() {
        let cur = cur_u32 as usize;
        // A better path may have superseded this entry since it was queued.
        // Keep f-score and tile index as the first two keys for stable tie breaking.
        if scratch.g_score[cur] != queued_g {
            continue;
        }
        if cur == goal_idx {
            reached = true;
            break;
        }
        relax_astar_neighbors(
            grid,
            danger,
            scratch,
            domain,
            over_cliff,
            team,
            cur,
            cur_u32,
            goal_col,
            goal_row,
            min_step,
            danger_weight,
            epoch,
        );
    }

    if !reached {
        return false;
    }

    reconstruct_astar_path(grid.tile_count(), scratch, start_idx, goal_idx, target)
}

#[allow(clippy::too_many_arguments)]
fn relax_astar_neighbors(
    grid: &TerrainGrid,
    danger: &DangerMapStore,
    scratch: &mut RouteScratch,
    domain: MoveDomain,
    over_cliff: bool,
    team: TeamId,
    cur: usize,
    cur_u32: u32,
    goal_col: usize,
    goal_row: usize,
    min_step: u32,
    danger_weight: u32,
    epoch: u32,
) {
    let w = grid.width;
    let h = grid.height;
    let cur_g = scratch.g_score.get(cur).copied().unwrap_or(u32::MAX);
    let cx = cur % w;
    let cy = cur / w;

    for &(dx, dy, is_diag) in &NEIGHBORS_8 {
        let Some((nx, ny)) = offset_coords(cx, cy, dx, dy, w, h) else {
            continue;
        };
        let nidx = ny * w + nx;
        let prev_seen = scratch.seen_gen.get(nidx).copied().unwrap_or(0);
        let prev_g = if prev_seen == epoch {
            scratch.g_score.get(nidx).copied().unwrap_or(u32::MAX)
        } else {
            u32::MAX
        };

        // Every edge has non-negative cost. Previously cheaper neighbours
        // cannot improve, even before terrain and exposure are considered.
        if prev_g <= cur_g {
            continue;
        }
        if !grid.is_passable_idx_ext(nidx, domain, over_cliff) {
            continue;
        }
        if is_diag && domain != MoveDomain::Air {
            let c1 = cy * w + nx;
            let c2 = ny * w + cx;
            if !grid.is_passable_idx_ext(c1, domain, over_cliff)
                || !grid.is_passable_idx_ext(c2, domain, over_cliff)
            {
                continue;
            }
        }

        let n_terrain = grid.terrain_at_idx(nidx);
        let step_terrain = grid.step_move_cost_ext(nidx, domain, over_cliff, is_diag);
        let step_danger = if danger_weight > 0 {
            u32::from(danger.threat_at_idx(team, nidx, domain, n_terrain))
                .saturating_mul(danger_weight)
        } else {
            0
        };

        let tentative_g = cur_g
            .saturating_add(step_terrain)
            .saturating_add(step_danger)
            .min(u32::MAX - 1);

        if tentative_g < prev_g {
            if let Some(slot) = scratch.seen_gen.get_mut(nidx) {
                *slot = epoch;
            }
            if let Some(slot) = scratch.g_score.get_mut(nidx) {
                *slot = tentative_g;
            }
            if let Some(slot) = scratch.parent.get_mut(nidx) {
                *slot = cur_u32;
            }
            let h_val = octile_heuristic(nx, ny, goal_col, goal_row, min_step);
            let f_val = tentative_g.saturating_add(h_val);
            if let Ok(n_u32) = u32::try_from(nidx) {
                scratch.heap.push(Reverse((f_val, n_u32, tentative_g)));
            }
        }
    }
}

fn reconstruct_astar_path(
    max_len: usize,
    scratch: &mut RouteScratch,
    start_idx: usize,
    goal_idx: usize,
    target: PathTarget,
) -> bool {
    let out = match target {
        PathTarget::Direct => &mut scratch.direct_path,
        PathTarget::Flank => &mut scratch.flank_path,
        PathTarget::Aux => &mut scratch.aux_path,
    };
    out.clear();

    let mut cur = goal_idx;
    for _ in 0..max_len {
        out.push(cur);
        if cur == start_idx {
            break;
        }
        let p = scratch.parent.get(cur).copied().unwrap_or(u32::MAX);
        if p == u32::MAX {
            return false;
        }
        cur = p as usize;
    }
    out.reverse();
    out.first().copied() == Some(start_idx)
}

#[allow(clippy::too_many_arguments)]
fn evaluate_stage_escort(
    grid: &TerrainGrid,
    danger: &DangerMapStore,
    scratch: &mut RouteScratch,
    domain: MoveDomain,
    over_cliff: bool,
    team: TeamId,
    start_idx: usize,
    goal_idx: usize,
    direct_sum_threat: u32,
) -> RouteCandidate {
    if direct_sum_threat == 0 {
        return summarize_path(
            grid,
            danger,
            domain,
            over_cliff,
            team,
            RoutePolicy::StageEscort,
            &scratch.direct_path,
        );
    }

    // Match `build_flowfield(StageEscort)`: when the goal itself is safe, route around
    // mid-route threats to the goal with `STAGE_ESCORT_DANGER_WEIGHT`; only stage on the
    // safe perimeter when the goal itself sits inside threat.
    let goal_threat = danger.threat_at_idx(team, goal_idx, domain, grid.terrain_at_idx(goal_idx));
    if goal_threat == 0 {
        if run_astar(
            grid,
            danger,
            scratch,
            domain,
            over_cliff,
            team,
            start_idx,
            goal_idx,
            STAGE_ESCORT_DANGER_WEIGHT,
            PathTarget::Aux,
        ) {
            return summarize_path(
                grid,
                danger,
                domain,
                over_cliff,
                team,
                RoutePolicy::StageEscort,
                &scratch.aux_path,
            );
        }
        return RouteCandidate::unreachable(RoutePolicy::StageEscort);
    }

    // Goal is threatened: walk along the direct approach and stop at the last safe tile
    // before entering threat.
    let mut stop_len = 0_usize;
    for (i, &idx) in scratch.direct_path.iter().enumerate() {
        let threat = danger.threat_at_idx(team, idx, domain, grid.terrain_at_idx(idx));
        if threat > 0 {
            break;
        }
        stop_len = i + 1;
    }

    if stop_len > 0 {
        let prefix = scratch.direct_path.get(..stop_len).unwrap_or(&[]);
        return summarize_path(
            grid,
            danger,
            domain,
            over_cliff,
            team,
            RoutePolicy::StageEscort,
            prefix,
        );
    }

    // Start tile itself is threatened: stage at the first safe tile along the flank path.
    if !scratch.flank_path.is_empty() {
        let mut safe_prefix_len = scratch.flank_path.len();
        for (i, &idx) in scratch.flank_path.iter().enumerate() {
            if danger.threat_at_idx(team, idx, domain, grid.terrain_at_idx(idx)) == 0 {
                safe_prefix_len = i + 1;
                break;
            }
        }
        let prefix = scratch.flank_path.get(..safe_prefix_len).unwrap_or(&[]);
        return summarize_path(
            grid,
            danger,
            domain,
            over_cliff,
            team,
            RoutePolicy::StageEscort,
            prefix,
        );
    }

    summarize_path(
        grid,
        danger,
        domain,
        over_cliff,
        team,
        RoutePolicy::StageEscort,
        &scratch.direct_path,
    )
}

fn evaluate_hold_safe(
    grid: &TerrainGrid,
    danger: &DangerMapStore,
    scratch: &mut RouteScratch,
    domain: MoveDomain,
    over_cliff: bool,
    team: TeamId,
    start_idx: usize,
) -> RouteCandidate {
    let start_threat =
        danger.threat_at_idx(team, start_idx, domain, grid.terrain_at_idx(start_idx));
    if start_threat == 0 {
        scratch.aux_path.clear();
        scratch.aux_path.push(start_idx);
        return summarize_path(
            grid,
            danger,
            domain,
            over_cliff,
            team,
            RoutePolicy::HoldSafe,
            &scratch.aux_path,
        );
    }

    // Bounded local BFS (radius <= 16 tiles) to step to the safest nearby passable tile.
    let (w, h) = (grid.width, grid.height);
    let epoch = scratch.next_gen();
    scratch.bfs_queue.clear();
    if let Some(slot) = scratch.seen_gen.get_mut(start_idx) {
        *slot = epoch;
    }
    if let Some(slot) = scratch.parent.get_mut(start_idx) {
        *slot = u32::MAX;
    }
    scratch.bfs_queue.push_back((start_idx, 0));

    let (mut best_idx, mut best_threat, mut best_depth) = (start_idx, start_threat, 0_u16);
    while let Some((cur, depth)) = scratch.bfs_queue.pop_front() {
        if depth >= 16 {
            continue;
        }
        let (cx, cy) = (cur % w, cur / w);
        let cur_u32 = u32::try_from(cur).unwrap_or(u32::MAX);
        for &(dx, dy, is_diag) in &NEIGHBORS_8 {
            let Some((nx, ny)) = offset_coords(cx, cy, dx, dy, w, h) else {
                continue;
            };
            let nidx = ny * w + nx;
            if scratch.seen_gen.get(nidx).copied().unwrap_or(0) == epoch
                || !grid.is_passable_idx_ext(nidx, domain, over_cliff)
            {
                continue;
            }
            if is_diag
                && domain != MoveDomain::Air
                && (!grid.is_passable_idx_ext(cy * w + nx, domain, over_cliff)
                    || !grid.is_passable_idx_ext(ny * w + cx, domain, over_cliff))
            {
                continue;
            }
            if let Some(slot) = scratch.seen_gen.get_mut(nidx) {
                *slot = epoch;
            }
            if let Some(slot) = scratch.parent.get_mut(nidx) {
                *slot = cur_u32;
            }
            let next_depth = depth.saturating_add(1);
            let t = danger.threat_at_idx(team, nidx, domain, grid.terrain_at_idx(nidx));
            if t < best_threat || (t == best_threat && next_depth < best_depth) {
                (best_threat, best_depth, best_idx) = (t, next_depth, nidx);
                if best_threat == 0 {
                    break;
                }
            }
            scratch.bfs_queue.push_back((nidx, next_depth));
        }
        if best_threat == 0 {
            break;
        }
    }

    scratch.aux_path.clear();
    let mut cur = best_idx;
    for _ in 0..32 {
        scratch.aux_path.push(cur);
        if cur == start_idx {
            break;
        }
        let p = scratch.parent.get(cur).copied().unwrap_or(u32::MAX);
        if p == u32::MAX {
            break;
        }
        cur = p as usize;
    }
    scratch.aux_path.reverse();

    summarize_path(
        grid,
        danger,
        domain,
        over_cliff,
        team,
        RoutePolicy::HoldSafe,
        &scratch.aux_path,
    )
}

#[must_use]
fn summarize_path(
    grid: &TerrainGrid,
    danger: &DangerMapStore,
    domain: MoveDomain,
    over_cliff: bool,
    team: TeamId,
    policy: RoutePolicy,
    path: &[usize],
) -> RouteCandidate {
    if path.is_empty() {
        return RouteCandidate::unreachable(policy);
    }

    let w = grid.width;
    let mut total_terrain_cost: u32 = 0;
    let mut max_threat: u32 = 0;
    let mut sum_threat: u32 = 0;
    let mut aa_exposure: u32 = 0;
    let mut max_blocked: u32 = 0;
    let mut sum_blocked: u32 = 0;

    for (i, &idx) in path.iter().enumerate() {
        let terrain = grid.terrain_at_idx(idx);
        let threat = u32::from(danger.threat_at_idx(team, idx, domain, terrain));
        if threat > max_threat {
            max_threat = threat;
        }
        sum_threat = sum_threat.saturating_add(threat);
        aa_exposure = aa_exposure.saturating_add(u32::from(danger.air_threat_at_idx(team, idx)));

        let blocked = count_blocked_neighbors(grid, idx, domain, over_cliff);
        if blocked > max_blocked {
            max_blocked = blocked;
        }
        sum_blocked = sum_blocked.saturating_add(blocked);

        if i > 0
            && let Some(&prev) = path.get(i - 1)
        {
            let px = prev % w;
            let py = prev / w;
            let cx = idx % w;
            let cy = idx / w;
            let is_diag = px != cx && py != cy;
            let base = u32::from(grid.terrain_speed_cost_ext(idx, domain, over_cliff));
            let step = if is_diag {
                (base.saturating_mul(14)) / 10
            } else {
                base
            };
            total_terrain_cost = total_terrain_cost.saturating_add(step);
        }
    }

    // Nominal 60 Hz ETA at ~4 tiles/sec (15 ticks per cardinal base-10 tile = cost * 3 / 2).
    let eta_ticks = total_terrain_cost.saturating_mul(3) / 2;

    // Choke score in [0, 1000]: combines peak constriction (60%) and average constriction (40%).
    let len_u32 = u32::try_from(path.len()).unwrap_or(1).max(1);
    let peak_part = max_blocked.saturating_mul(600) / 8;
    let avg_part = sum_blocked.saturating_mul(400) / (len_u32.saturating_mul(8));
    let choke_score = u16::try_from(peak_part.saturating_add(avg_part).min(1_000)).unwrap_or(1_000);

    RouteCandidate {
        policy,
        eta_ticks,
        max_threat,
        sum_threat,
        aa_exposure,
        choke_score,
        reachable: true,
    }
}

#[must_use]
fn count_blocked_neighbors(
    grid: &TerrainGrid,
    idx: usize,
    domain: MoveDomain,
    over_cliff: bool,
) -> u32 {
    if domain == MoveDomain::Air {
        return 0;
    }
    let w = grid.width;
    let h = grid.height;
    let x = idx % w;
    let y = idx / w;
    let mut blocked = 0_u32;
    for &(dx, dy, _) in &NEIGHBORS_8 {
        match offset_coords(x, y, dx, dy, w, h) {
            Some((nx, ny)) if grid.is_passable_idx_ext(ny * w + nx, domain, over_cliff) => {}
            _ => blocked = blocked.saturating_add(1),
        }
    }
    blocked
}

#[must_use]
fn octile_heuristic(x: usize, y: usize, gx: usize, gy: usize, min_step: u32) -> u32 {
    let dx = u32::try_from(x.abs_diff(gx)).unwrap_or(u32::MAX);
    let dy = u32::try_from(y.abs_diff(gy)).unwrap_or(u32::MAX);
    let major = dx.max(dy);
    let minor = dx.min(dy);
    // Match the integer octile step costs (`10` cardinal, `14` diagonal).
    let diagonal = min_step * 14 / 10;
    major
        .saturating_mul(min_step)
        .saturating_add(minor.saturating_mul(diagonal - min_step))
}

#[cfg(test)]
mod tests {
    use rw_types::{MoveDomain, RoutePolicy, TeamId, TerrainKind, TilePos};

    use super::*;
    use crate::{
        map::MapData,
        pathing::{TerrainGrid, danger_map::ThreatSource},
    };

    #[test]
    fn failed_safe_flank_clears_stale_flank_path_and_clamps_extreme_threat() {
        let mut map = MapData::flat_industrial(16, 16);
        for y in 0..16_i32 {
            let _ = map.set_tile(TilePos::new(8, y), TerrainKind::DeepWater);
        }
        let grid = TerrainGrid::from_map(&map);
        let mut danger = DangerMapStore::new(16, 16);
        let huge = ThreatSource {
            pos: TilePos::new(4, 8),
            radius_tiles: 12,
            ground_dps: u16::MAX,
            air_dps: u16::MAX,
            naval_dps: u16::MAX,
        };
        let _ = danger.update(TeamId(0), &[huge], &[]);
        let mut scratch = RouteScratch::new(16 * 16);
        scratch.flank_path.push(0);

        let blocked = score_candidate_routes(
            &grid,
            &danger,
            &mut scratch,
            RouteQuery {
                domain: MoveDomain::Land,
                over_cliff: false,
                team: TeamId(0),
                start: TilePos::new(2, 8),
                goal: TilePos::new(13, 8),
            },
        );
        assert!(
            scratch.flank_path.is_empty(),
            "P2CM-052: unreachable SafeFlank must clear stale scratch.flank_path"
        );
        assert!(
            !blocked
                .iter()
                .find(|c| c.policy == RoutePolicy::SafeFlank)
                .is_some_and(|c| c.reachable)
        );

        // Reachable path inside saturated u16::MAX threat must not collide with UNVISITED sentinel.
        let reachable = score_candidate_routes(
            &grid,
            &danger,
            &mut scratch,
            RouteQuery {
                domain: MoveDomain::Land,
                over_cliff: false,
                team: TeamId(0),
                start: TilePos::new(1, 8),
                goal: TilePos::new(6, 8),
            },
        );
        assert!(
            reachable
                .iter()
                .find(|c| c.policy == RoutePolicy::SafeFlank)
                .is_some_and(|c| c.reachable)
        );
    }
}
