//! Synchronous, heading-aware grid search with deterministic tie ordering.

use rw_types::{AngleFx, Fixed, TilePos, Vec2Fx};

use super::flowfield::offset_coords;
pub use super::grid::ClassicCostView;

const DIRECTIONS: [(i32, i32); 8] = [
    (1, 0),
    (1, 1),
    (0, 1),
    (-1, 1),
    (-1, 0),
    (-1, -1),
    (0, -1),
    (1, -1),
];
const FORWARD_POPS: usize = 400;
pub(crate) const MAX_WAYPOINTS: usize = 120;

/// Default requests face east and require an exact tile match.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClassicPathRequest {
    pub start: TilePos,
    pub goal: TilePos,
    /// Rounded to the nearest eighth of a turn, clockwise from east.
    pub heading: AngleFx,
    /// Optional explicit initial sector (`0..8`) preserving signed-angle sector asymmetry (`M04`).
    pub start_sector: Option<u8>,
    /// Accept any tile within this Chebyshev distance of the original goal.
    pub goal_radius: u16,
    /// Allow backing up without first turning around.
    pub allow_reverse_start: bool,
    /// Multiply the ordinary clearance penalty by seven.
    pub avoid_low_clearance: bool,
    /// An optional extra 100 cost on tiles at or below this clearance (zero disables).
    pub clearance_threshold: u8,
}

/// Converts a signed heading angle in degrees into an initial 8-way pathing sector (`0..8`),
/// preserving signed truncation asymmetry (`-90 -> 7`, `+270 -> 6`, `-180 -> 5`, `+180 -> 4`).
#[must_use]
pub fn signed_heading_sector(deg: f32) -> u8 {
    if deg.is_nan() {
        return 0;
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "signed-heading sector intentionally truncates toward zero"
    )]
    let mut sector = ((deg / 360.0_f32) * 8.0_f32 + 0.5_f32) as i32;
    for _ in 0..2 {
        if sector < 0 {
            sector += 8;
        }
    }
    for _ in 0..2 {
        if sector > 7 {
            sector -= 8;
        }
    }
    u8::try_from(sector).ok().filter(|&s| s <= 7).unwrap_or(0)
}

/// A route segment in traversal order. A partial route can end at a substitute
/// destination, the closest visited tile, or the waypoint limit.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ClassicPathResult {
    /// Excludes the start except when the route consists of a single tile.
    pub waypoints: Vec<TilePos>,
    /// The segment ends within the requested goal radius.
    pub reached: bool,
    /// Whether the returned route hit the 120-waypoint active prefix cap (`M21`).
    pub truncated: bool,
    /// Open-list pop attempts, including empty lists.
    pub pops: usize,
}

impl ClassicPathResult {
    /// Projects tile centers to world space, preserving an exact in-tile target
    /// only when the route was not truncated and its final waypoint occupies the goal tile.
    pub fn world_waypoints(
        &self,
        tile_size: Fixed,
        target: Vec2Fx,
    ) -> impl Iterator<Item = Vec2Fx> {
        let goal = TilePos::from_world(target, tile_size);
        let truncated = self.truncated;
        self.waypoints.iter().enumerate().map(move |(i, &tile)| {
            if !truncated && i + 1 == self.waypoints.len() && tile == goal {
                target
            } else {
                tile.to_world_center(tile_size)
            }
        })
    }
}

#[derive(Clone, Debug, Default)]
struct ClassicOpenList {
    minimum: Option<u64>,
    bucket: Vec<(u64, usize)>,
    overflow: Vec<(u64, usize)>,
}

impl ClassicOpenList {
    fn clear(&mut self) {
        self.minimum = None;
        self.bucket.clear();
        self.overflow.clear();
    }

    fn push(&mut self, score: u64, idx: usize) {
        if self.minimum.is_none_or(|min| score < min) {
            self.overflow.append(&mut self.bucket);
            self.minimum = Some(score);
        }
        if self.minimum == Some(score) {
            self.bucket.push((score, idx));
        } else {
            self.overflow.push((score, idx));
        }
    }

    fn pop(&mut self) -> Option<usize> {
        if self.bucket.is_empty() {
            self.minimum = self.overflow.iter().map(|entry| entry.0).min();
            let minimum = self.minimum?;
            // Swap removal also determines tie order in subsequent refills.
            for i in (0..self.overflow.len()).rev() {
                if self.overflow[i].0 == minimum {
                    self.bucket.push(self.overflow.swap_remove(i));
                }
            }
        }
        self.bucket.pop().map(|entry| entry.1)
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Node {
    cost: u64,
    generation: u32,
    heading: u8,
    closed: bool,
}

#[derive(Clone, Debug, Default)]
struct Frontier {
    nodes: Vec<Node>,
    generation: u32,
    open: ClassicOpenList,
    target: usize,
}

fn turn_cost(from: u8, to: u8, reverse: bool) -> u64 {
    let delta = from.abs_diff(to);
    let steps = usize::from(delta.min(8 - delta));
    if reverse {
        [0, 4, 21, 4, 0][steps]
    } else {
        [0, 4, 21, 25, 25][steps]
    }
}

impl Frontier {
    fn reset(&mut self, view: &ClassicCostView, start: usize, target: usize, heading: u8) {
        if self.generation == u32::MAX {
            self.nodes.clear();
            self.generation = 0;
        }
        self.generation += 1;
        self.nodes.resize(view.costs.len(), Node::default());
        self.open.clear();
        self.target = target;
        self.visit(view.width, start, heading, 0);
    }

    fn visit(&mut self, width: usize, idx: usize, heading: u8, cost: u64) {
        self.nodes[idx] = Node {
            cost,
            generation: self.generation,
            heading,
            closed: false,
        };
        let dx = (idx % width).abs_diff(self.target % width) as u64;
        let dy = (idx / width).abs_diff(self.target / width) as u64;
        self.open.push(cost + 11 * dx.max(dy) + 4 * dx.min(dy), idx);
    }

    fn closed(&self, idx: usize) -> bool {
        let node = self.nodes[idx];
        node.generation == self.generation && node.closed
    }

    fn expand(
        &mut self,
        view: &ClassicCostView,
        req: &ClassicPathRequest,
        idx: usize,
        forward: bool,
    ) {
        // Duplicate entries still consume a pop and expand using the best known cost.
        self.nodes[idx].closed = true;
        let node = self.nodes[idx];
        let seed = node.cost == 0;
        let span = if view.clearance_map[idx] <= 1 { 2 } else { 1 };
        let center = node.heading + 8;
        let directions = if seed {
            0..8
        } else {
            center - span..center + span + 1
        };
        let (x, y) = (idx % view.width, idx / view.width);
        for direction in directions {
            let heading = direction & 7;
            let (dx, dy) = DIRECTIONS[usize::from(heading)];
            let Some((nx, ny)) = offset_coords(x, y, dx, dy, view.width, view.height) else {
                continue;
            };
            let next = ny * view.width + nx;
            let Some(tile_cost) = view.costs[next] else {
                continue;
            };
            if self.closed(next) {
                continue;
            }
            let diagonal = dx != 0 && dy != 0;
            if diagonal
                && (view.costs[y * view.width + nx].is_none()
                    || view.costs[ny * view.width + x].is_none())
            {
                continue;
            }
            let mut cost = node.cost + if diagonal { 15 } else { 11 } + u64::from(tile_cost);
            if !seed || forward {
                cost += turn_cost(node.heading, heading, seed && req.allow_reverse_start);
            }
            let clearance = view.clearance_map[next];
            cost += u64::from(4 - clearance) * if req.avoid_low_clearance { 7 } else { 1 };
            if req.clearance_threshold > 0 && clearance <= req.clearance_threshold {
                cost += 100;
            }
            let previous = self.nodes[next];
            if previous.generation != self.generation || cost < previous.cost {
                self.visit(view.width, next, heading, cost);
            }
        }
    }

    fn trace(&self, view: &ClassicCostView, from: usize) -> impl Iterator<Item = TilePos> {
        std::iter::successors(Some(from), move |&idx| {
            let node = self.nodes[idx];
            if node.cost == 0 {
                return None;
            }
            let (dx, dy) = DIRECTIONS[usize::from(node.heading)];
            let tile = view.tile(idx);
            view.index(TilePos::new(tile.x - dx, tile.y - dy))
        })
        .map(|idx| view.tile(idx))
    }
}

/// Reusable per-search scratch. Each frontier retains its allocations between solves.
#[derive(Clone, Debug, Default)]
pub struct ClassicPathSolver {
    sides: [Frontier; 2],
}

impl ClassicPathSolver {
    /// Searches synchronously. Out-of-bounds endpoints return an empty result.
    #[must_use]
    pub fn solve(&mut self, view: &ClassicCostView, req: &ClassicPathRequest) -> ClassicPathResult {
        let (Some(start), Some(goal)) = (view.index(req.start), view.index(req.goal)) else {
            return ClassicPathResult::default();
        };
        if start == goal {
            return ClassicPathResult {
                waypoints: vec![req.goal],
                reached: true,
                truncated: false,
                pops: 0,
            };
        }
        let end = view.resolve_goal(start, goal, usize::from(req.goal_radius));
        let within_goal =
            |tile: TilePos| tile.chebyshev_distance(req.goal) <= u32::from(req.goal_radius);
        let heading = req.start_sector.map_or_else(
            || u8::try_from(req.heading.to_raw().wrapping_add(4096) >> 13).unwrap_or_default(),
            |sector| sector & 7,
        );
        self.sides[0].reset(view, start, end, heading);
        self.sides[1].reset(view, end, start, 0);

        let mut pops = 0;
        let mut side = 0;
        let (last, joined) = loop {
            if pops >= FORWARD_POPS {
                side = 1 - side;
            }
            pops += 1;
            let Some(idx) = self.sides[side].open.pop() else {
                if side == 1 {
                    continue;
                }
                let forward = &self.sides[0];
                let closest = view.nearest(goal, view.width.max(view.height), |i| {
                    forward.nodes[i].generation == forward.generation
                });
                break (closest, false);
            };
            if self.sides[1 - side].closed(idx) {
                if self.sides[side].nodes[idx].cost == 0 {
                    return ClassicPathResult {
                        pops,
                        ..Default::default()
                    };
                }
                break (idx, true);
            }
            if side == 0 && (idx == end || within_goal(view.tile(idx))) {
                break (idx, false);
            }
            self.sides[side].expand(view, req, idx, side == 0);
        };

        let mut waypoints: Vec<_> = self.sides[0].trace(view, last).collect();
        waypoints.reverse();
        if joined {
            // The meeting tile is already at the end of the forward chain.
            waypoints.extend(self.sides[1].trace(view, last).skip(1));
        }
        if waypoints.len() > 1 {
            waypoints.remove(0);
        }
        let truncated = waypoints.len() >= MAX_WAYPOINTS;
        waypoints.truncate(MAX_WAYPOINTS);
        ClassicPathResult {
            reached: waypoints.last().copied().is_some_and(within_goal),
            truncated,
            waypoints,
            pops,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{MapData, StructureFootprint, pathing::PathingEngine};
    use rw_types::MoveDomain;

    fn request(start: (i32, i32), goal: (i32, i32)) -> ClassicPathRequest {
        ClassicPathRequest {
            start: TilePos::new(start.0, start.1),
            goal: TilePos::new(goal.0, goal.1),
            ..Default::default()
        }
    }

    fn mask(width: u16, height: u16, blocked: impl Fn(u16, u16) -> bool) -> ClassicCostView {
        let mut terrain = Vec::new();
        for y in 0..height {
            for x in 0..width {
                terrain.push(-i8::from(blocked(x, y)));
            }
        }
        let zero = vec![0; terrain.len()];
        ClassicCostView::from_layers(width, height, &terrain, &zero, &zero).unwrap()
    }

    #[test]
    fn minimum_bucket_is_lifo_and_retains_duplicates() {
        let mut open = ClassicOpenList::default();
        for idx in [1, 2, 2, 3] {
            open.push(10, idx);
        }
        for idx in [3, 2, 2, 1] {
            assert_eq!(open.pop(), Some(idx));
        }
        assert_eq!(open.pop(), None);
    }

    #[test]
    fn lower_minimum_spills_in_order_and_refill_swaps_from_the_end() {
        let mut open = ClassicOpenList::default();
        for (idx, score) in [5, 5, 2, 4, 5, 4, 5].into_iter().enumerate() {
            open.push(score, idx);
        }
        // Removing both fours swaps tile 6 ahead of tile 4 in the next refill.
        for idx in [2, 3, 5, 0, 1, 6, 4] {
            assert_eq!(open.pop(), Some(idx));
        }
        assert_eq!(open.pop(), None);
    }

    #[test]
    fn both_frontiers_can_meet_after_the_forward_only_phase() {
        let mut solver = ClassicPathSolver::default();
        for (size, pops, side, meeting, steps) in [
            (32, 840, 0, TilePos::new(26, 12), 46),
            (38, 1425, 1, TilePos::new(33, 20), 58),
        ] {
            let view = mask(size, size, |x, y| x == size / 2 && y < size - 5);
            let req = request((4, 5), (i32::from(size) - 5, 5));
            let result = solver.solve(&view, &req);
            assert!(result.reached);
            assert_eq!(result.pops, pops);
            let idx = view.index(meeting).unwrap();
            assert!(!solver.sides[side].closed(idx));
            assert!(solver.sides[1 - side].closed(idx));
            assert!(result.waypoints.contains(&meeting));
            assert_eq!(result.waypoints.len(), steps);
            assert_eq!(result.waypoints.last(), Some(&req.goal));
            let mut previous = req.start;
            for next in result.waypoints {
                assert_eq!(previous.chebyshev_distance(next), 1);
                assert!(view.costs[view.index(next).unwrap()].is_some());
                previous = next;
            }
        }
    }

    #[test]
    fn building_wall_exhausts_search_while_an_island_uses_a_substitute_goal() {
        let mut engine = PathingEngine::new(&MapData::flat_industrial(11, 9));
        let mut solver = ClassicPathSolver::default();
        let req = request((2, 4), (8, 4));
        let solve = |solver: &mut ClassicPathSolver, engine: &mut PathingEngine| {
            solver.solve(engine.classic_cost_view(MoveDomain::Land, false), &req)
        };
        assert!(solve(&mut solver, &mut engine).reached);
        let wall = StructureFootprint {
            min: TilePos::new(5, 0),
            max: TilePos::new(5, 8),
        };
        assert!(engine.set_building_obstacles(&[wall]));
        let fallback = solve(&mut solver, &mut engine);
        assert!(!fallback.reached);
        assert_eq!(fallback.waypoints, [TilePos::new(3, 4), TilePos::new(4, 4)]);
        assert_eq!(fallback.pops, 54);
        assert!(engine.set_building_obstacles(&[]));
        assert!(solve(&mut solver, &mut engine).reached);

        let island = mask(11, 9, |x, _| x == 5);
        let substitute = solver.solve(&island, &req);
        assert!(!substitute.reached);
        assert_eq!(substitute.waypoints, fallback.waypoints);
        assert_eq!(substitute.pops, 3);
    }

    #[test]
    fn start_heading_and_reverse_permission_change_the_first_hop() {
        let view = mask(18, 18, |_, _| false);
        let mut solver = ClassicPathSolver::default();
        for (degrees, reverse, first, pops) in [
            (0, false, (6, 6), 20),
            (90, false, (6, 7), 18),
            (135, false, (5, 7), 18),
            (135, true, (6, 6), 17),
            (180, false, (6, 6), 20),
            (270, false, (6, 5), 9),
            (270, true, (6, 7), 18),
            (359, false, (6, 6), 20),
        ] {
            let mut req = request((5, 6), (12, 10));
            req.heading = AngleFx::from_degrees_int(degrees);
            req.allow_reverse_start = reverse;
            let result = solver.solve(&view, &req);
            assert_eq!(result.waypoints[0], TilePos::new(first.0, first.1));
            assert_eq!(result.pops, pops);
            assert!(result.reached);
        }
        assert_eq!(turn_cost(4, 0, true), 0);
        assert_eq!(turn_cost(4, 0, false), 25);
    }

    #[test]
    fn radius_accepts_the_first_forward_pop_in_the_goal_square() {
        let view = mask(18, 18, |_, _| false);
        let mut req = request((5, 6), (12, 10));
        req.goal_radius = 2;
        let result = ClassicPathSolver::default().solve(&view, &req);
        assert!(result.reached);
        assert_eq!(result.pops, 12);
        assert_eq!(result.waypoints.last(), Some(&TilePos::new(10, 10)));
        let target = req.goal.to_world_center(Fixed::ONE);
        assert_eq!(
            result.world_waypoints(Fixed::ONE, target).last(),
            Some(TilePos::new(10, 10).to_world_center(Fixed::ONE))
        );
    }

    #[test]
    fn one_tile_corridor_permits_a_right_angle_without_cutting_the_corner() {
        let view = mask(8, 6, |x, y| {
            !(y == 1 && (1..=5).contains(&x) || x == 5 && (1..=4).contains(&y))
        });
        let result = ClassicPathSolver::default().solve(&view, &request((1, 1), (5, 4)));
        let expected: Vec<_> = (2..=5)
            .map(|x| TilePos::new(x, 1))
            .chain((2..=4).map(|y| TilePos::new(5, y)))
            .collect();
        assert_eq!(result.waypoints, expected);
        assert_eq!(result.pops, 8);
    }

    #[test]
    fn diagonal_steps_add_layer_costs_without_scaling() {
        let mut solver = ClassicPathSolver::default();
        let req = request((4, 4), (10, 10));
        let center = 7 * 16 + 7;
        for (terrain_cost, building_cost, density, pops, passes_center) in [
            (0, 0, 1, 13, true),
            (5, 5, 0, 13, true),
            (1, 0, 1, 16, false),
            (0, 1, 1, 16, false),
        ] {
            let mut terrain = [0; 16 * 14];
            let mut buildings = terrain;
            let mut units = terrain;
            terrain[center] = terrain_cost;
            buildings[center] = building_cost;
            units[center] = density;
            let view = ClassicCostView::from_layers(16, 14, &terrain, &buildings, &units).unwrap();
            let result = solver.solve(&view, &req);
            assert_eq!(result.pops, pops);
            assert_eq!(
                result.waypoints.contains(&TilePos::new(7, 7)),
                passes_center
            );
        }
    }

    #[test]
    fn clearance_bias_changes_the_detour_around_a_single_obstacle() {
        let view = mask(18, 18, |x, y| (x, y) == (8, 8));
        let mut solver = ClassicPathSolver::default();
        for (avoid, threshold, crossing_y, pops) in
            [(false, 0, 9, 48), (true, 0, 12, 68), (false, 1, 6, 45)]
        {
            let mut req = request((3, 8), (14, 8));
            req.avoid_low_clearance = avoid;
            req.clearance_threshold = threshold;
            let result = solver.solve(&view, &req);
            assert_eq!(result.pops, pops);
            assert!(result.waypoints.contains(&TilePos::new(8, crossing_y)));
        }
    }

    #[test]
    fn capped_segments_keep_tile_centers_until_the_exact_target() {
        let view = mask(128, 1, |_, _| false);
        let mut solver = ClassicPathSolver::default();
        let mut req = request((0, 0), (127, 0));
        let target = Vec2Fx::new(Fixed::from_ratio(509, 4), Fixed::from_ratio(1, 4));
        let prefix = solver.solve(&view, &req);
        assert_eq!(prefix.waypoints.len(), 120);
        assert!(!prefix.reached);
        req.start = TilePos::new(120, 0);
        assert_eq!(
            prefix.world_waypoints(Fixed::ONE, target).last(),
            Some(req.start.to_world_center(Fixed::ONE))
        );
        let tail = solver.solve(&view, &req);
        assert!(tail.reached);
        assert_eq!(
            tail.world_waypoints(Fixed::ONE, target).last(),
            Some(target)
        );
        req.start = req.goal;
        let same = solver.solve(&view, &req);
        assert_eq!(same.waypoints, [req.goal]);
        assert_eq!(same.pops, 0);
        assert_eq!(
            same.world_waypoints(Fixed::ONE, target).next(),
            Some(target)
        );
    }
}
