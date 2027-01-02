//! Wave 2A regression tests for confirmed pathing defects `PATH-001` through `PATH-012`.

use rw_sim::pathing::{PathingEngine, ThreatSource};
use rw_sim::{MapData, StructureFootprint};
use rw_types::{Fixed, MoveDomain, RoutePolicy, TeamId, TerrainKind, TilePos, Vec2Fx};

#[derive(Copy, Clone)]
struct WalkRequest {
    domain: MoveDomain,
    team: TeamId,
    start: TilePos,
    goal: TilePos,
    policy: RoutePolicy,
    max_steps: usize,
}

fn walk_flowfield(engine: &mut PathingEngine, map: &MapData, req: WalkRequest) -> Vec<TilePos> {
    let mut visited = vec![req.start];
    let mut cur = req.start;
    for _ in 0..req.max_steps {
        let vel = engine.sample_velocity(
            req.domain,
            req.team,
            map.tile_to_world_center(cur),
            req.goal,
            req.policy,
        );
        if vel == Vec2Fx::ZERO {
            break;
        }
        let dx = if vel.x.to_raw() > 19_660 {
            1
        } else if vel.x.to_raw() < -19_660 {
            -1
        } else {
            0
        };
        let dy = if vel.y.to_raw() > 19_660 {
            1
        } else if vel.y.to_raw() < -19_660 {
            -1
        } else {
            0
        };
        if dx == 0 && dy == 0 {
            break;
        }
        let next = TilePos::new(cur.x + dx, cur.y + dy);
        visited.push(next);
        cur = next;
        if cur == req.goal && req.policy != RoutePolicy::StageEscort {
            break;
        }
    }
    visited
}

/// `PATH-001`: `extract_flow_vectors` and `compute_smooth_gradient` must account for edge
/// entry cost (`terrain_step + danger_cost`) so flowfields never steer into 1-tile killzones
/// or `small-rock` tiles adjacent to the goal.
#[test]
fn path001_flowfield_avoids_single_tile_killzone_and_small_rock_entry() {
    // 1. Single-tile high-threat killzone directly between start and goal.
    let map = MapData::flat_industrial(5, 5);
    let mut engine = PathingEngine::new(&map);
    let team = TeamId(0);
    let start = TilePos::new(1, 2);
    let goal = TilePos::new(3, 2);
    let kill_tile = TilePos::new(2, 2);

    engine.update_danger_map(
        team,
        &[ThreatSource {
            pos: kill_tile,
            radius_tiles: 0,
            ground_dps: 1000,
            air_dps: 0,
            naval_dps: 0,
        }],
        &[],
    );

    let before_routes = engine.score_candidate_routes(MoveDomain::Hover, team, start, goal);
    let walk = walk_flowfield(
        &mut engine,
        &map,
        WalkRequest {
            domain: MoveDomain::Hover,
            team,
            start,
            goal,
            policy: RoutePolicy::SafeFlank,
            max_steps: 32,
        },
    );
    let after_routes = engine.score_candidate_routes(MoveDomain::Hover, team, start, goal);

    assert_eq!(
        walk.last().copied(),
        Some(goal),
        "SafeFlank must reach goal"
    );
    assert!(
        !walk.contains(&kill_tile),
        "SafeFlank flowfield must flank around 1-tile killzone {kill_tile:?}, got {walk:?}"
    );
    assert_eq!(before_routes[1].max_threat, 0);
    assert_eq!(
        before_routes, after_routes,
        "score_candidate_routes must remain cache-independent before/after flowfield build"
    );

    // 2. Single-tile `small-rock` (`extra_move_cost = 40`) directly between start and goal.
    let mut rock_map = MapData::flat_industrial(5, 5);
    assert!(rock_map.set_extra_move_cost(kill_tile, 40));
    let mut rock_engine = PathingEngine::new(&rock_map);
    let rock_walk = walk_flowfield(
        &mut rock_engine,
        &rock_map,
        WalkRequest {
            domain: MoveDomain::Hover,
            team,
            start,
            goal,
            policy: RoutePolicy::Direct,
            max_steps: 32,
        },
    );
    assert_eq!(rock_walk.last().copied(), Some(goal));
    assert!(
        !rock_walk.contains(&kill_tile),
        "Direct flowfield must detour around small-rock tile {kill_tile:?}, got {rock_walk:?}"
    );
}

/// `PATH-002`: `RouteScratch::trace_land` must clear stale `parked_density` stamped by
/// `classic_cost_view_cached_density` so route scoring and threat checks never see leaked density.
#[test]
fn path002_trace_land_ignores_stale_cached_parked_density() {
    let map = MapData::flat_industrial(16, 16);
    let mut engine = PathingEngine::new(&map);
    let team = TeamId(0);

    let baseline = engine.score_candidate_routes(
        MoveDomain::Land,
        team,
        TilePos::new(2, 8),
        TilePos::new(14, 8),
    );
    assert!(baseline[0].reachable);

    // Stamp an impassable density wall across column x = 8.
    let mut density = vec![0_i8; 16 * 16];
    for y in 0..16 {
        density[y * 16 + 8] = -1;
    }
    let _ = engine.classic_cost_view_cached_density(MoveDomain::Land, false, &density, 1);

    // Querying a different pair (missing `last_score`) must still see zero density.
    let after_density = engine.score_candidate_routes(
        MoveDomain::Land,
        team,
        TilePos::new(2, 7),
        TilePos::new(14, 7),
    );
    assert!(
        after_density[0].reachable,
        "stale parked_density wall must not leak into score_candidate_routes"
    );
    assert_eq!(after_density[0].eta_ticks, baseline[0].eta_ticks);

    // Same invariance for `has_threat_on_direct_path`.
    engine.update_danger_map(
        team,
        &[ThreatSource {
            pos: TilePos::new(8, 7),
            radius_tiles: 0,
            ground_dps: 100,
            air_dps: 0,
            naval_dps: 0,
        }],
        &[],
    );
    let _ = engine.classic_cost_view_cached_density(MoveDomain::Land, false, &density, 2);
    assert!(
        engine.has_threat_on_direct_path(
            MoveDomain::Land,
            team,
            TilePos::new(2, 7),
            TilePos::new(14, 7),
        ),
        "stale parked_density wall must not block has_threat_on_direct_path"
    );
}

/// `PATH-003`: `RoutePolicy::StageEscort` targeting an impassable enemy building inside a
/// killzone must still seed and stop on the safe outer perimeter (`threat == 0`).
#[test]
fn path003_stage_escort_stages_outside_killzone_for_impassable_enemy_building() {
    let map = MapData::flat_industrial(32, 32);
    let mut engine = PathingEngine::new(&map);
    let team = TeamId(0);

    assert!(engine.set_building_obstacles(&[StructureFootprint {
        min: TilePos::new(20, 14),
        max: TilePos::new(22, 16),
    }]));
    engine.update_danger_map(
        team,
        &[ThreatSource {
            pos: TilePos::new(21, 15),
            radius_tiles: 6,
            ground_dps: 120,
            air_dps: 0,
            naval_dps: 0,
        }],
        &[],
    );

    let start = TilePos::new(4, 15);
    let goal = TilePos::new(21, 15);
    let walk = walk_flowfield(
        &mut engine,
        &map,
        WalkRequest {
            domain: MoveDomain::Land,
            team,
            start,
            goal,
            policy: RoutePolicy::StageEscort,
            max_steps: 64,
        },
    );
    let final_tile = *walk.last().expect("non-empty walk");
    assert!(
        final_tile.x > start.x && final_tile.x <= 13,
        "StageEscort must advance toward building and stage safely at x <= 13, stopped at {final_tile:?}"
    );
    for &t in &walk {
        let candidates = engine.score_candidate_routes(MoveDomain::Land, team, t, t);
        assert_eq!(
            candidates[0].max_threat, 0,
            "StageEscort walk entered threatened tile {t:?}: {walk:?}"
        );
    }
}

/// `PATH-004`: `PathingEngine::blake3_hash` must change whenever `blocked_buildings` changes
/// and return to the original digest once buildings are cleared.
#[test]
fn path004_blake3_hash_includes_dynamic_blocked_buildings() {
    let map = MapData::flat_industrial(16, 16);
    let mut a = PathingEngine::new(&map);
    let b = PathingEngine::new(&map);
    let empty_hash = b.blake3_hash();
    assert_eq!(a.blake3_hash(), empty_hash);

    assert!(a.set_building_obstacles(&[StructureFootprint {
        min: TilePos::new(5, 0),
        max: TilePos::new(5, 15),
    }]));
    let wall_hash = a.blake3_hash();
    assert_ne!(
        wall_hash, empty_hash,
        "blake3_hash must detect dynamic building obstacles"
    );

    assert!(a.set_building_obstacles(&[StructureFootprint {
        min: TilePos::new(6, 0),
        max: TilePos::new(6, 15),
    }]));
    assert_ne!(
        a.blake3_hash(),
        wall_hash,
        "blake3_hash must distinguish different building layouts"
    );

    assert!(a.set_building_obstacles(&[]));
    assert_eq!(
        a.blake3_hash(),
        empty_hash,
        "clearing all buildings must restore the baseline digest"
    );
}

/// `PATH-005`: `sample_velocity(Land, Direct)` must be 100% invariant to LRU cache eviction
/// and interleaved queries from other start tiles sharing the same goal.
#[test]
fn path005_sample_velocity_land_direct_is_cache_and_interleaving_independent() {
    let mut map = MapData::flat_industrial(32, 32);
    for x in 13..=16 {
        for y in 10..=20 {
            assert!(map.set_tile(TilePos::new(x, y), TerrainKind::MegastructureCliff));
        }
    }

    let mut clean = PathingEngine::new(&map);
    let mut churned = PathingEngine::with_cache_capacity(&map, 2);
    let team = TeamId(0);
    let start = TilePos::new(4, 15);
    let goal = TilePos::new(27, 17);

    let mut cur = start;
    for step in 0..80 {
        if cur == goal {
            break;
        }
        let pos = map.tile_to_world_center(cur);
        let v_clean = clean.sample_velocity(MoveDomain::Land, team, pos, goal, RoutePolicy::Direct);

        // Interleave a different start for the same goal AND evict the entry with unrelated goals.
        let _ = churned.sample_velocity(
            MoveDomain::Land,
            team,
            map.tile_to_world_center(TilePos::new(4, 25)),
            goal,
            RoutePolicy::Direct,
        );
        let _ = churned.sample_velocity(
            MoveDomain::Land,
            team,
            pos,
            TilePos::new(28, 2),
            RoutePolicy::Direct,
        );
        let _ = churned.sample_velocity(
            MoveDomain::Land,
            team,
            pos,
            TilePos::new(28, 30),
            RoutePolicy::Direct,
        );
        let v_churned =
            churned.sample_velocity(MoveDomain::Land, team, pos, goal, RoutePolicy::Direct);

        assert_eq!(
            v_clean, v_churned,
            "step {step} at {cur:?}: sample_velocity diverged after cache eviction/interleaving"
        );
        assert_ne!(v_clean, Vec2Fx::ZERO);

        let dx = if v_clean.x.to_raw() > 19_660 {
            1
        } else if v_clean.x.to_raw() < -19_660 {
            -1
        } else {
            0
        };
        let dy = if v_clean.y.to_raw() > 19_660 {
            1
        } else if v_clean.y.to_raw() < -19_660 {
            -1
        } else {
            0
        };
        cur = TilePos::new(cur.x + dx, cur.y + dy);
    }
    assert_eq!(cur, goal);
}

/// `PATH-006`: `score_candidate_routes` and `has_threat_on_direct_path` must return identical
/// results regardless of whether the target flowfield is cold or resident in the LRU cache.
#[test]
fn path006_route_scoring_and_direct_threat_are_flowfield_cache_independent() {
    let map = MapData::flat_industrial(16, 16);
    let mut engine = PathingEngine::new(&map);
    let team = TeamId(0);
    let start = TilePos::new(2, 2);
    let goal = TilePos::new(6, 4);

    // Threat placed on one equal-cost octile branch `(4, 2)` and not the other.
    engine.update_danger_map(
        team,
        &[ThreatSource {
            pos: TilePos::new(4, 2),
            radius_tiles: 0,
            ground_dps: 80,
            air_dps: 0,
            naval_dps: 0,
        }],
        &[],
    );

    let cold_scores = engine.score_candidate_routes(MoveDomain::Hover, team, start, goal);
    let cold_threat = engine.has_threat_on_direct_path(MoveDomain::Hover, team, start, goal);

    // Populate the LRU cache with both Direct and SafeFlank flowfields for this goal.
    let _ = engine.sample_velocity(
        MoveDomain::Hover,
        team,
        map.tile_to_world_center(start),
        goal,
        RoutePolicy::Direct,
    );
    let _ = engine.sample_velocity(
        MoveDomain::Hover,
        team,
        map.tile_to_world_center(start),
        goal,
        RoutePolicy::SafeFlank,
    );

    // Query with a fresh engine warm-cache state and via a second query that misses `last_score`.
    let _ = engine.score_candidate_routes(
        MoveDomain::Hover,
        team,
        TilePos::new(1, 1),
        TilePos::new(10, 10),
    );
    let warm_scores = engine.score_candidate_routes(MoveDomain::Hover, team, start, goal);
    let warm_threat = engine.has_threat_on_direct_path(MoveDomain::Hover, team, start, goal);

    assert_eq!(
        cold_scores, warm_scores,
        "score_candidate_routes must not depend on FlowFieldCache residency"
    );
    assert_eq!(
        cold_threat, warm_threat,
        "has_threat_on_direct_path must not depend on FlowFieldCache residency"
    );
}

/// `PATH-007`: `compute_smooth_gradient` must not steer units into a blocked diagonal corner.
#[test]
fn path007_smooth_gradient_does_not_steer_into_blocked_diagonal_corner() {
    let mut map = MapData::flat_industrial(5, 5);
    assert!(map.set_tile(TilePos::new(3, 1), TerrainKind::MegastructureCliff));
    let mut engine = PathingEngine::new(&map);

    let vel = engine.sample_velocity(
        MoveDomain::Hover,
        TeamId(0),
        map.tile_to_world_center(TilePos::new(2, 2)),
        TilePos::new(4, 0),
        RoutePolicy::Direct,
    );
    assert_ne!(vel, Vec2Fx::ZERO);
    assert!(
        !(vel.x > Fixed::ZERO && vel.y < Fixed::ZERO),
        "smooth gradient at (2,2) must not point northeast into blocked corner (3,1), got {vel:?}"
    );
}

/// `PATH-008`: `local_downhill_escape_dir` (`HoldSafe`) uses 8-way non-corner-cutting BFS
/// beyond depth 1 (matching `evaluate_hold_safe`) without per-call queue reallocation.
#[test]
fn path008_hold_safe_escape_bfs_traverses_diagonal_corridor() {
    let mut map = MapData::flat_industrial(24, 24);
    // Block all tiles except a 2-wide diagonal corridor running SE from (10,10) to (17,17)
    // where cardinal-only BFS needs 14 steps while 8-way BFS finds the safe exit at (17,17) in 7.
    for y in 0..24_i32 {
        for x in 0..24_i32 {
            let in_corridor =
                (10..=18).contains(&x) && (10..=18).contains(&y) && (x - y).abs() <= 1;
            if !in_corridor {
                assert!(map.set_tile(TilePos::new(x, y), TerrainKind::MegastructureCliff));
            }
        }
    }
    let mut engine = PathingEngine::new(&map);
    let team = TeamId(0);
    // Threat covers (10,10)..=(15,15) (radius 5 from (10,10)), leaving (17,17) safe at
    // 8-way depth 7 and cardinal depth 14, while (10,11) and (11,10) are inside threat.
    engine.update_danger_map(
        team,
        &[ThreatSource {
            pos: TilePos::new(10, 10),
            radius_tiles: 5,
            ground_dps: 100,
            air_dps: 0,
            naval_dps: 0,
        }],
        &[],
    );

    let start = TilePos::new(10, 10);
    let dir = engine.sample_velocity(
        MoveDomain::Land,
        team,
        map.tile_to_world_center(start),
        start,
        RoutePolicy::HoldSafe,
    );
    assert!(
        dir.x > Fixed::ZERO && dir.y > Fixed::ZERO,
        "HoldSafe must take diagonal SE corridor escape, got {dir:?}"
    );
}

/// `PATH-009`: `ClassicCostView` for `MoveDomain::Air` must have uniform clearance `4`
/// including along map borders and corners.
#[test]
fn path009_air_classic_cost_view_has_uniform_border_clearance_4() {
    let mut map = MapData::flat_industrial(16, 16);
    assert!(map.set_tile(TilePos::new(4, 4), TerrainKind::MegastructureCliff));
    let mut engine = PathingEngine::new(&map);
    let air = engine.classic_cost_view(MoveDomain::Air, false);

    for (x, y) in [(0, 0), (15, 0), (0, 15), (15, 15), (4, 4), (8, 8)] {
        assert_eq!(
            air.clearance_at(TilePos::new(x, y)),
            4,
            "Air clearance at ({x},{y}) must be uniform 4"
        );
        assert_eq!(air.tile_cost(TilePos::new(x, y)), Some(0));
    }
    assert_eq!(air.clearance_at(TilePos::new(-1, 0)), 0);
}

/// `PATH-010`: `small-rock` (`extra_move_cost = 40`) influences routing preference without
/// slowing unit velocity or inflating `summarize_path` ETA 5x, and diagonal steps add
/// `extra_move_cost` unscaled (`14 + 40 = 54`).
#[test]
fn path010_small_rock_does_not_slow_velocity_or_inflate_eta() {
    let mut map = MapData::flat_industrial(16, 5);
    // Wall of small-rock across column x = 5 so a path must cross one rock tile.
    for y in 0..5 {
        assert!(map.set_extra_move_cost(TilePos::new(5, y), 40));
    }
    let plain_map = MapData::flat_industrial(16, 5);

    let mut rock_engine = PathingEngine::new(&map);
    let mut plain_engine = PathingEngine::new(&plain_map);
    let team = TeamId(0);

    let vel_on_rock = rock_engine.sample_velocity(
        MoveDomain::Land,
        team,
        map.tile_to_world_center(TilePos::new(5, 2)),
        TilePos::new(12, 2),
        RoutePolicy::Direct,
    );
    let vel_on_plain = plain_engine.sample_velocity(
        MoveDomain::Land,
        team,
        plain_map.tile_to_world_center(TilePos::new(5, 2)),
        TilePos::new(12, 2),
        RoutePolicy::Direct,
    );
    assert_eq!(
        vel_on_rock, vel_on_plain,
        "small-rock must not slow sampled movement velocity"
    );

    let rock_routes = rock_engine.score_candidate_routes(
        MoveDomain::Hover,
        team,
        TilePos::new(2, 2),
        TilePos::new(10, 2),
    );
    let plain_routes = plain_engine.score_candidate_routes(
        MoveDomain::Hover,
        team,
        TilePos::new(2, 2),
        TilePos::new(10, 2),
    );
    assert_eq!(
        rock_routes[0].eta_ticks, plain_routes[0].eta_ticks,
        "small-rock must not inflate ETA ticks 5x"
    );

    // Diagonal step into small-rock costs `14 + 40 = 54` (NOT `70`), so entering a rock tile
    // diagonally (54) is strictly cheaper than stepping cardinally around (10) + entering rock
    // cardinally (50) = 60.
    let mut diag_map = MapData::flat_industrial(5, 5);
    assert!(diag_map.set_extra_move_cost(TilePos::new(2, 2), 40));
    assert!(diag_map.set_tile(TilePos::new(1, 3), TerrainKind::MegastructureCliff));
    assert!(diag_map.set_tile(TilePos::new(3, 1), TerrainKind::MegastructureCliff));
    let mut diag_engine = PathingEngine::new(&diag_map);
    let diag_vel = diag_engine.sample_velocity(
        MoveDomain::Hover,
        team,
        diag_map.tile_to_world_center(TilePos::new(1, 1)),
        TilePos::new(2, 2),
        RoutePolicy::Direct,
    );
    assert!(
        diag_vel.x > Fixed::ZERO && diag_vel.y > Fixed::ZERO,
        "diagonal entry into small-rock (cost 54) must beat 2-step cardinal entry (cost 60), got {diag_vel:?}"
    );
}

/// `PATH-011`: Verify road-free maps omit redundant road allocations without altering digests,
/// and `Amphibious` `ResourceNode` passability remains exact with or without `over_cliff`.
#[test]
fn path011_amphibious_resource_node_and_road_hash_parity() {
    let mut map = MapData::flat_industrial(8, 8);
    assert!(map.set_tile(TilePos::new(4, 4), TerrainKind::ResourceNode));
    let engine = PathingEngine::new(&map);

    assert!(engine.is_tile_passable_ext(TilePos::new(4, 4), MoveDomain::Amphibious, false));
    assert!(engine.is_tile_passable_ext(TilePos::new(4, 4), MoveDomain::Amphibious, true));
    assert!(!engine.is_tile_passable_ext(TilePos::new(4, 4), MoveDomain::Land, false));
    assert!(engine.is_tile_passable_ext(TilePos::new(4, 4), MoveDomain::Land, true));

    // P2CM-054: Verify road-free maps match explicit all-zero road_mask digests and change when a road exists.
    let mut explicit_zero_roads = map.clone();
    explicit_zero_roads.road_mask = vec![0; 64];
    assert_eq!(
        engine.blake3_hash(),
        PathingEngine::new(&explicit_zero_roads).blake3_hash(),
        "PATH-011: omitted road_mask must hash identically to explicit all-zero road_mask"
    );
    let mut with_road = map.clone();
    with_road.road_mask = vec![0; 64];
    with_road.road_mask[2 * 8 + 2] = 1;
    assert_ne!(
        engine.blake3_hash(),
        PathingEngine::new(&with_road).blake3_hash(),
        "PATH-011: adding a road tile must change the pathing state digest"
    );
}

/// `PATH-012`: `has_threat_on_direct_path` agrees with `score_candidate_routes[0].max_threat > 0`
/// on non-octile slopes for non-Land domains, and `evaluate_stage_escort` matches
/// `build_flowfield(StageEscort)` for safe goals behind mid-route threats.
#[test]
fn path012_direct_threat_and_stage_escort_consistency() {
    let map = MapData::flat_industrial(32, 32);
    let mut engine = PathingEngine::new(&map);
    let team = TeamId(0);
    let start = TilePos::new(2, 2);
    let goal = TilePos::new(12, 6);

    // Threat sits on the octile route along y = 2, off the Bresenham line `(2,2)->(12,6)`.
    engine.update_danger_map(
        team,
        &[ThreatSource {
            pos: TilePos::new(7, 2),
            radius_tiles: 0,
            ground_dps: 80,
            air_dps: 80,
            naval_dps: 0,
        }],
        &[],
    );

    for domain in [MoveDomain::Hover, MoveDomain::Amphibious, MoveDomain::Air] {
        let scores = engine.score_candidate_routes(domain, team, start, goal);
        let has_threat = engine.has_threat_on_direct_path(domain, team, start, goal);
        assert_eq!(
            has_threat,
            scores[0].max_threat > 0,
            "{domain:?}: has_threat_on_direct_path ({has_threat}) disagreed with Direct.max_threat ({})",
            scores[0].max_threat
        );
    }

    // Safe goal behind mid-route threat: both `StageEscort` scoring and flowfield route
    // around the threat all the way to the safe goal.
    let mid_start = TilePos::new(4, 16);
    let mid_goal = TilePos::new(28, 16);
    engine.update_danger_map(
        team,
        &[ThreatSource {
            pos: TilePos::new(16, 16),
            radius_tiles: 4,
            ground_dps: 90,
            air_dps: 0,
            naval_dps: 0,
        }],
        &[],
    );
    let [direct, _, stage_escort, _] =
        engine.score_candidate_routes(MoveDomain::Land, team, mid_start, mid_goal);
    assert!(direct.max_threat > 0);
    assert_eq!(stage_escort.sum_threat, 0);
    assert!(
        stage_escort.eta_ticks > direct.eta_ticks,
        "safe-goal StageEscort must score the full flanking path to the safe goal"
    );
    let flow_walk = walk_flowfield(
        &mut engine,
        &map,
        WalkRequest {
            domain: MoveDomain::Land,
            team,
            start: mid_start,
            goal: mid_goal,
            policy: RoutePolicy::StageEscort,
            max_steps: 128,
        },
    );
    assert_eq!(
        flow_walk.last().copied(),
        Some(mid_goal),
        "safe-goal StageEscort flowfield must reach the safe goal"
    );
}
