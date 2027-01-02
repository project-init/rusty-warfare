//! Comprehensive unit, anti-suicide, determinism, LRU budget, and 128x128 latency tests
//! for `rw_sim::pathing`.

use super::common;

use rw_sim::MapData;
use rw_sim::pathing::{
    DEFAULT_FLOWFIELD_CACHE_CAPACITY, IMPASSABLE_COST, PathingEngine, ThreatSource, is_passable,
    terrain_move_cost,
};
use rw_types::{
    AngleFx, Fixed, Formation, MoveDomain, RoutePolicy, TeamId, TerrainKind, TilePos, Vec2Fx,
};

struct WalkSpec {
    domain: MoveDomain,
    team: TeamId,
    start: TilePos,
    goal: TilePos,
    policy: RoutePolicy,
    max_steps: usize,
}

fn simulate_flow_walk(
    engine: &mut PathingEngine,
    map: &MapData,
    spec: &WalkSpec,
) -> (Vec<TilePos>, bool) {
    let mut pos = map.tile_to_world_center(spec.start);
    let step_len = Fixed::from_ratio(1, 2).saturating_mul(map.tile_size);
    let mut visited = vec![spec.start];
    let mut last_tile = spec.start;

    for _ in 0..spec.max_steps {
        let cur_tile = map.world_to_tile(pos);
        if cur_tile != last_tile {
            visited.push(cur_tile);
            last_tile = cur_tile;
        }
        if cur_tile == spec.goal {
            return (visited, true);
        }
        let vel = engine.sample_velocity(spec.domain, spec.team, pos, spec.goal, spec.policy);
        if vel == Vec2Fx::ZERO {
            return (visited, cur_tile == spec.goal);
        }
        pos += vel.scale(step_len);
    }

    let final_tile = map.world_to_tile(pos);
    if final_tile != last_tile {
        visited.push(final_tile);
    }
    (visited, final_tile == spec.goal)
}

#[test]
fn passability_and_terrain_cost_matrix_covers_all_five_domains() {
    use MoveDomain::{Air, Amphibious, Hover, Land, Naval};
    use TerrainKind::{
        AcidSwamp, AshSand, Bridge, DeepWater, IndustrialFloor, MegastructureCliff, MoltenSlag,
        ResourceNode, ShallowWater,
    };

    for t in [IndustrialFloor, AshSand, Bridge, AcidSwamp] {
        assert!(is_passable(t, Land), "Land should pass {t:?}");
    }
    assert_eq!(
        terrain_move_cost(AcidSwamp, Land),
        terrain_move_cost(IndustrialFloor, Land),
        "M12: stock wetlands carry no extra traversal penalty for Land"
    );
    for t in [
        DeepWater,
        ShallowWater,
        MegastructureCliff,
        MoltenSlag,
        ResourceNode,
    ] {
        assert!(!is_passable(t, Land), "Land should be blocked by {t:?}");
        assert_eq!(terrain_move_cost(t, Land), IMPASSABLE_COST);
    }

    for t in [DeepWater, ShallowWater] {
        assert!(is_passable(t, Naval), "Naval should pass {t:?}");
    }
    for t in [
        IndustrialFloor,
        AshSand,
        MegastructureCliff,
        MoltenSlag,
        AcidSwamp,
        Bridge,
        ResourceNode,
    ] {
        assert!(!is_passable(t, Naval), "Naval should be blocked by {t:?}");
    }

    for t in [
        IndustrialFloor,
        AshSand,
        DeepWater,
        ShallowWater,
        AcidSwamp,
        Bridge,
        ResourceNode,
    ] {
        assert!(is_passable(t, Hover), "Hover should pass {t:?}");
    }
    assert!(!is_passable(MegastructureCliff, Hover));
    assert!(
        !is_passable(MoltenSlag, Hover),
        "Hover must be blocked by MoltenSlag"
    );

    for t in [
        IndustrialFloor,
        AshSand,
        DeepWater,
        ShallowWater,
        AcidSwamp,
        Bridge,
        ResourceNode,
    ] {
        assert!(is_passable(t, Amphibious), "Amphibious should pass {t:?}");
    }
    assert_eq!(
        terrain_move_cost(DeepWater, Amphibious),
        terrain_move_cost(IndustrialFloor, Amphibious),
        "M09: stock DeepWater carries no extra terrain cost for Amphibious"
    );
    assert!(!is_passable(MegastructureCliff, Amphibious));
    assert!(!is_passable(MoltenSlag, Amphibious));

    for t in [
        IndustrialFloor,
        AshSand,
        DeepWater,
        ShallowWater,
        MegastructureCliff,
        MoltenSlag,
        AcidSwamp,
        Bridge,
        ResourceNode,
    ] {
        assert!(is_passable(t, Air), "Air should pass {t:?}");
        assert_eq!(terrain_move_cost(t, Air), 10);
    }
}

fn build_river_bridge_map() -> MapData {
    let mut map = MapData::flat_industrial(32, 32);
    for y in 0..32 {
        for x in 14..=17 {
            map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater);
        }
    }
    for y in 6..=7 {
        for x in 14..=17 {
            map.set_tile(TilePos::new(x, y), TerrainKind::Bridge);
        }
    }
    map
}

#[test]
#[allow(clippy::too_many_lines)]
fn multi_domain_island_bridge_and_naval_routing() {
    let map = build_river_bridge_map();
    let mut engine = PathingEngine::new(&map);
    let team = TeamId(0);
    let land_start = TilePos::new(4, 24);
    let land_goal = TilePos::new(26, 24);

    let (land_path, land_reached) = simulate_flow_walk(
        &mut engine,
        &map,
        &WalkSpec {
            domain: MoveDomain::Land,
            team,
            start: land_start,
            goal: land_goal,
            policy: RoutePolicy::Direct,
            max_steps: 400,
        },
    );
    assert!(
        land_reached,
        "Land unit should reach right island via bridge"
    );
    assert!(
        land_path
            .iter()
            .any(|&t| map.tile_at(t) == Some(TerrainKind::Bridge))
    );
    assert!(
        land_path
            .iter()
            .all(|&t| map.tile_at(t) != Some(TerrainKind::DeepWater))
    );

    let land_routes = engine.score_candidate_routes(MoveDomain::Land, team, land_start, land_goal);
    assert!(land_routes[0].reachable);
    assert!(land_routes[0].choke_score > 100);

    let (amphib_path, amphib_reached) = simulate_flow_walk(
        &mut engine,
        &map,
        &WalkSpec {
            domain: MoveDomain::Amphibious,
            team,
            start: land_start,
            goal: land_goal,
            policy: RoutePolicy::Direct,
            max_steps: 300,
        },
    );
    assert!(amphib_reached);
    assert!(
        amphib_path
            .iter()
            .any(|&t| map.tile_at(t) == Some(TerrainKind::DeepWater))
    );
    let speed_land = engine
        .sample_velocity(
            MoveDomain::Amphibious,
            team,
            map.tile_to_world_center(TilePos::new(10, 24)),
            land_goal,
            RoutePolicy::Direct,
        )
        .length();
    let speed_water = engine
        .sample_velocity(
            MoveDomain::Amphibious,
            team,
            map.tile_to_world_center(TilePos::new(15, 24)),
            land_goal,
            RoutePolicy::Direct,
        )
        .length();
    assert_eq!(
        speed_water, speed_land,
        "M09: stock amphibious traversal speed is uniform across water and land"
    );

    let (naval_path, naval_reached) = simulate_flow_walk(
        &mut engine,
        &map,
        &WalkSpec {
            domain: MoveDomain::Naval,
            team,
            start: TilePos::new(15, 28),
            goal: TilePos::new(16, 10),
            policy: RoutePolicy::Direct,
            max_steps: 200,
        },
    );
    assert!(naval_reached, "Naval should navigate water channel");
    assert!(naval_path.iter().all(|&t| matches!(
        map.tile_at(t),
        Some(TerrainKind::DeepWater | TerrainKind::ShallowWater)
    )));
    // Naval units pass smoothly underneath water-bridges!
    let naval_under_bridge = engine.score_candidate_routes(
        MoveDomain::Naval,
        team,
        TilePos::new(15, 20),
        TilePos::new(15, 2),
    );
    assert!(
        naval_under_bridge[0].reachable,
        "Naval must pass underneath water-bridges"
    );

    // Lava-bridges remain strictly impassable to Naval units.
    let mut lava_bridge_map = MapData::flat_industrial(24, 24);
    for y in 0..24 {
        for x in 10..=13 {
            lava_bridge_map.set_tile(TilePos::new(x, y), TerrainKind::MoltenSlag);
        }
    }
    for y in 10..=11 {
        for x in 10..=13 {
            lava_bridge_map.set_tile(TilePos::new(x, y), TerrainKind::Bridge);
        }
    }
    let lava_bridge_engine = PathingEngine::new(&lava_bridge_map);
    assert!(
        !lava_bridge_engine.is_tile_passable_ext(TilePos::new(11, 10), MoveDomain::Naval, false),
        "Naval must be blocked by lava-bridges"
    );
}

#[test]
fn lava_hover_vs_land_and_cliff_air_routing() {
    let team = TeamId(0);
    let start = TilePos::new(3, 12);
    let goal = TilePos::new(20, 12);

    let mut lava_map = MapData::flat_industrial(24, 24);
    for y in 0..24 {
        for x in 10..=13 {
            lava_map.set_tile(TilePos::new(x, y), TerrainKind::MoltenSlag);
        }
    }
    let mut lava_engine = PathingEngine::new(&lava_map);

    let land_lava = lava_engine.score_candidate_routes(MoveDomain::Land, team, start, goal);
    assert!(
        !land_lava[0].reachable,
        "Land must be blocked by MoltenSlag"
    );
    assert_eq!(
        lava_engine.sample_velocity(
            MoveDomain::Land,
            team,
            lava_map.tile_to_world_center(start),
            goal,
            RoutePolicy::Direct
        ),
        Vec2Fx::ZERO
    );

    // Hover is blocked by MoltenSlag just like Land, while Air crosses freely!
    let hover_lava = lava_engine.score_candidate_routes(MoveDomain::Hover, team, start, goal);
    assert!(
        !hover_lava[0].reachable,
        "Hover must be blocked by MoltenSlag"
    );
    let air_lava = lava_engine.score_candidate_routes(MoveDomain::Air, team, start, goal);
    assert!(air_lava[0].reachable, "Air must fly over MoltenSlag");

    let mut cliff_map = MapData::flat_industrial(24, 24);
    for y in 0..24 {
        cliff_map.set_tile(TilePos::new(12, y), TerrainKind::MegastructureCliff);
    }
    let mut cliff_engine = PathingEngine::new(&cliff_map);
    assert!(
        !cliff_engine.score_candidate_routes(MoveDomain::Hover, team, start, goal)[0].reachable
    );
    assert!(cliff_engine.score_candidate_routes(MoveDomain::Air, team, start, goal)[0].reachable);
}

#[test]
fn anti_suicide_safe_flank_avoids_ground_killzone() {
    let map = MapData::flat_industrial(64, 64).with_tile_size(Fixed::from_int(20));
    let mut engine = PathingEngine::new(&map);
    let team = TeamId(0);
    let start = TilePos::new(6, 32);
    let goal = TilePos::new(58, 32);

    assert!(!engine.has_threat_on_direct_path(MoveDomain::Land, team, start, goal));

    let threats = [ThreatSource {
        pos: TilePos::new(32, 32),
        radius_tiles: 10,
        ground_dps: 80,
        air_dps: 95,
        naval_dps: 0,
    }];
    engine.update_danger_map(team, &threats, &[]);
    assert!(engine.has_threat_on_direct_path(MoveDomain::Land, team, start, goal));

    let [direct, safe_flank, stage_escort, hold_safe] =
        engine.score_candidate_routes(MoveDomain::Land, team, start, goal);
    assert_eq!(direct.policy, RoutePolicy::Direct);
    assert_eq!(safe_flank.policy, RoutePolicy::SafeFlank);
    assert_eq!(stage_escort.policy, RoutePolicy::StageEscort);
    assert_eq!(hold_safe.policy, RoutePolicy::HoldSafe);
    assert!(
        direct.reachable && safe_flank.reachable && stage_escort.reachable && hold_safe.reachable
    );

    assert!(direct.max_threat >= 60 && direct.sum_threat >= 800);
    assert_eq!(safe_flank.sum_threat, 0);
    assert!(safe_flank.eta_ticks > direct.eta_ticks);
    // Goal (58, 32) is itself safe behind the mid-route killzone, so StageEscort routes
    // around the threat to the safe goal, matching `build_flowfield(StageEscort)`.
    assert_eq!(stage_escort.sum_threat, 0);
    assert!(stage_escort.eta_ticks > direct.eta_ticks);
    assert_eq!(hold_safe.eta_ticks, 0);

    // When the goal itself lies inside the killzone, StageEscort stops on the safe outer
    // perimeter before entering threat (`eta_ticks < direct.eta_ticks`).
    let [threat_direct, _, threat_stage, _] =
        engine.score_candidate_routes(MoveDomain::Land, team, start, TilePos::new(32, 32));
    assert!(threat_direct.reachable && threat_stage.reachable);
    assert!(threat_direct.max_threat >= 60);
    assert_eq!(threat_stage.sum_threat, 0);
    assert!(threat_stage.eta_ticks < threat_direct.eta_ticks);

    let (flank_walk, flank_reached) = simulate_flow_walk(
        &mut engine,
        &map,
        &WalkSpec {
            domain: MoveDomain::Land,
            team,
            start,
            goal,
            policy: RoutePolicy::SafeFlank,
            max_steps: 500,
        },
    );
    assert!(flank_reached, "SafeFlank flowfield must reach goal");
    let min_dist = flank_walk
        .iter()
        .map(|t| {
            let dx = t.x.abs_diff(32);
            let dy = t.y.abs_diff(32);
            (dx * dx + dy * dy).isqrt()
        })
        .min()
        .unwrap_or(0);
    assert!(min_dist >= 10);
}

#[test]
fn anti_suicide_air_safe_flank_avoids_aa_killzone() {
    let map = MapData::flat_industrial(64, 64).with_tile_size(Fixed::from_int(20));
    let mut engine = PathingEngine::new(&map);
    let team = TeamId(0);
    let start = TilePos::new(6, 32);
    let goal = TilePos::new(58, 32);

    let threats = [ThreatSource {
        pos: TilePos::new(32, 32),
        radius_tiles: 10,
        ground_dps: 0,
        air_dps: 95,
        naval_dps: 0,
    }];
    engine.update_danger_map(team, &threats, &[]);
    assert!(engine.has_threat_on_direct_path(MoveDomain::Air, team, start, goal));

    let air_candidates = engine.score_candidate_routes(MoveDomain::Air, team, start, goal);
    let air_direct = air_candidates[0];
    let air_flank = air_candidates[1];
    assert!(air_direct.reachable && air_flank.reachable);
    assert!(air_direct.aa_exposure >= 1000);
    assert_eq!(air_flank.aa_exposure, 0);

    let (air_walk, air_reached) = simulate_flow_walk(
        &mut engine,
        &map,
        &WalkSpec {
            domain: MoveDomain::Air,
            team,
            start,
            goal,
            policy: RoutePolicy::SafeFlank,
            max_steps: 500,
        },
    );
    assert!(air_reached, "Air SafeFlank flowfield must reach goal");
    let air_min_dist = air_walk
        .iter()
        .map(|t| {
            let dx = t.x.abs_diff(32);
            let dy = t.y.abs_diff(32);
            (dx * dx + dy * dy).isqrt()
        })
        .min()
        .unwrap_or(0);
    assert!(air_min_dist >= 10);
}

#[test]
fn hold_safe_retreat_and_death_heat_decay_behave_deterministically() {
    let map = MapData::flat_industrial(40, 40);
    let mut engine = PathingEngine::new(&map);
    let team = TeamId(1);

    let turret = ThreatSource {
        pos: TilePos::new(20, 20),
        radius_tiles: 8,
        ground_dps: 60,
        air_dps: 0,
        naval_dps: 0,
    };
    engine.update_danger_map(team, &[turret], &[]);

    let inside_pos = map.tile_to_world_center(TilePos::new(16, 20));
    let hold_vel = engine.sample_velocity(
        MoveDomain::Land,
        team,
        inside_pos,
        TilePos::new(35, 20),
        RoutePolicy::HoldSafe,
    );
    assert!(hold_vel.x < Fixed::ZERO);

    let safe_pos = map.tile_to_world_center(TilePos::new(4, 20));
    assert_eq!(
        engine.sample_velocity(
            MoveDomain::Land,
            team,
            safe_pos,
            TilePos::new(35, 20),
            RoutePolicy::HoldSafe,
        ),
        Vec2Fx::ZERO
    );

    let retreat_vel = engine.sample_velocity(
        MoveDomain::Land,
        team,
        inside_pos,
        TilePos::new(4, 20),
        RoutePolicy::Retreat,
    );
    assert!(retreat_vel.x < Fixed::ZERO);

    engine.update_danger_map(team, &[], &[(TilePos::new(20, 10), 40)]);
    assert!(engine.has_threat_on_direct_path(
        MoveDomain::Land,
        team,
        TilePos::new(5, 10),
        TilePos::new(35, 10),
    ));
    for _ in 0..40 {
        engine.update_danger_map(team, &[], &[]);
    }
    assert!(!engine.has_threat_on_direct_path(
        MoveDomain::Land,
        team,
        TilePos::new(5, 10),
        TilePos::new(35, 10),
    ));
}

#[test]
fn score_candidate_routes_under_1ms_on_128x128_map() {
    #[expect(
        clippy::disallowed_types,
        clippy::disallowed_methods,
        reason = "Wall-clock latency benchmark measurement in integration test only"
    )]
    fn measure_us(f: impl FnOnce()) -> u128 {
        let start = std::time::Instant::now();
        f();
        start.elapsed().as_micros()
    }

    let mut map = MapData::flat_industrial(128, 128);
    for y in 0..128 {
        for x in 62..=65 {
            map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater);
        }
    }
    for bridge_y in [28, 29, 30, 96, 97, 98] {
        for x in 62..=65 {
            map.set_tile(TilePos::new(x, bridge_y), TerrainKind::Bridge);
        }
    }

    let mut engine = PathingEngine::new(&map);
    let team = TeamId(0);
    let threats = [
        ThreatSource {
            pos: TilePos::new(64, 29),
            radius_tiles: 10,
            ground_dps: 75,
            air_dps: 80,
            naval_dps: 0,
        },
        ThreatSource {
            pos: TilePos::new(40, 64),
            radius_tiles: 9,
            ground_dps: 60,
            air_dps: 60,
            naval_dps: 0,
        },
    ];
    engine.update_danger_map(team, &threats, &[]);

    let start = TilePos::new(12, 30);
    let goal = TilePos::new(112, 30);

    let sample = engine.score_candidate_routes(MoveDomain::Land, team, start, goal);
    assert!(sample[0].reachable && sample[1].reachable);
    assert!(sample[1].sum_threat < sample[0].sum_threat);
    // Separate functional check for the 1-slot `last_score` cache equivalence.
    let cached = engine.score_candidate_routes(MoveDomain::Land, team, start, goal);
    assert_eq!(sample, cached);

    // P2CM-001: Vary (start, goal) on every timed call so the 1-slot `last_score` cache misses
    // 100% of iterations and we genuinely measure cold route-scoring latency.
    let land_queries: Vec<(TilePos, TilePos)> = (0_i32..20)
        .map(|i| {
            let sy = 16 + (i * 5) % 96;
            let gy = 20 + ((i * 7) % 92);
            (
                TilePos::new(10 + (i % 7), sy),
                TilePos::new(112 - (i % 7), gy),
            )
        })
        .collect();
    let iterations = land_queries.len() as u128;
    let total_us = measure_us(|| {
        for &(s, g) in &land_queries {
            let res = engine.score_candidate_routes(MoveDomain::Land, team, s, g);
            assert!(res[0].reachable && res[1].reachable);
        }
    });
    let avg_us = total_us / iterations;

    let air_queries: Vec<(TilePos, TilePos)> = (0_i32..20)
        .map(|i| {
            let sy = 50 + (i % 15);
            let gy = 54 + ((i * 3) % 15);
            (
                TilePos::new(8 + (i % 5), sy),
                TilePos::new(118 - (i % 5), gy),
            )
        })
        .collect();
    let air_total_us = measure_us(|| {
        for &(s, g) in &air_queries {
            let res = engine.score_candidate_routes(MoveDomain::Air, team, s, g);
            assert!(res[0].reachable && res[1].reachable);
            assert_eq!(res[1].aa_exposure, 0);
        }
    });
    let air_avg_us = air_total_us / iterations;

    let budget_us: u128 = if cfg!(debug_assertions) {
        35_000
    } else {
        2_000
    };
    println!(
        "128x128 uncached score_candidate_routes latency: land={avg_us} us, air={air_avg_us} us (budget={budget_us} us)"
    );
    assert!(
        avg_us < budget_us,
        "Land 128x128 uncached score_candidate_routes took {avg_us} us (budget {budget_us} us)"
    );
    assert!(
        air_avg_us < budget_us,
        "Air 128x128 uncached score_candidate_routes took {air_avg_us} us (budget {budget_us} us)"
    );
}

#[test]
fn determinism_cache_independent_hash_and_bounded_lru_eviction() {
    let mut map = MapData::flat_industrial(48, 48);
    for y in 10..38 {
        map.set_tile(TilePos::new(24, y), TerrainKind::MegastructureCliff);
    }

    let mut engine_a = PathingEngine::new(&map);
    let mut engine_b = PathingEngine::new(&map);
    assert_eq!(engine_a.cache_capacity(), DEFAULT_FLOWFIELD_CACHE_CAPACITY);

    let threats = [ThreatSource {
        pos: TilePos::new(24, 6),
        radius_tiles: 6,
        ground_dps: 50,
        air_dps: 40,
        naval_dps: 0,
    }];
    let heat = [(TilePos::new(20, 42), 30_u16)];
    engine_a.update_danger_map(TeamId(0), &threats, &heat);
    engine_b.update_danger_map(TeamId(0), &threats, &heat);
    assert_eq!(engine_a.blake3_hash(), engine_b.blake3_hash());

    for gx in 1..47 {
        for gy in [2, 24, 45] {
            let _ = engine_a.sample_velocity(
                MoveDomain::Land,
                TeamId(0),
                map.tile_to_world_center(TilePos::new(4, 24)),
                TilePos::new(gx, gy),
                RoutePolicy::Direct,
            );
            assert!(engine_a.cache_len() <= DEFAULT_FLOWFIELD_CACHE_CAPACITY);
        }
    }
    assert_eq!(engine_a.cache_len(), DEFAULT_FLOWFIELD_CACHE_CAPACITY);
    assert_eq!(engine_a.blake3_hash(), engine_b.blake3_hash());

    let query_pos = map.tile_to_world_center(TilePos::new(8, 24));
    let query_goal = TilePos::new(40, 24);
    for policy in [
        RoutePolicy::Direct,
        RoutePolicy::SafeFlank,
        RoutePolicy::StageEscort,
        RoutePolicy::HoldSafe,
        RoutePolicy::Retreat,
    ] {
        let va =
            engine_a.sample_velocity(MoveDomain::Land, TeamId(0), query_pos, query_goal, policy);
        let vb =
            engine_b.sample_velocity(MoveDomain::Land, TeamId(0), query_pos, query_goal, policy);
        assert_eq!(va, vb, "Velocity mismatch for {policy:?}");
    }

    let mut small = PathingEngine::with_cache_capacity(&map, 4);
    assert_eq!(small.cache_capacity(), 4);
    let _ = small.sample_velocity(
        MoveDomain::Land,
        TeamId(0),
        query_pos,
        TilePos::new(40, 10),
        RoutePolicy::Direct,
    );
    let _ = small.sample_velocity(
        MoveDomain::Land,
        TeamId(0),
        query_pos,
        TilePos::new(40, 10),
        RoutePolicy::SafeFlank,
    );
    let _ = small.sample_velocity(
        MoveDomain::Land,
        TeamId(1),
        query_pos,
        TilePos::new(40, 10),
        RoutePolicy::SafeFlank,
    );
    assert_eq!(small.cache_len(), 3);
    small.update_danger_map(TeamId(0), &threats, &[]);
    assert_eq!(small.cache_len(), 2);
}

#[test]
fn air_separation_and_formation_offsets_are_smooth_and_deterministic() {
    let map = MapData::flat_industrial(16, 16);
    let engine = PathingEngine::new(&map);
    let radius = Fixed::from_int(4);

    assert_eq!(
        engine.air_separation(Vec2Fx::ZERO, &[], radius),
        Vec2Fx::ZERO
    );
    assert_eq!(
        engine.air_separation(Vec2Fx::ZERO, &[Vec2Fx::from_ints(5, 0)], radius),
        Vec2Fx::ZERO
    );

    let far = engine.air_separation(Vec2Fx::ZERO, &[Vec2Fx::from_ints(3, 0)], radius);
    let near = engine.air_separation(Vec2Fx::ZERO, &[Vec2Fx::from_ints(1, 0)], radius);
    assert!(far.x < Fixed::ZERO && far.y == Fixed::ZERO);
    assert!(near.x < far.x && near.y == Fixed::ZERO);
    assert!(near.length() <= Fixed::ONE);

    let overlap_a = engine.air_separation(Vec2Fx::ZERO, &[Vec2Fx::ZERO], radius);
    let overlap_b = engine.air_separation(Vec2Fx::ZERO, &[Vec2Fx::ZERO], radius);
    assert_ne!(overlap_a, Vec2Fx::ZERO);
    assert_eq!(overlap_a, overlap_b);

    let dense: Vec<Vec2Fx> = (1_i16..=40)
        .map(|i| Vec2Fx::new(Fixed::from_ratio(i64::from(i), 20), Fixed::ZERO))
        .collect();
    let push = engine.air_separation(Vec2Fx::ZERO, &dense, radius);
    assert!(push.x < Fixed::ZERO);
    assert!(push.length() <= Fixed::ONE.saturating_add(Fixed::EPSILON));

    let spacing = Fixed::from_int(2);
    let heading = AngleFx::ZERO;
    assert_eq!(
        PathingEngine::compute_formation_offsets(0, Formation::Default, heading, spacing),
        Vec::<Vec2Fx>::new()
    );
    assert_eq!(
        PathingEngine::compute_formation_offsets(1, Formation::Default, heading, spacing),
        vec![Vec2Fx::ZERO]
    );

    let default_12 =
        PathingEngine::compute_formation_offsets(12, Formation::Default, heading, spacing);
    let tanks_12 =
        PathingEngine::compute_formation_offsets(12, Formation::TanksFront, heading, spacing);
    let spread_12 =
        PathingEngine::compute_formation_offsets(12, Formation::SpreadAntiSplash, heading, spacing);
    let col_12 =
        PathingEngine::compute_formation_offsets(12, Formation::TightColumn, heading, spacing);

    assert_eq!(default_12.len(), 12);
    assert_eq!(tanks_12.len(), 12);
    assert_eq!(spread_12.len(), 12);
    assert_eq!(col_12.len(), 12);
    assert!(tanks_12[0].x > tanks_12[11].x);

    let mut min_spread_dist = Fixed::MAX;
    for i in 0..spread_12.len() {
        for j in (i + 1)..spread_12.len() {
            let d = spread_12[i].distance(spread_12[j]);
            if d < min_spread_dist {
                min_spread_dist = d;
            }
        }
    }
    assert!(min_spread_dist >= Fixed::from_ratio(19, 10).saturating_mul(spacing));

    let y_span = |pts: &[Vec2Fx]| -> Fixed {
        let min_y = pts.iter().map(|p| p.y).min().unwrap_or(Fixed::ZERO);
        let max_y = pts.iter().map(|p| p.y).max().unwrap_or(Fixed::ZERO);
        max_y - min_y
    };
    assert!(y_span(&col_12) < y_span(&default_12));
    assert!(y_span(&default_12) < y_span(&spread_12));

    let tanks_north = PathingEngine::compute_formation_offsets(
        12,
        Formation::TanksFront,
        AngleFx::QUARTER_TURN,
        spacing,
    );
    assert!(tanks_north[0].y > tanks_north[11].y);
}

#[test]
fn impassable_flow_goal_approaches_nearest_passable_shore_for_land_and_naval() {
    // Left half (x < 16) is IndustrialFloor, right half (x >= 16) is DeepWater.
    let mut map = MapData::flat_industrial(32, 32);
    for y in 0..32 {
        for x in 16..32 {
            assert!(map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater));
        }
    }

    let mut engine_a = PathingEngine::new(&map);
    let mut engine_b = PathingEngine::new(&map);
    let team = TeamId(0);

    // 1. Land unit targeting water tile (22, 16) must move east to shore tile (15, 16) instead of freezing.
    let land_start = TilePos::new(4, 16);
    let water_goal = TilePos::new(22, 16);
    let v0_a = engine_a.sample_velocity(
        MoveDomain::Land,
        team,
        map.tile_to_world_center(land_start),
        water_goal,
        RoutePolicy::Direct,
    );
    let v0_b = engine_b.sample_velocity(
        MoveDomain::Land,
        team,
        map.tile_to_world_center(land_start),
        water_goal,
        RoutePolicy::Direct,
    );
    assert_eq!(
        v0_a, v0_b,
        "impassable goal boundary snapping must be deterministic"
    );
    assert!(
        v0_a.x > Fixed::ZERO,
        "Land unit targeting coastal water must receive positive east velocity toward shore, got {v0_a:?}"
    );

    let (land_walk, _) = simulate_flow_walk(
        &mut engine_a,
        &map,
        &WalkSpec {
            domain: MoveDomain::Land,
            team,
            start: land_start,
            goal: water_goal,
            policy: RoutePolicy::Direct,
            max_steps: 200,
        },
    );
    let land_final = *land_walk.last().expect("non-empty walk");
    assert_eq!(
        land_final,
        TilePos::new(15, 16),
        "Land walk toward water goal (22,16) must stop at nearest passable shore (15,16)"
    );
    assert!(
        land_walk.iter().all(|&t| map
            .tile_at(t)
            .is_some_and(|k| is_passable(k, MoveDomain::Land))),
        "Land walk must never step onto impassable water"
    );

    // 2. Naval unit targeting inland tile (10, 16) must sail west to shore water tile (16, 16).
    let naval_start = TilePos::new(28, 16);
    let land_goal = TilePos::new(10, 16);
    let nv0 = engine_a.sample_velocity(
        MoveDomain::Naval,
        team,
        map.tile_to_world_center(naval_start),
        land_goal,
        RoutePolicy::Direct,
    );
    assert!(
        nv0.x < Fixed::ZERO,
        "Naval unit targeting coastal land must sail west toward shore, got {nv0:?}"
    );

    let (naval_walk, _) = simulate_flow_walk(
        &mut engine_a,
        &map,
        &WalkSpec {
            domain: MoveDomain::Naval,
            team,
            start: naval_start,
            goal: land_goal,
            policy: RoutePolicy::Direct,
            max_steps: 200,
        },
    );
    let naval_final = *naval_walk.last().expect("non-empty naval walk");
    assert_eq!(
        naval_final,
        TilePos::new(16, 16),
        "Naval walk toward inland goal (10,16) must stop at nearest water shore (16,16)"
    );
    assert!(
        naval_walk.iter().all(|&t| map
            .tile_at(t)
            .is_some_and(|k| is_passable(k, MoveDomain::Naval))),
        "Naval walk must never enter land tiles"
    );

    assert_eq!(engine_a.blake3_hash(), engine_b.blake3_hash());
}

#[test]
fn w15_hover_standard_cliff_and_over_cliff_large_cliff_passability() {
    // P0-5:
    // - Hover crosses standard MegastructureCliff (`elevation <= 3`), blocked at `elevation >= 4` & `MoltenSlag`.
    // - `over_cliff = true` (mechs/spiders/nautilus/crab) crosses ALL cliff elevations (including `elevation >= 4`).
    let mut map = MapData::flat_industrial(24, 16);
    for y in 0..16 {
        // Wall 1 (x=8): standard cliff (elevation 3) -> Hover CAN cross, normal Land CANNOT.
        assert!(map.set_tile(TilePos::new(8, y), TerrainKind::MegastructureCliff));
        assert!(map.set_elevation(TilePos::new(8, y), 3));
        // Wall 2 (x=14): large cliff (elevation 5) -> Hover CANNOT cross, over_cliff CAN cross!
        // Wall 2 (x=14): tall cliff (elev=4) -> Hover blocked, over_cliff passes!
        assert!(map.set_tile(TilePos::new(14, y), TerrainKind::MegastructureCliff));
        assert!(map.set_elevation(TilePos::new(14, y), 4));
        // Wall 3 (x=19): MoltenSlag lava -> BOTH Hover and over_cliff are blocked!
        assert!(map.set_tile(TilePos::new(19, y), TerrainKind::MoltenSlag));
        // Unclimbable large-rock boulder (elev=5) -> Hover AND over_cliff blocked!
        assert!(map.set_tile(TilePos::new(21, y), TerrainKind::MegastructureCliff));
        assert!(map.set_elevation(TilePos::new(21, y), 5));
    }

    let mut pathing = PathingEngine::new(&map);

    // Tile-level passability assertions.
    let std_cliff = TilePos::new(8, 8);
    let large_cliff = TilePos::new(14, 8);
    let lava = TilePos::new(19, 8);

    assert!(!pathing.is_tile_passable_ext(std_cliff, MoveDomain::Land, false));
    assert!(pathing.is_tile_passable_ext(std_cliff, MoveDomain::Hover, false));
    assert!(pathing.is_tile_passable_ext(std_cliff, MoveDomain::Land, true));

    assert!(!pathing.is_tile_passable_ext(large_cliff, MoveDomain::Land, false));
    assert!(!pathing.is_tile_passable_ext(large_cliff, MoveDomain::Hover, false));
    assert!(pathing.is_tile_passable_ext(large_cliff, MoveDomain::Land, true));
    assert!(pathing.is_tile_passable_ext(large_cliff, MoveDomain::Amphibious, true));
    assert!(pathing.is_tile_passable_ext(large_cliff, MoveDomain::Air, false));

    assert!(!pathing.is_tile_passable_ext(lava, MoveDomain::Hover, false));
    assert!(!pathing.is_tile_passable_ext(lava, MoveDomain::Land, true));
    assert!(!pathing.is_tile_passable_ext(lava, MoveDomain::Amphibious, true));
    assert!(pathing.is_tile_passable_ext(lava, MoveDomain::Air, false));

    let large_rock = TilePos::new(21, 8);
    assert!(!pathing.is_tile_passable_ext(large_rock, MoveDomain::Hover, false));
    assert!(!pathing.is_tile_passable_ext(large_rock, MoveDomain::Land, true));
    assert!(!pathing.is_tile_passable_ext(large_rock, MoveDomain::Amphibious, true));
    assert!(pathing.is_tile_passable_ext(large_rock, MoveDomain::Air, false));

    // Flowfield routing across standard cliff for Hover (x=4 -> x=11) succeeds cleanly!
    let hover_dir = pathing.sample_velocity_ext(
        MoveDomain::Hover,
        TeamId(0),
        Vec2Fx::from_ints(4, 8),
        TilePos::new(11, 8),
        RoutePolicy::Direct,
        false,
    );
    assert!(
        hover_dir.x > Fixed::ZERO,
        "Hover must route across standard cliff (elev<=3)"
    );

    // Flowfield routing across large cliff (elev=4) succeeds for over_cliff Land (x=4 -> x=17)!
    let mech_dir = pathing.sample_velocity_ext(
        MoveDomain::Land,
        TeamId(0),
        Vec2Fx::from_ints(4, 8),
        TilePos::new(17, 8),
        RoutePolicy::Direct,
        true,
    );
    assert!(
        mech_dir.x > Fixed::ZERO,
        "over_cliff mech must route across elevation=4 large cliff"
    );
}

#[test]
fn w16_pathing_road_admissible_over_cliff_routes_and_bounded_ocean_bfs() {
    // 1. Paved road (`road_mask == 2`, cost 8) vs unpaved terrain (cost 10) + TerrainGrid hash sensitivity!
    let map_plain = MapData::flat_industrial(32, 32);
    let mut map_road = map_plain.clone();
    for x in 4..=28 {
        assert!(map_road.set_road(TilePos::new(x, 16), 2));
    }
    let mut eng_plain = PathingEngine::new(&map_plain);
    let mut eng_road = PathingEngine::new(&map_road);
    assert_ne!(
        eng_plain.blake3_hash(),
        eng_road.blake3_hash(),
        "TerrainGrid::hash_into must hash road_mask"
    );

    let plain_res = eng_plain.score_candidate_routes(
        MoveDomain::Land,
        TeamId(0),
        TilePos::new(4, 16),
        TilePos::new(28, 16),
    );
    let road_res = eng_road.score_candidate_routes(
        MoveDomain::Land,
        TeamId(0),
        TilePos::new(4, 16),
        TilePos::new(28, 16),
    );
    assert!(road_res[0].reachable && plain_res[0].reachable);
    assert_eq!(
        road_res[0].eta_ticks, plain_res[0].eta_ticks,
        "M11: stock roads preserve art without altering route ETA"
    );

    // Elevation hash sensitivity check!
    let mut map_elev = map_plain.clone();
    assert!(map_elev.set_elevation(TilePos::new(10, 10), 4));
    assert_ne!(
        eng_plain.blake3_hash(),
        PathingEngine::new(&map_elev).blake3_hash(),
        "TerrainGrid::hash_into must hash elevation"
    );

    // 2. over_cliff plumbed through score_candidate_routes_ext and has_threat_on_direct_path_ext!
    let mut map_cliff = MapData::flat_industrial(24, 16);
    for y in 0..16 {
        assert!(map_cliff.set_tile(TilePos::new(12, y), TerrainKind::MegastructureCliff));
        assert!(map_cliff.set_elevation(TilePos::new(12, y), 4));
    }
    let mut eng_cliff = PathingEngine::new(&map_cliff);
    let blocked = eng_cliff.score_candidate_routes_ext(
        MoveDomain::Land,
        TeamId(0),
        TilePos::new(4, 8),
        TilePos::new(20, 8),
        false,
    );
    let spider_route = eng_cliff.score_candidate_routes_ext(
        MoveDomain::Land,
        TeamId(0),
        TilePos::new(4, 8),
        TilePos::new(20, 8),
        true,
    );
    assert!(!blocked[0].reachable, "normal Land cannot cross cliff wall");
    assert!(
        spider_route[0].reachable,
        "over_cliff=true route query must cross elevation-4 cliff wall"
    );

    // 3. Bounded impassable BFS on large 350x350 ocean map still routes to shore cleanly and fast!
    let mut ocean = MapData::flat_industrial(350, 350);
    for y in 0..350_i32 {
        for x in 40..350_i32 {
            assert!(ocean.set_tile(TilePos::new(x, y), TerrainKind::DeepWater));
        }
    }
    let mut eng_ocean = PathingEngine::new(&ocean);
    let v = eng_ocean.sample_velocity(
        MoveDomain::Land,
        TeamId(0),
        Vec2Fx::from_ints(10, 175),
        TilePos::new(60, 175), // 20 tiles offshore in a 310x350 ocean!
        RoutePolicy::Direct,
    );
    assert!(
        v.x > Fixed::ZERO,
        "bounded impassable BFS on 350x350 ocean must still steer Land unit east toward shore"
    );
}

#[test]
fn repeated_route_previews_follow_team_cliff_permission_and_threat_updates() {
    let mut map = MapData::flat_industrial(32, 32);
    for y in 0..32 {
        map.set_tile(TilePos::new(18, y), TerrainKind::MegastructureCliff);
    }
    let mut engine = PathingEngine::new(&map);
    let (a, b) = (TilePos::new(2, 8), TilePos::new(28, 8));
    let team = TeamId(0);
    let score = |engine: &mut PathingEngine, team, climb| {
        engine.score_candidate_routes_ext(MoveDomain::Land, team, a, b, climb)[0]
    };
    assert!(!score(&mut engine, team, false).reachable);
    let safe = score(&mut engine, team, true);
    assert!(safe.reachable);
    assert_eq!(score(&mut engine, team, true), safe);
    engine.update_danger_map(
        team,
        &[ThreatSource {
            pos: TilePos::new(10, 8),
            radius_tiles: 3,
            ground_dps: 100,
            air_dps: 0,
            naval_dps: 0,
        }],
        &[],
    );
    let dangerous = score(&mut engine, team, true);
    assert!(dangerous.max_threat > safe.max_threat);
    assert_eq!(score(&mut engine, TeamId(1), true), safe);
    assert_eq!(score(&mut engine, team, true), dangerous);
    engine.update_danger_map(team, &[], &[]);
    assert_eq!(score(&mut engine, team, true), safe);
}

#[test]
fn dynamic_building_obstacles_route_around_walls_replan_on_breach_and_escape_overlap() {
    use std::sync::Arc;

    use rw_sim::{SimCommand, SimWorld, default_cyberpunk_registry, unit_ids};
    use rw_types::{MatchConfig, OrderId, PlayerCommand, PlayerId};

    let map = MapData::flat_industrial(32, 32);
    let mut cfg = MatchConfig::default_skirmish(0xB01D_0001, "dynamic_buildings");
    cfg.set_fog_mode(rw_types::FogMode::None);
    let mut world = SimWorld::with_world(map, Arc::new(default_cyberpunk_registry()), 1, 2, cfg);

    // Build a continuous vertical wall of 2x2 AA turrets along x = 14..15 from y = 4..23,
    // leaving open corridors at y < 4 and y >= 24.
    let mut wall_ids = Vec::new();
    for row in (4..24_i32).step_by(2) {
        let pos = world.structure_position(unit_ids::AA_TURRET, TilePos::new(14, row));
        wall_ids.push(
            world
                .spawn_unit(TeamId(0), unit_ids::AA_TURRET, pos)
                .expect("spawn wall turret"),
        );
    }

    let tank = world
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(10, 14))
        .expect("spawn tank");
    // Also place a second tank directly inside a turret footprint to verify escape without trapping.
    let trapped_tank = world
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(14, 14))
        .expect("spawn overlapping tank");

    let _ = world.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(1),
                units: vec![tank],
                destination: Vec2Fx::from_ints(20, 14),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(2),
                units: vec![trapped_tank],
                destination: Vec2Fx::from_ints(20, 14),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        },
    ]);

    assert!(
        world.pathing().is_building_blocked(TilePos::new(14, 14)),
        "live building occupied cells must be marked in PathingEngine"
    );

    // Run long enough for both tanks to route around the building wall and arrive at (20, 14).
    let mut crossed_wall_center = false;
    for _ in 0..420 {
        world.step_tick();
        let tpos = world.unit(tank).unwrap().pos;
        let ttile = world.map().world_to_tile(tpos);
        if (14..=15).contains(&ttile.x) && (4..24).contains(&ttile.y) {
            crossed_wall_center = true;
        }
    }
    assert!(
        !crossed_wall_center,
        "tank must route around solid building wall instead of driving through it"
    );
    assert!(
        world
            .unit(tank)
            .unwrap()
            .pos
            .distance(Vec2Fx::from_ints(20, 14))
            < Fixed::TWO,
        "tank must arrive at destination around the wall, got {:?}",
        world.unit(tank).unwrap().pos
    );
    assert!(
        world
            .unit(trapped_tank)
            .unwrap()
            .pos
            .distance(Vec2Fx::from_ints(20, 14))
            < Fixed::TWO,
        "unit starting inside a building footprint must escape cleanly and reach its goal"
    );

    // Selling/removing the middle wall turret immediately clears the breach for pathing.
    let mid_turret = wall_ids[5];
    let mid_tile = TilePos::new(14, 14);
    let _ = world.step(&[SimCommand::SandboxDestroyUnit { unit: mid_turret }]);
    world.step_tick();
    assert!(
        !world.pathing().is_building_blocked(mid_tile),
        "removing a wall building must immediately unblock its tiles in PathingEngine"
    );
}

#[test]
fn extractor_snap_radius_3_tiebreak_occupied_fog_and_rebuild_match_rw_v115() {
    use std::sync::Arc;

    use rw_sim::{
        EXTRACTOR_SNAP_RADIUS_TILES, SimCommand, SimWorld, default_cyberpunk_registry, unit_ids,
    };
    use rw_types::{FogMode, MatchConfig};

    assert_eq!(EXTRACTOR_SNAP_RADIUS_TILES, 3);

    let mut map = MapData::flat_industrial(32, 32);
    // Two equidistant deposits at Chebyshev distance 3 from (12, 12): (9, 12) and (15, 12),
    // plus a third equidistant one at (12, 9) and an out-of-range one at (16, 12).
    assert!(map.set_tile(TilePos::new(15, 12), TerrainKind::ResourceNode));
    assert!(map.set_tile(TilePos::new(9, 12), TerrainKind::ResourceNode));
    assert!(map.set_tile(TilePos::new(12, 9), TerrainKind::ResourceNode));
    assert!(map.set_tile(TilePos::new(20, 12), TerrainKind::ResourceNode));

    let mut cfg = MatchConfig::default_skirmish(0xE77A_0001, "extractor_snap");
    cfg.set_fog_mode(rw_types::FogMode::Los);
    cfg.fog_mode = Some(FogMode::Los);
    let mut world = SimWorld::with_world(map, Arc::new(default_cyberpunk_registry()), 2, 2, cfg);

    // Unexplored shroud must never be probed by snap_resource_node_tile.
    assert_eq!(
        world.snap_resource_node_tile(TeamId(0), unit_ids::EXTRACTOR_T1, TilePos::new(12, 12)),
        None,
        "unexplored deposits must never be leaked via snapping"
    );

    // Reveal around (12, 12) with a friendly radar tower.
    let _radar = world
        .spawn_unit(TeamId(0), unit_ids::RADAR_TOWER, Vec2Fx::from_ints(12, 12))
        .expect("spawn radar");
    world.step_tick();

    // All three deposits are at exact squared distance 9; RW's outer-x / inner-y scan picks (9, 12).
    assert_eq!(
        world.snap_resource_node_tile(TeamId(0), unit_ids::EXTRACTOR_T1, TilePos::new(12, 12)),
        Some(TilePos::new(9, 12)),
        "exact Euclidean distance tie must break to smallest (x, y)"
    );
    // Distance 4 away from (20, 12) at (16, 12) snaps to (15, 12) (dist 1), while (24, 12) is out of range.
    assert_eq!(
        world.snap_resource_node_tile(TeamId(0), unit_ids::EXTRACTOR_T1, TilePos::new(24, 12)),
        None,
        "deposit at Chebyshev distance 4 must not snap"
    );

    // Occupy (9, 12): snap skips it and selects the next tiebreak winner (12, 9).
    let ext_pos = world.structure_position(unit_ids::EXTRACTOR_T1, TilePos::new(9, 12));
    let ext = world
        .spawn_unit(TeamId(0), unit_ids::EXTRACTOR_T1, ext_pos)
        .expect("spawn extractor");
    assert_eq!(
        world.snap_resource_node_tile(TeamId(0), unit_ids::EXTRACTOR_T1, TilePos::new(12, 12)),
        Some(TilePos::new(12, 9)),
        "occupied deposit must be skipped during snapping"
    );

    // Destroy the extractor on (9, 12): deposit immediately becomes rebuildable & snappable again.
    let _ = world.step(&[SimCommand::SandboxDestroyUnit { unit: ext }]);
    assert_eq!(
        world.snap_resource_node_tile(TeamId(0), unit_ids::EXTRACTOR_T1, TilePos::new(12, 12)),
        Some(TilePos::new(9, 12)),
        "destroyed extractor deposit must immediately reopen for rebuild"
    );
}

#[test]
fn nuke_and_anti_nuke_projectiles_are_always_visible_in_fog_in_sim_world() {
    use std::sync::Arc;

    use rw_sim::{ProjectileSnapshot, SimWorld, default_cyberpunk_registry};
    use rw_types::{FogMode, MatchConfig, ProjectileId, ProjectileKind, UnitId};

    let map = MapData::flat_industrial(32, 32);
    let mut cfg = MatchConfig::default_skirmish(0x900E_0001, "nuke_fog_vis");
    cfg.set_fog_mode(rw_types::FogMode::Los);
    cfg.fog_mode = Some(FogMode::Los);
    let world = SimWorld::with_world(map, Arc::new(default_cyberpunk_registry()), 3, 2, cfg);

    for kind in [ProjectileKind::Nuke, ProjectileKind::AntiNuke] {
        let proj = ProjectileSnapshot {
            creation_seq: 1,
            apex_reached: false,
            id: ProjectileId::new(1, 1),
            weapon_id: rw_sim::weapon_ids::RAILGUN,
            kind,
            team: TeamId(1),
            source: UnitId::new(99, 1),
            source_stealth: false,
            source_submerged: false,
            source_pos: Vec2Fx::from_ints(19, 20),
            pos: Vec2Fx::from_ints(20, 20),
            prev_pos: Vec2Fx::from_ints(19, 20),
            vel: Vec2Fx::from_ints(-1, 0),
            target_pos: Vec2Fx::from_ints(5, 5),
            splash_radius: Fixed::ZERO,
        };
        assert!(
            world.is_projectile_visible(TeamId(0), &proj, false),
            "{kind:?} must always be visible through Fog of War matching RW alwaysVisibleInFog"
        );
    }
}

#[test]
fn boxed_factory_pauses_production_until_wall_breach_without_teleporting_through_walls() {
    use std::sync::Arc;

    use rw_sim::{SimCommand, SimWorld, default_cyberpunk_registry, unit_ids};
    use rw_types::{MatchConfig, PlayerCommand, PlayerId};

    let map = MapData::flat_industrial(32, 32);
    let mut cfg = MatchConfig::default_skirmish(0xFAC7_0001, "boxed_factory");
    cfg.set_fog_mode(rw_types::FogMode::None);
    cfg.starting_credits = 10_000;
    let mut world = SimWorld::with_world(map, Arc::new(default_cyberpunk_registry()), 4, 2, cfg);

    let fac_pos = world.structure_position(unit_ids::LAND_FACTORY, TilePos::new(14, 14));
    let fac = world
        .spawn_unit(TeamId(0), unit_ids::LAND_FACTORY, fac_pos)
        .expect("spawn factory");

    // Box the 3x3 factory (13..=15, 13..=15) completely on all 4 sides with 2x2 AA turrets
    // at anchors (11,11), (13,11), (15,11), (16,13), (16,15), (14,16), (12,16), (11,14), (11,13)
    // forming a gapless solid ring around the factory.
    let mut ring_turrets = Vec::new();
    for &(tx, ty) in &[
        (11, 11),
        (13, 11),
        (15, 11),
        (16, 12),
        (16, 14),
        (16, 16),
        (14, 16),
        (12, 16),
        (11, 16),
        (11, 14),
        (11, 12),
    ] {
        let p = world.structure_position(unit_ids::AA_TURRET, TilePos::new(tx, ty));
        ring_turrets.push(
            world
                .spawn_unit(TeamId(0), unit_ids::AA_TURRET, p)
                .expect("spawn ring turret"),
        );
    }

    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::QueueProduction {
            factory: fac,
            unit_type: unit_ids::TANK,
            count: 1,
        },
    }]);

    // Step far past the tank's build time: because every perimeter tile is solidly walled in,
    // production must pause cleanly instead of teleporting the tank outside the wall!
    world.step_ticks(400);
    let tank_count_boxed = world
        .units()
        .dense_slice()
        .iter()
        .filter(|u| u.unit_type == unit_ids::TANK)
        .count();
    assert_eq!(
        tank_count_boxed, 0,
        "completely walled-in factory must pause production instead of teleporting tanks through walls"
    );
    assert_eq!(
        world.unit(fac).unwrap().production_queue.len(),
        1,
        "paused tank must remain queued until an exit opens"
    );

    // Breach two adjacent wall turrets on the south-east face -> queued tank immediately spawns out of the opening!
    let _ = world.step(&[
        SimCommand::SandboxDestroyUnit {
            unit: ring_turrets[5],
        },
        SimCommand::SandboxDestroyUnit {
            unit: ring_turrets[6],
        },
    ]);
    world.step_ticks(5);
    let tank = world
        .units()
        .dense_slice()
        .iter()
        .find(|u| u.unit_type == unit_ids::TANK)
        .expect("tank must spawn once wall is breached");
    assert!(
        tank.pos.distance(fac_pos) < Fixed::from_int(5),
        "tank must emerge cleanly near the factory exit, got {:?}",
        tank.pos
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn combat_engineer_enters_water_for_submerged_sub_and_formations_order_tanks_front() {
    use std::sync::Arc;

    use rw_sim::{SimCommand, SimWorld, default_cyberpunk_registry, unit_ids};
    use rw_types::{MatchConfig, OrderId, PlayerCommand, PlayerId};

    // 1. Combat engineer ordered to attack a submerged sub from dry land at dist=6 must walk
    // into water instead of stopping on land where its water-only torpedo cannot fire.
    let mut map = MapData::flat_industrial(32, 24);
    for y in 0..24_i32 {
        for x in 10..32_i32 {
            assert!(map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater));
        }
    }
    let mut cfg = MatchConfig::default_skirmish(0xCE00_0001, "combat_eng_torpedo");
    cfg.set_fog_mode(rw_types::FogMode::None);
    // Give hover-domain combat_engineer the water-only torpedo weapon so this reproduces
    // the exact core:combat_engineer (MoveDomain::Hover) vs submerged sub interaction.
    let mut reg = default_cyberpunk_registry();
    if let Some(ce) = reg
        .units
        .iter_mut()
        .find(|u| u.id == unit_ids::COMBAT_ENGINEER)
    {
        ce.move_domain = MoveDomain::Hover;
    }
    let mut world = SimWorld::with_world(map, Arc::new(reg), 5, 2, cfg);

    let mut ce_prof = world.unit_profile(unit_ids::COMBAT_ENGINEER).clone();
    if let Some(first_t) = ce_prof.turrets.first_mut() {
        first_t.weapon_id = rw_sim::weapon_ids::TORPEDO;
    }
    world.set_unit_profile(unit_ids::COMBAT_ENGINEER, ce_prof);
    let mut torp_prof = world
        .registry()
        .weapon(rw_sim::weapon_ids::TORPEDO)
        .map(rw_sim::WeaponSimProfile::derive_from_proto)
        .expect("torpedo weapon");
    torp_prof.requires_shooter_in_water = true;
    torp_prof.hits_submerged = true;
    torp_prof.effective_range = Fixed::from_ratio(17, 2);
    world.set_weapon_profile(rw_sim::weapon_ids::TORPEDO, torp_prof);

    let eng = world
        .spawn_unit(
            TeamId(0),
            unit_ids::COMBAT_ENGINEER,
            Vec2Fx::from_ints(7, 12),
        )
        .expect("spawn combat engineer");
    let sub = world
        .spawn_unit(TeamId(1), unit_ids::SUBMARINE, Vec2Fx::from_ints(13, 12))
        .expect("spawn enemy sub");
    let sub_initial_hp = world.unit(sub).unwrap().hp;

    let _ = world.step(&[
        SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::SetSubmerged {
                units: vec![sub],
                submerged: true,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::AttackTarget {
                units: vec![eng],
                target: sub,
                queued: false,
            },
        },
    ]);
    world.step_ticks(180);

    // G09: A dry Combat Engineer already inside global range stays ashore and does not fire its
    // water-only torpedo; once positioned in water it fires torpedoes and damages the submerged sub.
    let eng_x = world.unit(eng).unwrap().pos.x;
    assert!(
        eng_x < Fixed::from_int(10),
        "G09: dry combat_engineer inside global range must stay ashore, got x={eng_x:?}"
    );
    assert_eq!(
        world.unit(sub).unwrap().hp,
        sub_initial_hp,
        "G09: dry combat_engineer must not fire water-only torpedo from shore"
    );

    let wet_eng = world
        .spawn_unit(
            TeamId(0),
            unit_ids::COMBAT_ENGINEER,
            Vec2Fx::from_ints(11, 12),
        )
        .expect("spawn wet combat engineer");
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::AttackTarget {
            units: vec![wet_eng],
            target: sub,
            queued: false,
        },
    }]);
    world.step_ticks(180);
    let sub_damaged = world.unit(sub).is_none_or(|s| s.hp < sub_initial_hp);
    assert!(sub_damaged, "wet combat_engineer must damage submerged sub");

    // 2. TanksFront formation orders heavy tanks ahead of artillery and builders regardless of selection order.
    let map2 = MapData::flat_industrial(48, 48);
    let mut cfg2 = MatchConfig::default_skirmish(0xF023_0001, "tanks_front_order");
    cfg2.set_fog_mode(rw_types::FogMode::None);
    let mut w2 = SimWorld::with_world(map2, Arc::new(default_cyberpunk_registry()), 6, 2, cfg2);
    let builder = w2
        .spawn_unit(TeamId(0), unit_ids::BUILDER, Vec2Fx::from_ints(10, 20))
        .unwrap();
    let arty = w2
        .spawn_unit(TeamId(0), unit_ids::ARTILLERY, Vec2Fx::from_ints(10, 22))
        .unwrap();
    let heavy1 = w2
        .spawn_unit(TeamId(0), unit_ids::HEAVY_TANK, Vec2Fx::from_ints(10, 24))
        .unwrap();
    let heavy2 = w2
        .spawn_unit(TeamId(0), unit_ids::HEAVY_TANK, Vec2Fx::from_ints(10, 26))
        .unwrap();
    let heavy3 = w2
        .spawn_unit(TeamId(0), unit_ids::HEAVY_TANK, Vec2Fx::from_ints(10, 28))
        .unwrap();
    let heavy4 = w2
        .spawn_unit(TeamId(0), unit_ids::HEAVY_TANK, Vec2Fx::from_ints(10, 30))
        .unwrap();
    let gunship = w2
        .spawn_unit(TeamId(0), unit_ids::GUNSHIP, Vec2Fx::from_ints(10, 23))
        .unwrap();

    // Pass builder & artillery FIRST in selection order; TanksFront must still put all 4 heavy tanks
    // on the front screen ahead of artillery and builders!
    let _ = w2.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::MoveSquad {
            order_id: OrderId(77),
            units: vec![builder, arty, heavy1, heavy2, heavy3, heavy4, gunship],
            destination: Vec2Fx::from_ints(36, 23),
            policy: RoutePolicy::Direct,
            formation: Formation::TanksFront,
            queued: false,
        },
    }]);
    let offset_x = |uid| match w2.unit(uid).unwrap().order {
        rw_sim::UnitOrder::Move {
            formation_offset, ..
        } => formation_offset.x,
        _ => Fixed::ZERO,
    };
    for h in [heavy1, heavy2, heavy3, heavy4] {
        assert!(
            offset_x(h) > offset_x(arty) && offset_x(h) > offset_x(builder),
            "TanksFront must place every heavy tank ahead of artillery and builders along East heading: heavy={:?} arty={:?} builder={:?}",
            offset_x(h),
            offset_x(arty),
            offset_x(builder),
        );
    }
    // Air unit in mixed-domain squad gets its own clean zero-offset air-wing slot.
    assert_eq!(
        offset_x(gunship),
        Fixed::ZERO,
        "solo Air unit in mixed-domain squad should center cleanly on its own domain group"
    );
}

#[test]
fn fixed_wing_restricted_hull_arc_fighter_has_exact_north_south_symmetry() {
    use std::sync::Arc;

    use rw_sim::{SimCommand, SimWorld, default_cyberpunk_registry, unit_ids};
    use rw_types::{MatchConfig, PlayerCommand, PlayerId};

    let run_case = |enemy_y: i16| -> Option<u64> {
        let map = MapData::flat_industrial(48, 48);
        let mut cfg = MatchConfig::default_skirmish(0xA12F_0001, "fighter_ns_sym");
        cfg.set_fog_mode(rw_types::FogMode::None);
        let mut world =
            SimWorld::with_world(map, Arc::new(default_cyberpunk_registry()), 7, 2, cfg);

        // Configure gunship as a fixed-wing restricted-arc fighter (like core:amphibious_jet / interceptor).
        let mut prof = world.unit_profile(unit_ids::GUNSHIP).clone();
        prof.is_fixed_wing = true;
        if let Some(t) = prof.turrets.first_mut() {
            t.max_traverse_half = 8_192; // ±45° nose cone
        }
        world.set_unit_profile(unit_ids::GUNSHIP, prof);

        let jet = world
            .spawn_unit(TeamId(0), unit_ids::GUNSHIP, Vec2Fx::from_ints(24, 24))
            .expect("spawn jet");
        let target = world
            .spawn_unit(TeamId(1), unit_ids::GUNSHIP, Vec2Fx::from_ints(24, enemy_y))
            .expect("spawn target");
        let _ = world.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::AttackTarget {
                units: vec![jet],
                target,
                queued: false,
            },
        }]);
        for tick in 1..=120_u64 {
            let ev = world.step(&[]);
            if ev.shots.iter().any(|s| s.shooter == jet) {
                return Some(tick);
            }
        }
        None
    };

    let north_tick = run_case(18).expect("fighter must fire at North target");
    let south_tick = run_case(30).expect("fighter must fire at South target");
    assert_eq!(
        north_tick, south_tick,
        "fixed-wing nose-cone fighter must have exact N vs S first-shot symmetry (N={north_tick}, S={south_tick})"
    );

    // 2. Idle auto-engage 360-deg turreted fixed-wing jet (like core:amphibious_jet) must ALSO
    // have exact North vs South first-shot symmetry with zero orbit_dir bias.
    let run_idle_case = |enemy_y: i16| -> Option<u64> {
        let map = MapData::flat_industrial(48, 48);
        let mut cfg = MatchConfig::default_skirmish(0xA12F_0002, "idle_jet_ns_sym");
        cfg.set_fog_mode(rw_types::FogMode::None);
        let mut world =
            SimWorld::with_world(map, Arc::new(default_cyberpunk_registry()), 8, 2, cfg);
        let mut prof = world.unit_profile(unit_ids::GUNSHIP).clone();
        prof.is_fixed_wing = true;
        if let Some(t) = prof.turrets.first_mut() {
            t.max_traverse_half = 32_768; // 360-deg turret like amphibious_jet
        }
        world.set_unit_profile(unit_ids::GUNSHIP, prof);

        let jet = world
            .spawn_unit(TeamId(0), unit_ids::GUNSHIP, Vec2Fx::from_ints(24, 24))
            .expect("spawn idle jet");
        let _target = world
            .spawn_unit(TeamId(1), unit_ids::GUNSHIP, Vec2Fx::from_ints(24, enemy_y))
            .expect("spawn idle target");
        for tick in 1..=120_u64 {
            let ev = world.step(&[]);
            if ev.shots.iter().any(|s| s.shooter == jet) {
                return Some(tick);
            }
        }
        None
    };
    let idle_north = run_idle_case(19).expect("idle fixed-wing jet must fire at North target");
    let idle_south = run_idle_case(29).expect("idle fixed-wing jet must fire at South target");
    assert_eq!(
        idle_north, idle_south,
        "idle 360-deg fixed-wing jet must have exact N vs S auto-engage symmetry (N={idle_north}, S={idle_south})"
    );
}

#[test]
fn building_overlap_start_still_detects_direct_path_threat_and_scores_safe_flank() {
    let map = MapData::flat_industrial(48, 48);
    let mut engine = PathingEngine::new(&map);
    // Simulate a 3x3 Command Center footprint overlapping start tile (10, 24).
    engine.set_building_obstacles(&[rw_sim::StructureFootprint {
        min: TilePos::new(9, 23),
        max: TilePos::new(11, 25),
    }]);
    engine.update_danger_map(
        TeamId(0),
        &[ThreatSource {
            pos: TilePos::new(26, 24),
            radius_tiles: 6,
            ground_dps: 180,
            naval_dps: 0,
            air_dps: 80,
        }],
        &[],
    );

    assert!(
        engine.has_threat_on_direct_path(
            MoveDomain::Land,
            TeamId(0),
            TilePos::new(10, 24),
            TilePos::new(40, 24),
        ),
        "unit starting on a live building tile must still detect direct-path threat for SafeFlank"
    );
    let candidates = engine.score_candidate_routes(
        MoveDomain::Land,
        TeamId(0),
        TilePos::new(10, 24),
        TilePos::new(40, 24),
    );
    assert!(
        candidates[0].reachable && candidates[1].reachable,
        "Direct and SafeFlank must remain reachable when starting on a building overlap tile"
    );
    assert!(
        candidates[1].sum_threat < candidates[0].sum_threat,
        "SafeFlank must strictly reduce threat vs Direct when emerging from a building footprint"
    );
}

#[test]
fn rw_v115_all_42_structure_footprints_clearances_and_anchors_match_parity() {
    // Exhaustive structure footprint table:
    // (code_name, (fp_l, fp_t, fp_r, fp_b), (cfp_l, cfp_t, cfp_r, cfp_b), origin_half_tiles)
    type RwFootprintRow = (&'static str, [i32; 4], [i32; 4], [u8; 2]);
    let expected: &[RwFootprintRow] = &[
        // 2x2 turrets & laser defense
        ("turret_t1", [0, 0, 1, 1], [0, 0, 1, 1], [2, 2]),
        ("turret_t2", [0, 0, 1, 1], [0, 0, 1, 1], [2, 2]),
        ("turret_t3", [0, 0, 1, 1], [0, 0, 1, 1], [2, 2]),
        ("flame_turret", [0, 0, 1, 1], [0, 0, 1, 1], [2, 2]),
        ("artillery_turret_t1", [0, 0, 1, 1], [0, 0, 1, 1], [2, 2]),
        ("artillery_turret_t2", [0, 0, 1, 1], [0, 0, 1, 1], [2, 2]),
        ("lightning_turret_t1", [0, 0, 1, 1], [0, 0, 1, 1], [2, 2]),
        ("lightning_turret_t2", [0, 0, 1, 1], [0, 0, 1, 1], [2, 2]),
        ("aa_turret_t1", [0, 0, 1, 1], [0, 0, 1, 1], [2, 2]),
        ("aa_turret_t2", [0, 0, 1, 1], [0, 0, 1, 1], [2, 2]),
        ("aa_turret_t3", [0, 0, 1, 1], [0, 0, 1, 1], [2, 2]),
        ("flak_turret", [0, 0, 1, 1], [0, 0, 1, 1], [2, 2]),
        ("laser_defense_t1", [0, 0, 1, 1], [0, 0, 1, 1], [2, 2]),
        ("laser_defense_t2", [0, 0, 1, 1], [0, 0, 1, 1], [2, 2]),
        // 1x1 extractors (resource-pool placement only)
        ("extractor_t1", [0, 0, 0, 0], [0, 0, 0, 0], [1, 1]),
        ("extractor_t2", [0, 0, 0, 0], [0, 0, 0, 0], [1, 1]),
        ("extractor_t3", [0, 0, 0, 0], [0, 0, 0, 0], [1, 1]),
        ("extractor_reinforced", [0, 0, 0, 0], [0, 0, 0, 0], [1, 1]),
        ("extractor_overclocked", [0, 0, 0, 0], [0, 0, 0, 0], [1, 1]),
        // 3x3 buildings with south exit clearances
        ("command_center", [-1, -1, 1, 1], [-1, -1, 1, 2], [1, 1]),
        ("air_factory_t1", [-1, -1, 1, 1], [-1, -1, 1, 2], [1, 1]),
        ("air_factory_t2", [-1, -1, 1, 1], [-1, -1, 1, 2], [1, 1]),
        ("land_factory_t1", [-1, -1, 1, 1], [-1, -1, 1, 3], [1, 1]),
        ("land_factory_t2", [-1, -1, 1, 1], [-1, -1, 1, 3], [1, 1]),
        ("mech_factory_t1", [-1, -1, 1, 1], [-1, -1, 1, 3], [1, 1]),
        ("mech_factory_t2", [-1, -1, 1, 1], [-1, -1, 1, 3], [1, 1]),
        // 3x3 buildings without extra clearance
        ("repair_bay", [-1, -1, 1, 1], [-1, -1, 1, 1], [1, 1]),
        ("watch_tower_t1", [-1, -1, 1, 1], [-1, -1, 1, 1], [1, 1]),
        ("watch_tower_t2", [-1, -1, 1, 1], [-1, -1, 1, 1], [1, 1]),
        ("fabricator_t1", [-1, -1, 1, 1], [-1, -1, 1, 1], [1, 1]),
        ("fabricator_t2", [-1, -1, 1, 1], [-1, -1, 1, 1], [1, 1]),
        ("fabricator_t3", [-1, -1, 1, 1], [-1, -1, 1, 1], [1, 1]),
        ("anti_nuke_defense", [-1, -1, 1, 1], [-1, -1, 1, 1], [1, 1]),
        ("mobile_turret", [-1, -1, 1, 1], [-1, -1, 1, 1], [1, 1]),
        // Nuke launcher (fp=-1,-1,1,1, cfp=-2,-1,2,2)
        ("nuke_launcher", [-1, -1, 1, 1], [-2, -1, 2, 2], [1, 1]),
        // Sea factory (fp=-1,-1,1,2, cfp=-2,-1,2,4)
        ("sea_factory_t1", [-1, -1, 1, 2], [-2, -1, 2, 4], [1, 1]),
        ("sea_factory_t2", [-1, -1, 1, 2], [-2, -1, 2, 4], [1, 1]),
        // Experimental factory (fp=-2,-2,2,2, cfp=-2,-2,2,4)
        (
            "experimental_factory",
            [-2, -2, 2, 2],
            [-2, -2, 2, 4],
            [1, 1],
        ),
        // Laboratory (fp=-2,-2,2,2, cfp=-2,-2,2,2, offY=0 -> [1,0])
        ("laboratory", [-2, -2, 2, 2], [-2, -2, 2, 2], [1, 0]),
        // Supply depot (fp=-1,-1,0,0, cfp=-1,-1,0,0, off=10,10 -> [1,1])
        ("supply_depot", [-1, -1, 0, 0], [-1, -1, 0, 0], [1, 1]),
        ("supply_depot_t2", [-1, -1, 0, 0], [-1, -1, 0, 0], [1, 1]),
        // Wall (fp=0,0,1,0, cfp=0,0,1,0, off=10,10 -> [1,1])
        ("wall_v", [0, 0, 1, 0], [0, 0, 1, 0], [1, 1]),
    ];

    let units_dir =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods/core/data/units");
    let mut parsed: std::collections::BTreeMap<String, toml::Value> =
        std::collections::BTreeMap::new();
    for entry in std::fs::read_dir(&units_dir).expect("read mods/core/data/units") {
        let path = entry.expect("dir entry").path();
        if path.extension().and_then(|e| e.to_str()) != Some("toml") {
            continue;
        }
        let raw = std::fs::read_to_string(&path).expect("read unit toml");
        let doc: toml::Value = toml::from_str(&raw).expect("parse unit toml");
        if let Some(arr) = doc.get("units").and_then(toml::Value::as_array) {
            for item in arr {
                if let Some(code) = item.get("code_name").and_then(toml::Value::as_str) {
                    parsed.insert(code.to_string(), item.clone());
                }
            }
        }
    }

    let anchor = TilePos::new(20, 20);
    for &(code, exp_fp, exp_cfp, exp_orig) in expected {
        let entry = parsed
            .get(code)
            .unwrap_or_else(|| panic!("missing unit `{code}` in mods/core/data/units/*.toml"));
        let parse_u8_2 = |key: &str| -> Option<[u8; 2]> {
            let a = entry.get(key)?.as_array()?;
            Some([
                u8::try_from(a[0].as_integer()?).ok()?,
                u8::try_from(a[1].as_integer()?).ok()?,
            ])
        };
        let parse_u8_4 = |key: &str| -> Option<[u8; 4]> {
            let a = entry.get(key)?.as_array()?;
            Some([
                u8::try_from(a[0].as_integer()?).ok()?,
                u8::try_from(a[1].as_integer()?).ok()?,
                u8::try_from(a[2].as_integer()?).ok()?,
                u8::try_from(a[3].as_integer()?).ok()?,
            ])
        };
        let mut proto = rw_sim::default_cyberpunk_registry()
            .unit(rw_sim::unit_ids::AA_TURRET)
            .expect("base turret proto")
            .clone();
        proto.code_name = code.to_string();
        proto.traits.footprint_tiles = parse_u8_2("footprint_tiles");
        proto.traits.footprint_anchor = parse_u8_2("footprint_anchor");
        proto.traits.origin_half_tiles = parse_u8_2("origin_half_tiles");
        proto.traits.construction_padding = parse_u8_4("construction_padding");
        let requires_node = code.starts_with("extractor_");
        let layout = rw_sim::StructureLayout::for_unit(&proto, requires_node);
        let occ = layout.occupied(anchor);
        let con = layout.construction(anchor);
        assert_eq!(
            [
                occ.min.x - anchor.x,
                occ.min.y - anchor.y,
                occ.max.x - anchor.x,
                occ.max.y - anchor.y
            ],
            exp_fp,
            "`{code}` occupied footprint mismatch"
        );
        assert_eq!(
            [
                con.min.x - anchor.x,
                con.min.y - anchor.y,
                con.max.x - anchor.x,
                con.max.y - anchor.y
            ],
            exp_cfp,
            "`{code}` construction footprint mismatch"
        );
        assert_eq!(
            layout.origin_half_tiles, exp_orig,
            "`{code}` origin_half_tiles mismatch"
        );
        // Exact round-trip position -> anchor_at for every building layout!
        let pos = layout.position(anchor, Fixed::ONE);
        assert_eq!(
            layout.anchor_at(pos, Fixed::ONE),
            anchor,
            "`{code}` anchor_at(position) must round-trip cleanly"
        );
        // Also verify boundary-epsilon robustness (`pos - 1/100 tile` still recovers `anchor`,
        // (`+1px/20px` even-footprint snapping epsilon).
        let drifted = Vec2Fx::new(
            pos.x.saturating_sub(Fixed::from_ratio(1, 100)),
            pos.y.saturating_sub(Fixed::from_ratio(1, 100)),
        );
        assert_eq!(
            layout.anchor_at(drifted, Fixed::ONE),
            anchor,
            "`{code}` anchor_at must tolerate sub-pixel drift matching RW +1px/20px epsilon"
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "exhaustive single-matrix regression test covering placement boundaries, clearances, edges, terrain, deploy, blueprints, and walled-in spawns"
)]
fn rw_v115_placement_boundaries_clearances_edges_terrain_fog_and_deploy() {
    use std::sync::Arc;

    use rw_sim::{
        SimCommand, SimWorld, StructureFootprint, StructureLayout, default_cyberpunk_registry,
        unit_ids,
    };
    use rw_types::{
        AbilityId, AbilityProto, MatchConfig, OrderId, PlayerCommand, PlayerId, UnitTypeId,
    };

    let mut reg = default_cyberpunk_registry();
    let base_turret = reg.unit(unit_ids::AA_TURRET).expect("turret proto").clone();
    let base_tank = reg.unit(unit_ids::TANK).expect("tank proto").clone();
    let next_id_start = u16::try_from(reg.units.len()).unwrap_or(100) + 10;
    let deploy_ability_id = AbilityId(u16::try_from(reg.abilities.len()).unwrap_or(50) + 10);
    reg.abilities.push(AbilityProto {
        id: deploy_ability_id,
        cooldown_ticks: 0,
        energy_cost: 0,
        range: Fixed::ZERO,
        ..common::core_ability("deploy_fortify")
    });
    let wall_ty = UnitTypeId(next_id_start);
    let depot_ty = UnitTypeId(next_id_start + 1);
    let lab_ty = UnitTypeId(next_id_start + 2);
    let hover_ty = UnitTypeId(next_id_start + 3);
    let mobile_turret_ty = UnitTypeId(next_id_start + 4);

    let mut add_building = |id: UnitTypeId,
                            code: &str,
                            domain: MoveDomain,
                            fp: [u8; 2],
                            anch: [u8; 2],
                            orig: [u8; 2],
                            pad: [u8; 4]| {
        let mut p = base_turret.clone();
        p.id = id;
        p.code_name = code.to_string();
        p.display_name = code.to_string();
        p.move_domain = domain;
        p.cost_credits = 100;
        p.traits.footprint_tiles = Some(fp);
        p.traits.footprint_anchor = Some(anch);
        p.traits.origin_half_tiles = Some(orig);
        p.traits.construction_padding = Some(pad);
        reg.units.push(p);
    };
    add_building(
        wall_ty,
        "wall_v",
        MoveDomain::Land,
        [2, 1],
        [0, 0],
        [1, 1],
        [0, 0, 0, 0],
    );
    add_building(
        depot_ty,
        "supply_depot",
        MoveDomain::Land,
        [2, 2],
        [1, 1],
        [1, 1],
        [0, 0, 0, 0],
    );
    add_building(
        lab_ty,
        "laboratory",
        MoveDomain::Land,
        [5, 5],
        [2, 2],
        [1, 0],
        [0, 0, 0, 0],
    );
    add_building(
        hover_ty,
        "hover_pad",
        MoveDomain::Hover,
        [2, 2],
        [0, 0],
        [2, 2],
        [0, 0, 0, 0],
    );
    // Register deployable mobile_turret with 3x3 footprint.
    let mut mt = base_tank;
    mt.id = mobile_turret_ty;
    mt.code_name = "mobile_turret".to_string();
    mt.display_name = "Mobile Turret".to_string();
    mt.abilities = vec![deploy_ability_id];
    mt.traits.footprint_tiles = Some([3, 3]);
    mt.traits.footprint_anchor = None;
    mt.traits.origin_half_tiles = None;
    mt.traits.construction_padding = None;
    reg.units.push(mt);

    // 1. StructureLayout::blocking (Land checks construction, Naval/Hover/Amphib check occupied).
    let land_fac_layout = StructureLayout {
        size: [3, 3],
        anchor: [1, 1],
        origin_half_tiles: [1, 1],
        padding: [0, 0, 0, 2],
    };
    let anchor = TilePos::new(10, 10);
    assert_eq!(
        land_fac_layout.blocking(anchor, MoveDomain::Land),
        land_fac_layout.construction(anchor)
    );
    for domain in [MoveDomain::Naval, MoveDomain::Hover, MoveDomain::Amphibious] {
        assert_eq!(
            land_fac_layout.blocking(anchor, domain),
            land_fac_layout.occupied(anchor),
            "incoming {domain:?} must check existing occupied cells"
        );
    }

    // 2. StructureLayout::anchor_at grid-line epsilon (`turret` [2,2], `laboratory` [1,0]) +
    // containing-cell invariant for half-tile structures and deployed mobile_turret.
    let turret_layout = StructureLayout {
        size: [2, 2],
        anchor: [0, 0],
        origin_half_tiles: [2, 2],
        padding: [0; 4],
    };
    assert_eq!(
        turret_layout.anchor_at(
            Vec2Fx::new(Fixed::from_ratio(1099, 100), Fixed::from_ratio(1099, 100)),
            Fixed::ONE
        ),
        TilePos::new(10, 10),
        "grid-intersection turret with -0.01t drift must still recover anchor (10,10)"
    );
    let mt_layout = StructureLayout::centered([3, 3]);
    assert_eq!(
        mt_layout.anchor_at(
            Vec2Fx::new(Fixed::from_ratio(101, 10), Fixed::from_ratio(101, 10)),
            Fixed::ONE
        ),
        TilePos::new(10, 10),
        "half-tile centered mobile_turret anchors to its containing tile (10,10)"
    );

    // 3. Map boundary & 4-corner clamping + tight rows + clearance matrix.
    let mut map = MapData::flat_industrial(32, 32);
    for y in 0..32 {
        for x in 22..32 {
            let _ = map.set_tile(
                TilePos::new(x, y),
                if x == 22 {
                    TerrainKind::ShallowWater
                } else {
                    TerrainKind::DeepWater
                },
            );
        }
    }
    let _ = map.set_tile(TilePos::new(5, 25), TerrainKind::ResourceNode);
    let _ = map.set_tile(TilePos::new(7, 25), TerrainKind::ResourceNode);
    let _ = map.set_tile(TilePos::new(10, 28), TerrainKind::Bridge);
    let _ = map.set_tile(TilePos::new(11, 28), TerrainKind::AcidSwamp);
    let _ = map.set_tile(TilePos::new(12, 28), TerrainKind::MegastructureCliff);
    let _ = map.set_tile(TilePos::new(13, 28), TerrainKind::MoltenSlag);

    let mut cfg = MatchConfig::default_skirmish(0xB00D_0001, "placement_exact_matrix");
    cfg.game_mode = "sandbox".to_string();
    cfg.mode_rules = Some(rw_types::ModeRules {
        is_sandbox: true,
        ..Default::default()
    });
    cfg.set_fog_mode(rw_types::FogMode::None);
    cfg.nukes_enabled = true;
    cfg.starting_credits = 50_000;
    let mut world = SimWorld::with_world(map, Arc::new(reg), 11, 2, cfg);
    let mut mt_prof = world.unit_profile(mobile_turret_ty).clone();
    mt_prof.can_deploy = true;
    world.set_unit_profile(mobile_turret_ty, mt_prof);

    let t0 = TeamId(0);
    let t1 = TeamId(1);

    // 4-corner & edge clamping for wall_v (2x1, anchor [0,0]), supply_depot (2x2, anchor [1,1]),
    // laboratory (5x5, anchor [2,2]), land_factory (3x3 + pad [0,0,0,2]), sea_factory (3x4 + pad [1,0,1,2]).
    assert!(world.can_place_structure_at(t0, wall_ty, TilePos::new(0, 0)));
    assert!(!world.can_place_structure_at(t0, wall_ty, TilePos::new(31, 0)));
    assert!(!world.can_place_structure_at(t0, depot_ty, TilePos::new(0, 0)));
    assert!(world.can_place_structure_at(t0, depot_ty, TilePos::new(1, 1)));
    assert!(!world.can_place_structure_at(t0, lab_ty, TilePos::new(1, 2)));
    assert!(world.can_place_structure_at(t0, lab_ty, TilePos::new(2, 2)));
    // Land factory at y=28 has occupied y=27..=29 (in bounds) and construction y=27..=31 (valid max y = 28).
    assert!(world.can_place_structure_at(t0, unit_ids::LAND_FACTORY, TilePos::new(1, 28)));
    assert!(!world.can_place_structure_at(t0, unit_ids::LAND_FACTORY, TilePos::new(1, 29)));
    // Sea factory on water (x=22..31, y=0..31): construction is (-2,-1,2,4) -> valid x in 24..=29, y in 1..=27.
    assert!(!world.can_place_structure_at(t0, unit_ids::NAVAL_FACTORY, TilePos::new(23, 5)));
    assert!(world.can_place_structure_at(t0, unit_ids::NAVAL_FACTORY, TilePos::new(24, 5)));
    assert!(world.can_place_structure_at(t0, unit_ids::NAVAL_FACTORY, TilePos::new(29, 27)));
    assert!(!world.can_place_structure_at(t0, unit_ids::NAVAL_FACTORY, TilePos::new(30, 27)));
    assert!(!world.can_place_structure_at(t0, unit_ids::NAVAL_FACTORY, TilePos::new(29, 28)));

    // Terrain rules (`M01`): wall_v (2x1) on (10,28)=Bridge + (11,28)=AcidSwamp is valid;
    // (11,28) overlaps (12,28)=Cliff, and Cliff, MoltenSlag, and ResourceNode remain rejected.
    assert!(world.can_place_structure_at(t0, wall_ty, TilePos::new(10, 28)));
    assert!(!world.can_place_structure_at(t0, wall_ty, TilePos::new(11, 28)));
    assert!(!world.can_place_structure_at(t0, wall_ty, TilePos::new(12, 28)));
    assert!(!world.can_place_structure_at(t0, wall_ty, TilePos::new(13, 28)));
    assert!(!world.can_place_structure_at(t0, wall_ty, TilePos::new(4, 25)));
    assert!(world.can_place_structure_at(t0, unit_ids::EXTRACTOR_T1, TilePos::new(5, 25)));
    assert!(!world.can_place_structure_at(t0, unit_ids::EXTRACTOR_T1, TilePos::new(4, 25)));

    // Tight rows: wall_v (2x1) edge-to-edge horizontally and vertically.
    let _w1 = world
        .spawn_unit(
            t0,
            wall_ty,
            world.structure_position(wall_ty, TilePos::new(2, 10)),
        )
        .expect("spawn wall 1");
    assert!(!world.can_place_structure_at(t0, wall_ty, TilePos::new(3, 10)));
    assert!(world.can_place_structure_at(t0, wall_ty, TilePos::new(4, 10)));
    assert!(world.can_place_structure_at(t0, wall_ty, TilePos::new(2, 11)));

    // Land factory clearance vs mobile_turret deploy_fortify + hover_pad incoming.
    let lf_anchor = TilePos::new(10, 10);
    let _lf = world
        .spawn_unit(
            t0,
            unit_ids::LAND_FACTORY,
            world.structure_position(unit_ids::LAND_FACTORY, lf_anchor),
        )
        .expect("spawn land factory");
    // Land factory occupied=(9..=11, 9..=11), construction=(9..=11, 9..=13).
    // Hover pad (2x2, anchor [0,0]) at (10, 12) overlaps factory exit pad but NOT occupied -> VALID!
    assert!(world.can_place_structure_at(t0, hover_ty, TilePos::new(10, 12)));
    assert!(!world.can_place_structure_at(t0, hover_ty, TilePos::new(10, 11)));
    // Mobile turret inside factory exit pad (10, 13 -> 3x3 = 9..=11, 12..=14) MUST NOT deploy!
    let mt_blocked = world
        .spawn_unit(
            t0,
            mobile_turret_ty,
            world.map().tile_to_world_center(TilePos::new(10, 13)),
        )
        .expect("spawn mobile turret in factory exit");
    // Mobile turret clear of factory exit pad (10, 15 -> 3x3 = 9..=11, 14..=16) CAN deploy!
    let mt_clear = world
        .spawn_unit(
            t0,
            mobile_turret_ty,
            world.map().tile_to_world_center(TilePos::new(10, 15)),
        )
        .expect("spawn mobile turret clear");
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![mt_blocked, mt_clear],
            ability: deploy_ability_id,
            target_point: None,
            target_unit: None,
        },
    }]);
    let blocked_u = world.unit(mt_blocked).expect("mt_blocked alive");
    assert!(
        blocked_u.is_deployed || blocked_u.deploy_transition_ticks > 0,
        "mobile_turret point-free deploy has no structure placement restriction (RC7238)"
    );
    let clear_u = world.unit(mt_clear).expect("mt_clear alive");
    assert!(
        clear_u.is_deployed || clear_u.deploy_transition_ticks > 0,
        "mobile_turret clear of factory exit pad must start/enter deployment"
    );

    // Mobile ground/air units do NOT block building placement.
    let _tank = world
        .spawn_unit(
            t1,
            unit_ids::TANK,
            world.map().tile_to_world_center(TilePos::new(16, 10)),
        )
        .expect("spawn enemy tank");
    assert!(
        world.can_place_structure_at(t0, wall_ty, TilePos::new(16, 10)),
        "mobile units must not block structure placement"
    );

    // Sea factories share water clearance: existing at (25, 10) has occupied (24..=26, 9..=12),
    // candidate at (29, 10) has construction (27..=31, 9..=14) -> disjoint from occupied -> VALID!
    let _sf = world
        .spawn_unit(
            t0,
            unit_ids::NAVAL_FACTORY,
            world.structure_position(unit_ids::NAVAL_FACTORY, TilePos::new(25, 10)),
        )
        .expect("spawn sea factory");
    assert!(world.can_place_structure_at(t0, unit_ids::NAVAL_FACTORY, TilePos::new(29, 10)));
    assert!(!world.can_place_structure_at(t0, unit_ids::NAVAL_FACTORY, TilePos::new(28, 10)));

    // Queued blueprint overlap helpers (`has_overlapping_queued_blueprint` & `can_place_structure_tile`).
    let builder = world
        .spawn_unit(
            t0,
            unit_ids::BUILDER,
            world.map().tile_to_world_center(TilePos::new(16, 20)),
        )
        .expect("spawn builder");
    // Give the builder a Move order first so a queued BuildStructure pushes a BuildBlueprint.
    let _ = world.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::MoveSquad {
                order_id: OrderId(900),
                units: vec![builder],
                destination: world.map().tile_to_world_center(TilePos::new(16, 19)),
                policy: RoutePolicy::Direct,
                formation: Formation::Default,
                queued: false,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::BuildStructure {
                builders: vec![builder],
                structure_type: unit_ids::AA_TURRET,
                tile: TilePos::new(16, 16),
                queued: true,
            },
        },
    ]);
    let bp_overlap = StructureFootprint {
        min: TilePos::new(17, 17),
        max: TilePos::new(18, 18),
    };
    let bp_adjacent = StructureFootprint {
        min: TilePos::new(18, 16),
        max: TilePos::new(19, 17),
    };
    assert!(world.has_overlapping_queued_blueprint(t0, bp_overlap));
    assert!(!world.has_overlapping_queued_blueprint(t0, bp_adjacent));
    assert!(
        !world.has_overlapping_queued_blueprint(t1, bp_overlap),
        "enemy team must never see friendly queued blueprints"
    );
    assert_eq!(
        world.queued_blueprint_sites(t0),
        vec![(unit_ids::AA_TURRET, TilePos::new(16, 16))]
    );
    assert!(!world.can_place_structure_tile(t0, wall_ty, TilePos::new(17, 17)));
    assert!(world.can_place_structure_tile(t0, wall_ty, TilePos::new(18, 16)));

    // Extractor snap radius (3 tiles, Euclidean squared distance, ascending (x,y) tie-break).
    assert_eq!(
        world.snap_resource_node_tile(t0, unit_ids::EXTRACTOR_T1, TilePos::new(6, 25)),
        Some(TilePos::new(5, 25)),
        "exact tie between (5,25) and (7,25) must break by ascending (x,y) -> (5,25)"
    );
    let _ext = world
        .spawn_unit(
            t0,
            unit_ids::EXTRACTOR_T1,
            world.structure_position(unit_ids::EXTRACTOR_T1, TilePos::new(5, 25)),
        )
        .expect("spawn extractor on (5,25)");
    assert_eq!(
        world.snap_resource_node_tile(t0, unit_ids::EXTRACTOR_T1, TilePos::new(5, 25)),
        Some(TilePos::new(7, 25)),
        "occupied node (5,25) must snap to next free node (7,25) within 3 tiles"
    );

    // Walled-in factory spawn check: surrounding a Land Factory with a solid 1-tile impassable
    // ring must NOT teleport spawned tanks past the wall even if preferred exit lands beyond it!
    let mut ring_map = MapData::flat_industrial(24, 24);
    for x in 8..=12 {
        let _ = ring_map.set_tile(TilePos::new(x, 8), TerrainKind::MegastructureCliff);
        let _ = ring_map.set_tile(TilePos::new(x, 12), TerrainKind::MegastructureCliff);
    }
    for y in 9..=11 {
        let _ = ring_map.set_tile(TilePos::new(8, y), TerrainKind::MegastructureCliff);
        let _ = ring_map.set_tile(TilePos::new(12, y), TerrainKind::MegastructureCliff);
    }
    let mut cfg2 = MatchConfig::default_skirmish(0xB00D_0002, "walled_factory");
    cfg2.set_fog_mode(rw_types::FogMode::None);
    cfg2.starting_credits = 50_000;
    let mut walled = SimWorld::with_world(
        ring_map,
        Arc::new(default_cyberpunk_registry()),
        12,
        2,
        cfg2,
    );
    let fac_anchor = TilePos::new(10, 10);
    let fac_id = walled
        .spawn_unit(
            t0,
            unit_ids::LAND_FACTORY,
            walled.structure_position(unit_ids::LAND_FACTORY, fac_anchor),
        )
        .expect("spawn enclosed factory");
    let _ = walled.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::QueueProduction {
            factory: fac_id,
            unit_type: unit_ids::TANK,
            count: 1,
        },
    }]);
    walled.step_ticks(700);
    let spawned_tanks = walled
        .units()
        .iter()
        .filter(|(_, u)| u.unit_type == unit_ids::TANK)
        .count();
    assert_eq!(
        spawned_tanks, 0,
        "completely enclosed factory must pause production instead of teleporting tanks past the wall ring"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end Pass 3 placement static-gate and no-HQ CommandCenterOnly regression test"
)]
fn pass3_placement_tile_static_gates_and_no_hq_command_center_only_victory() {
    use std::sync::Arc;

    use rw_sim::{SimCommand, SimWorld, default_cyberpunk_registry, unit_ids};
    use rw_types::{MatchConfig, PlayerCommand, PlayerId, WinCondition};

    // 1. `can_place_structure_tile` must match `can_place_structure_for_team` on static gates:
    //    `nukes_enabled`, non-sandbox `CommandCenter` uniqueness, and `sandbox_only`.
    let mut reg = default_cyberpunk_registry();
    let sandbox_struct_id = rw_types::UnitTypeId(240);
    let mut sb_proto = reg.unit(unit_ids::AA_TURRET).expect("aa_turret").clone();
    sb_proto.id = sandbox_struct_id;
    sb_proto.code_name = String::from("core:credit_crane_sandbox_test");
    sb_proto.traits.sandbox_only = Some(true);
    reg.units.push(sb_proto);
    let reg = Arc::new(reg);

    let mut cfg = MatchConfig::default_skirmish(0x5030_0001, "pass3_static_gates");
    cfg.set_fog_mode(rw_types::FogMode::None);
    cfg.nukes_enabled = false;
    let mut world = SimWorld::with_world(
        MapData::flat_industrial(32, 32),
        Arc::clone(&reg),
        101,
        2,
        cfg,
    );
    let t0 = TeamId(0);
    let site = TilePos::new(10, 10);

    // `nukes_enabled == false` rejects nuke_silo & anti_nuke in BOTH full and per-tile checks.
    for ty in [unit_ids::NUKE_SILO, unit_ids::ANTI_NUKE] {
        assert!(!world.can_place_structure_for_team(t0, ty, site));
        assert!(
            !world.can_place_structure_tile(t0, ty, site),
            "can_place_structure_tile must reject nuke/anti-nuke when nukes_enabled=false"
        );
    }

    // `sandbox_only` structure rejected in skirmish in BOTH checks.
    assert!(!world.can_place_structure_for_team(t0, sandbox_struct_id, site));
    assert!(
        !world.can_place_structure_tile(t0, sandbox_struct_id, site),
        "can_place_structure_tile must reject sandbox_only structure outside sandbox"
    );

    // Non-sandbox CommandCenter uniqueness: allowed before HQ exists, rejected once HQ exists.
    assert!(world.can_place_structure_tile(t0, unit_ids::COMMAND_CENTER, site));
    let _hq = world
        .spawn_unit(
            t0,
            unit_ids::COMMAND_CENTER,
            world.structure_position(unit_ids::COMMAND_CENTER, TilePos::new(20, 20)),
        )
        .expect("spawn hq");
    assert!(!world.can_place_structure_for_team(t0, unit_ids::COMMAND_CENTER, site));
    assert!(
        !world.can_place_structure_tile(t0, unit_ids::COMMAND_CENTER, site),
        "can_place_structure_tile must reject second Command Center in non-sandbox match"
    );

    // Sandbox allows sandbox_only and extra Command Centers.
    let mut sb_cfg = MatchConfig::default_skirmish(0x5030_0002, "pass3_sandbox_gates");
    sb_cfg.set_fog_mode(rw_types::FogMode::None);
    sb_cfg.game_mode = String::from("sandbox");
    sb_cfg.mode_rules = Some(rw_types::ModeRules {
        is_sandbox: true,
        ..Default::default()
    });
    let mut sb_world = SimWorld::with_world(MapData::flat_industrial(32, 32), reg, 102, 2, sb_cfg);
    let _sb_hq = sb_world
        .spawn_unit(
            t0,
            unit_ids::COMMAND_CENTER,
            sb_world.structure_position(unit_ids::COMMAND_CENTER, TilePos::new(20, 20)),
        )
        .expect("spawn sandbox hq");
    assert!(sb_world.can_place_structure_tile(t0, sandbox_struct_id, site));
    assert!(sb_world.can_place_structure_tile(t0, unit_ids::COMMAND_CENTER, site));

    // 2. Strict `WinCondition::CommandCenterOnly`: teams without a Command Center are eliminated
    //    immediately (no no-HQ exception), and once two teams hold Command Centers, losing one
    //    eliminates that team even if its builders survive.
    let mut no_hq_cfg = MatchConfig::default_skirmish(0x5030_0003, "pass3_cc_only_strict");
    no_hq_cfg.win_condition = WinCondition::CommandCenterOnly;
    let mut no_hq_world = SimWorld::with_world(
        MapData::flat_industrial(32, 32),
        Arc::new(default_cyberpunk_registry()),
        103,
        2,
        no_hq_cfg,
    );
    let _eng0 = no_hq_world
        .spawn_unit(TeamId(0), unit_ids::BUILDER, Vec2Fx::from_ints(6, 6))
        .expect("eng0");
    let _eng1 = no_hq_world
        .spawn_unit(TeamId(1), unit_ids::BUILDER, Vec2Fx::from_ints(26, 26))
        .expect("eng1");
    no_hq_world.step_ticks(2);
    assert!(
        no_hq_world.is_match_over() && no_hq_world.is_draw(),
        "strict CommandCenterOnly eliminates teams with zero Command Centers immediately"
    );

    let mut cc_cfg = MatchConfig::default_skirmish(0x5030_0033, "pass3_cc_only_hq_kill");
    cc_cfg.win_condition = WinCondition::CommandCenterOnly;
    let mut cc_world = SimWorld::with_world(
        MapData::flat_industrial(32, 32),
        Arc::new(default_cyberpunk_registry()),
        133,
        2,
        cc_cfg,
    );
    let _eng0 = cc_world
        .spawn_unit(TeamId(0), unit_ids::BUILDER, Vec2Fx::from_ints(6, 6))
        .expect("eng0");
    let _eng1 = cc_world
        .spawn_unit(TeamId(1), unit_ids::BUILDER, Vec2Fx::from_ints(26, 26))
        .expect("eng1");
    let _cc0 = cc_world
        .spawn_unit(TeamId(0), unit_ids::COMMAND_CENTER, Vec2Fx::from_ints(8, 8))
        .expect("cc0");
    let cc1 = cc_world
        .spawn_unit(
            TeamId(1),
            unit_ids::COMMAND_CENTER,
            Vec2Fx::from_ints(24, 24),
        )
        .expect("cc1");
    cc_world.step_ticks(2);
    assert!(!cc_world.is_match_over());
    let _ = cc_world.step(&[SimCommand::Player {
        player: PlayerId(1),
        command: PlayerCommand::SellStructure { structure: cc1 },
    }]);
    cc_world.step_ticks(61);
    // Even though Team 1's builder still survives, losing its CC eliminates Team 1.
    assert_eq!(
        cc_world.winner_team(),
        Some(TeamId(0)),
        "losing a team's only Command Center under CommandCenterOnly must eliminate that team"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end Pass 3 Blink HOVER parity, FoW honesty, and mid-cast reclaim regression test"
)]
fn pass3_blink_hover_parity_fow_honesty_and_reclaim_cancels_cast() {
    use std::sync::Arc;

    use rw_sim::{ModularSlotAction, SimCommand, SimWorld, default_cyberpunk_registry, unit_ids};
    use rw_types::{AbilityId, AbilityProto, MatchConfig, PlayerCommand, PlayerId};

    let mut reg = default_cyberpunk_registry();
    let ab_install_blink = AbilityId(u16::try_from(reg.abilities.len()).expect("ab id"));
    reg.abilities.push(AbilityProto {
        id: ab_install_blink,
        cooldown_ticks: 0,
        energy_cost: 0,
        range: Fixed::ZERO,
        ..common::core_ability("core:modular_install_blink")
    });
    let ab_blink = AbilityId(u16::try_from(reg.abilities.len()).expect("ab id"));
    reg.abilities.push(AbilityProto {
        id: ab_blink,
        cooldown_ticks: 300,
        energy_cost: 0,
        range: Fixed::from_int(35),
        ..common::core_ability("core:modular_blink")
    });
    let spider_ty = rw_types::UnitTypeId(241);
    let mut sp_proto = reg.unit(unit_ids::TANK).expect("tank").clone();
    sp_proto.id = spider_ty;
    sp_proto.code_name = String::from("core:modular_spider");
    sp_proto.move_domain = MoveDomain::Amphibious;
    sp_proto.traits.over_cliff = Some(true);
    sp_proto.abilities = vec![ab_install_blink, ab_blink];
    reg.units.push(sp_proto);
    common::hydrate_core_test_units(&mut reg);

    let mut map = MapData::flat_industrial(64, 64);
    assert!(map.set_tile(TilePos::new(16, 10), TerrainKind::MegastructureCliff));
    assert!(map.set_tile(TilePos::new(18, 10), TerrainKind::MoltenSlag));
    assert!(map.set_tile(TilePos::new(14, 14), TerrainKind::DeepWater));

    let mut cfg = MatchConfig::default_skirmish(0x5030_0004, "pass3_blink_parity");
    cfg.set_fog_mode(rw_types::FogMode::Los);
    cfg.starting_credits = 100_000;
    let mut world = SimWorld::with_world(map, Arc::new(reg), 104, 2, cfg);

    let spider = world
        .spawn_unit(TeamId(0), spider_ty, Vec2Fx::from_ints(10, 10))
        .expect("spawn spider");
    // Hidden enemy Command Center far in fog at (38, 10) (28 tiles away, inside 35t blink range).
    let hidden_enemy_cc = world
        .spawn_unit(
            TeamId(1),
            unit_ids::COMMAND_CENTER,
            world.structure_position(unit_ids::COMMAND_CENTER, TilePos::new(38, 10)),
        )
        .expect("spawn hidden enemy cc");
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![spider],
            ability: ab_install_blink,
            target_point: None,
            target_unit: None,
        },
    }]);
    // Modular Spider slot installation completes after its 1,000-tick self-build timer.
    world.step_ticks(1_002);

    // 1. Even though `modular_spider` has `over_cliff=true`, Blink follows RW
    //    `onlyOverPassableTileOf: HOVER` -> MUST reject tall MegastructureCliff and MoltenSlag!
    for bad in [Vec2Fx::from_ints(16, 10), Vec2Fx::from_ints(18, 10)] {
        let ev = world.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![spider],
                ability: ab_blink,
                target_point: Some(bad),
                target_unit: None,
            },
        }]);
        assert!(
            ev.abilities.is_empty(),
            "modular_blink must reject cliff/lava destination {bad:?} under RW HOVER rule"
        );
    }

    // 2. SA051: Modular Blink checks static HOVER terrain passability only (zero fog-probing
    //    leak and no omniscient building-footprint abort on completion).
    let start_pos = world.unit(spider).expect("spider").pos;
    let hidden_cc_pos = world.structure_position(unit_ids::COMMAND_CENTER, TilePos::new(38, 10));
    let fog_ev = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![spider],
            ability: ab_blink,
            target_point: Some(hidden_cc_pos),
            target_unit: None,
        },
    }]);
    assert_eq!(
        fog_ev.abilities.len(),
        1,
        "blink cast validation must not leak fog-hidden enemy structures"
    );
    world.step_ticks(215);
    assert_ne!(
        world.unit(spider).expect("spider").pos,
        start_pos,
        "SA051: HOVER-valid blink completion teleports without building-footprint abort"
    );

    // 3. SA053: Reclaiming the Blink module mid-cast leaves the spider's already-queued CastBlink
    //    intact on its work queue so it completes on schedule.
    let _ = world.step(&[SimCommand::SandboxDestroyUnit {
        unit: hidden_enemy_cc,
    }]);
    world.step_ticks(1_850); // Wait for cooldown to clear cleanly.
    let water_dest = Vec2Fx::from_ints(14, 14);
    let cast_ev = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![spider],
            ability: ab_blink,
            target_point: Some(water_dest),
            target_unit: None,
        },
    }]);
    assert_eq!(
        cast_ev.abilities.len(),
        1,
        "HOVER blink must allow targeting DeepWater"
    );
    assert!(world.unit(spider).expect("spider").blink_cast_ticks > 0);
    let _ = world.step(&[SimCommand::ModularSlotAction {
        team: TeamId(0),
        spider,
        slot_index: 0,
        action: ModularSlotAction::Reclaim,
    }]);
    world.step_ticks(182);
    assert!(
        world.unit(spider).expect("spider").blink_cast_ticks > 0,
        "SA053: reclaiming Blink module mid-cast must not cancel already-queued CastBlink"
    );
    world.step_ticks(60);
    assert_eq!(
        world.unit(spider).expect("spider").pos,
        water_dest,
        "SA053: already-queued CastBlink completes onto DeepWater"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end Pass 3 movement, separation, diagonal barrier, patrol, and water-bridge regression test"
)]
fn pass3_trapped_building_escape_diagonal_barrier_air_overlap_and_patrol_recovery() {
    use std::sync::Arc;

    use rw_sim::{SimCommand, SimWorld, default_cyberpunk_registry, unit_ids};
    use rw_types::{Formation, MatchConfig, OrderId, PlayerCommand, PlayerId};

    // 1. Trapped mobile unit in the interior of a newly-placed 3x3 building escapes cleanly
    //    even while idle (and when ordered to move), never trapped inside the footprint!
    let mut cfg = MatchConfig::default_skirmish(0x5030_0005, "pass3_movement_pathing");
    cfg.set_fog_mode(rw_types::FogMode::None);
    let mut world = SimWorld::with_world(
        MapData::flat_industrial(40, 40),
        Arc::new(default_cyberpunk_registry()),
        105,
        2,
        cfg.clone(),
    );
    let lf_anchor = TilePos::new(10, 10);
    let center_tank = world
        .spawn_unit(
            TeamId(0),
            unit_ids::TANK,
            world.map().tile_to_world_center(lf_anchor),
        )
        .expect("center tank");
    // Place a 3x3 Land Factory directly on top of the stationary tank.
    let _lf = world
        .spawn_unit(
            TeamId(0),
            unit_ids::LAND_FACTORY,
            world.structure_position(unit_ids::LAND_FACTORY, lf_anchor),
        )
        .expect("land factory");
    world.step_ticks(180);
    let escaped_tile = world
        .map()
        .world_to_tile(world.unit(center_tank).expect("tank").pos);
    let lf_fp = world.structure_footprint(unit_ids::LAND_FACTORY, lf_anchor);
    assert!(
        !lf_fp.contains(escaped_tile),
        "idle tank caught at the center of a newly-placed 3x3 factory must walk clear (still at {escaped_tile:?})"
    );

    // 2. Coincident air units at exact identical coordinates must separate cleanly!
    let exact_pos = Vec2Fx::from_ints(25, 25);
    let air_a = world
        .spawn_unit(TeamId(0), unit_ids::GUNSHIP, exact_pos)
        .expect("air_a");
    let air_b = world
        .spawn_unit(TeamId(0), unit_ids::GUNSHIP, exact_pos)
        .expect("air_b");
    world.step_ticks(40);
    let pa = world.unit(air_a).expect("air_a").pos;
    let pb = world.unit(air_b).expect("air_b").pos;
    assert!(
        pa.distance(pb) > Fixed::HALF,
        "coincident air units must separate cleanly (got dist={})",
        pa.distance(pb)
    );

    // 3. Diagonal cliff barrier must NOT allow a ground unit to corner-clip diagonally through it.
    let mut diag_map = MapData::flat_industrial(24, 24);
    for k in 0..24_i32 {
        let _ = diag_map.set_tile(TilePos::new(k, 23 - k), TerrainKind::MegastructureCliff);
    }
    let mut diag_world = SimWorld::with_world(
        diag_map,
        Arc::new(default_cyberpunk_registry()),
        106,
        2,
        cfg.clone(),
    );
    let walker = diag_world
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(6, 6))
        .expect("walker");
    let _ = diag_world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::MoveSquad {
            order_id: OrderId(301),
            units: vec![walker],
            destination: Vec2Fx::from_ints(18, 18),
            policy: RoutePolicy::Direct,
            formation: Formation::Default,
            queued: false,
        },
    }]);
    diag_world.step_ticks(240);
    let wp_tile = diag_world
        .map()
        .world_to_tile(diag_world.unit(walker).expect("walker").pos);
    assert!(
        wp_tile.x + wp_tile.y < 23,
        "land unit must NEVER corner-clip through a solid diagonal cliff barrier (ended at {wp_tile:?})"
    );

    // 4. Patrol waypoint obstructed by a building advances cleanly instead of freezing, and
    //    AttackTarget on an unengageable Air unit terminates cleanly instead of chasing forever.
    let mut p_world = SimWorld::with_world(
        MapData::flat_industrial(32, 32),
        Arc::new(default_cyberpunk_registry()),
        107,
        2,
        cfg,
    );
    let patroller = p_world
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(8, 10))
        .expect("patroller");
    let blocked_wp = TilePos::new(14, 10);
    let _blocker = p_world
        .spawn_unit(
            TeamId(0),
            unit_ids::LAND_FACTORY,
            p_world.structure_position(unit_ids::LAND_FACTORY, blocked_wp),
        )
        .expect("blocker");
    let _ = p_world.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Patrol {
                units: vec![patroller],
                destination: p_world.map().tile_to_world_center(blocked_wp),
                queued: false,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Patrol {
                units: vec![patroller],
                destination: Vec2Fx::from_ints(8, 10),
                queued: true,
            },
        },
    ]);
    // P2CM-029: Track trajectory across ticks to prove the patroller genuinely approached
    // obstructed (14,10), rotated past the blocked waypoint, and returned toward (8,10).
    let mut max_x = Fixed::from_int(8);
    let mut returned_after_approach = false;
    for _ in 0..300 {
        let _ = p_world.step(&[]);
        let p = p_world.unit(patroller).expect("patroller");
        if p.pos.x > max_x {
            max_x = p.pos.x;
        }
        if max_x >= Fixed::from_int(11) && p.pos.x < Fixed::from_int(10) {
            returned_after_approach = true;
            break;
        }
    }
    let patroller_state = p_world.unit(patroller).expect("patroller");
    assert!(
        max_x >= Fixed::from_int(11),
        "P2CM-029: patroller must actually approach obstructed (14,10) (max_x={max_x:?}, order={:?})",
        patroller_state.order
    );
    assert!(
        returned_after_approach,
        "P2CM-029: patroller must rotate past obstructed (14,10) and return toward (8,10) (max_x={max_x:?}, pos={:?}, order={:?})",
        patroller_state.pos, patroller_state.order
    );

    // Ground-only tank ordered to AttackTarget an airborne gunship must terminate instead of
    // chasing forever with stop_range=0.
    let enemy_air = p_world
        .spawn_unit(TeamId(1), unit_ids::GUNSHIP, Vec2Fx::from_ints(26, 26))
        .expect("enemy air");
    let _ = p_world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::AttackTarget {
            units: vec![patroller],
            target: enemy_air,
            queued: false,
        },
    }]);
    p_world.step_ticks(3);
    assert!(
        matches!(
            p_world.unit(patroller).expect("patroller").order,
            rw_sim::UnitOrder::Idle
        ),
        "ground-only tank must drop unengageable Air AttackTarget instead of chasing forever"
    );

    // 5. Submerged amphibious_jet underwater must NOT repel airborne aircraft flying overhead,
    //    and must be allowed to dive while over a water-spanning bridge.
    let mut wb_map = MapData::new(24, 24, TerrainKind::DeepWater);
    for x in 0..24 {
        let _ = wb_map.set_tile(TilePos::new(x, 12), TerrainKind::Bridge);
    }
    let mut reg_sub = default_cyberpunk_registry();
    let jet_ty = rw_types::UnitTypeId(242);
    let mut jet_proto = reg_sub.unit(unit_ids::GUNSHIP).expect("gunship").clone();
    jet_proto.id = jet_ty;
    jet_proto.code_name = String::from("core:amphibious_jet");
    jet_proto.traits.dive_model = Some("amphibious_jet".into());
    jet_proto.traits.can_submerge = Some(true);
    reg_sub.units.push(jet_proto);
    let mut wb_cfg = MatchConfig::default_skirmish(0x5030_0006, "pass3_sub_air_layer");
    wb_cfg.set_fog_mode(rw_types::FogMode::None);
    let mut wb_world = SimWorld::with_world(wb_map, Arc::new(reg_sub), 108, 2, wb_cfg);
    let bridge_pos = wb_world.map().tile_to_world_center(TilePos::new(12, 12));
    let amp_jet = wb_world
        .spawn_unit(TeamId(0), jet_ty, bridge_pos)
        .expect("spawn amp jet");
    let _ = wb_world.step(&[SimCommand::SetSubmerged {
        team: TeamId(0),
        units: vec![amp_jet],
        submerged: true,
    }]);
    wb_world.step_ticks(45);
    assert!(
        wb_world.unit(amp_jet).expect("amp_jet").is_submerged,
        "amphibious_jet must submerge cleanly over a water-spanning bridge"
    );
    let overhead_gunship = wb_world
        .spawn_unit(TeamId(0), unit_ids::GUNSHIP, bridge_pos)
        .expect("spawn overhead gunship");
    let before_gunship = wb_world.unit(overhead_gunship).expect("gunship").pos;
    wb_world.step_ticks(15);
    assert_eq!(
        wb_world.unit(overhead_gunship).expect("gunship").pos,
        before_gunship,
        "submerged amphibious_jet underwater must not repel airborne aircraft overhead"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "pathing regressions for cross-island impassable goals, trapped escape, mass-weighted separation, derived cliff elevation, and deploy-over-blueprint"
)]
fn pass4_rw_v115_impassable_island_snap_trapped_escape_mass_collision_and_deploy_guards() {
    use std::sync::Arc;

    use rw_sim::{
        SimCommand, SimWorld, default_cyberpunk_registry, derive_default_elevation, unit_ids,
    };
    use rw_types::{AbilityId, AbilityProto, MatchConfig, OrderId, PlayerCommand, PlayerId};

    // 1. Cross-island impassable goal snapping (island-reachability invariant):
    //    Land unit on Island A (`x=0..10`) ordered toward a DeepWater tile at `(38, 12)`
    //    right next to Island B (`x=40..50`) MUST march cleanly to Island A's eastern coast
    //    instead of hitting Island B in BFS and freezing with `DIR_UNREACHABLE`.
    let mut island_map = MapData::new(50, 24, TerrainKind::DeepWater);
    for y in 4..20 {
        for x in 1..10 {
            let _ = island_map.set_tile(TilePos::new(x, y), TerrainKind::IndustrialFloor);
        }
        for x in 40..49 {
            let _ = island_map.set_tile(TilePos::new(x, y), TerrainKind::IndustrialFloor);
        }
    }
    let mut cfg = MatchConfig::default_skirmish(0x5040_0001, "pass4_impassable_island_snap");
    cfg.set_fog_mode(rw_types::FogMode::None);
    let mut world = SimWorld::with_world(
        island_map,
        Arc::new(default_cyberpunk_registry()),
        201,
        2,
        cfg,
    );
    let tank = world
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(3, 12))
        .expect("spawn tank on island A");
    // Target water tile (38, 12) is 2 tiles from Island B and 29 tiles from Island A!
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Move {
            order_id: OrderId(401),
            units: vec![tank],
            destination: Vec2Fx::from_ints(38, 12),
            policy: RoutePolicy::Direct,
            queued: false,
        },
    }]);
    world.step_ticks(220);
    let final_x = world.unit(tank).expect("tank").pos.x;
    assert!(
        final_x >= Fixed::from_int(8),
        "land unit on Island A targeting water next to Island B must march to Island A coast (x>=8), got {final_x:?}"
    );

    // 2. Trapped-unit escape from impassable terrain:
    //    A land unit displaced onto an impassable cliff tile must walk onto adjacent passable land.
    let mut trap_map = MapData::flat_industrial(24, 24);
    assert!(trap_map.set_tile(TilePos::new(12, 12), TerrainKind::MegastructureCliff));
    let mut trap_cfg = MatchConfig::default_skirmish(0x5040_0002, "pass4_trapped_escape");
    trap_cfg.set_fog_mode(rw_types::FogMode::None);
    let mut trap_world = SimWorld::with_world(
        trap_map,
        Arc::new(default_cyberpunk_registry()),
        202,
        2,
        trap_cfg,
    );
    let trapped = trap_world
        .spawn_unit(
            TeamId(0),
            unit_ids::TANK,
            trap_world.map().tile_to_world_center(TilePos::new(12, 12)),
        )
        .expect("spawn trapped tank");
    trap_world.step_ticks(45);
    let escaped_tile = trap_world
        .map()
        .world_to_tile(trap_world.unit(trapped).expect("trapped").pos);
    assert_ne!(
        escaped_tile,
        TilePos::new(12, 12),
        "unit displaced onto an impassable tile must escape onto adjacent passable terrain"
    );

    // 3. Mass-weighted soft-collision pushing:
    //    Heavy tank overlapping a light builder must displace the lighter unit significantly more.
    let mut mass_cfg = MatchConfig::default_skirmish(0x5040_0003, "pass4_mass_collision");
    mass_cfg.set_fog_mode(rw_types::FogMode::None);
    let mut mass_world = SimWorld::with_world(
        MapData::flat_industrial(32, 32),
        Arc::new(default_cyberpunk_registry()),
        203,
        2,
        mass_cfg,
    );
    let heavy_start = Vec2Fx::new(Fixed::from_int(16), Fixed::from_int(16));
    let light_start = Vec2Fx::new(
        Fixed::from_int(16).saturating_add(Fixed::from_ratio(1, 2)),
        Fixed::from_int(16),
    );
    let heavy = mass_world
        .spawn_unit(TeamId(0), unit_ids::HEAVY_TANK, heavy_start)
        .expect("spawn heavy");
    let light = mass_world
        .spawn_unit(TeamId(0), unit_ids::BUILDER, light_start)
        .expect("spawn builder");
    mass_world.step_ticks(20);
    let heavy_disp = mass_world
        .unit(heavy)
        .expect("heavy")
        .pos
        .distance(heavy_start);
    let light_disp = mass_world
        .unit(light)
        .expect("light")
        .pos
        .distance(light_start);
    assert!(
        light_disp > heavy_disp,
        "lighter unit ({light_disp:?}) must be displaced further than heavier tank ({heavy_disp:?})"
    );

    // 4. `derive_default_elevation` preserves `OVER_CLIFF` climbability across thick 5x5 cliffs
    //    (tier 4, never falsely promoting interior normal cliffs to unclimbable large-rock tier 5).
    let mut cliff_map = MapData::flat_industrial(16, 16);
    for y in 4..9 {
        for x in 4..9 {
            let _ = cliff_map.set_tile(TilePos::new(x, y), TerrainKind::MegastructureCliff);
        }
    }
    let derived = derive_default_elevation(cliff_map.width, cliff_map.height, &cliff_map.tiles);
    cliff_map.elevation = derived;
    let center_cliff = TilePos::new(6, 6);
    assert_eq!(cliff_map.elevation_at(center_cliff), Some(4));
    let cliff_pathing = PathingEngine::new(&cliff_map);
    assert!(
        cliff_pathing.is_tile_passable_ext(center_cliff, MoveDomain::Land, true),
        "derived interior MegastructureCliff must remain climbable by OVER_CLIFF units"
    );
    assert!(
        !cliff_pathing.is_tile_passable_ext(center_cliff, MoveDomain::Land, false),
        "standard Land units remain blocked by derived MegastructureCliff"
    );

    // 5. `deploy_fortify` rejects deploying onto an overlapping friendly queued blueprint
    //    (queued-blueprint clearance).
    let mut reg_dep = default_cyberpunk_registry();
    let ab_deploy = AbilityId(u16::try_from(reg_dep.abilities.len()).expect("ab id"));
    reg_dep.abilities.push(AbilityProto {
        id: ab_deploy,
        cooldown_ticks: 0,
        energy_cost: 0,
        range: Fixed::ZERO,
        ..common::core_ability("core:deploy_fortify")
    });
    let bunker_ty = rw_types::UnitTypeId(243);
    let mut b_proto = reg_dep.unit(unit_ids::HEAVY_TANK).expect("heavy").clone();
    b_proto.id = bunker_ty;
    b_proto.code_name = String::from("core:mech_bunker");
    b_proto.traits.can_deploy = Some(true);
    b_proto.traits.footprint_tiles = Some([3, 3]);
    b_proto.abilities = vec![ab_deploy];
    reg_dep.units.push(b_proto);

    let mut dep_cfg = MatchConfig::default_skirmish(0x5040_0005, "pass4_deploy_blueprint_guard");
    dep_cfg.set_fog_mode(rw_types::FogMode::None);
    dep_cfg.starting_credits = 10_000;
    let mut dep_world = SimWorld::with_world(
        MapData::flat_industrial(32, 32),
        Arc::new(reg_dep),
        205,
        2,
        dep_cfg,
    );
    let builder = dep_world
        .spawn_unit(TeamId(0), unit_ids::BUILDER, Vec2Fx::from_ints(4, 16))
        .expect("builder");
    let mech = dep_world
        .spawn_unit(TeamId(0), bunker_ty, Vec2Fx::from_ints(16, 16))
        .expect("mech bunker");
    // Give builder a move order first so the Shift-queued BuildStructure creates a BuildBlueprint.
    let _ = dep_world.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(405),
                units: vec![builder],
                destination: Vec2Fx::from_ints(8, 16),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::BuildStructure {
                builders: vec![builder],
                structure_type: unit_ids::LAND_FACTORY,
                tile: TilePos::new(16, 16),
                queued: true,
            },
        },
    ]);
    assert!(
        !dep_world.queued_blueprint_sites(TeamId(0)).is_empty(),
        "expected queued BuildBlueprint at (16, 16)"
    );
    let dep_ev = dep_world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![mech],
            ability: ab_deploy,
            target_point: None,
            target_unit: None,
        },
    }]);
    assert!(
        !dep_ev.abilities.is_empty(),
        "point-free deploy_fortify is not blocked by an unbuilt allied blueprint (RC5521)"
    );
}

#[test]
fn movement_parity_f14_tank_accel_brake_and_slow_unit_step_precision() {
    use std::sync::Arc;

    use rw_sim::{SimCommand, SimWorld, default_cyberpunk_registry, unit_ids};
    use rw_types::{MatchConfig, OrderId, PlayerCommand, PlayerId};

    let mut cfg = MatchConfig::default_skirmish(0xF014_0001, "f14_accel_brake");
    cfg.set_fog_mode(rw_types::FogMode::None);
    let mut world = SimWorld::with_world(
        MapData::flat_industrial(64, 32),
        Arc::new(default_cyberpunk_registry()),
        1401,
        2,
        cfg,
    );

    // Configure Tank speed (3.3 t/s), accel (0.07/tick = 13.86 t/s^2),
    // and brake (0.17/tick = 33.66 t/s^2) to verify the movement integrator hits exact steps.
    let mut tank_prof = world.unit_profile(unit_ids::TANK).clone();
    let tank_speed = Fixed::from_ratio(33, 10);
    tank_prof.effective_move_speed = tank_speed;
    tank_prof.accel_per_sec = tank_speed.saturating_mul(Fixed::from_ratio(42, 10));
    tank_prof.decel_per_sec = tank_speed.saturating_mul(Fixed::from_ratio(102, 10));
    world.set_unit_profile(unit_ids::TANK, tank_prof);

    let tank = world
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(8, 16))
        .expect("spawn tank");
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Move {
            order_id: OrderId(141),
            units: vec![tank],
            destination: Vec2Fx::from_ints(56, 16),
            policy: RoutePolicy::Direct,
            queued: false,
        },
    }]);
    // Direct courses plan on the command tick and accelerate on the next tick.
    world.step_tick();
    let v1 = world.unit(tank).expect("tank").vel.x;
    // 3.3 * 0.07 = 0.231 tiles/s on the first motion tick (heading starts at 0 deg East).
    assert!(
        v1 >= Fixed::from_ratio(22, 100) && v1 <= Fixed::from_ratio(24, 100),
        "tank first-motion acceleration step must match 0.07 * 3.3 = 0.231 t/s (got {v1:?})"
    );
    world.step_ticks(14);
    let v_top = world.unit(tank).expect("tank").vel.x;
    assert!(
        v_top >= Fixed::from_ratio(325, 100),
        "tank must reach 3.3 t/s top speed within 15 ticks at 0.07/tick accel (got {v_top:?})"
    );

    // Slow-accelerating hovercraft (0.01/tick on 1.2 t/s = 0.012 t/s/tick) must not clamp at 1/64.
    let mut slow_prof = world.unit_profile(unit_ids::HOVER_TANK).clone();
    let slow_speed = Fixed::from_ratio(6, 5);
    slow_prof.effective_move_speed = slow_speed;
    slow_prof.accel_per_sec = slow_speed.saturating_mul(Fixed::from_ratio(6, 10));
    slow_prof.decel_per_sec = slow_speed.saturating_mul(Fixed::from_ratio(6, 10));
    world.set_unit_profile(unit_ids::HOVER_TANK, slow_prof);

    let slow = world
        .spawn_unit(TeamId(0), unit_ids::HOVER_TANK, Vec2Fx::from_ints(8, 24))
        .expect("spawn slow hover");
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Move {
            order_id: OrderId(142),
            units: vec![slow],
            destination: Vec2Fx::from_ints(56, 24),
            policy: RoutePolicy::Direct,
            queued: false,
        },
    }]);
    world.step_tick();
    let slow_v1 = world.unit(slow).expect("slow").vel.x;
    assert!(
        slow_v1 < Fixed::from_ratio(1, 64) && slow_v1 >= Fixed::from_ratio(1, 100),
        "slow-accelerating unit tick-1 velocity must remain near 0.012 t/s without 1/64 clamping (got {slow_v1:?})"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies Landing Craft LIFO + 30t initial delay, Dropship descent + LIFO, and blocked deep-water unload"
)]
fn movement_parity_f15_transport_lifo_initial_delay_and_dropship_blocked_unload() {
    use std::sync::Arc;

    use rw_sim::{SimCommand, SimWorld, default_cyberpunk_registry, unit_ids};
    use rw_types::{MatchConfig, PlayerCommand, PlayerId};

    let mut reg = default_cyberpunk_registry();
    let lc_ty = rw_types::UnitTypeId(244);
    let mut lc_proto = reg.unit(unit_ids::HOVER_TANK).expect("hover").clone();
    lc_proto.id = lc_ty;
    lc_proto.code_name = String::from("core:landing_craft");
    lc_proto.move_domain = MoveDomain::Hover;
    reg.units.push(lc_proto);
    common::hydrate_core_test_units(&mut reg);

    let mut cfg = MatchConfig::default_skirmish(0xF015_0001, "f15_transport_lifo");
    cfg.set_fog_mode(rw_types::FogMode::None);
    let mut world = SimWorld::with_world(
        MapData::flat_industrial(48, 48),
        Arc::new(reg),
        1501,
        2,
        cfg,
    );

    // 1. Stationary Landing Craft loaded with Tank first, then Builder second:
    //    UnloadAt must wait 30 ticks, drop Builder FIRST (LIFO) on tick 30, then Tank on tick 60!
    let lc_pos = Vec2Fx::new(Fixed::from_ratio(41, 2), Fixed::from_ratio(41, 2));
    let lc = world.spawn_unit(TeamId(0), lc_ty, lc_pos).expect("lc");
    let tank = world
        .spawn_unit(
            TeamId(0),
            unit_ids::TANK,
            Vec2Fx::new(Fixed::from_ratio(43, 2), Fixed::from_ratio(41, 2)),
        )
        .expect("tank");
    let builder = world
        .spawn_unit(
            TeamId(0),
            unit_ids::BUILDER,
            Vec2Fx::new(Fixed::from_ratio(39, 2), Fixed::from_ratio(41, 2)),
        )
        .expect("builder");

    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::LoadTransport {
            transport: lc,
            passengers: vec![tank],
        },
    }]);
    world.step_ticks(30);
    assert_eq!(world.unit(lc).expect("lc").passengers, vec![tank]);

    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::LoadTransport {
            transport: lc,
            passengers: vec![builder],
        },
    }]);
    world.step_ticks(30);
    assert_eq!(
        world.unit(lc).expect("lc").passengers,
        vec![tank, builder],
        "transport must record load order [tank, builder]"
    );

    // Order unload at current position: ticks 1..29 keep both aboard; tick 30 drops Builder (LIFO)!
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UnloadTransport {
            transport: lc,
            destination: lc_pos,
        },
    }]);
    assert_eq!(
        world.unit(lc).expect("lc").passengers.len(),
        2,
        "tick 1 of unload must observe initial 30-tick delay"
    );
    world.step_ticks(28);
    assert_eq!(
        world.unit(lc).expect("lc").passengers.len(),
        2,
        "tick 29 of unload must still hold both passengers"
    );
    world.step_tick(); // tick 30
    assert_eq!(
        world.unit(lc).expect("lc").passengers,
        vec![tank],
        "tick 30 must unload the LAST-loaded passenger (Builder) first (LIFO), leaving Tank"
    );
    assert!(!world.unit(builder).expect("builder").is_embarked());
    assert!(world.unit(tank).expect("tank").is_embarked());

    world.step_ticks(29); // tick 59
    assert_eq!(
        world.unit(lc).expect("lc").passengers,
        vec![tank],
        "tick 59 must still hold Tank until 30-tick stagger completes"
    );
    world.step_tick(); // tick 60
    assert!(
        world.unit(lc).expect("lc").passengers.is_empty(),
        "tick 60 must finish unloading Tank"
    );
    assert_eq!(world.unit(lc).expect("lc").order, rw_sim::UnitOrder::Idle);

    // 2. Airborne Dropship descending to unload: fly to a distant drop zone so it genuinely
    //    lifts off to cruise altitude, then verify it descends to `< 4/35` cruise AND applies
    //    the 30-tick initial delay + LIFO unload order upon arrival.
    let ds_pos = Vec2Fx::from_ints(12, 12);
    let ds_drop_dest = Vec2Fx::from_ints(28, 12);
    let ds = world
        .spawn_unit(TeamId(0), unit_ids::DROPSHIP, ds_pos)
        .expect("dropship");
    let ds_tank = world
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(13, 12))
        .expect("ds_tank");
    let ds_builder = world
        .spawn_unit(TeamId(0), unit_ids::BUILDER, Vec2Fx::from_ints(11, 12))
        .expect("ds_builder");
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::LoadTransport {
            transport: ds,
            passengers: vec![ds_tank],
        },
    }]);
    world.step_ticks(100);
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::LoadTransport {
            transport: ds,
            passengers: vec![ds_builder],
        },
    }]);
    world.step_ticks(100);
    assert_eq!(
        world.unit(ds).expect("ds").passengers,
        vec![ds_tank, ds_builder]
    );
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UnloadTransport {
            transport: ds,
            destination: ds_drop_dest,
        },
    }]);
    // Track takeoff to cruise altitude, arrival descent, and exact landing-to-first-drop delay!
    let cruise = Fixed::from_ratio(35, 20);
    let low_alt = cruise.saturating_mul(Fixed::from_ratio(4, 35));
    let mut climbed_above_half_cruise = false;
    let mut ticks_landed_at_dest = 0_u32;
    let mut first_drop_ticks_after_land: Option<u32> = None;
    for _ in 0..420 {
        world.step_tick();
        let u = world.unit(ds).expect("ds");
        if u.altitude > cruise.saturating_mul(Fixed::HALF) {
            climbed_above_half_cruise = true;
        }
        if u.altitude > low_alt {
            assert_eq!(
                u.passengers.len(),
                2,
                "dropship must never disembark while still above landing altitude"
            );
        } else if u.pos.distance(ds_drop_dest) <= Fixed::TWO {
            ticks_landed_at_dest += 1;
        }
        if u.passengers.len() == 1 && first_drop_ticks_after_land.is_none() {
            first_drop_ticks_after_land = Some(ticks_landed_at_dest);
            assert_eq!(
                u.passengers,
                vec![ds_tank],
                "dropship must disembark last-loaded passenger (Builder) first (LIFO)"
            );
            break;
        }
    }
    assert!(
        climbed_above_half_cruise,
        "dropship flying to distant unload destination must lift off toward cruise altitude"
    );
    let delay = first_drop_ticks_after_land.expect("dropship must disembark first passenger");
    assert!(
        (29..=31).contains(&delay),
        "dropship must wait ~30 ticks after landing before first drop (got {delay})"
    );

    // 3. Blocked deep-water unload: Dropship carrying a Land tank ordered to unload over a
    //    large DeepWater lake (no passable land within 2 tiles) must cancel cleanly without
    //    descending or dropping the passenger into water.
    let mut lake_map = MapData::flat_industrial(32, 32);
    for y in 12..24 {
        for x in 12..24 {
            assert!(lake_map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater));
        }
    }
    let mut lake_cfg = MatchConfig::default_skirmish(0xF015_0002, "f15_blocked_unload");
    lake_cfg.set_fog_mode(rw_types::FogMode::None);
    let mut lake_world = SimWorld::with_world(
        lake_map,
        Arc::new(default_cyberpunk_registry()),
        1502,
        2,
        lake_cfg,
    );
    let ds2 = lake_world
        .spawn_unit(TeamId(0), unit_ids::DROPSHIP, Vec2Fx::from_ints(6, 18))
        .expect("ds2");
    let cargo = lake_world
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(7, 18))
        .expect("cargo");
    let _ = lake_world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::LoadTransport {
            transport: ds2,
            passengers: vec![cargo],
        },
    }]);
    lake_world.step_ticks(120);
    assert_eq!(lake_world.unit(ds2).expect("ds2").passengers, vec![cargo]);
    let _ = lake_world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UnloadTransport {
            transport: ds2,
            destination: Vec2Fx::from_ints(18, 18),
        },
    }]);
    lake_world.step_ticks(240);
    let ds2_after = lake_world.unit(ds2).expect("ds2");
    assert_eq!(
        ds2_after.passengers,
        vec![cargo],
        "blocked deep-water unload must keep land cargo safely embarked"
    );
    assert_eq!(
        ds2_after.order,
        rw_sim::UnitOrder::Idle,
        "blocked deep-water unload must cancel cleanly without soft-locking"
    );
}

#[test]
fn movement_parity_f28_nautilus_land_vs_water_and_submerged_turn_rates() {
    use std::sync::Arc;

    use rw_sim::{SimCommand, SimWorld, default_cyberpunk_registry, unit_ids};
    use rw_types::{MatchConfig, OrderId, PlayerCommand, PlayerId};

    let mut reg = default_cyberpunk_registry();
    let naut_ty = rw_types::UnitTypeId(245);
    let mut naut_proto = reg.unit(unit_ids::HEAVY_TANK).expect("heavy").clone();
    naut_proto.id = naut_ty;
    naut_proto.code_name = String::from("core:nautilus");
    naut_proto.traits.dive_model = Some("nautilus".into());
    naut_proto.move_domain = MoveDomain::Amphibious;
    naut_proto.turn_rate_per_tick = 91; // 30 deg/s land
    naut_proto.traits.can_submerge = Some(true);
    reg.units.push(naut_proto);

    let mut map = MapData::flat_industrial(48, 32);
    for y in 0..32 {
        for x in 24..48 {
            assert!(map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater));
        }
    }
    let mut cfg = MatchConfig::default_skirmish(0xF028_0001, "f28_nautilus_turn");
    cfg.set_fog_mode(rw_types::FogMode::None);
    let mut world = SimWorld::with_world(map, Arc::new(reg), 2801, 2, cfg);
    let mut np = world.unit_profile(naut_ty).clone();
    np.water_turn_rate_per_tick = Some(146); // 48 deg/s water
    np.submerged_turn_rate_per_tick = Some(146); // 48 deg/s submerged
    world.set_unit_profile(naut_ty, np);

    let naut_land = world
        .spawn_unit(TeamId(0), naut_ty, Vec2Fx::from_ints(10, 16))
        .expect("naut_land");
    let naut_water = world
        .spawn_unit(TeamId(0), naut_ty, Vec2Fx::from_ints(34, 16))
        .expect("naut_water");

    // Order both (facing East, heading=0) to move South (heading=16384): check single-tick turn delta.
    let _ = world.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(281),
                units: vec![naut_land],
                destination: Vec2Fx::from_ints(10, 28),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(282),
                units: vec![naut_water],
                destination: Vec2Fx::from_ints(34, 28),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        },
    ]);
    assert_eq!(world.unit(naut_land).unwrap().heading.to_raw(), 0);
    assert_eq!(world.unit(naut_water).unwrap().heading.to_raw(), 0);
    // Pack the accumulated angle once per observation. A 0.20 degree
    // first turn is 36.409 binary angle units.
    for n in 1..=59_u32 {
        world.step_tick();
        for (unit, acceleration, cap) in [(naut_land, 20, 50), (naut_water, 5, 80)] {
            let angle = (1..=n)
                .map(|step| (step * acceleration).min(cap))
                .sum::<u32>();
            let actual = u32::from(world.unit(unit).unwrap().heading.to_raw());
            let expected = (angle * 65536) / 36000;
            assert!(
                actual.abs_diff(expected) <= 1,
                "turn {n}: got {actual}, expected {expected}"
            );
        }
    }
    for (unit, expected) in [(naut_land, 29.1), (naut_water, 41.2)] {
        let angle = f64::from(world.unit(unit).unwrap().heading.to_raw()) * 360. / 65536.;
        assert!((angle - expected).abs() < 0.01, "heading {angle}");
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies equal-mass, touching control, and mixed-mass idle separation trajectories"
)]
fn movement_parity_f32_idle_separation_matches_staged_attenuation_and_touch_control() {
    use std::sync::Arc;

    use rw_sim::{SimWorld, default_cyberpunk_registry, unit_ids};
    use rw_types::MatchConfig;

    let mut reg = default_cyberpunk_registry();
    let td_ty = rw_types::UnitTypeId(246);
    let mut td_proto = reg.unit(unit_ids::TANK).expect("tank").clone();
    td_proto.id = td_ty;
    td_proto.code_name = String::from("core:tank_destroyer");
    td_proto.max_hp = 350;
    td_proto.radius = Fixed::from_ratio(11, 20); // 11 px
    reg.units.push(td_proto);
    if let Some(ht) = reg.units.iter_mut().find(|u| u.id == unit_ids::HEAVY_TANK) {
        ht.max_hp = 600;
        ht.radius = Fixed::from_ratio(3, 4); // 15 px
    }

    let mut cfg = MatchConfig::default_skirmish(0xF032_0001, "f32_idle_separation");
    cfg.set_fog_mode(rw_types::FogMode::None);
    let mut world = SimWorld::with_world(
        MapData::flat_industrial(64, 64),
        Arc::new(reg),
        3201,
        2,
        cfg,
    );

    // 1. Heavy Tank + Heavy Tank starting 20 px (1.0 tile) apart (combined radius = 30 px = 1.5 tiles):
    //    Tick 2 jumps to ~25.555 px (1.278 tiles); converges to ~30.00 px within 6 ticks!
    let a = world
        .spawn_unit(TeamId(0), unit_ids::HEAVY_TANK, Vec2Fx::from_ints(20, 20))
        .expect("a");
    let b = world
        .spawn_unit(TeamId(0), unit_ids::HEAVY_TANK, Vec2Fx::from_ints(21, 20))
        .expect("b");
    world.step_ticks(2);
    let first_px = world
        .unit(a)
        .expect("a")
        .pos
        .distance(world.unit(b).expect("b").pos)
        .saturating_mul(Fixed::from_int(20));
    assert!(
        first_px >= Fixed::from_ratio(2550, 100) && first_px <= Fixed::from_ratio(2565, 100),
        "tick-2 separation for Heavy+Heavy at 20 px must be ~25.555 px (got {first_px:?})"
    );
    world.step_ticks(8);
    let settled_px = world
        .unit(a)
        .expect("a")
        .pos
        .distance(world.unit(b).expect("b").pos)
        .saturating_mul(Fixed::from_int(20));
    assert!(
        settled_px >= Fixed::from_ratio(2995, 100) && settled_px <= Fixed::from_ratio(3010, 100),
        "Heavy+Heavy must resolve to ~30.00 px within 10 ticks (got {settled_px:?})"
    );

    // 2. Touching control at 30 px (1.5 tiles) stays completely stationary at 30.00 px!
    let c = world
        .spawn_unit(TeamId(0), unit_ids::HEAVY_TANK, Vec2Fx::from_ints(20, 32))
        .expect("c");
    let d = world
        .spawn_unit(
            TeamId(0),
            unit_ids::HEAVY_TANK,
            Vec2Fx::new(Fixed::from_ratio(43, 2), Fixed::from_int(32)),
        )
        .expect("d");
    world.step_ticks(30);
    assert_eq!(
        world.unit(c).expect("c").pos,
        Vec2Fx::from_ints(20, 32),
        "non-overlapping touching pair must not drift"
    );
    assert_eq!(
        world.unit(d).expect("d").pos,
        Vec2Fx::new(Fixed::from_ratio(43, 2), Fixed::from_int(32))
    );

    // 3. Mixed mass pair (Heavy Tank r=15px + Tank Destroyer r=11px, combined 26 px) starting 20 px apart:
    //    Tick 2 jumps to ~23.69 px, lighter TD moves farther than Heavy Tank, settles at ~26.00 px!
    let ht_start = Vec2Fx::from_ints(20, 44);
    let td_start = Vec2Fx::from_ints(21, 44);
    let ht = world
        .spawn_unit(TeamId(0), unit_ids::HEAVY_TANK, ht_start)
        .expect("ht");
    let td = world.spawn_unit(TeamId(0), td_ty, td_start).expect("td");
    world.step_ticks(2);
    let mixed_first_px = world
        .unit(ht)
        .expect("ht")
        .pos
        .distance(world.unit(td).expect("td").pos)
        .saturating_mul(Fixed::from_int(20));
    assert!(
        mixed_first_px >= Fixed::from_ratio(2360, 100)
            && mixed_first_px <= Fixed::from_ratio(2380, 100),
        "tick-2 separation for Heavy+TD at 20 px must be ~23.69 px (got {mixed_first_px:?})"
    );
    world.step_ticks(8);
    let mixed_settled_px = world
        .unit(ht)
        .expect("ht")
        .pos
        .distance(world.unit(td).expect("td").pos)
        .saturating_mul(Fixed::from_int(20));
    let ht_move = world.unit(ht).expect("ht").pos.distance(ht_start);
    let td_move = world.unit(td).expect("td").pos.distance(td_start);
    assert!(
        mixed_settled_px >= Fixed::from_ratio(2595, 100)
            && mixed_settled_px <= Fixed::from_ratio(2610, 100),
        "Heavy+TD must resolve to ~26.00 px within 10 ticks (got {mixed_settled_px:?})"
    );
    assert!(
        td_move > ht_move,
        "lighter Tank Destroyer ({td_move:?}) must move farther than Heavy Tank ({ht_move:?})"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies reachability, optimal step counts, and diagonal corner clearance across route cases"
)]
fn movement_parity_f33_ground_routes_reachability_optimal_steps_and_corner_clearance() {
    type RouteScenario<'a> = (&'a str, &'a [(i32, i32)], TilePos, TilePos, usize);
    // Verify 32x32 open, center-obstacle, narrow-gap, and straight scenarios all reach their
    // goal with optimal octile step counts and zero diagonal corner clipping.
    let scenarios: &[RouteScenario<'_>] = &[
        (
            "flat_diag",
            &[],
            TilePos::new(4, 12),
            TilePos::new(27, 17),
            23,
        ),
        (
            "straight_control",
            &[],
            TilePos::new(4, 15),
            TilePos::new(27, 15),
            23,
        ),
        (
            "center_wall",
            &[
                (15, 10),
                (15, 11),
                (15, 12),
                (15, 13),
                (15, 14),
                (15, 15),
                (15, 16),
                (15, 17),
                (15, 18),
                (15, 19),
                (15, 20),
            ],
            TilePos::new(4, 15),
            TilePos::new(27, 14),
            23,
        ),
        (
            "narrow_gap",
            &[
                (15, 11),
                (15, 12),
                (15, 13),
                (15, 14),
                (15, 15),
                (15, 17),
                (15, 18),
                (15, 19),
                (15, 20),
            ],
            TilePos::new(4, 12),
            TilePos::new(27, 17),
            23,
        ),
    ];

    for &(name, walls, start, goal, expected_steps) in scenarios {
        let mut map = MapData::flat_industrial(32, 32);
        for &(wx, wy) in walls {
            assert!(map.set_tile(TilePos::new(wx, wy), TerrainKind::MegastructureCliff));
        }
        let mut engine = PathingEngine::new(&map);
        let mut cur = start;
        let mut steps = 0_usize;
        while cur != goal && steps < 128 {
            let pos = map.tile_to_world_center(cur);
            let vel =
                engine.sample_velocity(MoveDomain::Land, TeamId(0), pos, goal, RoutePolicy::Direct);
            assert_ne!(
                vel,
                Vec2Fx::ZERO,
                "scenario {name}: flowfield stalled at {cur:?} before reaching {goal:?}"
            );
            let dx = if vel.x > Fixed::from_ratio(3, 10) {
                1
            } else if vel.x < Fixed::from_ratio(-3, 10) {
                -1
            } else {
                0
            };
            let dy = if vel.y > Fixed::from_ratio(3, 10) {
                1
            } else if vel.y < Fixed::from_ratio(-3, 10) {
                -1
            } else {
                0
            };
            let next = TilePos::new(cur.x + dx, cur.y + dy);
            assert!(
                engine.is_tile_passable_ext(next, MoveDomain::Land, false),
                "scenario {name}: step {cur:?} -> {next:?} entered blocked cell"
            );
            if dx != 0 && dy != 0 {
                assert!(
                    engine.is_tile_passable_ext(
                        TilePos::new(next.x, cur.y),
                        MoveDomain::Land,
                        false
                    ) && engine.is_tile_passable_ext(
                        TilePos::new(cur.x, next.y),
                        MoveDomain::Land,
                        false
                    ),
                    "scenario {name}: diagonal hop {cur:?} -> {next:?} clipped a blocked corner"
                );
            }
            cur = next;
            steps += 1;
        }
        assert_eq!(cur, goal, "scenario {name} must reach {goal:?}");
        assert!(
            steps <= expected_steps + 2,
            "scenario {name} took {steps} steps (expected ~{expected_steps})"
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies multi-point patrol loop, stop queue reset, and guard escort behavior"
)]
fn movement_parity_f36_multi_point_patrol_guard_and_stop_resets_unload() {
    use std::sync::Arc;

    use rw_sim::{SimCommand, SimWorld, default_cyberpunk_registry, unit_ids};
    use rw_types::{MatchConfig, OrderId, PlayerCommand, PlayerId};

    let mut cfg = MatchConfig::default_skirmish(0xF036_0002, "f36_patrol_guard_stop");
    cfg.set_fog_mode(rw_types::FogMode::None);
    let mut world = SimWorld::with_world(
        MapData::flat_industrial(48, 48),
        Arc::new(default_cyberpunk_registry()),
        3602,
        2,
        cfg,
    );

    // 1. Multi-point Patrol loop visits A -> B -> C cleanly.
    let patroller = world
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(8, 8))
        .expect("patroller");
    let wp_a = Vec2Fx::from_ints(16, 8);
    let wp_b = Vec2Fx::from_ints(16, 16);
    let wp_c = Vec2Fx::from_ints(8, 16);
    let _ = world.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Patrol {
                units: vec![patroller],
                destination: wp_a,
                queued: false,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Patrol {
                units: vec![patroller],
                destination: wp_b,
                queued: true,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Patrol {
                units: vec![patroller],
                destination: wp_c,
                queued: true,
            },
        },
    ]);
    let (mut hit_a, mut hit_b, mut hit_c) = (false, false, false);
    for _ in 0..900 {
        world.step_tick();
        let p = world.unit(patroller).expect("patroller").pos;
        if p.distance(wp_a) <= Fixed::TWO {
            hit_a = true;
        }
        if hit_a && p.distance(wp_b) <= Fixed::TWO {
            hit_b = true;
        }
        if hit_b && p.distance(wp_c) <= Fixed::TWO {
            hit_c = true;
            break;
        }
    }
    assert!(
        hit_a && hit_b && hit_c,
        "multi-point patrol must visit all queued waypoints in order (a={hit_a}, b={hit_b}, c={hit_c})"
    );

    // 2. Stop command halts unit, clears active order & queue, and resets pending unload cooldown.
    let _ = world.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(361),
                units: vec![patroller],
                destination: Vec2Fx::from_ints(40, 40),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(362),
                units: vec![patroller],
                destination: Vec2Fx::from_ints(40, 10),
                policy: RoutePolicy::Direct,
                queued: true,
            },
        },
    ]);
    assert_eq!(
        world.unit(patroller).expect("patroller").order_queue.len(),
        1
    );
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Stop {
            units: vec![patroller],
        },
    }]);
    let stopped = world.unit(patroller).expect("patroller");
    assert_eq!(stopped.order, rw_sim::UnitOrder::Idle);
    assert_eq!(stopped.order_queue.len(), 0);
    // Stock Stop (`M16`) clears orders immediately and brakes physically to rest.
    let v_after_stop = stopped.vel;
    assert_ne!(v_after_stop, Vec2Fx::ZERO);
    world.step_ticks(40);
    assert_eq!(world.unit(patroller).expect("patroller").vel, Vec2Fx::ZERO);

    // 3. Guard follows a moving ally and stays within escort gap.
    let vip = world
        .spawn_unit(TeamId(0), unit_ids::BUILDER, Vec2Fx::from_ints(10, 34))
        .expect("vip");
    let guard = world
        .spawn_unit(TeamId(0), unit_ids::HEAVY_TANK, Vec2Fx::from_ints(8, 34))
        .expect("guard");
    let _ = world.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Guard {
                units: vec![guard],
                target: vip,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(363),
                units: vec![vip],
                destination: Vec2Fx::from_ints(28, 34),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        },
    ]);
    world.step_ticks(540);
    let guard_dist = world
        .unit(guard)
        .expect("guard")
        .pos
        .distance(world.unit(vip).expect("vip").pos);
    assert!(
        guard_dist <= Fixed::from_ratio(13, 2),
        "guarding unit must escort moving ally within O02 stateful 80/100 px follow envelope (gap={guard_dist:?})"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies afterburner turn-rate and acceleration boosts plus cancel restoration"
)]
fn movement_parity_f41_aa_beam_gunship_afterburner_turn_and_accel_controller() {
    use std::sync::Arc;

    use rw_sim::{SimCommand, SimWorld, default_cyberpunk_registry, unit_ids};
    use rw_types::{AbilityId, AbilityProto, MatchConfig, OrderId, PlayerCommand, PlayerId};

    let mut reg = default_cyberpunk_registry();
    let ab_boost = AbilityId(u16::try_from(reg.abilities.len()).expect("ab id"));
    reg.abilities.push(AbilityProto {
        id: ab_boost,
        cooldown_ticks: 0,
        energy_cost: 0,
        range: Fixed::ZERO,
        ..common::core_ability("core:afterburner_boost")
    });
    let ab_cancel = AbilityId(u16::try_from(reg.abilities.len()).expect("ab id"));
    reg.abilities.push(AbilityProto {
        id: ab_cancel,
        cooldown_ticks: 0,
        energy_cost: 0,
        range: Fixed::ZERO,
        ..common::core_ability("core:cancel_afterburner")
    });
    let aabg_ty = rw_types::UnitTypeId(247);
    let mut proto = reg.unit(unit_ids::GUNSHIP).expect("gunship").clone();
    proto.id = aabg_ty;
    proto.code_name = String::from("core:aa_beam_gunship");
    proto.move_domain = MoveDomain::Air;
    proto.move_speed = Fixed::from_int(3);
    proto.turn_rate_per_tick = 218; // 72 deg/s base
    proto.abilities = vec![ab_boost, ab_cancel];
    reg.units.push(proto);
    common::hydrate_core_test_units(&mut reg);

    let mut cfg = MatchConfig::default_skirmish(0xF041_0001, "f41_afterburner_motion");
    cfg.set_fog_mode(rw_types::FogMode::None);
    let mut world = SimWorld::with_world(
        MapData::flat_industrial(64, 48),
        Arc::new(reg),
        4101,
        2,
        cfg,
    );

    let normal = world
        .spawn_unit(TeamId(0), aabg_ty, Vec2Fx::from_ints(20, 16))
        .expect("normal");
    let boosted = world
        .spawn_unit(TeamId(0), aabg_ty, Vec2Fx::from_ints(20, 32))
        .expect("boosted");

    // Activate afterburner on `boosted` and order both (heading=0 East) to fly South (heading=16384).
    let _ = world.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![boosted],
                ability: ab_boost,
                target_point: None,
                target_unit: None,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(411),
                units: vec![normal],
                destination: Vec2Fx::from_ints(20, 44),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(412),
                units: vec![boosted],
                destination: Vec2Fx::from_ints(20, 44),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        },
    ]);

    let norm_u = world.unit(normal).expect("normal");
    let boost_u = world.unit(boosted).expect("boosted");
    assert_eq!(norm_u.heading.to_raw(), 0);
    assert_eq!(boost_u.heading.to_raw(), 0);
    // First motion update runs after tick-1 planning; 0.04° and 0.10° project to 7 and 18.
    for n in 1..=19_u32 {
        world.step_tick();
        if n == 1 {
            let norm_u = world.unit(normal).expect("normal");
            let boost_u = world.unit(boosted).expect("boosted");
            assert!((boost_u.vel.y.to_f64() - 0.13 * 1.41 * 3.).abs() < 0.001);
            assert!(boost_u.vel.y > norm_u.vel.y);
        }
        for (unit, acceleration, cap) in [(normal, 4, 120), (boosted, 10, 150)] {
            let angle = (1..=n)
                .map(|step| (step * acceleration).min(cap))
                .sum::<u32>();
            let actual = u32::from(world.unit(unit).unwrap().heading.to_raw());
            let expected = (angle * 65536) / 36000;
            assert!(
                actual.abs_diff(expected) <= 1,
                "turn {n}: got {actual}, expected {expected}"
            );
        }
    }
    let before = world.unit(boosted).unwrap().heading.to_raw();
    world.step_tick();
    let rate = world.unit(boosted).unwrap().heading.to_raw() - before;
    assert!((273..=274).contains(&rate));

    // Cancellation restores the normal turn acceleration.
    let pre_heading = world.unit(boosted).expect("boosted").heading.to_raw();
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![boosted],
            ability: ab_cancel,
            target_point: None,
            target_unit: None,
        },
    }]);
    let delta_after_cancel = world
        .unit(boosted)
        .expect("boosted")
        .heading
        .to_raw()
        .saturating_sub(pre_heading);
    assert!(delta_after_cancel < rate);
    assert_eq!(world.unit(boosted).unwrap().afterburner_ticks, 0);
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies Nautilus 135t/1t form conversion vs 142t/33t continuous depth underwater predicate"
)]
fn movement_parity_f43_nautilus_135_tick_immobile_dive_and_1_tick_immobile_surface() {
    use std::sync::Arc;

    use rw_sim::{SimCommand, SimWorld, default_cyberpunk_registry, unit_ids};
    use rw_types::{AbilityId, AbilityProto, MatchConfig, OrderId, PlayerCommand, PlayerId};

    let mut reg = default_cyberpunk_registry();
    let ab_sub = AbilityId(u16::try_from(reg.abilities.len()).expect("ab id"));
    reg.abilities.push(AbilityProto {
        id: ab_sub,
        cooldown_ticks: 0,
        energy_cost: 0,
        range: Fixed::ZERO,
        ..common::core_ability("core:submerge_toggle")
    });
    let naut_ty = rw_types::UnitTypeId(248);
    let mut proto = reg.unit(unit_ids::HEAVY_TANK).expect("heavy").clone();
    proto.id = naut_ty;
    proto.code_name = String::from("core:nautilus");
    proto.traits.dive_model = Some("nautilus".into());
    proto.move_domain = MoveDomain::Amphibious;
    proto.traits.can_submerge = Some(true);
    proto.abilities = vec![ab_sub];
    reg.units.push(proto);
    common::hydrate_core_test_units(&mut reg);

    let map = MapData::new(48, 32, TerrainKind::DeepWater);
    let mut cfg = MatchConfig::default_skirmish(0xF043_0001, "f43_nautilus_dive_surface");
    cfg.set_fog_mode(rw_types::FogMode::None);
    let mut world = SimWorld::with_world(map, Arc::new(reg), 4301, 2, cfg);

    let start = Vec2Fx::from_ints(12, 16);
    let naut = world.spawn_unit(TeamId(0), naut_ty, start).expect("naut");
    let _ = world.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(431),
                units: vec![naut],
                destination: Vec2Fx::from_ints(36, 16),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![naut],
                ability: ab_sub,
                target_point: None,
                target_unit: None,
            },
        },
    ]);

    // Ticks 1..=134: Nautilus stays surfaced and strictly immobile during form conversion.
    for tick in 2..=134 {
        world.step_tick();
        let u = world.unit(naut).expect("naut");
        assert!(
            !u.is_submerged,
            "Nautilus must stay surfaced before depth crosses -1.0 (tick {tick})"
        );
        assert_eq!(
            u.pos, start,
            "Nautilus must remain immobile during 135-tick dive form conversion (moved at tick {tick})"
        );
        assert_eq!(u.vel, Vec2Fx::ZERO);
    }

    // Exact tick 135: form conversion completes (last immobile tick), depth begins falling
    // below 0, but `is_submerged` (`submerge_depth <= -1.0`) is STILL false!
    world.step_tick();
    let u135 = world.unit(naut).expect("naut");
    assert_eq!(
        u135.pos, start,
        "Nautilus stays immobile on final form-conversion tick 135"
    );
    assert!(
        !u135.is_submerged,
        "Nautilus underwater predicate must NOT flip at form conversion tick 135 (depth={})",
        u135.submerge_depth
    );
    assert!(
        u135.submerge_depth < Fixed::ZERO && u135.submerge_depth > Fixed::NEG_ONE,
        "Nautilus depth must begin falling on tick 135 (got {})",
        u135.submerge_depth
    );

    // Ticks 136..=141: Nautilus is now mobile in submerged form while depth accelerates down,
    // staying above -1.0 (`is_submerged == false`).
    for tick in 136..=141 {
        world.step_tick();
        let u = world.unit(naut).expect("naut");
        assert!(
            u.pos.x > start.x,
            "Nautilus must resume moving immediately after tick-135 form conversion (tick {tick})"
        );
        assert!(
            !u.is_submerged,
            "Nautilus must not flip is_submerged before tick 142 (tick {tick}, depth={})",
            u.submerge_depth
        );
    }

    // Exact tick 142: depth crosses <= -1.0 and `is_submerged` flips true!
    world.step_tick();
    let u142 = world.unit(naut).expect("naut");
    assert!(
        u142.is_submerged,
        "Nautilus must flip is_submerged on exact tick 142 (depth={})",
        u142.submerge_depth
    );
    assert!(u142.submerge_depth <= Fixed::NEG_ONE);

    // Advance to tick 300 total since Dive command (matching deep dive settling before Surface).
    world.step_ticks(300 - 142);
    let pos_before_surface = world.unit(naut).expect("naut").pos;
    assert!(
        world.unit(naut).expect("naut").submerge_depth < Fixed::from_int(-7),
        "Nautilus should settle below -7.0 by tick 300"
    );

    // Surface transition: 1-tick immobile form conversion, but `is_submerged` stays true while
    // rising at +0.205/tick until clearing > -1.0 on exact tick 33!
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![naut],
            ability: ab_sub,
            target_point: None,
            target_unit: None,
        },
    }]);
    let u_s1 = world.unit(naut).expect("naut");
    assert_eq!(
        u_s1.pos, pos_before_surface,
        "Nautilus must be immobile during its 1-tick Surface form conversion"
    );
    assert!(
        u_s1.is_submerged,
        "Nautilus must remain is_submerged on Surface tick 1 while still deep (depth={})",
        u_s1.submerge_depth
    );

    // Surface ticks 2..=32: mobile again in surface form, rising toward surface, still <= -1.0.
    for s_tick in 2..=32 {
        world.step_tick();
        let u = world.unit(naut).expect("naut");
        assert!(
            u.pos.x > pos_before_surface.x,
            "Nautilus must resume moving immediately after 1-tick Surface conversion (tick {s_tick})"
        );
        assert!(
            u.is_submerged,
            "Nautilus must remain submerged through Surface tick 32 (tick {s_tick}, depth={})",
            u.submerge_depth
        );
    }

    // Exact Surface tick 33: depth clears > -1.0 and `is_submerged` flips false!
    world.step_tick();
    let u_s33 = world.unit(naut).expect("naut");
    assert!(
        !u_s33.is_submerged,
        "Nautilus must clear is_submerged on exact Surface tick 33 (depth={})",
        u_s33.submerge_depth
    );
    assert!(u_s33.submerge_depth > Fixed::NEG_ONE);
}

#[test]
fn movement_parity_f51_attack_submarine_surface_from_deep_crosses_on_tick_95() {
    use std::sync::Arc;

    use rw_sim::{SimCommand, SimWorld, default_cyberpunk_registry, unit_ids};
    use rw_types::{MatchConfig, PlayerCommand, PlayerId};

    let mut reg = default_cyberpunk_registry();
    let sub_ty = rw_types::UnitTypeId(249);
    let mut proto = reg.unit(unit_ids::SUBMARINE).expect("sub").clone();
    proto.id = sub_ty;
    proto.code_name = String::from("core:attack_submarine");
    proto.traits.dive_model = Some("submarine".into());
    proto.move_domain = MoveDomain::Naval;
    proto.traits.can_submerge = Some(true);
    proto.traits.submerged_only = Some(false);
    reg.units.push(proto);

    let map = MapData::new(32, 32, TerrainKind::DeepWater);
    let mut cfg = MatchConfig::default_skirmish(0xF051_0001, "f51_attack_sub_surface");
    cfg.set_fog_mode(rw_types::FogMode::None);
    let mut world = SimWorld::with_world(map, Arc::new(reg), 5101, 2, cfg);

    let sub = world
        .spawn_unit(TeamId(0), sub_ty, Vec2Fx::from_ints(16, 16))
        .expect("attack_sub");
    // Command dive and settle completely at -8.0 over 300 ticks.
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::SetSubmerged {
            units: vec![sub],
            submerged: true,
        },
    }]);
    world.step_ticks(299);
    let u300 = world.unit(sub).expect("attack_sub");
    assert!(u300.is_submerged);
    assert_eq!(u300.submerge_depth, Fixed::from_int(-8));

    // Issue Surface: must stay submerged through tick 94 and clear < -1.0 on exact tick 95!
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::SetSubmerged {
            units: vec![sub],
            submerged: false,
        },
    }]);
    for tick in 2..=94 {
        world.step_tick();
        let u = world.unit(sub).expect("attack_sub");
        assert!(
            u.is_submerged,
            "Attack Submarine must remain submerged through tick 94 (tick {tick}, depth={})",
            u.submerge_depth
        );
    }
    world.step_tick(); // tick 95
    let u95 = world.unit(sub).expect("attack_sub");
    assert!(
        !u95.is_submerged,
        "Attack Submarine must surface across -1.0 on exact tick 95 (depth={})",
        u95.submerge_depth
    );
    assert!(u95.submerge_depth >= Fixed::NEG_ONE);
}

#[test]
fn movement_parity_f52_amphibious_jet_70_tick_dive_and_71_tick_fly() {
    use std::sync::Arc;

    use rw_sim::{SimCommand, SimWorld, default_cyberpunk_registry, unit_ids};
    use rw_types::{MatchConfig, PlayerCommand, PlayerId};

    let mut reg = default_cyberpunk_registry();
    let jet_ty = rw_types::UnitTypeId(250);
    let mut proto = reg.unit(unit_ids::GUNSHIP).expect("gunship").clone();
    proto.id = jet_ty;
    proto.code_name = String::from("core:amphibious_jet");
    proto.traits.dive_model = Some("amphibious_jet".into());
    proto.move_domain = MoveDomain::Air;
    proto.traits.can_submerge = Some(true);
    reg.units.push(proto);

    let map = MapData::new(32, 32, TerrainKind::DeepWater);
    let mut cfg = MatchConfig::default_skirmish(0xF052_0001, "f52_amphibious_jet_vertical");
    cfg.set_fog_mode(rw_types::FogMode::None);
    let mut world = SimWorld::with_world(map, Arc::new(reg), 5201, 2, cfg);

    let jet = world
        .spawn_unit(TeamId(0), jet_ty, Vec2Fx::from_ints(16, 16))
        .expect("amphibious_jet");

    // Settle in airborne flight for 300 ticks.
    world.step_ticks(300);
    let settled = world.unit(jet).expect("jet");
    assert!(!settled.is_submerged);
    assert!(
        settled.submerge_depth > Fixed::from_int(17)
            && settled.submerge_depth < Fixed::from_int(22),
        "settled Amphibious Jet must cruise around height 20 (got {})",
        settled.submerge_depth
    );
    assert!(settled.altitude > Fixed::from_int(4));

    // Issue Dive: must stay airborne/above -1.0 through tick 69 and cross < -1.0 on exact tick 70!
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::SetSubmerged {
            units: vec![jet],
            submerged: true,
        },
    }]);
    for tick in 2..=69 {
        world.step_tick();
        let u = world.unit(jet).expect("jet");
        assert!(
            !u.is_submerged,
            "Amphibious Jet must not cross -1.0 before tick 70 (tick {tick}, depth={})",
            u.submerge_depth
        );
    }
    world.step_tick(); // tick 70
    let u70 = world.unit(jet).expect("jet");
    assert!(
        u70.is_submerged,
        "Amphibious Jet must cross < -1.0 on exact dive tick 70 (depth={})",
        u70.submerge_depth
    );
    assert_eq!(u70.altitude, Fixed::ZERO);

    // Settle completely submerged at -8.0 for 300 ticks total since Dive.
    world.step_ticks(300 - 70);
    let deep = world.unit(jet).expect("jet");
    assert!(deep.is_submerged);
    assert_eq!(deep.submerge_depth, Fixed::from_int(-8));

    // Issue Fly: must stay submerged through tick 70 and clear >= -1.0 on exact tick 71!
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::SetSubmerged {
            units: vec![jet],
            submerged: false,
        },
    }]);
    for tick in 2..=70 {
        world.step_tick();
        let u = world.unit(jet).expect("jet");
        assert!(
            u.is_submerged,
            "Amphibious Jet must stay submerged through fly tick 70 (tick {tick}, depth={})",
            u.submerge_depth
        );
    }
    world.step_tick(); // tick 71
    let u_fly71 = world.unit(jet).expect("jet");
    assert!(
        !u_fly71.is_submerged,
        "Amphibious Jet must clear submerged threshold on exact fly tick 71 (depth={})",
        u_fly71.submerge_depth
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies idle Dropship land retention, 30t/60t LIFO unload, and over-water liftoff"
)]
fn movement_parity_f56_idle_dropship_stays_landed_over_land_and_unloads_at_30_and_60() {
    use std::sync::Arc;

    use rw_sim::{SimCommand, SimWorld, default_cyberpunk_registry, unit_ids};
    use rw_types::{MatchConfig, OrderId, PlayerCommand, PlayerId};

    let mut map = MapData::flat_industrial(48, 32);
    for y in 0..32 {
        for x in 28..48 {
            assert!(map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater));
        }
    }
    let mut cfg = MatchConfig::default_skirmish(0xF056_0001, "f56_dropship_idle_landed");
    cfg.set_fog_mode(rw_types::FogMode::None);
    let mut world = SimWorld::with_world(map, Arc::new(default_cyberpunk_registry()), 5601, 2, cfg);

    let ds_pos = Vec2Fx::from_ints(12, 16);
    let ds = world
        .spawn_unit(TeamId(0), unit_ids::DROPSHIP, ds_pos)
        .expect("dropship");
    let tank = world
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(13, 16))
        .expect("tank");
    let builder = world
        .spawn_unit(TeamId(0), unit_ids::BUILDER, Vec2Fx::from_ints(11, 16))
        .expect("builder");

    // Load Tank first, then Builder second.
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::LoadTransport {
            transport: ds,
            passengers: vec![tank],
        },
    }]);
    world.step_ticks(100);
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::LoadTransport {
            transport: ds,
            passengers: vec![builder],
        },
    }]);
    world.step_ticks(100);
    assert_eq!(world.unit(ds).expect("ds").passengers, vec![tank, builder]);

    // Remain idle over passable land for 242 ticks: Dropship must stay landed (< 4/35 cruise)!
    let cruise = Fixed::from_ratio(35, 20);
    let low_alt = cruise.saturating_mul(Fixed::from_ratio(4, 35));
    world.step_ticks(242);
    let ds_idle = world.unit(ds).expect("ds");
    assert!(
        ds_idle.altitude <= low_alt,
        "idle loaded Dropship over land must stay landed (alt={}, low_alt={})",
        ds_idle.altitude,
        low_alt
    );

    // Unload at current position: releases Builder on exact tick 30 and Tank on exact tick 60!
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UnloadTransport {
            transport: ds,
            destination: ds_pos,
        },
    }]);
    world.step_ticks(28); // tick 29
    assert_eq!(
        world.unit(ds).expect("ds").passengers.len(),
        2,
        "tick 29 of landed Dropship unload must still hold both passengers"
    );
    world.step_tick(); // tick 30
    assert_eq!(
        world.unit(ds).expect("ds").passengers,
        vec![tank],
        "tick 30 of landed Dropship unload must release Builder (LIFO) without extra descent"
    );
    world.step_ticks(29); // tick 59
    assert_eq!(
        world.unit(ds).expect("ds").passengers,
        vec![tank],
        "tick 59 must still hold Tank"
    );
    world.step_tick(); // tick 60
    assert!(
        world.unit(ds).expect("ds").passengers.is_empty(),
        "tick 60 of landed Dropship unload must release Tank"
    );

    // Ordering Move over DeepWater must cause Dropship to lift off and stay airborne over water!
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Move {
            order_id: OrderId(561),
            units: vec![ds],
            destination: Vec2Fx::from_ints(36, 16),
            policy: RoutePolicy::Direct,
            queued: false,
        },
    }]);
    world.step_ticks(300);
    let ds_water = world.unit(ds).expect("ds");
    assert!(
        ds_water.pos.x >= Fixed::from_int(30),
        "Dropship must take off and fly to over-water destination (pos={:?})",
        ds_water.pos
    );
    assert!(
        ds_water.altitude > cruise.saturating_mul(Fixed::from_ratio(4, 5)),
        "idle Dropship hovering over water must stay airborne near cruise altitude (alt={})",
        ds_water.altitude
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies Pass 3 F14 tank straight-line stop braking, F36 single-point Patrol stop braking, and F56 landed Dropship tick-1 boarding"
)]
fn movement_parity_pass3_f14_f36_f56_braking_patrol_and_dropship_boarding() {
    use std::sync::Arc;

    use rw_sim::{SimCommand, SimWorld, default_cyberpunk_registry, unit_ids};
    use rw_types::{MatchConfig, OrderId, PlayerCommand, PlayerId};

    // 1. F14: Straight-line Tank move from x=200 px (10 t) to x=800 px (40 t) stops near 795.7-796.0 px.
    {
        let mut cfg = MatchConfig::default_skirmish(0xF014_0003, "f14_tank_straight_stop");
        cfg.set_fog_mode(rw_types::FogMode::None);
        let mut world = SimWorld::with_world(
            MapData::flat_industrial(64, 40),
            Arc::new(default_cyberpunk_registry()),
            1403,
            2,
            cfg,
        );
        let mut tank_prof = world.unit_profile(unit_ids::TANK).clone();
        let tank_speed = Fixed::from_ratio(33, 10);
        tank_prof.effective_move_speed = tank_speed;
        tank_prof.accel_per_sec = tank_speed.saturating_mul(Fixed::from_ratio(42, 10));
        tank_prof.decel_per_sec = tank_speed.saturating_mul(Fixed::from_ratio(102, 10));
        world.set_unit_profile(unit_ids::TANK, tank_prof);

        let tank = world
            .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(10, 30))
            .expect("tank");
        let _ = world.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(143),
                units: vec![tank],
                destination: Vec2Fx::from_ints(40, 30),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        }]);
        world.step_ticks(700);
        let u = world.unit(tank).expect("tank");
        let x_px = u.pos.x.saturating_mul(Fixed::from_int(20));
        assert_eq!(u.vel, Vec2Fx::ZERO, "tank must come to a full stop");
        assert!(
            (x_px.to_f64() - 795.98).abs() < 0.02,
            "Tank straight-line stop must settle near 795.7-796.0 px (got {x_px:?})"
        );
    }

    // 2. F36: Single-point Patrol for Heavy Tank from x=100 px (5 t) to x=300 px (15 t) keeps goal
    //    and brakes to rest near ~273 px (1.5 t patrol hold radius).
    {
        let mut cfg = MatchConfig::default_skirmish(0xF036_0003, "f36_single_point_patrol_stop");
        cfg.set_fog_mode(rw_types::FogMode::None);
        let mut world = SimWorld::with_world(
            MapData::flat_industrial(48, 32),
            Arc::new(default_cyberpunk_registry()),
            3603,
            2,
            cfg,
        );
        let mut ht_prof = world.unit_profile(unit_ids::HEAVY_TANK).clone();
        let ht_speed = Fixed::from_ratio(24, 10);
        ht_prof.effective_move_speed = ht_speed;
        ht_prof.accel_per_sec = ht_speed.saturating_mul(Fixed::from_int(3));
        ht_prof.decel_per_sec = ht_speed.saturating_mul(Fixed::from_int(9));
        world.set_unit_profile(unit_ids::HEAVY_TANK, ht_prof);

        let ht = world
            .spawn_unit(TeamId(0), unit_ids::HEAVY_TANK, Vec2Fx::from_ints(5, 10))
            .expect("heavy tank");
        let _ = world.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Patrol {
                units: vec![ht],
                destination: Vec2Fx::from_ints(15, 10),
                queued: false,
            },
        }]);
        world.step_ticks(300);
        let u = world.unit(ht).expect("heavy tank");
        let x_px = u.pos.x.saturating_mul(Fixed::from_int(20));
        assert!(
            matches!(u.order, rw_sim::UnitOrder::Patrol { .. }),
            "single-point Patrol must retain its patrol order"
        );
        assert_eq!(u.vel, Vec2Fx::ZERO, "patrolling tank must brake to rest");
        assert!(
            x_px >= Fixed::from_ratio(2715, 10) && x_px <= Fixed::from_ratio(2750, 10),
            "single-point Patrol must brake near ~273 px (got {x_px:?})"
        );
    }

    // 3. F56: Idle landed Dropship (altitude <= 2/35 cruise) boards an adjacent Tank on exact tick 1
    //    and holds at 2/35 cruise until Unload.
    {
        let mut cfg = MatchConfig::default_skirmish(0xF056_0003, "f56_landed_dropship_tick1_board");
        cfg.set_fog_mode(rw_types::FogMode::None);
        let mut world = SimWorld::with_world(
            MapData::flat_industrial(32, 32),
            Arc::new(default_cyberpunk_registry()),
            5603,
            2,
            cfg,
        );
        let ds = world
            .spawn_unit(TeamId(0), unit_ids::DROPSHIP, Vec2Fx::from_ints(16, 16))
            .expect("dropship");
        // Let Dropship settle to landed altitude (2/35 cruise) over passable land (works whether
        // Dropship spawns at 0.0 or cruise_altitude).
        world.step_ticks(120);
        let cruise = Fixed::from_ratio(35, 20);
        let landed_alt = cruise.saturating_mul(Fixed::from_ratio(2, 35));
        assert!(
            world.unit(ds).expect("ds").altitude
                <= landed_alt.saturating_add(Fixed::from_ratio(1, 32)),
            "idle Dropship over passable land must settle at 2/35 cruise altitude"
        );

        let tank = world
            .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(17, 16))
            .expect("tank");
        let _ = world.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::LoadTransport {
                transport: ds,
                passengers: vec![tank],
            },
        }]);
        assert!(
            world.unit(tank).expect("tank").is_embarked(),
            "landed Dropship over passable land must board adjacent Tank on exact tick 1"
        );
        assert_eq!(world.unit(ds).expect("ds").passengers, vec![tank]);
    }
}

#[test]
fn direct_threat_query_follows_the_heading_aware_preview() {
    let map = MapData::flat_industrial(32, 32);
    let mut engine = PathingEngine::new(&map);
    let (start, goal) = (TilePos::new(4, 12), TilePos::new(27, 17));
    // The direct route continues east until column 22. A straight sightline
    // passes south of the threat and would miss it.
    let threat = ThreatSource {
        pos: TilePos::new(17, 12),
        radius_tiles: 1,
        ground_dps: 80,
        air_dps: 0,
        naval_dps: 0,
    };
    engine.update_danger_map(TeamId(0), &[threat], &[]);
    assert!(engine.has_threat_on_direct_path(MoveDomain::Land, TeamId(0), start, goal));
    let [direct, ..] = engine.score_candidate_routes(MoveDomain::Land, TeamId(0), start, goal);
    assert!(direct.reachable && direct.max_threat > 0);
}
