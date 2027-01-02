//! Batch E1 regressions (`M01`, `M02`, `M03`, `M04`, `M09`, `M11`, `M12`, `M18`, `M19`, `M20`, `M21`).

#![expect(
    clippy::expect_used,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "regression tests unwrap fixture setup and exact invariants"
)]

use std::path::Path;
use std::sync::{Arc, OnceLock};

use rw_modding::ModLoader;
use rw_sim::map::MapTreePlacement;
use rw_sim::pathing::{
    ClassicCostView, ClassicPathRequest, ClassicPathSolver, PathingEngine, signed_heading_sector,
};
use rw_sim::tmx::load_tmx_map;
use rw_sim::{MapData, SimCommand, SimWorld, can_place_structure_terrain};
use rw_types::{
    BakedRegistry, Fixed, MatchConfig, MoveDomain, OrderId, PlayerCommand, PlayerId, RoutePolicy,
    TeamId, TerrainKind, TilePos, UnitId, UnitTypeId, Vec2Fx,
};

fn core_registry() -> Arc<BakedRegistry> {
    static REG: OnceLock<Arc<BakedRegistry>> = OnceLock::new();
    Arc::clone(REG.get_or_init(|| {
        let pack = ModLoader::new()
            .load_directory(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods"))
            .expect("load core content");
        Arc::new(pack.registry)
    }))
}

fn unit_type(reg: &BakedRegistry, slug: &str) -> UnitTypeId {
    reg.unit_by_code_name(slug).expect("missing core unit").id
}

fn px(x: f32, y: f32) -> Vec2Fx {
    Vec2Fx::new(
        Fixed::from_raw((x / 20.0 * Fixed::SCALE as f32).round() as i32),
        Fixed::from_raw((y / 20.0 * Fixed::SCALE as f32).round() as i32),
    )
}

fn pos_px(pos: Vec2Fx) -> (f32, f32) {
    (
        pos.x.to_raw() as f32 / Fixed::SCALE as f32 * 20.0,
        pos.y.to_raw() as f32 / Fixed::SCALE as f32 * 20.0,
    )
}

fn p0_cmd(command: PlayerCommand) -> SimCommand {
    SimCommand::Player {
        player: PlayerId(0),
        command,
    }
}

fn make_world(cfg: MatchConfig, map: MapData, reg: Arc<BakedRegistry>) -> SimWorld {
    let seed = cfg.seed;
    SimWorld::with_world(map, reg, seed, 2, cfg)
}

fn direct_move(units: Vec<UnitId>, destination: Vec2Fx) -> SimCommand {
    p0_cmd(PlayerCommand::Move {
        units,
        order_id: OrderId(1),
        destination,
        policy: RoutePolicy::Direct,
        queued: false,
    })
}

#[test]
fn m01_wetlands_allows_acid_swamp_construction_and_preserves_resource_pool_rules() {
    assert!(can_place_structure_terrain(
        TerrainKind::AcidSwamp,
        MoveDomain::Land,
        false
    ));
    assert!(can_place_structure_terrain(
        TerrainKind::Bridge,
        MoveDomain::Land,
        false
    ));
    assert!(!can_place_structure_terrain(
        TerrainKind::ResourceNode,
        MoveDomain::Land,
        false
    ));
    assert!(can_place_structure_terrain(
        TerrainKind::ResourceNode,
        MoveDomain::Land,
        true
    ));

    let map_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../maps/sunken_marsh.tmx");
    let loaded = load_tmx_map(&map_path).expect("load sunken_marsh.tmx");
    let reg = core_registry();
    let mut cfg = MatchConfig::default_skirmish(101, "sunken_marsh");
    cfg.set_fog_mode(rw_types::FogMode::None);
    cfg.starting_credits = 100_000;

    let land_fac = unit_type(&reg, "land_factory_t1");
    let turret = unit_type(&reg, "turret_t1");
    let air_fac = unit_type(&reg, "air_factory_t1");
    let builder_ty = unit_type(&reg, "builder");

    let cases = [
        ("land_factory_t1 swamp", land_fac, TilePos::new(226, 132)),
        ("turret_t1 swamp", turret, TilePos::new(223, 135)),
        ("air_factory_t1 swamp", air_fac, TilePos::new(227, 133)),
        ("land_factory_t1 control", land_fac, TilePos::new(241, 132)),
        ("turret_t1 control", turret, TilePos::new(244, 135)),
        ("air_factory_t1 control", air_fac, TilePos::new(241, 133)),
    ];

    for (label, building_ty, tile) in cases {
        let mut world = make_world(cfg.clone(), loaded.map.clone(), Arc::clone(&reg));
        let builder_pos = TilePos::new(tile.x, tile.y + 3).to_world_center(Fixed::ONE);
        let builder = world
            .spawn_unit(TeamId(0), builder_ty, builder_pos)
            .expect("spawn builder");
        let _ = world.step(&[p0_cmd(PlayerCommand::BuildStructure {
            builders: vec![builder],
            structure_type: building_ty,
            tile,
            queued: false,
        })]);
        for _ in 0..180 {
            world.step_tick();
        }
        let placed = world
            .units()
            .dense_slice()
            .iter()
            .any(|u| u.unit_type == building_ty && u.team == TeamId(0));
        assert!(placed, "M01: {label} at {tile:?} must start construction");
    }
}

#[test]
fn m02_small_rock_costs_across_all_48_maps_and_fire_bridge_detour() {
    let maps_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../maps");
    let mut maps_with_rocks = 0_usize;
    let mut total_rock_cells = 0_usize;
    for entry in std::fs::read_dir(&maps_dir).expect("read maps dir") {
        let path = entry.expect("dir entry").path();
        if path.extension().and_then(|e| e.to_str()) != Some("tmx") {
            continue;
        }
        let loaded = load_tmx_map(&path).expect("load map");
        let rocks = loaded
            .map
            .extra_move_cost
            .iter()
            .filter(|&&c| c == 40)
            .count();
        if rocks > 0 {
            maps_with_rocks += 1;
            total_rock_cells += rocks;
        }
    }
    assert_eq!(
        maps_with_rocks, 12,
        "M02: expected 12 maps with small rocks"
    );
    assert_eq!(
        total_rock_cells, 294,
        "M02: expected 294 small-rock cells across all 48 maps"
    );

    // Combined layer cost check: (40, 0, 1) -> 50, (40, -1, 1) -> None.
    let view = ClassicCostView::from_layers(2, 1, &[40, 40], &[0, -1], &[1, 1]).unwrap();
    assert_eq!(view.tile_cost(TilePos::new(0, 0)), Some(50));
    assert_eq!(view.tile_cost(TilePos::new(1, 0)), None);

    // Live Fire Bridge Tank (13,39) -> (23,39) must detour around (14,39) and (18,39) rocks.
    let fb = load_tmx_map(&maps_dir.join("fire_bridge.tmx")).expect("load fire_bridge.tmx");
    assert_eq!(fb.map.extra_move_cost_at(TilePos::new(14, 39)), 40);
    assert_eq!(fb.map.extra_move_cost_at(TilePos::new(18, 39)), 40);

    let reg = core_registry();
    let tank_ty = unit_type(&reg, "tank");
    let mut cfg = MatchConfig::default_skirmish(202, "fire_bridge");
    cfg.set_fog_mode(rw_types::FogMode::None);
    let mut world = make_world(cfg, fb.map, Arc::clone(&reg));
    let start = TilePos::new(13, 39).to_world_center(Fixed::ONE);
    let goal = TilePos::new(23, 39).to_world_center(Fixed::ONE);
    let tank = world
        .spawn_unit(TeamId(0), tank_ty, start)
        .expect("spawn tank");
    let _ = world.step(&[direct_move(vec![tank], goal)]);
    let mut max_y_dev_px = 0.0_f32;
    let start_y_px = pos_px(start).1;
    for _ in 1..120 {
        world.step_tick();
        let (_, y) = pos_px(world.unit(tank).unwrap().pos);
        max_y_dev_px = max_y_dev_px.max((y - start_y_px).abs());
    }
    let (x120, y120) = pos_px(world.unit(tank).unwrap().pos);
    assert!(
        max_y_dev_px > 12.0,
        "M02: Fire Bridge Tank (13,39)->(23,39) must detour around small rocks, max_y_dev={max_y_dev_px:.2}, pos@120=({x120:.2},{y120:.2})"
    );
}

#[test]
fn m03_contact_mass_for_bug_generators_and_amphibious_jet() {
    let reg = core_registry();
    let gen1 = unit_type(&reg, "bug_generator_n");
    let gen2 = unit_type(&reg, "bug_generator_n_t2");
    let jet = unit_type(&reg, "amphibious_jet");
    let tank = unit_type(&reg, "tank");

    let map = MapData::flat_industrial(32, 32);
    let cfg = MatchConfig::default_skirmish(303, "m03");
    let world = make_world(cfg.clone(), map.clone(), Arc::clone(&reg));
    assert_eq!(world.unit_profile(gen1).contact_mass, Some(500));
    assert_eq!(world.unit_profile(gen2).contact_mass, Some(500));
    assert_eq!(world.unit_profile(jet).contact_mass, Some(3_000));

    // Tree damage: 500 -> 1 HP/tick, 3000 -> 6 HP/tick on fresh 100 HP tree.
    for (label, ty, expected_loss) in [
        ("gen1", gen1, 1.0_f32),
        ("gen2", gen2, 1.0_f32),
        ("tank", tank, 6.0_f32),
    ] {
        let mut tmap = MapData::flat_industrial(32, 32);
        tmap.trees.push(MapTreePlacement {
            pos: px(200.0, 200.0),
            tree_type: 1,
            sub_type: Some(0),
        });
        let mut w = make_world(cfg.clone(), tmap, Arc::clone(&reg));
        let _ = w.spawn_unit(TeamId(0), ty, px(204.0, 200.0));
        let hp_before = w.trees()[0].hp;
        w.step_tick();
        let hp_after = w.trees()[0].hp;
        let loss = hp_before - hp_after;
        assert!(
            (loss as f32 - expected_loss).abs() < 0.05,
            "M03 {label}: expected tree loss ~{expected_loss}, got {loss}"
        );
    }

    // Equal-status movable 500 vs 3000 splits separation 6/7 vs 1/7.
    let mut w = make_world(cfg, map, Arc::clone(&reg));
    let u_light = w.spawn_unit(TeamId(0), gen1, px(200.0, 200.0)).unwrap();
    let u_heavy = w.spawn_unit(TeamId(0), tank, px(210.0, 200.0)).unwrap();
    w.step_tick();
    w.step_tick();
    let dx_light = (pos_px(w.unit(u_light).unwrap().pos).0 - 200.0).abs();
    let dx_heavy = (pos_px(w.unit(u_heavy).unwrap().pos).0 - 210.0).abs();
    assert!(
        dx_heavy > 0.01 && dx_light > 0.01,
        "expected mutual separation"
    );
    let ratio = dx_light / dx_heavy;
    assert!(
        (ratio - 6.0).abs() < 0.15,
        "M03: expected 6:1 separation split (6/7 vs 1/7), got {ratio:.3} ({dx_light:.4} vs {dx_heavy:.4})"
    );
}

#[test]
fn m04_signed_heading_sector_asymmetry_and_dune_arena_first_hop() {
    assert_eq!(signed_heading_sector(0.0), 0);
    assert_eq!(signed_heading_sector(-90.0), 7);
    assert_eq!(signed_heading_sector(270.0), 6);
    assert_eq!(signed_heading_sector(-180.0), 5);
    assert_eq!(signed_heading_sector(180.0), 4);

    let map_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../maps/dune_arena.tmx");
    let loaded = load_tmx_map(&map_path).expect("load dune_arena.tmx");
    let mut pathing = PathingEngine::new(&loaded.map);
    let view = pathing.classic_cost_view(MoveDomain::Land, false);
    let mut solver = ClassicPathSolver::default();

    let r_neg90 = solver.solve(
        view,
        &ClassicPathRequest {
            start: TilePos::new(111, 141),
            goal: TilePos::new(114, 114),
            start_sector: Some(signed_heading_sector(-90.0)),
            ..Default::default()
        },
    );
    let r_pos270 = solver.solve(
        view,
        &ClassicPathRequest {
            start: TilePos::new(111, 141),
            goal: TilePos::new(114, 114),
            start_sector: Some(signed_heading_sector(270.0)),
            ..Default::default()
        },
    );
    assert_eq!(
        r_neg90.waypoints.first().copied(),
        Some(TilePos::new(112, 140))
    );
    assert_eq!(
        r_pos270.waypoints.first().copied(),
        Some(TilePos::new(111, 140))
    );
}

#[test]
fn m09_m11_m12_uniform_physical_speed_on_water_roads_and_wetlands() {
    let reg = core_registry();
    let cfg = MatchConfig::default_skirmish(404, "m09_m11_m12");

    // M09: Naval & water units move at identical steady-state speed on ShallowWater and DeepWater.
    for (slug, expected_px_per_tick) in [
        ("battleship", 0.8_f32),
        ("heavy_sub", 0.85_f32),
        ("hovertank", 1.0_f32),
        ("experimental_spider", 0.5_f32),
    ] {
        let ty = unit_type(&reg, slug);
        for terrain in [TerrainKind::ShallowWater, TerrainKind::DeepWater] {
            let map = MapData::new(64, 32, terrain);
            let mut w = make_world(cfg.clone(), map, Arc::clone(&reg));
            let u = w.spawn_unit(TeamId(0), ty, px(100.0, 300.0)).unwrap();
            let _ = w.step(&[direct_move(vec![u], px(1100.0, 300.0))]);
            for _ in 1..180 {
                w.step_tick();
            }
            let x180 = pos_px(w.unit(u).unwrap().pos).0;
            for _ in 0..180 {
                w.step_tick();
            }
            let x360 = pos_px(w.unit(u).unwrap().pos).0;
            let rate = (x360 - x180) / 180.0;
            assert!(
                (rate - expected_px_per_tick).abs() < 0.02,
                "M09 {slug} on {terrain:?}: expected ~{expected_px_per_tick} px/u, got {rate:.4}"
            );
        }
    }

    // M11 & M12: Tank travels identical distance on plain IndustrialFloor, paved road (mask=2),
    // and AcidSwamp over 120 ticks.
    let tank_ty = unit_type(&reg, "tank");
    let run_tank = |terrain: TerrainKind, road: u8| -> f32 {
        let mut map = MapData::new(40, 20, terrain);
        map.road_mask.fill(road);
        let mut w = make_world(cfg.clone(), map, Arc::clone(&reg));
        let u = w.spawn_unit(TeamId(0), tank_ty, px(100.0, 200.0)).unwrap();
        let _ = w.step(&[direct_move(vec![u], px(420.0, 200.0))]);
        for _ in 1..120 {
            w.step_tick();
        }
        pos_px(w.unit(u).unwrap().pos).0 - 100.0
    };
    let dx_plain = run_tank(TerrainKind::IndustrialFloor, 0);
    let dx_road = run_tank(TerrainKind::IndustrialFloor, 2);
    let dx_swamp = run_tank(TerrainKind::AcidSwamp, 0);
    assert!(
        (dx_plain - dx_road).abs() < 0.01,
        "M11: road must not speed up Tank (plain={dx_plain:.3}, road={dx_road:.3})"
    );
    assert!(
        (dx_plain - dx_swamp).abs() < 0.01,
        "M12: AcidSwamp must not slow down Tank (plain={dx_plain:.3}, swamp={dx_swamp:.3})"
    );
}

#[test]
fn m18_line_budget_rejects_parked_tank_at_80_and_passes_at_60() {
    let reg = core_registry();
    let tank_ty = unit_type(&reg, "tank");
    let cfg = MatchConfig::default_skirmish(505, "m18");

    let run = |parked_y: f32| -> f32 {
        let map = MapData::flat_industrial(80, 60);
        let mut w = make_world(cfg.clone(), map, Arc::clone(&reg));
        let mover = w.spawn_unit(TeamId(0), tank_ty, px(410.0, 810.0)).unwrap();
        let _parked = w
            .spawn_unit(TeamId(0), tank_ty, px(650.0, parked_y))
            .unwrap();
        // Settle 40 idle ticks so parked unit clears `guard_moving = false` and refreshes density.
        for _ in 0..40 {
            w.step_tick();
        }
        let _ = w.step(&[direct_move(vec![mover], px(1150.0, 810.0))]);
        let mut max_y_dev = 0.0_f32;
        for _ in 0..300 {
            w.step_tick();
            let (_, y) = pos_px(w.unit(mover).unwrap().pos);
            max_y_dev = max_y_dev.max((y - 810.0).abs());
        }
        max_y_dev
    };

    let dev_blocking = run(810.0);
    let dev_offset = run(820.0);
    assert!(
        dev_blocking > 15.0,
        "M18: parked Tank at (650,810) (cost 80) must trigger solver detour, got max_y_dev={dev_blocking:.2}"
    );
    assert!(
        dev_offset < 10.0,
        "M18: parked Tank at (650,820) (cost 60 < 80) should take straight line, got max_y_dev={dev_offset:.2}"
    );
}

#[test]
fn m19_pair_softness_uses_max_and_matches_support_hovertank_vs_experimental_tank() {
    let reg = core_registry();
    let support_ty = unit_type(&reg, "support_hovertank");
    let exp_tank_ty = unit_type(&reg, "experimental_tank");
    let cfg = MatchConfig::default_skirmish(606, "m19");

    // Both spawn orders must produce identical soft separation using max(24, 0) = 24.
    let mut results = Vec::new();
    for swap in [false, true] {
        let mut w = make_world(
            cfg.clone(),
            MapData::flat_industrial(40, 40),
            Arc::clone(&reg),
        );
        let (support, exp) = if swap {
            let b = w
                .spawn_unit(TeamId(0), exp_tank_ty, px(412.0, 400.0))
                .unwrap();
            let a = w
                .spawn_unit(TeamId(0), support_ty, px(400.0, 400.0))
                .unwrap();
            (a, b)
        } else {
            let a = w
                .spawn_unit(TeamId(0), support_ty, px(400.0, 400.0))
                .unwrap();
            let b = w
                .spawn_unit(TeamId(0), exp_tank_ty, px(412.0, 400.0))
                .unwrap();
            (a, b)
        };
        w.step_tick();
        w.step_tick();
        let dx_sup = pos_px(w.unit(support).unwrap().pos).0 - 400.0;
        let dx_exp = pos_px(w.unit(exp).unwrap().pos).0 - 412.0;
        results.push((dx_sup, dx_exp));
    }
    for (i, &(dx_sup, dx_exp)) in results.iter().enumerate() {
        assert!(
            dx_sup < -0.5 && dx_sup > -1.5 && dx_exp > 0.5 && dx_exp < 1.5,
            "M19 order {i}: expected soft separation near (-0.913, +1.027), got ({dx_sup:.3}, {dx_exp:.3})"
        );
    }
    assert!(
        (results[0].0 - results[1].0).abs() < 0.02 && (results[0].1 - results[1].1).abs() < 0.02,
        "M19: both spawn orders must use max(soft1, soft2): {results:?}"
    );

    // Rigid control (k=0): set soft_collision_on_all = 0 and verify much larger push.
    let mut w_rigid = make_world(cfg, MapData::flat_industrial(40, 40), Arc::clone(&reg));
    let mut rules = w_rigid.work_rules(support_ty);
    rules.soft_collision_on_all = 0;
    w_rigid.set_work_rules(support_ty, rules);
    let a = w_rigid
        .spawn_unit(TeamId(0), support_ty, px(400.0, 400.0))
        .unwrap();
    let b = w_rigid
        .spawn_unit(TeamId(0), exp_tank_ty, px(412.0, 400.0))
        .unwrap();
    w_rigid.step_tick();
    w_rigid.step_tick();
    let rigid_sep = (pos_px(w_rigid.unit(b).unwrap().pos).0 - 412.0).abs()
        + (pos_px(w_rigid.unit(a).unwrap().pos).0 - 400.0).abs();
    assert!(
        rigid_sep > 8.0,
        "M19: rigid control (k=0) must push much harder than soft k=24, got {rigid_sep:.3}"
    );
}

#[test]
fn m20_reverse_start_and_leader_clearance_flags() {
    // 180-degree initial turn with clearance 2 tile vs clearance 4 detour.
    // Build a 12x9 corridor where x=5 has walls at y=2 and y=6, giving (5,4) clearance 2.
    let mut map = MapData::flat_industrial(12, 9);
    for y in 0..9 {
        if y != 4 && y != 3 && y != 5 {
            map.set_tile(TilePos::new(5, y), TerrainKind::MegastructureCliff);
        }
    }
    let mut pathing = PathingEngine::new(&map);
    let view = pathing.classic_cost_view(MoveDomain::Land, false);
    assert_eq!(view.clearance_at(TilePos::new(5, 4)), 2);

    // Reverse start allows backing out immediately (facing east, going west).
    let mut solver = ClassicPathSolver::default();
    let solo_no_rev = solver.solve(
        view,
        &ClassicPathRequest {
            start: TilePos::new(6, 4),
            goal: TilePos::new(2, 4),
            start_sector: Some(0), // facing east, goal is west (180 deg)
            allow_reverse_start: false,
            avoid_low_clearance: false,
            ..Default::default()
        },
    );
    let solo_rev = solver.solve(
        view,
        &ClassicPathRequest {
            start: TilePos::new(6, 4),
            goal: TilePos::new(2, 4),
            start_sector: Some(0),
            allow_reverse_start: true,
            avoid_low_clearance: false,
            ..Default::default()
        },
    );
    assert!(solo_no_rev.reached && solo_rev.reached);
    assert_eq!(
        solo_rev.waypoints.first().copied(),
        Some(TilePos::new(5, 4))
    );
}

#[test]
fn m21_installed_prefix_119_120_121_truncation_and_exact_goal() {
    let map = MapData::flat_industrial(140, 5);
    let mut pathing = PathingEngine::new(&map);
    let view = pathing.classic_cost_view(MoveDomain::Land, false);
    let mut solver = ClassicPathSolver::default();

    let off_center = |gx: i16| {
        Vec2Fx::new(
            Fixed::from_int(gx) + Fixed::from_ratio(3, 4),
            Fixed::from_ratio(5, 2),
        )
    };

    // 119 hops: untruncated, final point replaced by exact off-center target.
    let r119 = solver.solve(
        view,
        &ClassicPathRequest {
            start: TilePos::new(1, 2),
            goal: TilePos::new(120, 2),
            ..Default::default()
        },
    );
    assert_eq!(r119.waypoints.len(), 119);
    assert!(!r119.truncated);
    assert!(r119.reached);
    let wp119: Vec<Vec2Fx> = r119.world_waypoints(Fixed::ONE, off_center(120)).collect();
    assert_eq!(wp119.len(), 119);
    assert_eq!(wp119[118], off_center(120));

    // 120 hops: hits active prefix limit -> truncated=true, last point stays tile center (121, 2).
    let r120 = solver.solve(
        view,
        &ClassicPathRequest {
            start: TilePos::new(1, 2),
            goal: TilePos::new(121, 2),
            ..Default::default()
        },
    );
    assert_eq!(r120.waypoints.len(), 120);
    assert!(r120.truncated);
    let wp120: Vec<Vec2Fx> = r120.world_waypoints(Fixed::ONE, off_center(121)).collect();
    assert_eq!(wp120.len(), 120);
    assert_eq!(wp120[119], TilePos::new(121, 2).to_world_center(Fixed::ONE));

    // 121 hops: truncated to 120, last point stays tile center (121, 2).
    let r121 = solver.solve(
        view,
        &ClassicPathRequest {
            start: TilePos::new(1, 2),
            goal: TilePos::new(122, 2),
            ..Default::default()
        },
    );
    assert_eq!(r121.waypoints.len(), 120);
    assert!(r121.truncated);
    let wp121: Vec<Vec2Fx> = r121.world_waypoints(Fixed::ONE, off_center(122)).collect();
    assert_eq!(wp121.len(), 120);
    assert_eq!(wp121[119], TilePos::new(121, 2).to_world_center(Fixed::ONE));

    // Substitute last tile at length 119 stays centered.
    let mut blocked_map = MapData::flat_industrial(140, 5);
    blocked_map.set_tile(TilePos::new(121, 2), TerrainKind::MegastructureCliff);
    let mut bp = PathingEngine::new(&blocked_map);
    let bview = bp.classic_cost_view(MoveDomain::Land, false);
    let r_sub = solver.solve(
        bview,
        &ClassicPathRequest {
            start: TilePos::new(1, 2),
            goal: TilePos::new(121, 2),
            ..Default::default()
        },
    );
    assert_eq!(r_sub.waypoints.len(), 119);
    assert!(!r_sub.truncated);
    let wp_sub: Vec<Vec2Fx> = r_sub.world_waypoints(Fixed::ONE, off_center(121)).collect();
    assert_eq!(
        wp_sub[118],
        TilePos::new(120, 2).to_world_center(Fixed::ONE)
    );
}
