//! Pass-2 Combat, Projectiles, Movement, Kinematics, Spatial & Pathing regressions
//! (`P2CM-001`..`P2CM-065`).

#![expect(
    clippy::expect_used,
    reason = "integration regression tests assert exact behavioral parity invariants"
)]

use std::{
    path::Path,
    sync::{Arc, OnceLock},
};

use rw_modding::ModLoader;
use rw_sim::{
    ActionWorkItem, ActionWorkKind, IdleSweepSpec, MapData, ModularSlotAction, PathingEngine,
    SimCommand, SimWorld, StructureFootprint, ThreatSource, UnitOrder, default_cyberpunk_registry,
    pathing::terrain_passable_at, specs::ProjectileFlightSpec, unit_ids,
};
use rw_types::{
    AngleFx, AreaDamageDomain, BakedRegistry, Fixed, FogMode, MatchConfig, ModularSlotKind,
    MoveDomain, OrderId, PlayerCommand, PlayerId, ProjectileKind, RoutePolicy, Stance, TeamId,
    TerrainKind, TilePos, UnitId, Vec2Fx,
};

fn core_registry() -> Arc<BakedRegistry> {
    static CORE: OnceLock<Arc<BakedRegistry>> = OnceLock::new();
    Arc::clone(CORE.get_or_init(|| {
        Arc::new(
            ModLoader::new()
                .load_directory(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods"))
                .expect("load core mod")
                .registry,
        )
    }))
}

fn skirmish_cfg(seed: u64, name: &str, fog: FogMode) -> MatchConfig {
    let mut cfg = MatchConfig::default_skirmish(seed, name);
    cfg.set_fog_mode(fog);
    cfg.starting_credits = 500_000;
    cfg.nukes_enabled = true;
    cfg
}

fn flat_core_world(seed: u64, terrain: TerrainKind, fog: FogMode) -> SimWorld {
    SimWorld::with_world(
        MapData::new(80, 80, terrain),
        core_registry(),
        seed,
        2,
        skirmish_cfg(seed, "p2cm", fog),
    )
}

fn spawn_core(w: &mut SimWorld, team: u8, code: &str, pos: Vec2Fx) -> UnitId {
    let ty = w.registry().unit_by_code_name(code).expect(code).id;
    w.spawn_unit(TeamId(team), ty, pos).expect("spawn unit")
}

#[test]
fn p2cm002_idle_recenter_runs_under_hold_fire_and_on_secondary_turret() {
    let mut w = flat_core_world(9002, TerrainKind::IndustrialFloor, FogMode::None);
    let tank_ty = w.registry().unit_by_code_name("tank").expect("tank").id;
    let mut prof = w.unit_profile(tank_ty).clone();
    // Add a second independent turret that should recenter even while turret 0 engages.
    let mut sec = prof.turrets[0];
    sec.should_reset_turret = true;
    sec.can_shoot = false;
    sec.parent_turret = None;
    sec.idle_sweep = None;
    prof.turrets.push(sec);
    w.set_unit_profile(tank_ty, prof);

    // 1. Cease-fire (HoldFire) unit still recenters its off-angle turret.
    let hf_tank = w
        .spawn_unit(TeamId(0), tank_ty, Vec2Fx::from_ints(20, 20))
        .expect("hf_tank");
    {
        let u = w.unit_mut(hf_tank).expect("hf_tank");
        u.stance = Stance::HoldFire;
        u.heading = AngleFx::ZERO;
        u.turrets[0].world_angle = AngleFx::from_degrees_int(90);
        u.turrets[0].world_angle_f32_bits = 90.0_f32.to_bits();
        u.turrets[0].has_precise_angle = true;
        u.turrets[0].idle_recenter_ticks = 0;
    }
    w.step_ticks(30);
    let hf_deg = f32::from_bits(w.unit(hf_tank).expect("hf_tank").turrets[0].world_angle_f32_bits);
    assert!(
        hf_deg.abs() < 2.0,
        "P2CM-002: HoldFire turret must still recenter toward hull 0 deg, got {hf_deg}"
    );

    // 2. Idle secondary turret recenters while primary turret actively tracks an enemy.
    let shooter = w
        .spawn_unit(TeamId(0), tank_ty, Vec2Fx::from_ints(40, 40))
        .expect("shooter");
    let enemy = spawn_core(&mut w, 1, "land_factory_t1", Vec2Fx::from_ints(45, 40));
    {
        let u = w.unit_mut(shooter).expect("shooter");
        u.heading = AngleFx::ZERO;
        u.primary_target = Some(enemy);
        u.turrets[0].target = Some(enemy);
        u.turrets[1].world_angle = AngleFx::from_degrees_int(90);
        u.turrets[1].world_angle_f32_bits = 90.0_f32.to_bits();
        u.turrets[1].has_precise_angle = true;
        u.turrets[1].idle_recenter_ticks = 0;
    }
    w.step_ticks(30);
    let sec_deg = f32::from_bits(w.unit(shooter).expect("shooter").turrets[1].world_angle_f32_bits);
    assert!(
        sec_deg.abs() < 2.0,
        "P2CM-002: idle secondary turret must recenter even while primary engages, got {sec_deg}"
    );
}

#[test]
fn p2cm002_idle_sweep_runs_before_idle_spin() {
    let mut w = flat_core_world(9003, TerrainKind::IndustrialFloor, FogMode::None);
    let tank_ty = w.registry().unit_by_code_name("tank").expect("tank").id;
    let mut prof = w.unit_profile(tank_ty).clone();
    prof.turrets[0].idle_sweep = Some(IdleSweepSpec::new(30.0, 5.0, 1.0, 0));
    w.set_unit_profile(tank_ty, prof);
    let unit = w
        .spawn_unit(TeamId(0), tank_ty, Vec2Fx::from_ints(20, 20))
        .expect("tank");
    w.unit_mut(unit).expect("tank").turrets[0].idle_recenter_ticks = 0;
    w.step_ticks(40);
    let deg = f32::from_bits(w.unit(unit).expect("tank").turrets[0].world_angle_f32_bits);
    assert!(
        deg.abs() > 1.0 && deg.abs() <= 35.0,
        "P2CM-002: idle sweep must oscillate within authored sweep arc, got {deg}"
    );
}

#[test]
fn p2cm006_modular_socket_direct_hit_applies_armor_cleanly() {
    let mut w = flat_core_world(9006, TerrainKind::IndustrialFloor, FogMode::None);
    let spider = spawn_core(&mut w, 0, "modular_spider", Vec2Fx::from_ints(20, 20));
    let _ = w.step(&[SimCommand::ModularSlotAction {
        team: TeamId(0),
        spider,
        slot_index: 0,
        action: ModularSlotAction::Install(ModularSlotKind::SmallGun),
    }]);
    w.step_ticks(1_200);
    assert_eq!(
        w.unit(spider).expect("spider").modular_slots[0].kind,
        ModularSlotKind::SmallGun
    );
    let slot_hp0 = w.unit(spider).expect("spider").module_health(0);
    w.unit_mut(spider).expect("spider").stance = Stance::HoldFire;
    let attacker = spawn_core(&mut w, 1, "heavy_tank", Vec2Fx::from_ints(24, 20));
    let _ = w.step(&[SimCommand::Player {
        player: PlayerId(1),
        command: PlayerCommand::AttackTarget {
            units: vec![attacker],
            target: spider,
            queued: false,
        },
    }]);
    w.step_ticks(120);
    let u = w.unit(spider).expect("spider");
    assert!(
        u.hp < u.max_hp || u.shield < u.max_shield || u.module_health(0) < slot_hp0,
        "P2CM-006: direct attacks on modular spider must cleanly apply damage"
    );
}

#[test]
fn p2cm010_fixed_firing_syncs_turret_angle_during_quiet_ticks_and_non_shooting_turret_never_fires()
{
    let mut w = flat_core_world(9010, TerrainKind::IndustrialFloor, FogMode::None);
    let tank_ty = w.registry().unit_by_code_name("tank").expect("tank").id;
    let mut prof = w.unit_profile(tank_ty).clone();
    prof.is_fixed_firing = true;
    w.set_unit_profile(tank_ty, prof);
    let u_id = w
        .spawn_unit(TeamId(0), tank_ty, Vec2Fx::from_ints(20, 20))
        .expect("tank");
    {
        let u = w.unit_mut(u_id).expect("tank");
        u.heading = AngleFx::from_degrees_int(90);
        u.turrets[0].world_angle = AngleFx::ZERO;
        u.turrets[0].world_angle_f32_bits = 0.0_f32.to_bits();
        u.target_scan_ticks = 25; // quiet tick window
    }
    w.step_ticks(1);
    let synced_deg = f32::from_bits(w.unit(u_id).expect("tank").turrets[0].world_angle_f32_bits);
    assert!(
        (synced_deg - 90.0).abs() < 1.0,
        "P2CM-010: is_fixed_firing mount must stay hull-synced during quiet ticks, got {synced_deg}"
    );

    // Non-shooting single turret (`can_shoot = false`) must never acquire or fire.
    let mut w2 = flat_core_world(9011, TerrainKind::IndustrialFloor, FogMode::None);
    let mut ns_prof = w2.unit_profile(tank_ty).clone();
    ns_prof.turrets[0].can_shoot = false;
    w2.set_unit_profile(tank_ty, ns_prof);
    let pacifist = w2
        .spawn_unit(TeamId(0), tank_ty, Vec2Fx::from_ints(20, 20))
        .expect("pacifist");
    let _enemy = spawn_core(&mut w2, 1, "tank", Vec2Fx::from_ints(24, 20));
    for _ in 0..40 {
        let ev = w2.step(&[]);
        assert!(
            ev.shots.iter().all(|s| s.shooter != pacifist),
            "P2CM-010: !can_shoot single turret must never fire"
        );
    }
}

#[test]
fn p2cm012_multi_waypoint_move_starting_near_final_waypoint_completes_first_leg() {
    let mut w = flat_core_world(9012, TerrainKind::IndustrialFloor, FogMode::None);
    let tank = spawn_core(&mut w, 0, "tank", Vec2Fx::from_ints(20, 20));
    // First waypoint is far East (32, 20); final queued waypoint returns to spawn (20, 20).
    let _ = w.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(1),
                units: vec![tank],
                destination: Vec2Fx::from_ints(32, 20),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(2),
                units: vec![tank],
                destination: Vec2Fx::from_ints(20, 20),
                policy: RoutePolicy::Direct,
                queued: true,
            },
        },
    ]);
    let mut max_x = Fixed::from_int(20);
    for _ in 0..200 {
        let _ = w.step(&[]);
        let x = w.unit(tank).expect("tank").pos.x;
        if x > max_x {
            max_x = x;
        }
    }
    assert!(
        max_x > Fixed::from_int(26),
        "P2CM-012: multi-waypoint Move must travel to first leg (32,20) instead of cancelling at spawn (max_x={max_x:?})"
    );
}

#[test]
fn p2cm014_allied_units_do_not_stamp_team_danger_map() {
    let map = MapData::flat_industrial(48, 48);
    let mut cfg = MatchConfig::default_skirmish(9014, "p2cm014_allies");
    cfg.set_fog_mode(FogMode::None);
    let mut w = SimWorld::with_world(map, core_registry(), 9014, 3, cfg);
    // Team 0 and Team 1 share a team via `are_teams_hostile` (same TeamId) vs distinct hostile TeamId(1).
    let _ally_tank = spawn_core(&mut w, 0, "tank", Vec2Fx::from_ints(12, 12));
    let _hostile_tank = spawn_core(&mut w, 1, "tank", Vec2Fx::from_ints(36, 36));
    w.step_ticks(35); // trigger danger-map update tick

    let ally_start = TilePos::new(10, 12);
    let ally_goal = TilePos::new(14, 12);
    let hostile_start = TilePos::new(34, 36);
    let hostile_goal = TilePos::new(38, 36);
    assert!(
        !w.pathing_mut().has_threat_on_direct_path(
            MoveDomain::Land,
            TeamId(0),
            ally_start,
            ally_goal
        ),
        "P2CM-014: own/allied units must never stamp threat into team 0 danger map"
    );
    assert!(
        w.pathing_mut().has_threat_on_direct_path(
            MoveDomain::Land,
            TeamId(0),
            hostile_start,
            hostile_goal
        ),
        "P2CM-014: hostile units must stamp threat into team 0 danger map"
    );
}

#[test]
fn p2cm016_submerged_nautilus_uses_naval_domain_and_land_form_targets_height_2() {
    // 1. Land-form Nautilus converges toward targetHeight = 2.0 px (stored in `submerge_depth`), not 0.1 px.
    let mut w_land = flat_core_world(9016, TerrainKind::IndustrialFloor, FogMode::None);
    let naut_land = spawn_core(&mut w_land, 0, "nautilus", Vec2Fx::from_ints(20, 20));
    w_land.step_ticks(120);
    let land_height_px = w_land.unit(naut_land).expect("nautilus").submerge_depth;
    assert_eq!(
        land_height_px,
        Fixed::TWO,
        "P2CM-016: land-form Nautilus must target height 2.0 px, got {land_height_px:?}"
    );

    // 2. Submerged Nautilus on water cannot walk onto dry land while submerged.
    let mut map = MapData::new(48, 48, TerrainKind::DeepWater);
    for y in 0..48_i32 {
        for x in 24..48_i32 {
            let _ = map.set_tile(TilePos::new(x, y), TerrainKind::IndustrialFloor);
        }
    }
    let mut w_sea = SimWorld::with_world(
        map,
        core_registry(),
        9017,
        2,
        skirmish_cfg(9017, "p2cm016_sea", FogMode::None),
    );
    let naut_sea = spawn_core(&mut w_sea, 0, "nautilus", Vec2Fx::from_ints(18, 24));
    let _ = w_sea.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::SetSubmerged {
            units: vec![naut_sea],
            submerged: true,
        },
    }]);
    w_sea.step_ticks(260);
    assert!(
        w_sea.unit(naut_sea).expect("nautilus").is_submerged,
        "nautilus must submerge in DeepWater"
    );
    let _ = w_sea.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Move {
            order_id: OrderId(1),
            units: vec![naut_sea],
            destination: Vec2Fx::from_ints(36, 24),
            policy: RoutePolicy::Direct,
            queued: false,
        },
    }]);
    w_sea.step_ticks(180);
    let final_pos = w_sea.unit(naut_sea).expect("nautilus").pos;
    assert!(
        final_pos.x < Fixed::from_int(25),
        "P2CM-016: submerged Nautilus must stay in water (Naval domain) instead of walking onto land (x={:?})",
        final_pos.x
    );
}

#[test]
fn p2cm020_022_023_046_pathing_cache_regions_extra_cost_and_hover_over_cliff() {
    let mut map = MapData::flat_industrial(24, 24);
    // P2CM-023: extra_move_cost < 0 (`block-land`/`large-rock`) blocks non-Air in `terrain_passable_at`.
    let rock = TilePos::new(5, 5);
    let rock_idx = map.tile_index(rock).expect("rock idx");
    map.extra_move_cost[rock_idx] = -1;
    assert!(
        !terrain_passable_at(&map, rock, MoveDomain::Land, false),
        "P2CM-023: extra_move_cost < 0 must block Land in terrain_passable_at"
    );
    assert!(
        !terrain_passable_at(&map, rock, MoveDomain::Hover, false),
        "P2CM-023: extra_move_cost < 0 must block Hover in terrain_passable_at"
    );
    assert!(
        terrain_passable_at(&map, rock, MoveDomain::Air, false),
        "P2CM-023: extra_move_cost < 0 must still allow Air"
    );

    // P2CM-046: (MoveDomain::Hover, true) traverses MegastructureCliff (elevation == 4).
    let cliff = TilePos::new(10, 10);
    assert!(map.set_tile(cliff, TerrainKind::MegastructureCliff));
    let mut engine = PathingEngine::new(&map);
    assert!(!engine.is_tile_passable_ext(cliff, MoveDomain::Hover, false));
    assert!(
        engine.is_tile_passable_ext(cliff, MoveDomain::Hover, true),
        "P2CM-046: Hover with over_cliff=true must traverse MegastructureCliff"
    );

    // P2CM-020: invalidate_danger_cache drops danger entries while keeping Direct entries.
    let threats = [ThreatSource {
        pos: TilePos::new(12, 12),
        radius_tiles: 4,
        ground_dps: 120,
        air_dps: 120,
        naval_dps: 120,
    }];
    engine.update_danger_map(TeamId(0), &threats, &[]);
    let _ = engine.sample_velocity(
        MoveDomain::Land,
        TeamId(0),
        Vec2Fx::from_ints(2, 2),
        TilePos::new(20, 20),
        RoutePolicy::Direct,
    );
    let _ = engine.sample_velocity(
        MoveDomain::Land,
        TeamId(0),
        Vec2Fx::from_ints(2, 2),
        TilePos::new(20, 20),
        RoutePolicy::SafeFlank,
    );
    assert_eq!(engine.cache_len(), 2);
    engine.invalidate_danger_cache();
    assert_eq!(
        engine.cache_len(),
        1,
        "P2CM-020: invalidate_danger_cache must drop SafeFlank and keep Direct"
    );

    // P2CM-022: Dynamic building wall across a single landmass must NOT split static regions.
    let mut wall_map = MapData::flat_industrial(24, 24);
    let _ = wall_map.set_tile(TilePos::new(0, 0), TerrainKind::DeepWater); // ensure non-uniform static mask
    let mut wall_engine = PathingEngine::new(&wall_map);
    let wall_fp = [StructureFootprint {
        min: TilePos::new(12, 0),
        max: TilePos::new(12, 23),
    }];
    wall_engine.set_building_obstacles(&wall_fp);
    let score = wall_engine.score_candidate_routes(
        MoveDomain::Land,
        TeamId(0),
        TilePos::new(6, 12),
        TilePos::new(18, 12),
    );
    // Route is dynamically blocked by the wall, so direct reachability is false, while
    // static connectivity still keeps the landmass unsplit.
    assert!(
        !score
            .iter()
            .find(|c| c.policy == RoutePolicy::Direct)
            .is_some_and(|c| c.reachable)
    );
}

#[test]
fn p2cm032_cb050_v10_nuke_descent_reveals_fog_before_impact() {
    let mut w = flat_core_world(9032, TerrainKind::IndustrialFloor, FogMode::Los);
    let silo = spawn_core(&mut w, 0, "nuke_launcher", Vec2Fx::from_ints(12, 40));
    let _defender = spawn_core(&mut w, 1, "land_factory_t1", Vec2Fx::from_ints(42, 40));
    w.unit_mut(silo).expect("silo").stored_nukes = 1;
    let target = Vec2Fx::from_ints(42, 40);
    let target_tile = TilePos::new(42, 40);

    // Before launch, target tile is unexplored / unrevealed to team 0.
    assert!(!w.fog().is_tile_visible(TeamId(0), target_tile));

    let _ = w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::LaunchNuke { silo, target },
    }]);

    let mut revealed_before_impact = false;
    let mut detonated = false;
    for _ in 0..1_200 {
        let ev = w.step(&[]);
        if !ev.nuke_detonations.is_empty() {
            detonated = true;
            break;
        }
        if w.fog().is_tile_visible(TeamId(0), target_tile) {
            // Confirm a live descending warhead is still in flight above ground zero.
            assert!(
                w.projectiles()
                    .dense_slice()
                    .iter()
                    .any(|p| p.kind == rw_types::ProjectileKind::Nuke
                        && p.apex_reached
                        && p.altitude > Fixed::ZERO),
                "P2CM-032/CB-050: fog reveal must occur while descending warhead is still airborne"
            );
            revealed_before_impact = true;
            break;
        }
    }
    assert!(
        revealed_before_impact && !detonated,
        "P2CM-032/CB-050/V10: descending nuclear warhead must reveal target fog before impact"
    );
}

#[test]
fn p2cm043_attack_target_chains_onto_adjacent_enemy_when_scan_clock_ready() {
    let mut w = flat_core_world(9043, TerrainKind::IndustrialFloor, FogMode::None);
    let tank = spawn_core(&mut w, 0, "tank", Vec2Fx::from_ints(20, 20));
    let enemy_a = spawn_core(&mut w, 1, "tank", Vec2Fx::from_ints(24, 20));
    let enemy_b = spawn_core(&mut w, 1, "tank", Vec2Fx::from_ints(24, 22));
    {
        let u = w.unit_mut(tank).expect("tank");
        u.stance = Stance::HoldPosition;
        u.order = UnitOrder::AttackTarget { target: enemy_a };
        u.target_scan_ticks = 0; // scan clock ready (`S == 0`)
    }
    let _ = w.step(&[SimCommand::SandboxDestroyUnit { unit: enemy_a }]);
    assert!(
        matches!(
            w.unit(tank).expect("tank").order,
            UnitOrder::AttackTarget { target } if target == enemy_b
        ),
        "P2CM-043: HoldPosition AttackTarget with S==0 must chain onto in-range enemy_b when enemy_a dies, got {:?}",
        w.unit(tank).expect("tank").order
    );
}

#[test]
fn p2cm045_amphibious_jet_land_dive_does_not_auto_surface_at_cruise_altitude() {
    let mut w = flat_core_world(9045, TerrainKind::IndustrialFloor, FogMode::None);
    let jet = spawn_core(&mut w, 0, "amphibious_jet", Vec2Fx::from_ints(20, 20));
    // Simulate an amphibious_jet that started diving while flying at +20 px over land.
    {
        let u = w.unit_mut(jet).expect("jet");
        u.submerge_target = true;
        u.submerge_depth = Fixed::from_int(20);
        u.altitude = Fixed::ONE;
    }
    w.step_ticks(3);
    let u = w.unit(jet).expect("jet");
    assert!(
        u.submerge_target && u.altitude > Fixed::ZERO,
        "P2CM-045: amphibious_jet diving over land must keep descending until z < -1 px (submerge_target={}, alt={:?})",
        u.submerge_target,
        u.altitude
    );
}

#[test]
fn p2cm005_default_registry_zero_radius_splash_is_guarded() {
    // Sanity check that zero-radius synthetic weapons never deal NaN-promoted splash damage.
    let map = MapData::flat_industrial(32, 32);
    let mut cfg = MatchConfig::default_skirmish(9005, "p2cm005");
    cfg.set_fog_mode(FogMode::None);
    let mut w = SimWorld::with_world(map, Arc::new(default_cyberpunk_registry()), 9005, 2, cfg);
    let shooter = w
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(10, 10))
        .expect("shooter");
    let target = w
        .spawn_unit(TeamId(1), unit_ids::TANK, Vec2Fx::from_ints(14, 10))
        .expect("target");
    let bystander = w
        .spawn_unit(TeamId(1), unit_ids::TANK, Vec2Fx::from_ints(14, 12))
        .expect("bystander");
    let by_hp0 = w.unit(bystander).expect("bystander").hp;
    let _ = w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::AttackTarget {
            units: vec![shooter],
            target,
            queued: false,
        },
    }]);
    w.step_ticks(60);
    assert_eq!(
        w.unit(bystander).expect("bystander").hp,
        by_hp0,
        "P2CM-005: zero-radius weapon must never splash bystander"
    );
}

#[test]
fn p3cm001_non_shooting_turrets_excluded_from_danger_aggro_range_and_threat() {
    // 1. DangerMap DPS on `experimental_tank` (4 non-shooting base pivots + 4 real cannons)
    // and `mammoth_tank` (1 pivot + 1 cannon) must match strictly the shooting barrels.
    for code in ["experimental_tank", "mammoth_tank"] {
        let mut w_stock = flat_core_world(9301, TerrainKind::IndustrialFloor, FogMode::None);
        let _u_stock = spawn_core(&mut w_stock, 1, code, Vec2Fx::from_ints(30, 30));
        w_stock.step_ticks(20);
        let stock_threat =
            w_stock
                .pathing()
                .danger_threat_at(TeamId(0), TilePos::new(30, 30), MoveDomain::Land);
        assert!(stock_threat > 0, "P3CM-001: {code} must stamp land threat");

        let mut w_stripped = flat_core_world(9301, TerrainKind::IndustrialFloor, FogMode::None);
        let ty = w_stripped
            .registry()
            .unit_by_code_name(code)
            .expect(code)
            .id;
        let mut prof = w_stripped.unit_profile(ty).clone();
        let before_len = prof.turrets.len();
        prof.turrets.retain(|t| t.can_shoot);
        assert!(
            prof.turrets.len() < before_len,
            "{code} must have at least one can_shoot=false pivot turret"
        );
        for t in &mut prof.turrets {
            t.parent_turret = None;
        }
        w_stripped.set_unit_profile(ty, prof);
        let _u_stripped = spawn_core(&mut w_stripped, 1, code, Vec2Fx::from_ints(30, 30));
        w_stripped.step_ticks(20);
        let stripped_threat = w_stripped.pathing().danger_threat_at(
            TeamId(0),
            TilePos::new(30, 30),
            MoveDomain::Land,
        );
        assert_eq!(
            stock_threat, stripped_threat,
            "P3CM-001: {code} non-shooting pivots must not inflate DangerMap DPS (stock={stock_threat}, shooting_only={stripped_threat})"
        );
    }

    // 2. An unarmed unit carrying only a `can_shoot = false` pivot turret must report 0 range,
    // 0 DangerMap threat, refuse aggro chase, and NOT receive Pass 1 armed-threat priority.
    let mut w = flat_core_world(9302, TerrainKind::IndustrialFloor, FogMode::None);
    let hover_ty = w
        .registry()
        .unit_by_code_name("hovertank")
        .expect("hovertank")
        .id;
    let mut pivot_only = w.unit_profile(hover_ty).clone();
    for t in &mut pivot_only.turrets {
        t.can_shoot = false;
    }
    w.set_unit_profile(hover_ty, pivot_only);

    let unarmed = w
        .spawn_unit(TeamId(1), hover_ty, Vec2Fx::from_ints(24, 20))
        .expect("unarmed");
    w.unit_mut(unarmed).expect("unarmed").stance = Stance::HoldPosition;
    assert_eq!(
        w.order_stance_scan_radius_px(unarmed),
        0.0_f32,
        "P3CM-001: !can_shoot-only unit must report 0 HoldPosition scan radius"
    );
    w.step_ticks(20);
    assert_eq!(
        w.pathing()
            .danger_threat_at(TeamId(0), TilePos::new(24, 20), MoveDomain::Land),
        0,
        "P3CM-001: !can_shoot-only unit must stamp 0 DangerMap threat"
    );

    // Pass 1 threat priority: Team 0 tank at (20, 20) sees closer !can_shoot hovertank at (23, 20)
    // and slightly farther armed tank at (25, 20); must prioritize the armed tank.
    let mut w_prio = flat_core_world(9303, TerrainKind::IndustrialFloor, FogMode::None);
    let mut pivot_only2 = w_prio.unit_profile(hover_ty).clone();
    for t in &mut pivot_only2.turrets {
        t.can_shoot = false;
    }
    w_prio.set_unit_profile(hover_ty, pivot_only2);
    let shooter = spawn_core(&mut w_prio, 0, "tank", Vec2Fx::from_ints(20, 20));
    let _closer_unarmed = w_prio
        .spawn_unit(TeamId(1), hover_ty, Vec2Fx::from_ints(23, 20))
        .expect("closer unarmed");
    let farther_armed = spawn_core(&mut w_prio, 1, "tank", Vec2Fx::from_ints(25, 20));
    w_prio.unit_mut(farther_armed).expect("armed").stance = Stance::HoldFire;
    w_prio.step_ticks(25);
    assert_eq!(
        w_prio.unit(shooter).expect("shooter").primary_target,
        Some(farther_armed),
        "P3CM-001: Pass 1 threat priority must ignore closer !can_shoot unit and target armed enemy"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers both InstantHit and Beam lethal MatchHeight splashes across airborne and submerged layers"
)]
fn p3cm002_instant_hit_and_beam_lethal_match_height_splash_preserves_target_altitude() {
    for kind in [ProjectileKind::InstantHit, ProjectileKind::Beam] {
        let mut reg = (*core_registry()).clone();
        let laser_idx = reg
            .weapons
            .iter()
            .position(|w| w.code_name.ends_with("laser_tank_laser"))
            .expect("laser_tank_laser");
        let laser_wid = reg.weapons[laser_idx].id;
        reg.weapons[laser_idx].kind = kind;
        reg.weapons[laser_idx].damage = 500;
        reg.weapons[laser_idx].splash_radius = Fixed::from_int(3);
        reg.weapons[laser_idx].can_target_domains = vec![
            MoveDomain::Land,
            MoveDomain::Hover,
            MoveDomain::Naval,
            MoveDomain::Air,
        ];
        let reg = Arc::new(reg);

        // A. Lethal air hit (`z = 35 px`) must splash neighboring airborne peer and spare ground tank underneath.
        let mut w_air = SimWorld::with_world(
            MapData::new(48, 48, TerrainKind::IndustrialFloor),
            Arc::clone(&reg),
            9304,
            2,
            skirmish_cfg(9304, "p3cm002_air", FogMode::None),
        );
        let mut wp = w_air.weapon_profile_for(laser_wid);
        wp.splash_damage = Some(100);
        wp.area_domain = AreaDamageDomain::MatchHeight;
        wp.splash_hits_all_domains = false;
        wp.continuous_ramping_beam = false;
        wp.hits_submerged = true;
        wp.effective_range = Fixed::from_int(12);
        wp.energy_per_shot = Fixed::ZERO;
        wp.energy_per_shot_f32_bits = None;
        w_air.set_weapon_profile(laser_wid, wp);

        let shooter = spawn_core(&mut w_air, 0, "laser_tank", Vec2Fx::from_ints(20, 20));
        let lt_ty = w_air.unit(shooter).expect("shooter").unit_type;
        let mut lt_prof = w_air.unit_profile(lt_ty).clone();
        for t in &mut lt_prof.turrets {
            t.warmup_ticks = 0;
        }
        w_air.set_unit_profile(lt_ty, lt_prof);
        let air_victim = spawn_core(&mut w_air, 1, "spy_drone", Vec2Fx::from_ints(24, 20));
        let air_neighbor = spawn_core(&mut w_air, 1, "spy_drone", Vec2Fx::from_ints(25, 20));
        let ground_bystander = spawn_core(&mut w_air, 1, "tank", Vec2Fx::from_ints(24, 20));
        w_air.unit_mut(air_victim).expect("air_victim").hp = 20;
        w_air
            .unit_mut(air_victim)
            .expect("air_victim")
            .set_live_height_px(35.0);
        w_air
            .unit_mut(air_neighbor)
            .expect("air_neighbor")
            .set_live_height_px(35.0);
        w_air
            .unit_mut(ground_bystander)
            .expect("ground_bystander")
            .stance = Stance::HoldFire;
        let air_neighbor_hp0 = w_air.unit(air_neighbor).expect("air_neighbor").hp;
        let ground_hp0 = w_air.unit(ground_bystander).expect("ground_bystander").hp;
        let _ = w_air.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::AttackTarget {
                units: vec![shooter],
                target: air_victim,
                queued: false,
            },
        }]);
        for _ in 0..80 {
            let ev = w_air.step(&[]);
            if ev.shots.iter().any(|s| s.shooter == shooter) {
                break;
            }
        }
        assert!(
            w_air.unit(air_victim).is_none(),
            "P3CM-002 ({kind:?}): lethal direct hit must kill air_victim"
        );
        assert!(
            w_air.unit(air_neighbor).expect("air_neighbor").hp < air_neighbor_hp0,
            "P3CM-002 ({kind:?}): lethal air MatchHeight splash must damage neighboring airborne unit"
        );
        assert_eq!(
            w_air.unit(ground_bystander).expect("ground_bystander").hp,
            ground_hp0,
            "P3CM-002 ({kind:?}): lethal air MatchHeight splash must spare ground unit underneath"
        );

        // B. Lethal submerged hit (`z = -8 px`) must preserve negative depth and splash neighboring submerged sub.
        let mut w_sub = SimWorld::with_world(
            MapData::new(48, 48, TerrainKind::DeepWater),
            Arc::clone(&reg),
            9305,
            2,
            skirmish_cfg(9305, "p3cm002_sub", FogMode::None),
        );
        w_sub.set_weapon_profile(laser_wid, wp);
        let sub_shooter = spawn_core(&mut w_sub, 0, "hovertank", Vec2Fx::from_ints(20, 20));
        let hover_ty = w_sub.unit(sub_shooter).expect("sub_shooter").unit_type;
        let mut hprof = w_sub.unit_profile(hover_ty).clone();
        hprof.turrets[0].weapon_id = laser_wid;
        hprof.turrets[0].warmup_ticks = 0;
        w_sub.set_unit_profile(hover_ty, hprof);
        w_sub.unit_mut(sub_shooter).expect("sub_shooter").turrets[0].weapon_id = laser_wid;

        let sub_victim = spawn_core(&mut w_sub, 1, "heavy_sub", Vec2Fx::from_ints(24, 20));
        let sub_neighbor = spawn_core(&mut w_sub, 1, "heavy_sub", Vec2Fx::from_ints(25, 20));
        for sid in [sub_victim, sub_neighbor] {
            let u = w_sub.unit_mut(sid).expect("sub");
            u.is_submerged = true;
            u.submerge_target = true;
            u.set_live_height_px(-8.0);
            u.stance = Stance::HoldFire;
        }
        w_sub.unit_mut(sub_victim).expect("sub_victim").hp = 20;
        let sub_neighbor_hp0 = w_sub.unit(sub_neighbor).expect("sub_neighbor").hp;
        let _ = w_sub.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::AttackTarget {
                units: vec![sub_shooter],
                target: sub_victim,
                queued: false,
            },
        }]);
        for _ in 0..80 {
            let ev = w_sub.step(&[]);
            if ev.shots.iter().any(|s| s.shooter == sub_shooter) {
                break;
            }
        }
        assert!(
            w_sub.unit(sub_victim).is_none(),
            "P3CM-002 ({kind:?}): lethal direct hit must kill sub_victim"
        );
        assert!(
            w_sub.unit(sub_neighbor).expect("sub_neighbor").hp < sub_neighbor_hp0,
            "P3CM-002 ({kind:?}): lethal submerged splash must preserve negative depth and splash neighboring sub"
        );
    }
}

#[test]
fn p3cm003_submerged_and_surfaced_weapon_constraints_across_aggro_and_primary_target() {
    // Configure a weapon requiring `requires_shooter_submerged = true` with `hits_submerged = false`
    // (a submerged-launched surface weapon).
    let mut w = flat_core_world(9306, TerrainKind::DeepWater, FogMode::None);
    let sub_ty = w
        .registry()
        .unit_by_code_name("heavy_sub")
        .expect("heavy_sub")
        .id;
    let wid = w.unit_profile(sub_ty).turrets[0].weapon_id;
    let mut wp = w.weapon_profile_for(wid);
    wp.requires_shooter_submerged = true;
    wp.requires_shooter_surfaced = false;
    wp.hits_submerged = false;
    wp.submerged_target_only = false;
    w.set_weapon_profile(wid, wp);

    let sub = w
        .spawn_unit(TeamId(0), sub_ty, Vec2Fx::from_ints(20, 20))
        .expect("sub");
    let enemy = spawn_core(&mut w, 1, "gunboat", Vec2Fx::from_ints(25, 20));
    w.unit_mut(enemy).expect("enemy").stance = Stance::HoldFire;

    // 1. While surfaced, shooter must drop invalid primary_target and must NOT engage on AttackMove/AttackTarget.
    {
        let u = w.unit_mut(sub).expect("sub");
        u.is_submerged = false;
        u.submerge_target = false;
        u.submerge_depth = Fixed::ZERO;
        u.primary_target = Some(enemy);
        u.target_scan_ticks = 0;
    }
    w.step_ticks(3);
    assert_eq!(
        w.unit(sub).expect("sub").primary_target,
        None,
        "P3CM-003: surfaced unit must drop primary_target when only weapon requires_shooter_submerged"
    );
    let _ = w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::AttackTarget {
            units: vec![sub],
            target: enemy,
            queued: false,
        },
    }]);
    w.step_ticks(3);
    assert!(
        !matches!(
            w.unit(sub).expect("sub").order,
            UnitOrder::AttackTarget { target } if target == enemy
        ),
        "P3CM-003: surfaced unit must reject AttackTarget when only weapon requires_shooter_submerged"
    );

    // 2. While submerged, `requires_shooter_submerged && !hits_submerged` MUST be accepted by
    // AttackTarget and AttackMove against surface targets.
    {
        let u = w.unit_mut(sub).expect("sub");
        u.is_submerged = true;
        u.submerge_target = true;
        u.submerge_depth = Fixed::from_int(-8);
        u.target_scan_ticks = 0;
    }
    let _ = w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::AttackTarget {
            units: vec![sub],
            target: enemy,
            queued: false,
        },
    }]);
    w.step_ticks(15);
    assert!(
        matches!(
            w.unit(sub).expect("sub").order,
            UnitOrder::AttackTarget { target } if target == enemy
        ),
        "P3CM-003: submerged unit with requires_shooter_submerged && !hits_submerged must retain AttackTarget on surface enemy"
    );

    // 3. Conversely, a `requires_shooter_surfaced && hits_submerged` weapon must be rejected while submerged.
    wp.requires_shooter_submerged = false;
    wp.requires_shooter_surfaced = true;
    wp.hits_submerged = true;
    w.set_weapon_profile(wid, wp);
    w.unit_mut(sub).expect("sub").primary_target = Some(enemy);
    w.unit_mut(sub).expect("sub").target_scan_ticks = 0;
    w.step_ticks(3);
    assert_eq!(
        w.unit(sub).expect("sub").primary_target,
        None,
        "P3CM-003: submerged unit must drop primary_target when only weapon requires_shooter_surfaced"
    );
}

#[test]
fn p3cm004_spatial_grid_no_double_sep_impulse_and_no_unlandable_air_ground_collision() {
    // 1. A pushable landed dropship overlapping an unpushable landed dropship must receive the
    // exact same single-contact separation impulse as overlapping an unpushable ground unit of
    // identical radius (no double impulse from air_nodes + sep_nodes).
    let mut w_air_air = flat_core_world(9307, TerrainKind::IndustrialFloor, FogMode::None);
    let drop_a = spawn_core(&mut w_air_air, 0, "dropship", Vec2Fx::from_ints(20, 20));
    let drop_b = spawn_core(
        &mut w_air_air,
        0,
        "dropship",
        Vec2Fx::new(Fixed::from_ratio(203, 10), Fixed::from_int(20)),
    );
    let drop_radius = w_air_air.unit(drop_b).expect("drop_b").radius;
    for id in [drop_a, drop_b] {
        w_air_air
            .unit_mut(id)
            .expect("drop")
            .set_live_height_px(0.0);
    }
    w_air_air
        .unit_mut(drop_b)
        .expect("drop_b")
        .under_construction = true;
    // Contact separation buffers `pending_sep_disp` on tick 1 and applies it to `pos` on tick 2.
    w_air_air.step_ticks(1);
    let disp_air_air = w_air_air.unit(drop_a).expect("drop_a").pending_sep_disp.x;

    let mut w_air_ground = flat_core_world(9307, TerrainKind::IndustrialFloor, FogMode::None);
    let drop_ref = spawn_core(&mut w_air_ground, 0, "dropship", Vec2Fx::from_ints(20, 20));
    let tank_ref = spawn_core(
        &mut w_air_ground,
        0,
        "tank",
        Vec2Fx::new(Fixed::from_ratio(203, 10), Fixed::from_int(20)),
    );
    w_air_ground
        .unit_mut(drop_ref)
        .expect("drop_ref")
        .set_live_height_px(0.0);
    {
        let t = w_air_ground.unit_mut(tank_ref).expect("tank_ref");
        t.radius = drop_radius;
        t.under_construction = true;
    }
    w_air_ground.step_ticks(1);
    let disp_air_ground = w_air_ground
        .unit(drop_ref)
        .expect("drop_ref")
        .pending_sep_disp
        .x;

    assert!(
        disp_air_air < Fixed::ZERO,
        "P3CM-004: landed dropship must separate away from overlapping unpushable dropship"
    );
    assert_eq!(
        disp_air_air, disp_air_ground,
        "P3CM-004: landed dropship vs unpushable landed dropship must apply exact single push (got {disp_air_air:?} vs ref {disp_air_ground:?})"
    );

    // 2. An under-construction non-landable aircraft (`interceptor` at altitude 0) must NOT enter
    // `sep_nodes` or collide with ground tanks.
    let mut w_int = flat_core_world(9308, TerrainKind::IndustrialFloor, FogMode::None);
    let tank = spawn_core(&mut w_int, 0, "tank", Vec2Fx::from_ints(20, 20));
    let interceptor = spawn_core(
        &mut w_int,
        0,
        "interceptor",
        Vec2Fx::new(Fixed::from_ratio(203, 10), Fixed::from_int(20)),
    );
    {
        let u = w_int.unit_mut(interceptor).expect("interceptor");
        u.set_live_height_px(0.0);
        u.under_construction = true;
    }
    w_int.step_ticks(2);
    assert_eq!(
        w_int.unit(tank).expect("tank").pos,
        Vec2Fx::from_ints(20, 20),
        "P3CM-004: under-construction non-landable interceptor at altitude 0 must not push ground tanks"
    );
}

#[test]
fn p3cm005_assign_mount_targets_submerged_weapon_and_pass2_elevation_melee() {
    // 1. Submerged multi-targeting `nautilus` must resolve `submerged_weapon_id` in
    // `assign_mount_targets_at_expiry` instead of reading surfaced `spec.weapon_id`.
    let mut w_sub = flat_core_world(9309, TerrainKind::DeepWater, FogMode::None);
    let naut_ty = w_sub
        .registry()
        .unit_by_code_name("nautilus")
        .expect("nautilus")
        .id;
    let mut nprof = w_sub.unit_profile(naut_ty).clone();
    nprof.turret_multi_targeting = true;
    w_sub.set_unit_profile(naut_ty, nprof);
    let naut = w_sub
        .spawn_unit(TeamId(0), naut_ty, Vec2Fx::from_ints(20, 20))
        .expect("nautilus");
    let enemy_sub = spawn_core(&mut w_sub, 1, "heavy_sub", Vec2Fx::from_ints(25, 20));
    {
        let u = w_sub.unit_mut(naut).expect("naut");
        u.is_submerged = true;
        u.submerge_target = true;
        u.set_live_height_px(-8.0);
    }
    {
        let e = w_sub.unit_mut(enemy_sub).expect("enemy_sub");
        e.is_submerged = true;
        e.submerge_target = true;
        e.set_live_height_px(-8.0);
        e.stance = Stance::HoldFire;
    }
    // Step 1 tick so spatial grid is populated and enemies are past spawn_tick.
    w_sub.step_ticks(1);
    w_sub.run_mount_target_assignment(naut);
    let assigned_sub = w_sub
        .unit(naut)
        .expect("naut")
        .turrets
        .iter()
        .any(|t| t.target == Some(enemy_sub));
    assert!(
        assigned_sub,
        "P3CM-005: submerged multi-targeting unit must acquire submerged enemy via submerged_weapon_id"
    );

    // 2. Elevated multi-targeting unit under `elevation_tactics = true` must acquire a Pass 2
    // secondary downhill target at `1.04 * base_range`.
    let mut map = MapData::flat_industrial(64, 64);
    for y in 0..64_i32 {
        for x in 0..64_i32 {
            let _ = map.set_elevation(TilePos::new(x, y), 0);
        }
    }
    let _ = map.set_elevation(TilePos::new(30, 30), 5);
    let mut cfg = skirmish_cfg(9310, "p3cm005_elev", FogMode::None);
    cfg.elevation_tactics = true;
    let mut w_elev = SimWorld::with_world(map, core_registry(), 9310, 2, cfg);
    let tank_ty = w_elev
        .registry()
        .unit_by_code_name("tank")
        .expect("tank")
        .id;
    let mut tprof = w_elev.unit_profile(tank_ty).clone();
    let wid = tprof.turrets[0].weapon_id;
    let base_r = w_elev.weapon_profile_for(wid).effective_range;
    tprof.turret_multi_targeting = true;
    tprof.max_attack_range_px_bits = None;
    let mut east_turret = tprof.turrets[0];
    east_turret.base_angle_offset = AngleFx::ZERO;
    east_turret.max_traverse_half = 8_192; // +/-45 deg East only
    let mut west_turret = tprof.turrets[0];
    west_turret.base_angle_offset = AngleFx::from_degrees_int(180);
    west_turret.max_traverse_half = 8_192; // +/-45 deg West only
    tprof.turrets = vec![east_turret, west_turret];
    w_elev.set_unit_profile(tank_ty, tprof);

    let shooter = w_elev
        .spawn_unit(TeamId(0), tank_ty, Vec2Fx::from_ints(30, 30))
        .expect("shooter");
    let east_enemy = spawn_core(&mut w_elev, 1, "tank", Vec2Fx::from_ints(33, 30));
    let downhill_dist = base_r.saturating_mul(Fixed::from_ratio(104, 100));
    let west_enemy = spawn_core(
        &mut w_elev,
        1,
        "tank",
        Vec2Fx::new(Fixed::from_int(30) - downhill_dist, Fixed::from_int(30)),
    );
    w_elev.unit_mut(east_enemy).expect("east").stance = Stance::HoldFire;
    w_elev.unit_mut(west_enemy).expect("west").stance = Stance::HoldFire;
    {
        let s = w_elev.unit_mut(shooter).expect("shooter");
        s.heading = AngleFx::ZERO;
        s.stance = Stance::HoldPosition;
        s.primary_target = Some(east_enemy);
    }
    w_elev.step_ticks(1);
    w_elev.run_mount_target_assignment(shooter);
    let s = w_elev.unit(shooter).expect("shooter");
    assert_eq!(
        s.turrets[0].target,
        Some(east_enemy),
        "P3CM-005: East turret must take primary east_enemy in Pass 1"
    );
    assert_eq!(
        s.turrets[1].target,
        Some(west_enemy),
        "P3CM-005: West turret Pass 2 fallback must apply +8% downhill elevation bonus and acquire west_enemy at 1.04 * base_range"
    );
}

#[test]
fn p3cm006_retarget_dead_projectile_honors_return_fire_and_stealth() {
    // Helper: fire a `command_center_cannon` missile (`auto_retarget_on_dead = true`) at `enemy_a`,
    // then destroy `enemy_a` while missile is mid-flight and return the missile's new target.
    let run_case =
        |shooter_stance: Stance, b_stealth: bool, add_detector: bool| -> Option<UnitId> {
            let mut cfg = skirmish_cfg(9311, "p3cm006", FogMode::None);
            cfg.elevation_tactics = true;
            let mut w = SimWorld::with_world(
                MapData::new(80, 80, TerrainKind::IndustrialFloor),
                core_registry(),
                9311,
                2,
                cfg,
            );
            let cc = spawn_core(&mut w, 0, "command_center", Vec2Fx::from_ints(20, 20));
            let cc_ty = w.unit(cc).expect("cc").unit_type;
            let mut cc_prof = w.unit_profile(cc_ty).clone();
            cc_prof.detects_stealth_range = Fixed::ZERO;
            w.set_unit_profile(cc_ty, cc_prof);
            let enemy_a = spawn_core(&mut w, 1, "tank", Vec2Fx::from_ints(28, 20));
            // Place enemy_b well inside the 120 px (6-tile) retarget search radius of the launched missile.
            let enemy_b = spawn_core(&mut w, 1, "tank", Vec2Fx::from_ints(23, 21));
            w.unit_mut(enemy_a).expect("a").stance = Stance::HoldFire;
            w.unit_mut(enemy_b).expect("b").stance = Stance::HoldFire;
            w.unit_mut(enemy_b).expect("b").is_stealth = b_stealth;
            if add_detector {
                let det = spawn_core(&mut w, 0, "spy_drone", Vec2Fx::from_ints(23, 21));
                let det_ty = w.unit(det).expect("det").unit_type;
                let mut dprof = w.unit_profile(det_ty).clone();
                dprof.detects_stealth_range = Fixed::from_int(12);
                w.set_unit_profile(det_ty, dprof);
                w.step_ticks(2);
            }
            w.unit_mut(cc).expect("cc").primary_target = Some(enemy_a);
            let mut fired_pid = None;
            for _ in 0..40 {
                let ev = w.step(&[]);
                if let Some(shot) = ev.shots.iter().find(|s| s.shooter == cc) {
                    fired_pid = shot.projectile;
                    break;
                }
            }
            let pid = fired_pid.expect("command_center must fire homing missile");
            w.unit_mut(cc).expect("cc").stance = shooter_stance;
            let _ = w.step(&[SimCommand::SandboxDestroyUnit { unit: enemy_a }]);
            w.step_ticks(2);
            let target = w.projectiles().get(pid).and_then(|p| p.target_unit);
            target.filter(|&id| id == enemy_b)
        };

    assert_eq!(
        run_case(Stance::ReturnFire, false, false),
        None,
        "P3CM-006: Stance::ReturnFire must block dead-target projectile retargeting"
    );
    assert_eq!(
        run_case(Stance::HoldPosition, true, false),
        None,
        "P3CM-006: undetected is_stealth enemy must never be chosen by retarget_dead_projectile"
    );
    assert!(
        run_case(Stance::HoldPosition, true, true).is_some(),
        "P3CM-006: stealth-detected is_stealth enemy must be eligible for retarget_dead_projectile"
    );
}

#[test]
fn p3cm007_resolve_firing_approach_cache_invalidates_on_dynamic_wall() {
    let mut map = MapData::flat_industrial(48, 48);
    // Vertical river at x = 25 with a single 1-tile bridge at (25, 20).
    for y in 0..48_i32 {
        if y != 20 {
            let _ = map.set_tile(TilePos::new(25, y), TerrainKind::DeepWater);
        }
    }
    let mut w = SimWorld::with_world(
        map,
        core_registry(),
        9312,
        2,
        skirmish_cfg(9312, "p3cm007", FogMode::None),
    );
    let attacker = spawn_core(&mut w, 0, "tank", Vec2Fx::from_ints(14, 20));
    let fac_ty = w
        .registry()
        .unit_by_code_name("land_factory_t1")
        .expect("factory")
        .id;
    let far_pos = w.structure_position(fac_ty, TilePos::new(29, 20));
    let far_factory = spawn_core(&mut w, 1, "land_factory_t1", far_pos);
    let _ = w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::AttackMove {
            order_id: OrderId(1),
            units: vec![attacker],
            destination: Vec2Fx::from_ints(36, 20),
            policy: RoutePolicy::Direct,
            queued: false,
        },
    }]);
    // Step a few ticks so `attacker` caches a firing standoff tile on the far side of the bridge.
    w.step_ticks(6);
    assert!(
        w.unit(attacker).expect("attacker").pos.x < Fixed::from_int(23),
        "attacker should still be on the West side of the river before sealing the bridge"
    );

    // Seal the 1-tile bridge with a structure (leaving the cached standoff tile passable!) and
    // spawn a reachable enemy on the attacker's own side of the river.
    let wall_ty = w
        .registry()
        .unit_by_code_name("turret_t1")
        .expect("turret_t1")
        .id;
    let bridge_blocker = w
        .spawn_unit(
            TeamId(0),
            wall_ty,
            w.structure_position(wall_ty, TilePos::new(25, 20)),
        )
        .expect("blocker");
    w.unit_mut(bridge_blocker).expect("blocker").stance = Stance::HoldFire;

    let near_enemy = spawn_core(&mut w, 1, "tank", Vec2Fx::from_ints(14, 29));
    w.unit_mut(near_enemy).expect("near_enemy").stance = Stance::HoldFire;
    let near_hp0 = w.unit(near_enemy).expect("near_enemy").hp;

    w.step_ticks(140);
    let far_hp = w.unit(far_factory).expect("far_factory").hp;
    let far_max = w.unit(far_factory).expect("far_factory").max_hp;
    assert_eq!(
        far_hp, far_max,
        "far factory across sealed bridge is unreachable"
    );
    let near_hp = w.unit(near_enemy).map_or(0, |u| u.hp);
    assert!(
        near_hp < near_hp0,
        "P3CM-007: sealing bridge must invalidate cached standoff tile so AttackMove engages reachable near_enemy (hp={near_hp}/{near_hp0})"
    );
}

#[test]
fn p3cm008_default_warmup_decay_cease_fire_and_laser_defense_cleanup() {
    // 1. Default weapon warmup (`spec.warmup_ticks == 0`, `w_prof.default_warmup_ticks == 20`)
    // must decay after target loss instead of freezing forever.
    let mut w1 = flat_core_world(9313, TerrainKind::IndustrialFloor, FogMode::None);
    let tank_ty = w1.registry().unit_by_code_name("tank").expect("tank").id;
    let mut prof = w1.unit_profile(tank_ty).clone();
    let wid = prof.turrets[0].weapon_id;
    prof.turrets[0].warmup_ticks = 0;
    prof.turrets[0].warmup_calldown_rate_bits = None;
    prof.turrets[0].warmup_calldown_pct = 100;
    w1.set_unit_profile(tank_ty, prof);
    let mut wp = w1.weapon_profile_for(wid);
    wp.default_warmup_ticks = 20;
    w1.set_weapon_profile(wid, wp);
    let shooter = w1
        .spawn_unit(TeamId(0), tank_ty, Vec2Fx::from_ints(20, 20))
        .expect("shooter");
    let target = spawn_core(&mut w1, 1, "land_factory_t1", Vec2Fx::from_ints(24, 20));
    {
        let s = w1.unit_mut(shooter).expect("shooter");
        s.primary_target = Some(target);
        s.target_scan_ticks = 0;
        s.target_assign_ticks = 0;
    }
    w1.step_ticks(12);
    assert!(
        w1.unit(shooter).expect("shooter").turrets[0].warmup_progress > 0,
        "shooter should accumulate default weapon warmup"
    );
    let _ = w1.step(&[SimCommand::SandboxDestroyUnit { unit: target }]);
    w1.step_ticks(20);
    let t0 = &w1.unit(shooter).expect("shooter").turrets[0];
    assert_eq!(
        (t0.warmup_progress, t0.warmup_f32_bits),
        (0, 0),
        "P3CM-008: default weapon warmup must cool down to 0 after target loss"
    );

    // 2. Cease-fire (`HoldFire`) clears both `warmup_progress` and `warmup_f32_bits`.
    let mut w2 = flat_core_world(9314, TerrainKind::DeepWater, FogMode::None);
    let ship = spawn_core(&mut w2, 0, "heavy_missile_ship", Vec2Fx::from_ints(20, 20));
    {
        let t = &mut w2.unit_mut(ship).expect("ship").turrets[0];
        t.warmup_progress = 5;
        t.warmup_f32_bits = 5.0_f32.to_bits();
    }
    w2.unit_mut(ship).expect("ship").stance = Stance::HoldFire;
    w2.step_ticks(15);
    let st = &w2.unit(ship).expect("ship").turrets[0];
    assert_eq!(
        (st.warmup_progress, st.warmup_f32_bits),
        (0, 0),
        "P3CM-008: HoldFire must keep warmup_f32_bits synced to 0 when warmup_progress reaches 0"
    );

    // 3. Undeployed deployed-only laser unit (`support_hovertank`) and modular spider without
    // laser modules must cleanly count down `laser_active_ticks` and `laser_cooldown` to 0.
    let mut w3 = flat_core_world(9315, TerrainKind::IndustrialFloor, FogMode::None);
    let hover = spawn_core(&mut w3, 0, "support_hovertank", Vec2Fx::from_ints(20, 20));
    let spider = spawn_core(&mut w3, 0, "modular_spider", Vec2Fx::from_ints(30, 20));
    for id in [hover, spider] {
        let u = w3.unit_mut(id).expect("unit");
        u.is_deployed = false;
        u.modular_has_laser = false;
        u.laser_active_ticks = 3;
        u.laser_cooldown = 4;
    }
    w3.step_ticks(6);
    for (name, id) in [("support_hovertank", hover), ("modular_spider", spider)] {
        let u = w3.unit(id).expect(name);
        assert_eq!(
            (u.laser_active_ticks, u.laser_cooldown),
            (0, 0),
            "P3CM-008: {name} must drain laser_active_ticks and laser_cooldown cleanly to 0"
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "golden RNG parity test reproduces exact binary32 scatter bounds and pixel feedback"
)]
fn p3cm009_expiry_child_rng_salts_and_modular_attachment_scatter_writeback() {
    // 1. Expiry-child `speed_spread` (salt 1, no counter bump) and `target_ground_spread_px`
    // (salts 2 & 3 with pixel feedback writeback into live source `rng_counter`).
    let mut reg = (*core_registry()).clone();
    let parent_idx = reg
        .weapons
        .iter()
        .position(|w| w.code_name == "core:tank_cannon")
        .expect("core:tank_cannon");
    let child_idx = reg
        .weapons
        .iter()
        .position(|w| w.code_name == "core:artillery_artillery")
        .expect("core:artillery_artillery");
    let parent_wid = reg.weapons[parent_idx].id;
    let child_wid = reg.weapons[child_idx].id;
    reg.weapons[parent_idx].kind = ProjectileKind::Ballistic;
    reg.weapons[child_idx].kind = ProjectileKind::Ballistic;
    let reg = Arc::new(reg);

    let mut w = SimWorld::with_world(
        MapData::flat_industrial(64, 64),
        reg,
        9316,
        2,
        skirmish_cfg(9316, "p3cm009_expiry", FogMode::None),
    );
    let mut parent_wp = w.weapon_profile_for(parent_wid);
    parent_wp.spawn_on_expiry_weapon = Some(child_wid);
    parent_wp.flight_spec = Some(ProjectileFlightSpec {
        initial_speed: Fixed::from_int(3),
        target_speed: Fixed::from_int(3),
        ballistic_height: Fixed::from_int(2),
        life_ticks: 2,
        ..ProjectileFlightSpec::default()
    });
    w.set_weapon_profile(parent_wid, parent_wp);

    let mut child_wp = w.weapon_profile_for(child_wid);
    child_wp.speed_spread = Fixed::ONE;
    child_wp.target_ground_spread_px = Fixed::from_int(20);
    child_wp.flight_spec = Some(ProjectileFlightSpec {
        initial_speed: Fixed::from_int(6),
        target_speed: Fixed::from_int(6),
        ballistic_height: Fixed::from_int(2),
        life_ticks: 60,
        target_ground: true,
        ..ProjectileFlightSpec::default()
    });
    w.set_weapon_profile(child_wid, child_wp);

    let shooter = spawn_core(&mut w, 0, "tank", Vec2Fx::from_ints(20, 20));
    let target = spawn_core(&mut w, 1, "land_factory_t1", Vec2Fx::from_ints(24, 20));
    {
        let s = w.unit_mut(shooter).expect("shooter");
        s.primary_target = Some(target);
        s.target_scan_ticks = 0;
        s.target_assign_ticks = 0;
    }
    let mut launched_proj = None;
    for _ in 0..60 {
        let ev = w.step(&[]);
        if let Some(shot) = ev.shots.iter().find(|s| s.shooter == shooter) {
            launched_proj = shot.projectile;
            break;
        }
    }
    let launched_proj = launched_proj.expect("parent projectile must spawn");
    let parent_target_pos = w
        .projectiles()
        .get(launched_proj)
        .expect("parent proj")
        .target_pos;
    // Step until parent expires and spawns child projectile.
    let mut spawned_child = None;
    let mut pre_expire_state = None;
    for _ in 0..10 {
        let u = w.unit(shooter).expect("shooter");
        pre_expire_state = Some((w.tick().0, u.creation_seq, u.pos, u.rng_counter));
        let _ = w.step(&[]);
        if let Some(c) = w
            .projectiles()
            .dense_slice()
            .iter()
            .find(|p| p.weapon_id == child_wid)
        {
            spawned_child = Some(c.clone());
            break;
        }
    }
    let child_proj = spawned_child.expect("expiry child projectile must spawn");
    let (tick_before, seq, src_pos, ctr_before) = pre_expire_state.expect("pre_expire_state");
    // `self.tick` increments at the end of `step()`, and `WeaponDraw::new` uses `tick + 1`.
    let frame = i32::try_from(tick_before + 1).expect("frame");
    let seed = 9316_i32;
    let px = |v: Fixed| v.to_raw() as f32 * (20.0 / Fixed::SCALE as f32);
    // Wobble phase draw increments live counter by +1.
    let mut exp_ctr = ctr_before.wrapping_add(1);
    let speed_bound = (Fixed::ONE.to_raw() as f32 * (100.0 / Fixed::SCALE as f32)) as i32;
    let speed_raw = rw_sim::combat::unit_scatter_rand(
        seed,
        frame,
        seq.cast_signed(),
        px(src_pos.x),
        px(src_pos.y),
        exp_ctr,
        -speed_bound,
        speed_bound,
        1,
    );
    let expected_speed_px =
        (px(Fixed::from_int(6)) / 60.0_f32 + speed_raw as f32 / 100.0_f32).max(0.0);
    let spread_bound = (Fixed::from_int(20).to_raw() as f32 * (100.0 / Fixed::SCALE as f32)) as i32;
    let horiz_offset_raw = rw_sim::combat::unit_scatter_rand(
        seed,
        frame,
        seq.cast_signed(),
        px(src_pos.x),
        px(src_pos.y),
        exp_ctr,
        -spread_bound,
        spread_bound,
        2,
    );
    let imp_x = px(parent_target_pos.x) + horiz_offset_raw as f32 / 100.0_f32;
    exp_ctr = (exp_ctr as f32 + imp_x) as i32;
    let vert_offset_raw = rw_sim::combat::unit_scatter_rand(
        seed,
        frame,
        seq.cast_signed(),
        px(src_pos.x),
        px(src_pos.y),
        exp_ctr,
        -spread_bound,
        spread_bound,
        3,
    );
    let imp_y = px(parent_target_pos.y) + vert_offset_raw as f32 / 100.0_f32;
    exp_ctr = (exp_ctr as f32 + imp_y) as i32;
    let expected_target = Vec2Fx::new(
        parent_target_pos
            .x
            .saturating_add(Fixed::from_ratio(i64::from(horiz_offset_raw), 2000)),
        parent_target_pos
            .y
            .saturating_add(Fixed::from_ratio(i64::from(vert_offset_raw), 2000)),
    );
    let _ = target;
    assert_eq!(
        child_proj.target_pos, expected_target,
        "P3CM-009: expiry child ground scatter must use salts 2 & 3 with counter feedback"
    );
    assert_eq!(
        w.unit(shooter).expect("shooter").rng_counter,
        exp_ctr,
        "P3CM-009: expiry child ground scatter must write updated rng_counter back to live source"
    );
    let expected_speed_tiles =
        Fixed::from_raw((expected_speed_px * 3.0_f32 * Fixed::SCALE as f32).round() as i32);
    assert!(
        (child_proj.speed.to_raw() - expected_speed_tiles.to_raw()).abs() <= 2,
        "P3CM-009: expiry child speed_spread must use salt 1 without counter bump (got {:?}, expected {:?})",
        child_proj.speed,
        expected_speed_tiles
    );

    // 2. Modular attachment ground scatter writes updated `rng_counter` back to
    // `unit.attachments[slot].rng_counter`, never corrupting parent `unit.rng_counter`.
    let mut w_mod = flat_core_world(9317, TerrainKind::IndustrialFloor, FogMode::None);
    let spider = spawn_core(&mut w_mod, 0, "modular_spider", Vec2Fx::from_ints(20, 20));
    let _ = w_mod.step(&[SimCommand::ModularSlotAction {
        team: TeamId(0),
        spider,
        slot_index: 0,
        action: ModularSlotAction::Install(ModularSlotKind::Artillery),
    }]);
    w_mod.step_ticks(2_400);
    assert_eq!(
        w_mod.unit(spider).expect("spider").modular_slots[0].kind,
        ModularSlotKind::Artillery
    );
    let parent_ctr0 = w_mod.unit(spider).expect("spider").rng_counter;
    let att_ctr0 = w_mod.unit(spider).expect("spider").attachments[0].rng_counter;
    let _enemy = spawn_core(&mut w_mod, 1, "land_factory_t1", Vec2Fx::from_ints(30, 20));
    let mut fired = false;
    for _ in 0..240 {
        let ev = w_mod.step(&[]);
        if ev.shots.iter().any(|s| s.shooter == spider) {
            fired = true;
            break;
        }
    }
    assert!(fired, "modular spider artillery attachment must fire");
    let sp = w_mod.unit(spider).expect("spider");
    assert_eq!(
        sp.rng_counter, parent_ctr0,
        "P3CM-009: modular attachment ground scatter must NOT corrupt parent chassis rng_counter"
    );
    assert_ne!(
        sp.attachments[0].rng_counter, att_ctr0,
        "P3CM-009: modular attachment ground scatter must write updated rng_counter to attachments[0]"
    );
}

#[test]
fn p3cm010_modular_socket_parent_armor_cap_and_under_construction_at_zero_shield() {
    let mut reg = (*core_registry()).clone();
    let laser_idx = reg
        .weapons
        .iter()
        .position(|w| w.code_name.ends_with("laser_tank_laser"))
        .expect("laser_tank_laser");
    let laser_wid = reg.weapons[laser_idx].id;
    reg.weapons[laser_idx].kind = ProjectileKind::InstantHit;
    reg.weapons[laser_idx].damage = 100;
    reg.weapons[laser_idx].splash_radius = Fixed::ZERO;
    let reg = Arc::new(reg);

    let run_hit = |parent_under_construction: bool| -> f32 {
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(48, 48),
            Arc::clone(&reg),
            9318,
            2,
            skirmish_cfg(9318, "p3cm010", FogMode::None),
        );
        let mut wp = w.weapon_profile_for(laser_wid);
        wp.energy_per_shot = Fixed::ZERO;
        wp.energy_per_shot_f32_bits = None;
        wp.armour_ignore_amount = 0;
        wp.hull_damage_mult_pct = 100;
        w.set_weapon_profile(laser_wid, wp);

        let spider = spawn_core(&mut w, 0, "modular_spider", Vec2Fx::from_ints(20, 20));
        let _ = w.step(&[SimCommand::ModularSlotAction {
            team: TeamId(0),
            spider,
            slot_index: 0,
            action: ModularSlotAction::Install(ModularSlotKind::SmallGun),
        }]);
        w.step_ticks(1_200);
        let sp_ty = w.unit(spider).expect("spider").unit_type;
        let mut sprof = w.unit_profile(sp_ty).clone();
        sprof.armour = 20;
        sprof.max_damage_per_hit = Some(50);
        sprof.shield_regen_per_sec = Fixed::ZERO;
        sprof.self_repair_per_sec = Fixed::ZERO;
        w.set_unit_profile(sp_ty, sprof);
        {
            let u = w.unit_mut(spider).expect("spider");
            u.stance = Stance::HoldFire;
            u.shield = 0;
            u.shield_regen_accum = 0;
            u.under_construction = parent_under_construction;
        }
        let hp_before = w.unit(spider).expect("spider").module_health(0);
        let attacker = spawn_core(&mut w, 1, "laser_tank", Vec2Fx::from_ints(24, 20));
        let lt_ty = w.unit(attacker).expect("attacker").unit_type;
        let mut lt_prof = w.unit_profile(lt_ty).clone();
        for t in &mut lt_prof.turrets {
            t.warmup_ticks = 0;
        }
        w.set_unit_profile(lt_ty, lt_prof);
        let slot_gen = w.unit(spider).expect("spider").attachments[0].generation;
        {
            let a = w.unit_mut(attacker).expect("attacker");
            a.order = UnitOrder::AttackAttachment {
                target: spider,
                slot: 0,
                generation: slot_gen,
            };
            a.primary_target = Some(spider);
            a.primary_target_slot = Some(0);
            for t in &mut a.turrets {
                t.target = Some(spider);
                t.target_slot = Some(0);
            }
        }
        for _ in 0..80 {
            let ev = w.step(&[]);
            if ev.shots.iter().any(|s| s.shooter == attacker) {
                break;
            }
        }
        hp_before - w.unit(spider).expect("spider").module_health(0)
    };

    let dmg_completed = run_hit(false);
    let dmg_under_con = run_hit(true);
    // 100 - 20 armor = 80 -> capped to 50 when completed; 50 * 1.75 = 87.5 when parent under construction.
    assert!(
        (dmg_completed - 50.0_f32).abs() < 0.01,
        "P3CM-010: parent armor + max_damage_per_hit must apply on modular socket hits even at shield == 0 (got {dmg_completed})"
    );
    assert!(
        (dmg_under_con - 87.5_f32).abs() < 0.01,
        "P3CM-010: parent under_construction 1.75x must apply on modular socket hits even at shield == 0 (got {dmg_under_con})"
    );
}

#[test]
fn p3cm011_idle_sweep_anchors_last_aimed_and_spider_prioritizes_under_construction_threat() {
    // 1. Turret with `should_reset_turret = false` and `idle_sweep = (+/-20 deg, delay = 5)`
    // must sweep around its last-aimed direction (90 deg), never snapping back to rest_deg (0 deg).
    let mut w = flat_core_world(9319, TerrainKind::IndustrialFloor, FogMode::None);
    let tank_ty = w.registry().unit_by_code_name("tank").expect("tank").id;
    let mut prof = w.unit_profile(tank_ty).clone();
    prof.turrets[0].should_reset_turret = false;
    prof.turrets[0].idle_sweep = Some(IdleSweepSpec::new(20.0, 10.0, 1.0, 0));
    w.set_unit_profile(tank_ty, prof);
    let tank = w
        .spawn_unit(TeamId(0), tank_ty, Vec2Fx::from_ints(20, 20))
        .expect("tank");
    let enemy = spawn_core(&mut w, 1, "land_factory_t1", Vec2Fx::from_ints(20, 25));
    w.unit_mut(tank).expect("tank").heading = AngleFx::ZERO;
    w.step_ticks(60);
    let aimed_deg = f32::from_bits(w.unit(tank).expect("tank").turrets[0].world_angle_f32_bits);
    assert!(
        (aimed_deg - 90.0_f32).abs() < 5.0,
        "tank turret should aim South (~90 deg) at enemy, got {aimed_deg}"
    );
    let _ = w.step(&[SimCommand::SandboxDestroyUnit { unit: enemy }]);
    w.unit_mut(tank).expect("tank").turrets[0].idle_recenter_ticks = 0;

    let mut min_deg = f32::INFINITY;
    let mut max_deg = f32::NEG_INFINITY;
    for _ in 0..55 {
        let _ = w.step(&[]);
        let deg = f32::from_bits(w.unit(tank).expect("tank").turrets[0].world_angle_f32_bits);
        min_deg = min_deg.min(deg);
        max_deg = max_deg.max(deg);
    }
    assert!(
        min_deg >= 65.0_f32 && max_deg <= 115.0_f32,
        "P3CM-011: should_reset_turret=false idle_sweep must stay anchored around 90 deg, not rest_deg 0 deg (min={min_deg}, max={max_deg})"
    );
    assert!(
        max_deg > 100.0_f32 && min_deg < 80.0_f32,
        "P3CM-011: idle_sweep must oscillate on both sides of 90 deg anchor (min={min_deg}, max={max_deg})"
    );

    // 2. Modular Spider Pass 1 threat prioritization must treat under-construction armed turrets
    // as threats (matching non-spider units).
    let mut w2 = flat_core_world(9320, TerrainKind::IndustrialFloor, FogMode::None);
    let spider = spawn_core(&mut w2, 0, "modular_spider", Vec2Fx::from_ints(20, 20));
    let _ = w2.step(&[SimCommand::ModularSlotAction {
        team: TeamId(0),
        spider,
        slot_index: 0,
        action: ModularSlotAction::Install(ModularSlotKind::SmallGun),
    }]);
    w2.step_ticks(1_200);
    let _closer_unarmed = spawn_core(&mut w2, 1, "extractor_t1", Vec2Fx::from_ints(23, 20));
    let farther_turret = spawn_core(&mut w2, 1, "turret_t1", Vec2Fx::from_ints(25, 20));
    w2.unit_mut(farther_turret)
        .expect("turret")
        .under_construction = true;
    w2.step_ticks(30);
    assert_eq!(
        w2.unit(spider).expect("spider").primary_target,
        Some(farther_turret),
        "P3CM-011: modular_spider must prioritize under-construction armed turret over closer unarmed extractor"
    );
}

#[test]
fn p3cm012_formation_follower_near_goal_ticks_increments_once_per_tick() {
    let mut w = flat_core_world(9321, TerrainKind::IndustrialFloor, FogMode::None);
    let dest = Vec2Fx::from_ints(30, 30);
    let offset = Vec2Fx::from_ints(-2, 0);
    // Slot is at (28, 30). Spawn follower 25 px (1.25 tiles) West of its slot:
    // inside age_approach's 41 px radius AND inside post-leader 260 px arrival zone.
    let held_pos = Vec2Fx::new(Fixed::from_ratio(2675, 100), Fixed::from_int(30));
    let leader = spawn_core(&mut w, 0, "hovertank", dest);
    let follower = spawn_core(&mut w, 0, "hovertank", held_pos);
    w.unit_mut(leader).expect("leader").order = UnitOrder::Idle;
    {
        let f = w.unit_mut(follower).expect("follower");
        f.move_speed = Fixed::from_raw(1);
        f.near_goal_ticks = 0;
        f.order = UnitOrder::Move {
            order_id: Some(OrderId(1)),
            waypoints: rw_sim::WaypointQueue::single(dest),
            waypoint_idx: 0,
            formation_offset: offset,
            policy: RoutePolicy::Direct,
            leader: Some(leader),
        };
    }

    for tick in 1..=120_u16 {
        w.step_ticks(1);
        let f = w.unit(follower).expect("follower");
        assert_eq!(
            f.near_goal_ticks, tick,
            "P3CM-012: near_goal_ticks must advance by exactly +1/tick at tick {tick} (not +2/tick)"
        );
        assert!(
            matches!(f.order, UnitOrder::Move { .. }),
            "P3CM-012: follower at 25 px must not complete before tick 121 (completed at tick {tick})"
        );
    }

    // Tick 121 widens follower arrival radius from 16 px to 50 px -> completes arrival cleanly.
    w.step_ticks(1);
    assert!(
        matches!(w.unit(follower).expect("follower").order, UnitOrder::Idle),
        "P3CM-012: follower at 25 px must complete arrival at exact 121-tick boundary"
    );
}

#[test]
fn p3cm013_disembark_all_resets_altitude_at_zero_and_clamps_structure_carrier() {
    // 1. Airborne passenger disembarking from a grounded carrier (`altitude == 0`) must reset
    // altitude to 0 instead of preserving stale pre-boarding cruise altitude.
    let mut w = flat_core_world(9322, TerrainKind::IndustrialFloor, FogMode::None);
    let carrier = spawn_core(&mut w, 0, "dropship", Vec2Fx::from_ints(20, 20));
    let jet = spawn_core(&mut w, 0, "amphibious_jet", Vec2Fx::from_ints(20, 20));
    {
        let c = w.unit_mut(carrier).expect("carrier");
        c.set_live_height_px(0.0);
        c.passengers = vec![jet];
        c.unloading_active = true;
        c.unload_cooldown_ticks = 0;
    }
    {
        let j = w.unit_mut(jet).expect("jet");
        j.transported_by = Some(carrier);
        j.set_live_height_px(35.0);
    }
    w.step_ticks(1);
    let j = w.unit(jet).expect("jet");
    assert!(j.transported_by.is_none(), "jet must disembark on tick 1");
    assert!(
        j.altitude < Fixed::from_ratio(1, 2),
        "P3CM-013: disembarking from altitude-0 carrier must reset passenger altitude from 1.75 to ~0 (got {:?})",
        j.altitude
    );

    // 2. Structure carrier at map edge (0, 10) facing West must clamp disembarked passenger inside map bounds.
    let mut w2 = flat_core_world(9323, TerrainKind::IndustrialFloor, FogMode::None);
    let struct_carrier = spawn_core(&mut w2, 0, "landing_craft", Vec2Fx::from_ints(0, 10));
    let passenger = spawn_core(&mut w2, 0, "tank", Vec2Fx::from_ints(0, 10));
    {
        let c = w2.unit_mut(struct_carrier).expect("carrier");
        c.is_structure = true;
        c.set_signed_heading_deg(180.0); // West (out of bounds on x < 0)
        c.passengers = vec![passenger];
        c.unloading_active = true;
        c.unload_cooldown_ticks = 0;
    }
    w2.unit_mut(passenger).expect("passenger").transported_by = Some(struct_carrier);
    w2.step_ticks(1);
    let p = w2.unit(passenger).expect("passenger");
    assert!(
        p.transported_by.is_none(),
        "passenger must disembark from structure carrier"
    );
    assert!(
        p.pos.x >= Fixed::ZERO && p.pos.y >= Fixed::ZERO,
        "P3CM-013: structure-carrier disembark must clamp passenger position to map bounds (got {:?})",
        p.pos
    );
}

#[test]
fn p3cm014_is_valid_primary_target_drops_water_only_target_on_land() {
    let mut map = MapData::new(48, 48, TerrainKind::IndustrialFloor);
    for y in 0..48_i32 {
        for x in 0..20_i32 {
            let _ = map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater);
        }
    }
    let mut w = SimWorld::with_world(
        map,
        core_registry(),
        9324,
        2,
        skirmish_cfg(9324, "p3cm014", FogMode::None),
    );
    let eng = spawn_core(&mut w, 0, "combat_engineer", Vec2Fx::from_ints(19, 20));
    let sub = spawn_core(&mut w, 1, "heavy_sub", Vec2Fx::from_ints(16, 20));
    let land_tank = spawn_core(&mut w, 1, "tank", Vec2Fx::from_ints(23, 20));
    {
        let s = w.unit_mut(sub).expect("sub");
        s.is_submerged = true;
        s.submerge_target = true;
        s.set_live_height_px(-8.0);
        s.stance = Stance::HoldFire;
    }
    w.unit_mut(land_tank).expect("land_tank").stance = Stance::HoldFire;

    // While in water, combat_engineer can lock onto the submerged sub with its water-only torpedo.
    w.unit_mut(eng).expect("eng").primary_target = Some(sub);
    w.unit_mut(eng).expect("eng").target_scan_ticks = 20;
    w.step_ticks(1);
    assert_eq!(
        w.unit(eng).expect("eng").primary_target,
        Some(sub),
        "combat_engineer in water should retain submerged sub as primary_target"
    );

    // Step onto dry land: `is_valid_primary_target` must immediately drop the submerged sub
    // (torpedo requires_shooter_in_water) and acquire the in-range land tank.
    {
        let e = w.unit_mut(eng).expect("eng");
        e.pos = Vec2Fx::from_ints(21, 20);
        e.prev_pos = e.pos;
        e.target_scan_ticks = 0;
    }
    w.step_ticks(2);
    assert_eq!(
        w.unit(eng).expect("eng").primary_target,
        Some(land_tank),
        "P3CM-014: combat_engineer on dry land must immediately drop water-only submerged primary_target and acquire land_tank"
    );
}

#[test]
fn p3sc015_destroy_unit_refunds_queued_work_to_item_payer() {
    let mut cfg = skirmish_cfg(9325, "p3sc015_payer", FogMode::None);
    cfg.starting_credits = 1_000;
    let mut w = SimWorld::with_world(
        MapData::flat_industrial(48, 48),
        core_registry(),
        9325,
        3,
        cfg,
    );
    let fac = spawn_core(&mut w, 0, "land_factory_t1", Vec2Fx::from_ints(20, 20));
    let tank_ty = w.registry().unit_by_code_name("tank").expect("tank").id;
    {
        let f = w.unit_mut(fac).expect("fac");
        f.owner = PlayerId(0);
        f.under_construction = false;
        f.work_queue.push(ActionWorkItem {
            id: 42,
            kind: ActionWorkKind::ProduceUnit {
                unit_type: tank_ty,
                is_upgrade: false,
            },
            paid_credits: 500,
            payer: PlayerId(1),
            rate_bits: 0.01_f32.to_bits(),
            progress_bits: (-1.0_f32).to_bits(),
            high_priority: false,
            cancelable: true,
            cannot_move: false,
            cached_remaining_ticks: 100,
            cached_factory_speed_bits: 1.0_f32.to_bits(),
        });
    }
    let p0_before = w.player_credits(PlayerId(0));
    let p1_before = w.player_credits(PlayerId(1));

    let _ = w.step(&[SimCommand::SandboxDestroyUnit { unit: fac }]);

    assert_eq!(
        w.player_credits(PlayerId(1)),
        p1_before + 500,
        "P3SC-015: destroying a unit must refund queued work paid_credits to item.payer"
    );
    assert_eq!(
        w.player_credits(PlayerId(0)),
        p0_before,
        "P3SC-015: dead.owner must NOT receive credits paid by a different item.payer"
    );
}

// ============================================================================
// Pass 4 Wave 4.1B Regressions (`P4CM-001`..`P4CM-007` + `PERF-3`/`PERF-5`)
// ============================================================================

#[test]
fn p4cm001_nautilus_submerge_surface_syncs_turret_weapons_and_threat_priority() {
    let mut w = flat_core_world(9401, TerrainKind::DeepWater, FogMode::None);
    let torp_wid = w
        .registry()
        .weapon_by_code_name("nautilus_torpedo_salvo")
        .expect("nautilus_torpedo_salvo")
        .id;

    // Spawn `enemy_before` BEFORE Nautilus (`dense_idx < nautilus.dense_idx`), then Nautilus,
    // then an unarmed decoy closer than Nautilus, then `enemy_after` (`dense_idx > nautilus.dense_idx`).
    let enemy_before = spawn_core(&mut w, 0, "missile_ship", Vec2Fx::from_ints(20, 20));
    let nautilus = spawn_core(&mut w, 1, "nautilus", Vec2Fx::from_ints(26, 20));
    let decoy = spawn_core(&mut w, 1, "builder_ship", Vec2Fx::from_ints(24, 20));
    let enemy_after = spawn_core(&mut w, 0, "missile_ship", Vec2Fx::from_ints(20, 21));

    // Hold fire while Nautilus dives so neither enemy shoots it prematurely.
    w.unit_mut(enemy_before).expect("enemy_before").stance = Stance::HoldFire;
    w.unit_mut(enemy_after).expect("enemy_after").stance = Stance::HoldFire;
    w.unit_mut(nautilus).expect("nautilus").stance = Stance::HoldFire;
    w.unit_mut(decoy).expect("decoy").stance = Stance::HoldFire;

    let surface_wids: Vec<_> = w.unit(nautilus).expect("nautilus").turrets[1..7]
        .iter()
        .map(|t| t.weapon_id)
        .collect();
    assert_eq!(surface_wids.len(), 6);
    assert!(
        surface_wids.iter().all(|&wid| wid != torp_wid),
        "surfaced Nautilus must start with non-torpedo surface weapons on turrets 1..=6"
    );

    // 1. Submerge Nautilus and verify all 6 swappable turrets (`1..=6`; slot 0 is `nano_pivot`)
    // switch to `nautilus_torpedo_salvo` immediately on the submerge conversion tick.
    let _ = w.step(&[SimCommand::Player {
        player: PlayerId(1),
        command: PlayerCommand::SetSubmerged {
            units: vec![nautilus],
            submerged: true,
        },
    }]);
    let mut submerged_tick = None;
    for t in 0..320_u32 {
        w.step_ticks(1);
        let u = w.unit(nautilus).expect("nautilus");
        if u.turrets[1..7].iter().all(|tur| tur.weapon_id == torp_wid) && u.is_submerged {
            submerged_tick = Some(t);
            break;
        }
    }
    assert!(
        submerged_tick.is_some(),
        "Nautilus must submerge and equip nautilus_torpedo_salvo on turrets 1..=6"
    );

    // 2. Surface Nautilus (surfacing work item completes immediately on the command tick via
    // `actions.rs::set_nautilus_sub_form`, followed immediately by `tick_nautilus_vertical` before
    // `tick_combat`). Place Nautilus just above `-1.0` depth so both `missile_ship` enemies can
    // engage it on that exact surfacing tick; arm both with `target_scan_ticks = 1` so
    // `enemy_before` (`dense_idx < nautilus`) scans BEFORE `tick_combat` reaches Nautilus!
    {
        let nau = w.unit_mut(nautilus).expect("nautilus");
        nau.submerge_depth = Fixed::ZERO;
        nau.is_submerged = false;
    }
    for eid in [enemy_before, enemy_after] {
        let e = w.unit_mut(eid).expect("enemy");
        e.stance = Stance::HoldPosition;
        e.primary_target = None;
        e.primary_target_slot = None;
        e.target_scan_ticks = 1;
        for tur in &mut e.turrets {
            tur.target = None;
            tur.target_slot = None;
            tur.reload_remaining = 500;
        }
    }
    let _ = w.step(&[SimCommand::Player {
        player: PlayerId(1),
        command: PlayerCommand::SetSubmerged {
            units: vec![nautilus],
            submerged: false,
        },
    }]);
    let nau = w.unit(nautilus).expect("nautilus");
    assert!(
        nau.turrets[1..7]
            .iter()
            .zip(surface_wids.iter())
            .all(|(t, &sw)| t.weapon_id == sw),
        "P4CM-001: Nautilus turrets 1..=6 must immediately restore surface weapon IDs on the surfacing tick"
    );
    let eb_target = w.unit(enemy_before).expect("enemy_before").primary_target;
    let ea_target = w.unit(enemy_after).expect("enemy_after").primary_target;
    assert_eq!(
        eb_target,
        Some(nautilus),
        "P4CM-001: enemy at dense_idx < nautilus must classify newly surfaced Nautilus as armed threat over nearer unarmed decoy on the exact surfacing tick"
    );
    assert_eq!(
        ea_target,
        Some(nautilus),
        "P4CM-001: enemy at dense_idx > nautilus must agree identically with enemy before nautilus"
    );

    // 3. Custom surfaced weapon override on swappable turret 1 (distinct from `submerged_weapon_id`)
    // must be preserved across combat ticks while surfaced.
    let custom_wid = w
        .registry()
        .weapon_by_code_name("tank_cannon")
        .expect("tank_cannon")
        .id;
    assert_ne!(custom_wid, torp_wid);
    w.unit_mut(nautilus).expect("nautilus").turrets[1].weapon_id = custom_wid;
    w.step_ticks(3);
    assert_eq!(
        w.unit(nautilus).expect("nautilus").turrets[1].weapon_id,
        custom_wid,
        "P4CM-001: surfaced custom weapon override must not be overwritten by submerged-swap sync"
    );
}

#[test]
fn p4cm002_dense_stack_unclamped_pending_slack_resolves_contacts_beyond_26px() {
    let mut w = flat_core_world(9402, TerrainKind::IndustrialFloor, FogMode::None);
    // Spawn 10 heavy experimental tanks on a tight vertical strip 0.8 tiles East of `tank_a`
    // (`x = 20.8`, `r_exp + r_tank = 1.55` tiles) so all 10 overlap `tank_a` and accumulate
    // > 1.4 tiles (> 28 px > old 26 px cap) of Westward pending separation displacement on
    // `tank_a`, while staying > 3.2 tiles away from `tank_b` (zero direct contact with `tank_b`).
    for i in 0..10_i64 {
        let _ = spawn_core(
            &mut w,
            0,
            "experimental_tank",
            Vec2Fx::new(Fixed::from_ratio(202, 10), Fixed::from_ratio(395 + i, 20)),
        );
    }
    let tank_a = spawn_core(&mut w, 0, "tank", Vec2Fx::from_ints(20, 20));
    let r_a = w.unit(tank_a).expect("tank_a").radius;
    // Place `tank_b` 1.35 tiles West beyond touch distance (`r_a + r_b + 1.35` tiles > old 1.3-tile
    // cap) so it only overlaps `tank_a` once `tank_a`'s live Westward pending displacement exceeds
    // 1.35 tiles.
    let b_x = Fixed::from_int(20) - r_a - r_a - Fixed::from_ratio(135, 100);
    let tank_b = spawn_core(&mut w, 0, "tank", Vec2Fx::new(b_x, Fixed::from_int(20)));

    w.step_ticks(1);
    let pend_a = w.unit(tank_a).expect("tank_a").pending_sep_disp;
    let pend_b = w.unit(tank_b).expect("tank_b").pending_sep_disp;
    assert!(
        pend_a.x < Fixed::from_ratio(-14, 10),
        "setup sanity: dense stack must push tank_a pending.x < -1.4 tiles (got {:?})",
        pend_a.x
    );
    assert!(
        pend_b.x < Fixed::ZERO,
        "P4CM-002: tank_b at r_sum + 1.35 tiles West must detect live overlap with displaced tank_a instead of being pruned by the old 1.3-tile clamp (pend_a={pend_a:?}, pend_b={pend_b:?})"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies human Move/AttackMove speed-split vs AI Move vs AI AttackMove wide-spread formation grouping"
)]
fn p4cm003_wide_spread_is_ai_only_and_preserves_human_speed_and_cap_splits() {
    let mut cfg = skirmish_cfg(9403, "p4cm003_wide_spread", FogMode::None);
    // Ensure Player 0 is Human and Player 1 is AI.
    for slot in &mut cfg.players {
        if slot.id == PlayerId(0) {
            slot.control = rw_types::PlayerControl::Human;
        } else if slot.id == PlayerId(1) {
            slot.control = rw_types::PlayerControl::Ai;
        }
    }
    let mut w = SimWorld::with_world(
        MapData::new(80, 80, TerrainKind::IndustrialFloor),
        core_registry(),
        9403,
        2,
        cfg,
    );

    // 1. Human player: 20 Tanks (1.1 px/t) + 10 Artillery (0.9 px/t? Use heavy_tank/tank/experimental_tank
    // with speed delta >= 0.4 px/t: tank = 1.1 px/t, artillery = 0.9 px/t, experimental_tank = 0.35 px/t!)
    // Spread units so farthest lies ~15 tiles (300 px, sq = 90_000 in (40_000, 160_000)) from centroid.
    let mut human_tanks = Vec::new();
    let mut human_slow = Vec::new();
    for i in 0..20_i16 {
        // Cluster around x=20..25 (within 200 px of each other, spread 15 tiles from outlier)
        let u = spawn_core(
            &mut w,
            0,
            "tank",
            Vec2Fx::from_ints(20 + (i % 5), 20 + (i / 5)),
        );
        human_tanks.push(u);
    }
    for i in 0..10_i16 {
        // `experimental_tank` (speed 0.35 px/t; delta vs tank 1.1 = 0.75 >= 0.4) placed at
        // x=20..24 plus one outlier at x=36 so max centroid spread is ~15 tiles (~300 px).
        let x = if i == 9 { 36 } else { 20 + (i % 5) };
        let u = spawn_core(
            &mut w,
            0,
            "experimental_tank",
            Vec2Fx::from_ints(x, 25 + (i / 5)),
        );
        human_slow.push(u);
    }
    let mut all_human = human_tanks.clone();
    all_human.extend_from_slice(&human_slow);

    for attack_move in [false, true] {
        let cmd = if attack_move {
            PlayerCommand::AttackMove {
                order_id: OrderId(if attack_move { 2 } else { 1 }),
                units: all_human.clone(),
                destination: Vec2Fx::from_ints(65, 22),
                policy: RoutePolicy::Direct,
                queued: false,
            }
        } else {
            PlayerCommand::Move {
                order_id: OrderId(1),
                units: all_human.clone(),
                destination: Vec2Fx::from_ints(65, 22),
                policy: RoutePolicy::Direct,
                queued: false,
            }
        };
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: cmd,
        }]);
        let tank_leaders: std::collections::BTreeSet<_> = human_tanks
            .iter()
            .filter_map(|&id| w.unit(id).and_then(|u| u.order.leader()))
            .collect();
        let slow_leaders: std::collections::BTreeSet<_> = human_slow
            .iter()
            .filter_map(|&id| w.unit(id).and_then(|u| u.order.leader()))
            .collect();
        assert!(
            tank_leaders.is_disjoint(&slow_leaders),
            "P4CM-003: human selection (attack_move={attack_move}) must never enable wide_spread and merge speed-incompatible units (|1.1 - 0.35| >= 0.4)"
        );
    }

    // 2. AI player: mixed-speed squad (`tank` + `experimental_tank`) only 5 tiles apart (100 px,
    // sq = 10_000 <= 40_000 where the old geometric heuristic failed to activate).
    let mut ai_units = Vec::new();
    for i in 0..3_i16 {
        ai_units.push(spawn_core(&mut w, 1, "tank", Vec2Fx::from_ints(20 + i, 50)));
        ai_units.push(spawn_core(
            &mut w,
            1,
            "experimental_tank",
            Vec2Fx::from_ints(25 + i, 50),
        ));
    }
    // AI plain `Move` keeps wide_spread = false (splits by speed class).
    let _ = w.step(&[SimCommand::Player {
        player: PlayerId(1),
        command: PlayerCommand::Move {
            order_id: OrderId(3),
            units: ai_units.clone(),
            destination: Vec2Fx::from_ints(65, 50),
            policy: RoutePolicy::Direct,
            queued: false,
        },
    }]);
    let ai_move_leaders: std::collections::BTreeSet<_> = ai_units
        .iter()
        .filter_map(|&id| w.unit(id).and_then(|u| u.order.leader()))
        .collect();
    assert!(
        ai_move_leaders.len() >= 2,
        "P4CM-003: AI plain Move must keep wide_spread=false and split mixed speed classes"
    );

    // AI squad `AttackMove` sets wide_spread = true (merges mixed speed classes into one leader).
    let _ = w.step(&[SimCommand::Player {
        player: PlayerId(1),
        command: PlayerCommand::AttackMove {
            order_id: OrderId(4),
            units: ai_units.clone(),
            destination: Vec2Fx::from_ints(65, 50),
            policy: RoutePolicy::Direct,
            queued: false,
        },
    }]);
    let ai_atk_leaders: std::collections::BTreeSet<_> = ai_units
        .iter()
        .filter_map(|&id| w.unit(id).and_then(|u| u.order.leader()))
        .collect();
    assert_eq!(
        ai_atk_leaders.len(),
        1,
        "P4CM-003: AI squad AttackMove must enable wide_spread and group mixed-speed squad under one leader (leaders={ai_atk_leaders:?})"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers solo reverse eligibility across Repair, Build, Guard, Reclaim, AttackTarget, PickupPassenger, and UnloadAt"
)]
fn p4cm004_solo_reverse_eligibility_for_work_guard_attack_and_clear_on_retarget_and_chain() {
    let px = |x: i64, y: i64| Vec2Fx::new(Fixed::from_ratio(x, 20), Fixed::from_ratio(y, 20));

    // 1. Solo `Repair` reverses straight West at heading ~0 deg instead of pivoting 180 deg.
    // Lower builder `build_range` to 2.0 tiles (40 px) so a structure 70 px West requires travel
    // within `builder`'s reverse-gear band (`aw <= 2`, `d_sq < 10_000`).
    {
        let mut w = flat_core_world(9404, TerrainKind::IndustrialFloor, FogMode::None);
        let builder_ty = w
            .registry()
            .unit_by_code_name("builder")
            .expect("builder")
            .id;
        let mut bprof = w.unit_profile(builder_ty).clone();
        bprof.build_range = Fixed::TWO;
        w.set_unit_profile(builder_ty, bprof);

        let builder = spawn_core(&mut w, 0, "builder", px(300, 300));
        let damaged = spawn_core(&mut w, 0, "turret_t1", px(230, 300));
        {
            let d = w.unit_mut(damaged).expect("damaged");
            d.hp = 50;
            d.hp_f32_bits = 50.0_f32.to_bits();
        }
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Repair {
                builders: vec![builder],
                target: damaged,
            },
        }]);
        w.step_ticks(8);
        let u = w.unit(builder).expect("builder");
        assert!(
            u.pos.x < px(299, 300).x && u.signed_heading_deg().abs() < 2.0,
            "P4CM-004: solo Repair must reverse straight backward (pos={:?}, hdg={})",
            u.pos,
            u.signed_heading_deg()
        );
    }

    // 2. Solo `Build` reverses straight West at heading ~0 deg.
    {
        let mut w = flat_core_world(9405, TerrainKind::IndustrialFloor, FogMode::None);
        let builder_ty = w
            .registry()
            .unit_by_code_name("builder")
            .expect("builder")
            .id;
        let mut bprof = w.unit_profile(builder_ty).clone();
        bprof.build_range = Fixed::TWO;
        w.set_unit_profile(builder_ty, bprof);

        // Spawn an under-construction `turret_t1` at `px(230, 300)` so `UnitOrder::Build`
        // approaches straight due West (`180 deg`) from `builder` at `px(300, 300)`.
        let builder = spawn_core(&mut w, 0, "builder", px(300, 300));
        let site = spawn_core(&mut w, 0, "turret_t1", px(230, 300));
        {
            let s = w.unit_mut(site).expect("site");
            s.under_construction = true;
            s.build_progress = 0;
            s.build_progress_bits = 0;
            s.hp = 10;
            s.hp_f32_bits = 10.0_f32.to_bits();
        }
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Repair {
                builders: vec![builder],
                target: site,
            },
        }]);
        w.step_ticks(8);
        let u = w.unit(builder).expect("builder");
        assert!(
            u.pos.x < px(299, 300).x && u.signed_heading_deg().abs() < 2.0,
            "P4CM-004: solo Build assist must reverse straight backward (pos={:?}, hdg={})",
            u.pos,
            u.signed_heading_deg()
        );

        // Also verify `PlayerCommand::BuildStructure` (queued blueprint) reverses backward.
        let builder2 = spawn_core(&mut w, 0, "builder", px(300, 500));
        let turret_ty = w
            .registry()
            .unit_by_code_name("turret_t1")
            .expect("turret")
            .id;
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::BuildStructure {
                builders: vec![builder2],
                structure_type: turret_ty,
                tile: TilePos::new(11, 24),
                queued: false,
            },
        }]);
        w.step_ticks(8);
        let u2 = w.unit(builder2).expect("builder2");
        assert!(
            u2.pos.x < px(299, 500).x && u2.signed_heading_deg().abs() < 30.0,
            "P4CM-004: solo BuildStructure must reverse backward while facing East (pos={:?}, hdg={})",
            u2.pos,
            u2.signed_heading_deg()
        );
    }

    // 3. Solo `Guard` reverses straight West (`laser_tank` reverse_pct=0.75, 110 px > 100 px leash).
    {
        let mut w = flat_core_world(9406, TerrainKind::IndustrialFloor, FogMode::None);
        let escort = spawn_core(&mut w, 0, "laser_tank", px(300, 300));
        let ward = spawn_core(&mut w, 0, "tank", px(190, 300));
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Guard {
                units: vec![escort],
                target: ward,
            },
        }]);
        w.step_ticks(8);
        let u = w.unit(escort).expect("escort");
        assert!(
            u.pos.x < px(299, 300).x && u.signed_heading_deg().abs() < 2.0,
            "P4CM-004: solo Guard must reverse straight backward (pos={:?}, hdg={})",
            u.pos,
            u.signed_heading_deg()
        );
    }

    // 4. Solo `Reclaim` reverses on initial command, then clears solo-reverse eligibility on
    // `continue_gathering` auto-chain to Deposit 2 so it pivots forward instead of reversing.
    {
        let mut w = flat_core_world(9407, TerrainKind::IndustrialFloor, FogMode::None);
        let builder_ty = w
            .registry()
            .unit_by_code_name("builder")
            .expect("builder")
            .id;
        let mut bprof = w.unit_profile(builder_ty).clone();
        bprof.build_range = Fixed::TWO;
        w.set_unit_profile(builder_ty, bprof);

        let builder = spawn_core(&mut w, 0, "builder", px(300, 300));
        let dep1 = spawn_core(&mut w, 2, "credits_crates", px(235, 300));
        {
            let d = w.unit_mut(dep1).expect("dep1");
            d.team = TeamId(255);
            d.hp = 10;
            d.hp_f32_bits = 10.0_f32.to_bits();
        }
        let dep2 = spawn_core(&mut w, 2, "credits_crates", px(170, 300));
        w.unit_mut(dep2).expect("dep2").team = TeamId(255);

        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Reclaim {
                builders: vec![builder],
                point: px(235, 300),
            },
        }]);
        w.step_ticks(6);
        let u_initial = w.unit(builder).expect("builder");
        assert!(
            u_initial.pos.x < px(299, 300).x && u_initial.signed_heading_deg().abs() < 2.0,
            "P4CM-004: initial solo Reclaim must reverse straight backward (pos={:?}, hdg={})",
            u_initial.pos,
            u_initial.signed_heading_deg()
        );

        // Step until Deposit 1 is reclaimed and `continue_gathering` auto-chains to Deposit 2.
        let mut chained = false;
        for _ in 0..200 {
            w.step_ticks(1);
            let b = w.unit(builder).expect("builder");
            if w.unit(dep1).is_none() && matches!(b.order, UnitOrder::Reclaim { .. }) {
                chained = true;
                assert!(
                    !b.formation_leader_reverse_ok,
                    "P4CM-004: Reclaim auto-chain must clear solo-reverse eligibility"
                );
                break;
            }
        }
        assert!(
            chained,
            "builder must finish Deposit 1 and auto-chain Reclaim to Deposit 2"
        );
        // Ensure builder starts facing East on the chained leg and verify it turns instead of reversing.
        w.unit_mut(builder)
            .expect("builder")
            .set_signed_heading_deg(0.0);
        w.step_ticks(10);
        let u_chain = w.unit(builder).expect("builder");
        assert!(
            u_chain.signed_heading_deg().abs() > 15.0,
            "P4CM-004: auto-chained Reclaim must pivot forward instead of reversing (hdg={})",
            u_chain.signed_heading_deg()
        );
    }

    // 5. Solo `AttackTarget` reverses on initial command, then clears solo-reverse eligibility
    // upon auto-retarget when target 1 dies.
    {
        let mut w = flat_core_world(9408, TerrainKind::IndustrialFloor, FogMode::None);
        let tank_ty = w.registry().unit_by_code_name("tank").expect("tank").id;
        // Give `tank`'s cannon a short 2.0-tile (40 px) range so a target 55 px West requires
        // a short approach (`ap.nodes.len() <= 2`, `d_sq < 10_000`).
        let tank_wid = w.unit_profile(tank_ty).turrets[0].weapon_id;
        let mut wp = w.weapon_profile_for(tank_wid);
        wp.effective_range = Fixed::TWO;
        w.set_weapon_profile(tank_wid, wp);
        let mut prof = w.unit_profile(tank_ty).clone();
        prof.max_attack_range_px_bits = Some(40.0_f32.to_bits());
        w.set_unit_profile(tank_ty, prof);

        let tank = spawn_core(&mut w, 0, "tank", px(300, 300));
        w.unit_mut(tank).expect("tank").stance = Stance::Aggressive;
        let enemy1 = spawn_core(&mut w, 1, "land_factory_t1", px(245, 300));
        let enemy2 = spawn_core(&mut w, 1, "land_factory_t1", px(230, 300));
        w.unit_mut(enemy1).expect("e1").stance = Stance::HoldFire;
        w.unit_mut(enemy2).expect("e2").stance = Stance::HoldFire;

        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::AttackTarget {
                units: vec![tank],
                target: enemy1,
                queued: false,
            },
        }]);
        w.step_ticks(8);
        let u_init = w.unit(tank).expect("tank");
        assert!(
            u_init.pos.x < px(299, 300).x && u_init.signed_heading_deg().abs() < 2.0,
            "P4CM-004: initial solo AttackTarget must reverse straight backward (pos={:?}, hdg={})",
            u_init.pos,
            u_init.signed_heading_deg()
        );

        // Destroy enemy 1 when `target_scan_ticks == 0` (`S == 0`) so AttackTarget auto-retargets
        // to enemy 2 via `find_guard_intercept_target`.
        w.unit_mut(tank).expect("tank").target_scan_ticks = 0;
        let _ = w.step(&[SimCommand::SandboxDestroyUnit { unit: enemy1 }]);
        let t = w.unit(tank).expect("tank");
        assert!(
            matches!(t.order, UnitOrder::AttackTarget { target } if target == enemy2),
            "tank must auto-retarget enemy2 when enemy1 is destroyed with S == 0 (order={:?})",
            t.order
        );
        assert!(
            !t.formation_leader_reverse_ok,
            "P4CM-004: AttackTarget auto-retarget must clear solo-reverse eligibility"
        );
        w.unit_mut(tank).expect("tank").set_signed_heading_deg(0.0);
        w.step_ticks(12);
        let u_re = w.unit(tank).expect("tank");
        assert!(
            u_re.signed_heading_deg().abs() > 15.0,
            "P4CM-004: auto-retargeted AttackTarget must pivot forward instead of reversing (hdg={})",
            u_re.signed_heading_deg()
        );
    }

    // 6. Solo `UnloadAt` and `PickupPassenger` reverse straight West on a carrier (`landing_craft`).
    {
        let mut w = flat_core_world(9412, TerrainKind::DeepWater, FogMode::None);
        let carrier = spawn_core(&mut w, 0, "landing_craft", px(300, 300));
        let passenger = spawn_core(&mut w, 0, "tank", px(250, 300));
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::PickupPassenger {
                transports: vec![carrier],
                passenger,
                queued: false,
            },
        }]);
        w.step_ticks(8);
        let u_pick = w.unit(carrier).expect("carrier");
        assert!(
            u_pick.pos.x < px(299, 300).x && u_pick.signed_heading_deg().abs() < 2.0,
            "P4CM-004: solo PickupPassenger must reverse straight backward (pos={:?}, hdg={})",
            u_pick.pos,
            u_pick.signed_heading_deg()
        );

        // Now embark passenger and issue solo `UnloadTransport` 50 px West.
        let mut w2 = flat_core_world(9413, TerrainKind::DeepWater, FogMode::None);
        let carrier2 = spawn_core(&mut w2, 0, "landing_craft", px(300, 300));
        let pax2 = spawn_core(&mut w2, 0, "tank", px(300, 300));
        w2.unit_mut(carrier2).expect("c2").passengers.push(pax2);
        w2.unit_mut(pax2).expect("p2").transported_by = Some(carrier2);
        let _ = w2.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UnloadTransport {
                transport: carrier2,
                destination: px(245, 300),
            },
        }]);
        w2.step_ticks(8);
        let u_un = w2.unit(carrier2).expect("carrier2");
        assert!(
            u_un.pos.x < px(299, 300).x && u_un.signed_heading_deg().abs() < 2.0,
            "P4CM-004: solo UnloadAt must reverse straight backward (pos={:?}, hdg={})",
            u_un.pos,
            u_un.signed_heading_deg()
        );
    }
}

#[test]
fn p4cm005_nuke_launch_max_range_does_not_steal_unrelated_global_ability_range() {
    let mut w = flat_core_world(9409, TerrainKind::IndustrialFloor, FogMode::None);
    // Verify the global registry still contains stock `core:launch_nuke` (range = 9,999 px).
    assert!(
        w.registry()
            .abilities
            .iter()
            .any(|ab| ab.effect_kind() == rw_types::AbilityEffect::LaunchNuke
                && ab.range > Fixed::from_int(100)),
        "setup sanity: stock core:launch_nuke must exist in global registry"
    );

    // Configure a custom tactical silo (using `land_factory_t1` which has NO `LaunchNuke` ability
    // of its own) with `nuke_spec` and `max_attack_range_px_bits = 1,500 px` (75 tiles).
    let stock_silo_ty = w
        .registry()
        .unit_by_code_name("nuke_launcher")
        .expect("nuke_launcher")
        .id;
    let nuke_spec = w.unit_profile(stock_silo_ty).nuke_spec;
    assert!(nuke_spec.is_some());

    let custom_silo_ty = w
        .registry()
        .unit_by_code_name("land_factory_t1")
        .expect("land_factory_t1")
        .id;
    let mut prof = w.unit_profile(custom_silo_ty).clone();
    prof.nuke_spec = nuke_spec;
    prof.max_attack_range_px_bits = Some(1_500.0_f32.to_bits());
    w.set_unit_profile(custom_silo_ty, prof);

    let silo = w
        .spawn_unit(TeamId(0), custom_silo_ty, Vec2Fx::from_ints(5, 40))
        .expect("spawn custom silo");
    w.unit_mut(silo).expect("silo").stored_nukes = 2;

    // 50 tiles (1,000 px <= 1,500 px): MUST succeed.
    let in_range_target = Vec2Fx::from_ints(55, 40);
    // 70 tiles on a 200-wide map? Wait: 80-wide map -> diagonal from (5, 5) to (79, 79) is
    // ~104.6 tiles = 2,093 px > 1,500 px and < 9,999 px!
    w.unit_mut(silo).expect("silo").pos = Vec2Fx::from_ints(5, 5);
    let out_of_range_target = Vec2Fx::from_ints(79, 79); // ~2,093 px > 1,500 px, < 9,999 px

    // Out-of-range launch MUST be rejected (must NOT steal 9,999 px from `core:launch_nuke`).
    let _ = w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::LaunchNuke {
            silo,
            target: out_of_range_target,
        },
    }]);
    assert_eq!(
        w.unit(silo).expect("silo").stored_nukes,
        2,
        "P4CM-005: custom tactical silo (1500 px) must reject target at ~2093 px instead of stealing 9999 px from unrelated global LaunchNuke ability"
    );
    assert!(
        w.unit(silo).expect("silo").pending_nuke_launch.is_none(),
        "P4CM-005: rejected out-of-range launch must not schedule pending_nuke_launch"
    );

    // In-range launch (50 tiles = 1,000 px <= 1,500 px) MUST succeed.
    let _ = w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::LaunchNuke {
            silo,
            target: Vec2Fx::from_ints(55, 5),
        },
    }]);
    assert_eq!(
        w.unit(silo).expect("silo").stored_nukes,
        1,
        "P4CM-005: custom tactical silo must accept in-range launch at 1000 px <= 1500 px"
    );
    let _ = in_range_target;
}

#[test]
fn p4cm006_attack_submarine_auto_surface_syncs_vertical_flight_across_water_reentry() {
    let mut map = MapData::new(48, 48, TerrainKind::IndustrialFloor);
    for y in 0..48_i32 {
        for x in 0..20_i32 {
            let _ = map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater);
        }
    }
    let mut w = SimWorld::with_world(
        map,
        core_registry(),
        9410,
        2,
        skirmish_cfg(9410, "p4cm006", FogMode::None),
    );
    let sub = spawn_core(&mut w, 0, "attack_submarine", Vec2Fx::from_ints(16, 20));
    let _ = w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::SetSubmerged {
            units: vec![sub],
            submerged: true,
        },
    }]);
    w.step_ticks(120);
    let dived = w.unit(sub).expect("sub");
    assert!(
        dived.is_submerged && dived.submerge_depth < Fixed::from_int(-5),
        "setup sanity: attack_submarine must dive deep underwater (depth={:?})",
        dived.submerge_depth
    );

    // Push onto dry land so `auto_surfaced` triggers.
    {
        let u = w.unit_mut(sub).expect("sub");
        u.pos = Vec2Fx::from_ints(24, 20);
        u.prev_pos = u.pos;
    }
    w.step_ticks(1);
    let surfaced = w.unit(sub).expect("sub");
    assert!(
        !surfaced.is_submerged
            && !surfaced.submerge_target
            && surfaced.submerge_depth == Fixed::ONE,
        "auto_surfaced must surface attack_submarine on dry land"
    );

    // Re-enter water: `vertical_flight` must have been synchronized to +1.0 so the submarine
    // stays surfaced instead of snapping back to stale underwater depth.
    {
        let u = w.unit_mut(sub).expect("sub");
        u.pos = Vec2Fx::from_ints(16, 20);
        u.prev_pos = u.pos;
    }
    w.step_ticks(5);
    let reentry = w.unit(sub).expect("sub");
    assert!(
        !reentry.is_submerged && reentry.submerge_depth >= Fixed::ZERO,
        "P4CM-006: surfaced attack_submarine re-entering water must stay surfaced (is_submerged={}, depth={:?})",
        reentry.is_submerged,
        reentry.submerge_depth
    );
}

#[test]
fn p4cm007_sourceless_sandbox_drop_nuke_intercepted_by_same_team_anti_nuke() {
    let mut w = flat_core_world(9411, TerrainKind::IndustrialFloor, FogMode::None);
    let anti = spawn_core(&mut w, 0, "anti_nuke_defense", Vec2Fx::from_ints(20, 20));
    w.unit_mut(anti).expect("anti").stored_anti_nukes = 2;

    // 1. Sourceless `SandboxDropNuke` attributed to Team 0 MUST be intercepted by Team 0's own Anti-Nuke.
    let _ = w.step(&[SimCommand::SandboxDropNuke {
        pos: Vec2Fx::from_ints(22, 20),
        team: TeamId(0),
    }]);
    let mut intercepted = false;
    for _ in 0..300 {
        let ev = w.step(&[]);
        if !ev.intercepts.is_empty() {
            intercepted = true;
            break;
        }
    }
    assert!(
        intercepted,
        "P4CM-007: sourceless SandboxDropNuke must be intercepted by same-team Anti-Nuke launcher"
    );
    assert_eq!(
        w.unit(anti).expect("anti").stored_anti_nukes,
        1,
        "P4CM-007: Anti-Nuke launcher must expend 1 interceptor on sourceless SandboxDropNuke"
    );

    // 2. Contrast: real Team 0 silo launch whose silo is destroyed mid-flight retains `p.team == Team 0`
    // and must NOT be intercepted by Team 0's own Anti-Nuke launcher.
    let silo = spawn_core(&mut w, 0, "nuke_launcher", Vec2Fx::from_ints(45, 20));
    w.unit_mut(silo).expect("silo").stored_nukes = 1;
    let _ = w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::LaunchNuke {
            silo,
            target: Vec2Fx::from_ints(22, 20),
        },
    }]);
    // Wait for the warhead projectile to spawn (after silo launch windup), then destroy the
    // launching silo mid-flight.
    for _ in 0..360 {
        w.step_ticks(1);
        if w.projectiles()
            .dense_slice()
            .iter()
            .any(|p| p.kind == ProjectileKind::Nuke)
        {
            break;
        }
    }
    assert!(
        w.projectiles()
            .dense_slice()
            .iter()
            .any(|p| p.kind == ProjectileKind::Nuke),
        "setup sanity: real nuke launcher must spawn a Nuke projectile"
    );
    let _ = w.step(&[SimCommand::SandboxDestroyUnit { unit: silo }]);
    let mut friendly_intercepted = false;
    for _ in 0..500 {
        let ev = w.step(&[]);
        if !ev.intercepts.is_empty() {
            friendly_intercepted = true;
            break;
        }
        if !ev.nuke_detonations.is_empty() {
            break;
        }
    }
    assert!(
        !friendly_intercepted && w.unit(anti).is_none_or(|a| a.stored_anti_nukes == 1),
        "P4CM-007: destroyed real Team 0 silo's warhead must still respect p.team and never be intercepted by friendly Anti-Nuke"
    );
}
