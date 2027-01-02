//! Regression tests for Batch C2 visibility, fog, and starting-setup parity findings
//! (`V01`–`V12`, `V14`, `P02`, `P05`, `P10`, `P11`, `P28`).

#![allow(clippy::expect_used, clippy::unwrap_used, clippy::too_many_lines)]

use std::path::Path;
use std::sync::Arc;

use rw_sim::fog::{FogState, UnitVisibility};
use rw_sim::{
    MapData, SimCommand, SimWorld, default_cyberpunk_registry, is_projectile_visible_in_snapshot,
    unit_ids,
};
use rw_types::{
    AngleFx, Fixed, FogMode, MatchConfig, PlayerCommand, PlayerControl, PlayerId, PlayerSlot,
    ProjectileId, ProjectileKind, StartingUnitsPreset, TeamId, TerrainKind, TilePos, Vec2Fx,
    WeaponId,
};

fn load_core_registry() -> Arc<rw_types::BakedRegistry> {
    Arc::clone(crate::common::core_registry())
}

#[test]
fn v01_reveal_on_fire_defaults_off_and_supports_explicit_opt_in() {
    let reg = load_core_registry();
    let arty_ty = reg.unit_by_code_name("artillery_turret_t2").unwrap().id;
    let fac_ty = reg.unit_by_code_name("land_factory_t1").unwrap().id;

    let mut cfg = MatchConfig::default_skirmish(101, "v01_stock_default");
    cfg.set_fog_mode(rw_types::FogMode::Los);
    cfg.fog_mode = Some(FogMode::Los);
    cfg.elevation_tactics = false;
    let mut world = SimWorld::with_world(
        MapData::flat_industrial(160, 160),
        Arc::clone(&reg),
        101,
        2,
        cfg.clone(),
    );
    assert!(!world.reveal_on_fire());

    let arty = world
        .spawn_unit(TeamId(0), arty_ty, Vec2Fx::from_ints(75, 60))
        .unwrap();
    let _fac = world
        .spawn_unit(TeamId(1), fac_ty, Vec2Fx::from_ints(90, 60))
        .unwrap();
    let mut fired = false;
    for _ in 0..120 {
        let ev = world.step(&[]);
        if ev.shots.iter().any(|s| s.shooter == arty) {
            fired = true;
            assert_eq!(
                world.unit_visibility(TeamId(1), arty),
                UnitVisibility::Hidden,
                "V01 stock default must keep firing attacker hidden in fog"
            );
            break;
        }
    }
    assert!(fired, "T2 artillery must fire at enemy factory");

    let mut opt_world = SimWorld::with_world(MapData::flat_industrial(160, 160), reg, 101, 2, cfg);
    opt_world.set_reveal_on_fire(true);
    let arty2 = opt_world
        .spawn_unit(TeamId(0), arty_ty, Vec2Fx::from_ints(75, 60))
        .unwrap();
    let _fac2 = opt_world
        .spawn_unit(TeamId(1), fac_ty, Vec2Fx::from_ints(90, 60))
        .unwrap();
    let mut revealed_on_fire = false;
    for _ in 0..120 {
        let ev = opt_world.step(&[]);
        if ev.shots.iter().any(|s| s.shooter == arty2) {
            revealed_on_fire =
                opt_world.unit_visibility(TeamId(1), arty2) == UnitVisibility::Visible;
            break;
        }
    }
    assert!(
        revealed_on_fire,
        "V01 opt-in reveal_on_fire=true must reveal non-stealth shooter"
    );
}

#[test]
fn v02_passive_targeting_defaults_to_weapon_reach_with_opt_in_sight_gate() {
    let reg = load_core_registry();
    let exp_tank_ty = reg.unit_by_code_name("experimental_tank").unwrap().id;
    let fac_ty = reg.unit_by_code_name("land_factory_t1").unwrap().id;

    let mut cfg = MatchConfig::default_skirmish(102, "v02_passive");
    cfg.set_fog_mode(rw_types::FogMode::Los);
    cfg.fog_mode = Some(FogMode::Los);
    cfg.elevation_tactics = false;

    let mut stock = SimWorld::with_world(
        MapData::flat_industrial(128, 128),
        Arc::clone(&reg),
        102,
        2,
        cfg.clone(),
    );
    assert!(!stock.passive_requires_sight());
    let _attacker = stock
        .spawn_unit(TeamId(0), exp_tank_ty, Vec2Fx::from_ints(40, 60))
        .unwrap();
    let target = stock
        .spawn_unit(TeamId(1), fac_ty, Vec2Fx::from_ints(55, 60))
        .unwrap();
    let max_hp = stock.unit(target).unwrap().hp;
    stock.step_ticks(300);
    assert!(
        stock.unit(target).unwrap().hp < max_hp,
        "V02 stock default allows autonomous engagement inside weapon reach without terrain sight"
    );

    let mut sight_gated =
        SimWorld::with_world(MapData::flat_industrial(128, 128), reg, 102, 2, cfg);
    sight_gated.set_passive_requires_sight(true);
    let _attacker2 = sight_gated
        .spawn_unit(TeamId(0), exp_tank_ty, Vec2Fx::from_ints(40, 60))
        .unwrap();
    let target2 = sight_gated
        .spawn_unit(TeamId(1), fac_ty, Vec2Fx::from_ints(55, 60))
        .unwrap();
    sight_gated.step_ticks(300);
    assert_eq!(
        sight_gated.unit(target2).unwrap().hp,
        max_hp,
        "V02 opt-in passive_requires_sight=true suppresses fire into unseen fog"
    );
}

#[test]
fn v03_and_v12_binary32_fog_edge_and_unclamped_large_radii() {
    let map = MapData::flat_industrial(256, 256);
    let mut fog = rw_sim::fog::FogOfWar::with_mode(&map, 2, FogMode::Los);

    // V03: R=44 at exact binary32 px(2112, 1436) -> cell (132, 107) is Explored only (byte 9).
    fog.stamp_observer_px(TeamId(0), 2112.0, 1436.0, 44);
    assert_eq!(
        fog.tile_state(TeamId(0), TilePos::new(132, 107)),
        FogState::Explored,
        "V03 binary32 boundary (132,107) at R=44 must be Explored (byte 9), not Visible or Unexplored"
    );

    // V03: R=10 integer origin offsets (7,0),(8,0) Visible; (9,0) Explored; (6,8) Unexplored.
    let mut fog_r10 = rw_sim::fog::FogOfWar::with_mode(&map, 2, FogMode::Los);
    fog_r10.stamp_observer(
        TeamId(0),
        Vec2Fx::from_ints(50, 50),
        Fixed::from_int(10),
        Fixed::ZERO,
        Fixed::ZERO,
    );
    assert_eq!(
        fog_r10.tile_state(TeamId(0), TilePos::new(57, 50)),
        FogState::Visible
    );
    assert_eq!(
        fog_r10.tile_state(TeamId(0), TilePos::new(58, 50)),
        FogState::Visible
    );
    assert_eq!(
        fog_r10.tile_state(TeamId(0), TilePos::new(59, 50)),
        FogState::Explored
    );
    assert_eq!(
        fog_r10.tile_state(TeamId(0), TilePos::new(56, 58)),
        FogState::Unexplored
    );

    // V12: Radius 150 reaches tiles 135 and 147 east (not silently clamped to 128!).
    let mut wide_fog = rw_sim::fog::FogOfWar::with_mode(&map, 2, FogMode::Los);
    wide_fog.stamp_observer(
        TeamId(0),
        Vec2Fx::from_ints(20, 20),
        Fixed::from_int(150),
        Fixed::from_int(140),
        Fixed::from_int(140),
    );
    assert_eq!(
        wide_fog.tile_state(TeamId(0), TilePos::new(155, 20)),
        FogState::Visible,
        "V12 sight radius 150 must cover offset +135"
    );
    assert_eq!(
        wide_fog.tile_state(TeamId(0), TilePos::new(167, 20)),
        FogState::Visible,
        "V12 sight radius 150 must cover offset +147 (R-3)"
    );
    assert!(
        wide_fog.is_tile_radar_covered(TeamId(0), TilePos::new(155, 20)),
        "V12 radar radius 140 must cover offset +135"
    );
    assert!(
        wide_fog.is_tile_stealth_detected(TeamId(0), TilePos::new(155, 20)),
        "V12 stealth detect radius 140 must cover offset +135"
    );
}

#[test]
fn v04_v06_v14_p05_cloak_in_fog_none_independent_detection_and_submerged_sight() {
    let mut base_reg = default_cyberpunk_registry();
    let tank_mut = base_reg
        .units
        .iter_mut()
        .find(|u| u.id == unit_ids::TANK)
        .unwrap();
    tank_mut.traits.is_stealth = Some(true);
    let cloaked_reg = Arc::new(base_reg);
    let reg = Arc::new(default_cyberpunk_registry());

    let mut cfg = MatchConfig::default_skirmish(104, "v04_none_cloak");
    cfg.set_fog_mode(rw_types::FogMode::None);
    cfg.fog_mode = Some(FogMode::None);
    let mut world =
        SimWorld::with_world(MapData::flat_industrial(64, 64), cloaked_reg, 104, 2, cfg);
    let shooter = world
        .spawn_unit(TeamId(1), unit_ids::TANK, Vec2Fx::from_ints(30, 30))
        .unwrap();
    world.step_tick();

    let snap = world.snapshot();
    let fog0 = snap.fog.iter().find(|f| f.team == TeamId(0)).unwrap();
    assert!(!fog0.explicit_reveal_all);
    let proj = rw_sim::ProjectileSnapshot {
        creation_seq: 1,
        apex_reached: false,
        id: ProjectileId::new(1, 1),
        weapon_id: WeaponId(0),
        kind: ProjectileKind::Ballistic,
        team: TeamId(1),
        source: shooter,
        source_stealth: true,
        source_submerged: false,
        source_pos: Vec2Fx::from_ints(30, 30),
        pos: Vec2Fx::from_ints(20, 30),
        prev_pos: Vec2Fx::from_ints(21, 30),
        vel: Vec2Fx::from_ints(-1, 0),
        target_pos: Vec2Fx::from_ints(10, 30),
        splash_radius: Fixed::ZERO,
    };
    assert!(
        !world.is_projectile_visible(TeamId(0), &proj, false),
        "V04: FogMode::None must still hide cloaked shooter projectile without detector"
    );
    assert!(
        !is_projectile_visible_in_snapshot(&snap, Some(fog0), TeamId(0), &proj),
        "V04: snapshot visibility in FogMode::None must hide cloaked shooter projectile"
    );

    // P05 + V14 + V06: submerged non-stealth unit is Visible in direct sight;
    // paused sandbox reveal_all suppression still hides fogged enemy.
    let mut fog_cfg = MatchConfig::default_skirmish(105, "v14_p05");
    fog_cfg.set_fog_mode(rw_types::FogMode::Los);
    fog_cfg.fog_mode = Some(FogMode::Los);
    let mut fworld = SimWorld::with_world(
        MapData::new(64, 64, TerrainKind::DeepWater),
        reg,
        105,
        2,
        fog_cfg,
    );
    let _observer = fworld
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(10, 10))
        .unwrap();
    let sub = fworld
        .spawn_unit(TeamId(1), unit_ids::SUBMARINE, Vec2Fx::from_ints(14, 10))
        .unwrap();
    let far_enemy = fworld
        .spawn_unit(TeamId(1), unit_ids::TANK, Vec2Fx::from_ints(50, 50))
        .unwrap();
    fworld.step_tick();

    assert_eq!(
        fworld.unit_visibility(TeamId(0), sub),
        UnitVisibility::Visible,
        "P05: submerged non-stealth sub inside direct sight must be Visible without detector"
    );
    let _ = fworld.step(&[SimCommand::SandboxRevealFog {
        team: TeamId(0),
        enabled: true,
    }]);
    assert_eq!(
        fworld.unit_visibility(TeamId(0), far_enemy),
        UnitVisibility::Visible
    );
    assert_eq!(
        fworld.unit_visibility_ignoring_reveal_all(TeamId(0), far_enemy),
        UnitVisibility::Hidden,
        "V06: unit_visibility_ignoring_reveal_all hides fogged enemy during paused sandbox toggle"
    );
}

#[test]
fn v09_visibly_destroyed_building_does_not_return_as_ghost_on_los_reset() {
    let reg = Arc::new(default_cyberpunk_registry());
    let mut cfg = MatchConfig::default_skirmish(109, "v09_ghost");
    cfg.set_fog_mode(rw_types::FogMode::Los);
    cfg.fog_mode = Some(FogMode::Los);
    cfg.elevation_tactics = false;
    let mut world = SimWorld::with_world(MapData::flat_industrial(64, 64), reg, 109, 2, cfg);

    let scout = world
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(20, 20))
        .unwrap();
    let fac = world
        .spawn_unit(TeamId(1), unit_ids::LAND_FACTORY, Vec2Fx::from_ints(24, 20))
        .unwrap();
    world.step_ticks(2);
    assert_eq!(world.fog().remembered_structures(TeamId(0)).count(), 1);

    let _ = world.step(&[SimCommand::SandboxDestroyUnit { unit: scout }]);
    world.step_ticks(105);
    assert_eq!(
        world.fog().tile_state(TeamId(0), TilePos::new(24, 20)),
        FogState::Visible,
        "retained sight keeps tile visible prior to LOS reset"
    );
    let _ = world.step(&[SimCommand::SandboxDestroyUnit { unit: fac }]);
    world.step_ticks(10);
    assert_eq!(
        world.fog().remembered_structures(TeamId(0)).count(),
        0,
        "V09: building destroyed while still visible must not return as ghost after LOS reset"
    );
}

#[test]
fn v11_blink_leaves_radius15_360_tick_revealer_at_origin() {
    let reg = load_core_registry();
    let spider_ty = reg.unit_by_code_name("modular_spider").unwrap().id;
    let install_blink = reg
        .abilities
        .iter()
        .find(|a| a.code_name.ends_with("modular_install_blink"))
        .unwrap()
        .id;
    let blink_ab = reg
        .abilities
        .iter()
        .find(|a| a.code_name.ends_with("modular_blink"))
        .unwrap()
        .id;

    let mut cfg = MatchConfig::default_skirmish(111, "v11_blink");
    cfg.set_fog_mode(rw_types::FogMode::Los);
    cfg.fog_mode = Some(FogMode::Los);
    cfg.elevation_tactics = false;
    cfg.starting_credits = 50_000;
    let mut world = SimWorld::with_world(MapData::flat_industrial(128, 128), reg, 111, 2, cfg);

    let origin = Vec2Fx::from_ints(20, 60);
    let landing = Vec2Fx::from_ints(50, 60);
    let spider = world.spawn_unit(TeamId(0), spider_ty, origin).unwrap();
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![spider],
            ability: install_blink,
            target_point: None,
            target_unit: None,
        },
    }]);
    world.step_ticks(1_050);

    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![spider],
            ability: blink_ab,
            target_point: Some(landing),
            target_unit: None,
        },
    }]);
    let mut blink_tick = None;
    for _ in 0..250 {
        world.step_tick();
        if world.unit(spider).unwrap().pos == landing {
            blink_tick = Some(world.tick());
            break;
        }
    }
    assert!(blink_tick.is_some(), "Modular Spider must complete Blink");
    assert!(
        world.fog().has_any_temp_area_reveals(),
        "V11: Blink completion must create a temporary fog revealer at firing origin"
    );

    world.step_ticks(300);
    assert_eq!(
        world.fog().tile_state(TeamId(0), TilePos::new(20, 60)),
        FogState::Visible,
        "V11: origin must remain visible across LOS reset while 360-tick revealer is active"
    );
    world.step_ticks(65);
    assert!(
        !world.fog().has_any_temp_area_reveals(),
        "V11: temporary origin revealer must expire after 360 ticks"
    );
}

#[test]
fn p02_p10_p11_p28_starting_validation_drop_and_small_army_offsets() {
    let reg = load_core_registry();
    let maps_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../maps");
    let mk_slot = |idx: u8, control: PlayerControl, name: &str| PlayerSlot {
        id: PlayerId(idx),
        team: TeamId(idx),
        name: String::from(name),
        control,
        color_index: idx,
    };

    // P02: 3 active seats on 2-player Central Atoll must be rejected before creation.
    let central_atoll = rw_sim::tmx::load_tmx_map(&maps_dir.join("central_atoll.tmx"))
        .expect("load central_atoll.tmx")
        .map;
    let mut cfg3 = MatchConfig::default_skirmish(202, "central_atoll");
    cfg3.players = vec![
        mk_slot(0, PlayerControl::Human, "P0"),
        mk_slot(1, PlayerControl::Ai, "P1"),
        mk_slot(2, PlayerControl::Ai, "P2"),
    ];
    let w3 = SimWorld::with_world(central_atoll.clone(), Arc::clone(&reg), 202, 3, cfg3);
    assert!(
        w3.validate_starting_setup(w3.config().players.as_slice(), None)
            .is_err(),
        "P02: 3 active seats on 2-spawn Central Atoll must fail validation"
    );
    assert!(
        w3.plan_match_starting_unit_commands(None).is_err(),
        "P02: plan_match_starting_unit_commands must not invent fallback spawns"
    );

    // P02: 2 active + 1 observer passes; mode_max=1 rejects 2 active.
    let mut cfg_obs = MatchConfig::default_skirmish(203, "central_atoll");
    cfg_obs.players = vec![
        mk_slot(0, PlayerControl::Human, "P0"),
        mk_slot(1, PlayerControl::Ai, "P1"),
        mk_slot(2, PlayerControl::Observer, "Spec"),
    ];
    let w_obs = SimWorld::with_world(central_atoll, Arc::clone(&reg), 203, 3, cfg_obs);
    assert!(
        w_obs
            .validate_starting_setup(w_obs.config().players.as_slice(), Some(2))
            .is_ok(),
        "P02: 2 active seats + observer must pass"
    );
    assert!(
        w_obs
            .validate_starting_setup(w_obs.config().players.as_slice(), Some(1))
            .is_err(),
        "P02: mode max=1 must reject 2 active seats"
    );

    // P10: Opted-in starting presets drop from 170 px (8.5 t) facing 90 deg; Support Hovertank starts at 0.
    let mut cfg_p10 = MatchConfig::default_skirmish(210, "p10_drop");
    cfg_p10.starting_units = StartingUnitsPreset::ModularSpider;
    cfg_p10
        .player_starting_units
        .insert(1, StartingUnitsPreset::SupportHovertank);
    let mut flat = MapData::flat_industrial(64, 64);
    flat.spawns = vec![TilePos::new(12, 12), TilePos::new(50, 50)];
    let mut wp10 = SimWorld::with_world(flat, Arc::clone(&reg), 210, 2, cfg_p10);
    wp10.spawn_match_starting_units().unwrap();
    let spider = wp10
        .units()
        .dense_slice()
        .iter()
        .find(|u| u.team == TeamId(0))
        .unwrap();
    assert_eq!(spider.heading, AngleFx::QUARTER_TURN);
    assert_eq!(spider.altitude, Fixed::from_ratio(17, 2));
    let hover = wp10
        .units()
        .dense_slice()
        .iter()
        .find(|u| u.team == TeamId(1))
        .unwrap();
    assert_eq!(hover.heading, AngleFx::QUARTER_TURN);
    assert_eq!(hover.altitude, Fixed::ZERO);

    // P11: SmallArmy on Lava Bio-grid preserves exact non-overlapping Heavy Tank offsets.
    let lava = rw_sim::tmx::load_tmx_map(&maps_dir.join("lava_bio_grid.tmx"))
        .expect("load lava_bio_grid.tmx")
        .map;
    let mut cfg_p11 = MatchConfig::default_skirmish(211, "lava_bio_grid");
    cfg_p11.starting_units = StartingUnitsPreset::SmallArmy;
    let wp11 = SimWorld::with_world(lava, Arc::clone(&reg), 211, 2, cfg_p11);
    let cmds = wp11.plan_match_starting_unit_commands(None).unwrap();
    let ht_ty = reg.unit_by_code_name("heavy_tank").unwrap().id;
    let t0_hts: Vec<Vec2Fx> = cmds
        .iter()
        .filter_map(|c| match *c {
            SimCommand::SandboxSpawnUnit {
                team,
                unit_type,
                pos,
                ..
            } if team == TeamId(0) && unit_type == ht_ty => Some(pos),
            _ => None,
        })
        .collect();
    assert_eq!(t0_hts.len(), 3);
    assert_ne!(
        t0_hts[0], t0_hts[1],
        "P11: Heavy Tanks must not collapse to same point"
    );
    assert_ne!(
        t0_hts[1], t0_hts[2],
        "P11: Heavy Tanks must not collapse to same point"
    );
    assert_ne!(
        t0_hts[0], t0_hts[2],
        "P11: Heavy Tanks must not collapse to same point"
    );

    // P28: Land HQ placed on deep water fails validate_starting_setup.
    let mut bad_map = MapData::new(32, 32, TerrainKind::DeepWater);
    bad_map.spawns = vec![TilePos::new(6, 6), TilePos::new(24, 24)];
    let w_bad = SimWorld::with_world(
        bad_map,
        reg,
        228,
        2,
        MatchConfig::default_skirmish(228, "bad_water_hq"),
    );
    assert!(
        w_bad
            .validate_starting_setup(w_bad.config().players.as_slice(), None)
            .is_err(),
        "P28: land HQ on deep water must fail starting validation"
    );
}
