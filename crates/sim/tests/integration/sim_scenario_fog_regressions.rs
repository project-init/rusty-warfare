//! Simulation scenario, fog-of-war, snapshot round-trip, danger-map, and limb regression suite.

#![forbid(unsafe_code)]
#![expect(
    clippy::expect_used,
    clippy::unwrap_used,
    reason = "integration regression fixtures expect valid core prototypes, maps, and handles"
)]

use std::path::{Path, PathBuf};
use std::sync::Arc;

use rw_sim::{
    FogState, MapData, MapScenario, PathingEngine, ScenarioAiDifficulty, SimCommand, SimWorld,
    UnitVisibility, default_cyberpunk_registry,
    map::{
        AuthoredStartingUnit, AuthoredUnitMeta, ScenarioRect, ScenarioTeamInfo, ScenarioTriggerDef,
        ScenarioTriggerKind,
    },
    tmx::load_tmx_map,
    unit_ids,
};
use rw_types::{
    Fixed, FogMode, MatchConfig, MoveDomain, OrderId, PlayerCommand, PlayerControl, PlayerId,
    PlayerSlot, RoutePolicy, StampedCommand, Stance, TeamId, TerrainKind, Tick, TilePos, UnitId,
    UnitTypeId, Vec2Fx,
};

use crate::common::core_registry;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("repo root")
}

fn core_type(slug: &str) -> UnitTypeId {
    core_registry()
        .unit_by_code_name(slug)
        .expect("missing core unit")
        .id
}

fn mk_slot(id: u8, team: u8, control: PlayerControl, name: &str) -> PlayerSlot {
    PlayerSlot {
        id: PlayerId(id),
        team: TeamId(team),
        name: name.to_owned(),
        control,
        color_index: id % 10,
    }
}

fn single_human_cfg(seed: u64, map_id: &str) -> MatchConfig {
    let mut cfg = MatchConfig::default_skirmish(seed, map_id);
    cfg.players = vec![mk_slot(0, 0, PlayerControl::Human, "Commander")];
    cfg
}

fn spawn_owned(
    w: &mut SimWorld,
    team: TeamId,
    owner: PlayerId,
    ty: UnitTypeId,
    pos: Vec2Fx,
) -> UnitId {
    let id = if team == rw_sim::world::NEUTRAL_TEAM {
        w.spawn_unit(team, ty, pos).unwrap()
    } else {
        w.spawn_unit_for_player(owner, ty, pos).unwrap()
    };
    assert_eq!(w.unit(id).unwrap().team, team);
    assert_eq!(w.unit(id).unwrap().owner, owner);
    id
}

// ============================================================================
// Dial multi-source shoreline differential parity vs BinaryHeap
// ============================================================================

#[test]
fn dial_matches_heap_across_shoreline_and_disconnected_islands() {
    // 1. Exact 16x16 shoreline fixture: flat land x < 8, DeepWater x >= 8, goal (9, 8).
    let mut shore_map = MapData::flat_industrial(16, 16);
    for y in 0..16 {
        for x in 8..16 {
            shore_map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater);
        }
    }
    let mut engine = PathingEngine::new(&shore_map);
    let goal = TilePos::new(9, 8);
    let mut mismatches = 0_usize;
    for y in 0..16 {
        for x in 0..8 {
            let pos = Vec2Fx::new(
                Fixed::from_int(x) + Fixed::HALF,
                Fixed::from_int(y) + Fixed::HALF,
            );
            let direct =
                engine.sample_velocity(MoveDomain::Land, TeamId(0), pos, goal, RoutePolicy::Direct);
            let heap = engine.sample_velocity(
                MoveDomain::Land,
                TeamId(0),
                pos,
                goal,
                RoutePolicy::SafeFlank,
            );
            if direct != heap {
                mismatches += 1;
            }
            if heap != Vec2Fx::ZERO {
                assert_ne!(
                    direct,
                    Vec2Fx::ZERO,
                    "land tile ({x}, {y}) must steer toward shoreline whenever heap gives movement"
                );
            }
        }
    }
    assert_eq!(
        mismatches, 0,
        "Direct (Dial) must have 0/128 mismatches vs SafeFlank (BinaryHeap)"
    );
    let at_6_0 = engine.sample_velocity(
        MoveDomain::Land,
        TeamId(0),
        Vec2Fx::new(Fixed::from_int(6) + Fixed::HALF, Fixed::HALF),
        goal,
        RoutePolicy::Direct,
    );
    assert!(
        at_6_0.y > Fixed::ZERO,
        "tile (6, 0) must steer south toward goal (9, 8), got {at_6_0:?}"
    );

    // 2. Disconnected shores: two separated land islands flanking a deep water channel,
    // plus an impassable goal far into deep water (seed costs spanning > 32 bucket wraps).
    let mut islands = MapData::new(24, 24, TerrainKind::DeepWater);
    for y in 2..22 {
        for x in 1..6 {
            islands.set_tile(TilePos::new(x, y), TerrainKind::IndustrialFloor);
        }
        for x in 18..23 {
            islands.set_tile(TilePos::new(x, y), TerrainKind::IndustrialFloor);
        }
    }
    // Add non-zero extra_move_cost (<= 16) on part of the west island to stress Dial step costs.
    islands.extra_move_cost = vec![0; 24 * 24];
    for y in 8_usize..16 {
        for x in 1_usize..6 {
            islands.extra_move_cost[y * 24 + x] = 12;
        }
    }
    let mut island_engine = PathingEngine::new(&islands);
    let channel_goal = TilePos::new(11, 12);
    let mut island_mismatches = 0_usize;
    for y in 2..22 {
        for x in (1..6).chain(18..23) {
            let pos = Vec2Fx::new(
                Fixed::from_int(x) + Fixed::HALF,
                Fixed::from_int(y) + Fixed::HALF,
            );
            let direct = island_engine.sample_velocity(
                MoveDomain::Land,
                TeamId(0),
                pos,
                channel_goal,
                RoutePolicy::Direct,
            );
            let heap = island_engine.sample_velocity(
                MoveDomain::Land,
                TeamId(0),
                pos,
                channel_goal,
                RoutePolicy::SafeFlank,
            );
            if direct != heap {
                island_mismatches += 1;
            }
        }
    }
    assert_eq!(
        island_mismatches, 0,
        "disconnected shores with unequal multi-wrap seed costs must have 0 mismatches"
    );
}

// ============================================================================
// Mission 10 submerged Nautilus identical across direct & recorded spawns
// ============================================================================

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies Mission 10 Nautilus submerged parity across direct and recorded spawns through tick 281 plus synthetic metadata"
)]
fn mission_10_nautilus_submerged_direct_vs_recorded_through_tick_281() {
    let m10_path = repo_root().join("maps/campaign/campaign_m10_carrier_group.tmx");
    let map = load_tmx_map(&m10_path)
        .expect("load campaign_m10_carrier_group.tmx")
        .map;
    let reg = Arc::clone(core_registry());
    let nautilus_id = core_type("nautilus");

    // Path A: direct spawn helper then step 281 ticks.
    let cfg_a = single_human_cfg(0xA004, "campaign_m10_carrier_group");
    let mut direct_w = SimWorld::with_world(map.clone(), Arc::clone(&reg), cfg_a.seed, 4, cfg_a);
    direct_w
        .spawn_match_starting_units()
        .expect("direct spawn on Mission 10");

    // Path B: planned SandboxSpawnUnit commands stepped on Tick(0) (live/recorded path).
    let cfg_b = single_human_cfg(0xA004, "campaign_m10_carrier_group");
    let mut recorded_w = SimWorld::with_world(map, reg, cfg_b.seed, 4, cfg_b);
    let planned = recorded_w
        .plan_match_starting_unit_commands(None)
        .expect("plan starting commands on Mission 10");

    let _ = direct_w.step(&[]);
    let _ = recorded_w.step(&planned);

    let find_nautilus_near = |w: &SimWorld, tx: f32, ty: f32| {
        w.units()
            .dense_slice()
            .iter()
            .filter(|u| u.unit_type == nautilus_id)
            .find(|u| {
                let dx = (u.pos.x.to_f32() - tx).abs();
                let dy = (u.pos.y.to_f32() - ty).abs();
                dx < 1.5 && dy < 1.5
            })
            .cloned()
    };

    // Verify at Tick(1) after initial step.
    for (label, w) in [("direct", &direct_w), ("recorded", &recorded_w)] {
        let sub_naut = find_nautilus_near(w, 204.5, 21.5)
            .unwrap_or_else(|| panic!("{label}: missing Nautilus near (204.5, 21.5) at tick 1"));
        assert!(
            sub_naut.is_submerged,
            "({label} tick 1): Nautilus at (204.5, 21.5) must be submerged"
        );
        let surf_naut = find_nautilus_near(w, 224.5, 30.5)
            .unwrap_or_else(|| panic!("{label}: missing Nautilus near (224.5, 30.5) at tick 1"));
        assert!(
            !surf_naut.is_submerged,
            "({label} tick 1): Nautilus at (224.5, 30.5) must be surfaced"
        );
    }

    // Advance both worlds to Tick(281) and verify parity persists.
    direct_w.step_ticks(280);
    recorded_w.step_ticks(280);
    assert_eq!(direct_w.tick(), Tick(281));
    assert_eq!(recorded_w.tick(), Tick(281));

    for (label, w) in [("direct", &direct_w), ("recorded", &recorded_w)] {
        let sub_naut = find_nautilus_near(w, 204.5, 21.5)
            .unwrap_or_else(|| panic!("{label}: missing Nautilus near (204.5, 21.5) at tick 281"));
        assert!(
            sub_naut.is_submerged,
            "({label} tick 281): Nautilus at (204.5, 21.5) must remain submerged"
        );
        let surf_naut = find_nautilus_near(w, 224.5, 30.5)
            .unwrap_or_else(|| panic!("{label}: missing Nautilus near (224.5, 30.5) at tick 281"));
        assert!(
            !surf_naut.is_submerged,
            "({label} tick 281): Nautilus at (224.5, 30.5) must remain surfaced"
        );
    }

    // Also verify `initial_deployed`, `initial_landed`, and `rotation_deg` match between direct & recorded.
    let mut synth = MapData::flat_industrial(32, 32);
    synth.scenario = Some(MapScenario {
        map_type: Some(String::from("mission")),
        win_condition: Some(String::from("none")),
        lose_condition: Some(String::from("none")),
        ..MapScenario::default()
    });
    synth.authored_starting_units = vec![
        AuthoredStartingUnit {
            slot: 0,
            unit_type: String::from("tank"),
            tile: TilePos::new(10, 10),
            is_builder_marker: false,
            is_command_center_marker: false,
        },
        AuthoredStartingUnit {
            slot: 0,
            unit_type: String::from("dropship"),
            tile: TilePos::new(14, 10),
            is_builder_marker: false,
            is_command_center_marker: false,
        },
    ];
    synth.authored_unit_meta = vec![
        AuthoredUnitMeta {
            rotation_deg: Some(135),
            source_order: 1,
            ..AuthoredUnitMeta::default()
        },
        AuthoredUnitMeta {
            initial_landed: Some(true),
            rotation_deg: Some(-45),
            source_order: 2,
            ..AuthoredUnitMeta::default()
        },
    ];
    let mut s_dir = SimWorld::with_world(
        synth.clone(),
        Arc::clone(core_registry()),
        77,
        2,
        single_human_cfg(77, "synth_meta"),
    );
    s_dir.spawn_match_starting_units().unwrap();
    let _ = s_dir.step(&[]);

    let mut s_rec = SimWorld::with_world(
        synth,
        Arc::clone(core_registry()),
        77,
        2,
        single_human_cfg(77, "synth_meta"),
    );
    let s_cmds = s_rec.plan_match_starting_unit_commands(None).unwrap();
    let _ = s_rec.step(&s_cmds);

    assert_eq!(s_dir.units().len(), s_rec.units().len());
    for (u_dir, u_rec) in s_dir
        .units()
        .dense_slice()
        .iter()
        .zip(s_rec.units().dense_slice().iter())
    {
        assert_eq!(u_dir.heading, u_rec.heading);
        assert_eq!(u_dir.altitude, u_rec.altitude);
        assert_eq!(u_dir.is_submerged, u_rec.is_submerged);
        assert_eq!(u_dir.is_deployed, u_rec.is_deployed);
    }
}

// ============================================================================
// CombatStateSnapshot preserves tree_edit_log & queued_command_log
// ============================================================================

#[test]
fn combat_snapshot_preserves_world_replay_logs_across_fresh_and_dirty_imports() {
    let map = MapData::flat_industrial(32, 32);
    let reg = Arc::clone(core_registry());
    let cfg = MatchConfig::default_skirmish(0xA006, "snapshot_logs");

    let mut orig = SimWorld::with_world(map.clone(), Arc::clone(&reg), cfg.seed, 2, cfg.clone());
    let _ = orig.spawn_destructible_tree(Vec2Fx::from_ints(12, 14), 1, Some(2));
    orig.queue_command(StampedCommand {
        tick: Tick::ZERO,
        player: PlayerId(0),
        sequence: 1,
        command: PlayerCommand::Surrender,
    })
    .expect("queue tick-0 surrender");
    let _ = orig.step(&[]);

    assert_eq!(orig.tree_edits().len(), 1);
    assert_eq!(orig.queued_command_log().len(), 1);

    let snap = orig.export_combat_state();
    let bytes = postcard::to_stdvec(&snap).expect("encode CombatStateSnapshot");
    let decoded_fresh: rw_sim::CombatStateSnapshot =
        postcard::from_bytes(&bytes).expect("decode CombatStateSnapshot for fresh");
    let decoded_dirty: rw_sim::CombatStateSnapshot =
        postcard::from_bytes(&bytes).expect("decode CombatStateSnapshot for dirty");

    // Import into fresh world.
    let mut fresh = SimWorld::with_world(map.clone(), Arc::clone(&reg), cfg.seed, 2, cfg.clone());
    fresh.import_combat_state(decoded_fresh);
    assert_eq!(fresh.checksums(), orig.checksums());
    assert_eq!(fresh.tree_edits(), orig.tree_edits());
    assert_eq!(fresh.queued_command_log(), orig.queued_command_log());

    // Import into dirty world that already had unrelated tree edits & queued commands.
    let mut dirty = SimWorld::with_world(map, reg, cfg.seed, 2, cfg);
    let _ = dirty.spawn_destructible_tree(Vec2Fx::from_ints(2, 2), 0, None);
    let _ = dirty.spawn_destructible_tree(Vec2Fx::from_ints(4, 4), 2, Some(1));
    dirty
        .queue_command(StampedCommand {
            tick: Tick(5),
            player: PlayerId(1),
            sequence: 99,
            command: PlayerCommand::Surrender,
        })
        .unwrap();
    dirty.import_combat_state(decoded_dirty);
    assert_eq!(dirty.checksums(), orig.checksums());
    assert_eq!(
        dirty.tree_edits(),
        orig.tree_edits(),
        "import must replace dirty destination tree edit log"
    );
    assert_eq!(
        dirty.queued_command_log(),
        orig.queued_command_log(),
        "import must replace dirty destination queued command log"
    );
}

// ============================================================================
// Canonical unit visibility across team & isolated player masks
// ============================================================================

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "exercises full FogMode x stealth x submerged x embarked x ally x reveal_all visibility matrix"
)]
fn unit_visibility_matrix_matches_between_team_and_isolated_player() {
    for fog_mode in [FogMode::None, FogMode::Los, FogMode::Regular] {
        let mut map = MapData::flat_industrial(64, 64);
        map.scenario = Some(MapScenario {
            map_type: Some(String::from("mission")),
            share_fog_with_allies: false,
            win_condition: Some(String::from("none")),
            lose_condition: Some(String::from("none")),
            ..MapScenario::default()
        });
        let mut cfg = MatchConfig::default_skirmish(0xA007, "vis_matrix");
        cfg.fog_mode = Some(fog_mode);
        cfg.elevation_tactics = true;
        cfg.players = vec![
            mk_slot(0, 0, PlayerControl::Human, "P0"),
            mk_slot(1, 0, PlayerControl::Ai, "P1-Ally"),
            mk_slot(2, 1, PlayerControl::Ai, "P2-Enemy"),
        ];
        let mut w = SimWorld::with_world(map, Arc::clone(core_registry()), cfg.seed, 2, cfg);

        // P0 observer at (10, 10) with nearby enemy at (12, 10) (2 tiles away, inside direct sight).
        let _obs_p0 = spawn_owned(
            &mut w,
            TeamId(0),
            PlayerId(0),
            core_type("tank"),
            Vec2Fx::from_ints(10, 10),
        );
        let enemy_near = spawn_owned(
            &mut w,
            TeamId(1),
            PlayerId(2),
            core_type("tank"),
            Vec2Fx::from_ints(12, 10),
        );
        // Isolated ally P1 at (45, 45) with enemy at (47, 45) (far from P0).
        let _obs_p1 = spawn_owned(
            &mut w,
            TeamId(0),
            PlayerId(1),
            core_type("tank"),
            Vec2Fx::from_ints(45, 45),
        );
        let enemy_ally_only = spawn_owned(
            &mut w,
            TeamId(1),
            PlayerId(2),
            core_type("tank"),
            Vec2Fx::from_ints(47, 45),
        );
        // Own P0 unit embarked inside a carrier.
        let carrier = spawn_owned(
            &mut w,
            TeamId(0),
            PlayerId(0),
            core_type("dropship"),
            Vec2Fx::from_ints(10, 12),
        );
        let own_embarked = spawn_owned(
            &mut w,
            TeamId(0),
            PlayerId(0),
            core_type("tank"),
            Vec2Fx::from_ints(10, 12),
        );
        w.unit_mut(own_embarked).unwrap().transported_by = Some(carrier);
        w.unit_mut(carrier).unwrap().passengers.push(own_embarked);

        w.step_ticks(2);

        // 1. Embarked unit is Hidden BEFORE ownership checks under ALL modes.
        assert_eq!(
            w.unit_visibility(TeamId(0), own_embarked),
            UnitVisibility::Hidden
        );
        assert_eq!(
            w.unit_visibility_for_player(PlayerId(0), own_embarked),
            UnitVisibility::Hidden,
            "({fog_mode:?}): own embarked unit must be Hidden"
        );

        // 2. Stealth enemy (no detector): Hidden in ALL fog modes including FogMode::None!
        w.unit_mut(enemy_near).unwrap().is_stealth = true;
        w.unit_mut(enemy_near).unwrap().is_submerged = false;
        assert_eq!(
            w.unit_visibility(TeamId(0), enemy_near),
            UnitVisibility::Hidden,
            "team visibility must hide stealth without detector in {fog_mode:?}"
        );
        assert_eq!(
            w.unit_visibility_for_player(PlayerId(0), enemy_near),
            UnitVisibility::Hidden,
            "isolated player visibility must hide stealth without detector in {fog_mode:?}"
        );

        // 3. Submerged non-stealth enemy inside direct sight: Visible in ALL fog modes!
        w.unit_mut(enemy_near).unwrap().is_stealth = false;
        w.unit_mut(enemy_near).unwrap().is_submerged = true;
        assert_eq!(
            w.unit_visibility(TeamId(0), enemy_near),
            UnitVisibility::Visible
        );
        assert_eq!(
            w.unit_visibility_for_player(PlayerId(0), enemy_near),
            UnitVisibility::Visible,
            "submerged non-stealth sub inside direct sight must be Visible in {fog_mode:?}"
        );

        // 4. Isolated ally sees enemy at (47, 45); P0 does not (in Los/Regular).
        w.unit_mut(enemy_ally_only).unwrap().is_stealth = false;
        w.unit_mut(enemy_ally_only).unwrap().is_submerged = false;
        if fog_mode != FogMode::None {
            assert_eq!(
                w.unit_visibility(TeamId(0), enemy_ally_only),
                UnitVisibility::Visible
            );
            assert_eq!(
                w.unit_visibility_for_player(PlayerId(1), enemy_ally_only),
                UnitVisibility::Visible
            );
            assert_eq!(
                w.unit_visibility_for_player(PlayerId(0), enemy_ally_only),
                UnitVisibility::Hidden,
                "isolated player P0 must not inherit ally P1's sight in {fog_mode:?}"
            );
        }

        // 5. Explicit SandboxRevealFog reveals stealth, while ignoring_reveal_all suppresses it!
        w.unit_mut(enemy_near).unwrap().is_stealth = true;
        w.unit_mut(enemy_near).unwrap().is_submerged = false;
        let _ = w.step(&[SimCommand::SandboxRevealFog {
            team: TeamId(0),
            enabled: true,
        }]);
        assert_eq!(
            w.unit_visibility_for_player(PlayerId(0), enemy_near),
            UnitVisibility::Visible,
            "explicit SandboxRevealFog must reveal stealth"
        );
        assert_eq!(
            w.unit_visibility_for_player_ignoring_reveal_all(PlayerId(0), enemy_near),
            UnitVisibility::Hidden,
            "suppressed Sandbox reveal must hide stealth for isolated player in {fog_mode:?}"
        );
    }
}

// ============================================================================
// Authored showFog & temp reveals persist on isolated player grid
// ============================================================================

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies controlled Los/Regular showFog, temporary reveals, and real Mission 1/2 campaign showFog parity"
)]
fn scripted_show_fog_and_temp_reveals_persist_on_isolated_player_grid() {
    // 1. Controlled distant `showFog` fixture in BOTH `FogMode::Los` and `FogMode::Regular`.
    for fog_mode in [FogMode::Los, FogMode::Regular] {
        let mut map = MapData::flat_industrial(64, 64);
        map.scenario = Some(MapScenario {
            map_type: Some(String::from("mission")),
            share_fog_with_allies: false,
            reveal_tiles: vec![TilePos::new(50, 50)],
            reveal_tile_radii: vec![8],
            win_condition: Some(String::from("none")),
            lose_condition: Some(String::from("none")),
            ..MapScenario::default()
        });
        let mut cfg = MatchConfig::default_skirmish(0xA009, "show_fog_iso");
        cfg.set_fog_mode(rw_types::FogMode::Los);
        cfg.fog_mode = Some(fog_mode);
        cfg.players = vec![
            mk_slot(0, 0, PlayerControl::Human, "P0"),
            mk_slot(1, 0, PlayerControl::Ai, "P1-Ally"),
        ];
        let mut w = SimWorld::with_world(map, Arc::clone(core_registry()), cfg.seed, 2, cfg);
        let _p0 = spawn_owned(
            &mut w,
            TeamId(0),
            PlayerId(0),
            core_type("tank"),
            Vec2Fx::from_ints(5, 5),
        );
        let _p1 = spawn_owned(
            &mut w,
            TeamId(0),
            PlayerId(1),
            core_type("tank"),
            Vec2Fx::from_ints(5, 25),
        );
        let inside = TilePos::new(50, 50);
        let outside = TilePos::new(30, 50);

        // Before sight refresh: inside is Visible on P0, outside is Unexplored.
        assert_eq!(
            w.player_fog_tile_state(PlayerId(0), inside),
            FogState::Visible
        );
        assert_eq!(
            w.player_fog_tile_state(PlayerId(0), outside),
            FogState::Unexplored
        );

        // Step past multiple fog refreshes AND the LOS reset cycle (120 ticks).
        w.step_ticks(120);

        let expected_after = match fog_mode {
            FogMode::Los => FogState::Explored,
            FogMode::Regular | FogMode::None => FogState::Visible,
        };
        assert_eq!(
            w.fog().tile_state(TeamId(0), inside),
            expected_after,
            "team grid after refresh ({fog_mode:?})"
        );
        assert_eq!(
            w.player_fog_tile_state(PlayerId(0), inside),
            expected_after,
            "primary player isolated grid must preserve showFog ({fog_mode:?})"
        );
        assert_eq!(
            w.player_fog_tile_state(PlayerId(0), outside),
            FogState::Unexplored,
            "tiles outside showFog radius must remain Unexplored"
        );
        assert_eq!(
            w.player_fog_tile_state(PlayerId(1), inside),
            FogState::Unexplored,
            "showFog for primary player must not leak onto isolated ally P1"
        );

        // 2. Temporary reveal routed to P0 stays visible on P0 across refreshes and does not leak to P1.
        let temp_tile = TilePos::new(15, 50);
        w.add_temp_area_reveal_for_player(PlayerId(0), Vec2Fx::from_ints(15, 50), 6, 60);
        w.step_ticks(10);
        assert_eq!(
            w.player_fog_tile_state(PlayerId(0), temp_tile),
            FogState::Visible,
            "temp reveal routed to P0 must remain Visible on P0 across refreshes ({fog_mode:?})"
        );
        assert_eq!(
            w.player_fog_tile_state(PlayerId(1), temp_tile),
            FogState::Unexplored,
            "temp reveal routed to P0 must not leak onto isolated ally P1 ({fog_mode:?})"
        );
    }

    // 3. Real campaign maps: Mission 1 & Mission 2 showFog centers stay discovered on P0 after recorded step.
    for map_rel in [
        "maps/campaign/campaign_m01_dividing_river.tmx",
        "maps/campaign/campaign_m02_icy_assault.tmx",
    ] {
        let map = load_tmx_map(&repo_root().join(map_rel))
            .expect("load campaign map")
            .map;
        let reveal_tiles = map
            .scenario
            .as_ref()
            .expect("scenario")
            .reveal_tiles
            .clone();
        assert!(
            !reveal_tiles.is_empty(),
            "{map_rel} must have authored showFog reveal tiles"
        );
        let cfg = single_human_cfg(0xA009, map_rel);
        let mut w = SimWorld::with_world(map, Arc::clone(core_registry()), cfg.seed, 4, cfg);
        let cmds = w.plan_match_starting_unit_commands(None).unwrap();
        let _ = w.step(&cmds);
        w.step_ticks(12);
        for &tile in &reveal_tiles {
            assert_ne!(
                w.fog().tile_state(TeamId(0), tile),
                FogState::Unexplored,
                "{map_rel}: team grid must have reveal tile {tile:?} discovered"
            );
            assert_ne!(
                w.player_fog_tile_state(PlayerId(0), tile),
                FogState::Unexplored,
                "({map_rel}): primary player isolated grid must keep reveal tile {tile:?} discovered"
            );
        }
    }
}

// ============================================================================
// Solo defeat is terminal once, hashed, and persisted in snapshots
// ============================================================================

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies solo surrender defeat, snapshot persistence, explicit Lose trigger, and normal multi-team victory"
)]
fn solo_defeat_emits_once_and_sets_match_over() {
    let mut map = MapData::flat_industrial(32, 32);
    map.scenario = Some(MapScenario {
        map_type: Some(String::from("mission")),
        win_condition: Some(String::from("none")),
        lose_condition: Some(String::from("allUnitsAndBuildings")),
        ..MapScenario::default()
    });
    let cfg = single_human_cfg(0xA011, "solo_defeat");
    let mut w = SimWorld::with_world(
        map.clone(),
        Arc::clone(core_registry()),
        cfg.seed,
        1,
        cfg.clone(),
    );
    let _tank = spawn_owned(
        &mut w,
        TeamId(0),
        PlayerId(0),
        core_type("tank"),
        Vec2Fx::from_ints(10, 10),
    );
    w.queue_command(StampedCommand {
        tick: Tick::ZERO,
        player: PlayerId(0),
        sequence: 1,
        command: PlayerCommand::Surrender,
    })
    .unwrap();

    let mut defeat_count = 0_usize;
    for _ in 0..250 {
        let ev = w.step(&[]);
        defeat_count += ev
            .notifications
            .iter()
            .filter(|n| n.title == "DEFEAT")
            .count();
    }
    assert_eq!(
        defeat_count, 1,
        "solo mission DEFEAT notification must fire exactly ONCE (not repeat every 63 ticks)"
    );
    assert!(w.is_match_over());
    assert!(w.is_defeat());
    assert_eq!(w.winner_team(), None);
    assert!(!w.is_draw());
    assert_eq!(w.scenario_runtime().unwrap().scripted_outcome, Some(false));

    // Snapshot round-trip preserves `is_defeat` and `is_match_over`.
    let bytes = postcard::to_stdvec(&w.export_combat_state()).unwrap();
    let decoded: rw_sim::CombatStateSnapshot = postcard::from_bytes(&bytes).unwrap();
    let mut restored = SimWorld::with_world(map, Arc::clone(core_registry()), cfg.seed, 1, cfg);
    restored.import_combat_state(decoded);
    assert!(restored.is_match_over());
    assert!(restored.is_defeat());
    assert_eq!(restored.checksums(), w.checksums());

    // Explicit `ScenarioTriggerKind::Lose` on a 1-seat mission also marks match over.
    let mut lose_map = MapData::flat_industrial(32, 32);
    lose_map.scenario = Some(MapScenario {
        map_type: Some(String::from("mission")),
        win_condition: Some(String::from("none")),
        lose_condition: Some(String::from("none")),
        triggers: vec![ScenarioTriggerDef {
            id: String::from("lose_now"),
            unique_id: String::from("lose_now"),
            kind: ScenarioTriggerKind::Lose,
            rect: ScenarioRect {
                x_px: 100.0,
                y_px: 100.0,
                width_px: 40.0,
                height_px: 40.0,
            },
            delay_ms: Some(100),
            ..ScenarioTriggerDef::default()
        }],
        ..MapScenario::default()
    });
    let cfg_lose = single_human_cfg(0xA111, "explicit_lose");
    let mut w_lose = SimWorld::with_world(
        lose_map,
        Arc::clone(core_registry()),
        cfg_lose.seed,
        1,
        cfg_lose,
    );
    let _ = spawn_owned(
        &mut w_lose,
        TeamId(0),
        PlayerId(0),
        core_type("tank"),
        Vec2Fx::from_ints(10, 10),
    );
    w_lose.step_ticks(30);
    assert!(w_lose.is_match_over());
    assert!(w_lose.is_defeat());
    assert_eq!(w_lose.winner_team(), None);

    // Normal multi-team skirmish victory remains intact (`is_defeat == false`, `winner_team == Some(1)`).
    let skirm_cfg = MatchConfig::default_skirmish(0xA211, "normal_multi");
    let mut w_skirm = SimWorld::with_world(
        MapData::flat_industrial(32, 32),
        Arc::clone(core_registry()),
        skirm_cfg.seed,
        2,
        skirm_cfg,
    );
    let _ = spawn_owned(
        &mut w_skirm,
        TeamId(0),
        PlayerId(0),
        core_type("command_center"),
        Vec2Fx::from_ints(6, 6),
    );
    let _ = spawn_owned(
        &mut w_skirm,
        TeamId(1),
        PlayerId(1),
        core_type("command_center"),
        Vec2Fx::from_ints(24, 24),
    );
    w_skirm.step_ticks(2);
    let _ = w_skirm.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Surrender,
    }]);
    w_skirm.step_ticks(70);
    assert!(w_skirm.is_match_over());
    assert!(!w_skirm.is_defeat());
    assert_eq!(w_skirm.winner_team(), Some(TeamId(1)));
}

// ============================================================================
// Single-player neutral rescue restricts to primary_player
// ============================================================================

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies single-player allied AI exclusion, exact 170 px strict boundary, and co-op multi-human neutral rescue"
)]
fn single_player_neutral_rescue_blocks_allied_ai_and_allows_human() {
    let mut map = MapData::flat_industrial(64, 64);
    map.scenario = Some(MapScenario {
        map_type: Some(String::from("mission")),
        win_condition: Some(String::from("none")),
        lose_condition: Some(String::from("none")),
        team_info: vec![ScenarioTeamInfo {
            team: 3,
            credits: None,
            ally_group: Some(0),
            ai_mode: None,
            lock_ai_difficulty: None,
            disabled_ai: false,
            basic_ai: false,
        }],
        ..MapScenario::default()
    });
    let cfg = single_human_cfg(0xA012, "rescue_race");
    let mut w = SimWorld::with_world(map.clone(), Arc::clone(core_registry()), cfg.seed, 4, cfg);

    let _human = spawn_owned(
        &mut w,
        TeamId(0),
        PlayerId(0),
        core_type("tank"),
        Vec2Fx::from_ints(5, 5),
    );
    let _allied_ai = spawn_owned(
        &mut w,
        TeamId(0),
        PlayerId(3),
        core_type("tank"),
        Vec2Fx::from_ints(40, 40),
    );
    let neutral_tank = spawn_owned(
        &mut w,
        rw_sim::world::NEUTRAL_TEAM,
        rw_sim::world::NEUTRAL_OWNER,
        core_type("tank"),
        Vec2Fx::from_ints(43, 40),
    );
    // Boundary test: neutral at exact 170 px (8.5 tiles) from human must NOT rescue.
    let neutral_boundary = spawn_owned(
        &mut w,
        rw_sim::world::NEUTRAL_TEAM,
        rw_sim::world::NEUTRAL_OWNER,
        core_type("tank"),
        Vec2Fx::new(
            Fixed::from_int(5) + Fixed::from_ratio(17, 2),
            Fixed::from_int(5),
        ),
    );
    w.step_ticks(70);
    assert_eq!(
        w.unit(neutral_tank).unwrap().team,
        rw_sim::world::NEUTRAL_TEAM,
        "allied AI player 3 must NOT claim single-player neutral rescue"
    );
    assert_eq!(
        w.unit(neutral_boundary).unwrap().team,
        rw_sim::world::NEUTRAL_TEAM,
        "neutral unit at exact 170 px (8.5 tiles) must NOT be rescued (strict < 170 px)"
    );

    // When human P0 arrives inside < 170 px, human P0 rescues the tank!
    let _human_rescuer = spawn_owned(
        &mut w,
        TeamId(0),
        PlayerId(0),
        core_type("tank"),
        Vec2Fx::from_ints(43, 42),
    );
    w.step_ticks(70);
    assert_eq!(w.unit(neutral_tank).unwrap().owner, PlayerId(0));
    assert_eq!(w.unit(neutral_tank).unwrap().team, TeamId(0));

    // Co-op multiplayer (2 humans P0 & P1 + allied AI P3): P1 can rescue, P3 still cannot.
    let mut coop_cfg = MatchConfig::default_skirmish(0xA112, "rescue_coop");
    coop_cfg.players = vec![
        mk_slot(0, 0, PlayerControl::Human, "Human-0"),
        mk_slot(1, 0, PlayerControl::Human, "Human-1"),
    ];
    let mut w_coop =
        SimWorld::with_world(map, Arc::clone(core_registry()), coop_cfg.seed, 4, coop_cfg);
    let _ai_p3 = spawn_owned(
        &mut w_coop,
        TeamId(0),
        PlayerId(3),
        core_type("tank"),
        Vec2Fx::from_ints(40, 40),
    );
    let n_near_ai = spawn_owned(
        &mut w_coop,
        rw_sim::world::NEUTRAL_TEAM,
        rw_sim::world::NEUTRAL_OWNER,
        core_type("tank"),
        Vec2Fx::from_ints(43, 40),
    );
    let _h1 = spawn_owned(
        &mut w_coop,
        TeamId(0),
        PlayerId(1),
        core_type("tank"),
        Vec2Fx::from_ints(20, 20),
    );
    let n_near_h1 = spawn_owned(
        &mut w_coop,
        rw_sim::world::NEUTRAL_TEAM,
        rw_sim::world::NEUTRAL_OWNER,
        core_type("tank"),
        Vec2Fx::from_ints(23, 20),
    );
    w_coop.step_ticks(70);
    assert_eq!(
        w_coop.unit(n_near_ai).unwrap().team,
        rw_sim::world::NEUTRAL_TEAM,
        "allied AI must not rescue in co-op"
    );
    assert_eq!(
        w_coop.unit(n_near_h1).unwrap().owner,
        PlayerId(1),
        "second co-op human player must be able to claim neutral rescue"
    );
}

// ============================================================================
// Scenario starts, resolved AI actors & locked economy
// ============================================================================

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies scenario starts across all 22 scenario maps, actor resolution, and locked AI income"
)]
fn scenario_validation_actors_and_locked_ai_economy() {
    let root = repo_root();
    let reg = Arc::clone(core_registry());

    // 1. Every catalog scenario map validates cleanly for BOTH 1-seat human and 2-seat default.
    let mut scenario_count = 0_usize;
    for dir in ["maps/campaign", "maps/challenge", "maps/survival"] {
        let mut paths: Vec<PathBuf> = std::fs::read_dir(root.join(dir))
            .expect("read scenario dir")
            .filter_map(|e| {
                let p = e.ok()?.path();
                (p.extension().and_then(|ext| ext.to_str()) == Some("tmx")).then_some(p)
            })
            .collect();
        paths.sort();
        for path in paths {
            let map = load_tmx_map(&path).expect("load scenario map").map;
            let name = path.file_stem().unwrap().to_string_lossy().into_owned();
            // 1 active human seat
            let cfg1 = single_human_cfg(0xA001, &name);
            let w1 = SimWorld::with_world(map.clone(), Arc::clone(&reg), cfg1.seed, 2, cfg1);
            assert!(
                w1.validate_starting_setup(w1.config().players.as_slice(), None)
                    .is_ok(),
                "1-seat human must validate cleanly on {name}"
            );
            // Default 2-seat lobby (Human + AI)
            let cfg2 = MatchConfig::default_skirmish(0xA001, &name);
            let w2 = SimWorld::with_world(map, Arc::clone(&reg), cfg2.seed, 2, cfg2);
            assert!(
                w2.validate_starting_setup(w2.config().players.as_slice(), None)
                    .is_ok(),
                "2-seat lobby must validate cleanly on scripted scenario {name}"
            );
            scenario_count += 1;
        }
    }
    assert!(
        scenario_count >= 17,
        "expected >= 17 catalog scenario maps, got {scenario_count}"
    );

    // 2. Resolved AI actors preserve sparse IDs, alliances, disabledAI, and wave seats.
    let island_map = load_tmx_map(&root.join("maps/challenge/challenge_1v3_island.tmx"))
        .unwrap()
        .map;
    let w_island = SimWorld::with_world(
        island_map,
        Arc::clone(&reg),
        101,
        2,
        single_human_cfg(101, "challenge_1v3_island"),
    );
    let island_actors = w_island.active_ai_actors();
    let island_pairs: Vec<(PlayerId, TeamId)> =
        island_actors.iter().map(|a| (a.player, a.team)).collect();
    assert_eq!(
        island_pairs,
        vec![
            (PlayerId(1), TeamId(1)),
            (PlayerId(2), TeamId(1)),
            (PlayerId(4), TeamId(1)),
        ],
        "1v3 Island must resolve sparse authored enemy owners 1, 2, 4 on Team 1"
    );

    let m10_map = load_tmx_map(&root.join("maps/campaign/campaign_m10_carrier_group.tmx"))
        .unwrap()
        .map;
    let w_m10 = SimWorld::with_world(
        m10_map,
        Arc::clone(&reg),
        102,
        2,
        single_human_cfg(102, "campaign_m10_carrier_group"),
    );
    let m10_pairs: Vec<(PlayerId, TeamId)> = w_m10
        .active_ai_actors()
        .iter()
        .map(|a| (a.player, a.team))
        .collect();
    assert_eq!(
        m10_pairs,
        vec![(PlayerId(1), TeamId(1)), (PlayerId(3), TeamId(0))],
        "Mission 10 must resolve enemy P1 (Team 1) and allied P3 (Team 0)"
    );

    let m01_map = load_tmx_map(&root.join("maps/campaign/campaign_m01_dividing_river.tmx"))
        .unwrap()
        .map;
    let w_m01 = SimWorld::with_world(
        m01_map,
        Arc::clone(&reg),
        103,
        2,
        single_human_cfg(103, "campaign_m01_dividing_river"),
    );
    assert!(
        w_m01
            .resolved_ai_actors()
            .iter()
            .any(|a| a.player == PlayerId(3) && a.team == TeamId(0) && a.ai_disabled),
        "Mission 1 must report allied P3 (team_3_info) with ai_disabled=true"
    );
    assert!(
        !w_m01
            .active_ai_actors()
            .iter()
            .any(|a| a.player == PlayerId(3)),
        "Mission 1 must not attach an active AI commander to disabledAI seat P3"
    );
    assert!(
        w_m01
            .active_ai_actors()
            .iter()
            .any(|a| a.player == PlayerId(1) && a.team == TeamId(1)),
        "Mission 1 must still attach an active AI commander to enemy seat P1"
    );

    let surv_map = load_tmx_map(&root.join("maps/survival/survival_surrounded.tmx"))
        .unwrap()
        .map;
    let w_surv = SimWorld::with_world(
        surv_map,
        Arc::clone(&reg),
        104,
        2,
        single_human_cfg(104, "survival_surrounded"),
    );
    assert!(
        w_surv
            .resolved_ai_actors()
            .iter()
            .any(|a| a.is_wave_controller),
        "Survival Surrounded must flag the dedicated wave controller"
    );
    assert!(
        w_surv.active_ai_actors().is_empty(),
        "Survival Surrounded wave controller must not receive a generic skirmish AI commander"
    );

    let valley_map = load_tmx_map(&root.join("maps/survival/survival_valley_arena.tmx"))
        .unwrap()
        .map;
    let w_valley = SimWorld::with_world(
        valley_map,
        Arc::clone(&reg),
        105,
        2,
        single_human_cfg(105, "survival_valley_arena"),
    );
    let valley_active = w_valley.active_ai_actors();
    assert_eq!(valley_active.len(), 1);
    assert_eq!(valley_active[0].player, PlayerId(2));
    assert_eq!(valley_active[0].team, TeamId(0));
    assert_eq!(
        valley_active[0].locked_ai_difficulty,
        Some(ScenarioAiDifficulty::Hard)
    );
    assert_eq!(
        w_valley
            .config()
            .effective_player_income_pct(PlayerId(2), TeamId(0)),
        140,
        "Valley Arena team 2 lockAiDifficulty=1 must auto-apply 140% income"
    );

    // 3. lockAiDifficulty=3 (Impossible -> 370%) enforces both resolved difficulty
    // and passive credit accrual regardless of requested difficulty (VeryEasy / Medium / Impossible).
    let mut locked_map = MapData::flat_industrial(32, 32);
    locked_map.scenario = Some(MapScenario {
        map_type: Some(String::from("mission")),
        win_condition: Some(String::from("none")),
        lose_condition: Some(String::from("none")),
        team_info: vec![ScenarioTeamInfo {
            team: 1,
            credits: Some(0),
            ally_group: Some(1),
            ai_mode: None,
            lock_ai_difficulty: Some(3),
            disabled_ai: false,
            basic_ai: false,
        }],
        ..MapScenario::default()
    });

    let mut accrued_by_req = Vec::new();
    for req_tier in [
        ScenarioAiDifficulty::VeryEasy,
        ScenarioAiDifficulty::Medium,
        ScenarioAiDifficulty::Impossible,
    ] {
        let mut cfg = MatchConfig::default_skirmish(0xA010, "lock_ai_3");
        cfg.starting_credits = 0;
        // Simulate a front end that initially set the unlocked requested multiplier on config!
        cfg.player_income_multiplier_pct
            .insert(1, req_tier.income_multiplier_pct());
        let mut w = SimWorld::with_world(locked_map.clone(), Arc::clone(&reg), cfg.seed, 2, cfg);
        // World construction must already override config multiplier to 370%!
        assert_eq!(
            w.config()
                .effective_player_income_pct(PlayerId(1), TeamId(1)),
            370
        );
        // Resolving requested difficulties must return Impossible and keep 370%.
        let resolved = w.resolve_and_apply_locked_ai_difficulties(&[(PlayerId(1), req_tier)]);
        assert_eq!(
            resolved,
            vec![(PlayerId(1), ScenarioAiDifficulty::Impossible)]
        );
        // Even an explicit `set_player_income_multiplier(P1, 40)` must honor the map lock.
        w.set_player_income_multiplier(PlayerId(1), 40);
        assert_eq!(
            w.config()
                .effective_player_income_pct(PlayerId(1), TeamId(1)),
            370
        );

        let _cc0 = spawn_owned(
            &mut w,
            TeamId(0),
            PlayerId(0),
            core_type("command_center"),
            Vec2Fx::from_ints(6, 6),
        );
        let _cc1 = spawn_owned(
            &mut w,
            TeamId(1),
            PlayerId(1),
            core_type("command_center"),
            Vec2Fx::from_ints(24, 24),
        );
        w.step_ticks(120);
        let c0 = w.player_credits(PlayerId(0));
        let c1 = w.player_credits(PlayerId(1));
        assert!(c0 > 0);
        // Command center generates 18/s -> 2s = 36 at 100%, 133 at 370% (~3.7x).
        assert!(
            c1 * 100 >= c0 * 350 && c1 * 100 <= c0 * 390,
            "({req_tier:?}): expected ~370% income for locked AI (p0={c0}, p1={c1})"
        );
        accrued_by_req.push(c1);

        // Snapshot round-trip preserves both lock and 370% income multiplier.
        let bytes = postcard::to_stdvec(&w.export_combat_state()).unwrap();
        let decoded: rw_sim::CombatStateSnapshot = postcard::from_bytes(&bytes).unwrap();
        let mut restored = SimWorld::with_world(
            locked_map.clone(),
            Arc::clone(&reg),
            0xA010,
            2,
            MatchConfig::default_skirmish(0xA010, "lock_ai_3"),
        );
        restored.import_combat_state(decoded);
        assert_eq!(restored.scenario_locked_ai_difficulty(PlayerId(1)), Some(3));
        assert_eq!(
            restored
                .config()
                .effective_player_income_pct(PlayerId(1), TeamId(1)),
            370
        );
    }
    assert_eq!(accrued_by_req[0], accrued_by_req[1]);
    assert_eq!(accrued_by_req[1], accrued_by_req[2]);
}

// ============================================================================
// Neutral rescue invalidates spatial_combat_clean (live vs import)
// ============================================================================

#[test]
fn neutral_rescue_invalidates_spatial_combat_grid_live_vs_import() {
    let reg = Arc::new(default_cyberpunk_registry());
    for x in [46_i16, 48, 50, 52, 54, 56, 58, 60] {
        let mut map = MapData::flat_industrial(128, 128);
        map.scenario = Some(MapScenario {
            map_type: Some(String::from("mission")),
            win_condition: Some(String::from("none")),
            lose_condition: Some(String::from("none")),
            ..MapScenario::default()
        });
        let mut cfg = MatchConfig::default_skirmish(123, "neutral_rescue");
        cfg.set_fog_mode(FogMode::None);
        let mut live = SimWorld::with_world(map.clone(), Arc::clone(&reg), 123, 2, cfg.clone());
        let _human = live
            .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(32, 40))
            .unwrap();
        let neutral = live
            .spawn_unit(TeamId(255), unit_ids::TANK, Vec2Fx::from_ints(40, 40))
            .unwrap();
        let enemy = live
            .spawn_unit(TeamId(1), unit_ids::TANK, Vec2Fx::from_ints(x, 40))
            .unwrap();
        let cmd = SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::AttackMove {
                units: vec![enemy],
                order_id: OrderId(1),
                destination: Vec2Fx::from_ints(100, 40),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        };
        let mut rescued = false;
        for step_idx in 0..75 {
            let _ = live.step(if step_idx == 0 {
                std::slice::from_ref(&cmd)
            } else {
                &[]
            });
            if live.unit(neutral).unwrap().team == TeamId(0) {
                rescued = true;
                let snap_bytes = postcard::to_stdvec(&live.export_combat_state()).unwrap();
                let _ = live.step(&[]);
                let live_digest = live.checksums();
                let live_enemy = live.unit(enemy).unwrap().clone();

                let mut imported = SimWorld::with_world(map, Arc::clone(&reg), 123, 2, cfg);
                imported.import_combat_state(postcard::from_bytes(&snap_bytes).unwrap());
                let _ = imported.step(&[]);
                let import_digest = imported.checksums();
                let import_enemy = imported.unit(enemy).unwrap().clone();

                assert_eq!(
                    live_digest, import_digest,
                    "live and imported worlds diverged after neutral rescue at enemy x={x}"
                );
                assert_eq!(live_enemy.pos, import_enemy.pos);
                assert_eq!(live_enemy.guard_moving, import_enemy.guard_moving);
                assert_eq!(
                    format!("{live_enemy:#?}"),
                    format!("{import_enemy:#?}"),
                    "full UnitState (including throttle/leg_ticks/guard_moving) must match at x={x}"
                );
                break;
            }
        }
        assert!(rescued, "neutral unit must be rescued at x={x}");
    }
}

// ============================================================================
// Nautilus presence survives import, completion, disembark, removal
// ============================================================================

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies unfinished completion, embarked disembark, and last-hull removal across snapshot import"
)]
fn nautilus_presence_survives_import_completion_disembark_and_removal() {
    let mut map = MapData::flat_industrial(64, 64);
    map.tiles.fill(TerrainKind::DeepWater);
    let reg = Arc::clone(core_registry());
    let nautilus_ty = core_type("nautilus");
    let transport_ty = core_type("landing_craft");
    let mk_world = || {
        SimWorld::with_world(
            map.clone(),
            Arc::clone(&reg),
            1,
            2,
            MatchConfig::default_skirmish(1, "nautilus_presence"),
        )
    };

    // 1. Unfinished Nautilus across postcard snapshot import -> SandboxCompleteConstruction.
    let mut live = mk_world();
    let mut saved = mk_world();
    let id = live
        .spawn_unit(TeamId(0), nautilus_ty, Vec2Fx::from_ints(24, 25))
        .unwrap();
    live.unit_mut(id).unwrap().under_construction = true;
    let bytes = postcard::to_stdvec(&live.export_combat_state()).unwrap();
    saved.import_combat_state(postcard::from_bytes(&bytes).unwrap());

    let expected_depths = [65536_i32, 328, 656, 984, 1312];
    for (tick_idx, &expected_raw) in expected_depths.iter().enumerate() {
        let cmds = if tick_idx == 1 {
            vec![SimCommand::SandboxCompleteConstruction { unit: id }]
        } else {
            Vec::new()
        };
        let _ = live.step(&cmds);
        let _ = saved.step(&cmds);
        assert_eq!(
            live.checksums(),
            saved.checksums(),
            "completion tick {tick_idx}: imported world diverged from live"
        );
        let u_saved = saved.unit(id).unwrap();
        assert_eq!(
            u_saved.submerge_depth.to_raw(),
            expected_raw,
            "completion tick {tick_idx}: unexpected Nautilus depth"
        );
        if tick_idx == 1 {
            assert_eq!(u_saved.laser_recharge, 2_151_677_952);
        }
    }

    // 2. Embarked Nautilus across postcard snapshot import -> disembark resumes depth updates.
    // Place a 1-tile coastal dock at (24, 25) surrounded by DeepWater so `landing_craft` can
    // legally unload its embarked Nautilus straight onto DeepWater via `UnloadTransportNow`.
    let mut coast_map = map.clone();
    coast_map.set_tile(TilePos::new(24, 25), TerrainKind::IndustrialFloor);
    let mk_coast_world = || {
        SimWorld::with_world(
            coast_map.clone(),
            Arc::clone(&reg),
            1,
            2,
            MatchConfig::default_skirmish(1, "nautilus_presence_emb"),
        )
    };
    let mut live_emb = mk_coast_world();
    let mut saved_emb = mk_coast_world();
    let carrier_pos = Vec2Fx::new(
        Fixed::from_int(24) + Fixed::HALF,
        Fixed::from_int(25) + Fixed::HALF,
    );
    let carrier = live_emb
        .spawn_unit(TeamId(0), transport_ty, carrier_pos)
        .unwrap();
    let naut = live_emb
        .spawn_unit(TeamId(0), nautilus_ty, carrier_pos)
        .unwrap();
    live_emb.unit_mut(naut).unwrap().transported_by = Some(carrier);
    live_emb.unit_mut(carrier).unwrap().passengers.push(naut);
    let emb_bytes = postcard::to_stdvec(&live_emb.export_combat_state()).unwrap();
    saved_emb.import_combat_state(postcard::from_bytes(&emb_bytes).unwrap());

    // Step once while embarked (import must NOT cache Nautilus as Absent).
    let _ = live_emb.step(&[]);
    let _ = saved_emb.step(&[]);
    assert_eq!(live_emb.checksums(), saved_emb.checksums());
    assert_eq!(saved_emb.unit(naut).unwrap().submerge_depth.to_raw(), 65536);

    // Unload via `UnloadTransportNow` (without calling `unit_mut`), then verify disembarked
    // Nautilus resumes vertical depth progression identically across live and imported worlds.
    let unload_cmd = SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UnloadTransportNow {
            transports: vec![carrier],
        },
    };
    let mut disembarked_and_progressed = false;
    for step_idx in 0..60 {
        let cmds = if step_idx == 0 {
            std::slice::from_ref(&unload_cmd)
        } else {
            &[]
        };
        let _ = live_emb.step(cmds);
        let _ = saved_emb.step(cmds);
        assert_eq!(
            live_emb.checksums(),
            saved_emb.checksums(),
            "disembark step {step_idx}: imported world diverged from live"
        );
        let u_saved = saved_emb.unit(naut).unwrap();
        if !u_saved.is_embarked() && u_saved.submerge_depth.to_raw() != 65536 {
            disembarked_and_progressed = true;
            break;
        }
    }
    assert!(
        disembarked_and_progressed,
        "disembarked Nautilus after import must resume vertical depth updates"
    );

    // 3. Removal of the last Nautilus hull cleanly resets cache and allows subsequent spawns.
    let kill_cmd = SimCommand::SandboxDestroyUnit { unit: id };
    let _ = live.step(std::slice::from_ref(&kill_cmd));
    let _ = saved.step(std::slice::from_ref(&kill_cmd));
    assert!(live.unit(id).is_none());
    assert!(saved.unit(id).is_none());
    let _ = live.step(&[]);
    let _ = saved.step(&[]);
    assert_eq!(live.checksums(), saved.checksums());

    let respawn_cmd = SimCommand::SandboxSpawnUnit {
        team: TeamId(0),
        owner: None,
        unit_type: nautilus_ty,
        pos: Vec2Fx::from_ints(28, 28),
        count: 1,
    };
    let ev_live = live.step(std::slice::from_ref(&respawn_cmd));
    let ev_saved = saved.step(std::slice::from_ref(&respawn_cmd));
    assert_eq!(live.checksums(), saved.checksums());
    let new_id = ev_live.spawned[0].unit;
    assert_eq!(new_id, ev_saved.spawned[0].unit);
    assert_eq!(saved.unit(new_id).unwrap().submerge_depth.to_raw(), 328);
}

// ============================================================================
// Fine separation sub-grid preserves exact 10-contact tie cutoff
// ============================================================================

#[test]
fn separation_fine_grid_matches_coarse_grid_on_tied_10_contact_cutoff() {
    let reg = Arc::new(default_cyberpunk_registry());
    let expected_tick1 = [
        (10_i16, (76_375_i32, -46_728_i32)),
        (12_i16, (52_440_i32, 59_582_i32)),
        (14_i16, (76_375_i32, -46_728_i32)),
        (16_i16, (52_440_i32, 59_582_i32)),
        (18_i16, (76_375_i32, -46_728_i32)),
    ];

    for map_dim in [128_u16, 64_u16] {
        for &(k, (exp_x, exp_y)) in &expected_tick1 {
            let run = || {
                let mut w = SimWorld::with_world(
                    MapData::flat_industrial(map_dim, map_dim),
                    Arc::clone(&reg),
                    1,
                    2,
                    MatchConfig::default_skirmish(1, "crowd"),
                );
                let center = Vec2Fx::from_ints(k, k);
                let a = w.spawn_unit(TeamId(0), unit_ids::TANK, center).unwrap();
                for i in 0..12 {
                    let dir = match i % 4 {
                        0 => (1, 1),
                        1 => (1, -1),
                        2 => (-1, 1),
                        _ => (-1, -1),
                    };
                    let q = center
                        + Vec2Fx::new(Fixed::from_ratio(dir.0, 4), Fixed::from_ratio(dir.1, 4));
                    let _ = w.spawn_unit(TeamId(0), unit_ids::TANK, q).unwrap();
                }
                let _ = w.step(&[]);
                let sep = w.unit(a).unwrap().pending_sep_disp;
                ((sep.x.to_raw(), sep.y.to_raw()), w.checksums())
            };
            let (sep_a, cs_a) = run();
            let (sep_b, cs_b) = run();
            assert_eq!(
                sep_a,
                (exp_x, exp_y),
                "{map_dim}x{map_dim} k={k} pending_sep_disp mismatch"
            );
            assert_eq!(
                (sep_a, cs_a),
                (sep_b, cs_b),
                "{map_dim}x{map_dim} k={k} must be bit-deterministic"
            );
        }
    }
}

// ============================================================================
// Single-mount global range obeys strict fixed-point weapon limit
// ============================================================================

#[test]
fn single_mount_global_range_obeys_strict_fixed_point_limit() {
    let cases = [
        (
            "core_tank",
            Arc::clone(core_registry()),
            core_type("tank"),
            (6_979_581_i32, 6_555_199_i32),
        ),
        (
            "default_tank",
            Arc::new(default_cyberpunk_registry()),
            unit_ids::TANK,
            (7_471_101_i32, 6_555_947_i32),
        ),
    ];

    for (label, reg, ty, (tx_raw, ty_raw)) in cases {
        let run = || {
            let mut cfg = MatchConfig::default_skirmish(1, "edge");
            cfg.set_fog_mode(FogMode::None);
            let mut w = SimWorld::with_world(
                MapData::flat_industrial(128, 128),
                Arc::clone(&reg),
                1,
                2,
                cfg,
            );
            let shooter = w
                .spawn_unit(TeamId(0), ty, Vec2Fx::from_ints(100, 100))
                .unwrap();
            let mut profile = w.unit_profile(ty).clone();
            let weapon_range = w
                .weapon_profile_for(profile.turrets[0].weapon_id)
                .effective_range;
            #[expect(
                clippy::cast_precision_loss,
                reason = "exact binary32 pixel conversion matching range probe"
            )]
            let range_px = (weapon_range.to_raw() as f32) / 65_536.0_f32 * 20.0_f32;
            profile.max_attack_range_px_bits = Some(range_px.to_bits());
            w.set_unit_profile(ty, profile);

            let target_pos = Vec2Fx::new(Fixed::from_raw(tx_raw), Fixed::from_raw(ty_raw));
            let target = w.spawn_unit(TeamId(1), ty, target_pos).unwrap();
            w.unit_mut(target).unwrap().stance = Stance::HoldFire;

            // Establish retained primary + mount lock at clock 8.
            let s = w.unit_mut(shooter).unwrap();
            s.primary_target = Some(target);
            s.target_assign_ticks = 8;
            s.target_scan_ticks = 8;
            s.turrets[0].target = Some(target);

            let ev = w.step(&[]);
            assert_eq!(
                ev.shots.len(),
                0,
                "({label}): out-of-range target beyond fixed-point limit must fire 0 shots"
            );
            let u = w.unit(shooter).unwrap();
            assert_eq!(
                u.turrets[0].target, None,
                "({label}): mount lock must clear when beyond fixed-point weapon range"
            );
            w.checksums()
        };
        assert_eq!(
            run(),
            run(),
            "({label}): tick-1 digest must be bit-deterministic"
        );
    }
}

#[test]
fn zero_radius_deployed_unit_is_not_skipped_across_rows() {
    // A non-empty separation row whose occupants all have `radius == 0`
    // (e.g. a non-structure deployable unit like `support_hovertank` with `deployed_radius = 0.0`)
    // must produce the exact same separation impulse across a sub-grid row boundary as within the
    // same row.
    let reg = Arc::clone(core_registry());
    let tank_ty = core_type("tank");
    let hover_ty = core_type("support_hovertank");

    let run_pair = |tank_y_raw: i32, unit_y_raw: i32| -> ((i32, i32), (i32, i32)) {
        let mut cfg = MatchConfig::default_skirmish(1, "zero_radius");
        cfg.set_fog_mode(FogMode::None);
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(64, 64),
            Arc::clone(&reg),
            1,
            2,
            cfg,
        );
        let tank = w
            .spawn_unit(
                TeamId(0),
                tank_ty,
                Vec2Fx::new(Fixed::from_int(10), Fixed::from_raw(tank_y_raw)),
            )
            .unwrap();
        let hover = w
            .spawn_unit(
                TeamId(0),
                hover_ty,
                Vec2Fx::new(Fixed::from_int(10), Fixed::from_raw(unit_y_raw)),
            )
            .unwrap();
        let t = w.unit_mut(hover).unwrap();
        t.is_deployed = true;
        t.radius = Fixed::ZERO;
        assert!(
            !t.is_structure,
            "exercises a zero-radius non-structure deployed surface unit"
        );

        let _ = w.step(&[]);
        let t1_sep = w.unit(tank).unwrap().pending_sep_disp;
        let _ = w.step(&[]);
        let t2_pos = w.unit(tank).unwrap().pos;
        (
            (t1_sep.x.to_raw(), t1_sep.y.to_raw()),
            (
                t2_pos.x.to_raw() - 10 * 65_536,
                t2_pos.y.to_raw() - tank_y_raw,
            ),
        )
    };

    // On a 64x64 map the spatial grid uses 1x1 cells: cross-row (`y = 9.875` in row 9 vs
    // `y = 10.125` in row 10) vs same-row (`10.125` vs `10.375`, both in row 10), both with
    // identical 0.25-tile dy separation.
    let (cross_sep, cross_delta) = run_pair(9 * 65_536 + 57_344, 10 * 65_536 + 8_192);
    let (same_sep, same_delta) = run_pair(10 * 65_536 + 8_192, 10 * 65_536 + 24_576);
    assert!(
        cross_sep.1 < 0 && cross_delta.1 < 0,
        "cross-row zero-radius unit must separate tank upward, got sep={cross_sep:?} delta={cross_delta:?}"
    );
    assert_eq!(
        cross_sep, same_sep,
        "cross-row and same-row zero-radius separation impulses must be identical"
    );
    assert_eq!(
        cross_delta, same_delta,
        "cross-row and same-row tick-2 displacements must be identical"
    );
}

#[test]
fn saturated_u32_creation_seq_does_not_suppress_surface_or_air_separation() {
    // Cell-level `max_seq` saturates to `u32::MAX` once `creation_seq >= u32::MAX`.
    // Both surface and air separation queries must treat `u32::MAX` as unknown and defer to the
    // exact per-unit 64-bit `creation_seq` comparison so newer units separate identically to
    // ordinary low creation_seq values.
    let reg = Arc::clone(core_registry());
    let tank_ty = core_type("tank");
    let gunship_ty = core_type("gunship");

    for (label, ty) in [("surface_tank", tank_ty), ("air_gunship", gunship_ty)] {
        let run_at_seq = |base_seq: u64| -> (i32, i32) {
            let mut cfg = MatchConfig::default_skirmish(1, "seq64");
            cfg.set_fog_mode(FogMode::None);
            let mut w = SimWorld::with_world(
                MapData::flat_industrial(64, 64),
                Arc::clone(&reg),
                1,
                2,
                cfg,
            );
            let u1 = w
                .spawn_unit(TeamId(0), ty, Vec2Fx::from_ints(10, 10))
                .unwrap();
            let u2 = w
                .spawn_unit(
                    TeamId(0),
                    ty,
                    Vec2Fx::new(
                        Fixed::from_raw(10 * 65_536 + 16_384),
                        Fixed::from_raw(10 * 65_536 + 16_384),
                    ),
                )
                .unwrap();
            w.unit_mut(u1).unwrap().creation_seq = base_seq;
            w.unit_mut(u2).unwrap().creation_seq = base_seq + 1;

            let _ = w.step(&[]);
            let s1 = w.unit(u1).unwrap();
            (
                s1.pending_sep_disp.x.to_raw(),
                s1.pending_sep_disp.y.to_raw(),
            )
        };

        let ref_sep = run_at_seq(1);
        assert!(
            ref_sep.0 < 0 && ref_sep.1 < 0,
            "({label}): reference low-seq separation must be non-zero, got {ref_sep:?}"
        );
        for base_seq in [
            u64::from(u32::MAX) - 1,
            u64::from(u32::MAX),
            u64::from(u32::MAX) + 1,
        ] {
            assert_eq!(
                run_at_seq(base_seq),
                ref_sep,
                "({label}, base_seq={base_seq}): 64-bit creation_seq separation must match low-seq control"
            );
        }
    }
}

// ============================================================================
// Shooter-form & swapped-mount weapon eligibility in DangerMap
// ============================================================================

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers surfaced submerged-only, submerged positive control, submerged surfaced-only, water-only, and swapped submerged_weapon_id danger extraction"
)]
fn danger_map_honors_shooter_submersion_and_swapped_weapons() {
    let make_world = |terrain: TerrainKind| {
        let mut cfg = MatchConfig::default_skirmish(3004, "danger_map_submersion");
        cfg.set_fog_mode(FogMode::None);
        SimWorld::with_world(
            MapData::new(64, 64, terrain),
            Arc::clone(core_registry()),
            3004,
            2,
            cfg,
        )
    };

    // 1. Surfaced tank on land with `requires_shooter_submerged = true` contributes 0 danger
    //    (control with `false` contributes positive danger).
    for (requires_sub, expect_positive) in [(false, true), (true, false)] {
        let mut w = make_world(TerrainKind::IndustrialFloor);
        let ty = core_type("tank");
        for t in w.unit_profile(ty).turrets.clone() {
            let mut wp = w.weapon_profile_for(t.weapon_id);
            wp.requires_shooter_submerged = requires_sub;
            wp.requires_shooter_surfaced = false;
            w.set_weapon_profile(t.weapon_id, wp);
        }
        let id = w
            .spawn_unit(TeamId(1), ty, Vec2Fx::from_ints(20, 20))
            .unwrap();
        let u = w.unit_mut(id).unwrap();
        u.stance = rw_types::Stance::HoldPosition;
        u.is_submerged = false;
        u.submerge_target = false;
        u.submerge_depth = Fixed::ZERO;
        w.step_ticks(20);
        let scan = w.order_stance_scan_radius_px(id);
        let danger =
            w.pathing()
                .danger_threat_at(TeamId(0), TilePos::new(20, 20), MoveDomain::Land);
        if expect_positive {
            assert!(
                scan > 0.0 && danger > 0,
                "control must have scan>0 & danger>0: scan={scan} danger={danger}"
            );
        } else {
            assert_eq!(scan, 0.0, "submerged-only weapon on land must have scan=0");
            assert_eq!(
                danger, 0,
                "unusable submerged-only weapon on land must contribute 0 danger"
            );
        }
    }

    // 2. Real submerged positive control vs submerged `requires_shooter_surfaced` negative check.
    for (req_sub, req_surf, expect_positive) in [(true, false, true), (false, true, false)] {
        let mut w = make_world(TerrainKind::DeepWater);
        let ty = core_type("heavy_sub");
        for t in w.unit_profile(ty).turrets.clone() {
            let mut wp = w.weapon_profile_for(t.weapon_id);
            wp.requires_shooter_submerged = req_sub;
            wp.requires_shooter_surfaced = req_surf;
            w.set_weapon_profile(t.weapon_id, wp);
        }
        let id = w
            .spawn_unit(TeamId(1), ty, Vec2Fx::from_ints(20, 20))
            .unwrap();
        w.unit_mut(id).unwrap().stance = rw_types::Stance::HoldPosition;
        // Let heavy_sub finish auto-diving so `is_submerged == true`.
        w.step_ticks(40);
        assert!(
            w.unit(id).unwrap().is_submerged,
            "heavy_sub positive control must be submerged"
        );
        let danger =
            w.pathing()
                .danger_threat_at(TeamId(0), TilePos::new(20, 20), MoveDomain::Naval);
        if expect_positive {
            assert!(
                danger > 0,
                "submerged unit with requires_shooter_submerged weapon must contribute positive naval danger"
            );
        } else {
            assert_eq!(
                danger, 0,
                "submerged unit with requires_shooter_surfaced weapon must contribute 0 danger"
            );
        }
    }

    // 3. Swapped mount (`submerged_weapon_id`): Nautilus switches from surfaced land/air missiles
    //    to submerged torpedoes (naval-only, 0 air danger while submerged!).
    {
        let mut w = make_world(TerrainKind::DeepWater);
        let ty = core_type("nautilus");
        let id = w
            .spawn_unit(TeamId(1), ty, Vec2Fx::from_ints(20, 20))
            .unwrap();
        w.unit_mut(id).unwrap().stance = rw_types::Stance::HoldPosition;
        w.step_ticks(20);
        let surf_air_danger =
            w.pathing()
                .danger_threat_at(TeamId(0), TilePos::new(20, 20), MoveDomain::Air);
        assert!(
            surf_air_danger > 0,
            "surfaced Nautilus missile mounts must contribute positive Air danger"
        );

        // Dive via real SetSubmerged command and wait for conversion + depth + danger refresh.
        let _ = w.step(&[SimCommand::SetSubmerged {
            team: TeamId(1),
            units: vec![id],
            submerged: true,
        }]);
        w.step_ticks(180);
        assert!(
            w.unit(id).unwrap().is_submerged,
            "Nautilus must complete dive"
        );
        let sub_air_danger =
            w.pathing()
                .danger_threat_at(TeamId(0), TilePos::new(20, 20), MoveDomain::Air);
        let sub_naval_danger =
            w.pathing()
                .danger_threat_at(TeamId(0), TilePos::new(20, 20), MoveDomain::Naval);
        assert_eq!(
            sub_air_danger, 0,
            "submerged Nautilus torpedo swap must contribute 0 Air danger"
        );
        assert!(
            sub_naval_danger > 0,
            "submerged Nautilus torpedo swap must contribute positive Naval danger"
        );
    }
}

// ============================================================================
// Nautilus form-specific legs, shoreline death marks, transitions & save/resume
// ============================================================================

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "exercises Nautilus land/surface/submerged rig forms, shoreline death marks, dive/surface transitions, land/water crossing, reload, and CombatStateSnapshot determinism"
)]
fn nautilus_form_specific_legs_shoreline_death_and_transitions() {
    let close = |a: f32, b: f32, msg: &str| {
        assert!((a - b).abs() < 0.05, "{msg}: got {a}, expected {b}");
    };

    // 1. Land vs Surface vs Submerged rig forms.
    {
        let mut cfg = MatchConfig::default_skirmish(3005, "naut_forms");
        cfg.set_fog_mode(FogMode::None);
        let mut w_land = SimWorld::with_world(
            MapData::new(48, 48, TerrainKind::IndustrialFloor),
            Arc::clone(core_registry()),
            3005,
            2,
            cfg.clone(),
        );
        let ty = core_type("nautilus");
        let land_id = w_land
            .spawn_unit(TeamId(0), ty, Vec2Fx::from_ints(24, 24))
            .unwrap();
        w_land.step_ticks(5);
        let land_limbs = w_land
            .unit(land_id)
            .unwrap()
            .limbs
            .as_ref()
            .expect("land Nautilus must have 6 walking legs");
        assert_eq!(land_limbs.form, rw_sim::limbs::RigForm::Default);
        assert_eq!(land_limbs.feet.len(), 6);
        let land_span01 = (land_limbs.feet[1].target[0] - land_limbs.feet[0].target[0])
            .hypot(land_limbs.feet[1].target[1] - land_limbs.feet[0].target[1]);
        let land_span45 = (land_limbs.feet[5].target[0] - land_limbs.feet[4].target[0])
            .hypot(land_limbs.feet[5].target[1] - land_limbs.feet[4].target[1]);
        close(land_span01, 40.0, "land legs 1-2 span");
        close(land_span45, 28.0, "land legs 5-6 span");

        let mut w_water = SimWorld::with_world(
            MapData::new(48, 48, TerrainKind::DeepWater),
            Arc::clone(core_registry()),
            3005,
            2,
            cfg,
        );
        let water_id = w_water
            .spawn_unit(TeamId(0), ty, Vec2Fx::from_ints(24, 24))
            .unwrap();
        w_water.step_ticks(5);
        let surf_limbs = w_water
            .unit(water_id)
            .unwrap()
            .limbs
            .as_ref()
            .expect("surface Nautilus must have 6 retracted locked legs");
        assert_eq!(surf_limbs.form, rw_sim::limbs::RigForm::Surface);
        assert_eq!(surf_limbs.feet.len(), 6);
        let surf_span01 = (surf_limbs.feet[1].target[0] - surf_limbs.feet[0].target[0])
            .hypot(surf_limbs.feet[1].target[1] - surf_limbs.feet[0].target[1]);
        let surf_span45 = (surf_limbs.feet[5].target[0] - surf_limbs.feet[4].target[0])
            .hypot(surf_limbs.feet[5].target[1] - surf_limbs.feet[4].target[1]);
        close(surf_span01, 12.0, "surface retracted legs 1-2 span");
        close(surf_span45, 8.0, "surface retracted legs 5-6 span");

        // Direct submerged mutation (as in probe) immediately suppresses legs.
        {
            let u = w_water.unit_mut(water_id).unwrap();
            u.is_submerged = true;
            u.submerge_target = true;
            u.set_live_height_px(-8.0);
        }
        w_water.step_ticks(5);
        assert!(
            w_water.unit(water_id).unwrap().limbs.is_none(),
            "submerged Nautilus must have NO legs (None)"
        );
    }

    // 2. Shoreline death (`wet_death`): dry land ends at y=480 px (tile y<24), deep water y>=24.
    //    Nautilus at (24, 24.5) = y=490 px heading 0 produces ZERO dry ground marks on both surface & submerged death!
    {
        let mut map = MapData::new(48, 48, TerrainKind::DeepWater);
        for y in 0..24 {
            for x in 0..48 {
                map.tiles[y * 48 + x] = TerrainKind::IndustrialFloor;
            }
        }
        for sub in [false, true] {
            let mut w = SimWorld::with_world(
                map.clone(),
                Arc::clone(core_registry()),
                23,
                2,
                MatchConfig::default_skirmish(23, "shore"),
            );
            let ty = core_type("nautilus");
            let id = w
                .spawn_unit(
                    TeamId(0),
                    ty,
                    Vec2Fx::new(Fixed::from_int(24), Fixed::from_ratio(49, 2)),
                )
                .unwrap();
            {
                let u = w.unit_mut(id).unwrap();
                u.heading = rw_types::AngleFx::ZERO;
                if sub {
                    u.is_submerged = true;
                    u.submerge_target = true;
                    u.set_live_height_px(-8.0);
                }
            }
            w.step_ticks(5);
            if sub {
                assert!(w.unit(id).unwrap().limbs.is_none());
            } else {
                assert_eq!(
                    w.unit(id).unwrap().limbs.as_ref().unwrap().form,
                    rw_sim::limbs::RigForm::Surface
                );
            }
            let _ = w.step(&[SimCommand::SandboxDestroyUnit { unit: id }]);
            assert!(
                w.ground_marks().is_empty(),
                "(sub={sub}): Nautilus destroyed in water near shore must not leave dry shore leg marks, got {:?}",
                w.ground_marks()
            );
        }
    }

    // 3. Dive -> Surface -> Land -> Water crossing, reload, and save/resume (`CombatStateSnapshot`) determinism.
    {
        let mut map = MapData::new(48, 48, TerrainKind::DeepWater);
        for y in 0..24 {
            for x in 0..48 {
                map.tiles[y * 48 + x] = TerrainKind::IndustrialFloor;
            }
        }
        let mut cfg = MatchConfig::default_skirmish(30051, "naut_transitions");
        cfg.set_fog_mode(FogMode::None);
        let mut w = SimWorld::with_world(
            map.clone(),
            Arc::clone(core_registry()),
            30051,
            2,
            cfg.clone(),
        );
        let ty = core_type("nautilus");
        let id = w
            .spawn_unit(TeamId(0), ty, Vec2Fx::from_ints(24, 30))
            .unwrap();
        w.step_ticks(5);
        assert_eq!(
            w.unit(id).unwrap().limbs.as_ref().unwrap().form,
            rw_sim::limbs::RigForm::Surface
        );

        // Real Dive action transitions Surface -> Submerged (`None`).
        let _ = w.step(&[SimCommand::SetSubmerged {
            team: TeamId(0),
            units: vec![id],
            submerged: true,
        }]);
        w.step_ticks(150);
        assert!(w.unit(id).unwrap().limbs.is_none());

        // Real Surface action transitions Submerged -> Surface (`Some(Surface)`).
        let _ = w.step(&[SimCommand::SetSubmerged {
            team: TeamId(0),
            units: vec![id],
            submerged: false,
        }]);
        w.step_ticks(10);
        assert_eq!(
            w.unit(id).unwrap().limbs.as_ref().unwrap().form,
            rw_sim::limbs::RigForm::Surface
        );

        // Save/resume via CombatStateSnapshot must match tick-for-tick across water -> land crossing.
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: rw_types::OrderId(1),
                units: vec![id],
                destination: Vec2Fx::from_ints(24, 18),
                policy: rw_types::RoutePolicy::default(),
                queued: false,
            },
        }]);
        let snap_bytes = postcard::to_stdvec(&w.export_combat_state()).unwrap();
        let mut w2 = SimWorld::with_world(map, Arc::clone(core_registry()), 30051, 2, cfg);
        w2.import_combat_state(postcard::from_bytes(&snap_bytes).unwrap());

        let mut saw_land = false;
        for t in 0..500 {
            assert_eq!(
                w.checksums(),
                w2.checksums(),
                "desync at transition tick {t}"
            );
            let _ = w.step(&[]);
            let _ = w2.step(&[]);
            if let Some(u) = w.unit(id)
                && u.limbs
                    .as_ref()
                    .is_some_and(|l| l.form == rw_sim::limbs::RigForm::Default)
            {
                saw_land = true;
                let feet = &u.limbs.as_ref().unwrap().feet;
                let span01 = (feet[1].target[0] - feet[0].target[0])
                    .hypot(feet[1].target[1] - feet[0].target[1]);
                close(span01, 40.0, "crossed onto land -> 40 px leg span");
                break;
            }
        }
        assert!(
            saw_land,
            "Nautilus crossing from water onto land must transition cleanly to Default land legs"
        );

        // Hot-reload (`swap_registry`) cleanly preserves valid legs or resets mismatched ones.
        w.swap_registry(Arc::clone(core_registry()));
        w.step_ticks(2);
        assert_eq!(
            w.unit(id).unwrap().limbs.as_ref().unwrap().form,
            rw_sim::limbs::RigForm::Default
        );
    }
}

// ============================================================================
// Preserve isolated LOS fog state across import_combat_state
// ============================================================================

#[test]
fn import_combat_state_preserves_isolated_los_fog() {
    for isolated in [false, true] {
        let mut map = MapData::flat_industrial(48, 48);
        map.scenario = Some(MapScenario {
            map_type: Some(String::from("mission")),
            win_condition: Some(String::from("none")),
            lose_condition: Some(String::from("none")),
            share_fog_with_allies: !isolated,
            ..MapScenario::default()
        });
        let mut cfg = MatchConfig::default_skirmish(12, "isolated_los_fog");
        cfg.set_fog_mode(FogMode::Los);

        let make_world =
            || SimWorld::with_world(map.clone(), Arc::clone(core_registry()), 12, 2, cfg.clone());

        let mut orig = make_world();
        let tank_id = orig
            .spawn_unit(TeamId(0), core_type("tank"), Vec2Fx::from_ints(12, 12))
            .expect("spawn tank");
        orig.step_ticks(4);

        let snap = orig.export_combat_state();
        let encoded = postcard::to_stdvec(&snap).expect("encode CombatStateSnapshot");
        let decoded: rw_sim::CombatStateSnapshot =
            postcard::from_bytes(&encoded).expect("decode CombatStateSnapshot");

        let mut direct = make_world();
        direct.import_combat_state(snap);

        let mut from_postcard = make_world();
        from_postcard.import_combat_state(decoded);

        for tick in 4_u64..=270 {
            let expected = orig.checksums();
            assert_eq!(
                direct.checksums(),
                expected,
                "(isolated={isolated}): direct import diverged at tick {tick}"
            );
            assert_eq!(
                from_postcard.checksums(),
                expected,
                "(isolated={isolated}): postcard import diverged at tick {tick}"
            );
            if tick == 6 {
                for world in [&mut orig, &mut direct, &mut from_postcard] {
                    world.unit_mut(tank_id).expect("tank").pos = Vec2Fx::from_ints(34, 34);
                }
            }
            let _ = orig.step(&[]);
            let _ = direct.step(&[]);
            let _ = from_postcard.step(&[]);
        }
    }
}

// ============================================================================
// Preserve valid empty embarked mech limb state on import & swap
// ============================================================================

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies embarked empty limbs across artillery_mech/robot_crab/basic_mech on direct import, postcard import, swap_registry, and malformed sanitization"
)]
fn embarked_walker_empty_limbs_preserved_on_import_and_swap_registry() {
    let make_world = |terrain: TerrainKind| {
        let mut cfg = MatchConfig::default_skirmish(280, "embarked_cargo_limbs");
        cfg.set_fog_mode(FogMode::None);
        SimWorld::with_world(
            MapData::new(64, 64, terrain),
            Arc::clone(core_registry()),
            280,
            2,
            cfg,
        )
    };

    for slug in ["artillery_mech", "robot_crab", "basic_mech"] {
        let mut orig = make_world(TerrainKind::IndustrialFloor);
        let ship = orig
            .spawn_unit(TeamId(0), core_type("dropship"), Vec2Fx::from_ints(20, 20))
            .expect("spawn dropship");
        let mech = orig
            .spawn_unit(TeamId(0), core_type(slug), Vec2Fx::from_ints(20, 20))
            .expect("spawn walker");
        let _ = orig.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::LoadTransport {
                transport: ship,
                passengers: vec![mech],
            },
        }]);
        assert_eq!(orig.tick(), Tick(1));

        let orig_u = orig.unit(mech).expect("embarked walker");
        assert!(orig_u.is_embarked(), "{slug} must be embarked at tick 1");
        assert_eq!(
            orig_u.limbs.as_ref().map(|l| l.feet.len()),
            Some(0),
            "{slug} must hold valid uninitialized empty limbs at tick 1"
        );

        let snap = orig.export_combat_state();
        let encoded = postcard::to_stdvec(&snap).expect("encode snapshot");
        let decoded: rw_sim::CombatStateSnapshot =
            postcard::from_bytes(&encoded).expect("decode snapshot");

        // 1. Direct import preserves empty embarked limb state and tick-1 checksum.
        let mut direct = make_world(TerrainKind::IndustrialFloor);
        direct.import_combat_state(snap);
        assert_eq!(
            direct
                .unit(mech)
                .expect("direct")
                .limbs
                .as_ref()
                .map(|l| l.feet.len()),
            Some(0),
            "({slug}): direct import must preserve empty embarked limbs"
        );
        assert_eq!(
            direct.checksums(),
            orig.checksums(),
            "({slug}): immediate tick-1 checksum must match after direct import"
        );

        // 2. Postcard import preserves empty embarked limb state and tick-1 checksum.
        let mut from_postcard = make_world(TerrainKind::IndustrialFloor);
        from_postcard.import_combat_state(decoded);
        assert_eq!(
            from_postcard
                .unit(mech)
                .expect("postcard")
                .limbs
                .as_ref()
                .map(|l| l.feet.len()),
            Some(0),
            "({slug}): postcard import must preserve empty embarked limbs"
        );
        assert_eq!(
            from_postcard.checksums(),
            orig.checksums(),
            "({slug}): immediate tick-1 checksum must match after postcard import"
        );

        // 3. Identical `swap_registry` preserves empty embarked limb state AND exact immediate
        //    tick-1 checksum (both against `orig` and across export/import).
        let mut swapped = make_world(TerrainKind::IndustrialFloor);
        swapped.import_combat_state(orig.export_combat_state());
        swapped.swap_registry(Arc::clone(core_registry()));
        assert_eq!(
            swapped
                .unit(mech)
                .expect("swapped")
                .limbs
                .as_ref()
                .map(|l| l.feet.len()),
            Some(0),
            "({slug}): identical swap_registry must preserve empty embarked limbs"
        );
        assert_eq!(
            postcard::to_stdvec(&swapped.unit(mech).expect("swapped").limbs)
                .expect("encode swapped limbs"),
            postcard::to_stdvec(&orig.unit(mech).expect("orig").limbs).expect("encode orig limbs"),
            "({slug}): identical swap_registry must leave embarked LimbState untouched"
        );
        assert_eq!(
            swapped.checksums(),
            orig.checksums(),
            "({slug}): immediate tick-1 checksum must match orig after identical swap_registry"
        );
        let mut swapped_reimported = make_world(TerrainKind::IndustrialFloor);
        let swapped_bytes =
            postcard::to_stdvec(&swapped.export_combat_state()).expect("encode swapped snapshot");
        swapped_reimported
            .import_combat_state(postcard::from_bytes(&swapped_bytes).expect("decode swapped"));
        assert_eq!(
            swapped_reimported.checksums(),
            swapped.checksums(),
            "({slug}): immediate tick-1 checksum must match after swap_registry + import"
        );

        // 4. Subsequent tick also remains bit-identical across all copies.
        let _ = orig.step(&[]);
        let _ = direct.step(&[]);
        let _ = from_postcard.step(&[]);
        let _ = swapped.step(&[]);
        assert_eq!(direct.checksums(), orig.checksums());
        assert_eq!(from_postcard.checksums(), orig.checksums());
        assert_eq!(swapped.checksums(), orig.checksums());
    }

    // 5. Malformed non-empty mismatched foot counts, wrong rig forms, and rigless submerged forms
    //    must STILL be sanitized to `None` on both `import_combat_state` and `swap_registry`.
    {
        let mut w = make_world(TerrainKind::IndustrialFloor);
        let mech = w
            .spawn_unit(
                TeamId(0),
                core_type("artillery_mech"),
                Vec2Fx::from_ints(20, 20),
            )
            .expect("spawn artillery_mech");
        w.step_ticks(2);
        // artillery_mech has 2 legs; truncate to 1 foot (non-empty mismatch).
        w.unit_mut(mech)
            .expect("mech")
            .limbs
            .as_mut()
            .expect("limbs")
            .feet
            .truncate(1);
        let bad_count_snap = w.export_combat_state();

        let mut imp_bad_count = make_world(TerrainKind::IndustrialFloor);
        imp_bad_count.import_combat_state(bad_count_snap);
        assert!(
            imp_bad_count.unit(mech).expect("imp").limbs.is_none(),
            "malformed non-empty mismatched foot count must be sanitized on import_combat_state"
        );

        w.swap_registry(Arc::clone(core_registry()));
        assert!(
            w.unit(mech).expect("swap").limbs.is_none(),
            "malformed non-empty mismatched foot count must be sanitized on swap_registry"
        );

        // Submerged Nautilus has no active rig (`None`), so even an empty `Some(LimbState)` must be cleared.
        let mut w_sub = make_world(TerrainKind::DeepWater);
        let naut = w_sub
            .spawn_unit(TeamId(0), core_type("nautilus"), Vec2Fx::from_ints(20, 20))
            .expect("spawn nautilus");
        {
            let u = w_sub.unit_mut(naut).expect("naut");
            u.is_submerged = true;
            u.submerge_target = true;
            u.set_live_height_px(-8.0);
            u.limbs = Some(Box::new(rw_sim::limbs::LimbState {
                form: rw_sim::limbs::RigForm::Submerged,
                ..rw_sim::limbs::LimbState::default()
            }));
        }
        let sub_snap = w_sub.export_combat_state();
        let mut imp_sub = make_world(TerrainKind::DeepWater);
        imp_sub.import_combat_state(sub_snap);
        assert!(
            imp_sub.unit(naut).expect("imp sub").limbs.is_none(),
            "rigless submerged Nautilus must clear even empty Some(LimbState) on import"
        );
        w_sub.swap_registry(Arc::clone(core_registry()));
        assert!(
            w_sub.unit(naut).expect("swap sub").limbs.is_none(),
            "rigless submerged Nautilus must clear even empty Some(LimbState) on swap_registry"
        );
    }
}
