//! Wave 3B Desktop Client, HUD, Input, Packaging & Wave 1 Handoff Regression Suite.
//!
//! Covers:
//! - `CN-005`..`CN-009` (HIGH client fixes)
//! - `CN-019`, `CN-020`, `CN-022`..`CN-028` (MEDIUM client fixes)
//! - `CN-036`..`CN-040`, `CN-043` (LOW client fixes)
//! - Wave 1 client handoffs: `DA-005`, `DA-008`, `RND-004`, `RND-006`, `AH-051`

use super::common;

use std::collections::BTreeMap;
use std::fs;
use std::sync::Arc;

use egui::{Pos2, RawInput, Rect, Vec2};
use rw_ai::AiDifficulty;
use rw_client::adapters::validate_build_tile_for_domain;
use rw_client::app::{
    capture_app_screenshot_png, capture_screenshot_png, should_composite_ui_in_screenshot,
    swizzle_bgra_to_rgba_in_place,
};
use rw_client::audio::SynthAudioEngine;
use rw_client::hud::{
    BuildTileKind, collect_context_build_grid, draw_in_game_hud, effective_unit_build_time_secs,
    effective_unit_display_cost, estimate_unit_dps, format_live_unit_attack_info,
    format_unit_stat_tooltip, minimap_raster_rebuild_count, minimap_unit_color,
};
use rw_client::input::{
    BuildCellState, CommandMode, KeyCode, KeyModifiers, evaluate_build_ghost_cells, vec2_from_f32,
};
use rw_client::match_runner::MatchRunner;
use rw_client::paths::{BoundedLogFile, RUNTIME_LOG_FILE_NAME, RUNTIME_PREV_LOG_FILE_NAME};
use rw_client::screens::{map_catalog_matches_recording, skirmish_state_to_match_rules};
use rw_client::snapshot_bridge::{
    ClientOverlayData, build_render_snapshot, collect_unit_range_rings,
};
use rw_client::state::{ClientScreen, GameModeKind, SkirmishSetupState};
use rw_client::theme::{RW_ACCENT_CYAN, RW_ACCENT_EMERALD, RW_ACCENT_RED, team_color32_for_config};
use rw_render::{RangeRingKind, RenderQuality, RenderSnapshot};
use rw_sim::{MapData, SimCommand, SimWorld};
use rw_types::{
    FogMode, MatchConfig, ModeRules, MoveDomain, OrderId, PlayerCommand, PlayerControl, PlayerId,
    PlayerSlot, RallyMode, RoutePolicy, TeamId, TerrainKind, TilePos,
};

#[test]
fn cn_005_allied_team_initial_credits_not_multiplied_by_k_squared() {
    let (app, _dir) = common::isolated_client_app("cn005_2v2_credits");
    let map_entry = app.maps.get_clamped(0).expect("map").clone();
    let reg = app.mods.active_registry();

    let mut cfg = MatchConfig::default_skirmish(5005, &map_entry.id);
    cfg.starting_credits = 4_000;
    cfg.players = vec![
        PlayerSlot {
            id: PlayerId(0),
            team: TeamId(0),
            name: String::from("P0"),
            control: PlayerControl::Human,
            color_index: 0,
        },
        PlayerSlot {
            id: PlayerId(1),
            team: TeamId(0),
            name: String::from("P1"),
            control: PlayerControl::Ai,
            color_index: 1,
        },
        PlayerSlot {
            id: PlayerId(2),
            team: TeamId(1),
            name: String::from("P2"),
            control: PlayerControl::Ai,
            color_index: 2,
        },
        PlayerSlot {
            id: PlayerId(3),
            team: TeamId(1),
            name: String::from("P3"),
            control: PlayerControl::Ai,
            color_index: 3,
        },
    ];
    let mut runner = MatchRunner::start_match(
        &map_entry,
        reg,
        cfg,
        GameModeKind::Skirmish,
        RenderQuality::High,
        true,
        false,
    );

    // 2 allied players x 4000 starting credits = 8000 (NOT 2^2 * 4000 = 16000!)
    assert_eq!(
        runner.team_stats[&TeamId(0)].total_credits_earned,
        8_000,
        "Team 0 initial total_credits_earned must equal sum of teammates (8000), not K^2 * 4000"
    );
    assert_eq!(
        runner.team_stats[&TeamId(1)].total_credits_earned,
        8_000,
        "Team 1 initial total_credits_earned must equal sum of teammates (8000)"
    );

    // Advance 120 ticks and verify team credits earned remains aligned with world earnings
    for _ in 0..120 {
        runner.step_single_tick(RenderQuality::High);
    }
    let t0_earned = runner.team_stats[&TeamId(0)].total_credits_earned;
    assert!(
        (8_000..14_000).contains(&t0_earned),
        "Team 0 total_credits_earned after 2s should stay near 8000 + income, got {t0_earned}"
    );
}

#[test]
fn cn_006_watch_tower_radar_ring_gated_on_elevation_tactics_and_completion() {
    let (app, _dir) = common::isolated_client_app("cn006_watch_tower_radar");
    let reg = app.mods.active_registry();
    let wt1 = reg
        .unit_by_code_name("watch_tower_t1")
        .expect("watch_tower_t1")
        .id;
    let wt2 = reg
        .unit_by_code_name("watch_tower_t2")
        .expect("watch_tower_t2")
        .id;

    // 1. Stock match (`elevation_tactics == false`): NO dashed radar sweep ring
    let mut stock_cfg = MatchConfig::default_skirmish(6001, "flat");
    stock_cfg.elevation_tactics = false;
    let mut stock_world = SimWorld::with_world(
        MapData::flat_industrial(32, 32),
        Arc::clone(&reg),
        6001,
        2,
        stock_cfg,
    );
    for wt in [wt1, wt2] {
        let ghost_rings = collect_unit_range_rings(&stock_world, &reg, [10.0, 10.0], wt, None, 1.0);
        assert!(
            !ghost_rings
                .iter()
                .any(|r| r.dashed && r.radius_tiles > 30.0),
            "stock match must never emit Watch Tower radar sweep ring for build ghost: {ghost_rings:?}"
        );
        let uid = stock_world
            .spawn_unit(TeamId(0), wt, vec2_from_f32([10.0, 10.0]))
            .expect("spawn watch tower");
        let unit = stock_world.unit(uid).expect("unit");
        let live_rings =
            collect_unit_range_rings(&stock_world, &reg, [10.0, 10.0], wt, Some(unit), 1.0);
        assert!(
            !live_rings.iter().any(|r| r.dashed && r.radius_tiles > 30.0),
            "stock match must never emit Watch Tower radar sweep ring for live tower: {live_rings:?}"
        );
    }

    // 2. Elevation tactics enabled: radar ring suppressed while under_construction, shown when complete
    let mut elev_cfg = MatchConfig::default_skirmish(6002, "flat");
    elev_cfg.elevation_tactics = true;
    let mut elev_world = SimWorld::with_world(
        MapData::flat_industrial(32, 32),
        Arc::clone(&reg),
        6002,
        2,
        elev_cfg,
    );
    let uid = elev_world
        .spawn_unit(TeamId(0), wt1, vec2_from_f32([12.0, 12.0]))
        .expect("spawn watch tower");
    let completed = elev_world.unit(uid).expect("unit").clone();
    let complete_rings =
        collect_unit_range_rings(&elev_world, &reg, [12.0, 12.0], wt1, Some(&completed), 1.0);
    assert!(
        complete_rings
            .iter()
            .any(|r| r.dashed && (r.radius_tiles - 42.0).abs() < 1.0),
        "elevation_tactics=true completed watch_tower_t1 must emit 42t dashed radar ring: {complete_rings:?}"
    );
    let mut incomplete = completed;
    incomplete.under_construction = true;
    let incomplete_rings =
        collect_unit_range_rings(&elev_world, &reg, [12.0, 12.0], wt1, Some(&incomplete), 1.0);
    assert!(
        !incomplete_rings
            .iter()
            .any(|r| r.dashed && r.radius_tiles > 30.0),
        "under_construction Watch Tower must not emit radar ring: {incomplete_rings:?}"
    );
}

#[test]
fn cn_007_mp_survival_lobby_rules_preserved_and_displayed() {
    let (mut app, _dir) = common::isolated_client_app("cn007_mp_survival");
    let skirmish = SkirmishSetupState {
        game_mode: String::from("survival"),
        survival_classic_waves: true,
        survival_difficulty: 3, // Impossible
        ..SkirmishSetupState::default()
    };

    let rules = skirmish_state_to_match_rules(
        &skirmish,
        app.mods.game_modes(),
        500,
        false,
        &BTreeMap::new(),
    );
    let mr = rules.mode_rules.expect("survival mode_rules populated");
    assert!(mr.is_survival);
    assert!(
        mr.survival_classic_waves,
        "survival_classic_waves must be preserved in MatchRulesSync"
    );
    assert_eq!(
        mr.survival_difficulty, 3,
        "survival_difficulty must be preserved in MatchRulesSync"
    );

    // Render Multiplayer Lobby as guest with synced survival rules and confirm UI renders cleanly
    app.screen = ClientScreen::MultiplayerLobby;
    app.net.is_host = false;
    app.net.set_lobby_rules(rules);
    let ctx = egui::Context::default();
    let raw = RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0))),
        ..RawInput::default()
    };
    let mut out = ctx.run_ui(raw, |ui| {
        app.draw_ui(ui);
    });
    out.textures_delta.clear();
    assert!(
        !out.shapes.is_empty(),
        "guest survival lobby must render UI shapes"
    );
}

#[test]
fn cn_008_shared_control_build_ghost_validates_acting_builder_owner_wallet() {
    let (app, _dir) = common::isolated_client_app("cn008_shared_wallet");
    let reg = app.mods.active_registry();
    let turret_ty = reg.unit_by_code_name("turret_t1").expect("turret_t1").id;
    let builder_ty = reg.unit_by_code_name("builder").expect("builder").id;

    let mut cfg = MatchConfig::default_skirmish(8001, "flat");
    cfg.shared_control = true;
    cfg.set_fog_mode(FogMode::None);
    cfg.players = vec![
        PlayerSlot {
            id: PlayerId(0),
            team: TeamId(0),
            name: String::from("P0"),
            control: PlayerControl::Human,
            color_index: 0,
        },
        PlayerSlot {
            id: PlayerId(1),
            team: TeamId(0),
            name: String::from("P1"),
            control: PlayerControl::Human,
            color_index: 1,
        },
        PlayerSlot {
            id: PlayerId(2),
            team: TeamId(1),
            name: String::from("P2"),
            control: PlayerControl::Ai,
            color_index: 2,
        },
    ];
    let mut world = SimWorld::with_world(
        MapData::flat_industrial(40, 40),
        Arc::clone(&reg),
        8001,
        2,
        cfg,
    );
    let p1_builder = world
        .spawn_unit_for_player(PlayerId(1), builder_ty, vec2_from_f32([10.0, 10.0]))
        .expect("spawn P1 builder");

    let mut input = rw_client::input::RtsInputController::new(PlayerId(0), TeamId(0), [10.0, 10.0]);
    input.shared_control = true;
    input.selected.insert(p1_builder);
    input.mode = CommandMode::BuildPlacement(turret_ty);
    let mut audio = SynthAudioEngine::default();

    // Case 1: P0 has $0, P1 (builder owner) has $5000 -> MUST be VALID & emit BuildStructure
    world.set_player_credits(PlayerId(0), 0);
    world.set_player_credits(PlayerId(1), 5_000);
    input.update_build_ghost_with_rules(&world, [14.0, 10.0], true);
    let ghost = input.build_ghost.expect("build ghost");
    assert!(
        ghost.valid,
        "shared-control build ghost must check builder owner P1's $5000 wallet, not P0's $0: {:?}",
        ghost.invalid_reason
    );
    let cmds =
        input.confirm_modal_command_with_rules(&world, [14.0, 10.0], false, true, &mut audio);
    assert!(
        cmds.iter().any(|c| matches!(
            c,
            SimCommand::Player {
                player,
                command: PlayerCommand::BuildStructure { structure_type, .. },
            } if *player == PlayerId(0) && *structure_type == turret_ty
        )),
        "shared-control confirmation must emit BuildStructure when builder owner can afford it"
    );

    // Case 2: P0 has $5000, P1 (builder owner) has $0 -> MUST be INVALID ("Insufficient credits")
    input.mode = CommandMode::BuildPlacement(turret_ty);
    world.set_player_credits(PlayerId(0), 5_000);
    world.set_player_credits(PlayerId(1), 0);
    input.update_build_ghost_with_rules(&world, [16.0, 10.0], true);
    let ghost2 = input.build_ghost.expect("build ghost 2");
    assert!(!ghost2.valid);
    assert_eq!(ghost2.invalid_reason, Some("Insufficient credits"));
    let cmds2 =
        input.confirm_modal_command_with_rules(&world, [16.0, 10.0], false, true, &mut audio);
    assert!(
        cmds2.is_empty(),
        "must not emit BuildStructure when acting builder owner has $0"
    );
}

#[test]
fn cn_009_ui_upgrade_and_rmb_drag_emit_player_commands() {
    let (mut app, _dir) = common::isolated_client_app("cn009_player_cmds");
    app.launch_skirmish(false);
    let reg = app.runner.world.registry().clone();
    let ext_t1 = reg.unit_by_code_name("extractor_t1").expect("ext_t1").id;
    let ext_t2 = reg.unit_by_code_name("extractor_t2").expect("ext_t2").id;
    let tank_ty = reg.unit_by_code_name("tank").expect("tank").id;

    let ext = app
        .runner
        .world
        .spawn_unit_for_player(PlayerId(0), ext_t1, vec2_from_f32([12.0, 12.0]))
        .expect("spawn ext");
    app.runner.input.selected.clear();
    app.runner.input.selected.insert(ext);

    let upg1 = app.runner.input.issue_upgrade_selected(&app.runner.world);
    assert!(matches!(
        upg1.as_slice(),
        [SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UpgradeStructure {
                structure,
                target_type,
            },
        }] if *structure == ext && *target_type == ext_t2
    ));

    let upg2 = app
        .runner
        .input
        .issue_upgrade_selected_to(&app.runner.world, ext_t2);
    assert!(matches!(
        upg2.as_slice(),
        [SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UpgradeStructure {
                structure,
                target_type,
            },
        }] if *structure == ext && *target_type == ext_t2
    ));

    // RMB line formation drag emits PlayerCommand::MoveSquad
    let t1 = app
        .runner
        .world
        .spawn_unit_for_player(PlayerId(0), tank_ty, vec2_from_f32([14.0, 14.0]))
        .expect("spawn t1");
    let t2 = app
        .runner
        .world
        .spawn_unit_for_player(PlayerId(0), tank_ty, vec2_from_f32([16.0, 14.0]))
        .expect("spawn t2");
    app.runner.input.selected.clear();
    app.runner.input.selected.insert(t1);
    app.runner.input.selected.insert(t2);
    let mut audio = SynthAudioEngine::default();
    app.runner
        .input
        .begin_rmb_drag_screen([14.0, 14.0], [100.0, 100.0]);
    app.runner.input.update_rmb_drag_with_screen(
        &app.runner.world,
        [22.0, 14.0],
        Some([260.0, 100.0]),
    );
    let rep = app.runner.input.finish_rmb_drag_with_screen(
        &mut app.runner.world,
        &mut app.path_bridge,
        [22.0, 14.0],
        Some([260.0, 100.0]),
        false,
        false,
        1.0,
        &mut audio,
    );
    assert_eq!(rep.commands.len(), 2);
    assert!(
        rep.commands.iter().all(|c| matches!(
            c,
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::MoveSquad { .. },
            }
        )),
        "RMB formation drag must emit SimCommand::Player(PlayerCommand::MoveSquad): {:?}",
        rep.commands
    );
}

#[test]
fn cn_019_range_rings_honor_per_turret_deployed_bonus_and_submerged_gates() {
    let (app, _dir) = common::isolated_client_app("cn019_range_rings");
    let reg = app.mods.active_registry();
    let hover = reg
        .unit_by_code_name("support_hovertank")
        .expect("support_hovertank")
        .id;
    let nautilus = reg.unit_by_code_name("nautilus").expect("nautilus").id;

    let cfg = MatchConfig::default_skirmish(19001, "flat");
    let mut world = SimWorld::with_world(
        MapData::flat_industrial(40, 40),
        Arc::clone(&reg),
        19001,
        2,
        cfg,
    );

    // 1. Deployed Support Hovertank: main cannon gets +3.5t (16.0 -> 19.5t),
    //    plasma AA turrets have applies_deployed_range_bonus=false (stay 13.0t, NOT 16.5t!)
    let sh_id = world
        .spawn_unit(TeamId(0), hover, vec2_from_f32([15.0, 15.0]))
        .expect("spawn support_hovertank");
    let mut sh = world.unit(sh_id).expect("unit").clone();
    sh.is_deployed = true;
    let rings = collect_unit_range_rings(&world, &reg, [15.0, 15.0], hover, Some(&sh), 1.0);
    let attack = rings
        .iter()
        .find(|r| r.kind == RangeRingKind::Attack)
        .expect("attack ring");
    let aa = rings
        .iter()
        .find(|r| r.kind == RangeRingKind::AntiAir)
        .expect("aa ring");
    assert!(
        (attack.radius_tiles - 19.5).abs() < 0.25,
        "deployed support_hovertank attack range should be ~19.5t, got {}",
        attack.radius_tiles
    );
    assert!(
        (aa.radius_tiles - 13.0).abs() < 0.25,
        "deployed support_hovertank AA range must stay ~13.0t (no deployed bonus), got {}",
        aa.radius_tiles
    );

    // 2. Submerged Nautilus: surfaced-only AA salvo disabled -> no AntiAir ring!
    let naut_id = world
        .spawn_unit(TeamId(0), nautilus, vec2_from_f32([20.0, 20.0]))
        .expect("spawn nautilus");
    let mut naut = world.unit(naut_id).expect("unit").clone();
    naut.is_submerged = true;
    let sub_rings =
        collect_unit_range_rings(&world, &reg, [20.0, 20.0], nautilus, Some(&naut), 1.0);
    assert!(
        !sub_rings
            .iter()
            .any(|r| r.kind == RangeRingKind::AntiAir && !r.dashed),
        "submerged nautilus must not emit surfaced-only AntiAir range ring: {sub_rings:?}"
    );
}

#[test]
fn cn_020_replay_team_fow_redacts_enemy_rally_and_waypoints() {
    let (mut app, _dir) = common::isolated_client_app("cn020_replay_fow_redact");
    app.skirmish.fog_mode = FogMode::Los;
    app.launch_skirmish(false);
    let reg = app.runner.world.registry().clone();
    let fac_ty = reg
        .unit_by_code_name("land_factory_t1")
        .expect("land_factory_t1")
        .id;
    let tank_ty = reg.unit_by_code_name("tank").expect("tank").id;

    // Spawn a Team 0 scout close to Team 1 factory and tank so Team 1 units are Visible to Team 0
    let _scout = app
        .runner
        .world
        .spawn_unit(TeamId(0), tank_ty, vec2_from_f32([18.0, 18.0]))
        .expect("spawn scout");
    let enemy_fac = app
        .runner
        .world
        .spawn_unit(TeamId(1), fac_ty, vec2_from_f32([22.0, 18.0]))
        .expect("spawn enemy factory");
    let enemy_tank = app
        .runner
        .world
        .spawn_unit(TeamId(1), tank_ty, vec2_from_f32([22.0, 21.0]))
        .expect("spawn enemy tank");

    app.runner.world.step(&[
        SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::SetRallyMode {
                factory: enemy_fac,
                destination: vec2_from_f32([35.0, 35.0]),
                mode: RallyMode::AttackMove,
            },
        },
        SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::Move {
                order_id: OrderId(20_001),
                units: vec![enemy_tank],
                destination: vec2_from_f32([36.0, 21.0]),
                policy: RoutePolicy::Direct,
                queued: true,
            },
        },
    ]);

    // Simulate Replay Team-0 FoW perspective selecting visible enemy units
    app.runner.mode = GameModeKind::Replay;
    app.runner.replay.observer_reveal_fog = false;
    app.runner.replay.observer_team = TeamId(0);
    app.runner.input.selected.clear();
    app.runner.input.selected.insert(enemy_fac);
    app.runner.input.selected.insert(enemy_tank);

    let mut overlays = ClientOverlayData::default();
    overlays.selected_units.insert(enemy_fac);
    overlays.selected_units.insert(enemy_tank);
    let direct_snap = build_render_snapshot(
        &app.runner.world,
        TeamId(0),
        app.runner.input.camera,
        RenderQuality::High,
        0.0,
        &overlays,
    );
    assert!(
        direct_snap.rally_lines.is_empty(),
        "Team-FoW replay snapshot must redact enemy rally lines"
    );
    assert!(
        direct_snap.waypoint_chains.is_empty(),
        "Team-FoW replay snapshot must redact enemy waypoint chains"
    );

    let interp_snap = app.runner.interpolated_snapshot(RenderQuality::High);
    assert!(
        interp_snap.rally_lines.is_empty(),
        "Team-FoW interpolated_snapshot must redact enemy rally lines"
    );
    assert!(
        interp_snap.waypoint_chains.is_empty(),
        "Team-FoW interpolated_snapshot must redact enemy waypoint chains"
    );

    // Switching to Replay "All" reveal view exposes them cleanly
    app.runner.replay.observer_reveal_fog = true;
    let omni_snap = app.runner.interpolated_snapshot(RenderQuality::High);
    assert!(
        !omni_snap.rally_lines.is_empty(),
        "Replay All reveal view should render selected factory rally lines"
    );
}

#[test]
fn cn_022_build_ghost_extra_move_cost_move_domain_sandbox_fog_and_nukes() {
    let (mut app, _dir) = common::isolated_client_app("cn022_build_ghost_parity");
    let reg = app.mods.active_registry();
    let turret_ty = reg.unit_by_code_name("turret_t1").expect("turret_t1").id;
    let nuke_ty = reg
        .unit_by_code_name("nuke_launcher")
        .expect("nuke_launcher")
        .id;
    let builder_ty = reg.unit_by_code_name("builder").expect("builder").id;

    // 1. extra_move_cost < 0 blocked & Hover/Amphibious/Air MoveDomain allowed over water
    let mut map = MapData::flat_industrial(24, 24);
    let blocked_tile = TilePos::new(10, 10);
    let water_tile = TilePos::new(14, 14);
    map.extra_move_cost = vec![0; usize::from(map.width) * usize::from(map.height)];
    map.extra_move_cost[usize::from(map.width) * 10 + 10] = -1;
    map.set_tile(water_tile, TerrainKind::ShallowWater);

    assert!(
        !validate_build_tile_for_domain(&map, blocked_tile, false, MoveDomain::Land),
        "extra_move_cost < 0 must reject non-air structure placement"
    );
    assert!(
        validate_build_tile_for_domain(&map, water_tile, false, MoveDomain::Hover),
        "Hover domain structure must be placeable on ShallowWater"
    );
    assert!(
        validate_build_tile_for_domain(&map, water_tile, false, MoveDomain::Amphibious),
        "Amphibious domain structure must be placeable on ShallowWater"
    );
    assert!(
        !validate_build_tile_for_domain(&map, water_tile, false, MoveDomain::Land),
        "Land domain structure must not be placeable on ShallowWater"
    );

    let mut cfg = MatchConfig::default_skirmish(22001, "flat");
    cfg.set_fog_mode(FogMode::None);
    let world = SimWorld::with_world(map, Arc::clone(&reg), 22001, 2, cfg);
    let cells = evaluate_build_ghost_cells(&world, TeamId(0), true, turret_ty, blocked_tile, &[]);
    assert!(
        cells
            .iter()
            .any(|c| c.tile == blocked_tile && c.state == BuildCellState::Blocked),
        "evaluate_build_ghost_cells must mark extra_move_cost < 0 tile Blocked"
    );

    // 2. Sandbox paused + fog toggled ON (`sandbox_fog_override = Some(false)`):
    //    unexplored tile reports UNEXPLORED TERRITORY even before ticking SimWorld!
    app.skirmish.fog_mode = FogMode::Los;
    app.launch_skirmish(true);
    app.runner.step_single_tick(RenderQuality::High); // executes Tick(0) SandboxRevealFog(true)
    assert!(app.runner.world.fog().is_reveal_all(TeamId(0)));
    app.runner.paused = true;
    app.runner.sandbox.fog_disabled = false;
    app.runner.input.sandbox_fog_override = Some(false);
    let far_w = app.runner.world.map().world_width().to_f32() - 3.0;
    let far_h = app.runner.world.map().world_height().to_f32() - 3.0;
    app.runner.input.mode = CommandMode::BuildPlacement(turret_ty);
    app.runner
        .input
        .update_build_ghost_with_rules(&app.runner.world, [far_w, far_h], true);
    let fog_ghost = app.runner.input.build_ghost.expect("fog ghost");
    assert!(!fog_ghost.valid);
    assert_eq!(fog_ghost.invalid_reason, Some("UNEXPLORED TERRITORY"));

    // 3. Mode disallowing nukes (`world.nukes_allowed() == false`) reports nuke-disabled reason
    let mut no_nuke_cfg = MatchConfig::default_skirmish(22002, "flat");
    no_nuke_cfg.set_fog_mode(FogMode::None);
    no_nuke_cfg.mode_rules = Some(ModeRules {
        allow_nukes: false,
        ..ModeRules::default()
    });
    let mut no_nuke_world = SimWorld::with_world(
        MapData::flat_industrial(32, 32),
        Arc::clone(&reg),
        22002,
        2,
        no_nuke_cfg,
    );
    let b = no_nuke_world
        .spawn_unit(TeamId(0), builder_ty, vec2_from_f32([10.0, 10.0]))
        .expect("spawn builder");
    let mut input = rw_client::input::RtsInputController::new(PlayerId(0), TeamId(0), [10.0, 10.0]);
    input.selected.insert(b);
    input.mode = CommandMode::BuildPlacement(nuke_ty);
    // Even if caller passes nukes_enabled=true, mode_rules.allow_nukes=false must report nuke disabled!
    input.update_build_ghost_with_rules(&no_nuke_world, [14.0, 14.0], true);
    let nuke_ghost = input.build_ghost.expect("nuke ghost");
    assert!(!nuke_ghost.valid);
    assert_eq!(
        nuke_ghost.invalid_reason,
        Some("Nukes disabled in match rules")
    );
}

#[test]
fn cn_023_minimap_ally_colors_neutral_and_observer_all_view() {
    let mut cfg = MatchConfig::default_skirmish(23001, "flat");
    cfg.players = (0_u8..4)
        .map(|i| PlayerSlot {
            id: PlayerId(i),
            team: TeamId(i),
            name: format!("P{i}"),
            control: PlayerControl::Ai,
            color_index: i,
        })
        .collect();

    // 1. Neutral team NEVER renders hostile red even when ally_colors == true
    let neutral_col = minimap_unit_color(
        &cfg,
        true,
        false,
        TeamId(0),
        PlayerId(0),
        rw_sim::world::NEUTRAL_TEAM,
        None,
    );
    assert_ne!(neutral_col, RW_ACCENT_RED);
    assert_ne!(neutral_col, RW_ACCENT_CYAN);
    assert_ne!(neutral_col, RW_ACCENT_EMERALD);

    // 2. Team perspective with ally_colors == true: own=Cyan, ally=Emerald, enemy=Red
    assert_eq!(
        minimap_unit_color(
            &cfg,
            true,
            false,
            TeamId(0),
            PlayerId(0),
            TeamId(0),
            Some(PlayerId(0))
        ),
        RW_ACCENT_CYAN
    );
    assert_eq!(
        minimap_unit_color(
            &cfg,
            true,
            false,
            TeamId(0),
            PlayerId(0),
            TeamId(0),
            Some(PlayerId(5))
        ),
        RW_ACCENT_EMERALD
    );
    assert_eq!(
        minimap_unit_color(
            &cfg,
            true,
            false,
            TeamId(0),
            PlayerId(0),
            TeamId(1),
            Some(PlayerId(1))
        ),
        RW_ACCENT_RED
    );

    // 3. Observer / Replay "All" view bypasses ally_colors so Teams 1, 2, 3 remain distinct!
    let t1_obs = minimap_unit_color(
        &cfg,
        true,
        true,
        TeamId(0),
        PlayerId(0),
        TeamId(1),
        Some(PlayerId(1)),
    );
    let t2_obs = minimap_unit_color(
        &cfg,
        true,
        true,
        TeamId(0),
        PlayerId(0),
        TeamId(2),
        Some(PlayerId(2)),
    );
    let t3_obs = minimap_unit_color(
        &cfg,
        true,
        true,
        TeamId(0),
        PlayerId(0),
        TeamId(3),
        Some(PlayerId(3)),
    );
    assert_eq!(t1_obs, team_color32_for_config(&cfg, TeamId(1)));
    assert_eq!(t2_obs, team_color32_for_config(&cfg, TeamId(2)));
    assert_eq!(t3_obs, team_color32_for_config(&cfg, TeamId(3)));
    assert_ne!(t1_obs, t2_obs);
    assert_ne!(t2_obs, t3_obs);
}

#[test]
fn cn_024_and_cn_025_multi_turret_dps_costs_build_times_and_sight() {
    let (mut app, _dir) = common::isolated_client_app("cn024_025_stats");
    app.launch_skirmish(false);
    let reg = app.runner.world.registry().clone();

    // CN-024: Heavy Missile Ship has 4 turrets of 70 dmg / 3.0s => 93.3 DPS (NOT 23 DPS!)
    let hms = reg
        .unit_by_code_name("heavy_missile_ship")
        .expect("heavy_missile_ship");
    let hms_dps = estimate_unit_dps(&reg, hms.id);
    assert!(
        (hms_dps - 93.33).abs() < 1.0,
        "heavy_missile_ship DPS should be ~93.3 (4 turrets), got {hms_dps}"
    );
    let hms_tip = format_unit_stat_tooltip(&app.runner, hms.id, None, None);
    assert!(
        hms_tip.contains("70×4/3.0s") && hms_tip.contains("(DPS: 93)"),
        "heavy_missile_ship tooltip must be mathematically consistent: {hms_tip}"
    );

    let hms_id = app
        .runner
        .world
        .spawn_unit(TeamId(0), hms.id, vec2_from_f32([10.0, 10.0]))
        .expect("spawn hms");
    let hms_unit = app.runner.world.unit(hms_id).expect("hms unit");
    let (cadence, _range, live_dps, mount_cnt) =
        format_live_unit_attack_info(&reg, hms_unit, 0).expect("live attack");
    assert_eq!(mount_cnt, 4);
    assert!(cadence.contains("70×4/3.0s"), "live cadence: {cadence}");
    assert!((live_dps - 93.33).abs() < 1.0, "live dps: {live_dps}");

    // CN-024: Live deployed Support Hovertank range reflects +3.5t deployed bonus
    let sh = reg
        .unit_by_code_name("support_hovertank")
        .expect("support_hovertank");
    let sh_id = app
        .runner
        .world
        .spawn_unit(TeamId(0), sh.id, vec2_from_f32([14.0, 14.0]))
        .expect("spawn sh");
    let mut sh_unit = app.runner.world.unit(sh_id).expect("sh").clone();
    let (_, mobile_range, _, _) = format_live_unit_attack_info(&reg, &sh_unit, 0).expect("mobile");
    sh_unit.is_deployed = true;
    let (_, deployed_range, _, _) =
        format_live_unit_attack_info(&reg, &sh_unit, 0).expect("deployed");
    assert!(
        deployed_range > mobile_range + 3.0,
        "deployed support_hovertank range ({deployed_range}) must exceed mobile ({mobile_range}) by ~3.5t"
    );

    // CN-025: Cumulative structure costs (`turret_t2`: $1,500 direct build vs $1,000 raw upgrade)
    let turret_t2 = reg.unit_by_code_name("turret_t2").expect("turret_t2");
    let turret_t2_prof = app.runner.world.unit_profile(turret_t2.id);
    assert_eq!(
        effective_unit_display_cost(turret_t2, turret_t2_prof),
        1_500
    );
    let t2_tip = format_unit_stat_tooltip(&app.runner, turret_t2.id, None, None);
    assert!(
        t2_tip.contains("Cost: $1,500"),
        "turret_t2 tooltip must show cumulative cost $1,500: {t2_tip}"
    );

    // CN-025 / P2CU-030: Authoritative work.toml build times including `SimWorld::construction_rate`
    // `1 << (construction_level.unwrap_or(tech_level) - 1)` divisor on all 6 diverging core structures.
    for (slug, expected_secs) in [
        ("bug_generator_t2", 33.3_f32),
        ("fabricator_t3", 111.1_f32),
        ("supply_depot_t2", 16.7_f32),
        ("sea_factory_t2", 47.6_f32),
        ("watch_tower_t2", 111.1_f32),
        ("bug_extractor_t2", 33.3_f32),
    ] {
        let proto = reg.unit_by_code_name(slug).expect(slug);
        let prof = app.runner.world.unit_profile(proto.id);
        let actual = effective_unit_build_time_secs(Some(&app.runner.world), proto, prof);
        assert!(
            (actual - expected_secs).abs() < 0.2,
            "{slug} build time should be ~{expected_secs}s (work.toml), got {actual:.2}s"
        );
    }
}

#[test]
fn cn_026_context_build_grid_filters_upgrades_by_max_tech_level() {
    let (mut app, _dir) = common::isolated_client_app("cn026_upgrade_tech_cap");
    app.launch_skirmish(false);
    app.runner.world.set_max_tech_level(1);
    let reg = app.runner.world.registry().clone();

    for slug in ["land_factory_t1", "extractor_t1"] {
        let ty = reg.unit_by_code_name(slug).expect(slug).id;
        let uid = app
            .runner
            .world
            .spawn_unit_for_player(PlayerId(0), ty, vec2_from_f32([12.0, 12.0]))
            .expect("spawn structure");
        app.runner.input.selected.clear();
        app.runner.input.selected.insert(uid);
        let grid = collect_context_build_grid(&app.runner, &[uid]);
        for tile in &grid.tiles {
            if let BuildTileKind::UpgradeTo(target) = tile.kind {
                let tl = app.runner.world.unit_profile(target).tech_level;
                assert!(
                    tl <= 1,
                    "{slug} emitted UpgradeTo({target:?}) with tech_level={tl} > cap 1"
                );
            }
        }
    }
}

#[test]
fn cn_027_and_cn_028_minimap_raster_caching_and_build_placement_pan() {
    let (mut app, _dir) = common::isolated_client_app("cn027_028_minimap");
    app.launch_skirmish(false);
    let ctx = egui::Context::default();
    let mut audio = SynthAudioEngine::default();
    let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0));

    // CN-027: 5 consecutive frames at the same tick rebuild the minimap raster texture ONCE
    for frame_idx in 0..5 {
        let raw = RawInput {
            screen_rect: Some(screen),
            time: Some(f64::from(frame_idx) * 0.016),
            ..RawInput::default()
        };
        let mut out = ctx.run_ui(raw, |ui| {
            let _ = draw_in_game_hud(
                ui,
                &mut app.runner,
                &mut app.path_bridge,
                &app.mods,
                &mut audio,
                false,
                RenderQuality::High,
            );
        });
        out.textures_delta.clear();
    }
    assert_eq!(
        minimap_raster_rebuild_count(&ctx),
        1,
        "minimap raster must be cached across frames at the same tick (1 build, 0 per-frame rescans)"
    );

    // CN-028: Minimap left-click during BuildPlacement pans camera without placing structure
    let reg = app.runner.world.registry().clone();
    let turret_ty = reg.unit_by_code_name("turret_t1").expect("turret_t1").id;
    let builder_ty = reg.unit_by_code_name("builder").expect("builder").id;
    let b = app
        .runner
        .world
        .spawn_unit_for_player(PlayerId(0), builder_ty, vec2_from_f32([10.0, 10.0]))
        .expect("builder");
    app.runner.input.selected.clear();
    app.runner.input.selected.insert(b);
    app.runner.input.mode = CommandMode::BuildPlacement(turret_ty);
    app.runner.input.camera.center = [5.0, 5.0];
    app.runner.pending_commands.clear();

    // Click near bottom-right of the top-left minimap (approx x=150, y=150)
    let click_pos = Pos2::new(150.0, 150.0);
    for pressed in [true, false] {
        let raw = RawInput {
            screen_rect: Some(screen),
            time: Some(if pressed { 1.0 } else { 1.02 }),
            events: vec![
                egui::Event::PointerMoved(click_pos),
                egui::Event::PointerButton {
                    pos: click_pos,
                    button: egui::PointerButton::Primary,
                    pressed,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
            ..RawInput::default()
        };
        let mut out = ctx.run_ui(raw, |ui| {
            let _ = draw_in_game_hud(
                ui,
                &mut app.runner,
                &mut app.path_bridge,
                &app.mods,
                &mut audio,
                false,
                RenderQuality::High,
            );
        });
        out.textures_delta.clear();
    }
    assert_eq!(
        app.runner.input.mode,
        CommandMode::BuildPlacement(turret_ty),
        "minimap left-click during BuildPlacement must keep BuildPlacement armed"
    );
    assert!(
        app.runner.pending_commands.is_empty(),
        "minimap left-click during BuildPlacement must NOT submit imprecise BuildStructure orders"
    );
    assert!(
        app.runner.input.camera.center[0] > 10.0 || app.runner.input.camera.center[1] > 10.0,
        "minimap left-click during BuildPlacement must pan the camera: {:?}",
        app.runner.input.camera.center
    );
}

#[test]
fn cn_036_ability_target_out_of_range_preserves_modal() {
    let (mut app, _dir) = common::isolated_client_app("cn036_modal_preserve");
    app.launch_skirmish(false);
    let reg = app.runner.world.registry().clone();

    let spider_proto = reg
        .unit_by_code_name("modular_spider")
        .expect("modular_spider");
    let blink_id = spider_proto
        .abilities
        .iter()
        .copied()
        .find(|&aid| {
            reg.ability(aid)
                .is_some_and(|ab| ab.effect.as_deref() == Some("blink"))
        })
        .expect("modular_spider blink ability");

    let caster = app
        .runner
        .world
        .spawn_unit_for_player(PlayerId(0), spider_proto.id, vec2_from_f32([10.0, 10.0]))
        .expect("spawn modular_spider");
    // Install Blink module on slot 0 so `can_queue_modular_blink(caster, None)` is true
    {
        let u = app.runner.world.unit_mut(caster).expect("spider mut");
        u.modular_slots[0].kind = rw_types::ModularSlotKind::Blink;
        u.modular_has_blink = true;
    }
    app.runner.world.set_player_credits(PlayerId(0), 100_000);
    app.runner.input.selected.clear();
    app.runner.input.selected.insert(caster);
    app.runner.input.mode = CommandMode::AbilityTarget(blink_id);

    let mut audio = SynthAudioEngine::default();
    // Click far outside Blink's 35-tile range without Shift
    let cmds = app.runner.input.confirm_modal_command_with_rules(
        &app.runner.world,
        [200.0, 200.0],
        false,
        true,
        &mut audio,
    );
    assert!(
        cmds.is_empty(),
        "out-of-range AbilityTarget click must emit zero commands"
    );
    assert_eq!(
        app.runner.input.mode,
        CommandMode::AbilityTarget(blink_id),
        "out-of-range AbilityTarget click must keep modal armed"
    );
    assert!(
        app.runner.input.toast.is_some(),
        "out-of-range AbilityTarget click must show feedback toast"
    );
}

#[test]
fn cn_037_exact_map_hash_required_for_browser_and_launch() {
    let (mut app, tmp) = common::isolated_client_app("cn037_exact_hash");
    app.launch_skirmish(false);
    let save = app
        .runner
        .capture_match_save("cn037")
        .expect("capture save");
    assert!(
        map_catalog_matches_recording(&app.maps, &save.replay),
        "saved-file browser must accept exact current map hash"
    );

    let mut wrong_hash_save = save;
    wrong_hash_save.replay.header.map_hash[0] ^= 1;
    assert!(
        !map_catalog_matches_recording(&app.maps, &wrong_hash_save.replay),
        "saved-file browser must reject one-bit map hash mismatch"
    );
    let wrong_path = tmp.path().join("wrong_map_hash.rws");
    wrong_hash_save
        .save_to_path(&wrong_path)
        .expect("write save with mismatched map hash");
    assert!(
        app.launch_match_save_from_path(&wrong_path).is_err(),
        "launching save with one-bit wrong map hash must fail"
    );
}

#[test]
fn cn_038_f1_does_not_toggle_keybinds_behind_help_modal() {
    let (mut app, _dir) = common::isolated_client_app("cn038_f1_behind_help");
    app.launch_skirmish(false);
    app.runner.input.show_help_modal = true;
    app.runner.input.show_keybinds_overlay = false;

    let mut audio = SynthAudioEngine::default();
    let _ = app.runner.input.dispatch_key_press(
        &app.runner.world,
        KeyCode::F1,
        KeyModifiers::NONE,
        1.0,
        true,
        &mut audio,
    );
    assert!(
        app.runner.input.show_help_modal,
        "Help modal must remain open on F1"
    );
    assert!(
        !app.runner.input.show_keybinds_overlay,
        "F1 must NOT toggle Keybinds overlay invisibly behind Help modal"
    );
}

#[test]
fn cn_039_bounded_log_recovers_from_transient_rename_failure() {
    use std::io::Write;
    use tracing_subscriber::fmt::MakeWriter;

    let dir = common::TempDataDir::new("cn039_log_rotate");
    let logs_dir = dir.path().join("logs");
    let log = BoundedLogFile::open_with_max_bytes(&logs_dir, 64).expect("open bounded log");

    // Place a non-empty directory at `rw-client.prev.log` so `fs::remove_file` and `fs::rename`
    // both fail when rotation triggers!
    let prev_blocker = logs_dir.join(RUNTIME_PREV_LOG_FILE_NAME);
    fs::create_dir_all(&prev_blocker).expect("create blocker dir");
    fs::write(prev_blocker.join("lock.txt"), b"busy").expect("write blocker child");

    // Write enough to trigger `rotate_live()`
    {
        let mut w = log.make_writer();
        w.write_all(&[b'A'; 48]).expect("write 1");
    }
    {
        let mut w = log.make_writer();
        w.write_all(&[b'B'; 48])
            .expect("write 2 triggers rotation fallback");
    }
    // Subsequent writes MUST still be recorded instead of silently discarded!
    {
        let mut w = log.make_writer();
        w.write_all(b"RECOVERED_LOG_LINE\n").expect("write 3");
    }
    let content = fs::read_to_string(logs_dir.join(RUNTIME_LOG_FILE_NAME)).expect("read live log");
    assert!(
        content.contains("RECOVERED_LOG_LINE"),
        "BoundedLogFile must recover from transient rename failure: {content:?}"
    );
}

#[test]
fn cn_040_menu_screenshot_composites_egui_ui() {
    assert!(should_composite_ui_in_screenshot(
        ClientScreen::Settings,
        true
    ));
    assert!(should_composite_ui_in_screenshot(
        ClientScreen::MainMenu,
        true
    ));
    assert!(should_composite_ui_in_screenshot(
        ClientScreen::InGame,
        false
    ));
    assert!(!should_composite_ui_in_screenshot(
        ClientScreen::InGame,
        true
    ));

    let mut bgra = [10_u8, 20, 30, 255, 1, 2, 3, 255];
    swizzle_bgra_to_rgba_in_place(&mut bgra);
    assert_eq!(bgra, [30, 20, 10, 255, 3, 2, 1, 255]);

    // End-to-end verification when a headless GPU/software wgpu adapter is available:
    // Settings screen screenshot includes composited UI pixels distinct from background-only!
    let _ = rw_render::with_shared_headless_renderer(|renderer| {
        let (mut app, dir) = common::isolated_client_app("cn040_menu_shot");
        app.screen = ClientScreen::Settings;
        let snapshot = app.current_render_snapshot();
        let shots_dir = dir.path().join("shots");
        let bg_only_path =
            capture_screenshot_png(renderer, &snapshot, 320, 180, &shots_dir).expect("bg");
        let menu_path =
            capture_app_screenshot_png(renderer, &mut app, &snapshot, 320, 180, &shots_dir)
                .expect("menu");
        let bg_bytes = fs::read(&bg_only_path).expect("read bg png");
        let menu_bytes = fs::read(&menu_path).expect("read menu png");
        assert_ne!(
            bg_bytes, menu_bytes,
            "Settings menu screenshot must composite egui UI over background battlefield"
        );
        Ok(())
    });
}

#[test]
#[allow(clippy::too_many_lines)]
fn wave1_handoffs_da005_da008_rnd004_rnd006_ah051() {
    let (mut app, _dir) = common::isolated_client_app("wave1_handoffs");
    let map_entry = app.maps.get_clamped(0).expect("map").clone();
    let reg = app.mods.active_registry();

    // DA-005: `start_match_with_mode` configures custom survival wave rosters from GameModeProto
    let mut custom_survival = app
        .mods
        .game_modes()
        .iter()
        .find(|m| m.id() == "survival")
        .expect("stock survival mode")
        .clone();
    custom_survival.extra_rules.insert(
        String::from("survival_normal_roster"),
        String::from("core:tank:1.0"),
    );
    custom_survival.extra_rules.insert(
        String::from("survival_boss_roster"),
        String::from("core:mammoth_tank:1.0"),
    );
    let mut surv_cfg = MatchConfig::default_skirmish(5001, &map_entry.id);
    surv_cfg.game_mode = String::from("survival");
    surv_cfg.mode_rules = Some(custom_survival.rules());
    let mut surv_runner = MatchRunner::start_match_with_mode(
        &map_entry,
        Arc::clone(&reg),
        surv_cfg,
        GameModeKind::Skirmish,
        RenderQuality::High,
        true,
        false,
        Some(&custom_survival),
    );
    let preview = surv_runner
        .world
        .survival_next_wave_preview()
        .unwrap_or_default();
    assert!(
        !preview.is_empty(),
        "survival match started with GameModeProto must initialize survival wave state"
    );
    surv_runner.step_single_tick(RenderQuality::High);

    // DA-008: ModularSlotKind::ShieldGen effective shield regen is 30/s (not 0/s)
    assert!(
        (rw_types::ModularSlotKind::ShieldGen
            .effective_shield_regen_per_sec()
            .to_f32()
            - 30.0)
            .abs()
            < 0.01
    );

    // RND-004: ClientApp match_generation bumps on match launch and rematch so GPU resets resources
    let g0 = app.match_generation();
    app.launch_skirmish(false);
    let g1 = app.match_generation();
    assert!(g1 > g0, "launch_skirmish must increment match_generation");
    app.launch_rematch_from_active_runner();
    let g2 = app.match_generation();
    assert!(
        g2 > g1,
        "launch_rematch_from_active_runner must increment match_generation"
    );

    // RND-006: `interpolated_snapshot_into` reuses static terrain Vec buffer & `prepare_render_frame`
    // reuses `SharedMapStatic`
    let mut buf = RenderSnapshot::default();
    app.fill_current_render_snapshot(&mut buf);
    let terrain_ptr_1 = buf.terrain.as_ptr();
    assert!(
        !buf.terrain.is_empty(),
        "interpolated snapshot must populate terrain"
    );
    app.fill_current_render_snapshot(&mut buf);
    let terrain_ptr_2 = buf.terrain.as_ptr();
    assert_eq!(
        terrain_ptr_1, terrain_ptr_2,
        "interpolated_snapshot_into must reuse static terrain allocation across 144 Hz frames"
    );
    let prepared = app.runner.prepare_render_frame(&buf, 320, 180);
    assert_eq!(
        prepared.terrain_fingerprint,
        app.runner.shared_map_static().fingerprint
    );

    // AH-051: `apply_state_resync` restores saved AI commander on TeamId(1) using `slot.team`
    let mut ai_cfg = MatchConfig::default_skirmish(51001, &map_entry.id);
    ai_cfg.players = vec![
        PlayerSlot {
            id: PlayerId(0),
            team: TeamId(0),
            name: String::from("Human"),
            control: PlayerControl::Human,
            color_index: 0,
        },
        PlayerSlot {
            id: PlayerId(1),
            team: TeamId(1),
            name: String::from("AI_T1"),
            control: PlayerControl::Ai,
            color_index: 1,
        },
    ];
    let mut host = MatchRunner::start_match(
        &map_entry,
        Arc::clone(&reg),
        ai_cfg.clone(),
        GameModeKind::Multiplayer,
        RenderQuality::High,
        true,
        false,
    );
    let mut diffs = BTreeMap::new();
    diffs.insert(PlayerId(1), AiDifficulty::Hard);
    host.attach_ai_with_difficulties(&diffs);
    for _ in 0..10 {
        host.step_single_tick(RenderQuality::High);
    }
    let save = host
        .capture_match_save("ah051_resync")
        .expect("capture save");
    assert!(
        save.ai_commander_states
            .iter()
            .any(|(pid, _)| *pid == PlayerId(1)),
        "save must contain AI state for TeamId(1) / PlayerId(1)"
    );
    let mut guest = MatchRunner::start_match(
        &map_entry,
        Arc::clone(&reg),
        ai_cfg,
        GameModeKind::Multiplayer,
        RenderQuality::High,
        true,
        false,
    );
    guest.attach_ai_with_difficulties(&diffs);
    let restored_tick = guest
        .apply_state_resync(&save, &map_entry, &reg, None, RenderQuality::High)
        .expect("apply_state_resync must restore TeamId(1) AI commander cleanly");
    assert_eq!(restored_tick, host.world.tick());
}

#[test]
fn cn_027_sample_minimap_block_preserves_unexplored_fog_honesty() {
    let map = MapData::flat_industrial(32, 32);
    let fog = rw_sim::FogOfWar::new(&map, 2, true);
    let sample = rw_client::hud::sample_minimap_block(&map, &fog, TeamId(0), false, 0, 0, 2, 2)
        .expect("sample");
    assert_eq!(sample.1, rw_sim::FogState::Unexplored);
}

#[test]
fn fr001_client_replay_preserves_team_on_seven_team_scoped_sim_commands() {
    let (app, _dir) = common::isolated_client_app("fr001_team_replay");
    let map_entry = app.maps.get_clamped(0).expect("map").clone();
    let reg = app.mods.active_registry();
    let cfg = MatchConfig::default_skirmish(61001, &map_entry.id);
    let mut runner = MatchRunner::start_match(
        &map_entry,
        Arc::clone(&reg),
        cfg,
        GameModeKind::Skirmish,
        RenderQuality::High,
        true,
        false,
    );
    let unseated = TeamId(7);
    let dummy_a = rw_types::UnitId::new(10, 1);
    let dummy_b = rw_types::UnitId::new(11, 1);
    let pt = rw_types::Vec2Fx::from_ints(12, 12);
    runner.pending_commands.extend([
        SimCommand::CancelUpgrade {
            team: unseated,
            structure: dummy_a,
        },
        SimCommand::CancelConstruction {
            team: unseated,
            structure: dummy_a,
        },
        SimCommand::RepairQueued {
            team: unseated,
            builders: vec![dummy_a],
            target: dummy_b,
            queued: true,
        },
        SimCommand::ReclaimQueued {
            team: unseated,
            builders: vec![dummy_a],
            point: pt,
            queued: true,
        },
        SimCommand::GuardQueued {
            team: unseated,
            units: vec![dummy_a],
            target: dummy_b,
            queued: true,
        },
        SimCommand::LoadTransportQueued {
            team: unseated,
            transport: dummy_a,
            passengers: vec![dummy_b],
            queued: true,
        },
        SimCommand::UnloadTransportQueued {
            team: unseated,
            transport: dummy_a,
            destination: pt,
            queued: true,
        },
    ]);
    runner.step_single_tick(RenderQuality::High);
    let save = runner
        .capture_match_save("fr001_team_replay")
        .expect("capture save");
    let recorded: Vec<&rw_net::ReplayCommand> = save
        .replay
        .frames
        .iter()
        .flat_map(|f| f.commands.iter())
        .collect();
    assert!(
        recorded.iter().any(
            |c| matches!(c, rw_net::ReplayCommand::CancelUpgrade { team, .. } if *team == unseated)
        ),
        "CancelUpgrade must record as team-scoped ReplayCommand preserving unseated TeamId(7): {recorded:?}"
    );
    assert!(recorded.iter().any(
        |c| matches!(c, rw_net::ReplayCommand::CancelConstruction { team, .. } if *team == unseated)
    ));
    assert!(recorded.iter().any(
        |c| matches!(c, rw_net::ReplayCommand::RepairQueued { team, .. } if *team == unseated)
    ));
    assert!(recorded.iter().any(
        |c| matches!(c, rw_net::ReplayCommand::ReclaimQueued { team, .. } if *team == unseated)
    ));
    assert!(recorded.iter().any(
        |c| matches!(c, rw_net::ReplayCommand::GuardQueued { team, .. } if *team == unseated)
    ));
    assert!(recorded.iter().any(
        |c| matches!(c, rw_net::ReplayCommand::LoadTransportQueued { team, .. } if *team == unseated)
    ));
    assert!(recorded.iter().any(
        |c| matches!(c, rw_net::ReplayCommand::UnloadTransportQueued { team, .. } if *team == unseated)
    ));
}

#[test]
fn fr003_client_pending_credit_projection_refunds_queued_revert_work_item() {
    let (app, _dir) = common::isolated_client_app("fr003_revert_refund");
    let map_entry = app.maps.get_clamped(0).expect("map").clone();
    let reg = app.mods.active_registry();
    let cfg = MatchConfig::default_skirmish(61002, &map_entry.id);
    let mut runner = MatchRunner::start_match(
        &map_entry,
        Arc::clone(&reg),
        cfg,
        GameModeKind::Skirmish,
        RenderQuality::High,
        false,
        false,
    );
    runner.world.set_player_credits(PlayerId(0), 20_000);
    let ext_ty = reg.unit_by_code_name("extractor_overclocked").unwrap().id;
    let ext = runner
        .world
        .spawn_unit_for_player(PlayerId(0), ext_ty, rw_types::Vec2Fx::from_ints(12, 12))
        .expect("spawn extractor_overclocked");
    runner.pending_commands.push(SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::RevertStructure { structure: ext },
    });
    runner.step_single_tick(RenderQuality::High);
    // Give the queued revert work item a non-zero paid_credits entry so cancel_work_matches_for
    // produces a measurable positive optimistic refund delta.
    let u = runner.world.unit_mut(ext).expect("extractor live");
    assert!(
        !u.work_queue.is_empty(),
        "RevertStructure must enqueue a cancelable revert work item"
    );
    u.work_queue[0].paid_credits = 450;

    runner.pending_commands.push(SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::CancelWorkAction {
            factory: ext,
            action: rw_types::CancelWorkTarget::Revert,
        },
    });
    assert_eq!(
        runner.projected_credit_delta(PlayerId(0)),
        450,
        "pending CancelWorkTarget::Revert must project its queued revert refund via cancel_work_matches_for"
    );
}
