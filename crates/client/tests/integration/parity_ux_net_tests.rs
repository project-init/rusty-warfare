//! Targeted parity regression tests for Client UX, Controls, Camera, Repair/Work Beams,
//! Extractor 3-Tile Snap, Multiplayer Battleroom & AI Takeover, Encyclopedia, Settings, and Audio.

#![forbid(unsafe_code)]

use super::common;

use egui::{Pos2, RawInput, Rect, Vec2};
use rw_ai::AiDifficulty;
use rw_client::adapters::build_tactical_arena;
use rw_client::hud::draw_unit_encyclopedia_modal;
use rw_client::input::{KeyCode, KeyModifiers, RtsInputController, UnitEncyclopediaCategory};
use rw_client::match_runner::MatchRunner;
use rw_client::snapshot_bridge::{ClientOverlayData, build_render_snapshot};
use rw_client::state::ClientSettings;
use rw_client::{
    ClientScreen, CommandMode, GameModeKind, SynthAudioEngine, resolve_unit_type, vec2_from_f32,
};
use rw_net::{LobbyPeerEntry, MatchRulesSync};
use rw_render::{Camera2D, RenderQuality, WorkBeamKind};
use rw_sim::{FogState, SimCommand, SimWorld, unit_ids};
use rw_types::{
    BiomeKind, FogMode, MatchConfig, PeerId, PlayerControl, PlayerId, PlayerSlot, TeamId,
    TerrainKind, Tick, TilePos, UnitId,
};

#[test]
fn focus_loss_cancels_active_box_and_rmb_formation_drags() {
    let mut input = RtsInputController::new(PlayerId(0), TeamId(0), [24.0, 24.0]);
    input.box_drag_start_world = Some([10.0, 10.0]);
    input.box_drag_end_world = Some([18.0, 18.0]);
    input.box_drag_start_screen = Some([100.0, 100.0]);
    input.begin_rmb_drag_screen([12.0, 12.0], [200.0, 200.0]);
    input.formation_drag_preview = Some(vec![vec2_from_f32([12.0, 12.0])]);
    input.formation_drag_facing_rad = Some(1.2);

    input.on_focus_lost();

    assert!(input.box_drag_start_world.is_none());
    assert!(input.box_drag_end_world.is_none());
    assert!(input.box_drag_start_screen.is_none());
    assert!(input.rmb_drag_start_world.is_none());
    assert!(input.rmb_drag_end_world.is_none());
    assert!(input.rmb_drag_start_screen.is_none());
    assert!(input.formation_drag_preview.is_none());
    assert!(input.formation_drag_facing_rad.is_none());
}

#[test]
fn camera_bookmarks_save_and_recall_via_ctrl_and_shift_f5_to_f8() {
    let (app, _dir) = common::isolated_client_app("parity_bookmarks");
    let reg = app.mods.active_registry();
    let map_entry = app.maps.get_clamped(0).expect("map catalog entry").clone();
    let cfg = MatchConfig::default_skirmish(99, &map_entry.id);
    let world = SimWorld::with_world(map_entry.map, reg, 99, 2, cfg);
    let mut input = RtsInputController::new(PlayerId(0), TeamId(0), [14.0, 18.0]);
    let mut audio = SynthAudioEngine::default();

    // Save bookmark 1 (`Ctrl+F5`) at [14.0, 18.0]
    let save_out = input.dispatch_key_press(
        &world,
        KeyCode::F5,
        KeyModifiers::CTRL,
        1.0,
        true,
        &mut audio,
    );
    assert!(!save_out.centered_camera);
    assert_eq!(input.camera_bookmarks[0], Some([14.0, 18.0]));

    // Pan away and save bookmark 4 (`Ctrl+F8`) at [48.0, 42.0]
    input.camera.center = [48.0, 42.0];
    let _ = input.dispatch_key_press(
        &world,
        KeyCode::F8,
        KeyModifiers::CTRL,
        2.0,
        true,
        &mut audio,
    );
    assert_eq!(input.camera_bookmarks[3], Some([48.0, 42.0]));

    // Recall bookmark 1 (`Shift+F5`)
    let recall_out = input.dispatch_key_press(
        &world,
        KeyCode::F5,
        KeyModifiers::SHIFT,
        3.0,
        true,
        &mut audio,
    );
    assert!(recall_out.centered_camera);
    assert_eq!(input.camera.center, [14.0, 18.0]);

    // Empty bookmark 2 (`Shift+F6`) does not move camera and emits toast
    let empty_out = input.dispatch_key_press(
        &world,
        KeyCode::F6,
        KeyModifiers::SHIFT,
        4.0,
        true,
        &mut audio,
    );
    assert!(!empty_out.centered_camera);
    assert_eq!(input.camera.center, [14.0, 18.0]);
    assert!(input.toast.is_some());
}

#[test]
fn extractor_placement_snaps_within_3_tiles_with_xy_tiebreak() {
    let (app, _dir) = common::isolated_client_app("parity_ext_snap3");
    let reg = app.mods.active_registry();
    let mut map_entry = build_tactical_arena("snap3_map", "Snap3", BiomeKind::NeonRidge, 64, 64, 2);
    // Two equidistant resource nodes at distance 3 from cursor (20, 20):
    // (17, 20) and (23, 20) — ascending (x, y) tiebreak MUST pick (17, 20)!
    let node_west = TilePos::new(17, 20);
    let node_east = TilePos::new(23, 20);
    map_entry.map.set_tile(node_west, TerrainKind::ResourceNode);
    map_entry.map.set_tile(node_east, TerrainKind::ResourceNode);
    let mut cfg = MatchConfig::default_skirmish(55, &map_entry.id);
    cfg.fog_mode = Some(FogMode::None);
    let mut world = SimWorld::with_world(map_entry.map.clone(), reg, 55, 2, cfg);
    let builder_ty = resolve_unit_type(world.registry(), &["builder"], unit_ids::BUILDER);
    let ext_ty = resolve_unit_type(
        world.registry(),
        &["extractor_t1", "extractor"],
        unit_ids::EXTRACTOR_T1,
    );
    let builder_id = world
        .spawn_unit(
            TeamId(0),
            builder_ty,
            map_entry.map.tile_to_world_center(TilePos::new(20, 22)),
        )
        .expect("spawn builder");
    let _ = world.step(&[]);

    let mut input = RtsInputController::new(PlayerId(0), TeamId(0), [20.0, 20.0]);
    input.selected.insert(builder_id);
    input.mode = CommandMode::BuildPlacement(ext_ty);

    let cursor_center = map_entry.map.tile_to_world_center(TilePos::new(20, 20));
    input.update_build_ghost_with_rules(
        &world,
        [cursor_center.x.to_f32(), cursor_center.y.to_f32()],
        true,
    );
    let ghost = input.build_ghost.expect("build ghost");
    assert_eq!(
        ghost.tile, node_west,
        "3-tile extractor snap must pick (17, 20) over equidistant (23, 20)"
    );
    assert!(ghost.valid);
}

#[test]
fn repair_bay_beam_renders_airborne_lift_fow_privacy_and_robot_crab_walker() {
    let (app, _dir) = common::isolated_client_app("parity_beams");
    let reg = app.mods.active_registry();
    let map_entry = build_tactical_arena("beam_arena", "Beams", BiomeKind::NeonRidge, 64, 64, 2);
    let mut cfg = MatchConfig::default_skirmish(42, &map_entry.id);
    cfg.fog_mode = Some(FogMode::Los);
    let mut world = SimWorld::with_world(map_entry.map, reg.clone(), 42, 2, cfg);

    let unit = |name: &str| reg.unit_by_code_name(name).unwrap().id;
    let repair_bay_ty = unit("repair_bay");
    let gunship_ty = unit("gunship");
    let aa_ty = unit("aa_turret_t1");
    let tank_ty = unit("tank");

    // Friendly repair bay + airborne gunship + nearby enemy AA turret to inflict real combat damage
    let _bay_id = world
        .spawn_unit(TeamId(0), repair_bay_ty, vec2_from_f32([16.0, 16.0]))
        .expect("spawn repair bay");
    let air_id = world
        .spawn_unit(TeamId(0), gunship_ty, vec2_from_f32([18.5, 16.0]))
        .expect("spawn gunship");
    let enemy_aa = world
        .spawn_unit(TeamId(1), aa_ty, vec2_from_f32([23.0, 16.0]))
        .expect("spawn enemy AA");
    let crab_type = unit("robot_crab");
    let crab_id = world
        .spawn_unit(TeamId(0), crab_type, vec2_from_f32([14.0, 18.0]))
        .expect("spawn robot_crab");

    // Order the shot so this beam test is independent of the idle scan phase.
    let attack = [SimCommand::Player {
        player: PlayerId(1),
        command: rw_types::PlayerCommand::AttackTarget {
            units: vec![enemy_aa],
            target: air_id,
            queued: false,
        },
    }];
    let mut saw_lifted_beam = false;
    let cam = Camera2D::new([17.0, 16.0], 24.0);
    for tick_i in 0..90_u16 {
        let _ = world.step(if tick_i == 0 { &attack } else { &[] });
        let snap = build_render_snapshot(
            &world,
            TeamId(0),
            cam,
            RenderQuality::High,
            f32::from(tick_i) / 60.0,
            &ClientOverlayData::default(),
        );
        if let Some(repair_beam) = snap
            .work_beams
            .iter()
            .find(|b| b.kind == WorkBeamKind::Repair)
            && let Some(gunship) = world.unit(air_id)
            && repair_beam.end[1] < gunship.pos.y.to_f32() - 0.1
        {
            saw_lifted_beam = true;
            break;
        }
    }
    assert!(
        saw_lifted_beam,
        "repair bay must emit a visible Repair work beam lifted to damaged airborne gunship"
    );

    // Verify robot_crab has `is_walker = true`
    let snap = build_render_snapshot(
        &world,
        TeamId(0),
        cam,
        RenderQuality::High,
        2.0,
        &ClientOverlayData::default(),
    );
    let crab_ru = snap
        .units
        .iter()
        .find(|u| u.id == crab_id)
        .expect("robot_crab in render snapshot");
    assert!(crab_ru.is_walker, "robot_crab must animate walker legs");

    // Enemy repair bay + enemy tank deep inside shrouded FoW MUST NOT leak any work beam
    let _enemy_bay = world
        .spawn_unit(TeamId(1), repair_bay_ty, vec2_from_f32([52.0, 52.0]))
        .expect("spawn enemy repair bay");
    let _enemy_tank = world
        .spawn_unit(TeamId(1), tank_ty, vec2_from_f32([54.0, 52.0]))
        .expect("spawn enemy tank");
    for _ in 0..10 {
        let _ = world.step(&[]);
    }
    let snap2 = build_render_snapshot(
        &world,
        TeamId(0),
        cam,
        RenderQuality::High,
        3.0,
        &ClientOverlayData::default(),
    );
    assert!(
        snap2
            .work_beams
            .iter()
            .all(|b| b.start[0] < 40.0 && b.end[0] < 40.0),
        "shrouded enemy work beams must never leak into Team 0 render snapshot"
    );
}

#[test]
fn mp_lobby_resets_human_ready_states_on_host_settings_team_and_ai_changes() {
    let (mut app, _dir) = common::isolated_client_app("parity_ready_reset");
    let net = &mut app.net;
    net.is_host = true;
    net.match_active = false;
    net.set_host_max_players(4);
    net.roster = vec![
        LobbyPeerEntry {
            player: PlayerId(0),
            peer_id: PeerId([1; 32]),
            player_name: String::from("HostCmd"),
            team: 0,
            mod_verified: true,
            ready: true,
            connected: true,
            ai_difficulty: None,
        },
        LobbyPeerEntry {
            player: PlayerId(1),
            peer_id: PeerId([2; 32]),
            player_name: String::from("GuestAlpha"),
            team: 1,
            mod_verified: true,
            ready: true,
            connected: true,
            ai_difficulty: None,
        },
    ];

    // 1. Changing lobby rules resets human ready states
    let rules = MatchRulesSync {
        starting_credits: 15_000,
        ..MatchRulesSync::default()
    };
    net.set_lobby_rules(rules);
    assert!(
        net.roster.iter().all(|p| !p.ready),
        "changing lobby rules must reset human ready states"
    );

    // 2. Setting identical rules does NOT reset newly-readied players
    for p in &mut net.roster {
        p.ready = true;
    }
    let same_rules = net.lobby_rules().clone();
    net.set_lobby_rules(same_rules);
    assert!(
        net.roster.iter().all(|p| p.ready),
        "setting identical rules must preserve ready states"
    );

    // 3. Cycling team resets ready states
    net.cycle_roster_player_team(PlayerId(1));
    assert!(
        net.roster.iter().all(|p| !p.ready),
        "changing team assignments must reset human ready states"
    );

    // 4. Adding AI slot resets human ready states while AI slot itself starts ready
    for p in &mut net.roster {
        p.ready = true;
    }
    let ai_pid = net.add_lobby_ai().expect("add AI slot");
    assert!(
        net.roster
            .iter()
            .filter(|p| p.player != ai_pid)
            .all(|p| !p.ready),
        "adding an AI slot must reset human ready states"
    );
    assert!(
        net.roster
            .iter()
            .find(|p| p.player == ai_pid)
            .is_some_and(|p| p.ready),
        "newly added AI slot must be ready"
    );
}

#[test]
fn mp_host_ai_takeover_converts_offline_peer_and_attaches_ai_commander() {
    let (mut app, _dir) = common::isolated_client_app("parity_ai_takeover");
    let map_entry = app.maps.get_clamped(0).expect("map catalog entry").clone();
    let reg = app.mods.active_registry();
    let mut cfg = MatchConfig::default_skirmish(77, &map_entry.id);
    cfg.players = vec![
        PlayerSlot {
            id: PlayerId(0),
            team: TeamId(0),
            control: PlayerControl::Human,
            name: String::from("Host"),
            color_index: 0,
        },
        PlayerSlot {
            id: PlayerId(1),
            team: TeamId(1),
            control: PlayerControl::Human,
            name: String::from("DroppedGuest"),
            color_index: 1,
        },
    ];
    app.runner = MatchRunner::start_match(
        &map_entry,
        reg,
        cfg,
        GameModeKind::Multiplayer,
        RenderQuality::High,
        true,
        false,
    );
    app.screen = ClientScreen::InGame;
    app.runner.paused = true;
    app.runner.can_drop_offline_mp = true;
    app.net.is_host = true;
    app.net.match_active = true;
    app.net.roster = vec![
        LobbyPeerEntry {
            player: PlayerId(0),
            peer_id: PeerId([1; 32]),
            player_name: String::from("Host"),
            team: 0,
            mod_verified: true,
            ready: true,
            connected: true,
            ai_difficulty: None,
        },
        LobbyPeerEntry {
            player: PlayerId(1),
            peer_id: PeerId([2; 32]),
            player_name: String::from("DroppedGuest"),
            team: 1,
            mod_verified: true,
            ready: true,
            connected: false,
            ai_difficulty: None,
        },
    ];

    app.trigger_mp_ai_takeover_offline_peers();

    assert!(!app.runner.paused, "AI takeover must resume paused match");
    assert!(!app.runner.can_drop_offline_mp);
    assert!(
        app.net.is_lobby_ai(PlayerId(1)),
        "offline slot P2 must now be marked as a lobby AI slot"
    );
    assert!(
        app.net
            .roster
            .iter()
            .any(|p| p.player == PlayerId(1) && p.connected && p.player_name.contains("Computer")),
        "P2 roster entry must reflect connected AI commander"
    );
    assert_eq!(
        app.runner.ai_commanders.len(),
        1,
        "Host MatchRunner must attach a live AiCommander for the taken-over slot"
    );
}

#[test]
fn settings_bounds_sanitization_and_reset_all_defaults_with_cancel_revert() {
    let (mut app, dir) = common::isolated_client_app("parity_settings_bounds");
    let settings_path = dir.path().join("settings.toml");
    let corrupted_bounds = r#"
callsign = "VeryLongCallsignThatExceedsThirtyTwoUtf8BytesEasily123456"
sp_unit_cap = 999999
mp_unit_cap = 500000
ui_scale = 99.0
master_volume = 5.0
"#;
    std::fs::write(&settings_path, corrupted_bounds).expect("write settings");
    let loaded = ClientSettings::load_with_env_reader(&settings_path, |_| None);
    assert!(loaded.callsign.len() <= 32);
    // Positive custom caps can exceed the largest menu preset.
    assert_eq!(loaded.sp_unit_cap, 999_999);
    assert_eq!(loaded.mp_unit_cap, 500_000);
    assert!((loaded.ui_scale - 1.5).abs() < 0.01);
    assert!((loaded.master_volume - 1.0).abs() < 0.01);

    // Open Settings via UI frame so snapshot is captured, Reset All Defaults, then Cancel to revert
    app.settings.callsign = String::from("CustomAce");
    app.settings.master_volume = 0.35;
    app.screen = ClientScreen::Settings;
    let ctx = egui::Context::default();
    let raw = RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0))),
        ..RawInput::default()
    };
    let mut out = ctx.run_ui(raw, |ui| app.draw_ui(ui));
    out.textures_delta.clear();

    app.reset_all_settings_to_defaults();
    assert_eq!(app.settings.callsign, "Commander");
    assert!((app.settings.master_volume - ClientSettings::default().master_volume).abs() < 0.01);
    app.cancel_settings_changes();
    assert_eq!(app.settings.callsign, "CustomAce");
    assert!((app.settings.master_volume - 0.35).abs() < 0.01);
}

#[test]
fn encyclopedia_sort_bar_and_sim_stats_render_cleanly_for_key_units() {
    let (app, _dir) = common::isolated_client_app("parity_encyclopedia");
    let reg = app.mods.active_registry();
    let ctx = egui::Context::default();
    let mut query = String::new();
    let mut cat = UnitEncyclopediaCategory::All;
    let repair_bay_id = common::require_unit_type(&reg, &["repair_bay"]);
    let mut selected = Some(repair_bay_id);
    let mut open = true;
    let mut audio = SynthAudioEngine::default();

    let raw = RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0))),
        ..RawInput::default()
    };
    let mut out = ctx.run_ui(raw, |ui| {
        draw_unit_encyclopedia_modal(
            ui.ctx(),
            &reg,
            &mut query,
            &mut cat,
            &mut selected,
            &mut open,
            &mut audio,
        );
    });
    out.textures_delta.clear();
    assert_ne!(out.shapes.len(), 0);
    assert!(open);
    assert_eq!(selected, Some(repair_bay_id));

    let nuke_id = common::require_unit_type(&reg, &["nuke_launcher"]);
    let ext_t1_id = common::require_unit_type(&reg, &["extractor_t1"]);
    let builder_id = common::require_unit_type(&reg, &["builder"]);
    for uid in [nuke_id, ext_t1_id, builder_id] {
        selected = Some(uid);
        let raw2 = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0))),
            ..RawInput::default()
        };
        let mut out2 = ctx.run_ui(raw2, |ui| {
            draw_unit_encyclopedia_modal(
                ui.ctx(),
                &reg,
                &mut query,
                &mut cat,
                &mut selected,
                &mut open,
                &mut audio,
            );
        });
        out2.textures_delta.clear();
    }
}

#[test]
fn convert_offline_player_to_ai_preserves_slot_and_blocks_old_peer() {
    let (mut app, _dir) = common::isolated_client_app("parity_convert_ai");
    let net = &mut app.net;
    net.is_host = true;
    net.match_active = true;
    net.roster = vec![
        LobbyPeerEntry {
            player: PlayerId(0),
            peer_id: PeerId([10; 32]),
            player_name: String::from("Host"),
            team: 0,
            mod_verified: true,
            ready: true,
            connected: true,
            ai_difficulty: None,
        },
        LobbyPeerEntry {
            player: PlayerId(1),
            peer_id: PeerId([20; 32]),
            player_name: String::from("Guest"),
            team: 1,
            mod_verified: true,
            ready: true,
            connected: false,
            ai_difficulty: None,
        },
    ];
    let ok = net.convert_offline_player_to_ai_at_tick(PlayerId(1), AiDifficulty::Medium, Tick(120));
    assert!(ok);
    assert_eq!(
        net.lobby_ai_difficulty(PlayerId(1)),
        Some(AiDifficulty::Medium)
    );
    assert_eq!(net.offline_roster_players().len(), 0);
    assert!(net.active_connected_player_ids().contains(&PlayerId(1)));
}

#[test]
#[allow(clippy::too_many_lines)]
fn pass2_placement_preview_exact_reasons_per_cell_boundaries_and_fow_honesty() {
    use rw_client::{
        BuildCellState, collect_friendly_queued_blueprints, evaluate_build_ghost_cells,
    };
    use rw_types::PlayerCommand;

    let (app, _dir) = common::isolated_client_app("pass2_placement_reasons");
    let reg = app.mods.active_registry();
    let mut map_entry =
        build_tactical_arena("p2_place", "P2 Place", BiomeKind::NeonRidge, 48, 48, 2);
    // Paint a single cliff tile at (20, 22) right in the south exit clearance of a land factory at (20, 20)
    // (land_factory_t1 occupied: x=19..=21, y=19..=21; construction_padding=[0,0,0,2] -> y=19..=23).
    map_entry
        .map
        .set_tile(TilePos::new(20, 22), TerrainKind::MegastructureCliff);

    let mut cfg = MatchConfig::default_skirmish(77, &map_entry.id);
    cfg.fog_mode = Some(FogMode::None);
    cfg.nukes_enabled = false;
    cfg.starting_credits = 100_000;
    let mut world = SimWorld::with_world(map_entry.map.clone(), reg.clone(), 77, 2, cfg);

    let builder_ty = resolve_unit_type(world.registry(), &["builder"], unit_ids::BUILDER);
    let land_fac_ty = resolve_unit_type(
        world.registry(),
        &["land_factory_t1"],
        unit_ids::LAND_FACTORY,
    );
    let anti_nuke_ty = reg
        .unit_by_code_name("anti_nuke_defense")
        .expect("anti_nuke_defense in core registry")
        .id;
    let cc_ty = resolve_unit_type(
        world.registry(),
        &["command_center"],
        unit_ids::COMMAND_CENTER,
    );
    let wall_ty = reg
        .unit_by_code_name("wall_v")
        .expect("wall_v in core registry")
        .id;

    let builder = world
        .spawn_unit(
            TeamId(0),
            builder_ty,
            map_entry.map.tile_to_world_center(TilePos::new(15, 20)),
        )
        .expect("spawn builder");
    let _cc = world
        .spawn_unit(
            TeamId(0),
            cc_ty,
            world.structure_position(cc_ty, TilePos::new(10, 10)),
        )
        .expect("spawn cc");
    let _ = world.step(&[]);

    let mut input = RtsInputController::new(PlayerId(0), TeamId(0), [20.0, 20.0]);
    input.selected.insert(builder);

    // 1. Anti-Nuke Defense under `nukes_enabled == false` MUST report "Nukes disabled in match rules"
    input.mode = CommandMode::BuildPlacement(anti_nuke_ty);
    let open = map_entry.map.tile_to_world_center(TilePos::new(30, 30));
    input.update_build_ghost_with_rules(&world, [open.x.to_f32(), open.y.to_f32()], false);
    let an_ghost = input.build_ghost.expect("anti-nuke ghost");
    assert!(!an_ghost.valid);
    assert_eq!(
        an_ghost.invalid_reason,
        Some("Nukes disabled in match rules")
    );

    // 2. Sandbox-only structure (`wall_v`) in Skirmish reports "Sandbox-only structure"
    input.mode = CommandMode::BuildPlacement(wall_ty);
    input.update_build_ghost_with_rules(&world, [open.x.to_f32(), open.y.to_f32()], true);
    let wall_ghost = input.build_ghost.expect("wall_v ghost");
    assert!(!wall_ghost.valid);
    assert_eq!(wall_ghost.invalid_reason, Some("Sandbox-only structure"));

    // 3. Duplicate CommandCenter in non-sandbox reports "Only one Command Center allowed"
    input.mode = CommandMode::BuildPlacement(cc_ty);
    input.update_build_ghost_with_rules(&world, [open.x.to_f32(), open.y.to_f32()], true);
    let cc_ghost = input.build_ghost.expect("cc ghost");
    assert!(!cc_ghost.valid);
    assert_eq!(
        cc_ghost.invalid_reason,
        Some("Only one Command Center allowed")
    );

    // 4. Factory at (20, 20): anchor is valid land, exit clearance cell (20, 22) is Cliff ->
    // MUST report terrain error (NOT "Site occupied: blocked by structure") AND per-cell check
    // marks ONLY (20, 22) as Blocked clearance cell while all 9 occupied cells are Valid!
    input.mode = CommandMode::BuildPlacement(land_fac_ty);
    let anchor_pos = map_entry.map.tile_to_world_center(TilePos::new(20, 20));
    input.update_build_ghost_with_rules(
        &world,
        [anchor_pos.x.to_f32(), anchor_pos.y.to_f32()],
        true,
    );
    let cliff_ghost = input.build_ghost.expect("factory cliff ghost");
    assert!(!cliff_ghost.valid);
    assert_eq!(
        cliff_ghost.invalid_reason,
        Some("Invalid terrain: cannot construct here")
    );
    let cells = evaluate_build_ghost_cells(
        &world,
        TeamId(0),
        true,
        land_fac_ty,
        TilePos::new(20, 20),
        &[],
    );
    assert_eq!(
        cells.len(),
        15,
        "3x5 land_factory construction footprint = 15 cells"
    );
    let blocked_cells: Vec<_> = cells
        .iter()
        .filter(|c| c.state == BuildCellState::Blocked)
        .collect();
    assert_eq!(blocked_cells.len(), 1);
    assert_eq!(blocked_cells[0].tile, TilePos::new(20, 22));
    assert!(
        !blocked_cells[0].is_occupied,
        "blocked cell is in exit clearance padding"
    );

    // 5. Factory at map edge (0, 20) -> reports "Out of map bounds"
    let edge_pos = map_entry.map.tile_to_world_center(TilePos::new(0, 20));
    input.update_build_ghost_with_rules(&world, [edge_pos.x.to_f32(), edge_pos.y.to_f32()], true);
    let edge_ghost = input.build_ghost.expect("edge ghost");
    assert!(!edge_ghost.valid);
    assert_eq!(edge_ghost.invalid_reason, Some("Out of map bounds"));

    // 6. Friendly queued BuildBlueprint blocks overlapping Shift-queued build & appears in collector,
    // while enemy BuildBlueprint NEVER appears in collector!
    let enemy_builder = world
        .spawn_unit(
            TeamId(1),
            builder_ty,
            map_entry.map.tile_to_world_center(TilePos::new(40, 40)),
        )
        .expect("spawn enemy builder");
    let _ = world.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::MoveSquad {
                order_id: rw_types::OrderId(1),
                units: vec![builder],
                destination: map_entry.map.tile_to_world_center(TilePos::new(15, 25)),
                formation: rw_types::Formation::default(),
                policy: rw_types::RoutePolicy::Direct,
                queued: false,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::BuildStructure {
                builders: vec![builder],
                structure_type: land_fac_ty,
                tile: TilePos::new(30, 30),
                queued: true,
            },
        },
        SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::MoveSquad {
                order_id: rw_types::OrderId(2),
                units: vec![enemy_builder],
                destination: map_entry.map.tile_to_world_center(TilePos::new(40, 44)),
                formation: rw_types::Formation::default(),
                policy: rw_types::RoutePolicy::Direct,
                queued: false,
            },
        },
        SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::BuildStructure {
                builders: vec![enemy_builder],
                structure_type: land_fac_ty,
                tile: TilePos::new(36, 36),
                queued: true,
            },
        },
    ]);
    let bps = collect_friendly_queued_blueprints(&world, TeamId(0), None);
    assert_eq!(bps, vec![(land_fac_ty, TilePos::new(30, 30))]);

    input.update_build_ghost_with_rules_and_shift(
        &world,
        [open.x.to_f32(), open.y.to_f32()],
        true,
        true,
    );
    let bp_overlap = input.build_ghost.expect("blueprint overlap ghost");
    assert!(!bp_overlap.valid);
    assert_eq!(
        bp_overlap.invalid_reason,
        Some("Site occupied: queued blueprint")
    );

    // 7. Fog-of-War honesty in `evaluate_build_ghost_cells`: unexplored cells strictly report
    // `Unexplored` (never leaking cliff/water under shroud!), and explored tiles with hidden
    // enemy buildings remain `Valid`.
    let mut fog_cfg = MatchConfig::default_skirmish(78, &map_entry.id);
    fog_cfg.fog_mode = Some(FogMode::Los);
    let mut fog_world = SimWorld::with_world(map_entry.map.clone(), reg, 78, 2, fog_cfg);
    let _b0 = fog_world
        .spawn_unit(
            TeamId(0),
            builder_ty,
            map_entry.map.tile_to_world_center(TilePos::new(5, 5)),
        )
        .expect("spawn fog builder");
    let _ = fog_world.step(&[]);
    let shroud_cells = evaluate_build_ghost_cells(
        &fog_world,
        TeamId(0),
        false,
        land_fac_ty,
        TilePos::new(20, 20),
        &[],
    );
    assert!(
        shroud_cells
            .iter()
            .all(|c| c.state == BuildCellState::Unexplored),
        "Unexplored cells MUST NOT leak underlying cliff at (20,22): {shroud_cells:?}"
    );
    // Sanity check SimCommand construction compiles cleanly
    let _cmd = SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Stop {
            units: vec![builder],
        },
    };
}

#[test]
#[allow(clippy::too_many_lines)]
fn pass2_drag_line_placement_packs_walls_turrets_factories_and_extractors_edge_to_edge() {
    use rw_client::MAX_BUILD_DRAG_STRUCTURES;
    use rw_types::PlayerCommand;

    let (app, _dir) = common::isolated_client_app("pass2_drag_line");
    let reg = app.mods.active_registry();
    let mut map_entry = build_tactical_arena("p2_drag", "P2 Drag", BiomeKind::NeonRidge, 80, 48, 2);
    // Place 3 resource deposits along y=10 for extractor drag-line test
    for x in [12, 16, 20] {
        map_entry
            .map
            .set_tile(TilePos::new(x, 10), TerrainKind::ResourceNode);
    }
    let mut cfg = MatchConfig::default_skirmish(88, &map_entry.id);
    cfg.game_mode = String::from("sandbox");
    cfg.mode_rules = Some(rw_types::ModeRules {
        is_sandbox: true,
        ..Default::default()
    });
    cfg.fog_mode = Some(FogMode::None);
    cfg.starting_credits = 200_000;
    let mut world = SimWorld::with_world(map_entry.map.clone(), reg.clone(), 88, 2, cfg);

    let builder_ty = resolve_unit_type(world.registry(), &["builder"], unit_ids::BUILDER);
    let turret_ty = reg
        .unit_by_code_name("turret_t1")
        .expect("turret_t1 in core registry")
        .id;
    let land_fac_ty = resolve_unit_type(
        world.registry(),
        &["land_factory_t1"],
        unit_ids::LAND_FACTORY,
    );
    let repair_bay_ty = resolve_unit_type(world.registry(), &["repair_bay"], unit_ids::REPAIR_BAY);
    let ext_ty = resolve_unit_type(world.registry(), &["extractor_t1"], unit_ids::EXTRACTOR_T1);
    let wall_ty = reg
        .unit_by_code_name("wall_v")
        .expect("wall_v in core registry")
        .id;

    let builder = world
        .spawn_unit(
            TeamId(0),
            builder_ty,
            map_entry.map.tile_to_world_center(TilePos::new(10, 20)),
        )
        .expect("spawn builder");
    let _ = world.step(&[]);

    let mut input = RtsInputController::new(PlayerId(0), TeamId(0), [20.0, 20.0]);
    input.selected.insert(builder);
    let mut audio = SynthAudioEngine::default();

    // 1. Drag 2x2 turrets horizontally from (10,20) to (18,20) -> 5 edge-to-edge turrets at x=10,12,14,16,18!
    input.mode = CommandMode::BuildPlacement(turret_ty);
    let t_start = map_entry.map.tile_to_world_center(TilePos::new(10, 20));
    let t_end = map_entry.map.tile_to_world_center(TilePos::new(18, 20));
    input.begin_build_drag(
        &world,
        [t_start.x.to_f32(), t_start.y.to_f32()],
        true,
        false,
    );
    input.update_build_drag(&world, [t_end.x.to_f32(), t_end.y.to_f32()], true, false);
    let turret_tiles: Vec<TilePos> = input.build_drag_ghosts.iter().map(|g| g.tile).collect();
    assert_eq!(
        turret_tiles,
        vec![
            TilePos::new(10, 20),
            TilePos::new(12, 20),
            TilePos::new(14, 20),
            TilePos::new(16, 20),
            TilePos::new(18, 20),
        ],
        "2x2 turrets must pack cleanly edge-to-edge every 2 tiles"
    );
    let cmds = input.finish_build_drag(
        &world,
        [t_end.x.to_f32(), t_end.y.to_f32()],
        false,
        true,
        &mut audio,
    );
    assert_eq!(cmds.len(), 5);
    assert_eq!(input.mode, CommandMode::Normal);
    for (idx, cmd) in cmds.iter().enumerate() {
        match cmd {
            SimCommand::Player {
                command: PlayerCommand::BuildStructure { queued, .. },
                ..
            } => assert_eq!(*queued, idx > 0),
            other => panic!("unexpected drag build command: {other:?}"),
        }
    }

    // 2. Drag 2x1 `wall_v` (sandbox-only rectangular structure) horizontally (step 2) AND vertically (step 1) cleanly edge-to-edge!
    input.selected.clear();
    let wall_h =
        input.compute_build_drag_line(&world, wall_ty, [10.5, 25.5], [16.5, 25.5], true, false);
    assert_eq!(
        wall_h.iter().map(|g| g.tile).collect::<Vec<_>>(),
        vec![
            TilePos::new(10, 25),
            TilePos::new(12, 25),
            TilePos::new(14, 25),
            TilePos::new(16, 25),
        ],
        "2x1 wall_v horizontal drag must pack every 2 tiles"
    );
    let wall_v =
        input.compute_build_drag_line(&world, wall_ty, [10.5, 25.5], [10.5, 28.5], true, false);
    assert_eq!(
        wall_v.iter().map(|g| g.tile).collect::<Vec<_>>(),
        vec![
            TilePos::new(10, 25),
            TilePos::new(10, 26),
            TilePos::new(10, 27),
            TilePos::new(10, 28),
        ],
        "2x1 wall_v vertical drag must pack every 1 tile"
    );

    // 3. Drag 3x3 Repair Bays horizontally (with builder selected) -> step 3 cleanly edge-to-edge!
    input.selected.insert(builder);
    let bays = input.compute_build_drag_line(
        &world,
        repair_bay_ty,
        [12.5, 32.5],
        [21.5, 32.5],
        true,
        false,
    );
    assert_eq!(
        bays.iter().map(|g| g.tile).collect::<Vec<_>>(),
        vec![
            TilePos::new(12, 32),
            TilePos::new(15, 32),
            TilePos::new(18, 32),
            TilePos::new(21, 32),
        ]
    );

    // 4. Drag 3x3 Land Factories vertically (construction_padding=[0,0,0,2]) -> step 5 so exit stays clear!
    let facs_v =
        input.compute_build_drag_line(&world, land_fac_ty, [30.5, 10.5], [30.5, 22.5], true, false);
    assert_eq!(
        facs_v.iter().map(|g| g.tile).collect::<Vec<_>>(),
        vec![
            TilePos::new(30, 10),
            TilePos::new(30, 15),
            TilePos::new(30, 20),
        ],
        "Vertical factory drag must respect +2 south construction clearance"
    );

    // 5. Drag Extractors across multiple ResourceNodes at (12,10), (16,10), (20,10) -> all 3 snapped!
    let exts =
        input.compute_build_drag_line(&world, ext_ty, [12.5, 10.5], [20.5, 10.5], true, false);
    assert_eq!(
        exts.iter().map(|g| g.tile).collect::<Vec<_>>(),
        vec![
            TilePos::new(12, 10),
            TilePos::new(16, 10),
            TilePos::new(20, 10),
        ]
    );

    // 6. Long drag capped at MAX_BUILD_DRAG_STRUCTURES (29) + on_focus_lost clears drag
    input.selected.clear();
    let long_walls =
        input.compute_build_drag_line(&world, wall_ty, [4.5, 40.5], [74.5, 40.5], true, false);
    assert_eq!(long_walls.len(), MAX_BUILD_DRAG_STRUCTURES);

    input.mode = CommandMode::BuildPlacement(wall_ty);
    input.begin_build_drag(&world, [4.5, 40.5], true, false);
    assert!(input.build_drag_start_world.is_some());
    input.on_focus_lost();
    assert!(input.build_drag_start_world.is_none());
    assert_eq!(input.build_drag_ghosts.len(), 0);
}

#[test]
#[allow(clippy::too_many_lines)]
fn pass2_sell_cancel_refund_toast_and_encyclopedia_anti_nuke_range_accuracy() {
    let (app, _dir) = common::isolated_client_app("pass2_refund_enc");
    let reg = app.mods.active_registry();
    let map_entry = build_tactical_arena("p2_ref", "P2 Ref", BiomeKind::NeonRidge, 48, 48, 2);
    let mut cfg = MatchConfig::default_skirmish(91, &map_entry.id);
    cfg.fog_mode = Some(FogMode::None);
    let mut world = SimWorld::with_world(map_entry.map.clone(), reg.clone(), 91, 2, cfg);

    let turret_ty = reg
        .unit_by_code_name("turret_t1")
        .expect("turret_t1 in core registry")
        .id;
    let anti_nuke_ty = reg
        .unit_by_code_name("anti_nuke_defense")
        .expect("anti_nuke_defense in core registry")
        .id;
    let builder_ty = resolve_unit_type(world.registry(), &["builder"], unit_ids::BUILDER);
    let heavy_tank_ty = reg
        .unit_by_code_name("heavy_tank")
        .expect("heavy_tank in core registry")
        .id;

    // 1. Verify Anti-Nuke spec strategic range normalization gives 110.0t detect / 50.0t cover
    let an_prof = world.unit_profile(anti_nuke_ty);
    let an_spec = an_prof.anti_nuke_spec.expect("anti_nuke_spec");
    assert!(
        (an_spec.intercept_radius.to_f32() - 110.0).abs() < 0.5,
        "Anti-Nuke detect radius must normalize to ~110.0t"
    );
    assert!(
        (an_spec.target_intercept_radius.to_f32() - 50.0).abs() < 0.5,
        "Anti-Nuke cover radius must normalize to ~50.0t"
    );

    // Render Encyclopedia modal with Anti-Nuke selected to verify Footprint & Anti-Nuke rows paint cleanly
    let ctx = egui::Context::default();
    let mut query = String::new();
    let mut cat = UnitEncyclopediaCategory::Buildings;
    let mut selected = Some(anti_nuke_ty);
    let mut open = true;
    let mut audio = SynthAudioEngine::default();
    let raw = RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0))),
        ..RawInput::default()
    };
    let mut out = ctx.run_ui(raw, |ui| {
        draw_unit_encyclopedia_modal(
            ui.ctx(),
            &reg,
            &mut query,
            &mut cat,
            &mut selected,
            &mut open,
            &mut audio,
        );
    });
    out.textures_delta.clear();
    assert_ne!(out.shapes.len(), 0);

    // 2. Verify Sell toast includes exact expected credit refund (`+$...`) and combat-denial `+$0`
    let cc_ty = reg
        .unit_by_code_name("command_center")
        .expect("command_center")
        .id;
    let _ = world
        .spawn_unit(
            TeamId(0),
            cc_ty,
            world.structure_position(cc_ty, TilePos::new(4, 4)),
        )
        .expect("spawn team 0 hq");
    let t_id = world
        .spawn_unit(
            TeamId(0),
            turret_ty,
            world.structure_position(turret_ty, TilePos::new(16, 16)),
        )
        .expect("spawn turret");
    let mut input = RtsInputController::new(PlayerId(0), TeamId(0), [16.0, 16.0]);
    input.selected.insert(t_id);
    let sell_cmds = input.issue_sell_or_revert_selected(&world, false);
    assert_eq!(sell_cmds.len(), 1);
    let toast_txt = input.toast.as_ref().expect("sell toast").text.clone();
    assert!(
        toast_txt.contains("+$") && !toast_txt.contains("+$0"),
        "Healthy turret sell toast must display non-zero credit refund: {toast_txt}"
    );

    // Damaged below 50% HP within 100 ticks via real combat -> combat-denial `$0` feedback
    for i in 0..4 {
        let _ = world.spawn_unit(
            TeamId(1),
            heavy_tank_ty,
            map_entry.map.tile_to_world_center(TilePos::new(20 + i, 16)),
        );
    }
    let mut damaged_below_half = false;
    for _ in 0..240 {
        let _ = world.step(&[]);
        if let Some(u) = world.unit(t_id)
            && u.hp.saturating_mul(2) < u.max_hp
            && u.last_damaged_tick.is_some()
        {
            damaged_below_half = true;
            break;
        }
    }
    assert!(
        damaged_below_half,
        "enemy heavy tanks must damage turret below 50% HP"
    );
    let _ = input.issue_sell_or_revert_selected(&world, false);
    let denied_txt = input.toast.as_ref().expect("denied toast").text.clone();
    assert!(
        denied_txt.contains("+$0") && denied_txt.contains("combat damaged"),
        "Recently combat-damaged <50% HP sell toast must report $0 combat denial: {denied_txt}"
    );

    // 3. Cancel construction toast displays exact 100% upfront refund on a real construction site
    let b_id = world
        .spawn_unit(
            TeamId(0),
            builder_ty,
            map_entry.map.tile_to_world_center(TilePos::new(10, 32)),
        )
        .expect("spawn builder");
    let build_events = world.step(&[rw_sim::SimCommand::Player {
        player: PlayerId(0),
        command: rw_types::PlayerCommand::BuildStructure {
            builders: vec![b_id],
            structure_type: turret_ty,
            tile: TilePos::new(12, 32),
            queued: false,
        },
    }]);
    let site_id = build_events
        .spawned
        .first()
        .expect("spawned turret construction site")
        .unit;
    let expected_cost = world.unit_profile(turret_ty).cumulative_cost;
    input.selected.clear();
    input.selected.insert(site_id);
    let cancel_cmds = input.issue_cancel_action_selected(&world);
    assert_eq!(cancel_cmds.len(), 1);
    let cancel_txt = input.toast.as_ref().expect("cancel toast").text.clone();
    assert!(
        cancel_txt.contains(&format!("+${expected_cost}")),
        "CancelConstruction toast must report exact +${expected_cost} refund: {cancel_txt}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn pass3_ping_palette_no_clickthrough_and_air_layer_picking() {
    let (mut app, _dir) = common::isolated_client_app("pass3_pick_ping");
    let reg = app.mods.active_registry();
    let map_entry = build_tactical_arena("p3_pick", "P3 Pick", BiomeKind::NeonRidge, 48, 48, 2);
    let mut cfg = MatchConfig::default_skirmish(101, &map_entry.id);
    cfg.fog_mode = Some(FogMode::None);
    let mut world = SimWorld::with_world(map_entry.map.clone(), reg.clone(), 101, 2, cfg);

    let fac_ty = reg
        .unit_by_code_name("land_factory_t1")
        .expect("land_factory_t1")
        .id;
    let tank_ty = reg.unit_by_code_name("tank").expect("tank").id;
    let gunship_ty = reg.unit_by_code_name("gunship").expect("gunship").id;

    let site_tile = TilePos::new(20, 20);
    let fac_pos = world.structure_position(fac_ty, site_tile);
    let fac_id = world
        .spawn_unit(TeamId(0), fac_ty, fac_pos)
        .expect("spawn factory");
    let tank_id = world
        .spawn_unit(TeamId(0), tank_ty, fac_pos)
        .expect("spawn overlapping tank");
    let gunship_cruise = world.unit_profile(gunship_ty).cruise_altitude;
    let gunship_id = world
        .spawn_airborne_unit(TeamId(0), gunship_ty, fac_pos, gunship_cruise)
        .expect("spawn overlapping airborne gunship");
    // Step a couple of ticks so aircraft altitude settles above ground
    for _ in 0..10 {
        let _ = world.step(&[]);
    }

    let gunship = world.unit(gunship_id).expect("gunship alive").clone();
    let alt = gunship.altitude.to_f32();
    assert!(alt > 0.5, "gunship must have airborne altitude: {alt}");
    let vis_y_off = rw_client::input::unit_visual_y_offset(&world, &gunship);
    assert!(
        vis_y_off > 0.5,
        "gunship visual lift must be airborne: {vis_y_off}"
    );

    let mut input = RtsInputController::new(PlayerId(0), TeamId(0), [20.0, 20.0]);
    let mut audio = SynthAudioEngine::default();

    // 1. Clicking at ground (x, y) selects the unit closest to (x, y) (the ground tank/factory),
    // while clicking at lifted visual center (x, y - rendered_altitude * 0.35) selects the gunship!
    input.left_click_select(
        &world,
        [gunship.pos.x.to_f32(), gunship.pos.y.to_f32() - vis_y_off],
        [1280.0, 720.0],
        false,
        1.0,
        &mut audio,
    );
    assert!(
        input.selected.contains(&gunship_id) && input.selected.len() == 1,
        "Click at lifted airborne visual center must select airborne gunship: {:?}",
        input.selected
    );

    // 2. Clicking near the top of the lifted airborne sprite (above ground reach) still selects gunship!
    let lifted_click = [
        gunship.pos.x.to_f32(),
        gunship.pos.y.to_f32() - vis_y_off - 0.55,
    ];
    input.selected.clear();
    input.left_click_select(
        &world,
        lifted_click,
        [1280.0, 720.0],
        false,
        2.0,
        &mut audio,
    );
    assert!(
        input.selected.contains(&gunship_id),
        "Clicking lifted aircraft sprite must select gunship"
    );

    // 3. Box-selecting around the lifted aircraft sprite (strictly above ground pos) selects gunship!
    input.selected.clear();
    let vis_y = gunship.pos.y.to_f32() - vis_y_off;
    let bx = gunship.pos.x.to_f32();
    let count = input.finish_box_select(
        &world,
        [bx - 0.5, vis_y - 0.4, bx + 0.5, vis_y + 0.15],
        false,
        &mut audio,
    );
    assert!(
        count >= 1 && input.selected.contains(&gunship_id),
        "Box-select around lifted aircraft visual position must select gunship"
    );

    // 4. Without gunship, overlapping mobile ground unit beats structure!
    let _ = world.step(&[rw_sim::SimCommand::SandboxDestroyUnit { unit: gunship_id }]);
    let tank_pos = world.unit(tank_id).expect("tank alive").pos;
    input.left_click_select(
        &world,
        [tank_pos.x.to_f32(), tank_pos.y.to_f32()],
        [1280.0, 720.0],
        false,
        3.0,
        &mut audio,
    );
    assert!(
        input.selected.contains(&tank_id) && !input.selected.contains(&fac_id),
        "Mobile ground unit overlapping structure must win single-click selection"
    );

    // 5. Ping palette click-through prevention: clicking inside the open ping palette must NOT
    //    drop a phantom ping onto the battlefield on the same frame!
    app.launch_skirmish(false);
    app.runner.input.show_ping_palette = true;
    app.runner.input.mode = CommandMode::TeamPing;
    app.runner.tactical_pings.clear();
    let ctx = egui::Context::default();
    let vp = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0));
    // Frame 1: measure layout so egui knows the ping palette area
    let mut out1 = ctx.run_ui(
        RawInput {
            screen_rect: Some(vp),
            ..RawInput::default()
        },
        |ui| {
            let _ = rw_client::hud::draw_in_game_hud(
                ui,
                &mut app.runner,
                &mut app.path_bridge,
                &app.mods,
                &mut app.audio,
                false,
                rw_render::RenderQuality::High,
            );
        },
    );
    out1.textures_delta.clear();
    // Find the first ping button position inside the ping palette (below top-left micro controls)
    let click_pos = Pos2::new(206.0, 66.0);
    // Frame 2: press & release primary button over the ping palette
    let mut click_input = RawInput {
        screen_rect: Some(vp),
        ..RawInput::default()
    };
    click_input
        .events
        .push(egui::Event::PointerMoved(click_pos));
    click_input.events.push(egui::Event::PointerButton {
        pos: click_pos,
        button: egui::PointerButton::Primary,
        pressed: true,
        modifiers: egui::Modifiers::NONE,
    });
    click_input.events.push(egui::Event::PointerButton {
        pos: click_pos,
        button: egui::PointerButton::Primary,
        pressed: false,
        modifiers: egui::Modifiers::NONE,
    });
    let mut out2 = ctx.run_ui(click_input, |ui| {
        let _ = rw_client::hud::draw_in_game_hud(
            ui,
            &mut app.runner,
            &mut app.path_bridge,
            &app.mods,
            &mut app.audio,
            false,
            rw_render::RenderQuality::High,
        );
    });
    out2.textures_delta.clear();
    assert!(
        app.runner.tactical_pings.is_empty(),
        "Clicking a button inside the ping palette MUST NOT leak a phantom ping onto the battlefield!"
    );
}

#[test]
fn pass3_sell_refund_exactness_for_in_progress_nuke_and_blueprint_construction_overlap() {
    let (app, _dir) = common::isolated_client_app("pass3_nuke_ref_bp");
    let reg = app.mods.active_registry();
    let map_entry = build_tactical_arena("p3_ref", "P3 Ref", BiomeKind::NeonRidge, 48, 48, 2);
    let mut cfg = MatchConfig::default_skirmish(102, &map_entry.id);
    cfg.fog_mode = Some(FogMode::None);
    cfg.starting_credits = 100_000;
    let mut world = SimWorld::with_world(map_entry.map.clone(), reg.clone(), 102, 2, cfg);

    let silo_ty = reg
        .unit_by_code_name("nuke_launcher")
        .expect("nuke_launcher")
        .id;
    let silo_id = world
        .spawn_unit(
            TeamId(0),
            silo_ty,
            world.structure_position(silo_ty, TilePos::new(16, 16)),
        )
        .expect("spawn nuke silo");
    // Queue 1 nuke missile and advance 10 ticks so nuke_build_queue == 1 && nuke_build_progress > 0
    let _ = world.step(&[rw_sim::SimCommand::QueueNukeMissile {
        team: TeamId(0),
        silo: silo_id,
        count: 1,
    }]);
    for _ in 0..10 {
        let _ = world.step(&[]);
    }
    let silo_state = world.unit(silo_id).expect("silo alive");
    assert_eq!(silo_state.nuke_build_queue, 1);
    assert!(silo_state.nuke_build_progress > 0);

    let credits_before = world.team_credits(TeamId(0));
    let mut input = RtsInputController::new(PlayerId(0), TeamId(0), [16.0, 16.0]);
    input.selected.insert(silo_id);
    let sell_cmds = input.issue_sell_or_revert_selected(&world, false);
    let toast_txt = input.toast.as_ref().expect("sell toast").text.clone();
    let _ = world.step(&sell_cmds);
    let actual_refund = world.team_credits(TeamId(0)) - credits_before;
    assert!(
        toast_txt.contains(&format!("+${actual_refund}")),
        "Sell toast MUST match exact SimWorld refund +${actual_refund} without double-counting in-progress nuke: {toast_txt}"
    );

    // Queued blueprints reserve their full construction footprint.
    // A queued Land Factory at (24, 20) reserves exit lane tiles at y=22..23.
    // An Extractor on a resource node at (24, 22) must be marked Blocked in evaluate_build_ghost_cells!
    let mut map_with_node = map_entry.map;
    let node_tile = TilePos::new(24, 22);
    let node_idx = usize::try_from(node_tile.y).unwrap() * usize::from(map_with_node.width)
        + usize::try_from(node_tile.x).unwrap();
    map_with_node.tiles[node_idx] = rw_types::TerrainKind::ResourceNode;
    let mut cfg2 = MatchConfig::default_skirmish(103, "p3_bp");
    cfg2.fog_mode = Some(FogMode::None);
    let world2 = SimWorld::with_world(map_with_node, reg.clone(), 103, 2, cfg2);
    let land_fac_ty = reg
        .unit_by_code_name("land_factory_t1")
        .expect("land_factory_t1")
        .id;
    let ext_ty = reg
        .unit_by_code_name("extractor_t1")
        .expect("extractor_t1")
        .id;
    let turret_ty = reg.unit_by_code_name("turret_t1").expect("turret_t1").id;
    let queued = vec![(land_fac_ty, TilePos::new(24, 20))];
    // P2CU-116: Match `SimWorld::has_overlapping_queued_blueprint_for` (`occupied` for resource-node
    // extractors vs `blocking` incl. exit lane for normal land structures like `turret_t1`).
    let turret_cells = rw_client::input::evaluate_build_ghost_cells(
        &world2,
        TeamId(0),
        true,
        turret_ty,
        node_tile,
        &queued,
    );
    assert!(
        turret_cells
            .iter()
            .any(|c| c.tile == node_tile && c.state == rw_client::input::BuildCellState::Blocked),
        "Queued Land Factory construction exit lane MUST block overlapping non-extractor blueprint cell: {turret_cells:?}"
    );
    let ext_body_cells = rw_client::input::evaluate_build_ghost_cells(
        &world2,
        TeamId(0),
        true,
        ext_ty,
        TilePos::new(24, 20),
        &queued,
    );
    assert!(
        ext_body_cells.iter().any(|c| c.tile == TilePos::new(24, 20)
            && c.state == rw_client::input::BuildCellState::Blocked),
        "Queued Land Factory occupied body MUST block overlapping Extractor blueprint cell: {ext_body_cells:?}"
    );
}

#[test]
fn pass3_encyclopedia_and_tooltips_match_live_sim_weapon_salvo_dps() {
    use rw_client::hud::{estimate_unit_dps, format_unit_attack_cadence, format_unit_stat_tooltip};

    let (app, _dir) = common::isolated_client_app("pass3_enc_dps");
    let reg = app.mods.active_registry();

    // P2CU-009 / P2CU-030 / P2CU-031: Independent ground-truth weapon DPS & build-time assertions
    // against raw WeaponProto / UnitSimProfile rules (NO tautological self-comparison!).
    // 1. Nautilus Surfaced (6×35/5s = 42 DPS) vs Submerged (6×50/5s = 60 DPS) MUST take max (60),
    //    NEVER sum mutually exclusive forms into 102 DPS!
    let naut_id = common::require_unit_type(&reg, &["nautilus"]);
    let naut_dps = estimate_unit_dps(&reg, naut_id);
    assert!(
        (naut_dps - 60.0).abs() < 1.5,
        "Nautilus peak DPS must be ~60 (max of surfaced/submerged, never 102 sum): got {naut_dps}"
    );

    // 2. Heavy Tank has linked ground+air turrets sharing one reload clock: DPS must equal max
    //    channel rather than summing ground + air!
    let ht_id = common::require_unit_type(&reg, &["heavy_tank"]);
    let ht_proto = reg.unit(ht_id).expect("heavy_tank");
    let ht_readout = rw_client::hud::describe_unit_weapons(None, &reg, ht_proto, None);
    assert!(
        ht_readout.has_linked_channels,
        "Heavy Tank must report linked reload channels"
    );
    let max_single_ch = ht_readout
        .channels
        .iter()
        .map(|c| c.dps)
        .fold(0.0_f32, f32::max);
    let ht_dps = estimate_unit_dps(&reg, ht_id);
    assert!(
        (ht_dps - max_single_ch).abs() < 0.5,
        "Heavy Tank linked DPS ({ht_dps}) must equal max single channel ({max_single_ch}), not sum"
    );

    // 3. `submerged_target_only` weapons (e.g. `carrier_torpedo`) MUST NOT be classified as hits_ground!
    for proto in &reg.units {
        let readout = rw_client::hud::describe_unit_weapons(None, &reg, proto, None);
        for ch in &readout.channels {
            if ch.domains == ["Sub"] {
                assert!(
                    !ch.hits_ground,
                    "Submerged-only weapon '{}' on {} must not set hits_ground=true",
                    ch.name, proto.code_name
                );
            }
        }
    }

    // 4. Global ordnance structures (`nuke_launcher`, `anti_nuke_defense`) MUST report 0.0 DPS.
    for slug in ["nuke_launcher", "anti_nuke_defense"] {
        let uid = common::require_unit_type(&reg, &[slug]);
        assert!(
            estimate_unit_dps(&reg, uid) < 0.01,
            "{slug} must report 0.0 sustained DPS"
        );
    }

    // 5. P2CU-030: `effective_unit_build_time_secs` includes `construction_level`/`tech_level`
    //    divisor (`experimental_factory` = ~95.2s, NOT 47.6s).
    let exp_fac_id = common::require_unit_type(&reg, &["experimental_factory"]);
    let exp_fac_proto = reg.unit(exp_fac_id).expect("experimental_factory");
    let exp_fac_prof = app.runner.world.unit_profile(exp_fac_id);
    let exp_fac_secs = rw_client::hud::effective_unit_build_time_secs(
        Some(&app.runner.world),
        exp_fac_proto,
        exp_fac_prof,
    );
    assert!(
        (exp_fac_secs - 95.238).abs() < 1.5,
        "experimental_factory build time must be ~95.2s (divisor 2x), got {exp_fac_secs}"
    );

    // Spot-check multi-barrel units whose salvo_count lives in WeaponSimProfile (not TOML traits)
    let exp_tank = reg
        .unit_by_code_name("experimental_tank")
        .expect("experimental_tank");
    let (exp_cadence, _) = format_unit_attack_cadence(&reg, exp_tank.id).expect("exp tank cadence");
    assert!(
        exp_cadence.contains("×4/"),
        "Experimental Tank cadence must show 4x quad cannon salvo: {exp_cadence}"
    );
    let exp_tip = format_unit_stat_tooltip(&app.runner, exp_tank.id, None, None);
    assert!(
        exp_tip.contains("×4/"),
        "Experimental Tank tooltip must show 4x quad cannon salvo: {exp_tip}"
    );

    let nautilus = reg.unit_by_code_name("nautilus").expect("nautilus");
    let (naut_cadence, _) =
        format_unit_attack_cadence(&reg, nautilus.id).expect("nautilus cadence");
    assert!(
        naut_cadence.contains("×6/"),
        "Nautilus cadence must show 6x salvo: {naut_cadence}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn pass3_mp_nostr_dedup_stale_ready_reset_duplicate_launch_and_save_resync_parity() {
    use rw_client::adapters::{NOSTR_LOBBY_STALE_TTL_SECS, deduplicate_and_filter_nostr_lobbies};
    use rw_client::match_runner::resolve_save_ai_difficulties;
    use rw_net::{LobbyAnnouncement, NostrKeypair, sign_lobby_announcement};

    // 1. Nostr discovery deduplication, stale TTL, and closed-room filtering
    let kp = NostrKeypair::generate_ephemeral().expect("nostr keypair");
    let host_peer = kp.peer_id();
    let now_s = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("unix epoch")
        .as_secs();
    let min_ts = now_s.saturating_sub(NOSTR_LOBBY_STALE_TTL_SECS);

    let make_ev = |room: &str, players: u8, max_p: u8, ts: u64| {
        let ticket = rw_types::RoomTicket {
            version: 1,
            mode: rw_types::P2pMode::NostrP2p,
            room_code: room.to_owned(),
            host_peer,
            cert_fingerprint: [3_u8; 32],
            direct_addrs: vec![String::from("127.0.0.1:37777")],
            nostr_relays: Vec::new(),
            map_hash: [1_u8; 32],
            mod_registry_hash: [2_u8; 32],
        };
        let ann = LobbyAnnouncement {
            room_code: room.to_owned(),
            room_name: format!("Host · {room}"),
            host_name: String::from("Host"),
            host_peer,
            quic_addr: String::from("127.0.0.1:37777"),
            map_id: String::from("dual_ridge"),
            biome: BiomeKind::NeonRidge,
            fog_mode: FogMode::Los,
            player_count: players,
            max_players: max_p,
            map_hash: [1_u8; 32],
            mod_bundle_hash: [2_u8; 32],
            ticket_rw1: ticket.encode_rw1().expect("encode ticket"),
            timestamp_unix_s: ts,
        };
        sign_lobby_announcement(&kp, &ann, ts).expect("sign lobby announcement")
    };
    let ev_old = make_ev("ROOM-A", 1, 4, now_s - 60);
    let ev_new = make_ev("ROOM-A", 3, 4, now_s - 10);
    let ev_stale = make_ev("ROOM-STALE", 2, 4, min_ts - 5);
    let ev_closed = make_ev("ROOM-CLOSED", 0, 4, now_s - 5);
    let filtered =
        deduplicate_and_filter_nostr_lobbies(&[ev_old, ev_new, ev_stale, ev_closed], min_ts);
    assert_eq!(filtered.len(), 1, "Must keep only 1 deduplicated live room");
    assert_eq!(filtered[0].room_code, "ROOM-A");
    assert_eq!(
        filtered[0].player_count, 3,
        "NIP-33 dedup must keep newest event"
    );

    // 2. Host spectator toggle resets human ready states & duplicate launch is rejected
    let (mut app, _dir) = common::isolated_client_app("pass3_mp_lobby");
    let map_entry = app.maps.get_clamped(0).expect("map").clone();
    let mod_hash = app.mods.registry_hash();
    app.net
        .host_room(rw_types::P2pMode::DirectTicket, &map_entry, mod_hash)
        .expect("host room");
    let _ai_pid = app.net.add_lobby_ai().expect("add AI");
    assert!(app.net.toggle_local_ready());
    assert!(app.net.roster[0].ready);
    // Toggle spectator on Host -> resets ready to false
    app.net.set_spectator(PlayerId(0), true);
    assert!(
        !app.net.roster[0].ready,
        "Host spectator toggle must reset human ready state"
    );
    app.net.set_spectator(PlayerId(0), false);
    assert!(app.try_host_start_multiplayer_match(&map_entry.id, 777));
    assert!(
        !app.try_host_start_multiplayer_match(&map_entry.id, 778),
        "Simultaneous/duplicate Host StartMatch must be rejected once match_active == true"
    );
    app.net.send_return_to_battleroom();
    assert!(
        !app.net.roster[0].ready,
        "Returning to battleroom must reset human ready state"
    );

    // 3. Mid-action Save/Load & StateResync preserves pending_commands, AI state, and AI takeover!
    let reg = app.mods.active_registry();
    let arena = build_tactical_arena("p3_save", "P3 Save", BiomeKind::NeonRidge, 48, 48, 2);
    let mut cfg = MatchConfig::default_skirmish(104, &arena.id);
    // Two Human slots initially; slot P1 will receive mid-match AI takeover!
    cfg.players[1].control = rw_types::PlayerControl::Human;
    let mut runner = MatchRunner::start_match(
        &arena,
        reg.clone(),
        cfg,
        GameModeKind::Skirmish,
        rw_render::RenderQuality::High,
        true,
        false,
    );
    assert!(runner.attach_ai_takeover_for_player(PlayerId(1), rw_ai::AiDifficulty::Hard));
    for _ in 0..15 {
        runner.step_single_tick(rw_render::RenderQuality::High);
    }
    // Enqueue an un-stepped pending command right before saving
    let p0_unit = runner
        .world
        .units()
        .dense_slice()
        .iter()
        .find(|u| u.team == TeamId(0))
        .expect("p0 unit")
        .id;
    runner.enqueue_command(rw_sim::SimCommand::Player {
        player: PlayerId(0),
        command: rw_types::PlayerCommand::Move {
            units: vec![p0_unit],
            destination: rw_types::Vec2Fx::new(
                rw_types::Fixed::from_int(24),
                rw_types::Fixed::from_int(24),
            ),
            queued: false,
            policy: rw_types::RoutePolicy::Direct,
            order_id: rw_types::OrderId(1),
        },
    });
    let save = runner
        .capture_match_save("pass3-mid-action")
        .expect("capture pass3 save");
    assert!(
        !save.pending_commands.is_empty(),
        "capture_match_save MUST persist queued pending_commands"
    );
    assert!(
        save.ai_commander_states
            .iter()
            .any(|(pid, _)| *pid == PlayerId(1)),
        "capture_match_save MUST persist AI takeover commander state"
    );
    let resolved_diffs = resolve_save_ai_difficulties(&save);
    assert_eq!(
        resolved_diffs.get(&PlayerId(1)),
        Some(&rw_ai::AiDifficulty::Hard),
        "resolve_save_ai_difficulties MUST preserve AI-takeover slot difficulty"
    );

    let save_bytes = save.to_bytes().expect("encode MatchSave");
    let decoded_save = rw_net::MatchSave::from_bytes(&save_bytes).expect("decode MatchSave");
    let mut loaded = MatchRunner::from_match_save(
        &decoded_save,
        &arena,
        reg.clone(),
        None,
        &std::collections::BTreeMap::new(),
        rw_render::RenderQuality::High,
    )
    .expect("from_match_save");
    assert_eq!(
        loaded
            .capture_match_save("paused")
            .expect("capture paused")
            .pending_commands,
        decoded_save.pending_commands,
        "resume must preserve every pending command and its stamp"
    );
    loaded.attach_ai_with_difficulties(&resolve_save_ai_difficulties(&decoded_save));
    loaded
        .restore_saved_ai_commander_states(&decoded_save.ai_commander_states)
        .expect("saved AI commander states must restore cleanly");
    // Verify the AI-takeover slot was automatically re-attached & restored (not a frozen zombie!)
    let re_saved = loaded
        .capture_match_save("pass3-after-load")
        .expect("capture re_saved");
    assert!(
        re_saved
            .ai_commander_states
            .iter()
            .any(|(pid, _)| *pid == PlayerId(1)),
        "Loaded .rws save MUST re-attach and restore AI-takeover commander for Human slot P1!"
    );

    // Also verify apply_state_resync restores AI commander states cleanly
    loaded.input.mode = CommandMode::NukeTarget;
    let resync_tick = loaded
        .apply_state_resync(
            &decoded_save,
            &arena,
            &reg,
            None,
            rw_render::RenderQuality::High,
        )
        .expect("apply_state_resync");
    assert_eq!(resync_tick, decoded_save.expected_checksum.tick);
    assert_eq!(
        loaded.input.mode,
        CommandMode::Normal,
        "apply_state_resync must reset stale modal cursor mode"
    );
    let post_resync = loaded
        .capture_match_save("pass3-post-resync")
        .expect("capture post_resync");
    assert!(
        post_resync
            .ai_commander_states
            .iter()
            .any(|(pid, _)| *pid == PlayerId(1)),
        "apply_state_resync must preserve/restore AI commander states"
    );
}

#[test]
fn pass4_kick_ban_60s_host_team_ready_reset_and_chat_antispam() {
    use std::time::{Duration, Instant};

    let (mut app, _dir) = common::isolated_client_app("pass4_mp_rules");
    let net = &mut app.net;
    net.is_host = true;
    net.match_active = false;
    net.set_host_max_players(4);

    let guest_peer = PeerId([0x42; 32]);
    net.roster = vec![
        LobbyPeerEntry {
            player: PlayerId(0),
            peer_id: PeerId([0x01; 32]),
            player_name: String::from("Host (Host)"),
            team: 0,
            mod_verified: true,
            ready: true,
            connected: true,
            ai_difficulty: None,
        },
        LobbyPeerEntry {
            player: PlayerId(1),
            peer_id: guest_peer,
            player_name: String::from("Guest"),
            team: 1,
            mod_verified: true,
            ready: true,
            connected: true,
            ai_difficulty: None,
        },
    ];

    // 1. Host changing own team via `request_team_change` must reset human ready states
    net.request_team_change(TeamId(2))
        .expect("host team change");
    assert!(
        net.roster.iter().all(|p| !p.ready),
        "Host request_team_change must reset human ready states"
    );

    // Re-ready and verify no-op same-team change preserves ready states
    for p in &mut net.roster {
        p.ready = true;
    }
    net.request_team_change(TeamId(2)).expect("same-team no-op");
    assert!(
        net.roster.iter().all(|p| p.ready),
        "No-op Host request_team_change must preserve ready states"
    );

    // 2. Host per-peer chat anti-spam throttles >5 messages in 4 s window and recovers afterwards
    let t0 = Instant::now();
    for i in 0..rw_client::adapters::CHAT_RATE_LIMIT_MAX_MSGS {
        assert!(
            net.allow_peer_chat_message(PlayerId(1), t0 + Duration::from_millis(i as u64 * 100)),
            "message {i} within burst budget must pass"
        );
    }
    assert!(
        !net.allow_peer_chat_message(PlayerId(1), t0 + Duration::from_millis(600)),
        "6th message within 4 s window must be rate-limited"
    );
    assert!(
        net.allow_peer_chat_message(
            PlayerId(1),
            t0 + rw_client::adapters::CHAT_RATE_LIMIT_WINDOW + Duration::from_millis(10)
        ),
        "message after sliding window expires must pass"
    );

    // 3. Kicking a player in battleroom records a 60-second temporary kick ban
    assert!(!net.is_peer_kick_banned(guest_peer));
    net.kick_player(PlayerId(1), "Spamming lobby");
    assert!(
        net.is_peer_kick_banned(guest_peer),
        "Kicked peer must be temporarily banned for 60 s (RW banTimeInSecondsAfterKick)"
    );
    net.clear_kick_bans();
    assert!(!net.is_peer_kick_banned(guest_peer));
}

#[test]
fn pass4_war_log_coalescing_ping_rate_limit_and_muted_chat_notice() {
    use rw_client::match_runner::{
        PING_RATE_LIMIT_MAX, PING_RATE_LIMIT_WINDOW_TICKS, TacticalPingKind, WarLogKind,
    };

    let (app, _dir) = common::isolated_client_app("pass4_warlog_ping_chat");
    let reg = app.mods.active_registry();
    let arena = build_tactical_arena("p4_wl", "P4 WL", BiomeKind::NeonRidge, 48, 48, 2);
    let cfg = MatchConfig::default_skirmish(404, &arena.id);
    let mut runner = MatchRunner::start_match(
        &arena,
        reg,
        cfg,
        GameModeKind::Skirmish,
        RenderQuality::High,
        true,
        false,
    );

    // 1. Nearby matching War Log entries coalesce within 15 tiles and 5 s (`(x2)` / `(x3)`)
    runner.push_war_log(
        WarLogKind::UnitCreated,
        "Heavy Tank built",
        Some([10.0, 10.0]),
    );
    runner.push_war_log(
        WarLogKind::UnitCreated,
        "Heavy Tank built",
        Some([18.0, 12.0]),
    );
    runner.push_war_log(
        WarLogKind::UnitCreated,
        "Heavy Tank built",
        Some([12.0, 14.0]),
    );
    assert_eq!(runner.war_log.len(), 1);
    assert_eq!(runner.war_log[0].count, 3);
    assert_eq!(runner.war_log[0].text, "Heavy Tank built (x3)");

    // Distant event (> 15 tiles away) stays separate
    runner.push_war_log(
        WarLogKind::UnitCreated,
        "Heavy Tank built",
        Some([40.0, 40.0]),
    );
    assert_eq!(runner.war_log.len(), 2);
    assert_eq!(runner.war_log[1].count, 1);

    // 2. Tactical ping rate limiter allows 4 pings per 5 s window, throttles 5th, then recovers
    runner.war_log.clear();
    runner.tactical_pings.clear();
    for i in 0..PING_RATE_LIMIT_MAX {
        assert!(runner.can_emit_tactical_ping());
        let step_f = f32::from(u8::try_from(i).unwrap_or(0));
        runner.emit_tactical_ping([10.0 + step_f * 5.0, 10.0], TacticalPingKind::Attack);
    }
    assert_eq!(runner.tactical_pings.len(), PING_RATE_LIMIT_MAX);
    assert!(!runner.can_emit_tactical_ping());
    runner.emit_tactical_ping([30.0, 30.0], TacticalPingKind::Defend);
    assert_eq!(
        runner.tactical_pings.len(),
        PING_RATE_LIMIT_MAX,
        "5th ping inside 5 s window must be rate-limited"
    );
    for _ in 0..PING_RATE_LIMIT_WINDOW_TICKS {
        runner.world.step_tick();
    }
    assert!(runner.can_emit_tactical_ping());
    runner.emit_tactical_ping([30.0, 30.0], TacticalPingKind::Defend);
    assert_eq!(runner.tactical_pings.len(), PING_RATE_LIMIT_MAX + 1);

    // 3. One-time muted-chat notice when `show_player_chat == false`
    runner.input.show_player_chat = false;
    runner.input.toast = None;
    runner.receive_remote_chat_message("Ally", TeamId(0), false, "Ready to push?");
    assert!(
        runner
            .input
            .toast
            .as_ref()
            .is_some_and(|t| t.text.contains("muted in Settings")),
        "First remote chat while muted must trigger RW one-time muted-chat notice"
    );
    runner.input.toast = None;
    runner.receive_remote_chat_message("Ally", TeamId(0), false, "Hello?");
    assert!(
        runner.input.toast.is_none(),
        "Second remote chat while still muted must NOT re-spam the one-time notice"
    );
    // Re-enabling chat resets the one-time notice flag
    runner.input.show_player_chat = true;
    runner.receive_remote_chat_message("Ally", TeamId(0), false, "Back online");
    runner.input.show_player_chat = false;
    runner.input.toast = None;
    runner.receive_remote_chat_message("Ally", TeamId(0), false, "Muted again");
    assert!(runner.input.toast.is_some());
}

fn withdraw_scout(world: &mut SimWorld, scout: UnitId, tiles: &[TilePos]) {
    world.step(&[]);
    world.step(&[SimCommand::SandboxDestroyUnit { unit: scout }]);
    world.step_ticks(110 - world.tick().0);
    for &tile in tiles {
        assert_eq!(world.fog().tile_state(TeamId(0), tile), FogState::Visible);
    }
    world.step_tick();
    for &tile in tiles {
        assert_eq!(world.fog().tile_state(TeamId(0), tile), FogState::Explored);
    }
}

#[test]
fn pass4_map_ping_settings_audio_pause_focus_and_remembered_fog_ghost_placement() {
    use rw_client::audio::SfxCue;
    use rw_client::input::{BuildCellState, evaluate_build_ghost_cells};

    let (app, dir) = common::isolated_client_app("pass4_settings_audio_fog");

    // 1. `show_map_pings_on_battlefield` & `show_map_pings_on_minimap` default true & persist
    let defaults = ClientSettings::default();
    assert!(defaults.show_map_pings_on_battlefield);
    assert!(defaults.show_map_pings_on_minimap);
    let path = dir.path().join("pass4_settings.toml");
    let mut custom = defaults;
    custom.show_map_pings_on_battlefield = false;
    custom.show_map_pings_on_minimap = false;
    custom.save_to_path(&path).expect("save settings");
    let loaded = ClientSettings::load_with_env_reader(&path, |_| None);
    assert!(!loaded.show_map_pings_on_battlefield);
    assert!(!loaded.show_map_pings_on_minimap);

    let mut input = RtsInputController::new(PlayerId(0), TeamId(0), [24.0, 24.0]);
    input.sync_from_settings(&loaded);
    assert!(!input.show_map_pings_on_battlefield);
    assert!(!input.show_map_pings_on_minimap);

    // 2. Audio pause ducks world SFX while keeping UI clicks audible; focus loss silences all
    let mut audio = SynthAudioEngine::default();
    audio.set_paused(true);
    let before_ui = audio.played_cues;
    audio.trigger(SfxCue::WeaponFire);
    assert_eq!(
        audio.played_cues, before_ui,
        "world SFX must be suppressed while paused"
    );
    audio.trigger(SfxCue::UiClick);
    assert_eq!(
        audio.played_cues,
        before_ui + 1,
        "UI clicks must remain audible while paused"
    );
    audio.set_window_focused(false);
    let mut buf = vec![0.0_f32; 256];
    audio.mix_stereo_frames(&mut buf);
    assert!(
        buf.iter().all(|&s| s == 0.0),
        "unfocused window must render pure silence"
    );
    audio.set_window_focused(true);
    audio.set_paused(false);

    // 3. Build placement ghost blocks on visually remembered enemy building (fog memory)
    //    without leaking unseen live enemy buildings on explored-but-unseen tiles
    let reg = app.mods.active_registry();
    let arena = build_tactical_arena("p4_fog_ghost", "P4 Fog", BiomeKind::NeonRidge, 64, 64, 2);
    let mut cfg = MatchConfig::default_skirmish(405, &arena.id);
    cfg.set_fog_mode(FogMode::Los);
    let mut world = SimWorld::with_world(arena.map, reg, 405, 2, cfg);
    let scout_ty = resolve_unit_type(world.registry(), &["scout", "tank"], unit_ids::TANK);
    let turret_ty = resolve_unit_type(
        world.registry(),
        &["turret_t1", "turret"],
        unit_ids::AA_TURRET,
    );
    let enemy_tile = TilePos::new(30, 30);
    let enemy_pos = world.map().tile_to_world_center(enemy_tile);
    let _enemy_bldg = world
        .spawn_unit(TeamId(1), turret_ty, enemy_pos)
        .expect("spawn enemy turret");
    let scout_pos = vec2_from_f32([27.0, 30.0]);
    let scout = world
        .spawn_unit(TeamId(0), scout_ty, scout_pos)
        .expect("spawn scout");
    withdraw_scout(&mut world, scout, &[enemy_tile]);
    assert!(
        world
            .fog()
            .remembered_structures(TeamId(0))
            .next()
            .is_some(),
        "Team 0 must remember the previously seen enemy turret in Explored fog"
    );
    let cells = evaluate_build_ghost_cells(&world, TeamId(0), false, turret_ty, enemy_tile, &[]);
    assert!(
        cells
            .iter()
            .any(|c| c.tile == enemy_tile && c.state == BuildCellState::Blocked),
        "Placement preview over a remembered fog-ghost building must show Blocked"
    );
}

#[test]
fn pass5_fog_ghost_candidate_validity_and_extractor_snap_parity() {
    use std::sync::Arc;

    let (app, _dir) = common::isolated_client_app("p5_fog_ghost_candidate");
    let reg = app.mods.active_registry();

    let mut arena = build_tactical_arena("p5_fog_ghost", "P5 Fog", BiomeKind::NeonRidge, 64, 64, 2);
    let node_occ = TilePos::new(34, 30);
    let node_free = TilePos::new(36, 30);
    let w_usize = usize::from(arena.map.width);
    arena.map.tiles
        [usize::try_from(node_occ.y).unwrap() * w_usize + usize::try_from(node_occ.x).unwrap()] =
        TerrainKind::ResourceNode;
    arena.map.tiles
        [usize::try_from(node_free.y).unwrap() * w_usize + usize::try_from(node_free.x).unwrap()] =
        TerrainKind::ResourceNode;

    let mut cfg = MatchConfig::default_skirmish(505, &arena.id);
    cfg.set_fog_mode(FogMode::Los);
    let mut world = SimWorld::with_world(arena.map, Arc::clone(&reg), 505, 2, cfg);
    let scout_ty = resolve_unit_type(world.registry(), &["scout", "tank"], unit_ids::TANK);
    let builder_ty = resolve_unit_type(world.registry(), &["builder"], unit_ids::BUILDER);
    let turret_ty = resolve_unit_type(
        world.registry(),
        &["turret_t1", "turret"],
        unit_ids::AA_TURRET,
    );
    let ext_ty = resolve_unit_type(
        world.registry(),
        &["extractor_t1", "extractor"],
        unit_ids::EXTRACTOR_T1,
    );

    let enemy_tile = TilePos::new(30, 30);
    let enemy_pos = world.map().tile_to_world_center(enemy_tile);
    let enemy_turret = world
        .spawn_unit(TeamId(1), turret_ty, enemy_pos)
        .expect("spawn enemy turret");
    let enemy_ext_pos = world.map().tile_to_world_center(node_occ);
    let enemy_ext = world
        .spawn_unit(TeamId(1), ext_ty, enemy_ext_pos)
        .expect("spawn enemy extractor");
    let scout_pos = vec2_from_f32([32.0, 30.0]);
    let scout = world
        .spawn_unit(TeamId(0), scout_ty, scout_pos)
        .expect("spawn scout");
    let builder_id = world
        .spawn_unit(TeamId(0), builder_ty, vec2_from_f32([10.0, 10.0]))
        .expect("spawn builder");
    withdraw_scout(&mut world, scout, &[enemy_tile, node_occ, node_free]);
    // Destroy both buildings unseen so only memory can block the two sites.
    world.step(&[
        SimCommand::SandboxDestroyUnit { unit: enemy_turret },
        SimCommand::SandboxDestroyUnit { unit: enemy_ext },
    ]);
    assert_eq!(world.fog().remembered_structures(TeamId(0)).count(), 2);

    let mut input = RtsInputController::new(PlayerId(0), TeamId(0), [30.0, 30.0]);
    input.selected.insert(builder_id);
    input.mode = CommandMode::BuildPlacement(turret_ty);
    input.update_build_ghost_with_rules(&world, [enemy_pos.x.to_f32(), enemy_pos.y.to_f32()], true);
    let ghost = input.build_ghost.expect("build ghost over fog ghost");
    assert!(
        !ghost.valid,
        "build ghost over a remembered fog-ghost building must be invalid"
    );
    assert_eq!(
        ghost.invalid_reason,
        Some("Site occupied: blocked by structure")
    );
    let mut audio = SynthAudioEngine::default();
    let blocked_cmds = input.confirm_modal_command_with_rules(
        &world,
        [enemy_pos.x.to_f32(), enemy_pos.y.to_f32()],
        false,
        true,
        &mut audio,
    );
    assert!(
        blocked_cmds.is_empty(),
        "clicking over a remembered fog-ghost building must not issue a build command"
    );

    input.mode = CommandMode::BuildPlacement(ext_ty);
    input.update_build_ghost_with_rules(
        &world,
        [enemy_ext_pos.x.to_f32(), enemy_ext_pos.y.to_f32()],
        true,
    );
    let ext_ghost = input.build_ghost.expect("extractor ghost");
    assert!(ext_ghost.valid, "snapped extractor ghost must be valid");
    assert_eq!(
        ext_ghost.tile, node_free,
        "extractor snap must skip remembered fog-ghost extractor deposit and snap to free node"
    );
}

#[test]
fn pass5_load_transport_guard_and_weapon_audio_pause_focus() {
    use rw_client::input::KeyAction;
    use std::sync::Arc;

    let (app, _dir) = common::isolated_client_app("p5_load_audio");
    let reg = app.mods.active_registry();
    let arena = build_tactical_arena("p5_load_tr", "P5 Load", BiomeKind::NeonRidge, 64, 64, 2);
    let cfg = MatchConfig::default_skirmish(506, &arena.id);
    let mut world = SimWorld::with_world(arena.map, Arc::clone(&reg), 506, 2, cfg);

    // 1. LoadTransport hotkey & modal target validation
    let dropship_ty = resolve_unit_type(world.registry(), &["dropship"], unit_ids::DROPSHIP);
    let tank_ty = resolve_unit_type(world.registry(), &["tank"], unit_ids::TANK);
    let dropship_pos = vec2_from_f32([14.0, 14.0]);
    let cargo_pos = vec2_from_f32([16.0, 14.0]);
    let decoy_pos = vec2_from_f32([18.0, 14.0]);
    let dropship_id = world
        .spawn_unit(TeamId(0), dropship_ty, dropship_pos)
        .expect("spawn dropship");
    let cargo_tank = world
        .spawn_unit(TeamId(0), tank_ty, cargo_pos)
        .expect("spawn cargo tank");
    let _decoy_tank = world
        .spawn_unit(TeamId(0), tank_ty, decoy_pos)
        .expect("spawn decoy tank");

    let mut audio = SynthAudioEngine::default();
    let mut input = RtsInputController::new(PlayerId(0), TeamId(0), [16.0, 14.0]);
    input.selected.insert(dropship_id);
    let ds_load =
        input.dispatch_key_press(&world, KeyCode::L, KeyModifiers::ALT, 1.0, true, &mut audio);
    assert_eq!(ds_load.matched_action, None);
    assert_eq!(input.mode, CommandMode::Normal);

    input.selected.insert(cargo_tank);
    let load_mode =
        input.dispatch_key_press(&world, KeyCode::L, KeyModifiers::ALT, 1.1, true, &mut audio);
    assert_eq!(load_mode.matched_action, Some(KeyAction::LoadTransport));
    assert_eq!(input.mode, CommandMode::LoadTransport);

    let bad_load = input.confirm_modal_command_with_rules(
        &world,
        [decoy_pos.x.to_f32(), decoy_pos.y.to_f32()],
        false,
        true,
        &mut audio,
    );
    assert!(
        bad_load.is_empty(),
        "clicking a non-transport friendly unit in LoadTransport must emit no command"
    );

    input.mode = CommandMode::LoadTransport;
    let good_load = input.confirm_modal_command_with_rules(
        &world,
        [dropship_pos.x.to_f32(), dropship_pos.y.to_f32()],
        false,
        true,
        &mut audio,
    );
    assert!(matches!(
        good_load.as_slice(),
        [rw_sim::SimCommand::Player {
            command: rw_types::PlayerCommand::LoadTransport {
                transport,
                passengers,
            },
            ..
        }] if *transport == dropship_id && passengers.as_slice() == [cargo_tank]
    ));

    // 2. `play_weapon_at_pan_gain` suppresses weapon fire cues while paused or unfocused
    let mut weapon_audio = SynthAudioEngine::default();
    let sample_wid = world
        .registry()
        .weapons
        .first()
        .map_or(rw_types::WeaponId(0), |w| w.id);
    weapon_audio.set_paused(true);
    let before_paused = weapon_audio.played_cues;
    let _ = weapon_audio.play_weapon_at_pan_gain(sample_wid, 0.0, 1.0);
    assert_eq!(weapon_audio.played_cues, before_paused);
    weapon_audio.set_paused(false);
    weapon_audio.set_window_focused(false);
    let _ = weapon_audio.play_weapon_at_pan_gain(sample_wid, 0.0, 1.0);
    assert_eq!(weapon_audio.played_cues, before_paused);
    weapon_audio.set_window_focused(true);
    let _ = weapon_audio.play_weapon_at_pan_gain(sample_wid, 0.0, 1.0);
    assert_eq!(weapon_audio.played_cues, before_paused + 1);
}

#[test]
fn pass5_in_match_kick_enforces_60s_ban_across_battleroom_return() {
    use rw_client::adapters::NetBridge;

    let (app, _dir) = common::isolated_client_app("p5_kick_ban_in_match");
    let map = app.maps.entries[0].clone();
    let mut net = NetBridge::new(Vec::new(), &map, app.mods.registry_hash());
    net.is_host = true;
    net.local_player_slot = PlayerId(0);
    let guest_peer = PeerId([0x99; 32]);
    net.roster = vec![
        LobbyPeerEntry {
            player: PlayerId(0),
            peer_id: net.local_peer,
            player_name: String::from("Host"),
            team: 0,
            mod_verified: true,
            ready: true,
            connected: true,
            ai_difficulty: None,
        },
        LobbyPeerEntry {
            player: PlayerId(1),
            peer_id: guest_peer,
            player_name: String::from("MidMatchGuest"),
            team: 1,
            mod_verified: true,
            ready: true,
            connected: true,
            ai_difficulty: None,
        },
    ];
    net.set_match_active(true);
    let now = std::time::Instant::now();
    for _ in 0..rw_client::adapters::CHAT_RATE_LIMIT_MAX_MSGS {
        assert!(net.allow_peer_chat_message(PlayerId(1), now));
    }
    assert!(!net.allow_peer_chat_message(PlayerId(1), now));
    net.kick_player(PlayerId(1), "Griefing mid-match");
    assert!(net.is_peer_kick_banned(guest_peer));
    net.set_match_active(false);
    assert!(net.is_peer_kick_banned(guest_peer));
    assert!(net.allow_peer_chat_message(PlayerId(1), now));

    // Modular Spider base AA reclaim tile refunds $500 while T2 stays 50%
    let reg = app.mods.active_registry();
    let arena = build_tactical_arena("p5_spider_aa", "P5 Spider", BiomeKind::NeonRidge, 64, 64, 2);
    let cfg = MatchConfig::default_skirmish(507, &arena.id);
    let mut world = SimWorld::with_world(arena.map, reg, 507, 2, cfg);
    let spider_ty = resolve_unit_type(world.registry(), &["modular_spider"], unit_ids::TANK);
    let spider_id = world
        .spawn_unit(TeamId(0), spider_ty, vec2_from_f32([20.0, 20.0]))
        .expect("spawn modular spider");
    let mut spider = world.unit(spider_id).expect("spider state").clone();
    spider.modular_slots[0] = rw_sim::ModularSlotState {
        kind: rw_types::ModularSlotKind::AaTurret,
        hp: 2_000,
        max_hp: 2_000,
        paid_cost: 2_000,
        hp_heal_accum: 0,
    };
    spider.modular_slot_work[0].completed = true;
    let aa_tiles = rw_client::hud::collect_modular_slot_tiles(&spider, 0);
    assert!(
        aa_tiles.iter().any(|t| t.label == "Reclaim +$500"),
        "base AaTurret reclaim tile must display $500 refund: {aa_tiles:?}"
    );
    spider.modular_slots[1] = rw_sim::ModularSlotState {
        kind: rw_types::ModularSlotKind::AaTurretT2,
        hp: 3_000,
        max_hp: 3_000,
        paid_cost: 18_000,
        hp_heal_accum: 0,
    };
    spider.modular_slot_work[1].completed = true;
    let t2_tiles = rw_client::hud::collect_modular_slot_tiles(&spider, 1);
    assert!(
        t2_tiles.iter().any(|t| t.label == "Reclaim +$9000"),
        "AaTurretT2 reclaim tile must display 50% ($9000) refund: {t2_tiles:?}"
    );
}
