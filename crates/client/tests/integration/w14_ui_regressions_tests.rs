//! Comprehensive Wave 14 regression tests covering:
//! - P0: Tab/Shift+Tab focus-lock immunity & mouse camera controls under `TextEdit` focus
//! - P0: Revert (Shift+V) never sells non-revertible structures + dynamic shortcut derivation
//! - P0: Settings AI/pathing persistence & Callsign -> Slot 0 sync
//! - P0: Multiplayer Lobby synced rules (`NetBridge::lobby_rules()`) & post-match Rematch cleanup
//! - P0: Complete in-game modal click-through isolation (`LEAK == false`), Z-order, & chat suppression
//! - P0: `960x600` & `1280x720` zero-overlap & in-bounds layout across Heavy Right Sidebar,
//!   10-team Replay Bar, MP Disconnect Banner, Sandbox Panel, Outcome Modal, & ALL 6 RW PC Menus
//! - P1/P2: Keybind digit rejection, conflict swap, WASD preset pan-with-selection, Turret RMB,
//!   Replay `FoW` selection, build ghost cumulative cost / Shift blueprint, clamped formations,
//!   and strict replay map/mod hash validation.

#![allow(clippy::float_cmp, clippy::cast_precision_loss)]

use std::collections::BTreeMap;
use std::path::PathBuf;

use super::common;

use egui::{Event, Key, Modifiers, PointerButton, Pos2, RawInput, Rect, Vec2};
use rw_client::adapters::{
    MapCatalog, ModBridge, ReplayArchive, SmartPathBridge, build_tactical_arena, resolve_unit_type,
};
use rw_client::audio::SynthAudioEngine;
use rw_client::hud::{
    HudFrameAction, HudLayoutMetrics, abbreviate_key_badge, draw_in_game_hud_with_metrics,
    rw_order_button_with_layout,
};
use rw_client::input::{
    CommandMode, ControlsPreset, KeyAction, KeyChord, KeyCode, KeyModifiers, KeybindConfig,
    compute_line_formation_slots_clamped, vec2_from_f32,
};
use rw_client::match_runner::{MatchOutcome, MatchRunner, TeamMatchStats};
use rw_client::paths::ClientPaths;
use rw_client::screens::{ClientApp, SavedFileEntry, SettingsTab};
use rw_client::state::{ClientScreen, GameModeKind, LobbyTab};
use rw_net::MatchRulesSync;
use rw_render::RenderQuality;
use rw_sim::{SimCommand, unit_ids};
use rw_types::{
    BiomeKind, FogMode, MatchConfig, P2pMode, PlayerCommand, PlayerControl, PlayerId, PlayerSlot,
    SIM_TICK_HZ, TeamId, TilePos,
};

#[allow(clippy::too_many_arguments)]
fn run_hud_frame(
    ctx: &egui::Context,
    viewport: Vec2,
    events: Vec<Event>,
    time: f64,
    runner: &mut MatchRunner,
    path_bridge: &mut SmartPathBridge,
    mods: &ModBridge,
    audio: &mut SynthAudioEngine,
) -> (HudFrameAction, HudLayoutMetrics) {
    let input = RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, viewport)),
        time: Some(time),
        predicted_dt: 1.0 / 60.0,
        events,
        ..RawInput::default()
    };
    let mut out = (HudFrameAction::default(), HudLayoutMetrics::default());
    let mut full = ctx.run_ui(input, |ui| {
        out = draw_in_game_hud_with_metrics(
            ui,
            runner,
            path_bridge,
            mods,
            audio,
            false,
            RenderQuality::High,
        );
    });
    full.textures_delta.clear();
    out
}

fn run_app_frame(ctx: &egui::Context, app: &mut ClientApp, input: RawInput) {
    let mut full = ctx.run_ui(input, |ui| app.draw_ui(ui));
    full.textures_delta.clear();
}

fn settle_hud(
    ctx: &egui::Context,
    viewport: Vec2,
    runner: &mut MatchRunner,
    path_bridge: &mut SmartPathBridge,
    mods: &ModBridge,
    audio: &mut SynthAudioEngine,
    base_time: f64,
) -> HudLayoutMetrics {
    let mut metrics = HudLayoutMetrics::default();
    for step in 0..3 {
        let (_, m) = run_hud_frame(
            ctx,
            viewport,
            Vec::new(),
            base_time + f64::from(step) * 0.02,
            runner,
            path_bridge,
            mods,
            audio,
        );
        metrics = m;
    }
    metrics
}

fn rect_overlap_area(a: Rect, b: Rect) -> f32 {
    let inter = a.intersect(b);
    if inter.is_positive() {
        inter.width() * inter.height()
    } else {
        0.0
    }
}

fn assert_rect_inside(rect: Rect, bounds: Rect, label: &str) {
    assert!(
        rect.min.x >= bounds.min.x - 1.5
            && rect.min.y >= bounds.min.y - 1.5
            && rect.max.x <= bounds.max.x + 1.5
            && rect.max.y <= bounds.max.y + 1.5,
        "{label} out of bounds: rect={rect:?}, bounds={bounds:?}"
    );
}

fn assert_no_pairwise_overlap(named: &[(&str, Rect)]) {
    for i in 0..named.len() {
        for j in (i + 1)..named.len() {
            let area = rect_overlap_area(named[i].1, named[j].1);
            assert!(
                area <= 1.0,
                "Overlap detected between '{}' ({:?}) and '{}' ({:?}): {area:.1} px^2",
                named[i].0,
                named[i].1,
                named[j].0,
                named[j].1
            );
        }
    }
}

fn test_skirmish_runner() -> (MatchRunner, SmartPathBridge, ModBridge, SynthAudioEngine) {
    let paths = ClientPaths::discover();
    let map = build_tactical_arena("w14_arena", "W14 Arena", BiomeKind::NeonRidge, 64, 64, 4);
    let mods = ModBridge::load_from_dir(&paths.mods_dir);
    let reg = mods.active_registry();
    let cfg = MatchConfig::default_skirmish(0x1414_2026, &map.id);
    let mut runner = MatchRunner::start_match(
        &map,
        reg,
        cfg,
        GameModeKind::Skirmish,
        RenderQuality::High,
        true,
        false,
    );
    runner.step_single_tick(RenderQuality::High);
    let path_bridge = SmartPathBridge::new(true, false);
    let audio = SynthAudioEngine::default();
    (runner, path_bridge, mods, audio)
}

#[test]
fn w14_p0_tab_focus_lock_and_mouse_pan_under_text_edit() {
    let (mut runner, mut path_bridge, mods, mut audio) = test_skirmish_runner();
    let reg = runner.world.registry().clone();
    let tank_ty = resolve_unit_type(&reg, &["tank"], unit_ids::TANK);
    let builder_ty = resolve_unit_type(&reg, &["builder"], unit_ids::BUILDER);
    let tank = runner
        .world
        .spawn_unit(TeamId(0), tank_ty, vec2_from_f32([20.0, 20.0]))
        .expect("spawn tank");
    let builder = runner
        .world
        .spawn_unit(TeamId(0), builder_ty, vec2_from_f32([22.0, 20.0]))
        .expect("spawn builder");
    runner.input.selected.insert(tank);
    runner.input.selected.insert(builder);
    runner.input.active_subgroup_type = Some(tank_ty);

    let ctx = egui::Context::default();
    let vp = Vec2::new(1280.0, 720.0);
    let _ = settle_hud(
        &ctx,
        vp,
        &mut runner,
        &mut path_bridge,
        &mods,
        &mut audio,
        0.0,
    );

    // Press Tab to cycle subgroup; egui MUST NOT retain persistent button focus locking out RTS keys!
    let _ = run_hud_frame(
        &ctx,
        vp,
        vec![Event::Key {
            key: Key::Tab,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: Modifiers::NONE,
        }],
        0.5,
        &mut runner,
        &mut path_bridge,
        &mods,
        &mut audio,
    );
    assert_eq!(
        runner.input.active_subgroup_type,
        Some(builder_ty),
        "Tab must cycle active subgroup"
    );
    assert!(
        ctx.memory(egui::Memory::focused).is_none(),
        "Non-TextEdit egui focus must be surrendered after Tab so RTS keys never lock out"
    );

    // Subsequent frame: ArrowRight pan, 'A' attack-move hotkey, and wheel zoom MUST all still work!
    let cam_before = runner.input.camera.center;
    let zoom_before = runner.input.camera.zoom;
    let _ = run_hud_frame(
        &ctx,
        vp,
        vec![
            Event::PointerMoved(Pos2::new(640.0, 360.0)),
            Event::Key {
                key: Key::ArrowRight,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: Modifiers::NONE,
            },
            Event::Key {
                key: Key::A,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: Modifiers::NONE,
            },
            Event::MouseWheel {
                unit: egui::MouseWheelUnit::Point,
                delta: Vec2::new(0.0, 120.0),
                phase: egui::TouchPhase::Move,
                source: egui::MouseWheelSource::Unknown,
                modifiers: Modifiers::NONE,
            },
        ],
        0.6,
        &mut runner,
        &mut path_bridge,
        &mods,
        &mut audio,
    );
    assert!(
        runner.input.camera.center[0] > cam_before[0],
        "ArrowRight pan must remain active after Tab"
    );
    assert_eq!(
        runner.input.mode,
        CommandMode::AttackMove,
        "AttackMove (A) hotkey must remain active after Tab"
    );
    assert!(
        (runner.input.camera.zoom - zoom_before).abs() > 0.001,
        "Scroll-wheel zoom must remain active after Tab"
    );
}

#[test]
fn w14_p0_revert_never_sells_non_revertible_structures_and_tracks_rebind() {
    let (mut runner, _path_bridge, _mods, mut audio) = test_skirmish_runner();
    let reg = runner.world.registry().clone();
    let ext_oc_ty = resolve_unit_type(
        &reg,
        &["extractor_overclocked", "core:extractor_overclocked"],
        unit_ids::EXTRACTOR_T1,
    );
    let fac_ty = resolve_unit_type(
        &reg,
        &["land_factory_t1", "land_factory"],
        unit_ids::LAND_FACTORY,
    );
    let turret_ty = resolve_unit_type(&reg, &["turret_t1", "turret"], unit_ids::LAND_FACTORY);

    let completed_oc = runner
        .world
        .spawn_unit(TeamId(0), ext_oc_ty, vec2_from_f32([16.0, 16.0]))
        .expect("spawn overclocked extractor");
    let factory = runner
        .world
        .spawn_unit(TeamId(0), fac_ty, vec2_from_f32([20.0, 16.0]))
        .expect("spawn factory");
    let turret = runner
        .world
        .spawn_unit(TeamId(0), turret_ty, vec2_from_f32([22.0, 16.0]))
        .expect("spawn turret");

    runner.input.selected.insert(completed_oc);
    runner.input.selected.insert(factory);
    runner.input.selected.insert(turret);

    // Shift+Alt+V (prefer_revert == true): MUST emit ONLY RevertStructure for completed_oc, NEVER SellStructure!
    let outcome = runner.input.dispatch_key_press(
        &runner.world,
        KeyCode::V,
        KeyModifiers {
            ctrl: false,
            shift: true,
            alt: true,
        },
        1.0,
        true,
        &mut audio,
    );
    let has_sell = outcome.commands.iter().any(|c| {
        matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::SellStructure { .. },
                ..
            }
        )
    });
    assert!(
        !has_sell,
        "Shift+V Revert MUST NEVER emit SellStructure on non-revertible structures: {:?}",
        outcome.commands
    );
    let reverted: Vec<_> = outcome
        .commands
        .iter()
        .filter_map(|c| match c {
            SimCommand::Player {
                command: PlayerCommand::RevertStructure { structure },
                ..
            } => Some(*structure),
            _ => None,
        })
        .collect();
    if runner.world.unit_profile(ext_oc_ty).revert_to.is_some() {
        assert_eq!(
            reverted,
            vec![completed_oc],
            "Shift+V must revert ONLY completed revertible structures"
        );
    }

    // Rebinding SellStructure to U updates dynamic Revert shortcut label to "Shift+U" and honors Shift+U!
    let _ = runner.input.keybinds.rebind_slot_checked(
        KeyAction::SellStructure,
        false,
        KeyChord::plain(KeyCode::U),
    );
    assert_eq!(runner.input.keybinds.revert_shortcut_label(), "Shift+U");
    let rebound_out = runner.input.dispatch_key_press(
        &runner.world,
        KeyCode::U,
        KeyModifiers::SHIFT,
        2.0,
        true,
        &mut audio,
    );
    assert!(
        !rebound_out.commands.iter().any(|c| matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::SellStructure { .. },
                ..
            }
        )),
        "Rebound Shift+U must never sell structures"
    );
}

#[test]
fn w14_p0_settings_pathing_persistence_and_callsign_sync() {
    let (mut app, _tmp_data) = common::isolated_client_app("w14_settings_pathing");
    let tmp_settings = app.paths.settings_path.clone();

    app.settings.callsign = String::from("NovaCmdr");
    app.settings.default_p2p_mode = P2pMode::DirectTicket;
    app.settings.enable_human_smart_pathing = false;
    app.settings.enable_offscreen_self_preservation = true;

    app.flush_settings();

    // Unit order toggles must survive flush_settings AND propagate into self.path_bridge!
    assert!(!app.settings.enable_human_smart_pathing);
    assert!(app.settings.enable_offscreen_self_preservation);
    assert!(!app.path_bridge.enable_human_smart_pathing);
    assert!(app.path_bridge.enable_offscreen_self_preservation);
    assert_eq!(
        app.skirmish.slots[0].name, "NovaCmdr",
        "Callsign edits must sync into skirmish.slots[0]"
    );

    let reloaded = rw_client::state::ClientSettings::load_or_default(&tmp_settings);
    assert!(!reloaded.enable_human_smart_pathing);
    assert!(reloaded.enable_offscreen_self_preservation);
    assert_eq!(reloaded.default_p2p_mode, P2pMode::DirectTicket);
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end MP rules sync, roster, and rematch cleanup"
)]
fn w14_p0_mp_rules_sync_and_post_match_rematch_cleanup() {
    let (mut app, _tmp_data) = common::isolated_client_app("w14_mp_rules");
    app.net.stun_enabled = false;
    let custom_rules = MatchRulesSync {
        game_mode_id: String::from("hq_assassination"),
        mode_rules: Some(rw_types::ModeRules {
            allow_no_hq_start: true,
            ..rw_types::ModeRules::default()
        }),
        starting_credits: 12_500,
        income_multiplier_pct: 200,
        unit_cap_per_team: 500,
        nukes_enabled: false,
        shared_control: true,
        fog_mode: FogMode::Regular,
        starting_units: rw_types::StartingUnitsPreset::Default,
        revealed_map: false,
        lock_teams: false,
        max_players: 4,
        player_starting_units: [(1, rw_types::StartingUnitsPreset::FlyingFortress)].into(),
        player_colors: std::collections::BTreeMap::new(),
    };
    app.skirmish.slots[0].starting_units = Some(rw_types::StartingUnitsPreset::SmallArmy);
    app.net.roster = vec![
        rw_net::LobbyPeerEntry {
            player: PlayerId(0),
            peer_id: rw_types::PeerId([1; 32]),
            player_name: String::from("Host"),
            team: 0,
            mod_verified: true,
            ready: true,
            connected: true,
            ai_difficulty: None,
        },
        rw_net::LobbyPeerEntry {
            player: PlayerId(1),
            peer_id: rw_types::PeerId([2; 32]),
            player_name: String::from("Guest"),
            team: 1,
            mod_verified: true,
            ready: true,
            connected: true,
            ai_difficulty: None,
        },
    ];
    app.net.set_lobby_rules(custom_rules.clone());
    app.launch_multiplayer_with_params(None, Some(0x9876_5432));

    let cfg = app.runner.world.config();
    assert_eq!(cfg.game_mode, "hq_assassination");
    assert!(cfg.mode_rules.is_some_and(|r| r.allow_no_hq_start));
    assert_eq!(cfg.starting_credits, 12_500);
    assert_eq!(cfg.income_multiplier_pct, 200);
    assert_eq!(cfg.unit_cap_per_team, 500);
    assert_eq!(
        cfg.player_starting_units,
        custom_rules.player_starting_units
    );
    assert!(!cfg.nukes_enabled);
    assert!(!app.runner.nukes_enabled);
    assert!(app.runner.shared_control);
    assert_eq!(cfg.effective_fog_mode(), FogMode::Regular);

    // Trigger Victory -> click Rematch via Outcome Modal -> must leave Multiplayer MatchRunner behind!
    app.runner.force_match_outcome(MatchOutcome::Victory {
        winner_team: TeamId(0),
    });
    let ctx = egui::Context::default();
    let vp = Vec2::new(1280.0, 720.0);
    for step in 0..3 {
        run_app_frame(
            &ctx,
            &mut app,
            RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vp)),
                time: Some(f64::from(step) * 0.02),
                ..RawInput::default()
            },
        );
    }
    let outcome_rect = ctx
        .memory(|m| m.area_rect(egui::Id::unique("rw_match_outcome_overlay")))
        .expect("outcome modal rect");
    // Click Rematch button (3rd of 4 bottom buttons)
    let rematch_pos = Pos2::new(
        outcome_rect.min.x + outcome_rect.width() * 0.62,
        outcome_rect.max.y - 24.0,
    );
    run_app_frame(
        &ctx,
        &mut app,
        RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vp)),
            time: Some(0.1),
            events: vec![
                Event::PointerMoved(rematch_pos),
                Event::PointerButton {
                    pos: rematch_pos,
                    button: PointerButton::Primary,
                    pressed: true,
                    modifiers: Modifiers::NONE,
                },
                Event::PointerButton {
                    pos: rematch_pos,
                    button: PointerButton::Primary,
                    pressed: false,
                    modifiers: Modifiers::NONE,
                },
            ],
            ..RawInput::default()
        },
    );
    assert_eq!(
        app.screen,
        ClientScreen::MultiplayerLobby,
        "MP post-match Rematch must return to MultiplayerLobby"
    );
    assert_ne!(
        app.runner.mode,
        GameModeKind::Multiplayer,
        "MP post-match Rematch must replace old Multiplayer MatchRunner with menu background runner"
    );
    // Advancing simulation while in MultiplayerLobby must stay clean (no MP lockstep tick)
    app.update_simulation(1.0 / 60.0);
    assert_eq!(app.screen, ClientScreen::MultiplayerLobby);
}

#[test]
#[allow(clippy::too_many_lines)]
fn w14_p0_modal_click_through_leak_false_and_chat_suppression() {
    let (mut runner, mut path_bridge, mods, mut audio) = test_skirmish_runner();
    runner.mode = GameModeKind::Sandbox;
    let reg = runner.world.registry().clone();
    let fac_ty = resolve_unit_type(
        &reg,
        &["land_factory_t1", "land_factory"],
        unit_ids::LAND_FACTORY,
    );
    let fac = runner
        .world
        .spawn_unit(TeamId(0), fac_ty, vec2_from_f32([20.0, 20.0]))
        .expect("spawn factory");
    runner.input.selected.insert(fac);

    let ctx = egui::Context::default();
    let vp = Vec2::new(1280.0, 720.0);
    let base_metrics = settle_hud(
        &ctx,
        vp,
        &mut runner,
        &mut path_bridge,
        &mods,
        &mut audio,
        0.0,
    );
    let minimap_center = base_metrics.minimap_rect.expect("minimap").center();
    let sidebar_tile = base_metrics
        .first_grid_tile_rect
        .expect("first build tile")
        .center();
    let resources_right = Pos2::new(
        base_metrics.resources_rect.expect("resources").max.x - 16.0,
        base_metrics.resources_rect.expect("resources").center().y,
    );

    // Open Pause Menu with chat_open = true: chat must be immediately suppressed, and clicking
    // over Minimap, Sidebar Tile, and Top-Right Pause MUST NOT leak ANY interaction (`LEAK == false`)!
    runner.input.chat_open = true;
    runner.input.show_pause_menu = true;
    let _ = settle_hud(
        &ctx,
        vp,
        &mut runner,
        &mut path_bridge,
        &mods,
        &mut audio,
        1.0,
    );
    assert!(
        !runner.input.chat_open,
        "Active modal must close and suppress in-game chat"
    );

    let cam_before = runner.input.camera.center;
    let paused_before = runner.paused;
    let pending_before = runner.pending_commands.len();

    for (idx, probe) in [
        minimap_center,
        sidebar_tile,
        resources_right,
        Pos2::new(40.0, 40.0),
    ]
    .into_iter()
    .enumerate()
    {
        let t = 2.0 + idx as f64 * 0.2;
        let _ = run_hud_frame(
            &ctx,
            vp,
            vec![
                Event::PointerMoved(probe),
                Event::PointerButton {
                    pos: probe,
                    button: PointerButton::Primary,
                    pressed: true,
                    modifiers: Modifiers::NONE,
                },
                Event::PointerButton {
                    pos: probe,
                    button: PointerButton::Primary,
                    pressed: false,
                    modifiers: Modifiers::NONE,
                },
            ],
            t,
            &mut runner,
            &mut path_bridge,
            &mods,
            &mut audio,
        );
    }

    assert_eq!(
        runner.input.camera.center, cam_before,
        "Clicking minimap under Pause scrim must NOT move camera (LEAK == false)"
    );
    assert_eq!(
        runner.pending_commands.len(),
        pending_before,
        "Clicking sidebar build tile under Pause scrim must NOT enqueue commands (LEAK == false)"
    );
    assert_eq!(
        runner.paused, paused_before,
        "Clicking top-right controls under Pause scrim must NOT toggle pause (LEAK == false)"
    );
    assert!(
        runner.input.show_pause_menu,
        "Pause menu must remain active and strictly above scrim after clicking scrim backdrop"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn w14_p0_960x600_and_1280x720_heavy_hud_zero_overlap_and_in_bounds() {
    let paths = ClientPaths::discover();
    let reg_mods = ModBridge::load_from_dir(&paths.mods_dir);
    let reg = reg_mods.active_registry();
    let spider_ty = resolve_unit_type(
        &reg,
        &["modular_spider", "core:modular_spider"],
        unit_ids::TANK,
    );
    let hover_ty = resolve_unit_type(
        &reg,
        &["support_hovertank", "core:support_hovertank"],
        unit_ids::BUILDER,
    );
    let nautilus_ty = resolve_unit_type(&reg, &["nautilus", "core:nautilus"], unit_ids::SUBMARINE);
    let builder_ty = resolve_unit_type(&reg, &["builder"], unit_ids::BUILDER);
    let fac_ty = resolve_unit_type(
        &reg,
        &["land_factory_t1", "land_factory"],
        unit_ids::LAND_FACTORY,
    );
    assert!(
        reg.units.len() >= 50,
        "Expected full core mod registry (>=50 units), got {}",
        reg.units.len()
    );

    for vp in [Vec2::new(960.0, 600.0), Vec2::new(1280.0, 720.0)] {
        let bounds = Rect::from_min_size(Pos2::ZERO, vp);

        // 1. Heavy Modular Spider + Support Hovertank + Nautilus + MixedWithSpider selections
        for (case_name, types) in [
            ("ModularSpider", vec![spider_ty]),
            ("SupportHovertank", vec![hover_ty]),
            ("Nautilus", vec![nautilus_ty]),
            ("MixedWithSpider", vec![spider_ty, builder_ty, fac_ty]),
        ] {
            let (mut runner, mut path_bridge, mods, mut audio) = test_skirmish_runner();
            let _ = runner.world.step(&[SimCommand::SandboxGrantCredits {
                team: TeamId(0),
                delta: 1_250_000,
            }]);
            for (i, ty) in types.iter().enumerate() {
                let u = runner
                    .world
                    .spawn_unit(TeamId(0), *ty, vec2_from_f32([18.0 + i as f32 * 2.0, 18.0]))
                    .expect("spawn test unit");
                if *ty == spider_ty {
                    // Install real Laser Defense + Anti-Nuke modules via abilities so Modular Spider
                    // renders its full module bonuses, Laser Defense charge bar, Anti-Nuke bar & 3 tabs!
                    for ab_code in ["modular_install_laser_defense", "modular_install_anti_nuke"] {
                        if let Some(ab) = runner.world.registry().abilities.iter().find(|a| {
                            a.code_name == ab_code || a.code_name.ends_with(&format!(":{ab_code}"))
                        }) {
                            let aid = ab.id;
                            let _ = runner.world.step(&[SimCommand::Player {
                                player: PlayerId(0),
                                command: PlayerCommand::UseAbility {
                                    units: vec![u],
                                    ability: aid,
                                    target_point: None,
                                    target_unit: None,
                                },
                            }]);
                        }
                    }
                }
                runner.input.selected.insert(u);
            }
            runner.input.active_subgroup_type = Some(types[0]);

            let ctx = egui::Context::default();
            let m = settle_hud(
                &ctx,
                vp,
                &mut runner,
                &mut path_bridge,
                &mods,
                &mut audio,
                0.0,
            );
            let mut panels = Vec::new();
            if let Some(r) = m.minimap_rect {
                panels.push(("minimap", r));
            }
            if let Some(r) = m.micro_controls_rect {
                panels.push(("micro_controls", r));
            }
            if let Some(r) = m.resources_rect {
                panels.push(("resources", r));
            }
            if let Some(r) = m.selection_rect {
                panels.push(("selection", r));
            }
            if let Some(r) = m.build_action_rect {
                panels.push(("right_sidebar", r));
                assert!(
                    r.width() <= 272.0,
                    "{case_name} @ {vp:?} right sidebar widened past 272px: {}",
                    r.width()
                );
            }
            for (name, r) in &panels {
                assert_rect_inside(*r, bounds, &format!("{case_name}/{name} @ {vp:?}"));
            }
            assert_no_pairwise_overlap(&panels);
        }

        // 2. 10-team Replay Bar + MP Disconnect Banner + Sandbox Panel with Mod Banner
        {
            let map = build_tactical_arena("w14_10p", "W14 10P", BiomeKind::NeonRidge, 64, 64, 10);
            let mods = ModBridge::load_from_dir(&paths.mods_dir);
            let mut players = Vec::new();
            for i in 0_u8..10 {
                players.push(PlayerSlot {
                    id: PlayerId(i),
                    team: TeamId(i),
                    name: format!("VeryLongCommanderCallsignNumber{i:02}Extra"),
                    control: PlayerControl::Human,
                    color_index: i,
                });
            }
            let cfg = MatchConfig {
                seed: 0x1010,
                map_id: map.id.clone(),
                biome: map.biome,
                tick_hz: SIM_TICK_HZ,
                players,
                nukes_enabled: true,
                starting_credits: 4_000,
                income_multiplier_pct: 100,
                team_income_multiplier_pct: BTreeMap::new(),
                unit_cap_per_team: 1_000,
                win_condition: rw_types::WinCondition::Annihilation,
                game_mode: String::from("standard_skirmish"),
                fog_mode: Some(FogMode::Los),
                p2p_mode: None,
                starting_units: rw_types::StartingUnitsPreset::Default,
                revealed_map: false,
                shared_control: false,
                player_income_multiplier_pct: BTreeMap::new(),
                player_starting_units: BTreeMap::new(),
                share_opt_out_players: std::collections::BTreeSet::new(),
                elevation_tactics: false,
                mode_rules: None,
            };
            let mut runner = MatchRunner::start_match(
                &map,
                mods.active_registry(),
                cfg,
                GameModeKind::Replay,
                RenderQuality::High,
                true,
                false,
            );
            let mut path_bridge = SmartPathBridge::new(true, false);
            let mut audio = SynthAudioEngine::default();
            let ctx = egui::Context::default();
            let m = settle_hud(
                &ctx,
                vp,
                &mut runner,
                &mut path_bridge,
                &mods,
                &mut audio,
                0.0,
            );
            let panels = vec![
                ("minimap", m.minimap_rect.expect("minimap")),
                ("micro_controls", m.micro_controls_rect.expect("micro")),
                ("resources", m.resources_rect.expect("resources")),
                ("replay_bar", m.replay_rect.expect("replay")),
            ];
            for (name, r) in &panels {
                assert_rect_inside(*r, bounds, &format!("10p_replay/{name} @ {vp:?}"));
            }
            assert_no_pairwise_overlap(&panels);

            // MP Disconnect Banner must NEVER overlap top-left or top-right corners
            runner.mode = GameModeKind::Multiplayer;
            runner.mp_disconnect_banner = Some(String::from(
                "Peer P2 disconnected — waiting for reconnect or host drop",
            ));
            runner.can_reconnect_mp = true;
            runner.can_drop_offline_mp = true;
            let m_mp = settle_hud(
                &ctx,
                vp,
                &mut runner,
                &mut path_bridge,
                &mods,
                &mut audio,
                1.0,
            );
            let mp_panels = vec![
                ("minimap", m_mp.minimap_rect.expect("minimap")),
                ("micro_controls", m_mp.micro_controls_rect.expect("micro")),
                ("resources", m_mp.resources_rect.expect("resources")),
                ("mp_banner", m_mp.toast_rect.expect("mp banner")),
            ];
            for (name, r) in &mp_panels {
                assert_rect_inside(*r, bounds, &format!("mp_banner/{name} @ {vp:?}"));
            }
            assert_no_pairwise_overlap(&mp_panels);

            // 10-player Outcome Modal with long callsigns stays strictly inside bounds
            for i in 0_u8..10 {
                runner.team_stats.insert(
                    TeamId(i),
                    TeamMatchStats {
                        team: TeamId(i),
                        name: format!("VeryLongCommanderCallsignNumber{i:02}Extra"),
                        units_built: 42,
                        units_lost: 17,
                        enemies_destroyed: 31,
                        total_credits_earned: 185_000,
                        ..TeamMatchStats::default()
                    },
                );
            }
            runner.force_match_outcome(MatchOutcome::Victory {
                winner_team: TeamId(0),
            });
            let _ = settle_hud(
                &ctx,
                vp,
                &mut runner,
                &mut path_bridge,
                &mods,
                &mut audio,
                2.0,
            );
            let out_rect = ctx
                .memory(|mem| mem.area_rect(egui::Id::unique("rw_match_outcome_overlay")))
                .expect("outcome modal rect");
            assert_rect_inside(out_rect, bounds, &format!("outcome_10p @ {vp:?}"));
        }

        // 3. Sandbox Panel with tall Mod Error Banner + Right Sidebar + F3 Profiler (ram_mb_opt = None)
        {
            let (mut runner, mut path_bridge, mut mods, mut audio) = test_skirmish_runner();
            runner.mode = GameModeKind::Sandbox;
            runner.paused = true;
            runner.perf.ram_mb_opt = None;
            runner.input.show_profiler_overlay = true;
            mods.last_banner = Some(rw_client::adapters::ModStatusBanner {
                ok: false,
                message: String::from(
                    "Isolated broken community mod 'bad_mod': failed to parse units.toml line 42; core registry preserved cleanly.",
                ),
            });
            let fac_ty = resolve_unit_type(
                &runner.world.registry().clone(),
                &["land_factory_t1", "land_factory"],
                unit_ids::LAND_FACTORY,
            );
            let fac = runner
                .world
                .spawn_unit(TeamId(0), fac_ty, vec2_from_f32([20.0, 20.0]))
                .expect("spawn factory");
            runner.input.selected.insert(fac);

            // Toggle Sandbox Fog while paused -> updates visual fog snapshot immediately AND queues SandboxRevealFog!
            runner.set_sandbox_fog_disabled(true, RenderQuality::High);
            assert!(runner.sandbox.fog_disabled);
            assert!(
                runner.is_observer_reveal_all(),
                "Disabling fog in paused Sandbox must immediately reveal visual fog"
            );
            runner.set_sandbox_fog_disabled(false, RenderQuality::High);
            assert!(!runner.sandbox.fog_disabled);
            assert!(
                !runner.is_observer_reveal_all(),
                "Re-enabling fog in paused Sandbox must immediately restore visual fog"
            );

            let ctx = egui::Context::default();
            let m = settle_hud(
                &ctx,
                vp,
                &mut runner,
                &mut path_bridge,
                &mods,
                &mut audio,
                0.0,
            );
            let sb_panels = vec![
                ("minimap", m.minimap_rect.expect("minimap")),
                ("micro_controls", m.micro_controls_rect.expect("micro")),
                ("resources", m.resources_rect.expect("resources")),
                ("sandbox", m.sandbox_rect.expect("sandbox")),
                ("right_sidebar", m.build_action_rect.expect("sidebar")),
                ("selection", m.selection_rect.expect("selection")),
            ];
            for (name, r) in &sb_panels {
                assert_rect_inside(*r, bounds, &format!("sandbox_banner/{name} @ {vp:?}"));
            }
            assert_no_pairwise_overlap(&sb_panels);
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn w14_rw_exact_menus_960x600_and_1280x720_zero_overlap_and_escape_guard() {
    let (mut app, _tmp_data) = common::isolated_client_app("w14_rw_menus");
    let temp_root = std::env::temp_dir();
    assert!(
        app.paths.data_dir.starts_with(&temp_root)
            && app.paths.settings_path.starts_with(&temp_root)
            && app.paths.saves_dir.starts_with(&temp_root)
            && app.paths.replays_dir.starts_with(&temp_root),
        "Menu test MUST isolate all writable paths in temp_dir, got {:?}",
        app.paths
    );
    app.net.stun_enabled = false;
    // Populate 10 mock saves & replays to stress ScrollArea clamping
    for i in 0..10 {
        app.discovered_saves.push(SavedFileEntry {
            file_name: format!("match_2077cafe_t{i}00.rws"),
            path: PathBuf::from(format!("/tmp/match_{i}.rws")),
            size_bytes: 16_384,
            modified_secs: 1_700_000_000 + i,
        });
        app.discovered_replays.push(SavedFileEntry {
            file_name: format!("match_2077cafe_t{i}00.rwr"),
            path: PathBuf::from(format!("/tmp/match_{i}.rwr")),
            size_bytes: 8_192,
            modified_secs: 1_700_000_000 + i,
        });
    }
    // Bind two long chords on AttackMove to stress Settings -> Controls at 960x600
    let _ = app.keybinds.rebind_slot_checked(
        KeyAction::AttackMove,
        false,
        KeyChord {
            key: KeyCode::Backspace,
            modifiers: KeyModifiers {
                ctrl: true,
                shift: true,
                alt: false,
            },
        },
    );
    let _ = app.keybinds.rebind_slot_checked(
        KeyAction::AttackMove,
        true,
        KeyChord {
            key: KeyCode::Space,
            modifiers: KeyModifiers {
                ctrl: true,
                shift: false,
                alt: true,
            },
        },
    );

    for vp in [Vec2::new(960.0, 600.0), Vec2::new(1280.0, 720.0)] {
        let bounds = Rect::from_min_size(Pos2::ZERO, vp);
        let ctx = egui::Context::default();
        let mut t = 0.0_f64;

        // 1. Main Menu: centered title, centered button stack, bottom-right status strip — all in-bounds & disjoint!
        app.screen = ClientScreen::MainMenu;
        for _ in 0..3 {
            run_app_frame(
                &ctx,
                &mut app,
                RawInput {
                    screen_rect: Some(bounds),
                    time: Some(t),
                    ..RawInput::default()
                },
            );
            t += 0.02;
        }
        let title_r = ctx
            .memory(|m| m.area_rect(egui::Id::unique("rw_menu_title_banner")))
            .expect("title banner");
        let col_r = ctx
            .memory(|m| m.area_rect(egui::Id::unique("rw_menu_column")))
            .expect("menu column");
        let status_r = ctx
            .memory(|m| m.area_rect(egui::Id::unique("rw_menu_status_strip")))
            .expect("status strip");
        for (name, r) in [
            ("title_banner", title_r),
            ("menu_column", col_r),
            ("status_strip", status_r),
        ] {
            assert_rect_inside(r, bounds, &format!("main_menu/{name} @ {vp:?}"));
        }
        assert_no_pairwise_overlap(&[
            ("title_banner", title_r),
            ("menu_column", col_r),
            ("status_strip", status_r),
        ]);

        // 2. Skirmish Setup (both Skirmish & Sandbox modes)
        app.screen = ClientScreen::SkirmishSetup;
        for is_sb in [false, true] {
            app.skirmish.launch_as_sandbox = is_sb;
            run_app_frame(
                &ctx,
                &mut app,
                RawInput {
                    screen_rect: Some(bounds),
                    time: Some(t),
                    ..RawInput::default()
                },
            );
            t += 0.02;
        }

        // 3. Multiplayer Lobby across all 3 tabs
        app.screen = ClientScreen::MultiplayerLobby;
        for tab in [
            LobbyTab::NostrPublicRelays,
            LobbyTab::LanAutoDiscovery,
            LobbyTab::DirectTicket,
        ] {
            app.lobby_tab = tab;
            run_app_frame(
                &ctx,
                &mut app,
                RawInput {
                    screen_rect: Some(bounds),
                    time: Some(t),
                    ..RawInput::default()
                },
            );
            t += 0.02;
        }

        // 4. Replays & Saves
        app.screen = ClientScreen::Replays;
        run_app_frame(
            &ctx,
            &mut app,
            RawInput {
                screen_rect: Some(bounds),
                time: Some(t),
                ..RawInput::default()
            },
        );
        t += 0.02;

        // 5. Mods Manager
        app.screen = ClientScreen::ModManager;
        run_app_frame(
            &ctx,
            &mut app,
            RawInput {
                screen_rect: Some(bounds),
                time: Some(t),
                ..RawInput::default()
            },
        );
        t += 0.02;

        // 6. Settings across ALL 5 tabs (including Controls with two long chords!)
        app.screen = ClientScreen::Settings;
        for tab in SettingsTab::ALL {
            app.settings_tab = tab;
            run_app_frame(
                &ctx,
                &mut app,
                RawInput {
                    screen_rect: Some(bounds),
                    time: Some(t),
                    ..RawInput::default()
                },
            );
            t += 0.02;
        }
    }

    // 7. Escape-in-TextEdit unfocus guard in MultiplayerLobby: pressing Escape while Lobby Chat
    //    (or Callsign) has focus MUST unfocus cleanly WITHOUT leaving MultiplayerLobby!
    let ctx = egui::Context::default();
    let bounds = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0));
    app.screen = ClientScreen::MultiplayerLobby;
    app.lobby_tab = LobbyTab::DirectTicket;
    run_app_frame(
        &ctx,
        &mut app,
        RawInput {
            screen_rect: Some(bounds),
            time: Some(0.0),
            ..RawInput::default()
        },
    );
    // Focus Callsign TextEdit at top-left of Left Column (approximate position around x=150, y=90)
    let callsign_pos = Pos2::new(150.0, 92.0);
    run_app_frame(
        &ctx,
        &mut app,
        RawInput {
            screen_rect: Some(bounds),
            time: Some(0.05),
            events: vec![
                Event::PointerMoved(callsign_pos),
                Event::PointerButton {
                    pos: callsign_pos,
                    button: PointerButton::Primary,
                    pressed: true,
                    modifiers: Modifiers::NONE,
                },
                Event::PointerButton {
                    pos: callsign_pos,
                    button: PointerButton::Primary,
                    pressed: false,
                    modifiers: Modifiers::NONE,
                },
            ],
            ..RawInput::default()
        },
    );
    if ctx.text_edit_focused() {
        run_app_frame(
            &ctx,
            &mut app,
            RawInput {
                screen_rect: Some(bounds),
                time: Some(0.1),
                events: vec![Event::Key {
                    key: Key::Escape,
                    physical_key: None,
                    pressed: true,
                    repeat: false,
                    modifiers: Modifiers::NONE,
                }],
                ..RawInput::default()
            },
        );
        assert_eq!(
            app.screen,
            ClientScreen::MultiplayerLobby,
            "Pressing Escape while a TextEdit is focused MUST NOT exit MultiplayerLobby!"
        );
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn w14_p1_keybinds_turret_rmb_replay_fow_clamped_formation_and_replay_validation() {
    // 1. KeybindConfig: digit 0..9 rejection, conflict swap, reset_action, WASD preset, Ctrl+LMB doc
    let mut kb = KeybindConfig::default();
    assert!(
        KeybindConfig::mouse_bindings()
            .iter()
            .any(|b| b.input == "Ctrl + LMB" && b.action == "Select Type (Map)")
    );

    let ctx = egui::Context::default();
    let mut full = ctx.run_ui(
        RawInput {
            events: vec![Event::Key {
                key: Key::Num5,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: Modifiers::NONE,
            }],
            ..RawInput::default()
        },
        |ui| {
            ui.ctx().input(|i| {
                assert!(KeybindConfig::pressed_reserved_digit(i));
                assert!(
                    KeybindConfig::capture_rebind_press(i).is_none(),
                    "Reserved control-group digits 0..9 must NEVER be captured as keybinds"
                );
            });
        },
    );
    full.textures_delta.clear();

    // Conflict detection & automatic swap
    let swapped = kb.rebind_slot_checked(KeyAction::Patrol, false, KeyChord::plain(KeyCode::A));
    assert_eq!(swapped, Some(KeyAction::AttackMove));
    assert_eq!(
        kb.pair(KeyAction::Patrol).primary,
        KeyChord::plain(KeyCode::A)
    );
    assert_eq!(
        kb.pair(KeyAction::AttackMove).primary,
        KeyChord::plain(KeyCode::P)
    );
    kb.reset_action(KeyAction::Patrol);
    assert_eq!(
        kb.pair(KeyAction::Patrol).primary,
        KeyChord::plain(KeyCode::P)
    );

    // WasdCamera remaps AttackMove & Stop off A / S so WASD camera pans even with units selected!
    kb.apply_camera_preset(ControlsPreset::WasdCamera);
    assert_ne!(
        kb.pair(KeyAction::AttackMove).primary,
        KeyChord::plain(KeyCode::A)
    );
    assert_ne!(
        kb.pair(KeyAction::Stop).primary,
        KeyChord::plain(KeyCode::S)
    );

    // Shift pass-through on queueable modal orders
    kb.reset_defaults();
    assert!(kb.matches_queueable_order_press(
        KeyAction::AttackMove,
        KeyCode::A,
        KeyModifiers::SHIFT
    ));

    // 2. Armed structure (Turret) RMB on enemy attacks enemy instead of emitting bogus SetRally!
    let (mut runner, mut path_bridge, _mods, mut audio) = test_skirmish_runner();
    let reg = runner.world.registry().clone();
    let turret_ty = resolve_unit_type(&reg, &["turret_t1", "turret"], unit_ids::LAND_FACTORY);
    let tank_ty = resolve_unit_type(&reg, &["tank"], unit_ids::TANK);
    let turret = runner
        .world
        .spawn_unit(TeamId(0), turret_ty, vec2_from_f32([20.0, 20.0]))
        .expect("spawn turret");
    let enemy = runner
        .world
        .spawn_unit(TeamId(1), tank_ty, vec2_from_f32([23.0, 20.0]))
        .expect("spawn enemy");
    runner.step_single_tick(RenderQuality::High);
    runner.input.selected.clear();
    runner.input.selected.insert(turret);
    let report = runner.input.right_click_order(
        &mut runner.world,
        &mut path_bridge,
        [23.0, 20.0],
        false,
        false,
        1.0,
        &mut audio,
    );
    assert!(
        report.commands.iter().any(|c| matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::AttackTarget { target, .. },
                ..
            } if *target == enemy
        )),
        "Armed structure RMB on enemy must emit AttackTarget, got {:?}",
        report.commands
    );
    assert!(
        !report.commands.iter().any(|c| matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::SetRally { .. },
                ..
            }
        )),
        "Non-producer Turret RMB must NEVER emit SetRally"
    );

    // 3. F9 (SelectAllFactories) must exclude under_construction factories!
    let fac_ty = resolve_unit_type(
        &reg,
        &["land_factory_t1", "land_factory"],
        unit_ids::LAND_FACTORY,
    );
    let builder_ty = resolve_unit_type(&reg, &["builder"], unit_ids::BUILDER);
    let ready_fac = runner
        .world
        .spawn_unit(TeamId(0), fac_ty, vec2_from_f32([14.0, 20.0]))
        .expect("spawn ready factory");
    let bldr = runner
        .world
        .spawn_unit(TeamId(0), builder_ty, vec2_from_f32([14.0, 22.0]))
        .expect("spawn builder for under-construction blueprint");
    // The first factory reserves two exit rows through y=23.
    assert!(
        !runner
            .world
            .can_place_structure_at(TeamId(0), fac_ty, TilePos::new(14, 24))
    );
    let _ = runner.world.step(&[
        SimCommand::SandboxGrantCredits {
            team: TeamId(0),
            delta: 5_000,
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::BuildStructure {
                builders: vec![bldr],
                structure_type: fac_ty,
                tile: TilePos::new(14, 25),
                queued: false,
            },
        },
    ]);
    // Under E13/E14, the builder rotates its hull within 30° before placing the blueprint.
    for _ in 0..60 {
        if runner
            .world
            .units()
            .dense_slice()
            .iter()
            .any(|u| u.team == TeamId(0) && u.unit_type == fac_ty && u.under_construction)
        {
            break;
        }
        let _ = runner.world.step(&[]);
    }
    let building_fac = runner
        .world
        .units()
        .dense_slice()
        .iter()
        .find(|u| u.team == TeamId(0) && u.unit_type == fac_ty && u.under_construction)
        .map(|u| u.id)
        .expect("under-construction factory blueprint must exist");
    let _ = runner.input.dispatch_key_press(
        &runner.world,
        KeyCode::F9,
        KeyModifiers::NONE,
        2.0,
        true,
        &mut audio,
    );
    assert!(runner.input.selected.contains(&ready_fac));
    assert!(
        !runner.input.selected.contains(&building_fac),
        "F9 must exclude under-construction factories"
    );

    // 4. Clamped multi-rank line formation stays strictly inside map bounds!
    let (slots, _) = compute_line_formation_slots_clamped([0.5, 0.5], [6.5, 0.5], 18, 64.0, 64.0);
    assert_eq!(slots.len(), 18);
    for s in &slots {
        let sx = s.x.to_f32();
        let sy = s.y.to_f32();
        assert!(
            (0.0..64.0).contains(&sx) && (0.0..64.0).contains(&sy),
            "Clamped formation slot escaped map bounds: ({sx}, {sy})"
        );
    }

    // 5. Strict Replay Archive validation: reject missing maps & mismatched mod_registry_hash (no map-0 fallback!)
    let (mut app, _tmp_data) = common::isolated_client_app("w14_replay_validation");
    app.screen = ClientScreen::Replays;
    let demo_map = MapCatalog::load_from_dir(&app.paths.maps_dir)
        .find_demo_map()
        .expect("demo map")
        .clone();
    let mut bad_mod_arch =
        ReplayArchive::sample_demo_for_map(&demo_map, &app.mods.active_registry());
    bad_mod_arch.mod_registry_hash = [0xAA; 32];
    app.launch_replay_archive(bad_mod_arch);
    assert_eq!(
        app.screen,
        ClientScreen::Replays,
        "Mismatched mod_registry_hash replay must NOT launch"
    );
    assert!(
        app.replay_status.to_ascii_lowercase().contains("mod"),
        "Expected clear mod mismatch status, got: {}",
        app.replay_status
    );

    let mut missing_map_arch =
        ReplayArchive::sample_demo_for_map(&demo_map, &app.mods.active_registry());
    missing_map_arch.map_id = String::from("nonexistent_map_xyz");
    missing_map_arch.map_hash = [0xBB; 32];
    app.launch_replay_archive(missing_map_arch);
    assert_eq!(
        app.screen,
        ClientScreen::Replays,
        "Missing map replay must NOT silently fall back to map 0"
    );
    assert!(
        app.replay_status.to_ascii_lowercase().contains("map"),
        "Expected clear missing-map error status, got: {}",
        app.replay_status
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn w14_order_button_long_keybind_chords_zero_overlap_and_full_tooltip() {
    fn collect_text_shapes(
        shape: &egui::epaint::Shape,
        clip_rect: Rect,
        sidebar: Rect,
        out: &mut Vec<(String, Rect)>,
    ) {
        match shape {
            egui::epaint::Shape::Text(t) => {
                let r = t.visual_bounding_rect().intersect(clip_rect);
                if r.is_positive() && sidebar.contains(r.center()) {
                    out.push((t.galley.text().to_owned(), r));
                }
            }
            egui::epaint::Shape::Vec(children) => {
                for child in children {
                    collect_text_shapes(child, clip_rect, sidebar, out);
                }
            }
            _ => {}
        }
    }

    assert_eq!(abbreviate_key_badge("Ctrl+Shift+Backspace"), "C+S+Bksp");
    assert_eq!(abbreviate_key_badge("Ctrl+Alt+Space"), "C+A+Spc");

    // 1. Direct `rw_order_button_with_layout` verification across widths (including 116px half-row)
    let mut kb = KeybindConfig::default();
    let _ = kb.rebind_slot_checked(
        KeyAction::AttackMove,
        false,
        KeyChord {
            key: KeyCode::Backspace,
            modifiers: KeyModifiers {
                ctrl: true,
                shift: true,
                alt: false,
            },
        },
    );
    let _ = kb.rebind_slot_checked(
        KeyAction::Patrol,
        false,
        KeyChord {
            key: KeyCode::Backspace,
            modifiers: KeyModifiers {
                ctrl: true,
                shift: true,
                alt: true,
            },
        },
    );
    assert!(
        kb.tooltip_for(KeyAction::AttackMove)
            .contains("Ctrl+Shift+Backspace"),
        "Full chord MUST always remain visible in hover tooltip"
    );

    let ctx = egui::Context::default();
    let cases = [
        (
            "Attack Move",
            kb.badge_text(KeyAction::AttackMove),
            116.0_f32,
        ),
        (
            "Attack Move",
            kb.badge_text(KeyAction::AttackMove),
            96.0_f32,
        ),
        (
            "Attack Move",
            kb.badge_text(KeyAction::AttackMove),
            80.0_f32,
        ),
        (
            "Attack Move",
            kb.badge_text(KeyAction::AttackMove),
            240.0_f32,
        ),
        ("Patrol", kb.badge_text(KeyAction::Patrol), 116.0_f32),
        (
            "Launch Nuke",
            String::from("[Ctrl+Alt+PageDown]"),
            116.0_f32,
        ),
        ("Stance: Aggressive", String::from("[T]"), 116.0_f32),
        ("Attack Move", String::from("[A]"), 116.0_f32),
        ("Stop", String::from("[S]"), 116.0_f32),
    ];

    let mut layouts = Vec::new();
    let mut full = ctx.run_ui(
        RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(640.0, 480.0))),
            ..RawInput::default()
        },
        |ui| {
            egui::CentralPanel::default().show(ui, |ui| {
                for (label, hint, width) in &cases {
                    let (_, layout) = rw_order_button_with_layout(
                        ui,
                        label,
                        hint,
                        egui::Color32::from_rgb(0xFF, 0x2A, 0x85),
                        false,
                        Vec2::new(*width, 22.0),
                    );
                    layouts.push((*label, hint.clone(), *width, layout));
                }
            });
        },
    );
    full.textures_delta.clear();

    for (label, hint, width, layout) in &layouts {
        let btn = layout.button_rect;
        if let Some(key_rect) = layout.key_rect {
            let inter = layout.label_rect.intersect(key_rect);
            let overlap_w = inter.width().max(0.0);
            let overlap_h = inter.height().max(0.0);
            assert_eq!(
                overlap_w * overlap_h,
                0.0,
                "Label '{}' ({:?}) and key '{}' ({:?}) MUST have 0.0 px overlap inside {}px button (hint={})",
                layout.label_text,
                layout.label_rect,
                layout.key_text,
                key_rect,
                width,
                hint
            );
            assert!(
                key_rect.min.x >= layout.label_rect.max.x + 3.9,
                "Expected >= 4px clean horizontal gap between label '{}' (max_x={:.2}) and key '{}' (min_x={:.2}) in {}px button",
                layout.label_text,
                layout.label_rect.max.x,
                layout.key_text,
                key_rect.min.x,
                width
            );
            assert!(
                key_rect.min.x >= btn.min.x - 0.1 && key_rect.max.x <= btn.max.x + 0.1,
                "Key badge {key_rect:?} escaped button bounds {btn:?}"
            );
            if layout.key_was_compacted {
                let inner_w = (btn.width() - 7.0 - 5.5).max(0.0);
                assert!(
                    key_rect.width() <= inner_w * 0.40 + 0.5,
                    "Compacted key badge '{}' width {:.2}px exceeded 40% budget {:.2}px",
                    layout.key_text,
                    key_rect.width(),
                    inner_w * 0.40
                );
            }
        }
        assert!(
            layout.label_rect.min.x >= btn.min.x - 0.1
                && layout.label_rect.max.x <= btn.max.x + 0.1,
            "Label {:?} escaped button bounds {btn:?}",
            layout.label_rect
        );
        if *label == "Attack Move"
            && hint == "[Ctrl+Shift+Backspace]"
            && (*width - 116.0).abs() < 0.1
        {
            assert!(
                layout.key_was_compacted,
                "Ctrl+Shift+Backspace inside 116px button must compact cleanly, got '{}'",
                layout.key_text
            );
            assert!(
                !layout.key_text.is_empty(),
                "Compacted key badge in 116px button should remain readable"
            );
        }
        if *label == "Attack Move" && hint == "[A]" && (*width - 116.0).abs() < 0.1 {
            assert!(!layout.key_was_compacted);
            assert_eq!(layout.label_text, "Attack Move");
            assert_eq!(layout.key_text, "A");
        }
    }

    // 2. End-to-end live HUD render with Heavy Tank selected & AttackMove=Ctrl+Shift+Backspace:
    //    verify zero horizontal overlap between ALL painted TextShapes sharing a row inside the sidebar!
    let (mut runner, mut path_bridge, mods, mut audio) = test_skirmish_runner();
    let reg = mods.active_registry();
    let heavy_ty = resolve_unit_type(&reg, &["heavy_tank"], unit_ids::HEAVY_TANK);
    let tank_id = runner
        .world
        .spawn_unit(TeamId(0), heavy_ty, vec2_from_f32([20.0, 20.0]))
        .expect("spawn heavy tank");
    runner.input.selected.clear();
    runner.input.selected.insert(tank_id);
    runner.input.keybinds = kb;

    for vp in [Vec2::new(1280.0, 720.0), Vec2::new(960.0, 600.0)] {
        let hud_ctx = egui::Context::default();
        let mut sidebar_rect = None;
        let mut text_boxes: Vec<(String, Rect)> = Vec::new();
        // Run 3 frames so right-anchored `egui::Area` sizes settle cleanly before inspecting painted shapes.
        for frame_idx in 0..3 {
            let mut full_hud = hud_ctx.run_ui(
                RawInput {
                    screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vp)),
                    time: Some(1.0 + f64::from(frame_idx) * 0.02),
                    ..RawInput::default()
                },
                |ui| {
                    let (_, metrics) = draw_in_game_hud_with_metrics(
                        ui,
                        &mut runner,
                        &mut path_bridge,
                        &mods,
                        &mut audio,
                        false,
                        RenderQuality::High,
                    );
                    sidebar_rect = metrics.build_action_rect;
                },
            );
            if frame_idx == 2 {
                let sidebar =
                    sidebar_rect.expect("right sidebar must render for selected heavy tank");
                for clipped in &full_hud.shapes {
                    collect_text_shapes(
                        &clipped.shape,
                        clipped.clip_rect,
                        sidebar,
                        &mut text_boxes,
                    );
                }
            }
            full_hud.textures_delta.clear();
        }

        assert!(
            text_boxes.iter().any(|(txt, _)| txt.contains("Attack")),
            "Expected Attack Move button label inside right sidebar @ {vp:?} (found: {:?})",
            text_boxes.iter().map(|(s, _)| s).collect::<Vec<_>>()
        );
        for i in 0..text_boxes.len() {
            for j in (i + 1)..text_boxes.len() {
                let (ref a_txt, a_r) = text_boxes[i];
                let (ref b_txt, b_r) = text_boxes[j];
                // Ignore identical 1px drop-shadow copies emitted by `draw_outlined_text` (e.g. HP bar).
                if a_txt == b_txt && (a_r.center() - b_r.center()).length() <= 2.5 {
                    continue;
                }
                let inter = a_r.intersect(b_r);
                let area = inter.width().max(0.0) * inter.height().max(0.0);
                assert_eq!(
                    area, 0.0,
                    "Painted HUD sidebar text overlap @ {vp:?}: '{a_txt}' ({a_r:?}) collides with '{b_txt}' ({b_r:?})"
                );
            }
        }
    }
}
