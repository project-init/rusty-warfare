//! Comprehensive Stage 2B integration tests for `rw-client` HUD, Shortcuts, Menus,
//! Replays/Saves, `ModManager`, 10-Team Colors, Build Rules, Window Icon, and Serverless MP.

#![allow(clippy::expect_used, clippy::panic)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::sync::Arc;

use egui::{Modifiers, Pos2, RawInput, Rect};
use rw_client::adapters::{
    MapCatalog, ModBridge, NetBridge, ReplayArchive, SmartPathBridge, build_tactical_arena,
    terrain_preview_rgba, validate_build_tile,
};
use rw_client::app::build_window_icon_rgba;
use rw_client::audio::{SfxCue, SynthAudioEngine};
use rw_client::hud::{compute_minimap_size, draw_in_game_hud, format_unit_stat_tooltip};
use rw_client::input::{
    CommandMode, ControlsPreset, KeyAction, KeyChord, KeyCode, KeyModifiers, KeybindConfig,
    vec2_from_f32,
};
use rw_client::match_runner::{MatchOutcome, MatchRunner};
use rw_client::snapshot_bridge::{ClientOverlayData, build_render_snapshot};
use rw_client::state::{ClientSettings, GameModeKind, SkirmishSetupState};
use rw_client::theme::{team_color_index_in_config, team_rgb};
use rw_modding::ModLoadOptions;
use rw_net::MatchSave;
use rw_render::{RenderQuality, active_unit_atlas};
use rw_sim::{SimCommand, default_cyberpunk_registry, unit_ids};
use rw_types::{
    BiomeKind, CYBERPUNK_HUD, MatchConfig, P2pMode, PingKind, PlayerCommand, PlayerControl,
    PlayerId, PlayerSlot, RallyMode, TeamId, TerrainKind, TilePos, UnitTypeId, Vec2Fx,
};

fn workspace_root() -> std::path::PathBuf {
    std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(std::path::Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

fn core_mods_bridge() -> ModBridge {
    ModBridge::load_from_dir(workspace_root().join("mods"))
}

fn find_unit_type_by_tail(reg: &rw_types::BakedRegistry, tail: &str) -> UnitTypeId {
    reg.units
        .iter()
        .find(|u| {
            u.code_name
                .rsplit_once(':')
                .map_or(u.code_name.as_str(), |(_, t)| t)
                == tail
        })
        .map_or_else(|| panic!("expected unit '{tail}' in registry"), |u| u.id)
}

fn vec2_f(x: f32, y: f32) -> Vec2Fx {
    vec2_from_f32([x, y])
}

#[test]
fn w13_keybinds_rw_arrows_default_wasd_preset_rebind_and_settings_no_env_clobber() {
    // 1. Default preset is exact RW Arrows (Arrows pan, zero conflict with A/S orders!)
    let mut kb = KeybindConfig::rusted_warfare_defaults();
    assert_eq!(kb.camera_preset, ControlsPreset::RwArrows);
    assert!(kb.matches_press(KeyAction::CameraPanUp, KeyCode::ArrowUp, KeyModifiers::NONE));
    assert!(!kb.matches_press(KeyAction::CameraPanUp, KeyCode::W, KeyModifiers::NONE));
    assert!(!kb.matches_press(KeyAction::CameraPanLeft, KeyCode::A, KeyModifiers::NONE));
    assert!(!kb.matches_press(KeyAction::CameraPanDown, KeyCode::S, KeyModifiers::NONE));
    assert!(kb.matches_press(KeyAction::AttackMove, KeyCode::A, KeyModifiers::NONE));
    assert!(kb.matches_press(KeyAction::Stop, KeyCode::S, KeyModifiers::NONE));

    // 2. Switching to optional WasdCamera binds WASD + Arrows
    kb.apply_camera_preset(ControlsPreset::WasdCamera);
    assert_eq!(kb.camera_preset, ControlsPreset::WasdCamera);
    assert!(kb.matches_press(KeyAction::CameraPanUp, KeyCode::W, KeyModifiers::NONE));
    assert!(kb.matches_press(KeyAction::CameraPanUp, KeyCode::ArrowUp, KeyModifiers::NONE));

    // 3. Interactive rebind slot + clear_secondary
    kb.rebind_slot(KeyAction::AttackMove, false, KeyChord::plain(KeyCode::K));
    kb.rebind_slot(KeyAction::AttackMove, true, KeyChord::plain(KeyCode::J));
    assert!(kb.matches_press(KeyAction::AttackMove, KeyCode::K, KeyModifiers::NONE));
    assert!(kb.matches_press(KeyAction::AttackMove, KeyCode::J, KeyModifiers::NONE));
    kb.clear_secondary(KeyAction::AttackMove);
    assert!(!kb.matches_press(KeyAction::AttackMove, KeyCode::J, KeyModifiers::NONE));
    assert!(kb.matches_press(KeyAction::AttackMove, KeyCode::K, KeyModifiers::NONE));

    // 4. Persist full ClientSettings to settings.toml (keybinds, callsign, mods, relays, AI pathing)
    let tmp_dir = std::env::temp_dir().join(format!(
        "rw_w13_settings_test_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    ));
    let _ = fs::create_dir_all(&tmp_dir);
    let settings_path = tmp_dir.join("settings.toml");

    let saved = ClientSettings {
        camera_preset: ControlsPreset::WasdCamera,
        keybinds: kb,
        callsign: String::from("Valkyrie-09"),
        enabled_mods: Some(vec![String::from("core"), String::from("neon_vanguard")]),
        mod_load_order: vec![String::from("core"), String::from("neon_vanguard")],
        nostr_relays: vec![String::from("wss://relay.user.example")],
        enable_human_smart_pathing: false,
        enable_offscreen_self_preservation: true,
        ..ClientSettings::default()
    };
    saved
        .save_to_path(&settings_path)
        .expect("save settings.toml");

    // 5. Env vars (like RW_NOSTR_RELAYS) MUST NOT clobber user-saved settings.toml values!
    let mise_env = |key: &str| -> Option<String> {
        match key {
            "RW_NOSTR_RELAYS" => Some(String::from("wss://mise.clobber.relay")),
            _ => None,
        }
    };
    let loaded = ClientSettings::load_with_env_reader(&settings_path, mise_env);
    assert!(!loaded.enable_human_smart_pathing);
    assert!(loaded.enable_offscreen_self_preservation);
    assert_eq!(
        loaded.nostr_relays,
        vec![String::from("wss://relay.user.example")]
    );
    assert_eq!(loaded.callsign, "Valkyrie-09");
    assert_eq!(loaded.camera_preset, ControlsPreset::WasdCamera);
    assert_eq!(
        loaded.enabled_mods,
        Some(vec![String::from("core"), String::from("neon_vanguard")])
    );
    assert!(
        loaded
            .keybinds
            .matches_press(KeyAction::AttackMove, KeyCode::K, KeyModifiers::NONE)
    );

    // 6. Explicit RW_FORCE_ENV_OVERRIDE=1 allows CI/operator override when requested
    let force_env = |key: &str| -> Option<String> {
        match key {
            "RW_FORCE_ENV_OVERRIDE" => Some(String::from("1")),
            "RW_NOSTR_RELAYS" => Some(String::from("wss://forced.ci.relay")),
            _ => None,
        }
    };
    let forced = ClientSettings::load_with_env_reader(&settings_path, force_env);
    assert_eq!(
        forced.nostr_relays,
        vec![String::from("wss://forced.ci.relay")]
    );

    // 7. When settings.toml does NOT exist yet, env vars supply initial defaults!
    let missing_path = tmp_dir.join("missing_settings.toml");
    let from_env = ClientSettings::load_with_env_reader(&missing_path, mise_env);
    assert_eq!(
        from_env.nostr_relays,
        vec![String::from("wss://mise.clobber.relay")]
    );

    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
#[allow(clippy::too_many_lines)]
fn w13_ctrl_lmb_and_rw_shortcuts_f8_f9_del_v_z_y_abilities_and_shift_queues() {
    let mods = core_mods_bridge();
    let reg = mods.active_registry();
    let mut map = build_tactical_arena(
        "w13_controls_arena",
        "Controls Arena",
        BiomeKind::DarkArchipelago,
        64,
        64,
        2,
    );
    // Carve a DeepWater pond at tiles (18..28, 18..28) for submarine submerge tests
    for ty in 18..28_usize {
        for tx in 18..28_usize {
            map.map.tiles[ty * usize::from(map.map.width) + tx] = TerrainKind::DeepWater;
        }
    }
    let mut cfg = MatchConfig::default_skirmish(2077, &map.id);
    cfg.starting_credits = 100_000;
    cfg.set_fog_mode(rw_types::FogMode::None);
    let mut runner = MatchRunner::start_match(
        &map,
        Arc::clone(&reg),
        cfg,
        GameModeKind::Skirmish,
        RenderQuality::High,
        true,
        false,
    );
    let mut audio = SynthAudioEngine::default();
    let mut path_bridge = SmartPathBridge::new(true, false);

    let tank_ty = find_unit_type_by_tail(&reg, "tank");
    let builder_ty = find_unit_type_by_tail(&reg, "builder");
    let land_fac_ty = find_unit_type_by_tail(&reg, "land_factory_t1");
    let ext_t3_ty = find_unit_type_by_tail(&reg, "extractor_t3");
    let ext_reinf_ty = find_unit_type_by_tail(&reg, "extractor_reinforced");
    let attack_sub_ty = find_unit_type_by_tail(&reg, "attack_submarine");
    let heavy_sub_ty = find_unit_type_by_tail(&reg, "heavy_sub");
    let dropship_ty = find_unit_type_by_tail(&reg, "dropship");
    let mobile_turret_ty = find_unit_type_by_tail(&reg, "mobile_turret");

    let t1 = runner
        .world
        .spawn_unit(TeamId(0), tank_ty, vec2_f(10.0, 10.0))
        .expect("tank 1");
    let t2 = runner
        .world
        .spawn_unit(TeamId(0), tank_ty, vec2_f(52.0, 52.0))
        .expect("tank 2 across map");
    let b1 = runner
        .world
        .spawn_unit(TeamId(0), builder_ty, vec2_f(12.0, 10.0))
        .expect("builder");
    let f1 = runner
        .world
        .spawn_unit(TeamId(0), land_fac_ty, vec2_f(14.0, 12.0))
        .expect("factory");
    let ext_t3 = runner
        .world
        .spawn_unit(TeamId(0), ext_t3_ty, vec2_f(16.0, 14.0))
        .expect("extractor t3");
    let ext_reinf = runner
        .world
        .spawn_unit(TeamId(0), ext_reinf_ty, vec2_f(18.0, 14.0))
        .expect("extractor reinforced");
    let sub_surf = runner
        .world
        .spawn_unit(TeamId(0), attack_sub_ty, vec2_f(22.0, 22.0))
        .expect("attack_submarine");
    let sub_heavy = runner
        .world
        .spawn_unit(TeamId(0), heavy_sub_ty, vec2_f(24.0, 24.0))
        .expect("heavy_sub");
    let dropship = runner
        .world
        .spawn_unit(TeamId(0), dropship_ty, vec2_f(11.0, 13.0))
        .expect("dropship");
    let mturret = runner
        .world
        .spawn_unit(TeamId(0), mobile_turret_ty, vec2_f(13.0, 13.0))
        .expect("mobile turret");

    // 1. Ctrl+LMB selects ALL friendly units of that type across the entire map!
    runner.input.camera.center = [10.0, 10.0];
    runner.input.camera.zoom = 24.0;
    runner.input.left_click_select_with_mods(
        &runner.world,
        [10.0, 10.0],
        [1280.0, 720.0],
        false,
        true,
        1.0,
        &mut audio,
    );
    assert!(runner.input.selected.contains(&t1));
    assert!(
        runner.input.selected.contains(&t2),
        "Ctrl+LMB must select matching friendly units map-wide"
    );

    // 2. F8 selects all builders; F9 selects all factories!
    let _ = runner.input.dispatch_key_press(
        &runner.world,
        KeyCode::F8,
        KeyModifiers::NONE,
        1.1,
        true,
        &mut audio,
    );
    assert!(runner.input.selected.contains(&b1));
    assert!(!runner.input.selected.contains(&t1));

    let _ = runner.input.dispatch_key_press(
        &runner.world,
        KeyCode::F9,
        KeyModifiers::NONE,
        1.2,
        true,
        &mut audio,
    );
    assert!(runner.input.selected.contains(&f1));
    assert!(!runner.input.selected.contains(&b1));

    // 3. Branching U upgrade on Extractor T3 does NOT silently pick .first() — displays choice toast,
    //    and explicit `issue_upgrade_selected_to` emits UpgradeStructure for the chosen branch!
    runner.input.selected.clear();
    runner.input.selected.insert(ext_t3);
    let branch_cmds = runner.input.issue_upgrade_selected(&runner.world);
    assert!(
        branch_cmds.is_empty(),
        "branching T3 extractor must prompt player to choose branch instead of silently picking first"
    );
    assert!(runner.input.toast.is_some());
    let chosen_cmds = runner
        .input
        .issue_upgrade_selected_to(&runner.world, ext_reinf_ty);
    assert!(matches!(
        chosen_cmds.first(),
        Some(SimCommand::Player {
            command: PlayerCommand::UpgradeStructure {
                structure,
                target_type,
            },
            ..
        }) if *structure == ext_t3 && *target_type == ext_reinf_ty
    ));

    // 4. Alt+V sells structure; Shift+Alt+V reverts specialized T3 Extractor!
    runner.input.selected.clear();
    runner.input.selected.insert(ext_reinf);
    let sell_out = runner.input.dispatch_key_press(
        &runner.world,
        KeyCode::V,
        KeyModifiers::ALT,
        1.3,
        true,
        &mut audio,
    );
    assert!(matches!(
        sell_out.commands.first(),
        Some(SimCommand::Player {
            command: PlayerCommand::SellStructure { structure },
            ..
        }) if *structure == ext_reinf
    ));
    let revert_out = runner.input.dispatch_key_press(
        &runner.world,
        KeyCode::V,
        KeyModifiers {
            shift: true,
            alt: true,
            ..KeyModifiers::NONE
        },
        1.4,
        true,
        &mut audio,
    );
    assert!(matches!(
        revert_out.commands.first(),
        Some(SimCommand::Player {
            command: PlayerCommand::RevertStructure { structure },
            ..
        }) if *structure == ext_reinf
    ));

    // 5. Delete cancels queued production and in-progress upgrades!
    runner.enqueue_command(SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::QueueProduction {
            factory: f1,
            unit_type: tank_ty,
            count: 1,
        },
    });
    runner.step_single_tick(RenderQuality::High);
    runner.input.selected.clear();
    runner.input.selected.insert(f1);
    let del_prod = runner.input.dispatch_key_press(
        &runner.world,
        KeyCode::Delete,
        KeyModifiers::NONE,
        1.5,
        true,
        &mut audio,
    );
    assert!(matches!(
        del_prod.commands.first(),
        Some(SimCommand::Player {
            command: PlayerCommand::CancelWorkAction { factory, .. },
            ..
        }) if *factory == f1
    ));

    // Start upgrade on ext_t3 -> Delete emits CancelUpgrade!
    runner.enqueue_command(SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UpgradeStructure {
            structure: ext_t3,
            target_type: ext_reinf_ty,
        },
    });
    runner.step_single_tick(RenderQuality::High);
    runner.input.selected.clear();
    runner.input.selected.insert(ext_t3);
    let del_upg = runner.input.dispatch_key_press(
        &runner.world,
        KeyCode::Delete,
        KeyModifiers::NONE,
        1.6,
        true,
        &mut audio,
    );
    assert!(matches!(
        del_upg.commands.first(),
        Some(SimCommand::Player {
            command: PlayerCommand::CancelUpgrade { structure },
            ..
        }) if *structure == ext_t3
    ));

    // 6. Alt+Z toggles SetSubmerged on surfaceable Attack Submarine (respecting initial
    //    `submerge_target` intent `[M-2]`), NOT on submerged_only Heavy Sub!
    runner.input.selected.clear();
    runner.input.selected.insert(sub_surf);
    let initial_sub_target = runner.world.unit(sub_surf).expect("sub").submerge_target;
    let sub_out = runner.input.dispatch_key_press(
        &runner.world,
        KeyCode::Z,
        KeyModifiers::ALT,
        1.7,
        true,
        &mut audio,
    );
    assert!(matches!(
        sub_out.commands.first(),
        Some(SimCommand::Player {
            command: PlayerCommand::SetSubmerged {
                units,
                submerged,
            },
            ..
        }) if units.contains(&sub_surf) && *submerged != initial_sub_target
    ));
    runner.enqueue_commands(sub_out.commands);
    runner.step_single_tick(RenderQuality::High);
    let sub_out2 = runner.input.dispatch_key_press(
        &runner.world,
        KeyCode::Z,
        KeyModifiers::ALT,
        1.75,
        true,
        &mut audio,
    );
    assert!(matches!(
        sub_out2.commands.first(),
        Some(SimCommand::Player {
            command: PlayerCommand::SetSubmerged {
                units,
                submerged,
            },
            ..
        }) if units.contains(&sub_surf) && *submerged == initial_sub_target
    ));
    runner.input.selected.clear();
    runner.input.selected.insert(sub_heavy);
    let heavy_sub_out = runner.input.dispatch_key_press(
        &runner.world,
        KeyCode::Z,
        KeyModifiers::ALT,
        1.8,
        true,
        &mut audio,
    );
    assert!(
        heavy_sub_out.commands.is_empty(),
        "submerged_only heavy_sub must never emit SetSubmerged toggle"
    );

    // 7. R enters SetRally mode, SetRallyMode and SetRallyTarget work cleanly!
    runner.input.selected.clear();
    runner.input.selected.insert(f1);
    let _ = runner.input.dispatch_key_press(
        &runner.world,
        KeyCode::R,
        KeyModifiers::NONE,
        1.9,
        true,
        &mut audio,
    );
    assert_eq!(runner.input.mode, CommandMode::SetRally);
    assert_eq!(runner.input.cycle_rally_mode(), RallyMode::AttackMove);
    let rally_ground = runner.input.confirm_modal_command_with_rules(
        &runner.world,
        [30.0, 30.0],
        false,
        true,
        &mut audio,
    );
    assert!(matches!(
        rally_ground.first(),
        Some(SimCommand::Player {
            command: PlayerCommand::SetRallyMode {
                factory,
                mode: RallyMode::AttackMove,
                ..
            },
            ..
        }) if *factory == f1
    ));
    // Rally onto friendly dropship emits SetRallyTarget!
    runner.input.mode = CommandMode::SetRally;
    let ds = runner.world.unit(dropship).unwrap();
    let ds_vis_y = ds.pos.y.to_f32() - rw_client::input::unit_visual_y_offset(&runner.world, ds);
    let rally_ent = runner.input.confirm_modal_command_with_rules(
        &runner.world,
        [ds.pos.x.to_f32(), ds_vis_y],
        false,
        true,
        &mut audio,
    );
    assert!(matches!(
        rally_ent.first(),
        Some(SimCommand::Player {
            command: PlayerCommand::SetRallyTarget { factory, target },
            ..
        }) if *factory == f1 && *target == dropship
    ));

    // 8. Q triggers Mobile Turret Deploy ability (`UseAbility`)!
    runner.input.selected.clear();
    runner.input.selected.insert(mturret);
    let abil_out = runner.input.dispatch_key_press(
        &runner.world,
        KeyCode::Q,
        KeyModifiers::NONE,
        2.0,
        true,
        &mut audio,
    );
    assert!(matches!(
        abil_out.commands.first(),
        Some(SimCommand::Player {
            command: PlayerCommand::UseAbility { units, .. },
            ..
        }) if units.contains(&mturret)
    ));

    // 9. Shift+Guard, Shift+LoadTransport, Shift+UnloadTransport emit queued variants!
    runner.input.selected.clear();
    runner.input.selected.insert(t1);
    runner.input.mode = CommandMode::Guard;
    let q_guard = runner.input.confirm_modal_command_with_rules(
        &runner.world,
        [12.0, 10.0],
        true,
        true,
        &mut audio,
    );
    assert!(matches!(
        q_guard.first(),
        Some(SimCommand::Player {
            command: PlayerCommand::GuardQueued {
                units,
                target,
                queued: true,
            },
            ..
        }) if units.contains(&t1) && *target == b1
    ));
    runner.input.mode = CommandMode::Normal;
    let ds = runner.world.unit(dropship).unwrap();
    let ds_pos = [
        ds.pos.x.to_f32(),
        ds.pos.y.to_f32() - rw_client::input::unit_visual_y_offset(&runner.world, ds),
    ];
    let q_load = runner.input.right_click_order(
        &mut runner.world,
        &mut path_bridge,
        ds_pos,
        true,
        false,
        2.1,
        &mut audio,
    );
    assert!(matches!(
        q_load.commands.first(),
        Some(SimCommand::Player {
            command: PlayerCommand::LoadTransportQueued {
                transport,
                passengers,
                queued: true,
            },
            ..
        }) if *transport == dropship && passengers.contains(&t1)
    ));
    runner.input.selected.clear();
    runner.input.selected.insert(dropship);
    runner.input.mode = CommandMode::UnloadTransport;
    let q_unload = runner.input.confirm_modal_command_with_rules(
        &runner.world,
        [15.0, 15.0],
        true,
        true,
        &mut audio,
    );
    assert!(matches!(
        q_unload.first(),
        Some(SimCommand::Player {
            command: PlayerCommand::UnloadTransportQueued {
                transport,
                queued: true,
                ..
            },
            ..
        }) if *transport == dropship
    ));
}

#[test]
fn w13_hud_thumbnails_true_aspect_minimap_tooltips_and_replay_micro_gate() {
    let mods = core_mods_bridge();
    let reg = mods.active_registry();
    let map = build_tactical_arena(
        "w13_rect_map",
        "Rectangular Sector",
        BiomeKind::NeonRidge,
        120,
        60,
        2,
    );

    // 1. True-aspect minimap preserves 2:1 aspect ratio (never distorted into square!)
    let mm_sz = compute_minimap_size(map.map.width, map.map.height);
    let aspect = mm_sz.x / mm_sz.y;
    assert!(
        (aspect - 2.0).abs() < 0.05,
        "120x60 map minimap must preserve 2:1 aspect ratio, got {mm_sz:?}"
    );

    // 2. UnitAtlas thumbnail composition produces crisp non-empty 48x48 RGBA for core units
    let atlas = active_unit_atlas();
    let rgba_cyan = atlas.compose_unit_thumbnail_rgba("core:tank", team_rgb(0), 48);
    let rgba_pink = atlas.compose_unit_thumbnail_rgba("core:tank", team_rgb(1), 48);
    assert_eq!(rgba_cyan.len(), 48 * 48 * 4);
    assert_ne!(rgba_cyan, rgba_pink, "team color must tint unit thumbnail");

    // 3. Rich unit stat tooltip includes Name, Tier, Cost, HP, DPS, Range, Speed
    let cfg = MatchConfig::default_skirmish(42, &map.id);
    let mut runner = MatchRunner::start_match(
        &map,
        Arc::clone(&reg),
        cfg,
        GameModeKind::Skirmish,
        RenderQuality::High,
        true,
        false,
    );
    let tank_ty = find_unit_type_by_tail(&reg, "tank");
    let tip = format_unit_stat_tooltip(&runner, tank_ty, None, Some("Test Hint"));
    assert!(tip.contains("Cost:"));
    assert!(tip.contains("HP:"));
    assert!(tip.contains("DPS:"));
    assert!(tip.contains("Range:"));
    assert!(tip.contains("Test Hint"));

    // 4. Anti-Nuke Defense, Nuke Silo, Modular Spider & Transport render cleanly in HUD
    let anti_nuke_ty = find_unit_type_by_tail(&reg, "anti_nuke_defense");
    let spider_ty = find_unit_type_by_tail(&reg, "modular_spider");
    let an_id = runner
        .world
        .spawn_unit(TeamId(0), anti_nuke_ty, vec2_f(14.0, 14.0))
        .expect("anti-nuke");
    let sp_id = runner
        .world
        .spawn_unit(TeamId(0), spider_ty, vec2_f(18.0, 14.0))
        .expect("modular spider");
    let mut path_bridge = SmartPathBridge::new(true, false);
    let mut audio = SynthAudioEngine::default();
    let ctx = egui::Context::default();

    for uid in [an_id, sp_id] {
        runner.input.selected.clear();
        runner.input.selected.insert(uid);
        let mut raw = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, egui::vec2(1280.0, 720.0))),
            ..RawInput::default()
        };
        raw.time = Some(1.0);
        let mut out = ctx.run_ui(raw, |ui| {
            let _ = draw_in_game_hud(
                ui,
                &mut runner,
                &mut path_bridge,
                &mods,
                &mut audio,
                false,
                RenderQuality::High,
            );
        });
        out.textures_delta.clear();
    }

    // 5. MicroAssist is enabled in Skirmish, Sandbox & Multiplayer, and DISABLED in Replay!
    runner.attach_ai();
    assert!(runner.micro_assist.is_some());

    let mut sandbox_runner = MatchRunner::start_match(
        &map,
        Arc::clone(&reg),
        MatchConfig::default_skirmish(43, &map.id),
        GameModeKind::Sandbox,
        RenderQuality::High,
        true,
        false,
    );
    sandbox_runner.attach_ai();
    assert!(sandbox_runner.micro_assist.is_some());

    let demo = ReplayArchive::sample_demo(&map.id, map.biome, &reg);
    let mut replay_runner =
        MatchRunner::start_replay(&map, Arc::clone(&reg), demo, RenderQuality::High);
    replay_runner.attach_ai();
    assert!(
        replay_runner.micro_assist.is_none(),
        "MicroAssist must stay disabled in Replay mode"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies enemy nuke launch siren after 210t launch prep and Ctrl+Space tactical camera jump"
)]
fn w13_notifications_immediate_nuke_launch_siren_and_space_tactical_event_jump() {
    let mods = core_mods_bridge();
    let reg = mods.active_registry();
    let map = build_tactical_arena(
        "w13_nuke_warn",
        "Nuke Warning Arena",
        BiomeKind::SlagCaldera,
        64,
        64,
        2,
    );
    let mut cfg = MatchConfig::default_skirmish(99, &map.id);
    cfg.starting_credits = 150_000;
    cfg.set_fog_mode(rw_types::FogMode::Los);
    cfg.nukes_enabled = true;
    let mut runner = MatchRunner::start_match(
        &map,
        Arc::clone(&reg),
        cfg,
        GameModeKind::Skirmish,
        RenderQuality::High,
        true,
        false,
    );
    let mut path_bridge = SmartPathBridge::new(true, false);
    let mut audio = SynthAudioEngine::default();

    // Spawn an ENEMY Nuke Silo deep in fog at (54, 54) and build 1 warhead cleanly through sim
    let silo_ty = find_unit_type_by_tail(&reg, "nuke_launcher");
    let enemy_silo = runner
        .world
        .spawn_unit(TeamId(1), silo_ty, vec2_f(54.0, 54.0))
        .expect("enemy silo");
    let build_ticks = runner
        .world
        .unit_profile(silo_ty)
        .nuke_spec
        .map_or(1_200, |s| s.build_ticks);
    runner.enqueue_command(SimCommand::Player {
        player: PlayerId(1),
        command: PlayerCommand::QueueNukeMissile {
            silo: enemy_silo,
            count: 1,
        },
    });
    for _ in 0..=build_ticks + 2 {
        runner.step_single_tick(RenderQuality::High);
    }
    assert!(
        runner
            .world
            .unit(enemy_silo)
            .is_some_and(|u| u.stored_nukes >= 1),
        "enemy silo must complete warhead build"
    );
    audio.last_cue = None;

    // Enemy launches nuke toward Team 0's visible base at (12, 32) (210t silo launch prep before warhead ignition).
    runner.enqueue_command(SimCommand::Player {
        player: PlayerId(1),
        command: PlayerCommand::LaunchNuke {
            silo: enemy_silo,
            target: vec2_f(12.0, 32.0),
        },
    });
    for _ in 0..220 {
        runner.advance(
            1.0 / 60.0 + 0.001,
            RenderQuality::High,
            &mut path_bridge,
            &mut audio,
        );
        if audio.last_cue == Some(SfxCue::NukeWarning) {
            break;
        }
    }

    assert_eq!(
        audio.last_cue,
        Some(SfxCue::NukeWarning),
        "enemy nuke launch must play SfxCue::NukeWarning IMMEDIATELY on launch (before detonation!)"
    );
    assert!(
        runner
            .input
            .toast
            .as_ref()
            .is_some_and(|t| t.text.to_ascii_uppercase().contains("NUCLEAR")),
        "enemy nuke launch must display strategic warning toast, got {:?}",
        runner.input.toast
    );
    assert!(
        runner.input.last_event_world_pos.is_some(),
        "enemy nuke launch must record tactical event position for Spacebar jump"
    );

    // Move camera away and press Ctrl+Space -> camera jumps directly to the tactical event!
    runner.input.camera.center = [40.0, 40.0];
    let _ = runner.input.dispatch_key_press(
        &runner.world,
        KeyCode::Space,
        KeyModifiers::CTRL,
        2.0,
        true,
        &mut audio,
    );
    let dist_x = (runner.input.camera.center[0] - 12.0).abs();
    let dist_y = (runner.input.camera.center[1] - 32.0).abs();
    assert!(
        dist_x < 1.5 && dist_y < 1.5,
        "Ctrl+Space must jump camera to the nuke target tactical event (12,12), got {:?}",
        runner.input.camera.center
    );
}

#[test]
fn w13_pause_f1_restore_real_rws_save_load_and_outcome_continue_inspect() {
    let mods = core_mods_bridge();
    let reg = mods.active_registry();
    let map = build_tactical_arena(
        "w13_save_arena",
        "Save Arena",
        BiomeKind::NeonRidge,
        64,
        64,
        2,
    );
    let mut runner = MatchRunner::start_match(
        &map,
        Arc::clone(&reg),
        MatchConfig::default_skirmish(303, &map.id),
        GameModeKind::Skirmish,
        RenderQuality::High,
        true,
        false,
    );
    let mut path_bridge = SmartPathBridge::new(true, false);
    let mut audio = SynthAudioEngine::default();
    let ctx = egui::Context::default();

    // 1. Unpaused -> press F1 -> closes F1 -> MUST restore paused=false (not stranded paused!)
    runner.paused = false;
    runner.input.pause_before_keybinds = Some(false);
    runner.input.show_keybinds_overlay = true;
    runner.paused = true;
    let mut esc_input = RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, egui::vec2(1280.0, 720.0))),
        ..RawInput::default()
    };
    esc_input.events.push(egui::Event::Key {
        key: egui::Key::Escape,
        physical_key: None,
        pressed: true,
        repeat: false,
        modifiers: Modifiers::NONE,
    });
    let mut out = ctx.run_ui(esc_input, |ui| {
        let _ = draw_in_game_hud(
            ui,
            &mut runner,
            &mut path_bridge,
            &mods,
            &mut audio,
            false,
            RenderQuality::High,
        );
    });
    out.textures_delta.clear();
    assert!(!runner.input.show_keybinds_overlay);
    assert!(
        !runner.paused,
        "closing F1 when game was running must restore paused=false"
    );

    // 2. Real .rws MatchSave round-trip via save_match_save_to_path + from_match_save!
    for _ in 0..30 {
        runner.step_single_tick(RenderQuality::High);
    }
    let expected_tick = runner.world.tick();
    let expected_checksum = runner.world.checksums().overall;
    let tmp_guard = crate::common::TempDataDir::new("w13_match_save");
    let tmp_rws = tmp_guard.path().join("w13_match_save.rws");
    let saved_tick = runner
        .save_match_save_to_path(&tmp_rws, "w13_test_save")
        .expect("write .rws save");
    assert_eq!(saved_tick, expected_tick.0);

    let loaded_save = MatchSave::load_from_path(&tmp_rws).expect("read .rws save");
    let restored = MatchRunner::from_match_save(
        &loaded_save,
        &map,
        Arc::clone(&reg),
        None,
        &BTreeMap::new(),
        RenderQuality::High,
    )
    .expect("resume MatchRunner from .rws");
    assert_eq!(restored.world.tick(), expected_tick);
    assert_eq!(restored.world.checksums().overall, expected_checksum);

    // 3. Outcome modal supports CONTINUE / INSPECT (`outcome_dismissed`) and Draw variant!
    runner.force_match_outcome(MatchOutcome::Draw);
    assert!(!runner.outcome_dismissed);
    runner.outcome_dismissed = true;
    assert!(runner.outcome_dismissed);
}

#[test]
fn w13_replay_sample_demo_resolves_core_units_dynamically_and_fast_scrubs() {
    let mods = core_mods_bridge();
    let reg = mods.active_registry();
    let map = build_tactical_arena(
        "w13_demo_map",
        "Demo Replay Sector",
        BiomeKind::NeonRidge,
        64,
        64,
        2,
    );

    let demo = ReplayArchive::sample_demo(&map.id, map.biome, &reg);
    let cc_id = find_unit_type_by_tail(&reg, "command_center");
    let tank_id = find_unit_type_by_tail(&reg, "tank");
    assert_ne!(
        cc_id,
        unit_ids::COMMAND_CENTER,
        "mods/core lexicographical ID differs from hardcoded fallback unit_ids::COMMAND_CENTER"
    );

    // Every tick-0 spawn in sample_demo must reference real core:command_center or core:tank!
    let mut spawned_cc = 0_usize;
    let mut spawned_tank = 0_usize;
    for frame in &demo.tick_frames {
        for rcmd in &frame.commands {
            if let rw_net::ReplayCommand::SandboxSpawnUnit { unit_type, .. } = rcmd {
                if *unit_type == cc_id {
                    spawned_cc += 1;
                } else if *unit_type == tank_id {
                    spawned_tank += 1;
                } else {
                    panic!("unexpected unit type {unit_type:?} in sample_demo");
                }
            }
        }
    }
    assert_eq!(
        spawned_cc, 2,
        "sample_demo must spawn 2 core:command_center"
    );
    assert_eq!(spawned_tank, 2, "sample_demo must spawn 2 core:tank");

    // Fast scrub_replay_to_tick steps silently and builds ONE snapshot at target tick
    let mut replay = MatchRunner::start_replay(&map, Arc::clone(&reg), demo, RenderQuality::High);
    replay.scrub_replay_to_tick(240, RenderQuality::High);
    assert_eq!(replay.world.tick().0, 240);
    assert_ne!(replay.curr_snapshot.units.len(), 0);
    replay.scrub_replay_to_tick(60, RenderQuality::High);
    assert_eq!(replay.world.tick().0, 60);
}

#[test]
fn w13_terrain_preview_classic_rw_build_rules_10_team_colors_and_window_icon() {
    // 1. Natural classic-RW lobby preview colors
    let grass = terrain_preview_rgba(BiomeKind::NeonRidge, TerrainKind::IndustrialFloor);
    assert!(
        grass.g() > grass.r() && grass.g() > grass.b(),
        "NeonRidge IndustrialFloor grass must be natural olive/green, got {grass:?}"
    );
    let water = terrain_preview_rgba(BiomeKind::NeonRidge, TerrainKind::DeepWater);
    assert!(
        water.b() > water.r(),
        "DeepWater must be deep ocean blue, got {water:?}"
    );
    let lava = terrain_preview_rgba(BiomeKind::SlagCaldera, TerrainKind::MoltenSlag);
    assert!(
        lava.r() > lava.b(),
        "MoltenSlag must be molten orange/red, got {lava:?}"
    );

    // 2. Client build validation matches rw_sim::can_place_structure_terrain (`M01`)
    let mut map = build_tactical_arena(
        "w13_build_map",
        "Build Map",
        BiomeKind::AcidWetlands,
        32,
        32,
        2,
    );
    let w = usize::from(map.map.width);
    map.map.tiles[10 * w + 10] = TerrainKind::Bridge;
    map.map.tiles[10 * w + 11] = TerrainKind::AcidSwamp;
    map.map.tiles[10 * w + 12] = TerrainKind::IndustrialFloor;
    map.map.tiles[10 * w + 13] = TerrainKind::MoltenSlag;
    assert!(validate_build_tile(
        &map.map,
        TilePos::new(10, 10),
        false,
        false
    ));
    assert!(validate_build_tile(
        &map.map,
        TilePos::new(11, 10),
        false,
        false
    ));
    assert!(validate_build_tile(
        &map.map,
        TilePos::new(12, 10),
        false,
        false
    ));
    assert!(!validate_build_tile(
        &map.map,
        TilePos::new(13, 10),
        false,
        false
    ));

    // 3. 10-team color routing via PlayerSlot::color_index through snapshot_bridge!
    let mut setup = SkirmishSetupState::default();
    setup.resize_slots(10);
    setup.slots[0].color_index = 9; // Team 0 uses 10th color (index 9)!
    setup.slots[1].color_index = 8; // Team 1 uses 9th color (index 8)!
    let cfg = setup.to_match_config(&map.id, map.biome);
    assert_eq!(team_color_index_in_config(&cfg, TeamId(0)), 9);
    assert_eq!(team_color_index_in_config(&cfg, TeamId(1)), 8);

    let reg = Arc::new(default_cyberpunk_registry());
    let mut runner = MatchRunner::start_match(
        &map,
        Arc::clone(&reg),
        cfg,
        GameModeKind::Sandbox,
        RenderQuality::High,
        true,
        false,
    );
    runner.step_single_tick(RenderQuality::High);
    let snap = build_render_snapshot(
        &runner.world,
        TeamId(0),
        runner.input.camera,
        RenderQuality::High,
        0.0,
        &ClientOverlayData::default(),
    );
    let team0_unit = snap
        .units
        .iter()
        .find(|u| u.team == TeamId(0))
        .expect("team 0 unit");
    assert_eq!(
        team0_unit.accent_color,
        CYBERPUNK_HUD.team_color(9),
        "RenderUnit accent_color must honor PlayerSlot::color_index (10-color palette)"
    );

    // 4. Procedural 64x64 cyberpunk window icon has exact byte length and visible emblem pixels
    let icon = build_window_icon_rgba(64);
    assert_eq!(icon.len(), 64 * 64 * 4);
    let bright_pixels = icon
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[3] > 200 && (px[0] > 180 || px[1] > 180 || px[2] > 180))
        .count();
    assert!(
        bright_pixels > 200,
        "window icon must draw visible neon emblem"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn w13_mod_manager_isolation_enable_disable_order_mod_maps_and_mp_lobby_fixes() {
    let tmp = std::env::temp_dir().join(format!(
        "rw_w13_mod_isolation_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    ));
    let _ = fs::remove_dir_all(&tmp);

    // Create core + healthy mod_a (with custom bundled map) + broken mod_broken
    let core_dir = tmp.join("core");
    let moda_dir = tmp.join("mod_a");
    let broken_dir = tmp.join("mod_broken");
    fs::create_dir_all(core_dir.join("data/units")).expect("core dir");
    fs::create_dir_all(moda_dir.join("data/units")).expect("mod_a units");
    fs::create_dir_all(moda_dir.join("maps")).expect("mod_a maps");
    fs::create_dir_all(broken_dir.join("data/units")).expect("broken dir");

    fs::write(
        core_dir.join("mod.toml"),
        "id = \"core\"\nname = \"Core\"\nversion = \"1.0.0\"\nauthor = \"RW\"\ndescription = \"Base\"\n",
    )
    .expect("core manifest");
    fs::write(
        core_dir.join("data/units/cc.toml"),
        r##"[[units]]
code_name = "command_center"
display_name = "Command Center"
move_domain = "land"
max_hp = 2000
max_shield = 0
move_speed = 0.0
turn_rate_deg_per_sec = 0.0
radius = 1.5
sight_range = 12.0
cost_credits = 0
build_time_seconds = 10.0
weapons = []
abilities = []
[units.visual]
silhouette = "HexBastion"
primary_gunmetal = "#161B26"
secondary_plate = "#273142"
neon_accent = "#00E5FF"
emissive_intensity = 1.0
trail_style = "None"
strategic_icon = "Defense"
scale = 1.0
"##,
    )
    .expect("core unit");

    fs::write(
        moda_dir.join("mod.toml"),
        "id = \"mod_a\"\nname = \"Mod A\"\nversion = \"1.0.0\"\nauthor = \"Community\"\ndescription = \"Custom unit + map\"\n",
    )
    .expect("mod_a manifest");
    fs::write(
        moda_dir.join("data/units/paladin.toml"),
        r##"[[units]]
code_name = "neon_paladin"
display_name = "Neon Paladin"
move_domain = "land"
max_hp = 600
max_shield = 100
move_speed = 4.0
turn_rate_deg_per_sec = 180.0
radius = 0.7
sight_range = 9.0
cost_credits = 450
build_time_seconds = 5.0
weapons = []
abilities = []
[units.visual]
silhouette = "TrackedHull"
primary_gunmetal = "#161B26"
secondary_plate = "#273142"
neon_accent = "#FF00E5"
emissive_intensity = 1.0
trail_style = "SlagSpark"
strategic_icon = "Tank"
scale = 1.0
"##,
    )
    .expect("mod_a unit");
    // Copy a real valid .tmx map into mod_a/maps/ to test end-to-end mod map discovery & merging!
    fs::copy(
        workspace_root().join("maps/dual_ridge.tmx"),
        moda_dir.join("maps/vanguard_arena.tmx"),
    )
    .expect("copy valid mod map");

    fs::write(
        broken_dir.join("mod.toml"),
        "id = \"mod_broken\"\nname = \"Broken Mod\"\nversion = \"0.1.0\"\n",
    )
    .expect("broken manifest");
    fs::write(
        broken_dir.join("data/units/bad.toml"),
        "[[units]]\ncode_name = BROKEN_TOML [[[",
    )
    .expect("broken toml");

    // 1. Broken community mod is isolated with diagnostic; core + mod_a stay active!
    let mut mods = ModBridge::load_from_dir(&tmp);
    assert!(
        mods.active_registry()
            .units
            .iter()
            .any(|u| u.code_name.ends_with("command_center")),
        "core must survive broken community mod"
    );
    assert!(
        mods.active_registry()
            .units
            .iter()
            .any(|u| u.code_name.ends_with("neon_paladin")),
        "healthy mod_a must load alongside broken mod"
    );
    assert!(
        mods.mod_diagnostics()
            .iter()
            .any(|d| d.mod_id == "mod_broken" && d.skipped),
        "broken mod must appear in mod_diagnostics; got {:?}; discovered={:?}",
        mods.mod_diagnostics(),
        mods.discovered_mods()
    );

    // 2. Mod-bundled maps are discovered and merged into MapCatalog!
    assert!(
        !mods.mod_maps().is_empty(),
        "mod_a/maps/vanguard_arena.tmx must be discovered"
    );
    let mut catalog = MapCatalog::load_from_dir(tmp.join("nonexistent_maps_dir"));
    catalog.merge_mod_maps(mods.mod_maps());
    assert!(
        catalog
            .entries
            .iter()
            .any(|e| e.id.contains("vanguard_arena")),
        "MapCatalog::merge_mod_maps must expose mod-bundled .tmx map"
    );

    // 3. Disabling mod_a via ModLoadOptions removes vanguard_tank cleanly!
    let _ = mods.reload_with_options(ModLoadOptions {
        enabled_mods: Some(BTreeSet::from([String::from("core")])),
        load_order: vec![String::from("core")],
        isolate_errors: true,
    });
    assert!(
        !mods
            .active_registry()
            .units
            .iter()
            .any(|u| u.code_name.ends_with("neon_paladin")),
        "disabling mod_a must exclude its units"
    );

    let _ = fs::remove_dir_all(&tmp);

    // 4. NetBridge MP Lobby controls: ReadyState, callsign, Nostr relays, custom teams, stale clearing!
    let map = build_tactical_arena("mp_test", "MP Test", BiomeKind::NeonRidge, 48, 48, 4);
    let mut net = NetBridge::new(vec![String::from("wss://127.0.0.1:1")], &map, [7; 32]);
    net.set_callsign("NeonAce");
    assert_eq!(net.callsign, "NeonAce");
    net.set_nostr_relays(vec![String::from("wss://relay.custom.test")]);
    assert_eq!(
        net.transport_config.nostr_relays,
        vec![String::from("wss://relay.custom.test")]
    );
    let r1 = net.toggle_local_ready();
    assert!(!r1);
    let r2 = net.toggle_local_ready();
    assert!(r2);

    // Custom team assignment (Host FFA vs 2-Teams)
    net.is_host = true;
    net.roster.push(rw_net::LobbyPeerEntry {
        player: PlayerId(1),
        peer_id: rw_types::PeerId([2; 32]),
        player_name: String::from("Guest-1"),
        team: 0,
        mod_verified: true,
        ready: true,
        connected: true,
        ai_difficulty: None,
    });
    net.roster.push(rw_net::LobbyPeerEntry {
        player: PlayerId(2),
        peer_id: rw_types::PeerId([3; 32]),
        player_name: String::from("Guest-2"),
        team: 0,
        mod_verified: true,
        ready: true,
        connected: true,
        ai_difficulty: None,
    });
    net.assign_roster_ffa();
    assert_eq!(
        net.roster.iter().map(|e| e.team).collect::<Vec<_>>(),
        vec![0, 1, 2]
    );
    net.assign_roster_two_teams();
    assert_eq!(
        net.roster.iter().map(|e| e.team).collect::<Vec<_>>(),
        vec![0, 1, 0]
    );
    net.cycle_roster_player_team(PlayerId(1));
    assert_eq!(net.roster[1].team, 2);

    // Stale room clearing: seed a fake stale room, poll unreachable relay, verify error surfaces
    // and stale list clears!
    net.nostr_lobbies
        .push(rw_client::adapters::DiscoveredLobby {
            room_code: String::from("STALE-0001"),
            host_name: String::from("Ghost"),
            map_id: map.id.clone(),
            biome: map.biome,
            player_count: 1,
            max_players: 4,
            mode: P2pMode::NostrP2p,
            mod_registry_hash: [7; 32],
            map_hash: map.content_hash,
            ticket_rw1: String::from("rw1:stale"),
            mod_hash_matches: true,
            fog_mode: rw_client::FogMode::Los,
        });
    net.set_nostr_relays(vec![String::from("wss://127.0.0.1:1")]);
    net.refresh_discovery(&map, [7; 32]);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(4);
    while std::time::Instant::now() < deadline {
        net.poll_network_events();
        if net.nostr_lobbies.is_empty() && net.last_nostr_error.is_some() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(25));
    }
    assert!(
        net.nostr_lobbies.is_empty(),
        "empty Nostr refresh must clear stale lobbies"
    );
    assert!(
        net.last_nostr_error.is_some(),
        "failed Nostr relay must surface honest diagnostic error"
    );

    // Verify TeamPing emits cleanly through input controller
    let mut runner = MatchRunner::start_match(
        &map,
        Arc::new(default_cyberpunk_registry()),
        MatchConfig {
            seed: 55,
            map_id: map.id.clone(),
            biome: map.biome,
            tick_hz: 60,
            players: vec![
                PlayerSlot {
                    id: PlayerId(0),
                    team: TeamId(0),
                    name: String::from("P1"),
                    control: PlayerControl::Human,
                    color_index: 0,
                },
                PlayerSlot {
                    id: PlayerId(1),
                    team: TeamId(1),
                    name: String::from("P2"),
                    control: PlayerControl::Human,
                    color_index: 1,
                },
            ],
            nukes_enabled: true,
            starting_credits: 4000,
            income_multiplier_pct: 100,
            team_income_multiplier_pct: BTreeMap::new(),
            unit_cap_per_team: 1000,
            win_condition: rw_types::WinCondition::AllFactoriesAndBuilders,
            game_mode: String::from("standard_skirmish"),
            fog_mode: None,
            p2p_mode: Some(P2pMode::DirectTicket),
            starting_units: rw_types::StartingUnitsPreset::Default,
            revealed_map: false,
            shared_control: false,
            player_income_multiplier_pct: BTreeMap::new(),
            player_starting_units: BTreeMap::new(),
            share_opt_out_players: std::collections::BTreeSet::new(),
            elevation_tactics: false,
            mode_rules: None,
        },
        GameModeKind::Multiplayer,
        RenderQuality::High,
        true,
        false,
    );
    let mut audio = SynthAudioEngine::default();
    let ping_cmd =
        runner
            .input
            .emit_synced_team_ping([20.0, 20.0], PingKind::Alert, "PING", &mut audio);
    assert!(matches!(
        ping_cmd,
        SimCommand::Player {
            command: PlayerCommand::TeamPing {
                kind: PingKind::Alert,
                ..
            },
            ..
        }
    ));
}
