//! Desktop workflows exercised with real files in a disposable user profile.
#![allow(
    clippy::expect_used,
    reason = "fixture setup must fail the test immediately"
)]
use super::common;

use std::fs;
use std::path::Path;

use egui::{Context, Event, Key};
use rw_client::input::KeyAction;
use rw_client::{
    ClientApp, ClientPaths, ClientScreen, ClientSettings, GameModeKind, ReplayArchive,
};
use rw_render::RenderQuality;
use rw_types::{P2pMode, RoomTicket, TeamId, WinCondition};

fn frame(ctx: &Context, app: &mut ClientApp, events: Vec<Event>) -> egui::FullOutput {
    let mut out = ctx.run_ui(
        egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1280.0, 800.0),
            )),
            events,
            ..Default::default()
        },
        |ui| {
            app.draw_ui(ui);
        },
    );
    out.textures_delta.clear();
    out
}

fn press(ctx: &Context, app: &mut ClientApp, key: Key) {
    for pressed in [true, false] {
        frame(
            ctx,
            app,
            vec![Event::Key {
                key,
                physical_key: Some(key),
                pressed,
                repeat: false,
                modifiers: egui::Modifiers::NONE,
            }],
        );
    }
}

#[test]
fn edit_copy_preserves_original_map_slots_and_objectives_through_save_replay_and_cancel() {
    let (mut app, dir) = common::isolated_client_app("edit_copy");
    let map = app.maps.entries[app.skirmish.selected_map_idx].clone();
    let source = map.source_path.unwrap();
    let original_map = fs::read(&source).unwrap();
    app.skirmish.game_mode = "hq_assassination".into();
    app.launch_skirmish(false);
    for _ in 0..18 {
        app.runner.step_single_tick(RenderQuality::High);
    }
    let original = app.runner.world.checksums();
    let cfg = app.runner.world.config().clone();
    assert_eq!(cfg.win_condition, WinCondition::CommandCenterOnly);
    app.save_active_match_state();
    let path = app.discovered_saves[0].path.clone();
    let bytes = fs::read(&path).unwrap();
    app.screen = ClientScreen::Replays;
    app.confirm_delete_file = Some((path.clone(), "original".to_owned(), true));
    press(&Context::default(), &mut app, Key::Escape);
    assert!(app.confirm_delete_file.is_none());
    assert_eq!(app.screen, ClientScreen::Replays);
    assert_eq!(app.runner.world.checksums(), original);

    assert_eq!(app.edit_sandbox_copy(&path).unwrap(), original.tick.0);
    assert_eq!(app.runner.mode, GameModeKind::Sandbox);
    assert_eq!(app.runner.world.config(), &cfg);
    assert_eq!(app.runner.world.checksums(), original);
    app.runner.sandbox_set_invincible(Some(TeamId(0)), true);
    app.runner.step_single_tick(RenderQuality::High);
    let edited = app.runner.world.checksums();
    assert!(app.runner.world.is_team_invincible(TeamId(0)));
    app.save_active_match_state();
    app.save_active_match_replay();
    assert_eq!(app.discovered_saves.len(), 2);
    let copy = app
        .discovered_saves
        .iter()
        .find(|s| s.path != path)
        .unwrap()
        .path
        .clone();
    let invalid = dir.path().join("invalid.rws");
    fs::write(&invalid, b"truncated save").unwrap();
    assert!(app.edit_sandbox_copy(&invalid).is_err());
    assert_eq!(app.runner.world.checksums(), edited);
    app.launch_match_save_from_path(&copy).unwrap();
    assert_eq!(app.runner.mode, GameModeKind::Sandbox);
    assert_eq!(app.runner.world.checksums(), edited);
    let replay = ReplayArchive::load_from_path(&app.discovered_replays[0].path).unwrap();
    app.launch_replay_archive(replay);
    assert_eq!(app.runner.mode, GameModeKind::Replay);
    app.runner
        .scrub_replay_to_tick(edited.tick.0, RenderQuality::High);
    assert_eq!(app.runner.world.checksums(), edited);
    assert_eq!(app.runner.world.config(), &cfg);
    app.launch_match_save_from_path(&path).unwrap();
    assert_eq!(app.runner.mode, GameModeKind::Skirmish);
    assert_eq!(app.runner.world.checksums(), original);
    assert_eq!(fs::read(source).unwrap(), original_map);
    assert_eq!(fs::read(path).unwrap(), bytes);
}

#[test]
fn chat_consumes_enter_escape_and_unicode_then_focus_loss_cancels_drags() {
    let (mut app, _dir) = common::isolated_client_app("chat_focus");
    app.launch_skirmish(false);
    let ctx = Context::default();
    let text = "Équipe 東京 🚀";
    for key in [Key::Escape, Key::Enter] {
        press(&ctx, &mut app, Key::Enter);
        assert!(app.runner.input.chat_open);
        frame(&ctx, &mut app, vec![Event::Text(text.to_owned())]);
        assert_eq!(app.runner.input.chat_draft, text);
        press(&ctx, &mut app, key);
        let input = &app.runner.input;
        assert!(!input.chat_open && input.chat_draft.is_empty() && !input.show_pause_menu);
        assert_eq!(
            app.runner.chat_messages.len(),
            usize::from(key == Key::Enter)
        );
    }
    assert_eq!(app.runner.chat_messages[0].text, text);
    let input = &mut app.runner.input;
    input.box_drag_start_world = Some([2.0, 3.0]);
    input.build_drag_start_world = Some([1.0, 1.0]);
    input.begin_rmb_drag_screen([5.0, 5.0], [45.0, 15.0]);
    input.on_focus_lost();
    assert!(input.box_drag_start_world.is_none() && input.build_drag_start_world.is_none());
    assert!(input.rmb_drag_start_screen.is_none() && input.rmb_drag_start_world.is_none());
}

#[test]
fn keybind_conflicts_and_sanitized_settings_survive_restart() {
    let (mut app, _dir) = common::isolated_client_app("bindings");
    let stop = app.keybinds.active_primary(KeyAction::Stop).unwrap();
    let attack = app.keybinds.active_primary(KeyAction::AttackMove).unwrap();
    assert_eq!(
        app.keybinds
            .rebind_slot_checked(KeyAction::AttackMove, false, stop),
        Some(KeyAction::Stop)
    );
    app.settings.callsign = "準備 Équipe".into();
    app.flush_settings();
    let path = &app.paths.settings_path;
    let mut loaded = ClientSettings::load_with_env_reader(path, |_| None);
    assert_eq!(
        loaded.keybinds.active_primary(KeyAction::Stop),
        Some(attack)
    );
    assert_eq!(
        loaded.keybinds.active_primary(KeyAction::AttackMove),
        Some(stop)
    );
    assert_eq!(loaded.callsign, app.settings.callsign);
    loaded.ui_scale = f32::NAN;
    loaded.master_volume = -2.0;
    loaded.scroll_speed = f32::INFINITY;
    loaded.save_to_path_checked(path).unwrap();
    let recovered = ClientSettings::load_with_env_reader(path, |_| None);
    assert!(recovered.ui_scale.is_finite() && recovered.scroll_speed.is_finite());
    assert!(recovered.master_volume.abs() < f32::EPSILON);
    recovered.save_to_path_checked(path).unwrap();
    let again = ClientSettings::load_with_env_reader(path, |_| None);
    assert_eq!(again.callsign, app.settings.callsign);
    assert_eq!(again.keybinds.active_primary(KeyAction::Stop), Some(attack));
    assert!((again.ui_scale - recovered.ui_scale).abs() < f32::EPSILON);
    assert!((again.scroll_speed - recovered.scroll_speed).abs() < f32::EPSILON);
}

fn copy_directory(src: &Path, dest: &Path) {
    fs::create_dir_all(dest).expect("create fixture directory");
    for item in fs::read_dir(src).expect("read core files") {
        let entry = item.expect("read directory entry");
        let new = dest.join(entry.file_name());
        if entry.file_type().expect("check entry type").is_dir() {
            copy_directory(&entry.path(), &new);
        } else {
            fs::copy(entry.path(), new).expect("copy core asset");
        }
    }
}

fn manifest(root: &Path, id: &str, rules: &str) {
    let dir = root.join(id);
    fs::create_dir_all(&dir).expect("create package");
    fs::write(
        dir.join("mod.toml"),
        format!("id = \"{id}\"\nname = \"{id}\"\nversion = \"1.0.0\"\n{rules}\n"),
    )
    .expect("write package manifest");
}

fn click_disable_all(ctx: &Context, app: &mut ClientApp) {
    app.confirm_disable_all_mods = true;
    for _ in 0..3 {
        frame(ctx, app, vec![]);
    }
    let out = frame(ctx, app, vec![]);
    let pos = out
        .shapes
        .iter()
        .rev()
        .find_map(|s| match &s.shape {
            egui::Shape::Text(t) if t.galley.text() == "Disable All" => {
                Some(t.pos + t.galley.size() * 0.5)
            }
            _ => None,
        })
        .expect("find Disable All confirmation");
    for pressed in [true, false] {
        frame(
            ctx,
            app,
            vec![
                Event::PointerMoved(pos),
                Event::PointerButton {
                    pos,
                    button: egui::PointerButton::Primary,
                    pressed,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
        );
    }
    assert!(!app.confirm_disable_all_mods);
}

fn add_custom_unit(root: &Path) {
    fs::create_dir_all(root.join("atlas/data/units")).expect("create unit fixture");
    fs::write(
        root.join("atlas/data/units/custom.toml"),
        r##"[[units]]
code_name = "scout_custom"
display_name = "Scout"
move_domain = "land"
max_hp = 200
max_shield = 0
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
    .expect("create unit fixture");
}

#[test]
fn mod_conflict_recovery_and_disable_all_refresh_maps_saves_and_room_ticket() {
    let dir = common::TempDataDir::new("mod_recovery");
    let mut paths = ClientPaths::with_data_dir(dir.path().join("user"));
    let root = dir.path().join("mods");
    copy_directory(&paths.mods_dir.join("core"), &root.join("core"));
    paths.mods_dir.clone_from(&root);
    manifest(&root, "atlas", "");
    manifest(&root, "beta", "conflicts = [\"atlas\"]");
    manifest(&root, "extra", "[dependencies]\natlas = \">=2.0.0\"");
    fs::create_dir_all(root.join("atlas/maps")).unwrap();
    fs::copy(
        paths.maps_dir.join("dual_ridge.tmx"),
        root.join("atlas/maps/arena.tmx"),
    )
    .unwrap();
    add_custom_unit(&root);
    let mut app = ClientApp::initialize_with_paths(paths, false);
    let diagnostics = app.mods.mod_diagnostics();
    for id in ["beta", "extra"] {
        assert!(
            diagnostics.iter().any(|d| d.mod_id == id && d.skipped),
            "{diagnostics:?}"
        );
    }
    manifest(&root, "beta", "");
    manifest(&root, "extra", "[dependencies]\natlas = \">=1.0.0\"");
    app.trigger_mod_hot_reload();
    assert!(
        app.mods.mod_diagnostics().is_empty(),
        "{:?}",
        app.mods.mod_diagnostics()
    );
    assert_eq!(app.mods.loaded_mods().len(), 4);
    let modded = app.mods.registry_hash();
    let idx = app
        .maps
        .entries
        .iter()
        .position(|m| m.id == "atlas:arena")
        .unwrap();
    assert!(app.select_lobby_map(idx));
    assert!(!app.select_lobby_map(usize::MAX));
    assert_eq!(app.skirmish.selected_map_idx, idx);
    assert!(app.select_lobby_map(0));
    app.launch_skirmish(false);
    app.runner.step_single_tick(RenderQuality::High);
    app.save_active_match_state();
    let path = app.discovered_saves[0].path.clone();
    app.screen = ClientScreen::ModManager;
    app.confirm_disable_all_mods = true;
    let ctx = Context::default();
    press(&ctx, &mut app, Key::Escape);
    assert_eq!(app.screen, ClientScreen::ModManager);
    assert_eq!(app.mods.registry_hash(), modded);
    click_disable_all(&ctx, &mut app);
    assert_eq!(app.mods.loaded_mods().len(), 1);
    assert!(!app.maps.is_mod_map("atlas:arena"));
    let core = app.mods.registry_hash();
    assert_ne!(modded, core);
    assert!(
        app.launch_match_save_from_path(&path)
            .unwrap_err()
            .contains("Mod set mismatch")
    );
    app.launch_skirmish(false);
    assert_eq!(app.runner.world.registry().content_hash, core);
    app.net.stun_enabled = false;
    let ticket = app
        .net
        .host_room(P2pMode::DirectTicket, &app.maps.entries[0], core)
        .unwrap();
    assert_eq!(
        RoomTicket::decode_rw1(&ticket).unwrap().mod_registry_hash,
        core
    );
    app.settings.enabled_mods = None;
    app.apply_mod_settings_and_reload();
    assert_eq!(app.mods.registry_hash(), core);
    assert_eq!(app.settings.enabled_mods, Some(vec![String::from("core")]));
    app.net.close_room();
    app.settings.enabled_mods = None;
    app.apply_mod_settings_and_reload();
    assert_eq!(app.mods.registry_hash(), modded);
    assert!(app.maps.is_mod_map("atlas:arena"));
    app.launch_match_save_from_path(&path).unwrap();
}

#[test]
fn sandbox_bee_offers_explode_until_the_fuse_starts() {
    use rw_client::hud::{BuildTileKind, collect_context_build_grid};
    use rw_sim::specs::BUG_BEE_EXPLODE;

    let (mut app, _dir) = common::isolated_client_app("bee_explode");
    app.launch_skirmish(true);
    let runner = &mut app.runner;
    let ty = runner
        .world
        .registry()
        .unit_by_code_name("bug_bee")
        .expect("core Bee")
        .id;
    let bee = runner
        .world
        .spawn_unit(TeamId(0), ty, rw_types::Vec2Fx::from_ints(20, 20))
        .expect("spawn Bee");
    runner.input.selected.insert(bee);
    runner.input.build_grid_tab = rw_client::BuildGridTab::Abilities;
    let grid = collect_context_build_grid(runner, &[bee]);
    assert!(grid.tiles.iter().any(|t| matches!(
        t.kind,
        BuildTileKind::UseAbility(BUG_BEE_EXPLODE)
    ) && t.label == "Explode"));
    let commands = runner
        .input
        .trigger_ability_slot(&runner.world, 0, &mut app.audio);
    assert_eq!(commands.len(), 1);
    runner.world.step(&commands);
    assert_eq!(runner.world.unit(bee).unwrap().bee_explode_ticks, 60);
    assert_eq!(
        runner
            .input
            .trigger_ability_slot(&runner.world, 0, &mut app.audio),
        []
    );
    assert_eq!(collect_context_build_grid(runner, &[bee]).ability_count, 0);
    runner.world.step_ticks(59);
    assert_eq!(runner.world.unit(bee).unwrap().bee_explode_ticks, 1);
    runner.world.step(&[]);
    assert!(runner.world.unit(bee).is_none());
}

use common::step_to;

fn cast_deploy(app: &mut ClientApp) {
    use rw_sim::SimCommand;
    use rw_types::{PlayerCommand, PlayerId, Vec2Fx};
    let registry = app.mods.active_registry();
    let proto = registry
        .unit_by_code_name("core:mobile_turret")
        .expect("mobile turret prototype");
    app.runner.enqueue_command(SimCommand::SandboxSpawnUnit {
        team: TeamId(0),
        owner: None,
        unit_type: proto.id,
        pos: Vec2Fx::from_ints(52, 55),
        count: 1,
    });
    step_to(app, 1);
    let unit = app
        .runner
        .world
        .units()
        .dense_slice()
        .iter()
        .find(|u| u.unit_type == proto.id)
        .expect("spawned turret")
        .id;
    let before_cast = app.runner.world.checksums().mod_state;
    app.runner.enqueue_command(SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![unit],
            ability: proto.abilities[0],
            target_point: None,
            target_unit: None,
        },
    });
    step_to(app, 5);
    assert_ne!(app.runner.world.checksums().mod_state, before_cast);
}

fn configure_dividends(root: &Path) {
    let modes = root.join("core/data/game_modes/game_modes.toml");
    let rules = fs::read_to_string(&modes).expect("test dividend schedule");
    fs::write(
        &modes,
        rules.replace(
            "dividend_interval_ticks = \"1800\"",
            "dividend_interval_ticks = \"45\"",
        ),
    )
    .expect("test dividend schedule");
}

#[test]
#[allow(clippy::too_many_lines)]
fn live_reload_keeps_ability_hooks_dividends_and_recording_in_sync() {
    use rw_net::ReplayFile;
    use rw_sim::ModEventSink;
    use rw_types::PlayerId;
    let dir = common::TempDataDir::new("live_registry");
    let mut paths = ClientPaths::with_data_dir(dir.path().join("profile"));
    let root = dir.path().join("mods");
    copy_directory(&paths.mods_dir.join("core"), &root.join("core"));
    paths.mods_dir = root.clone();
    configure_dividends(&root);
    let mut app = ClientApp::initialize_with_paths(paths.clone(), false);
    app.skirmish.game_mode = "income_wars".into();
    app.skirmish.seed = 2026;
    app.launch_skirmish(true);
    cast_deploy(&mut app);
    let save = dir.path().join("live.rws");
    let replay = dir.path().join("live.rwr");
    let data = root.join("core/data/units/land_t1.toml");
    let original = fs::read_to_string(&data).unwrap();
    for (tick, end) in [(5, 60), (60, 74), (74, 120), (120, 181)] {
        step_to(&mut app, tick);
        let before = app.runner.capture_match_save("before").unwrap();
        let hash = app.runner.mod_sink.as_ref().unwrap().mod_state_hash();
        app.trigger_mod_hot_reload();
        assert!(app.mods.last_banner.as_ref().unwrap().ok);
        assert_eq!(app.runner.mod_sink.as_ref().unwrap().mod_state_hash(), hash);
        assert_eq!(
            app.runner.capture_match_save("after").unwrap().replay,
            before.replay
        );
        if tick == 60 || tick == 74 {
            let hp = if tick == 60 { 127 } else { 251 };
            fs::write(
                &data,
                original.replacen("max_hp = 210", &format!("max_hp = {hp}"), 1),
            )
            .unwrap();
            app.trigger_mod_hot_reload();
            assert!(app.mods.last_banner.as_ref().unwrap().ok);
            assert_eq!(
                app.runner
                    .world
                    .registry()
                    .unit_by_code_name("core:tank")
                    .unwrap()
                    .max_hp,
                hp
            );
            assert_eq!(app.runner.mod_sink.as_ref().unwrap().mod_state_hash(), hash);
        }
        app.runner.save_match_save_to_path(&save, "live").unwrap();
        app.runner.save_replay_to_path(&replay).unwrap();
        let mut reopened = ClientApp::initialize_with_paths(paths.clone(), false);
        reopened.launch_match_save_from_path(&save).unwrap();
        assert_eq!(
            reopened.runner.world.checksums(),
            app.runner.world.checksums()
        );
        let file = ReplayFile::load_from_path(&replay).unwrap();
        assert_eq!(
            file,
            ReplayArchive::load_from_path(&replay)
                .unwrap()
                .to_net_replay_file()
        );
        reopened.launch_replay_archive(ReplayArchive::from_net_replay_file(&file));
        assert!(
            !reopened.replay_status_is_error,
            "{}",
            reopened.replay_status
        );
        step_to(&mut reopened, tick);
        assert_eq!(
            reopened.runner.world.checksums(),
            app.runner.world.checksums()
        );
        reopened.runner.restart_replay(RenderQuality::High);
        step_to(&mut reopened, tick);
        assert_eq!(
            reopened.runner.world.checksums(),
            app.runner.world.checksums()
        );
        reopened.launch_match_save_from_path(&save).unwrap();
        step_to(&mut reopened, end);
        step_to(&mut app, end);
        assert_eq!(
            app.runner.world.checksums(),
            reopened.runner.world.checksums()
        );
    }
    let history = app.runner.capture_match_save("history").unwrap().replay;
    assert_eq!(
        history
            .registry_transitions
            .iter()
            .map(|(t, _)| t.0)
            .collect::<Vec<_>>(),
        [60, 74]
    );
    assert!(
        app.runner.world.player_credits(PlayerId(0))
            >= history.header.config.starting_credits + 3000
    );
}

#[test]
fn rejected_live_reload_keeps_last_good_assets_units_and_history() {
    use rw_sim::SimCommand;
    use rw_types::Vec2Fx;

    let dir = common::TempDataDir::new("live_rollback");
    let mut paths = ClientPaths::with_data_dir(dir.path().join("profile"));
    let root = dir.path().join("mods");
    copy_directory(&paths.mods_dir.join("core"), &root.join("core"));
    paths.mods_dir = root.clone();
    manifest(&root, "atlas", "");
    add_custom_unit(&root);
    let folder = root.join("atlas");
    fs::create_dir_all(folder.join("maps")).unwrap();
    fs::copy(
        paths.maps_dir.join("dual_ridge.tmx"),
        folder.join("maps/custom.tmx"),
    )
    .unwrap();
    let unit_path = folder.join("data/units/custom.toml");
    let original = fs::read_to_string(&unit_path).unwrap();
    let mut app = ClientApp::initialize_with_paths(paths, false);
    app.launch_skirmish(true);
    let registry = app.mods.active_registry();
    let id = registry.unit_by_code_name("atlas:scout_custom").unwrap().id;
    app.runner.enqueue_command(SimCommand::SandboxSpawnUnit {
        team: TeamId(0),
        owner: None,
        unit_type: id,
        pos: Vec2Fx::from_ints(37, 39),
        count: 1,
    });
    step_to(&mut app, 7);
    let before = app.runner.capture_match_save("before").unwrap();
    let reject = |app: &mut ClientApp| {
        app.trigger_mod_hot_reload();
        assert!(!app.mods.last_banner.as_ref().unwrap().ok);
        assert_eq!(app.mods.active_registry(), registry);
        assert_eq!(app.runner.world.registry(), registry.as_ref());
        assert_eq!(app.runner.world.checksums(), before.expected_checksum);
        assert_eq!(
            app.runner.capture_match_save("after").unwrap().replay,
            before.replay
        );
        assert!(app.maps.is_mod_map("atlas:custom"));
        assert!(
            app.runner
                .world
                .units()
                .dense_slice()
                .iter()
                .any(|u| u.unit_type == id && u.hp == 200)
        );
    };
    let moved = dir.path().join("moved");
    for path in [&root, &folder] {
        fs::rename(path, &moved).unwrap();
        reject(&mut app);
        fs::rename(&moved, path).unwrap();
    }
    for text in [
        "invalid = [".to_owned(),
        original.replace("scout_custom", "other_name"),
    ] {
        fs::write(&unit_path, text).unwrap();
        reject(&mut app);
    }
    fs::write(&unit_path, original.replace("max_hp = 200", "max_hp = 170")).unwrap();
    let script = root.join("core/scripts/game_modes.luau");
    let source = fs::read_to_string(&script).unwrap();
    fs::write(&script, format!("{source}\nrw.state.example = 1\n")).unwrap();
    reject(&mut app);
    fs::write(&script, source).unwrap();
    app.trigger_mod_hot_reload();
    assert!(app.mods.last_banner.as_ref().unwrap().ok);
    assert!(
        app.runner
            .world
            .units()
            .dense_slice()
            .iter()
            .any(|u| u.unit_type == id && u.hp == 170)
    );
    step_to(&mut app, 121);
    let path = dir.path().join("recovered.rws");
    app.runner
        .save_match_save_to_path(&path, "recovered")
        .unwrap();
    let expected = app.runner.world.checksums();
    app.launch_match_save_from_path(&path).unwrap();
    assert_eq!(app.runner.world.checksums(), expected);
}
