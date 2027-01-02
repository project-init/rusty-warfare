//! Desktop contracts spanning live play, saved games and command dispatch.

use super::common;

use rw_client::input::{ControlsPreset, KeyAction, KeyChord, KeyCode, KeybindConfig};
use rw_client::{ClientScreen, SlotKind};
use rw_render::RenderQuality;
use rw_sim::SimCommand;
use rw_types::{PlayerCommand, PlayerId, TeamId};

#[test]
fn rebind_rejects_reserved_chords_and_layout_changes_keep_one_owner() {
    let mut keys = KeybindConfig::rusted_warfare_defaults();
    let action = KeyAction::ToggleProfilerOverlay;
    let original = keys.pair(action);
    keys.space_toggles_pause = true;
    for chord in [
        KeyChord::plain(KeyCode::Space),
        KeyChord::ctrl(KeyCode::F5),
        KeyChord::shift(KeyCode::F8),
    ] {
        assert!(keys.reserved_reason(action, chord).is_some());
        keys.rebind_slot_checked(action, false, chord);
        assert_eq!(keys.pair(action), original);
    }
    keys.rebind_slot_checked(action, false, KeyChord::shift(KeyCode::Plus));
    assert_eq!(keys.overlapping_bindings(), Vec::new());
    keys.rebind_slot_checked(action, false, KeyChord::plain(KeyCode::Z));
    keys.reset_action(KeyAction::CommandSlot1);
    assert_eq!(keys.overlapping_bindings(), Vec::new());
    keys.rebind_slot_checked(action, true, KeyChord::plain(KeyCode::W));
    keys.apply_camera_preset(ControlsPreset::WasdCamera);
    assert_eq!(keys.overlapping_bindings(), Vec::new());
    assert_eq!(
        keys.active_primary(KeyAction::CameraPanUp),
        Some(KeyChord::plain(KeyCode::W))
    );
}

#[test]
fn one_press_generates_one_edge_until_release() {
    let ctx = egui::Context::default();
    let mut count = 0;
    for pressed in [true, true, true, false, true] {
        let frame = egui::RawInput {
            events: vec![egui::Event::Key {
                key: egui::Key::Z,
                physical_key: Some(egui::Key::Z),
                pressed,
                repeat: false,
                modifiers: egui::Modifiers::NONE,
            }],
            ..Default::default()
        };
        let mut out = ctx.run_ui(frame, |ui| {
            if ui.input(|input| KeyChord::plain(KeyCode::Z).pressed_in_egui(input)) {
                count += 1;
            }
        });
        out.textures_delta.clear();
    }
    assert_eq!(count, 2);
}

#[test]
fn empty_rosters_do_not_authorize_a_tank_order() {
    let (mut app, _dir) = common::isolated_client_app("empty_recipes");
    app.launch_skirmish(false);
    let runner = &mut app.runner;
    runner.step_single_tick(RenderQuality::High);
    let factory = runner
        .world
        .registry()
        .unit_by_code_name("command_center")
        .unwrap()
        .id;
    let tank = runner
        .world
        .registry()
        .unit_by_code_name("tank")
        .unwrap()
        .id;
    let id = runner
        .world
        .units()
        .dense_slice()
        .iter()
        .find(|u| u.unit_type == factory && u.owner == PlayerId(0))
        .unwrap()
        .id;
    runner.input.selected.insert(id);
    let mut profile = runner.world.unit_profile(factory).clone();
    profile.can_produce.clear();
    runner.world.set_unit_profile(factory, profile);
    assert_eq!(
        runner
            .input
            .queue_factory_production(&runner.world, tank, false, false),
        Vec::new()
    );
}

#[test]
fn closed_seats_and_sandbox_callsigns_are_distinct() {
    let (mut app, dir) = common::isolated_client_app("setup_identity");
    app.screen = ClientScreen::SkirmishSetup;
    app.skirmish.resize_slots(2);
    for slot in &mut app.skirmish.slots {
        slot.kind = SlotKind::Empty;
    }
    for sandbox in [false, true] {
        app.launch_skirmish(sandbox);
        assert_eq!(app.screen, ClientScreen::SkirmishSetup);
        assert!(app.launch_error.is_some());
    }
    app.skirmish.slots[0].kind = SlotKind::Human;
    app.skirmish.slots[0].name = "Sandbox T0".into();
    app.skirmish.slots[1].kind = SlotKind::Ai;
    app.skirmish.slots[1].name = "Sandbox T8".into();
    app.launch_skirmish(true);
    assert!(app.launch_error.is_none());
    let save = dir.path().join("seats.rws");
    app.runner.save_match_save_to_path(&save, "seats").unwrap();
    for stage in 0..3 {
        match stage {
            1 => {
                app.launch_match_save_from_path(&save).unwrap();
            }
            2 => app.launch_rematch_from_active_runner(),
            _ => {}
        }
        app.runner.step_single_tick(RenderQuality::High);
        let owners: std::collections::BTreeSet<_> = app
            .runner
            .world
            .units()
            .dense_slice()
            .iter()
            .filter(|u| u.is_structure)
            .map(|u| u.owner)
            .collect();
        assert_eq!(owners, [PlayerId(0), PlayerId(1)].into());
    }
}

#[test]
fn queue_payments_and_refunds_leave_the_same_score_and_restore_the_full_chart() {
    let (mut app, dir) = common::isolated_client_app("score_history");
    app.skirmish.selected_map_idx = app
        .maps
        .entries
        .iter()
        .position(|m| m.id == "depth_charges")
        .unwrap();
    app.skirmish.resize_slots(2);
    app.skirmish.seed = 34815;
    app.skirmish.starting_credits = 4000;
    app.skirmish.income_multiplier_pct = 100;
    for (order, cancel) in [
        (0, false),
        (8, false),
        (9, false),
        (10, false),
        (39, false),
        (8, true),
    ] {
        app.launch_skirmish(false);
        let r = &mut app.runner;
        let builder = r.world.registry().unit_by_code_name("builder").unwrap().id;
        let hq = r
            .world
            .registry()
            .unit_by_code_name("command_center")
            .unwrap()
            .id;
        for tick in 0..40 {
            if order != 0 && (order == tick || (cancel && tick == order + 1)) {
                let factory = r
                    .world
                    .units()
                    .dense_slice()
                    .iter()
                    .find(|u| u.owner == PlayerId(0) && u.unit_type == hq)
                    .unwrap()
                    .id;
                let command = if tick == order {
                    PlayerCommand::QueueProduction {
                        factory,
                        unit_type: builder,
                        count: 1,
                    }
                } else {
                    PlayerCommand::CancelProduction {
                        factory,
                        slot_index: 0,
                    }
                };
                r.enqueue_command(SimCommand::Player {
                    player: PlayerId(0),
                    command,
                });
            }
            r.step_single_tick(RenderQuality::High);
        }
        assert_eq!(r.team_stats[&TeamId(0)].total_credits_earned, 4018);
    }
    for _ in 40..640 {
        app.runner.step_single_tick(RenderQuality::High);
    }
    let path = dir.path().join("stats.rws");
    app.runner.save_match_save_to_path(&path, "stats").unwrap();
    let stats = app.runner.team_stats.clone();
    let teams = app.runner.timeline_samples.clone();
    let players = app.runner.player_timeline_samples.clone();
    assert_eq!(
        teams.iter().map(|sample| sample.tick).collect::<Vec<_>>(),
        [0, 300, 600]
    );
    app.launch_match_save_from_path(&path).unwrap();
    assert_eq!(app.runner.team_stats, stats);
    assert_eq!(app.runner.timeline_samples, teams);
    assert_eq!(app.runner.player_timeline_samples, players);
}

#[test]
fn a_failed_opening_preserves_the_previous_runner_and_returns_to_setup() {
    let (mut app, _dir) = common::isolated_client_app("failed_opening");
    let original = app.runner.world.checksums();
    app.maps.entries[app.skirmish.selected_map_idx]
        .map
        .extra_starting_units
        .push(("absent:unit".into(), 1));
    app.launch_skirmish(false);
    assert_eq!(app.screen, ClientScreen::SkirmishSetup);
    assert!(
        app.launch_error
            .as_deref()
            .is_some_and(|error| error.contains("absent:unit"))
    );
    assert_eq!(app.runner.world.checksums(), original);
}

#[test]
fn shared_production_reserves_the_owners_funds_once_per_batch() {
    let (mut app, _dir) = common::isolated_client_app("owner_budget");
    app.skirmish.resize_slots(2);
    app.skirmish.shared_control = true;
    for seat in &mut app.skirmish.slots {
        seat.kind = SlotKind::Human;
        seat.team = 0;
    }
    app.launch_skirmish(false);
    let r = &mut app.runner;
    r.step_single_tick(RenderQuality::High);
    let hq = r
        .world
        .registry()
        .unit_by_code_name("command_center")
        .unwrap()
        .id;
    let builder = r.world.registry().unit_by_code_name("builder").unwrap().id;
    let ally = PlayerId(1);
    let factory = r
        .world
        .units()
        .dense_slice()
        .iter()
        .find(|u| u.owner == ally && u.unit_type == hq)
        .unwrap()
        .id;
    r.input.selected.insert(factory);
    r.world.set_player_credits(ally, 0);
    assert_eq!(
        r.input
            .queue_factory_production(&r.world, builder, false, false),
        Vec::new()
    );
    r.world.set_player_credits(ally, 500);
    r.world.set_player_credits(PlayerId(0), 0);
    let commands = r
        .input
        .queue_factory_production(&r.world, builder, true, false);
    assert!(matches!(
        commands.as_slice(),
        [SimCommand::Player {
            command: PlayerCommand::QueueProduction { count: 1, .. },
            ..
        }]
    ));
}

#[test]
fn editor_orders_original_and_replacement_cards_before_deduplication() {
    use rw_client::{hud::sandbox_spawn_palette, input::SandboxCategoryTab};
    let (mut app, _dir) = common::isolated_client_app("editor_prices");
    app.launch_skirmish(true);
    let world = &mut app.runner.world;
    for (name, price, expected) in [
        ("laser_tank", 100, 1),
        ("fabricator_t1", 100, 56),
        ("tank", 1337, 3),
        ("artillery_mech", 350, 4),
    ] {
        let id = world.registry().unit_by_code_name(name).unwrap().id;
        let original = world.unit_profile(id).clone();
        let mut changed = original.clone();
        changed.declared_price = Some(price);
        world.set_unit_profile(id, changed);
        let cards = sandbox_spawn_palette(world, SandboxCategoryTab::All, "");
        assert_eq!(cards.iter().filter(|unit| unit.id == id).count(), 1);
        assert_eq!(cards[expected - 1].id, id, "{name}");
        world.set_unit_profile(id, original);
    }
}
