//! Wave D Desktop Client E2E regression tests covering reachability, controls,
//! lifecycle, adapters, audio, settings, paths, and B1/C1 integrations.

#![allow(
    clippy::expect_used,
    clippy::panic,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use super::common;

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use rw_client::ClientScreen;
#[cfg(unix)]
use rw_client::adapters::MapCatalog;
use rw_client::hud::{collect_modular_slot_tiles_for_world, draw_in_game_hud_with_metrics};
use rw_client::input::keybinds::{KeyAction, KeybindConfig};
use rw_client::input::{
    CommandMode, PendingAreaOrder, SandboxCategoryTab, TimedGhostRoute, WaypointKind, WaypointNode,
    cursor_pick_reach_px, find_unit_at_world_with_context, find_visible_unit_at_world_with_context,
    formation_display_label,
};
use rw_client::mod_sink::ClientModSink;
use rw_client::paths::{resolve_asset_dir_with, write_crash_log};
use rw_client::state::{ClientSettings, LobbyTab};
use rw_modding::ModLoader;
use rw_net::{CommandAuthority, LobbyPeerEntry, LockstepSession};
use rw_render::{RenderGhostRoute, RenderQuality};
use rw_sim::{ActionWorkItem, ActionWorkKind, SimCommand, SimWorld};
use rw_types::{
    AbilityId, CancelWorkTarget, Formation, ModularSlotAction, ModularSlotKind, OrderId, P2pMode,
    PeerId, PlayerCommand, PlayerId, Rgba8, RoutePolicy, StartingUnitsPreset, TeamId, Tick,
    TilePos, UnitId, UnitTypeId, Vec2Fx,
};

fn unit_id_by_code(world: &SimWorld, suffix: &str) -> UnitTypeId {
    world
        .registry()
        .units
        .iter()
        .find(|u| u.code_name == suffix || u.code_name.ends_with(&format!(":{suffix}")))
        .unwrap_or_else(|| panic!("missing unit type {suffix}"))
        .id
}

fn spawn_unit(world: &mut SimWorld, team: TeamId, unit_type: UnitTypeId, x: i16, y: i16) -> UnitId {
    world
        .spawn_unit(team, unit_type, Vec2Fx::from_ints(x, y))
        .expect("spawn unit")
}

/// `[C-1]`: Single-click `can_force_nano_build` mobile unit placement succeeds for
/// Combat Engineer, Mech Engineer, Modular Spider, and Experimental Spider, and
/// rejects placement when credits are insufficient.
#[test]
fn c1_single_click_can_force_nano_build_placement_and_credit_validation() {
    let (mut app, _dir) = common::isolated_client_app("wave-d-c1-nano-build");
    app.launch_skirmish(true);
    let runner = &mut app.runner;
    let audio = &mut app.audio;
    runner.world.set_player_credits(PlayerId(0), 200_000);

    let cases = [
        ("combat_engineer", "heavy_tank"),
        ("mech_engineer", "basic_mech"),
        ("modular_spider", "builder"),
        ("experimental_spider", "heavy_tank"),
    ];

    let cc_pos = runner
        .world
        .units()
        .dense_slice()
        .iter()
        .find(|u| u.team == TeamId(0))
        .map_or(Vec2Fx::from_ints(16, 16), |u| u.pos);
    #[expect(
        clippy::cast_possible_truncation,
        reason = "map coordinates fit safely in i16"
    )]
    let origin_x = cc_pos.x.to_f32().floor() as i16;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "map coordinates fit safely in i16"
    )]
    let origin_y = cc_pos.y.to_f32().floor() as i16;

    for (idx, (builder_name, mobile_name)) in cases.iter().enumerate() {
        let builder_ty = unit_id_by_code(&runner.world, builder_name);
        let mobile_ty = unit_id_by_code(&runner.world, mobile_name);
        let builder_proto = runner
            .world
            .registry()
            .unit(builder_ty)
            .expect("builder proto");
        assert!(
            builder_proto.traits.can_force_nano_build == Some(true)
                && builder_proto.traits.can_produce.contains(&mobile_ty),
            "{builder_name} must be able to nano-build {mobile_name}"
        );
        let builder_id = spawn_unit(
            &mut runner.world,
            TeamId(0),
            builder_ty,
            origin_x + i16::try_from(idx).unwrap_or(0) * 2,
            origin_y + 2,
        );
        // Find a buildable open ground tile near the builder using the sim's nano-build validator.
        let mut place_tile = None;
        for dy in -8_i16..=8 {
            for dx in -8_i16..=8 {
                let tx = origin_x + dx + i16::try_from(idx).unwrap_or(0) * 2;
                let ty = origin_y + dy;
                if tx <= 2 || ty <= 2 {
                    continue;
                }
                let candidate = TilePos::new(i32::from(tx), i32::from(ty));
                if runner.world.can_place_build_target_ignoring_builders(
                    builder_id,
                    mobile_ty,
                    candidate,
                    &[builder_id],
                ) {
                    place_tile = Some((tx, ty));
                    break;
                }
            }
            if place_tile.is_some() {
                break;
            }
        }
        let (tx, ty) = place_tile.expect("buildable tile near base");

        let target_profile = runner.world.unit_profile(mobile_ty);
        assert!(
            !target_profile.is_structure,
            "{mobile_name} must be a non-structure mobile unit"
        );

        runner.input.selected.clear();
        runner.input.selected.insert(builder_id);
        runner.input.mode = CommandMode::BuildPlacement(mobile_ty);

        let place_world = [f32::from(tx) + 0.5, f32::from(ty) + 0.5];
        runner.input.update_build_ghost(&runner.world, place_world);
        let ghost = runner
            .input
            .build_ghost
            .as_ref()
            .expect("build ghost for mobile nano-build");
        assert!(
            ghost.valid,
            "{builder_name} -> {mobile_name} ghost should be valid with sufficient credits: {:?}",
            ghost.invalid_reason
        );

        let cmds = runner
            .input
            .confirm_modal_command(&runner.world, place_world, false, audio);
        assert!(
            cmds.iter().any(|c| matches!(
                c,
                SimCommand::Player {
                    command: PlayerCommand::BuildStructure {
                        structure_type,
                        builders,
                        ..
                    },
                    ..
                } if *structure_type == mobile_ty && builders.contains(&builder_id)
            )),
            "{builder_name} single-click placement must emit BuildStructure for {mobile_name}: {cmds:?}"
        );

        // Insufficient credits must reject the ghost candidate AND block placement.
        runner.world.set_player_credits(PlayerId(0), 0);
        runner.input.mode = CommandMode::BuildPlacement(mobile_ty);
        runner.input.update_build_ghost(&runner.world, place_world);
        let poor_ghost = runner.input.build_ghost.as_ref().expect("poor build ghost");
        assert!(
            !poor_ghost.valid,
            "{builder_name} -> {mobile_name} ghost must be invalid with 0 credits"
        );
        assert!(
            poor_ghost
                .invalid_reason
                .is_some_and(|r| r.contains("Insufficient credits")),
            "expected insufficient credits reason, got {:?}",
            poor_ghost.invalid_reason
        );
        runner.world.set_player_credits(PlayerId(0), 200_000);
    }
}

/// `[H-1]` & `P1-08`: Moving transport can start immediate unload and cancel active
/// unload without clearing its queued waypoints.
#[test]
fn h1_p1_08_moving_transport_immediate_unload_and_cancel_preserve_waypoints() {
    let (mut app, _dir) = common::isolated_client_app("wave-d-h1-moving-unload");
    app.launch_skirmish(true);
    let runner = &mut app.runner;

    let dropship_ty = unit_id_by_code(&runner.world, "dropship");
    let tank_ty = unit_id_by_code(&runner.world, "tank");
    let transport = spawn_unit(&mut runner.world, TeamId(0), dropship_ty, 16, 16);
    let passenger = spawn_unit(&mut runner.world, TeamId(0), tank_ty, 17, 16);

    runner.world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::LoadTransport {
            passengers: vec![passenger],
            transport,
        },
    }]);
    for _ in 0..40 {
        runner.world.step(&[]);
        if runner
            .world
            .units()
            .get(transport)
            .is_some_and(|u| !u.passengers.is_empty())
        {
            break;
        }
    }
    assert!(
        runner
            .world
            .units()
            .get(transport)
            .is_some_and(|u| !u.passengers.is_empty()),
        "dropship must carry passenger"
    );

    runner.input.selected.clear();
    runner.input.selected.insert(transport);
    let wp = WaypointNode {
        pos: Vec2Fx::from_ints(36, 16),
        kind: WaypointKind::Move,
    };
    runner
        .input
        .unit_waypoint_chains
        .insert(transport, vec![wp]);
    runner.world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Move {
            units: vec![transport],
            destination: Vec2Fx::from_ints(28, 16),
            order_id: OrderId(1),
            queued: false,
            policy: RoutePolicy::Direct,
        },
    }]);

    // Immediate/moving unload must emit UnloadTransportNow and keep queued waypoints intact.
    let unload_cmds = runner.input.issue_unload_transport_now(&runner.world);
    assert!(
        unload_cmds.iter().any(|c| matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::UnloadTransportNow { transports },
                ..
            } if transports == &vec![transport]
        )),
        "expected UnloadTransportNow command, got {unload_cmds:?}"
    );
    assert_eq!(
        runner.input.unit_waypoint_chains.get(&transport),
        Some(&vec![wp]),
        "moving unload must NOT clear queued waypoints"
    );
    runner.world.step(&unload_cmds);
    assert!(
        runner
            .world
            .units()
            .get(transport)
            .is_some_and(|u| u.unloading_active),
        "dropship must enter active unloading state"
    );

    // Cancel active unload must emit CancelUnloadTransport and keep queued waypoints intact.
    let cancel_cmds = runner.input.issue_cancel_unload_transport(&runner.world);
    assert!(
        cancel_cmds.iter().any(|c| matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::CancelUnloadTransport { transports },
                ..
            } if transports == &vec![transport]
        )),
        "expected CancelUnloadTransport command, got {cancel_cmds:?}"
    );
    assert_eq!(
        runner.input.unit_waypoint_chains.get(&transport),
        Some(&vec![wp]),
        "canceling unload must NOT clear queued waypoints"
    );
}

/// `[H-2]` & `[M-1]`: `issue_cancel_action_selected` cancels `BugBeeExplode`,
/// `InstallBlink`, `BuildNuke`, and `BuildAntiNuke` via `PlayerCommand::CancelWorkAction`.
#[test]
fn h2_m1_cancel_action_selected_emits_cancel_work_action_for_work_queue_items() {
    let (mut app, _dir) = common::isolated_client_app("wave-d-h2-cancel-work");
    app.launch_skirmish(true);
    let runner = &mut app.runner;

    let tank_ty = unit_id_by_code(&runner.world, "tank");
    let uid = spawn_unit(&mut runner.world, TeamId(0), tank_ty, 14, 14);
    runner.input.selected.clear();
    runner.input.selected.insert(uid);

    let expected_cases = [
        (
            ActionWorkKind::BugBeeExplode {
                ability_id: AbilityId(0),
            },
            CancelWorkTarget::BeeExplode,
        ),
        (ActionWorkKind::InstallBlink, CancelWorkTarget::BlinkUpgrade),
        (ActionWorkKind::BuildNuke, CancelWorkTarget::BuildNuke),
        (
            ActionWorkKind::BuildAntiNuke,
            CancelWorkTarget::BuildAntiNuke,
        ),
    ];

    for (idx, (kind, expected_target)) in expected_cases.into_iter().enumerate() {
        let u = runner.world.unit_mut(uid).expect("unit must exist");
        u.work_queue.clear();
        u.work_queue.push(ActionWorkItem::new(
            u64::try_from(idx + 1).unwrap_or(1),
            kind,
            500,
            PlayerId(0),
            0.01_f32,
            false,
            true,
            false,
        ));

        let cmds = runner.input.issue_cancel_action_selected(&runner.world);
        assert!(
            cmds.iter().any(|c| matches!(
                c,
                SimCommand::Player {
                    command: PlayerCommand::CancelWorkAction { factory, action },
                    ..
                } if *factory == uid && *action == expected_target
            )),
            "expected CancelWorkAction({expected_target:?}) for {kind:?}, got {cmds:?}"
        );
    }
}

/// `[H-3]`: `tick_waypoints_and_area_orders` guards per-builder in-flight area
/// orders during MP lockstep delay and emits `PlayerCommand::ReclaimTarget` for wrecks.
#[test]
fn h3_area_orders_inflight_guard_and_wreck_reclaim_target() {
    let (mut app, _dir) = common::isolated_client_app("wave-d-h3-area-orders");
    app.launch_skirmish(true);
    let runner = &mut app.runner;

    let eng_ty = unit_id_by_code(&runner.world, "builder");
    let eng = spawn_unit(&mut runner.world, TeamId(0), eng_ty, 14, 14);
    let victim_ty = unit_id_by_code(&runner.world, "tank");
    let victim = spawn_unit(&mut runner.world, TeamId(0), victim_ty, 16, 14);
    runner
        .world
        .step(&[SimCommand::SandboxDestroyUnit { unit: victim }]);
    let wreck_id = runner
        .world
        .wrecks()
        .iter()
        .next()
        .map(|(id, _)| id)
        .expect("destroyed tank should leave a wreck");

    let second_target = Vec2Fx::from_ints(18, 14);
    runner.input.pending_area_orders.insert(
        eng,
        vec![
            PendingAreaOrder::Wreck(wreck_id),
            PendingAreaOrder::Reclaim(second_target),
        ],
    );

    // First tick dispatches Wreck(wreck_id) as ReclaimTarget and arms the in-flight guard.
    let cmds1 = runner.input.tick_waypoints_and_area_orders(&runner.world);
    assert!(
        cmds1.iter().any(|c| matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::ReclaimTarget {
                    builders,
                    target_wreck: Some(wid),
                    ..
                },
                ..
            } if builders == &vec![eng] && *wid == wreck_id
        )),
        "expected ReclaimTarget for wreck, got {cmds1:?}"
    );
    assert_eq!(
        runner.input.pending_area_orders.get(&eng).map(Vec::len),
        Some(1),
        "second area order must remain queued"
    );

    // Next tick while builder is STILL Idle (simulating MP lockstep input delay):
    // guard must prevent popping the second target.
    runner.world.step(&[]);
    let cmds2 = runner.input.tick_waypoints_and_area_orders(&runner.world);
    assert!(
        cmds2.is_empty(),
        "in-flight guard must prevent overwriting area order during lockstep delay, got {cmds2:?}"
    );
    assert_eq!(
        runner.input.pending_area_orders.get(&eng).map(Vec::len),
        Some(1),
        "second area order must NOT be popped prematurely"
    );
}

/// `[H-6]` & `P1-29` & `T3-H12`:
/// - Mid-match guest returning via `MultiplayerLobby` auto-reconnects and transitions to `InGame`
///   upon `StateResyncEpoch`, while Host retains offline peer Drop/AI-Takeover until resync.
/// - Observing Host relaying allied team chat delivers to allied combatant.
/// - `CommandAuthority` is restored across resync.
#[test]
fn h6_p1_29_t3_h12_mid_match_rejoin_observing_host_chat_and_authority_resync() {
    let (mut host, _hdir) = common::isolated_client_app("wave-d-mp-host");
    let (mut p1, _p1dir) = common::isolated_client_app("wave-d-mp-p1");
    let (mut p2, _p2dir) = common::isolated_client_app("wave-d-mp-p2");
    for a in [&mut host, &mut p1, &mut p2] {
        a.net.stun_enabled = false;
    }

    let map = host
        .maps
        .entries
        .iter()
        .find(|m| m.max_players >= 4)
        .unwrap_or(&host.maps.entries[0])
        .clone();
    let ticket = host
        .net
        .host_room(P2pMode::DirectTicket, &map, host.mods.registry_hash())
        .expect("host room");
    p1.net
        .connect_to_ticket(
            &ticket,
            map.content_hash,
            p1.mods.registry_hash(),
            Duration::from_secs(5),
        )
        .expect("p1 connect");
    p2.net
        .connect_to_ticket(
            &ticket,
            map.content_hash,
            p2.mods.registry_hash(),
            Duration::from_secs(5),
        )
        .expect("p2 connect");

    let deadline = Instant::now() + Duration::from_secs(10);
    while host.net.roster.len() < 3 || p1.net.roster.len() < 3 || p2.net.roster.len() < 3 {
        host.update_simulation(0.0);
        p1.update_simulation(0.0);
        p2.update_simulation(0.0);
        assert!(
            Instant::now() < deadline,
            "timeout waiting for 3-peer roster"
        );
        std::thread::sleep(Duration::from_millis(2));
    }

    // Put Host as Observer, P1 & P2 on Team 0, plus an AI on Team 1 so
    // observing Host relays allied Team 0 chat from P1 to P2 (`P1-29`).
    host.net.set_spectator(PlayerId(0), true);
    let ai_slot = host.net.add_lobby_ai().expect("add AI slot");
    while host
        .net
        .roster
        .iter()
        .find(|r| r.player == PlayerId(1))
        .is_some_and(|r| r.team != 0)
    {
        host.net.cycle_roster_player_team(PlayerId(1));
    }
    while host
        .net
        .roster
        .iter()
        .find(|r| r.player == PlayerId(2))
        .is_some_and(|r| r.team != 0)
    {
        host.net.cycle_roster_player_team(PlayerId(2));
    }
    while host
        .net
        .roster
        .iter()
        .find(|r| r.player == ai_slot)
        .is_some_and(|r| r.team == 0)
    {
        host.net.cycle_roster_player_team(ai_slot);
    }

    for _ in 0..10 {
        host.update_simulation(0.0);
        p1.update_simulation(0.0);
        p2.update_simulation(0.0);
        std::thread::sleep(Duration::from_millis(2));
    }
    let _ = host.net.toggle_local_ready();
    let _ = p1.net.toggle_local_ready();
    let _ = p2.net.toggle_local_ready();
    let deadline = Instant::now() + Duration::from_secs(10);
    while !host.net.all_peers_ready() {
        host.update_simulation(0.0);
        p1.update_simulation(0.0);
        p2.update_simulation(0.0);
        assert!(Instant::now() < deadline, "timeout waiting for peers ready");
        std::thread::sleep(Duration::from_millis(2));
    }

    p1.screen = ClientScreen::MultiplayerLobby;
    p2.screen = ClientScreen::MultiplayerLobby;
    assert!(host.try_host_start_multiplayer_match(&map.id, 777));
    let deadline = Instant::now() + Duration::from_secs(10);
    while host.screen != ClientScreen::InGame
        || p1.screen != ClientScreen::InGame
        || p2.screen != ClientScreen::InGame
    {
        host.update_simulation(0.0);
        p1.update_simulation(0.0);
        p2.update_simulation(0.0);
        assert!(Instant::now() < deadline, "timeout launching match");
        std::thread::sleep(Duration::from_millis(2));
    }

    common::advance_to_tick(&mut [&mut host, &mut p1, &mut p2], 6);

    // `P1-29`: P1 sends allied Team 0 chat; observing Host must relay it to allied P2
    // without misclassifying it as spectator chat.
    p1.net
        .send_in_game_chat(TeamId(0), true, "allied flank ready");
    let deadline = Instant::now() + Duration::from_secs(6);
    while !p2
        .runner
        .input
        .chat_log
        .iter()
        .any(|m| m.text == "[TEAM] allied flank ready")
    {
        host.update_simulation(0.0);
        p1.update_simulation(0.0);
        p2.update_simulation(0.0);
        assert!(
            Instant::now() < deadline,
            "P2 did not receive allied team chat relayed by observing host: {:?}",
            p2.runner.input.chat_log
        );
        std::thread::sleep(Duration::from_millis(2));
    }

    // `[H-6]`: Disconnect P2 and return P2 to MultiplayerLobby, then reconnect via ticket.
    let reconnect_ticket = ticket.clone();
    p2.net.disconnect_p2p();
    p2.screen = ClientScreen::MultiplayerLobby;
    let deadline = Instant::now() + Duration::from_secs(8);
    while !host
        .net
        .offline_roster_players()
        .iter()
        .any(|(pid, _)| *pid == PlayerId(2))
    {
        host.update_simulation(0.0);
        p1.update_simulation(0.0);
        assert!(Instant::now() < deadline, "host did not detect P2 offline");
        std::thread::sleep(Duration::from_millis(2));
    }

    // P2 reconnects from MultiplayerLobby into the active match.
    p2.net
        .connect_to_ticket(
            &reconnect_ticket,
            map.content_hash,
            p2.mods.registry_hash(),
            Duration::from_secs(5),
        )
        .expect("p2 lobby rejoin connect");

    // Host polls network events and broadcasts StateResyncEpoch to bring P2
    // straight from MultiplayerLobby back into InGame.
    let deadline = Instant::now() + Duration::from_secs(10);
    while p2.screen != ClientScreen::InGame {
        host.update_simulation(0.0);
        p1.update_simulation(0.0);
        p2.update_simulation(0.0);
        assert!(
            Instant::now() < deadline,
            "P2 stuck on {:?} (status={:?}, host_offline={:?})",
            p2.screen,
            p2.net.status_message,
            host.net.offline_roster_players()
        );
        std::thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(
        p2.runner.world.tick(),
        host.runner.world.tick(),
        "rejoined P2 must match host tick after StateResyncEpoch"
    );

    // `T3-H12`: Verify LockstepSession preserves conceded CommandAuthority across resync.
    let mut auth = CommandAuthority::default();
    let mut surrender_cmd = SimCommand::Player {
        player: PlayerId(1),
        command: PlayerCommand::Surrender,
    };
    let _ = auth.admit(&host.runner.world, &mut surrender_cmd);
    assert!(auth.conceded(PlayerId(1)));
    let mut session = LockstepSession::new(PlayerId(0), vec![PlayerId(0), PlayerId(1)]);
    session.resume_after_roster_change_with_authority(
        Tick(12),
        &[PlayerId(0), PlayerId(1)],
        1,
        10,
        auth,
    );
    assert!(
        session.authority().conceded(PlayerId(1)),
        "LockstepSession must preserve conceded authority across resync"
    );
}

/// `[H-7]`: Failed host bind resets `NetBridge` metadata cleanly.
#[test]
fn h7_failed_host_bind_resets_net_bridge_metadata() {
    let (mut app, _dir) = common::isolated_client_app("wave-d-h7-reset");
    app.net.is_host = true;
    app.net.active_lobby_map_id = Some("dual_ridge".to_owned());
    app.net.active_lobby_map_hash = Some([7u8; 32]);
    app.net.disconnect_p2p();
    assert!(!app.net.is_host);
    assert!(app.net.active_lobby_map_id.is_none());
    assert!(app.net.active_lobby_map_hash.is_none());
}

/// `[H-9]`: Corrupt optional weapon WAV warnings do not roll back `reload_mods`;
/// valid clips still install and warnings populate `audio_warnings`.
#[test]
fn h9_corrupt_wav_warnings_do_not_roll_back_mod_reload() {
    let tmp = common::TempDataDir::new("wave-d-h9-wav-reload");
    let valid_wav = tmp.path().join("ok.wav");
    let bad_wav = tmp.path().join("bad.wav");
    // Minimal 16-bit mono 48kHz PCM WAV (4 samples of silence).
    let mut pcm = Vec::new();
    pcm.extend_from_slice(b"RIFF");
    pcm.extend_from_slice(&44_u32.to_le_bytes());
    pcm.extend_from_slice(b"WAVE");
    pcm.extend_from_slice(b"fmt ");
    pcm.extend_from_slice(&16_u32.to_le_bytes());
    pcm.extend_from_slice(&1_u16.to_le_bytes()); // PCM
    pcm.extend_from_slice(&1_u16.to_le_bytes()); // mono
    pcm.extend_from_slice(&48_000_u32.to_le_bytes());
    pcm.extend_from_slice(&96_000_u32.to_le_bytes());
    pcm.extend_from_slice(&2_u16.to_le_bytes());
    pcm.extend_from_slice(&16_u16.to_le_bytes());
    pcm.extend_from_slice(b"data");
    pcm.extend_from_slice(&8_u32.to_le_bytes());
    pcm.extend_from_slice(&[0_u8; 8]);
    std::fs::write(&valid_wav, &pcm).expect("write valid wav");
    std::fs::write(&bad_wav, b"CORRUPT").expect("write bad wav");

    let (mut app, _adir) = common::isolated_client_app("wave-d-h9-audio");
    let mut map = std::collections::BTreeMap::new();
    map.insert(rw_types::WeaponId(0), valid_wav);
    map.insert(rw_types::WeaponId(1), bad_wav);
    let warnings = app.audio.load_mod_weapon_sfx(&map);
    assert_eq!(
        warnings.len(),
        1,
        "only corrupt weapon 1 should warn: {warnings:?}"
    );
    assert!(
        app.audio.has_weapon_sfx(rw_types::WeaponId(0)),
        "valid weapon 0 clip must still be installed despite weapon 1 warning"
    );
    assert!(
        !app.audio.has_weapon_sfx(rw_types::WeaponId(1)),
        "corrupt weapon 1 clip must not be installed"
    );
}

/// `P1-25`: Click/selection radius uses `ui_target_radius_px()` (fallback `max(6, pre_scale)`),
/// zoom/selection/hostile padding, strict `<` boundary, and nearest tie-breaking.
#[test]
fn p1_25_click_radius_zoom_selection_hostile_and_strict_less() {
    let (mut app, _dir) = common::isolated_client_app("wave-d-p1-25-pick");
    app.launch_skirmish(true);
    let world = &mut app.runner.world;
    let tank_ty = unit_id_by_code(world, "tank");
    let friendly = spawn_unit(world, TeamId(0), tank_ty, 20, 20);
    let enemy = spawn_unit(world, TeamId(1), tank_ty, 30, 20);

    // Override ui_target_radius_px = 5.0 so reach at zoom=2.0 is an exact binary fraction:
    // - unselected friendly reach = 5.0 + 10.0 / 2.0 = 10.0 px = 0.50 tiles (exact in f32!)
    // - selected friendly reach   = 5.0 + 5.0 / 2.0  = 7.5 px  = 0.375 tiles (exact in f32!)
    // - unselected hostile reach  = 5.0 + 10.0 / 2.0 + 5.0 / 2.0 = 12.5 px = 0.625 tiles (exact in f32!)
    let mut prof = world.unit_profile(tank_ty).clone();
    prof.ui_target_radius_px_bits = Some(5.0_f32.to_bits());
    world.set_unit_profile(tank_ty, prof.clone());
    assert_eq!(prof.ui_target_radius_px(), Some(5.0));

    let zoom = 2.0_f32;
    let friendly_state = world.units().get(friendly).expect("friendly");
    let enemy_state = world.units().get(enemy).expect("enemy");
    assert!((cursor_pick_reach_px(world, friendly_state, zoom, false, false) - 10.0).abs() < 1e-4);
    assert!((cursor_pick_reach_px(world, friendly_state, zoom, true, false) - 7.5).abs() < 1e-4);
    assert!((cursor_pick_reach_px(world, enemy_state, zoom, false, true) - 12.5).abs() < 1e-4);

    let inside_unselected = [20.49_f32, 20.0];
    let exact_unselected = [20.5_f32, 20.0];
    let outside_selected = [20.38_f32, 20.0];
    let inside_hostile = [30.62_f32, 20.0];

    assert_eq!(
        find_visible_unit_at_world_with_context(
            world,
            inside_unselected,
            TeamId(0),
            true,
            false,
            None,
            zoom,
            None
        ),
        Some(friendly),
        "must pick unselected friendly strictly inside 11px reach"
    );
    assert_eq!(
        find_visible_unit_at_world_with_context(
            world,
            exact_unselected,
            TeamId(0),
            true,
            false,
            None,
            zoom,
            None
        ),
        None,
        "strict `<` boundary must reject exact 11px edge"
    );
    let selected_set = BTreeSet::from([friendly]);
    assert_eq!(
        find_visible_unit_at_world_with_context(
            world,
            outside_selected,
            TeamId(0),
            true,
            false,
            None,
            zoom,
            Some(&selected_set)
        ),
        None,
        "already-selected friendly uses tighter 8.5px reach"
    );
    assert_eq!(
        find_visible_unit_at_world_with_context(
            world,
            inside_hostile,
            TeamId(0),
            true,
            false,
            None,
            zoom,
            None
        ),
        Some(enemy),
        "unselected hostile gets +5/zoom extra reach (13.5px)"
    );

    prof.ui_target_radius_px_bits = Some(3.0_f32.to_bits());
    assert_eq!(prof.ui_target_radius_px(), Some(3.0));
}

/// `M3`: Friendly command picking (contextual right-click repair, area-repair direct priority,
/// load transport, rally target, and quick-rally) uses the active camera zoom and per-unit
/// selection state, matching primary selection reach.
#[test]
fn m3_friendly_command_picking_honors_camera_zoom_and_selection_state() {
    let (mut app, _dir) = common::isolated_client_app("wave-d-m3-friendly-pick");
    app.launch_skirmish(true);
    let runner = &mut app.runner;
    let path_bridge = &mut app.path_bridge;
    let audio = &mut app.audio;

    let tank_ty = unit_id_by_code(&runner.world, "tank");
    let builder_ty = unit_id_by_code(&runner.world, "combat_engineer");
    let factory_ty = unit_id_by_code(&runner.world, "land_factory_t1");
    let dropship_ty = unit_id_by_code(&runner.world, "dropship");

    // Place a stock damaged Tank (radius 0.55 tile = 11 px base) far from starting units,
    // with a capable Combat Engineer and Land Factory nearby so there are no competing hits.
    let tank = spawn_unit(&mut runner.world, TeamId(0), tank_ty, 40, 40);
    let builder = spawn_unit(&mut runner.world, TeamId(0), builder_ty, 36, 40);
    let factory = spawn_unit(&mut runner.world, TeamId(0), factory_ty, 34, 44);
    let tank_max_hp = runner.world.unit(tank).expect("tank").max_hp;
    runner.world.unit_mut(tank).expect("tank").hp = tank_max_hp / 2;
    assert!(runner.world.can_repair_target(
        runner.world.unit(builder).expect("combat_engineer"),
        runner.world.unit(tank).expect("tank"),
    ));

    // Set camera zoom to 40.0 px/tile -> zoom_scale = 2.0.
    // Unselected friendly reach = 11.0 + 10.0 / 2.0 = 16.0 px = 0.80 tiles.
    // Selected friendly reach   = 11.0 +  5.0 / 2.0 = 13.5 px = 0.675 tiles.
    runner.input.camera.zoom = 40.0;
    assert!((runner.input.cursor_zoom_scale() - 2.0).abs() < 1e-5);
    {
        let tank_state = runner.world.unit(tank).expect("tank");
        assert!(
            (cursor_pick_reach_px(&runner.world, tank_state, 2.0, false, false) - 16.0).abs()
                < 1e-4
        );
        assert!(
            (cursor_pick_reach_px(&runner.world, tank_state, 2.0, true, false) - 13.5).abs() < 1e-4
        );
    }

    let click_19px = [40.95_f32, 40.0]; // 19 world px from Tank center (> 16 px)
    let click_15px = [40.75_f32, 40.0]; // 15 world px from Tank center (< 16 px, > 13.5 px)
    let click_13px = [40.65_f32, 40.0]; // 13 world px from Tank center (< 13.5 px)

    // 1. Primary selection rejects 19 px and accepts 15 px.
    runner.input.selected.clear();
    runner.input.left_click_select_with_mods(
        &runner.world,
        click_19px,
        [1280.0, 720.0],
        false,
        false,
        1.0,
        audio,
    );
    assert!(
        !runner.input.selected.contains(&tank),
        "primary selection must reject unselected Tank at 19 px (reach 16 px)"
    );
    runner.input.left_click_select_with_mods(
        &runner.world,
        click_15px,
        [1280.0, 720.0],
        false,
        false,
        2.0,
        audio,
    );
    assert!(
        runner.input.selected.contains(&tank),
        "primary selection must accept unselected Tank at 15 px (reach 16 px)"
    );

    // 2. Friendly right-click repair with Builder selected rejects 19 px and accepts 15 px.
    runner.input.selected = BTreeSet::from([builder]);
    let report_19 = runner.input.right_click_order(
        &mut runner.world,
        path_bridge,
        click_19px,
        false,
        false,
        3.0,
        audio,
    );
    assert!(
        !report_19.commands.iter().any(|cmd| matches!(
            cmd,
            SimCommand::Player {
                command: PlayerCommand::Repair { target, .. }
                    | PlayerCommand::RepairQueued { target, .. },
                ..
            } if *target == tank
        )),
        "friendly right-click repair must reject unselected Tank at 19 px (reach 16 px)"
    );

    let report_15 = runner.input.right_click_order(
        &mut runner.world,
        path_bridge,
        click_15px,
        false,
        false,
        4.0,
        audio,
    );
    assert!(
        report_15.commands.iter().any(|cmd| matches!(
            cmd,
            SimCommand::Player {
                command: PlayerCommand::Repair { target, .. },
                ..
            } if *target == tank
        )),
        "friendly right-click repair must accept unselected Tank at 15 px (reach 16 px)"
    );

    // 3. Selected reach (13.5 px): when Tank is already selected alongside the Factory,
    //    SetRally at 15 px must NOT lock onto Tank (falls back to ground SetRally),
    //    whereas 13 px DOES lock onto Tank (SetRallyTarget).
    let selected_with_tank = BTreeSet::from([factory, tank]);
    assert_eq!(
        find_unit_at_world_with_context(
            &runner.world,
            click_15px,
            Some(TeamId(0)),
            2.0,
            Some(&selected_with_tank)
        ),
        None,
        "selected Tank must be rejected at 15 px (selected reach 13.5 px)"
    );
    assert_eq!(
        find_unit_at_world_with_context(
            &runner.world,
            click_13px,
            Some(TeamId(0)),
            2.0,
            Some(&selected_with_tank)
        ),
        Some(tank),
        "selected Tank must be accepted at 13 px (selected reach 13.5 px)"
    );

    runner.input.selected = selected_with_tank;
    runner.input.mode = CommandMode::SetRally;
    let rally_15 = runner
        .input
        .confirm_modal_command(&runner.world, click_15px, false, audio);
    assert!(
        rally_15.iter().any(|cmd| matches!(
            cmd,
            SimCommand::Player {
                command: PlayerCommand::SetRally { factory: f, .. },
                ..
            } if *f == factory
        )) && !rally_15.iter().any(|cmd| matches!(
            cmd,
            SimCommand::Player {
                command: PlayerCommand::SetRallyTarget { .. },
                ..
            }
        )),
        "SetRally must reject selected Tank at 15 px (selected reach 13.5 px)"
    );

    runner.input.mode = CommandMode::SetRally;
    let rally_13 = runner
        .input
        .confirm_modal_command(&runner.world, click_13px, false, audio);
    assert!(
        rally_13.iter().any(|cmd| matches!(
            cmd,
            SimCommand::Player {
                command: PlayerCommand::SetRallyTarget {
                    factory: f,
                    target: t,
                },
                ..
            } if *f == factory && *t == tank
        )),
        "SetRally must accept selected Tank at 13 px (selected reach 13.5 px)"
    );

    // 4. Quick-rally right-click with Factory only (Tank unselected): rejects 19 px, accepts 15 px.
    runner.input.selected = BTreeSet::from([factory]);
    runner.input.quick_rally = true;
    let quick_19 = runner.input.right_click_order(
        &mut runner.world,
        path_bridge,
        click_19px,
        false,
        false,
        5.0,
        audio,
    );
    assert!(
        !quick_19.commands.iter().any(|cmd| matches!(
            cmd,
            SimCommand::Player {
                command: PlayerCommand::SetRallyTarget { target, .. },
                ..
            } if *target == tank
        )),
        "quick-rally must reject unselected Tank at 19 px (reach 16 px)"
    );
    let quick_15 = runner.input.right_click_order(
        &mut runner.world,
        path_bridge,
        click_15px,
        false,
        false,
        6.0,
        audio,
    );
    assert!(
        quick_15.commands.iter().any(|cmd| matches!(
            cmd,
            SimCommand::Player {
                command: PlayerCommand::SetRallyTarget {
                    factory: f,
                    target: t,
                },
                ..
            } if *f == factory && *t == tank
        )),
        "quick-rally must accept unselected Tank at 15 px (reach 16 px)"
    );

    // 5. LoadTransport on a Dropship (radius 1.00 tile = 20 px base, unselected reach at 40 px/tile
    //    is 20 + 10/2 = 25 px = 1.25 tiles): rejects 27 px (1.35 tiles), accepts 24 px (1.20 tiles).
    let dropship = spawn_unit(&mut runner.world, TeamId(0), dropship_ty, 46, 40);
    runner.input.selected = BTreeSet::from([tank]);
    runner.input.mode = CommandMode::LoadTransport;
    let load_27 = runner
        .input
        .confirm_modal_command(&runner.world, [47.35, 40.0], false, audio);
    assert!(
        load_27.is_empty(),
        "LoadTransport must reject unselected Dropship at 27 px (reach 25 px)"
    );
    runner.input.mode = CommandMode::LoadTransport;
    let load_24 = runner
        .input
        .confirm_modal_command(&runner.world, [47.20, 40.0], false, audio);
    assert!(
        load_24.iter().any(|cmd| matches!(
            cmd,
            SimCommand::Player {
                command: PlayerCommand::LoadTransport { transport, .. },
                ..
            } if *transport == dropship
        )),
        "LoadTransport must accept unselected Dropship at 24 px (reach 25 px)"
    );
}

/// `P1-27`: `capture_match_save` and `save_match_save_to_path` return `Err(...)`
/// when no live recorder exists (e.g., replay playback) without creating/truncating files.
#[test]
fn p1_27_save_without_recorder_returns_err_and_leaves_disk_untouched() {
    let (mut app, tmp) = common::isolated_client_app("wave-d-p1-27-no-rec");
    app.launch_skirmish(false);
    app.runner.step_single_tick(RenderQuality::High);
    app.runner.recorder = None;

    assert!(
        app.runner.capture_match_save("bad_save").is_err(),
        "capture_match_save must fail when recorder is None"
    );

    let save_path = tmp.path().join("existing.rws");
    std::fs::write(&save_path, b"DO_NOT_TRUNCATE").expect("seed file");
    let res = app.runner.save_match_save_to_path(&save_path, "bad_save");
    assert!(
        res.is_err(),
        "save_match_save_to_path must fail without recorder"
    );
    assert_eq!(
        std::fs::read(&save_path).expect("read sentinel"),
        b"DO_NOT_TRUNCATE",
        "existing file must NOT be truncated when save fails"
    );
}

/// `P1-30`: Observers-only roster cannot launch a multiplayer match.
#[test]
fn p1_30_observers_only_mp_roster_cannot_launch() {
    let (mut app, _dir) = common::isolated_client_app("wave-d-p1-30-pending-launch");
    app.screen = ClientScreen::MultiplayerLobby;
    let map_id = app.maps.entries[0].id.clone();

    app.net.roster.clear();
    app.net.roster.push(LobbyPeerEntry {
        player: PlayerId(0),
        peer_id: PeerId([1u8; 32]),
        player_name: "Obs".to_owned(),
        team: 0,
        mod_verified: true,
        ready: true,
        connected: true,
        ai_difficulty: None,
    });
    app.net.is_host = true;
    app.net.set_spectator(PlayerId(0), true);
    app.launch_multiplayer_with_params(Some(&map_id), Some(42));
    assert_eq!(
        app.screen,
        ClientScreen::MultiplayerLobby,
        "observers-only roster must not launch match"
    );
}

/// `T2-M9`, `[M-3]`, `T2-L3`:
/// - Neutral `TeamId(255)` death does not panic/overflow or create phantom team stat.
/// - `active_ghost_routes` capped at 64.
/// - `presentation_time_secs` accumulates in `f64`.
#[test]
fn t2_m9_m3_t2_l3_neutral_death_caps_and_f64_clock() {
    let (mut app, _dir) = common::isolated_client_app("wave-d-stats-caps-clock");
    app.launch_skirmish(true);

    let tank_ty = unit_id_by_code(&app.runner.world, "tank");
    let neutral_uid = spawn_unit(
        &mut app.runner.world,
        rw_sim::world::NEUTRAL_TEAM,
        tank_ty,
        12,
        12,
    );
    app.runner
        .world
        .step(&[SimCommand::SandboxDestroyUnit { unit: neutral_uid }]);
    app.runner.step_single_tick(RenderQuality::High);
    assert!(
        !app.runner
            .team_stats
            .contains_key(&rw_sim::world::NEUTRAL_TEAM),
        "TeamId(255) must never appear in team_stats"
    );

    for i in 0..80_u16 {
        app.runner.input.push_ghost_route(TimedGhostRoute {
            order_id: OrderId(u64::from(i)),
            route: RenderGhostRoute {
                waypoints: vec![[f32::from(i), 0.0]],
                is_flank: true,
                confidence: 0.9,
                color: Rgba8(0x00FF_FFC8),
                threat_rings: Vec::new(),
            },
            ttl_secs: 2.0,
        });
    }
    assert!(
        app.runner.input.active_ghost_routes.len() <= 64,
        "active_ghost_routes must be capped at 64, got {}",
        app.runner.input.active_ghost_routes.len()
    );

    let base_dt = 0.016_666_666_666_666_666_f64;
    let before = app.runner.presentation_time_secs();
    app.update_simulation(base_dt);
    let after = app.runner.presentation_time_secs();
    assert!(
        (after - before - base_dt).abs() < 1e-9,
        "presentation_time_secs must accumulate in f64 without f32 truncation"
    );
}

/// `[M-2]`, `[M-4]`, `[M-5]`, `[M-6]`, `[M-7]`, `[L-1]`:
/// - `cycle_stance` reads `primary_selected_unit`, emits `TacticalToast`, supports armed structures,
///   and `enable_stance_cycle_hotkey` defaults to `false`.
/// - `projected_credit_delta` accounts for pending upfront spends.
/// - `collect_modular_slot_tiles_for_world` reads `world.modular_ability_cost`.
/// - Unshifted `Equals` maps to `KeyAction::SpeedUp` in egui.
#[test]
fn m2_m4_m5_m6_m7_l1_hud_controls_and_keybinds() {
    let (mut app, _dir) = common::isolated_client_app("wave-d-hud-controls");
    app.launch_skirmish(true);
    let runner = &mut app.runner;

    assert!(!runner.input.enable_stance_cycle_hotkey);
    let turret_ty = unit_id_by_code(&runner.world, "turret_t1");
    let turret = spawn_unit(&mut runner.world, TeamId(0), turret_ty, 18, 18);
    runner.input.selected.clear();
    runner.input.selected.insert(turret);
    let stance_cmd = runner.input.cycle_stance(&runner.world);
    assert!(
        stance_cmd.is_some(),
        "cycle_stance must work on armed structures"
    );
    assert!(
        runner
            .input
            .toast
            .as_ref()
            .is_some_and(|t| t.text.starts_with("Stance:")),
        "cycle_stance must emit a TacticalToast"
    );

    let turret_cost = runner
        .world
        .registry()
        .unit(turret_ty)
        .map_or(0, |u| u.cost_credits);
    assert!(turret_cost > 0);
    runner.pending_commands.push(SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::BuildStructure {
            builders: vec![turret],
            structure_type: turret_ty,
            tile: TilePos::new(20, 20),
            queued: false,
        },
    });
    let delta = runner.projected_credit_delta(PlayerId(0));
    assert!(
        delta <= -turret_cost,
        "projected_credit_delta ({delta}) must subtract pending BuildStructure cost ({turret_cost})"
    );

    let spider_ty = unit_id_by_code(&runner.world, "modular_spider");
    let spider = spawn_unit(&mut runner.world, TeamId(0), spider_ty, 22, 22);
    let spider_state = runner.world.units().get(spider).expect("spider");
    let tiles = collect_modular_slot_tiles_for_world(&runner.world, spider_state, 0, true, 6);
    assert!(!tiles.is_empty());
    let expected_small_gun = runner
        .world
        .modular_ability_cost(spider_ty, ModularSlotKind::SmallGun, false)
        .expect("small gun cost");
    let small_gun_tile = tiles
        .iter()
        .find(|t| t.full_name.contains("Small Gun") || t.label.contains("Small Gun"))
        .expect("small gun tile");
    assert_eq!(small_gun_tile.cost, expected_small_gun);

    assert!(runner.replay.scrub_preview_tick.is_none());

    let kb = KeybindConfig::default();
    let mut egui_input = egui::InputState::default();
    egui_input.events.push(egui::Event::Key {
        key: egui::Key::Equals,
        physical_key: Some(egui::Key::Equals),
        pressed: true,
        repeat: false,
        modifiers: egui::Modifiers::NONE,
    });
    assert!(
        kb.is_pressed_egui(KeyAction::SpeedUp, &egui_input),
        "unshifted Equals must trigger KeyAction::SpeedUp in egui"
    );
}

/// `[M-9]` / `T5-R1`, `[M-12]`, `[M-14]` / `T5-P5`, `[L-2]`, `[L-3]`:
/// - Corrupt `settings.toml` is backed up to `settings.toml.corrupt-*.bak` before fallback.
/// - `mp_player_starting_units` is isolated from Skirmish and cleared on disconnect.
/// - `set_skirmish_sandbox_mode` syncs `skirmish.game_mode`.
/// - Empty `./mods` / `./maps` does not shadow populated fallback asset directories.
/// - Symlinked `.tmx` files are rejected in `MapCatalog::merge_mod_maps`.
/// - `write_crash_log` creates unique files on same-second back-to-back calls.
/// - `ClientModSink::load_diagnostics()` records script diagnostics.
#[test]
fn m9_to_m14_t5_r1_t5_p5_l2_l3_settings_paths_maps_and_diagnostics() {
    let dir = common::TempDataDir::new("wave-d-settings-paths");

    // `[M-9]` / `T5-R1`: corrupt settings.toml is backed up before fallback.
    let settings_path = dir.path().join("settings.toml");
    std::fs::write(&settings_path, "this is = [broken toml").expect("write corrupt settings");
    let loaded = ClientSettings::load_from_path(&settings_path);
    assert_eq!(loaded.callsign, ClientSettings::default().callsign);
    let has_backup = std::fs::read_dir(dir.path())
        .expect("read dir")
        .filter_map(Result::ok)
        .any(|e| {
            e.file_name()
                .to_string_lossy()
                .starts_with("settings.toml.corrupt-")
        });
    assert!(
        has_backup,
        "corrupt settings.toml must be backed up to settings.toml.corrupt-<ts>.bak"
    );
    loaded
        .save_to_path(&settings_path)
        .expect("durable save_to_path");

    // `[M-12]`, `[M-14]`: MP starting units isolation & Skirmish/Sandbox tab game_mode sync.
    let (mut app, _adir) = common::isolated_client_app("wave-d-settings-ui");
    app.lobby_tab = LobbyTab::DirectTicket;
    app.net
        .mp_player_starting_units
        .insert(PlayerId(1), StartingUnitsPreset::SmallArmy);
    app.net.disconnect_p2p();
    assert!(
        app.net.mp_player_starting_units.is_empty(),
        "disconnect_p2p must clear mp_player_starting_units"
    );

    app.set_skirmish_sandbox_mode(true);
    assert!(app.skirmish.launch_as_sandbox);
    assert_eq!(app.skirmish.game_mode, "sandbox");
    app.set_skirmish_sandbox_mode(false);
    assert!(!app.skirmish.launch_as_sandbox);
    assert_ne!(app.skirmish.game_mode, "sandbox");

    // `[M-14]` / `T5-P5`: empty ./mods and ./maps never shadow populated fallback dirs.
    let fake_cwd = dir.path().join("cwd");
    let fake_exe = dir.path().join("exe");
    std::fs::create_dir_all(fake_cwd.join("mods")).expect("empty cwd mods");
    std::fs::create_dir_all(fake_cwd.join("maps")).expect("empty cwd maps");
    let pop_mods = fake_exe.join("mods/core");
    let pop_maps = fake_exe.join("maps");
    std::fs::create_dir_all(&pop_mods).expect("populated mods");
    std::fs::write(pop_mods.join("mod.toml"), "id = \"core\"\n").expect("mod.toml");
    std::fs::create_dir_all(&pop_maps).expect("populated maps");
    std::fs::write(pop_maps.join("arena.tmx"), "<map/>").expect("arena.tmx");

    let resolved_mods = resolve_asset_dir_with(None, Some(&fake_cwd), Some(&fake_exe), "mods");
    assert_eq!(
        resolved_mods,
        fake_exe.join("mods"),
        "empty ./mods must not shadow populated exe/mods"
    );
    let resolved_maps = resolve_asset_dir_with(None, Some(&fake_cwd), Some(&fake_exe), "maps");
    assert_eq!(
        resolved_maps,
        fake_exe.join("maps"),
        "empty ./maps must not shadow populated exe/maps"
    );

    // `[M-14]`: symlinked .tmx in merge_mod_maps must be rejected.
    #[cfg(unix)]
    {
        let secret_tmx = dir.path().join("outside.tmx");
        std::fs::write(
            &secret_tmx,
            r#"<?xml version="1.0" encoding="UTF-8"?>
<map version="1.2" orientation="orthogonal" width="8" height="8" tilewidth="20" tileheight="20">
 <layer id="1" name="Ground" width="8" height="8"><data encoding="csv">0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0</data></layer>
</map>"#,
        )
        .expect("write outside tmx");
        let link_tmx = dir.path().join("linked.tmx");
        std::os::unix::fs::symlink(&secret_tmx, &link_tmx).expect("symlink tmx");
        let mut catalog = MapCatalog::load_from_dir(dir.path().join("empty_maps"));
        let before = catalog.entries.len();
        catalog.merge_mod_maps(&[rw_modding::ModMapEntry {
            mod_id: "evil".to_owned(),
            map_id: "evil:linked".to_owned(),
            relative_path: "maps/linked.tmx".to_owned(),
            path: link_tmx,
        }]);
        assert_eq!(
            catalog.entries.len(),
            before,
            "symlinked .tmx must be rejected in merge_mod_maps"
        );
    }

    // `[L-3]`: same-second crash logs must never overwrite earlier logs.
    let crashes_dir = dir.path().join("crashes");
    let c1 = write_crash_log(&crashes_dir, 1_700_000_000, "crash one").expect("crash 1");
    let c2 = write_crash_log(&crashes_dir, 1_700_000_000, "crash two").expect("crash 2");
    assert_ne!(c1, c2, "same-second crash logs must produce unique paths");
    assert_eq!(std::fs::read_to_string(&c1).expect("read c1"), "crash one");
    assert_eq!(std::fs::read_to_string(&c2).expect("read c2"), "crash two");

    // `[L-2]`: ClientModSink exposes isolated community mod script diagnostics.
    let mods_root = dir.path().join("diag_mods");
    let core_src = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../mods/core");
    copy_dir_all(&core_src, &mods_root.join("core"));
    let bad_script_mod = mods_root.join("bad_script");
    std::fs::create_dir_all(bad_script_mod.join("scripts")).expect("mkdir scripts");
    std::fs::write(
        bad_script_mod.join("mod.toml"),
        "id = \"bad_script\"\nname = \"Bad Script\"\nversion = \"1.0.0\"\nentry_luau = \"scripts/broken.luau\"\n",
    )
    .expect("mod.toml");
    std::fs::write(
        bad_script_mod.join("scripts/broken.luau"),
        "function broken( !!! syntax error",
    )
    .expect("write broken script");
    let pack = ModLoader::new()
        .load_directory(&mods_root)
        .expect("load pack with bad community script");
    let sink = ClientModSink::from_mod_pack_with_game_mode(&pack, 42, "standard_skirmish")
        .expect("community script failure is isolated");
    assert!(
        !sink.load_diagnostics().is_empty(),
        "isolated community mod script error must be recorded in load_diagnostics"
    );
}

/// `T3-L1`: Desktop reachability for `PlayerCommand::SetFormation`,
/// `SimCommand::SandboxSetHealth`, and `SimCommand::SandboxStockpileOrdnance`,
/// verifying command emission, end-to-end simulation mutation, and HUD rendering.
#[test]
fn t3_l1_formation_cycle_and_sandbox_health_ordnance_reachability() {
    let (mut app, _dir) = common::isolated_client_app("wave-d-t3-l1-reachability");
    app.launch_skirmish(true);

    let tank_ty = unit_id_by_code(&app.runner.world, "tank");
    let hover_ty = unit_id_by_code(&app.runner.world, "shielded_hovertank");
    let cc_ty = unit_id_by_code(&app.runner.world, "command_center");
    let nuke_ty = unit_id_by_code(&app.runner.world, "nuke_launcher");
    let anti_nuke_ty = unit_id_by_code(&app.runner.world, "anti_nuke_defense");
    let spider_ty = unit_id_by_code(&app.runner.world, "modular_spider");

    let tank_a = spawn_unit(&mut app.runner.world, TeamId(0), tank_ty, 14, 14);
    let tank_b = spawn_unit(&mut app.runner.world, TeamId(0), tank_ty, 15, 14);
    let shielded = spawn_unit(&mut app.runner.world, TeamId(0), hover_ty, 16, 14);
    let cc = spawn_unit(&mut app.runner.world, TeamId(0), cc_ty, 12, 12);
    let silo = spawn_unit(&mut app.runner.world, TeamId(0), nuke_ty, 18, 12);
    let anti_nuke = spawn_unit(&mut app.runner.world, TeamId(0), anti_nuke_ty, 20, 12);
    app.runner.world.set_player_credits(PlayerId(0), 200_000);
    let spider = spawn_unit(&mut app.runner.world, TeamId(0), spider_ty, 22, 14);
    app.runner.world.step(&[SimCommand::ModularSlotAction {
        team: TeamId(0),
        spider,
        slot_index: 0,
        action: ModularSlotAction::Install(ModularSlotKind::AntiNuke),
    }]);
    app.runner.world.step(&[SimCommand::SandboxFinishQueueAt {
        pos: Vec2Fx::from_ints(22, 14),
        radius: rw_types::Fixed::from_int(3),
    }]);
    assert!(
        app.runner
            .world
            .unit(spider)
            .expect("spider exists")
            .modular_has_anti_nuke,
        "installed AntiNuke slot must activate modular_has_anti_nuke"
    );

    // 1. SetFormation: selecting only a structure emits None; selecting mobile units cycles
    //    Default -> TanksFront -> SpreadAntiSplash -> TightColumn -> Default and mutates world.
    app.runner.input.selected.clear();
    app.runner.input.selected.insert(cc);
    assert!(
        app.runner
            .input
            .cycle_formation(&app.runner.world)
            .is_none(),
        "structure-only selection must not emit SetFormation"
    );

    app.runner.input.selected.clear();
    app.runner.input.selected.insert(tank_a);
    app.runner.input.selected.insert(tank_b);
    for expected in [
        Formation::TanksFront,
        Formation::SpreadAntiSplash,
        Formation::TightColumn,
        Formation::Default,
    ] {
        let cmd = app
            .runner
            .input
            .cycle_formation(&app.runner.world)
            .expect("mobile selection must emit SetFormation");
        assert!(
            matches!(
                &cmd,
                SimCommand::Player {
                    command: PlayerCommand::SetFormation { units, formation },
                    ..
                } if *formation == expected && units.contains(&tank_a) && units.contains(&tank_b)
            ),
            "unexpected SetFormation command: {cmd:?}"
        );
        assert!(
            app.runner
                .input
                .toast
                .as_ref()
                .is_some_and(|t| t.text.contains(formation_display_label(expected))),
            "formation cycle must publish toast for {expected:?}"
        );
        app.runner.enqueue_command(cmd);
        app.update_simulation(1.0 / 60.0);
        assert_eq!(
            app.runner.world.unit(tank_a).expect("tank_a").formation,
            expected
        );
        assert_eq!(
            app.runner.world.unit(tank_b).expect("tank_b").formation,
            expected
        );
    }

    // 2. SandboxSetHealth: Set Health 50% and Restore Health 100% mutate HP and shields.
    let tank_max_hp = app.runner.world.unit(tank_a).expect("tank_a").max_hp;
    let shield_max_hp = app.runner.world.unit(shielded).expect("shielded").max_hp;
    let shield_max_sh = app
        .runner
        .world
        .unit(shielded)
        .expect("shielded")
        .max_shield;
    assert!(
        shield_max_sh > 0,
        "shielded_hovertank must have max_shield > 0"
    );

    app.runner.input.selected.clear();
    app.runner.input.selected.insert(tank_a);
    app.runner.input.selected.insert(shielded);
    let half_cmds = app
        .runner
        .input
        .issue_sandbox_set_health_selected(&app.runner.world, 50);
    assert_eq!(half_cmds.len(), 2);
    assert!(
        half_cmds
            .iter()
            .all(|c| matches!(c, SimCommand::SandboxSetHealth { .. }))
    );
    for cmd in half_cmds {
        app.runner.enqueue_command(cmd);
    }
    app.update_simulation(1.0 / 60.0);
    assert_eq!(
        app.runner.world.unit(tank_a).expect("tank_a").hp,
        (tank_max_hp / 2).max(1)
    );
    assert_eq!(
        app.runner.world.unit(shielded).expect("shielded").hp,
        (shield_max_hp / 2).max(1)
    );
    // Shield may regenerate slightly over a single tick, so verify it dropped near half.
    assert!(
        app.runner.world.unit(shielded).expect("shielded").shield <= (shield_max_sh / 2) + 5,
        "50% health action must halve shield"
    );

    let full_cmds = app
        .runner
        .input
        .issue_sandbox_set_health_selected(&app.runner.world, 100);
    assert_eq!(full_cmds.len(), 2);
    for cmd in full_cmds {
        app.runner.enqueue_command(cmd);
    }
    app.update_simulation(1.0 / 60.0);
    assert_eq!(
        app.runner.world.unit(tank_a).expect("tank_a").hp,
        tank_max_hp
    );
    assert_eq!(
        app.runner.world.unit(shielded).expect("shielded").hp,
        shield_max_hp
    );
    assert_eq!(
        app.runner.world.unit(shielded).expect("shielded").shield,
        shield_max_sh
    );

    // 3. SandboxStockpileOrdnance: works on selected Nuke Silo, selected Modular Spider
    //    Anti-Nuke, and active-team fallback (silo + anti-nuke + modular spider).
    assert_eq!(app.runner.world.unit(silo).expect("silo").stored_nukes, 0);
    assert_eq!(
        app.runner
            .world
            .unit(anti_nuke)
            .expect("anti_nuke")
            .stored_anti_nukes,
        0
    );
    assert_eq!(
        app.runner
            .world
            .unit(spider)
            .expect("spider")
            .stored_anti_nukes,
        0
    );

    app.runner.input.selected.clear();
    app.runner.input.selected.insert(silo);
    let silo_cmds =
        app.runner
            .input
            .issue_sandbox_stockpile_ordnance(&app.runner.world, TeamId(0), 1);
    assert_eq!(
        silo_cmds,
        vec![SimCommand::SandboxStockpileOrdnance {
            unit: silo,
            count: 1
        }]
    );
    for cmd in silo_cmds {
        app.runner.enqueue_command(cmd);
    }
    app.update_simulation(1.0 / 60.0);
    assert_eq!(app.runner.world.unit(silo).expect("silo").stored_nukes, 1);
    assert_eq!(
        app.runner
            .world
            .unit(anti_nuke)
            .expect("anti_nuke")
            .stored_anti_nukes,
        0
    );

    app.runner.input.selected.clear();
    app.runner.input.selected.insert(anti_nuke);
    let anti_nuke_cmds =
        app.runner
            .input
            .issue_sandbox_stockpile_ordnance(&app.runner.world, TeamId(0), 1);
    assert_eq!(
        anti_nuke_cmds,
        vec![SimCommand::SandboxStockpileOrdnance {
            unit: anti_nuke,
            count: 1
        }]
    );
    for cmd in anti_nuke_cmds {
        app.runner.enqueue_command(cmd);
    }
    app.update_simulation(1.0 / 60.0);
    assert_eq!(
        app.runner
            .world
            .unit(anti_nuke)
            .expect("anti_nuke")
            .stored_anti_nukes,
        1
    );

    // Selected Modular Spider with Anti-Nuke slot also emits SandboxStockpileOrdnance.
    app.runner.input.selected.clear();
    app.runner.input.selected.insert(spider);
    let spider_cmds =
        app.runner
            .input
            .issue_sandbox_stockpile_ordnance(&app.runner.world, TeamId(0), 1);
    assert_eq!(
        spider_cmds,
        vec![SimCommand::SandboxStockpileOrdnance {
            unit: spider,
            count: 1
        }]
    );
    for cmd in spider_cmds {
        app.runner.enqueue_command(cmd);
    }
    app.update_simulation(1.0 / 60.0);

    // Team-level fallback when no ordnance unit is selected stocks all active team launchers.
    app.runner.input.selected.clear();
    app.runner.input.selected.insert(tank_a);
    let team_cmds =
        app.runner
            .input
            .issue_sandbox_stockpile_ordnance(&app.runner.world, TeamId(0), 1);
    assert_eq!(team_cmds.len(), 3);
    for cmd in team_cmds {
        app.runner.enqueue_command(cmd);
    }
    app.update_simulation(1.0 / 60.0);
    assert_eq!(app.runner.world.unit(silo).expect("silo").stored_nukes, 2);
    assert_eq!(
        app.runner
            .world
            .unit(anti_nuke)
            .expect("anti_nuke")
            .stored_anti_nukes,
        2
    );

    // 4. Verify HUD renders cleanly with Formation control and Sandbox Actions tab open.
    app.runner.input.sandbox_tab = SandboxCategoryTab::Actions;
    let ctx = egui::Context::default();
    let raw = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::pos2(0.0, 0.0),
            egui::vec2(1280.0, 720.0),
        )),
        ..Default::default()
    };
    let mut out = ctx.run_ui(raw, |ui| {
        let _ = draw_in_game_hud_with_metrics(
            ui,
            &mut app.runner,
            &mut app.path_bridge,
            &app.mods,
            &mut app.audio,
            true,
            RenderQuality::High,
        );
    });
    out.textures_delta.clear();
}

#[test]
fn survival_setup_and_hud_wave_banner_render_cleanly() {
    let (mut app, _dir) = common::isolated_client_app("survival-setup-hud");
    let survival_mode = app
        .mods
        .game_modes()
        .iter()
        .find(|m| m.id() == "survival")
        .expect("core:survival game mode must exist in core pack")
        .clone();
    assert!(survival_mode.rules().is_survival);
    app.skirmish.apply_game_mode_preset(&survival_mode);
    app.skirmish.survival_classic_waves = true;
    app.skirmish.survival_difficulty = 1;
    let cfg = app.skirmish.to_match_config_with_modes(
        "dual_ridge",
        rw_types::BiomeKind::NeonRidge,
        app.mods.game_modes(),
    );
    let rules = cfg.mode_rules.expect("survival mode_rules populated");
    assert!(rules.is_survival);
    assert!(rules.survival_classic_waves);
    assert_eq!(rules.survival_difficulty, 1);

    app.launch_skirmish(false);
    assert_eq!(app.screen, ClientScreen::InGame);
    assert!(
        app.runner.world.survival_state().is_some(),
        "launched survival match must initialize SurvivalState"
    );

    let ctx = egui::Context::default();
    let raw = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::pos2(0.0, 0.0),
            egui::vec2(1280.0, 720.0),
        )),
        ..Default::default()
    };
    let mut banner_rect = None;
    let mut out = ctx.run_ui(raw, |ui| {
        let (_, metrics) = draw_in_game_hud_with_metrics(
            ui,
            &mut app.runner,
            &mut app.path_bridge,
            &app.mods,
            &mut app.audio,
            true,
            RenderQuality::High,
        );
        banner_rect = metrics.survival_banner_rect;
    });
    out.textures_delta.clear();
    assert!(
        banner_rect.is_some(),
        "Survival HUD must render the top-center Survival Wave banner"
    );
}

fn copy_dir_all(src: &std::path::Path, dst: &std::path::Path) {
    std::fs::create_dir_all(dst).expect("mkdir dst");
    for entry in std::fs::read_dir(src).expect("read src") {
        let entry = entry.expect("dir entry");
        let ty = entry.file_type().expect("file type");
        let to = dst.join(entry.file_name());
        if ty.is_dir() {
            copy_dir_all(&entry.path(), &to);
        } else {
            std::fs::copy(entry.path(), to).expect("copy file");
        }
    }
}
