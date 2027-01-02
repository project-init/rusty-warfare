//! Loopback matches use the desktop runner and authenticated transport for every peer.
#![allow(
    clippy::expect_used,
    reason = "fixture setup must fail the test immediately"
)]
use super::common;

use std::time::{Duration, Instant};

use rw_client::match_runner::MatchOutcome;
use rw_client::{ClientApp, ClientScreen, MapCatalogEntry, SIM_STEP_SECS, resolve_unit_type};
use rw_net::verify_replay_with_assets_and_hooks;
use rw_sim::{SimCommand, unit_ids};
use rw_types::{P2pMode, PlayerCommand, PlayerId, TeamId, Tick};

struct Room {
    peers: Vec<ClientApp>,
    _profiles: Vec<common::TempDataDir>,
    map: MapCatalogEntry,
    ticket: String,
}

impl Room {
    fn new(count: usize, password: &str) -> Self {
        Self::with_mode(count, password, P2pMode::DirectTicket)
    }

    fn with_mode(count: usize, password: &str, mode: P2pMode) -> Self {
        let (mut peers, profiles): (Vec<_>, Vec<_>) = (0..count)
            .map(|i| {
                let (mut app, profile) = common::isolated_client_app("match_controls");
                app.net.stun_enabled = false;
                app.net.set_callsign(format!("Pilot {i}"));
                app.screen = ClientScreen::MultiplayerLobby;
                (app, profile)
            })
            .unzip();
        let host = &mut peers[0];
        let map = host
            .maps
            .entries
            .iter()
            .find(|m| m.max_players == 4)
            .expect("four-player fixture map")
            .clone();
        password.clone_into(&mut host.net.room_password.0);
        let ticket = host
            .net
            .host_room(mode, &map, host.mods.registry_hash())
            .expect("host loopback room");
        Self {
            peers,
            _profiles: profiles,
            map,
            ticket,
        }
    }

    fn join(&mut self, idx: usize, password: &str) -> Result<(), String> {
        let peer = &mut self.peers[idx];
        password.clone_into(&mut peer.net.room_password.0);
        peer.net.connect_to_ticket(
            &self.ticket,
            self.map.content_hash,
            peer.mods.registry_hash(),
            Duration::from_secs(5),
        )?;
        self.until(0.0, |apps| {
            apps[..=idx].iter().all(|a| a.net.roster.len() == idx + 1)
        });
        Ok(())
    }

    fn connected(count: usize) -> Self {
        let mut room = Self::new(count, "");
        for i in 1..count {
            room.join(i, "").expect("connect loopback peer");
        }
        room.peers[0].net.assign_roster_two_teams();
        room
    }

    #[track_caller]
    fn until(&mut self, dt: f64, done: impl Fn(&[ClientApp]) -> bool) {
        let deadline = Instant::now() + Duration::from_secs(12);
        loop {
            for app in &mut self.peers {
                app.update_simulation(dt);
            }
            if done(&self.peers) {
                return;
            }
            assert!(
                Instant::now() < deadline,
                "peers {:?}",
                self.peers
                    .iter()
                    .map(|a| (
                        a.screen,
                        a.runner.world.tick(),
                        a.runner.menu_title(),
                        &a.net.status_message,
                        a.runner.surrender_prompt,
                        &a.runner.mp_disconnect_banner
                    ))
                    .collect::<Vec<_>>()
            );
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    fn ready_all(&mut self) {
        // Flush any host roster/rules updates first so guests see their reset ready flags,
        // then have every unready peer toggle Ready and wait for Host's roster to reflect it.
        for _ in 0..10 {
            for peer in &mut self.peers {
                peer.update_simulation(0.0);
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        for peer in &mut self.peers {
            let is_ready = peer
                .net
                .roster
                .iter()
                .find(|p| p.player == peer.net.local_player_slot)
                .is_some_and(|p| p.ready);
            if !is_ready {
                let _ = peer.net.toggle_local_ready();
            }
        }
        self.until(0.0, |apps| apps[0].net.all_peers_ready());
    }

    fn launch(&mut self, seed: u64) {
        self.ready_all();
        assert!(self.peers[0].try_host_start_multiplayer_match(&self.map.id, seed));
        self.until(0.0, |apps| {
            apps.iter().all(|a| a.screen == ClientScreen::InGame)
        });
        for a in &self.peers {
            assert_eq!(a.runner.world.tick(), Tick::ZERO);
            assert!(a.runner.result_summary.is_none() && a.runner.surrender_prompt.is_none());
            assert!(a.runner.pending_commands.is_empty() && !a.runner.clock_paused());
            assert!(a.runner.world.config().share_opt_out_players.is_empty());
            assert!(
                a.runner
                    .team_stats
                    .values()
                    .all(|s| s.units_lost == 0 && s.units_built == 0)
            );
        }
    }

    fn advance_to(&mut self, target: u64) {
        common::advance_to_tick(&mut self.peers.iter_mut().collect::<Vec<_>>(), target);
    }

    fn lobby(&mut self) {
        self.peers[0].return_to_mp_battleroom(true);
        self.until(0.0, |apps| {
            apps.iter()
                .all(|a| a.screen == ClientScreen::MultiplayerLobby)
        });
        for a in &self.peers {
            assert!(!a.net.match_active && a.net.surrender_prompt().is_none());
            assert!(a.runner.result_summary.is_none());
        }
    }
}

fn hud_frame(
    app: &mut ClientApp,
    ctx: &egui::Context,
    events: Vec<egui::Event>,
) -> egui::FullOutput {
    let input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(1440.0, 900.0),
        )),
        events,
        ..Default::default()
    };
    let mut out = ctx.run_ui(input, |ui| {
        app.draw_ui(ui);
    });
    out.textures_delta.clear();
    out
}

fn rendered_text(app: &mut ClientApp, click_continue: bool) -> Vec<String> {
    fn collect(shape: &egui::Shape, labels: &mut Vec<String>) {
        match shape {
            egui::Shape::Text(t) => labels.push(t.galley.text().to_owned()),
            egui::Shape::Vec(v) => {
                for s in v {
                    collect(s, labels);
                }
            }
            _ => {}
        }
    }
    let ctx = egui::Context::default();
    let mut labels = Vec::new();
    for _ in 0..3 {
        hud_frame(app, &ctx, Vec::new());
    }
    let out = hud_frame(app, &ctx, Vec::new());
    for clipped in &out.shapes {
        collect(&clipped.shape, &mut labels);
    }
    if click_continue {
        let pos = out
            .shapes
            .iter()
            .find_map(|clipped| match &clipped.shape {
                egui::Shape::Text(t) if t.galley.text() == "Continue" => {
                    Some(t.pos + t.galley.size() * 0.5)
                }
                _ => None,
            })
            .expect("Continue on result screen");
        for pressed in [true, false] {
            hud_frame(
                app,
                &ctx,
                vec![
                    egui::Event::PointerMoved(pos),
                    egui::Event::PointerButton {
                        pos,
                        button: egui::PointerButton::Primary,
                        pressed,
                        modifiers: egui::Modifiers::NONE,
                    },
                ],
            );
        }
    }
    labels
}

fn queue_builders(host: &mut ClientApp) -> rw_types::UnitId {
    let cc = resolve_unit_type(
        host.runner.world.registry(),
        &["command_center"],
        unit_ids::COMMAND_CENTER,
    );
    let builder = resolve_unit_type(
        host.runner.world.registry(),
        &["builder"],
        unit_ids::BUILDER,
    );
    let factory = host
        .runner
        .world
        .units()
        .dense_slice()
        .iter()
        .find(|u| u.owner == host.net.local_player_slot && u.unit_type == cc)
        .expect("starting command center")
        .id;
    host.runner.enqueue_command(SimCommand::Player {
        player: host.net.local_player_slot,
        command: PlayerCommand::QueueProduction {
            factory,
            unit_type: builder,
            count: 2,
        },
    });
    factory
}

fn check_lobby_headers(mode: P2pMode, count: usize) {
    let mut room = Room::with_mode(count, "", mode);
    for i in 1..count {
        let guest = &mut room.peers[i];
        assert_eq!(guest.net.transport_config.mode, P2pMode::NostrP2p);
        if i == 1 {
            guest
                .net
                .start_connect_to_ticket(
                    &room.ticket,
                    room.map.content_hash,
                    guest.mods.registry_hash(),
                    Some(room.map.id.clone()),
                    Duration::from_secs(5),
                )
                .expect("start guest dial");
            room.until(0.0, |apps| {
                apps[..=i].iter().all(|a| a.net.roster.len() == i + 1)
            });
        } else {
            room.join(i, "").expect("connect additional guest");
        }
    }
    room.peers[0].net.assign_roster_two_teams();
    room.launch(2077);
    room.advance_to(12);
    for app in &room.peers {
        assert_eq!(app.runner.world.config().p2p_mode, Some(mode));
        let replay = app.runner.export_replay_archive().to_net_replay_file();
        let bytes = replay.to_bytes().expect("encode guest or host replay");
        let decoded = rw_net::ReplayFile::from_bytes(&bytes).expect("read replay header");
        assert_eq!(decoded.header.config.p2p_mode, Some(mode));
    }
}

#[test]
fn clean_lan_guest_records_host_transport() {
    check_lobby_headers(P2pMode::LanDiscovery, 2);
}

#[test]
fn clean_direct_ticket_guests_record_host_transport() {
    check_lobby_headers(P2pMode::DirectTicket, 4);
}

#[test]
fn local_menu_guest_denial_host_pause_and_stall_are_distinct_during_production() {
    let mut room = Room::connected(2);
    for app in &mut room.peers {
        assert!(app.net.set_shared_pause(true, Tick::ZERO).is_err());
        assert!(!app.net.vote_surrender());
    }
    room.launch(83);
    room.advance_to(4);
    let guest = &mut room.peers[1];
    hud_frame(
        guest,
        &egui::Context::default(),
        vec![egui::Event::Key {
            key: egui::Key::F10,
            physical_key: Some(egui::Key::F10),
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        }],
    );
    let labels = rendered_text(guest, false);
    assert!(labels.iter().any(|l| l == "Match Menu"));
    assert!(!labels.iter().any(|l| l == "Game Paused"));
    let factory = queue_builders(&mut room.peers[0]);
    room.advance_to(25);
    let progress = |app: &ClientApp| {
        app.runner.world.unit(factory).unwrap().production_queue[0].progress_ticks
    };
    let before = progress(&room.peers[1]);
    let guest = &mut room.peers[1];
    let checksum = guest.runner.world.checksums();
    guest.runner.toggle_pause();
    assert!(
        guest
            .runner
            .input
            .toast
            .as_ref()
            .unwrap()
            .text
            .contains("Only the host")
    );
    assert_eq!(guest.runner.world.checksums(), checksum);
    room.advance_to(42);
    assert!(progress(&room.peers[1]) > before);
    room.peers[0].runner.toggle_pause();
    room.until(SIM_STEP_SECS, |apps| {
        apps.iter().all(|a| a.runner.clock_paused())
    });
    let stopped = room.peers[0].runner.world.checksums();
    let credits = room.peers[0].runner.world.player_credits(PlayerId(0));
    let work = progress(&room.peers[0]);
    room.peers[1].runner.queue_outgoing_chat(false, "-unpause");
    for app in &mut room.peers {
        assert_eq!(app.runner.menu_title(), "Game Paused");
        for _ in 0..50 {
            app.update_simulation(0.1);
        }
        assert_eq!(app.runner.world.checksums(), stopped);
        assert_eq!(app.runner.world.player_credits(PlayerId(0)), credits);
        assert_eq!(progress(app), work);
    }
    room.peers[0].runner.toggle_pause();
    room.advance_to(stopped.tick.0 + 25);
    for app in &room.peers {
        assert!(!app.runner.clock_paused());
        assert!(progress(app) > work);
        assert!(app.runner.world.player_credits(PlayerId(0)) > credits);
    }
    // Stop pumping the guest. The host can consume every turn already sent,
    // including any still in flight, up to the guest's first unsent turn.
    let barrier = room.peers[1]
        .net
        .lockstep_session
        .as_ref()
        .and_then(rw_net::LockstepSession::next_local_turn_tick)
        .expect("guest turn schedule");
    let host = &mut room.peers[0];
    common::advance_to_tick(&mut [host], barrier.0);
    let stalled = host.runner.world.checksums();
    host.update_simulation(SIM_STEP_SECS);
    assert_eq!(host.runner.world.checksums(), stalled);
    assert!(
        host.runner
            .waiting_for_peer_label_at(Instant::now() + Duration::from_secs(3))
            .is_some()
    );
    assert!(!host.runner.clock_paused());
    room.advance_to(stalled.tick.0 + 12);
    assert_eq!(
        room.peers[0].runner.world.checksums(),
        room.peers[1].runner.world.checksums()
    );
}

#[test]
fn four_peers_team_vote_is_private_deduplicated_and_frozen_at_the_deciding_step() {
    let mut room = Room::connected(4);
    room.launch(2077);
    room.advance_to(30);
    room.peers[1].runner.trigger_surrender();
    assert!(room.peers[1].runner.match_outcome.is_none());
    // Deliver the private vote at tick 30 even when the round trip takes many polls.
    room.until(0.0, |apps| apps[3].runner.surrender_prompt == Some((1, 2)));
    room.peers[1]
        .runner
        .queue_outgoing_chat(false, "-surrender");
    room.advance_to(60);
    for (i, peer) in room.peers.iter().enumerate() {
        assert_eq!(peer.runner.surrender_prompt, (i % 2 == 1).then_some((1, 2)));
        assert_eq!(peer.runner.chat_messages.len(), 0);
        assert!(peer.runner.result_summary.is_none());
        assert!(
            !peer
                .runner
                .export_replay_archive()
                .commands
                .iter()
                .any(|c| c.command == PlayerCommand::Surrender)
        );
    }
    room.peers[3].runner.trigger_surrender();
    room.until(SIM_STEP_SECS, |apps| {
        apps.iter().all(|a| a.runner.result_summary.is_some())
    });
    let summary = room.peers[0].runner.result_summary.clone().unwrap();
    assert_eq!(summary.winner, Some(TeamId(0)));
    assert!(summary.defeated.contains(&TeamId(1)));
    assert_eq!(summary.players.len(), 4);
    assert_eq!(summary.elapsed_secs, summary.tick.0 / 60);
    for (i, peer) in room.peers.iter_mut().enumerate() {
        assert_eq!(peer.runner.result_summary.as_ref(), Some(&summary));
        assert_eq!(
            matches!(
                peer.runner.match_outcome,
                Some(MatchOutcome::Victory { .. })
            ),
            i % 2 == 0
        );
        assert!(peer.runner.surrender_prompt.is_none());
        let replay = peer.runner.export_replay_archive();
        let votes: Vec<_> = replay
            .commands
            .iter()
            .filter(|c| c.command == PlayerCommand::Surrender)
            .map(|c| (c.tick.0 + 1, c.player))
            .collect();
        assert_eq!(
            votes,
            [(summary.tick.0, PlayerId(1)), (summary.tick.0, PlayerId(3))]
        );
        assert!(summary.players[&PlayerId(1)].buildings_lost > 0);
        assert!(summary.players[&PlayerId(3)].units_lost > 0);
    }
    room.advance_to(summary.tick.0 + 300);
    for app in &mut room.peers {
        assert_eq!(app.runner.result_summary.as_ref(), Some(&summary));
        let labels = rendered_text(app, true);
        assert!(labels.contains(&format!("Ticks: {}", summary.tick.0)));
        assert!(labels.contains(&format!("Game Time: {}", summary.clock())));
        assert!(app.runner.outcome_dismissed);
    }
    room.advance_to(summary.tick.0 + 315);
    for app in &room.peers {
        assert_eq!(app.runner.result_summary.as_ref(), Some(&summary));
        assert_eq!(
            app.runner.timeline_samples.last().unwrap().tick,
            summary.tick.0
        );
        let replay = app.runner.export_replay_archive().to_net_replay_file();
        let verification = verify_replay_with_assets_and_hooks(
            &replay,
            Some(room.map.map.clone()),
            Some(app.mods.active_registry()),
            Some(
                &mut app
                    .mods
                    .build_match_mod_sink_for_mode(
                        replay.header.seed,
                        &replay.header.config.game_mode,
                    )
                    .unwrap(),
            ),
        )
        .unwrap();
        assert!(verification.passed, "{:?}", verification.desync);
    }
    room.lobby();
    room.launch(2078);
    room.advance_to(25);
    assert!(room.peers.iter().all(|a| a.runner.result_summary.is_none()));
}

#[test]
fn vote_timeout_refreshes_on_repeat_and_clears_the_whole_team() {
    let mut room = Room::connected(4);
    room.launch(35);
    room.advance_to(12);
    room.peers[0].runner.trigger_surrender();
    room.until(0.0, |apps| apps[2].runner.surrender_prompt == Some((1, 2)));
    // Fast-forward only the simulation clock. No presentation or transport turns
    // are needed while sampling the timer at a fixed network barrier.
    for a in &mut room.peers {
        a.runner.world.step_ticks(30);
    }
    room.peers[0].runner.trigger_surrender();
    room.peers[0].update_simulation(0.0);
    for a in &mut room.peers {
        a.runner.world.step_ticks(7_500);
    }
    room.peers[0].update_simulation(0.0);
    assert_eq!(room.peers[0].runner.surrender_prompt, Some((1, 2)));
    for a in &mut room.peers {
        a.runner.world.step_tick();
    }
    room.until(0.0, |apps| {
        apps.iter().all(|a| a.runner.surrender_prompt.is_none())
    });
    room.peers[2].runner.trigger_surrender();
    room.until(0.0, |apps| apps[0].runner.surrender_prompt == Some((1, 2)));
}

#[test]
fn disconnected_voter_is_excluded_then_restored_by_authenticated_reconnect() {
    let mut room = Room::connected(4);
    room.peers[0].net.set_room_locked(true);
    room.launch(44);
    room.advance_to(8);
    room.lobby();
    room.launch(45);
    room.advance_to(15);
    room.peers[0].runner.trigger_surrender();
    room.until(SIM_STEP_SECS, |apps| {
        apps[2].runner.surrender_prompt == Some((1, 2))
    });
    room.peers[2].net.disconnect_p2p();
    room.peers[2].net.last_joined_ticket_rw1 = Some(room.ticket.clone());
    room.until(SIM_STEP_SECS, |apps| {
        apps[0].runner.surrender_prompt == Some((1, 1)) && apps[2].runner.can_reconnect_mp
    });
    assert_eq!(room.peers[0].runner.menu_title(), "Waiting for Player...");
    room.peers[2].trigger_mp_reconnect();
    room.until(SIM_STEP_SECS, |apps| {
        apps.iter().all(|a| !a.runner.paused) && apps[2].runner.surrender_prompt == Some((1, 2))
    });
    room.advance_to(60);
    assert!(room.peers.iter().all(|a| a.runner.match_outcome.is_none()));
    room.peers[2].runner.trigger_surrender();
    room.until(SIM_STEP_SECS, |apps| {
        apps.iter().all(|a| a.runner.result_summary.is_some())
    });
    assert!(
        room.peers
            .iter()
            .all(|a| a.runner.result_summary == room.peers[0].runner.result_summary)
    );
}

fn lose_production(room: &mut Room, keep_tank: bool) {
    let center = room.map.map.tile_to_world_center(room.map.map.spawns[3]);
    for app in &mut room.peers {
        let world = &mut app.runner.world;
        let remove: Vec<_> = world
            .units()
            .dense_slice()
            .iter()
            .filter(|u| u.owner == PlayerId(3))
            .map(|u| SimCommand::SandboxDestroyUnit { unit: u.id })
            .collect();
        assert_ne!(remove.len(), 0);
        if keep_tank {
            let tank = resolve_unit_type(world.registry(), &["tank"], unit_ids::TANK);
            world
                .spawn_unit_for_player(PlayerId(3), tank, center)
                .expect("surviving tank");
        }
        world.step(&remove);
        assert_eq!(world.player_unit_count(PlayerId(3)), u32::from(keep_tank));
    }
}

#[test]
fn shared_control_keeps_an_allied_commander_without_units_in_the_vote() {
    let mut room = Room::connected(4);
    room.peers[0].skirmish.shared_control = true;
    room.launch(47);
    room.advance_to(12);
    lose_production(&mut room, false);
    room.peers[1].runner.trigger_surrender();
    room.until(SIM_STEP_SECS, |a| {
        a[3].runner.surrender_prompt == Some((1, 2))
    });
    room.peers[3].runner.trigger_surrender();
    room.until(SIM_STEP_SECS, |a| {
        a.iter()
            .all(|p| p.runner.world.winner_team() == Some(TeamId(0)))
    });
}

#[test]
fn loss_of_all_production_changes_an_open_vote_even_with_a_surviving_tank() {
    let mut room = Room::connected(4);
    room.launch(48);
    room.advance_to(12);
    room.peers[1].runner.trigger_surrender();
    room.until(SIM_STEP_SECS, |a| {
        a[3].runner.surrender_prompt == Some((1, 2))
    });
    lose_production(&mut room, true);
    room.until(SIM_STEP_SECS, |a| {
        a.iter()
            .all(|p| p.runner.world.winner_team() == Some(TeamId(0)))
    });
}

#[test]
fn already_defeated_teammate_cannot_vote_or_block_a_decision() {
    let mut room = Room::connected(4);
    room.launch(46);
    room.advance_to(12);
    lose_production(&mut room, false);
    room.peers[3].runner.trigger_surrender();
    room.advance_to(25);
    assert!(
        room.peers
            .iter()
            .all(|a| a.runner.surrender_prompt.is_none() && a.runner.match_outcome.is_none())
    );
    room.peers[1].runner.trigger_surrender();
    room.until(SIM_STEP_SECS, |a| {
        a.iter().all(|p| p.runner.match_outcome.is_some())
    });
    assert!(
        room.peers
            .iter()
            .all(|a| a.runner.world.winner_team() == Some(TeamId(0)))
    );
}

#[test]
fn password_retry_cancel_room_lock_and_invite_reentry_do_not_consume_slots() {
    let password = "早安 🦀";
    let mut room = Room::new(2, password);
    let roster = room.peers[0].net.roster.clone();
    for wrong in ["", "incorrect"] {
        let rejection = room.join(1, wrong).unwrap_err();
        assert!(!rejection.contains(password));
        assert_eq!(room.peers[1].net.room_password.0, "");
        assert!(!room.peers[1].net.is_p2p_connected());
        room.peers[0].update_simulation(0.0);
        assert_eq!(room.peers[0].net.roster, roster);
    }
    let net = &mut room.peers[1].net;
    net.room_password.0 = password.to_owned();
    net.cancel_join();
    assert!(net.room_password.0.is_empty() && net.last_joined_ticket_rw1.is_none());
    assert!(net.active_lobby_map_hash.is_none() && !net.connecting_in_progress);
    assert!(room.peers[0].net.set_room_locked(true));
    assert!(room.join(1, password).is_err());
    assert_eq!(room.peers[0].net.roster, roster);
    assert!(room.peers[0].net.set_room_locked(false));
    let guest = &mut room.peers[1];
    guest.net.room_password.0 = "wrong".into();
    guest
        .net
        .start_connect_to_ticket(
            &room.ticket,
            room.map.content_hash,
            guest.mods.registry_hash(),
            Some(room.map.id.clone()),
            Duration::from_secs(3),
        )
        .unwrap();
    room.until(0.0, |a| !a[1].net.connecting_in_progress);
    let guest = &mut room.peers[1];
    assert!(guest.net.active_lobby_map_hash.is_none() && !guest.net.is_p2p_connected());
    guest.net.room_password.0 = password.to_owned();
    guest
        .net
        .retry_join(&guest.maps, guest.mods.registry_hash())
        .unwrap();
    room.until(0.0, |a| a.iter().all(|p| p.net.roster.len() == 2));
    room.peers[1].net.close_room();
    room.until(0.0, |a| a[0].net.roster.len() == 1);
    room.join(1, password).unwrap();
    assert_eq!(room.peers[1].net.local_player_slot, PlayerId(1));
}

#[test]
fn lobby_host_permissions_and_guest_self_move_obey_room_and_match_state() {
    let mut room = Room::connected(2);
    let host = &mut room.peers[0];
    host.net.set_lock_teams(true);
    assert!(host.net.set_room_locked(true));
    host.net.send_return_to_battleroom();
    assert!(!host.net.take_return_to_battleroom());
    assert!(!host.try_host_start_multiplayer_match("missing", 5));
    assert!(!host.select_lobby_map(0));
    room.until(0.0, |a| {
        a[1].net.lobby_rules().lock_teams && a[1].net.room_locked()
    });
    let guest = &mut room.peers[1];
    let before = guest.net.roster.clone();
    let rules = guest.net.lobby_rules().clone();
    let map = guest.net.active_lobby_map_hash;
    let capacity = guest.net.max_players;
    let player = PlayerId(1);
    assert!(!guest.select_lobby_map(0));
    assert!(!guest.try_host_start_multiplayer_match(&room.map.id, 12));
    guest.net.send_start_match(12, room.map.id.clone());
    assert!(guest.net.request_self_move(3).is_err());
    assert!(guest.net.request_team_change(TeamId(2)).is_err());
    assert!(!guest.net.set_room_locked(false));
    guest.net.set_lock_teams(false);
    guest.net.set_host_max_players(9);
    guest.net.set_spectator(player, true);
    guest.net.assign_roster_ffa();
    let mut forged = rules.clone();
    forged.shared_control = !rules.shared_control;
    guest.net.set_lobby_rules(forged);
    assert_eq!(guest.net.lobby_rules(), &rules);
    assert_eq!(guest.net.max_players, capacity);
    assert_eq!(guest.net.active_lobby_map_hash, map);
    assert!(guest.net.room_locked() && !guest.net.is_spectator(player));
    assert!(!guest.net.match_active && guest.net.active_lobby_seed.is_none());
    assert_eq!(guest.net.roster, before);
    assert_eq!(guest.net.start_position(player), 1);
    let host = &mut room.peers[0];
    assert_eq!(host.net.roster, before);
    host.net.set_lock_teams(false);
    room.until(0.0, |a| !a[1].net.lobby_rules().lock_teams);
    let net = &mut room.peers[1].net;
    assert!(net.request_self_move(0).is_err());
    assert!(net.request_self_move(4).is_err());
    assert!(net.request_team_change(TeamId(4)).is_err());
    net.request_self_move(3).unwrap();
    net.request_team_change(TeamId(2)).unwrap();
    room.until(0.0, |a| {
        a.iter()
            .all(|p| p.net.start_position(player) == 3 && p.net.roster[1].team == 2)
    });
    room.peers[0].skirmish.shared_control = false;
    room.launch(13);
    room.advance_to(10);
    let guest = &mut room.peers[1];
    let center = room.map.map.tile_to_world_center(room.map.map.spawns[3]);
    assert_eq!(
        guest.runner.input.camera.center,
        [center.x.to_f32(), center.y.to_f32()]
    );
    assert_eq!(guest.runner.input.local_team, TeamId(2));
    let frozen = guest.runner.world.checksums();
    let before = guest.net.roster.clone();
    guest.runner.queue_outgoing_chat(false, "-share off");
    guest.runner.queue_outgoing_chat(false, "-endgame");
    guest.net.send_return_to_battleroom();
    guest.return_to_mp_battleroom(true);
    guest.return_to_mp_battleroom(false);
    assert!(guest.net.request_team_change(TeamId(1)).is_err());
    assert!(guest.net.request_self_move(1).is_err());
    assert_eq!(guest.net.roster, before);
    assert_eq!(guest.runner.world.checksums(), frozen);
    assert_eq!(guest.runner.pending_commands.len(), 0);
    assert_eq!(guest.screen, ClientScreen::InGame);
    assert!(!room.peers[0].net.set_room_locked(false));
    room.advance_to(30);
    assert!(room.peers.iter().all(|a| a.net.match_active && a.runner.world.config().share_opt_out_players.is_empty()));
    room.peers[0].runner.queue_outgoing_chat(false, "-endgame");
    room.until(0.0, |a| {
        a.iter().all(|p| p.screen == ClientScreen::MultiplayerLobby)
    });
    assert!(room.peers.iter().all(|a| !a.net.match_active));
}

#[test]
fn return_during_pause_discards_partial_vote_shared_control_opt_out_and_orders() {
    let mut room = Room::connected(4);
    room.peers[0].skirmish.shared_control = true;
    room.launch(55);
    room.advance_to(10);
    room.peers[1]
        .runner
        .queue_outgoing_chat(false, "-share off");
    room.peers[0].runner.trigger_surrender();
    room.until(SIM_STEP_SECS, |a| {
        a[2].runner.surrender_prompt == Some((1, 2))
            && a.iter()
                .all(|p| p.runner.world.config().is_player_share_opt_out(PlayerId(1)))
    });
    room.peers[0].runner.queue_outgoing_chat(false, "-pause");
    room.until(SIM_STEP_SECS, |a| a.iter().all(|p| p.runner.clock_paused()));
    room.peers[3]
        .runner
        .queue_outgoing_chat(false, "-share off");
    assert_ne!(room.peers[3].runner.pending_commands.len(), 0);
    room.lobby();
    room.launch(56);
    room.advance_to(30);
    for peer in &room.peers {
        assert!(peer.runner.world.config().shared_control);
        assert!(peer.runner.world.config().share_opt_out_players.is_empty());
        assert!(peer.runner.surrender_prompt.is_none());
        assert!(
            peer.runner
                .export_replay_archive()
                .commands
                .iter()
                .all(|c| !matches!(
                    c.command,
                    PlayerCommand::Surrender | PlayerCommand::SetShareOptOut { .. }
                ))
        );
    }
}

#[test]
fn single_player_pause_stops_and_resumes_the_simulation() {
    let (mut app, _dir) = common::isolated_client_app("local_pause");
    app.launch_skirmish(false);
    app.update_simulation(0.1);
    app.runner.toggle_pause();
    assert_eq!(app.runner.menu_title(), "Game Paused");
    let frozen = app.runner.world.checksums();
    app.update_simulation(0.5);
    assert_eq!(app.runner.world.checksums(), frozen);
    app.runner.toggle_pause();
    app.update_simulation(0.1);
    assert!(app.runner.world.tick() > frozen.tick);
}

#[test]
fn permanent_drop_rechecks_quorum_and_records_both_team_members() {
    let mut room = Room::connected(4);
    room.launch(101);
    room.advance_to(20);
    room.peers[0].runner.trigger_surrender();
    room.until(SIM_STEP_SECS, |a| {
        a[2].runner.surrender_prompt == Some((1, 2))
    });
    room.peers[2].net.disconnect_p2p();
    room.until(SIM_STEP_SECS, |a| {
        a[0].runner.surrender_prompt == Some((1, 1))
    });
    room.peers[0].trigger_mp_drop_offline_peers();
    room.until(SIM_STEP_SECS, |a| {
        [0, 1, 3]
            .iter()
            .all(|&i| a[i].runner.result_summary.is_some())
    });
    for i in [0, 1, 3] {
        let runner = &room.peers[i].runner;
        assert_eq!(runner.result_summary, room.peers[0].runner.result_summary);
        assert_eq!(runner.world.winner_team(), Some(TeamId(1)));
        let concessions: Vec<_> = runner
            .export_replay_archive()
            .commands
            .into_iter()
            .filter(|c| c.command == PlayerCommand::Surrender)
            .map(|c| c.player)
            .collect();
        assert_eq!(concessions, [PlayerId(0), PlayerId(2)]);
    }
}

#[test]
fn participant_starts_match_preview_after_observation_and_move() {
    let mut room = Room::connected(4);
    room.peers[0].net.set_spectator(PlayerId(1), true);
    room.until(0., |apps| {
        apps.iter().all(|a| a.net.is_spectator(PlayerId(1)))
    });
    for app in &room.peers {
        assert_eq!(app.net.start_position(PlayerId(2)), 1);
        assert_eq!(app.net.start_position(PlayerId(3)), 2);
    }
    room.peers[0].net.request_self_move(3).unwrap();
    room.until(0., |apps| {
        apps.iter().all(|a| a.net.start_position(PlayerId(0)) == 3)
    });
    room.launch(213);
    room.advance_to(2);
    for app in &room.peers {
        for (player, start) in [(0, 3), (2, 1), (3, 2)] {
            assert_eq!(app.net.start_position(PlayerId(player)), start);
            let pos = room
                .map
                .map
                .tile_to_world_center(room.map.map.spawns[usize::from(start)]);
            assert!(
                app.runner
                    .world
                    .units()
                    .dense_slice()
                    .iter()
                    .any(|u| u.owner == PlayerId(player) && u.pos == pos)
            );
        }
    }
    let guest = &mut room.peers[2];
    guest.launch_replay_archive(guest.runner.export_replay_archive());
    guest
        .runner
        .set_replay_perspective(Some(TeamId(1)), rw_render::RenderQuality::High);
    assert!(!guest.runner.is_observer_reveal_all());
    assert_eq!(guest.runner.input.local_player, PlayerId(3));
}

#[test]
fn same_team_observer_does_not_grant_replay_map_vision() {
    let mut room = Room::connected(4);
    room.peers[0].net.set_spectator(PlayerId(1), true);
    room.until(0., |apps| {
        apps.iter().all(|a| a.net.is_spectator(PlayerId(1)))
    });
    room.launch(211);
    room.advance_to(12);
    let guest = &mut room.peers[2];
    guest.launch_replay_archive(guest.runner.export_replay_archive());
    guest
        .runner
        .set_replay_perspective(Some(TeamId(1)), rw_render::RenderQuality::High);
    assert!(!guest.runner.is_observer_reveal_all());
    assert_eq!(guest.runner.input.local_player, PlayerId(3));
}

#[test]
fn pause_lead_schedules_equal_production_for_host_and_guest() {
    let mut room = Room::connected(2);
    room.launch(301);
    room.advance_to(20);
    let factories: Vec<_> = room.peers.iter_mut().map(queue_builders).collect();
    room.peers[0].runner.toggle_pause();
    room.until(SIM_STEP_SECS, |apps| {
        apps.iter().all(|a| a.runner.clock_paused())
    });
    let barrier = room.peers[0].runner.world.tick().0;
    room.peers[0].runner.toggle_pause();
    room.advance_to(barrier + 15);
    for app in &room.peers {
        for &id in &factories {
            assert_eq!(
                app.runner.world.unit(id).unwrap().production_queue[0].progress_ticks,
                15
            );
        }
    }
}

#[test]
fn unrelated_kick_preserves_each_unsent_order_once() {
    let mut room = Room::connected(3);
    room.launch(303);
    room.advance_to(20);
    let factories: Vec<_> = room.peers[..2].iter_mut().map(queue_builders).collect();
    room.peers[0].net.kick_player(PlayerId(2), "leave");
    room.peers.pop();
    room.until(0., |apps| {
        apps.iter().all(|a| {
            a.net
                .lockstep_session
                .as_ref()
                .is_some_and(|s| s.resync_epoch() > 0)
        })
    });
    room.advance_to(42);
    for peer in &room.peers {
        for &id in &factories {
            assert_eq!(
                peer.runner.world.unit(id).unwrap().production_queue.len(),
                2
            );
        }
    }
}

#[test]
fn final_kick_hands_committed_concession_to_local_play() {
    let mut room = Room::connected(2);
    room.peers[0].net.add_lobby_ai().unwrap();
    room.peers[0].net.assign_roster_ffa();
    room.launch(307);
    room.advance_to(20);
    room.peers[0].runner.trigger_surrender();
    room.advance_to(21);
    let host = &mut room.peers[0];
    assert!(host.runner.world.player_unit_count(PlayerId(0)) > 0);
    host.net.kick_player(PlayerId(1), "leave");
    for _ in 0..10 {
        host.update_simulation(SIM_STEP_SECS);
    }
    assert_eq!(host.runner.world.player_unit_count(PlayerId(0)), 0);
    let recording = host.runner.export_replay_archive().to_net_replay_file();
    assert_eq!(
        recording
            .frames
            .iter()
            .flat_map(|f| &f.commands)
            .filter(|c| matches!(
                c.to_sim_command(),
                SimCommand::Player {
                    player: PlayerId(0),
                    command: PlayerCommand::Surrender
                }
            ))
            .count(),
        1
    );
}

#[test]
fn production_loss_remains_latched_after_rebuilding() {
    let mut room = Room::connected(4);
    room.launch(313);
    room.advance_to(12);
    lose_production(&mut room, true);
    room.advance_to(40);
    for app in &mut room.peers {
        let world = &mut app.runner.world;
        let factory = world
            .registry()
            .unit_by_code_name("land_factory_t1")
            .unwrap()
            .id;
        world
            .spawn_unit_for_player(PlayerId(3), factory, rw_types::Vec2Fx::from_ints(40, 40))
            .unwrap();
    }
    room.advance_to(55);
    room.peers[1].runner.trigger_surrender();
    room.advance_to(85);
    assert_eq!(room.peers[0].runner.world.player_unit_count(PlayerId(3)), 0);
}

#[test]
fn established_links_refresh_delay_and_drain_old_lead() {
    let mut room = Room::connected(2);
    room.launch(317);
    room.advance_to(15);
    for peer in &mut room.peers {
        let session = peer.net.lockstep_session.as_mut().unwrap();
        for _ in 0..16 {
            session.record_rtt_ms(470);
        }
        assert!(session.input_delay_ticks() > 12);
    }
    let factory = queue_builders(&mut room.peers[0]);
    room.advance_to(160);
    for peer in &room.peers {
        let session = peer.net.lockstep_session.as_ref().unwrap();
        assert!(session.input_delay_ticks() < 12);
        assert_eq!(
            peer.runner
                .world
                .unit(factory)
                .unwrap()
                .production_queue
                .len(),
            2
        );
    }
}

#[test]
fn reconnect_keeps_unsent_production_for_each_participant() {
    let mut room = Room::connected(3);
    room.launch(323);
    room.advance_to(20);
    let factories: Vec<_> = room.peers.iter_mut().map(queue_builders).collect();
    for (app, factory) in room.peers.iter_mut().zip(&factories) {
        app.runner.input.control_groups[4] = vec![*factory];
        app.runner.input.camera.center = [40.0 + f32::from(app.net.local_player_slot.0), 25.0];
    }
    room.peers[2].net.disconnect_p2p();
    room.peers[2].net.last_joined_ticket_rw1 = Some(room.ticket.clone());
    room.until(0., |apps| {
        apps[2].runner.can_reconnect_mp && !apps[0].net.offline_roster_players().is_empty()
    });
    room.peers[2].trigger_mp_reconnect();
    room.until(0., |apps| {
        apps.iter().all(|a| {
            !a.runner.paused
                && a.net
                    .lockstep_session
                    .as_ref()
                    .is_some_and(|s| s.resync_epoch() > 0)
        })
    });
    room.advance_to(45);
    for (peer, local_factory) in room.peers.iter().zip(&factories) {
        assert_eq!(peer.runner.input.control_groups[4], [*local_factory]);
        assert_eq!(
            peer.runner.input.camera.center,
            [40.0 + f32::from(peer.net.local_player_slot.0), 25.0]
        );
        for &factory in &factories {
            assert_eq!(
                peer.runner
                    .world
                    .unit(factory)
                    .unwrap()
                    .production_queue
                    .len(),
                2
            );
        }
    }
}

#[test]
fn final_guest_departure_keeps_unstamped_input_during_delay_drain() {
    let mut room = Room::connected(2);
    room.launch(349);
    room.advance_to(12);
    let host = &mut room.peers[0];
    let factory = queue_builders(host);
    let SimCommand::Player { command, .. } = host.runner.pending_commands.pop().unwrap() else {
        panic!("production must carry its issuer")
    };
    host.net
        .lockstep_session
        .as_mut()
        .unwrap()
        .queue_local_command(command);
    host.net.kick_player(PlayerId(1), "leave");
    for _ in 0..5 {
        host.update_simulation(SIM_STEP_SECS);
    }
    assert_eq!(
        host.runner
            .world
            .unit(factory)
            .unwrap()
            .production_queue
            .len(),
        2
    );
}

#[test]
fn shared_replacements_converge_for_both_sender_orders_and_replay() {
    use rw_types::{OrderId, RoutePolicy, Vec2Fx};
    for order in [[0, 2], [2, 0]] {
        let mut room = Room::connected(3);
        room.peers[0].skirmish.shared_control = true;
        room.launch(419);
        room.advance_to(15);
        let unit = room.peers[0]
            .runner
            .world
            .units()
            .dense_slice()
            .iter()
            .find(|u| u.owner == PlayerId(0) && !u.is_structure)
            .unwrap()
            .id;
        for i in order {
            let app = &mut room.peers[i];
            let player = app.net.local_player_slot;
            app.runner.enqueue_command(SimCommand::Player {
                player,
                command: PlayerCommand::Move {
                    order_id: OrderId(400 + u64::from(player.0)),
                    units: vec![unit],
                    destination: Vec2Fx::from_ints(38 + i16::from(player.0), 30),
                    policy: RoutePolicy::Direct,
                    queued: false,
                },
            });
            app.update_simulation(SIM_STEP_SECS);
        }
        room.advance_to(30);
        let reference = room.peers[0].runner.world.checksums();
        for app in &mut room.peers {
            assert_eq!(
                app.runner.world.unit(unit).unwrap().active_order_id,
                Some(OrderId(402))
            );
            assert_eq!(app.runner.world.checksums(), reference);
            app.launch_replay_archive(app.runner.export_replay_archive());
            common::step_to(app, 30);
            assert_eq!(app.runner.world.checksums(), reference);
        }
    }
}

#[test]
fn restrictive_mode_is_advertised_to_all_peers() {
    let mut room = Room::connected(2);
    room.peers[0].skirmish.game_mode = "no_nukes_tactical".into();
    room.peers[0].skirmish.nukes_enabled = true;
    room.launch(397);
    room.advance_to(3);
    for app in &room.peers {
        assert!(!app.net.lobby_rules().nukes_enabled);
        assert!(!app.runner.nukes_enabled);
        assert!(!app.runner.world.config().nukes_enabled);
        assert!(!app.runner.world.nukes_allowed());
    }
}

#[test]
fn permanent_disconnect_or_ai_takeover_delivers_a_committed_vote_once() {
    for takeover in [false, true] {
        let mut room = Room::connected(2);
        room.peers[0].net.add_lobby_ai().unwrap();
        room.peers[0].net.assign_roster_ffa();
        room.launch(613);
        room.advance_to(15);
        room.peers[0].runner.trigger_surrender();
        room.advance_to(16);
        room.peers[1].net.disconnect_p2p();
        room.until(0., |apps| !apps[0].net.offline_roster_players().is_empty());
        let host = &mut room.peers[0];
        assert!(host.runner.world.player_unit_count(PlayerId(0)) > 0);
        if takeover {
            host.trigger_mp_ai_takeover_offline_peers();
        } else {
            host.trigger_mp_drop_offline_peers();
        }
        for _ in 0..12 {
            host.update_simulation(SIM_STEP_SECS);
        }
        assert_eq!(host.runner.world.player_unit_count(PlayerId(0)), 0);
        host.runner.trigger_surrender();
        host.update_simulation(SIM_STEP_SECS);
        let commands = host.runner.export_replay_archive().commands;
        let votes = commands
            .iter()
            .filter(|c| c.command == PlayerCommand::Surrender)
            .map(|c| c.player)
            .collect::<Vec<_>>();
        assert_eq!(votes, [PlayerId(0)]);
    }
}

#[test]
fn rc7057_pending_launch_buffers_host_pause_boundary_turn() {
    let mut room = Room::connected(2);
    room.peers[0].skirmish.shared_control = true;
    room.ready_all();
    assert!(room.peers[0].try_host_start_multiplayer_match(&room.map.id, 7057));
    // Pause immediately at tick 0 before the guest polls StartMatch so the guest receives
    // StartMatch, MatchPause, and the host boundary EpochTurn in the same poll batch.
    room.peers[0].runner.toggle_pause();
    let pause_at = room.peers[0]
        .net
        .lockstep_session
        .as_ref()
        .map_or(Tick(6), |s| Tick(u64::from(s.input_delay_ticks())));
    room.peers[0].runner.enqueue_command(SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::SetShareOptOut { opt_out: true },
    });
    for _ in 0..12 {
        room.peers[0].update_simulation(SIM_STEP_SECS);
    }
    assert!(room.peers[0].runner.clock_paused());
    assert_eq!(room.peers[0].runner.world.tick(), pause_at);

    // Now wake the guest so it drains StartMatch + MatchPause + host boundary EpochTurn together.
    room.until(SIM_STEP_SECS, |apps| {
        apps[1].screen == ClientScreen::InGame
            && apps[1].runner.clock_paused()
            && apps[1].runner.world.tick() == pause_at
    });
    room.peers[0].runner.toggle_pause();
    room.advance_to(pause_at.0 + 4);
    assert!(
        room.peers
            .iter()
            .all(|a| a.runner.world.config().share_opt_out_players.contains(&0)),
        "both host and guest must execute host's tick-boundary command after resuming"
    );
}

#[test]
fn lc004_disconnected_observer_can_be_dropped_without_ai_or_blocking_surrender() {
    let mut room = Room::connected(4);
    room.peers[0].net.set_spectator(PlayerId(3), true);
    room.until(0.0, |apps| apps[3].net.is_spectator(PlayerId(3)));
    room.launch(4004);
    room.advance_to(10);

    room.peers[3].net.disconnect_p2p();
    room.until(0.0, |apps| !apps[0].net.offline_roster_players().is_empty());
    assert!(
        room.peers[0].runner.can_drop_offline_mp,
        "host must be able to drop an offline observer"
    );

    // AI takeover must drop the offline observer without creating an AI combatant for them.
    room.peers[0].trigger_mp_ai_takeover_offline_peers();
    assert!(
        !room.peers[0].net.is_lobby_ai(PlayerId(3)),
        "offline observer must never be converted into an AI combatant"
    );
    room.until(SIM_STEP_SECS, |apps| {
        apps[0..3]
            .iter()
            .all(|a| !a.runner.paused && a.runner.world.tick().0 >= 25)
    });
}

#[test]
fn rc1852_rc3309_capacity_shrink_refused_below_active_roster() {
    let mut room = Room::new(1, "");
    room.peers[0].net.set_host_max_players(4);
    room.peers[0].net.add_lobby_ai().unwrap();
    room.peers[0].net.add_lobby_ai().unwrap();
    room.peers[0].net.assign_roster_two_teams();
    assert_eq!(room.peers[0].net.roster.len(), 3);

    room.peers[0].net.set_host_max_players(2);
    assert_eq!(
        room.peers[0].net.max_players, 4,
        "capacity shrink below active combatant count must be refused"
    );

    assert!(room.peers[0].try_host_start_multiplayer_match(&room.map.id, 1852));
    room.peers[0].update_simulation(SIM_STEP_SECS);
    assert!(
        room.peers[0].runner.world.player_unit_count(PlayerId(0)) > 0,
        "host starting units must never be overwritten"
    );
}
