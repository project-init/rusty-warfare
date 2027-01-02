//! Comprehensive headless verification & visual screenshot suite for `rw-client`.
//!
//! Covers:
//! - Box selection & double-click same-type selection on screen
//! - Control groups `0..=9` assign, recall, camera centering, and dead-unit pruning
//! - `0 ms` Smart-Pathing move + Loop 4 `RefineRoute` flank vs `Alt+RightClick` / double-right-click direct override
//! - Build placement terrain/resource validation (green neon valid vs hot magenta invalid)
//! - Sandbox live controls + atomic `HotReloadManager` error recovery (invalid TOML rollback without crash!)
//! - Deterministic `.rwr` Replay save/load, Play/Pause, `1x/2x/4x/8x` speed, scrub, restart, observer fog
//! - Serverless P2P Multiplayer Lobby (LAN beacon, Nostr Schnorr kind `30720`, Direct `rw1:` ticket BLAKE3 verification)
//! - Full workspace 49 `.tmx` maps + `mods/core` 91-unit discovery & procedural synth SFX verification
//! - 3 crisp `1280x720` composited `wgpu` + `egui-wgpu` cyberpunk client PNG screenshots

#![allow(clippy::cast_precision_loss)]

use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use rw_net::NetError;
use rw_render::{
    ExplosionKind, RenderBeam, RenderExplosion, RenderGhostRoute, RenderQuality, RenderThreatZone,
    render_snapshot_to_png,
};
use rw_sim::{SimCommand, ThreatSource, default_cyberpunk_registry, unit_ids};
use rw_types::{
    BiomeKind, CYBERPUNK_HUD, MatchConfig, P2pMode, PERF_BUDGETS, PlayerCommand, Rgba8, TeamId,
    TerrainKind, TilePos, WeaponVisualStyle,
};

use super::common;

use rw_client::{
    AiDifficulty, ClientPaths, ClientScreen, ClientSettings, CommandMode, GameModeKind,
    MIXER_SAMPLE_RATE_HZ, MapCatalog, MatchRunner, ModBridge, NetBridge, ReplayArchive, SfxCue,
    SmartPathBridge, SynthAudioEngine, TacticalToast, TimedGhostRoute, render_client_frame_to_png,
    resolve_unit_type, vec2_from_f32,
};

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .map_or_else(|| PathBuf::from("."), Path::to_path_buf)
}

fn screenshot_out_dir() -> PathBuf {
    if let Ok(env_dir) = std::env::var("RW_CLIENT_SCREENSHOT_DIR")
        && !env_dir.is_empty()
    {
        let dir = PathBuf::from(env_dir);
        if fs::create_dir_all(&dir).is_ok() {
            return dir;
        }
    }
    std::env::temp_dir()
}

fn verify_png_metrics(
    path: &Path,
    expected_w: u32,
    expected_h: u32,
) -> Result<(f64, usize, usize), Box<dyn std::error::Error>> {
    let file = File::open(path)?;
    let decoder = png::Decoder::new(std::io::BufReader::new(file));
    let mut reader = decoder.read_info()?;
    let buf_size = reader
        .output_buffer_size()
        .ok_or("missing PNG output buffer size")?;
    let mut buf = vec![0_u8; buf_size];
    let info = reader.next_frame(&mut buf)?;

    assert_eq!(info.width, expected_w);
    assert_eq!(info.height, expected_h);
    let pixels = &buf[..info.buffer_size()];
    assert_eq!(pixels.len(), (expected_w * expected_h * 4) as usize);

    let pixel_count = (expected_w * expected_h) as usize;
    let mut sum_luma = 0.0_f64;
    let mut sum_sq_luma = 0.0_f64;
    let mut neon_px = 0_usize;
    let mut dark_px = 0_usize;

    for chunk in pixels.as_chunks::<4>().0 {
        let r = f64::from(chunk[0]);
        let g = f64::from(chunk[1]);
        let b = f64::from(chunk[2]);
        let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        sum_luma += luma;
        sum_sq_luma += luma * luma;

        let max_c = chunk[0].max(chunk[1]).max(chunk[2]);
        let min_c = chunk[0].min(chunk[1]).min(chunk[2]);
        if max_c >= 145 && (max_c - min_c) >= 55 {
            neon_px += 1;
        }
        if luma < 80.0 {
            dark_px += 1;
        }
    }

    let mean = sum_luma / pixel_count as f64;
    let variance = (sum_sq_luma / pixel_count as f64 - mean * mean).max(0.0);
    Ok((variance.sqrt(), neon_px, dark_px))
}

#[test]
fn box_select_and_double_click_select_same_type_on_screen() {
    let map = rw_client::adapters::build_tactical_arena(
        "test_arena",
        "Test Arena",
        BiomeKind::NeonRidge,
        64,
        64,
        2,
    );
    let reg = Arc::new(default_cyberpunk_registry());
    let cfg = MatchConfig::default_skirmish(101, "test_arena");
    let mut runner = MatchRunner::start_match(
        &map,
        reg,
        cfg,
        GameModeKind::Skirmish,
        RenderQuality::High,
        true,
        false,
    );
    let mut audio = SynthAudioEngine::default();
    runner.input.camera.center = [32.0, 32.0];
    runner.input.camera.zoom = 20.0;

    // Spawn 2 tanks + 1 heavy tank on screen, and 1 tank far off-screen
    let t1 = runner
        .world
        .spawn_unit(TeamId(0), unit_ids::TANK, vec2_from_f32([28.0, 32.0]))
        .expect("spawn tank 1");
    let t2 = runner
        .world
        .spawn_unit(TeamId(0), unit_ids::TANK, vec2_from_f32([34.0, 32.0]))
        .expect("spawn tank 2");
    let h1 = runner
        .world
        .spawn_unit(TeamId(0), unit_ids::HEAVY_TANK, vec2_from_f32([31.0, 34.0]))
        .expect("spawn heavy tank");
    let offscreen_tank = runner
        .world
        .spawn_unit(TeamId(0), unit_ids::TANK, vec2_from_f32([62.0, 62.0]))
        .expect("spawn offscreen tank");

    // 1. Box select over [26..36, 30..36] -> selects t1, t2, h1 (3 mobile units)
    let picked =
        runner
            .input
            .finish_box_select(&runner.world, [26.0, 30.0, 36.0, 36.0], false, &mut audio);
    assert_eq!(picked, 3);
    assert!(runner.input.selected.contains(&t1));
    assert!(runner.input.selected.contains(&t2));
    assert!(runner.input.selected.contains(&h1));
    assert!(!runner.input.selected.contains(&offscreen_tank));

    // 2. Double-click on t1 -> selects ALL friendly TANKs visible on screen (t1 & t2, NOT h1, NOT offscreen_tank)
    let viewport = [1280.0, 720.0];
    runner.input.left_click_select(
        &runner.world,
        [28.0, 32.0],
        viewport,
        false,
        1.0,
        &mut audio,
    );
    assert_eq!(runner.input.selected.len(), 1);
    assert!(runner.input.selected.contains(&t1));

    runner.input.left_click_select(
        &runner.world,
        [28.0, 32.0],
        viewport,
        false,
        1.2,
        &mut audio,
    );
    assert!(runner.input.selected.contains(&t1));
    assert!(runner.input.selected.contains(&t2));
    assert!(!runner.input.selected.contains(&h1));
    assert!(!runner.input.selected.contains(&offscreen_tank));
}

#[test]
fn control_groups_0_to_9_assign_recall_and_prune_dead() {
    let map = rw_client::adapters::build_tactical_arena(
        "cg_arena",
        "Control Group Arena",
        BiomeKind::NeonRidge,
        64,
        64,
        2,
    );
    let reg = Arc::new(default_cyberpunk_registry());
    let cfg = MatchConfig::default_skirmish(202, "cg_arena");
    let mut runner = MatchRunner::start_match(
        &map,
        reg,
        cfg,
        GameModeKind::Skirmish,
        RenderQuality::High,
        true,
        false,
    );

    let mut spawned = Vec::new();
    for i in 0..10 {
        let u = runner
            .world
            .spawn_unit(
                TeamId(0),
                unit_ids::TANK,
                vec2_from_f32([20.0 + i as f32 * 2.0, 24.0]),
            )
            .expect("spawn unit for group");
        spawned.push(u);
        runner.input.selected.clear();
        runner.input.selected.insert(u);
        runner.input.assign_control_group(i);
    }

    for (slot, &unit_id) in spawned.iter().enumerate() {
        let count = runner.input.recall_control_group(slot, &runner.world, true);
        assert_eq!(count, 1);
        assert!(runner.input.selected.contains(&unit_id));
    }

    // Destroy group 3's unit and ensure recall prunes it cleanly and clears the selection
    // when recalling the now-empty group.
    let doomed = spawned[3];
    let _ = runner
        .world
        .step(&[SimCommand::SandboxDestroyUnit { unit: doomed }]);
    let after_destroy = runner.input.recall_control_group(3, &runner.world, false);
    assert_eq!(after_destroy, 0);
    assert_eq!(
        runner.input.control_groups[3].len(),
        0,
        "Destroyed unit must be pruned from control group 3"
    );
    assert!(
        runner.input.selected.is_empty(),
        "Recalling an empty control group must clear existing selection"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn alt_right_click_direct_override_vs_smart_move_flank() {
    let map = rw_client::adapters::build_tactical_arena(
        "flank_arena",
        "Flank Arena",
        BiomeKind::NeonRidge,
        64,
        64,
        2,
    );
    let reg = Arc::new(default_cyberpunk_registry());
    let cfg = MatchConfig::default_skirmish(303, "flank_arena");
    let mut runner = MatchRunner::start_match(
        &map,
        reg,
        cfg,
        GameModeKind::Skirmish,
        RenderQuality::High,
        true,
        false,
    );
    let mut path_bridge = SmartPathBridge::new(true, false);
    let mut audio = SynthAudioEngine::default();

    // Place friendly Air Gunship on the left and stamp a lethal enemy AA killzone right in the middle
    let gunship = runner
        .world
        .spawn_unit(TeamId(0), unit_ids::GUNSHIP, vec2_from_f32([14.0, 32.0]))
        .expect("spawn gunship");
    runner.world.pathing_mut().update_danger_map(
        TeamId(0),
        &[ThreatSource {
            pos: TilePos::new(32, 32),
            radius_tiles: 8,
            ground_dps: 40,
            naval_dps: 0,
            air_dps: 220,
        }],
        &[],
    );

    runner.input.selected.clear();
    runner.input.selected.insert(gunship);

    // 1. Normal right-click across AA killzone -> 0ms MoveSquad + Loop 4 RefineRoute + Ghost Flank!
    let smart_report = runner.input.right_click_order(
        &mut runner.world,
        &mut path_bridge,
        [50.0, 32.0],
        false,
        false,
        10.0,
        &mut audio,
    );
    assert!(!smart_report.forced_direct);
    assert!(
        smart_report
            .commands
            .iter()
            .any(|c| matches!(c, SimCommand::MoveSquad { .. })),
        "0ms optimistic MoveSquad must always be dispatched immediately"
    );
    runner.enqueue_commands(smart_report.commands);
    for _ in 0..40 {
        if !runner.input.active_ghost_routes.is_empty() {
            break;
        }
        runner.advance(
            1.0 / 60.0,
            RenderQuality::High,
            &mut path_bridge,
            &mut audio,
        );
    }
    assert_ne!(
        runner.input.active_ghost_routes.len(),
        0,
        "expected Loop 4 flank refinement + ghost route across AA killzone"
    );

    // 2. Alt+RightClick -> force_direct = true bypasses smart flank completely!
    let direct_report = runner.input.right_click_order(
        &mut runner.world,
        &mut path_bridge,
        [50.0, 32.0],
        false,
        true,
        12.0,
        &mut audio,
    );
    assert!(direct_report.forced_direct);
    assert!(!direct_report.route_refined);
    assert!(
        !direct_report
            .commands
            .iter()
            .any(|c| matches!(c, SimCommand::RefineRoute { .. }))
    );

    // 3. When double_click_attack_move is disabled, a double right-click forces a direct move.
    runner.input.double_click_attack_move = false;
    let _first = runner.input.right_click_order(
        &mut runner.world,
        &mut path_bridge,
        [48.0, 32.0],
        false,
        false,
        20.0,
        &mut audio,
    );
    let second = runner.input.right_click_order(
        &mut runner.world,
        &mut path_bridge,
        [48.25, 32.0],
        false,
        false,
        20.18,
        &mut audio,
    );
    assert!(second.forced_direct);
    assert!(!second.route_refined);
}

#[test]
fn build_placement_validation_green_valid_vs_magenta_invalid() {
    let mut map = rw_client::adapters::build_tactical_arena(
        "build_arena",
        "Build Arena",
        BiomeKind::NeonRidge,
        32,
        32,
        2,
    );
    map.map
        .set_tile(TilePos::new(10, 10), TerrainKind::ResourceNode);
    for y in 7..=13 {
        for x in 12..=19 {
            if map.map.tile_at(TilePos::new(x, y)) == Some(TerrainKind::ResourceNode) {
                map.map
                    .set_tile(TilePos::new(x, y), TerrainKind::IndustrialFloor);
            }
        }
    }
    map.map
        .set_tile(TilePos::new(12, 10), TerrainKind::IndustrialFloor);
    map.map
        .set_tile(TilePos::new(14, 10), TerrainKind::DeepWater);

    let reg = Arc::new(default_cyberpunk_registry());
    let cfg = MatchConfig::default_skirmish(404, "build_arena");
    let mut runner = MatchRunner::start_match(
        &map,
        reg,
        cfg,
        GameModeKind::Skirmish,
        RenderQuality::High,
        true,
        false,
    );
    let mut audio = SynthAudioEngine::default();
    let builder = runner
        .world
        .spawn_unit(TeamId(0), unit_ids::BUILDER, vec2_from_f32([11.0, 11.0]))
        .expect("spawn builder");
    runner.input.selected.clear();
    runner.input.selected.insert(builder);

    // Extractor requires ResourceNode -> valid at (10,10), snaps within RW 3-tile radius at (12,10),
    // and is invalid outside the 3-tile snap radius at (15,10).
    runner.input.mode = CommandMode::BuildPlacement(unit_ids::EXTRACTOR_T1);
    runner.input.update_build_ghost(&runner.world, [10.5, 10.5]);
    assert!(runner.input.build_ghost.is_some_and(|g| g.valid));

    runner.input.update_build_ghost(&runner.world, [12.5, 10.5]);
    assert!(
        runner
            .input
            .build_ghost
            .is_some_and(|g| g.valid && g.tile == TilePos::new(10, 10))
    );

    runner.input.update_build_ghost(&runner.world, [15.5, 10.5]);
    assert!(runner.input.build_ghost.is_some_and(|g| !g.valid));
    let invalid_cmds =
        runner
            .input
            .confirm_modal_command(&runner.world, [15.5, 10.5], false, &mut audio);
    assert_eq!(invalid_cmds.len(), 0);
    assert_eq!(audio.last_cue, Some(SfxCue::ErrorAlert));

    let valid_cmds =
        runner
            .input
            .confirm_modal_command(&runner.world, [10.5, 10.5], false, &mut audio);
    assert_eq!(valid_cmds.len(), 1);
    assert!(matches!(
        valid_cmds[0],
        SimCommand::Player {
            command: PlayerCommand::BuildStructure {
                structure_type: unit_ids::EXTRACTOR_T1,
                ..
            },
            ..
        }
    ));

    // Land Factory invalid on DeepWater (14,10), valid on IndustrialFloor (12,10)
    runner.input.mode = CommandMode::BuildPlacement(unit_ids::LAND_FACTORY);
    runner.input.update_build_ghost(&runner.world, [14.5, 10.5]);
    assert!(runner.input.build_ghost.is_some_and(|g| !g.valid));
    runner.input.update_build_ghost(&runner.world, [12.5, 10.5]);
    assert!(runner.input.build_ghost.is_some_and(|g| g.valid));
}

#[test]
fn sandbox_hot_reload_error_recovery_and_live_controls() {
    let tmp_guard = crate::common::TempDataDir::new("hot_reload_test");
    let tmp = tmp_guard.path().to_path_buf();
    let mod_dir = tmp.join("cyber_demo");
    fs::create_dir_all(mod_dir.join("data/units")).expect("create tmp mod dir");

    let valid_manifest = r#"
id = "cyber_demo"
name = "Cyber Demo Mod"
version = "1.0.0"
"#;
    let valid_unit = r##"
[[units]]
code_name = "neon_strider"
display_name = "Neon Strider"
move_domain = "land"
max_hp = 500
cost_credits = 600
build_time_seconds = 10.0
move_speed = 2.0
turn_rate_deg_per_sec = 180.0
radius = 0.8
sight_range = 14.0
[units.visual]
silhouette = "WalkerMech"
primary_gunmetal = "#161B26"
secondary_plate = "#273142"
neon_accent = "#00E5FF"
emissive_intensity = 1.0
trail_style = "SlagSpark"
strategic_icon = "Tank"
scale = 1.0
"##;
    fs::write(mod_dir.join("mod.toml"), valid_manifest).expect("write manifest");
    fs::write(mod_dir.join("data/units/strider.toml"), valid_unit).expect("write unit");

    let mut mods = ModBridge::load_from_dir(&tmp);
    let good_hash = mods.registry_hash();
    assert_eq!(mods.active_registry().units.len(), 1);

    // Corrupt TOML syntax -> hot_reload MUST NOT panic and MUST roll back to good_hash!
    fs::write(
        mod_dir.join("data/units/strider.toml"),
        "[[units]]\ncode_name = INVALID_TOML_SYNTAX [[[",
    )
    .expect("write broken unit");
    let err_banner = mods.hot_reload();
    assert!(!err_banner.ok, "invalid TOML must produce ok=false banner");
    assert!(err_banner.message.contains("ROLLED BACK"));
    assert_eq!(
        mods.registry_hash(),
        good_hash,
        "last-good registry hash must remain intact after rollback"
    );

    // Fix TOML with buffed HP -> hot_reload succeeds and updates BLAKE3 hash!
    fs::write(
        mod_dir.join("data/units/strider.toml"),
        valid_unit.replace("max_hp = 500", "max_hp = 750"),
    )
    .expect("write fixed unit");
    let ok_banner = mods.hot_reload();
    assert!(
        ok_banner.ok,
        "fixed TOML should reload cleanly: {ok_banner:?}"
    );
    assert_ne!(mods.registry_hash(), good_hash);

    // Export rusty_warfare.d.luau typedefs
    let typedef_path = tmp.join("rusty_warfare.d.luau");
    let export_banner = mods.export_luau_typedefs(&typedef_path);
    assert!(export_banner.ok);
    assert!(typedef_path.is_file());

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn replay_speed_pause_scrub_restart_and_rwr_roundtrip() {
    let map = rw_client::adapters::build_tactical_arena(
        "replay_arena",
        "Replay Arena",
        BiomeKind::NeonRidge,
        64,
        64,
        2,
    );
    let reg = Arc::new(default_cyberpunk_registry());
    let archive = ReplayArchive::sample_demo(&map.id, map.biome, &reg);

    let tmp_guard = crate::common::TempDataDir::new("replay_test");
    let tmp_rwr = tmp_guard.path().join("replay_test.rwr");
    archive.save_to_path(&tmp_rwr).expect("save .rwr file");
    let loaded = ReplayArchive::load_from_path(&tmp_rwr).expect("load .rwr file");
    assert_eq!(loaded.seed, archive.seed);
    assert_eq!(loaded.total_ticks, archive.total_ticks);

    let mut runner = MatchRunner::start_replay(&map, reg, loaded, RenderQuality::High);
    let mut path_bridge = SmartPathBridge::new(true, false);
    let mut audio = SynthAudioEngine::default();

    // Pause stops tick advancement
    runner.replay.toggle_pause();
    assert!(runner.replay.paused);
    let tick_before = runner.world.tick();
    runner.advance(0.1, RenderQuality::High, &mut path_bridge, &mut audio);
    assert_eq!(runner.world.tick(), tick_before);

    // Unpause at 4x speed advances faster than 1x
    runner.replay.toggle_pause();
    runner.replay.set_speed(4);
    assert_eq!(runner.replay.speed_multiplier, 4);
    runner.advance(0.05, RenderQuality::High, &mut path_bridge, &mut audio);
    assert!(runner.world.tick().0 > tick_before.0);

    // Scrub forward to tick 180, then scrub backward to tick 45, then restart to 0
    runner.scrub_replay_to_tick(180, RenderQuality::High);
    assert_eq!(runner.world.tick().0, 180);
    runner.scrub_replay_to_tick(45, RenderQuality::High);
    assert_eq!(runner.world.tick().0, 45);
    runner.restart_replay(RenderQuality::High);
    assert_eq!(runner.world.tick().0, 0);

    // Observer fog toggle flips live snapshot fog visibility
    runner.replay.observer_reveal_fog = false;
    runner.refresh_snapshot_now(RenderQuality::High);
    assert!(runner.curr_snapshot.fog.is_some());
    runner.replay.observer_reveal_fog = true;
    runner.refresh_snapshot_now(RenderQuality::High);
    assert!(runner.curr_snapshot.fog.is_none());
}

#[test]
fn serverless_multiplayer_lobby_lan_nostr_and_rw1_ticket_verification() {
    let map = rw_client::adapters::build_tactical_arena(
        "p2p_arena",
        "P2P Arena",
        BiomeKind::DarkArchipelago,
        64,
        64,
        4,
    );
    let local_mod_hash = *blake3::hash(b"rw-core-mod-v1").as_bytes();
    let other_mod_hash = *blake3::hash(b"rw-mod-different-v2").as_bytes();

    let mut net = NetBridge::new(Vec::new(), &map, local_mod_hash);
    // Real discovery starts empty until LAN beacons or Nostr kind 30720 events are received
    assert_eq!(net.lan_lobbies.len(), 0);
    assert_eq!(net.nostr_lobbies.len(), 0);

    // Host across all 3 serverless modes (LAN beacon, Nostr kind 30720 Schnorr, Direct rw1: ticket)
    let lan_rw1 = net
        .host_room(P2pMode::LanDiscovery, &map, local_mod_hash)
        .expect("host LAN room");
    assert!(lan_rw1.starts_with("rw1:"));
    assert!(net.status_message.contains("LAN"));

    let nostr_rw1 = net
        .host_room(P2pMode::NostrP2p, &map, local_mod_hash)
        .expect("host Nostr room");
    assert!(nostr_rw1.starts_with("rw1:"));
    assert!(nostr_rw1.len() > 20);

    let direct_rw1 = net
        .host_room(P2pMode::DirectTicket, &map, local_mod_hash)
        .expect("host DirectTicket room");
    assert!(direct_rw1.starts_with("rw1:"));

    // Matching BLAKE3 mod & map hashes verify cleanly
    let _decoded = net
        .inspect_and_verify_ticket(&direct_rw1, map.content_hash, local_mod_hash)
        .expect("decode valid ticket");
    assert!(matches!(net.inspected_ticket, Some((_, Ok(())))));

    // Mismatched mod BLAKE3 hash is caught cleanly!
    let _decoded_bad = net
        .inspect_and_verify_ticket(&direct_rw1, map.content_hash, other_mod_hash)
        .expect("decode mismatched ticket");
    assert!(matches!(
        net.inspected_ticket,
        Some((_, Err(NetError::ModRegistryMismatch { .. })))
    ));

    // Real loopback QUIC P2P handshake & lockstep turn exchange between 2 peers!
    let mut client_net = NetBridge::new(Vec::new(), &map, local_mod_hash);
    client_net
        .connect_to_ticket(
            &direct_rw1,
            map.content_hash,
            local_mod_hash,
            std::time::Duration::from_secs(3),
        )
        .expect("connect peer over real QUIC loopback");

    for _ in 0..80 {
        net.poll_network_events();
        client_net.poll_network_events();
        if net.is_p2p_connected() && client_net.is_p2p_connected() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(net.is_p2p_connected(), "host must accept QUIC peer");
    assert!(
        client_net.is_p2p_connected(),
        "client must connect over QUIC"
    );

    let t0 = rw_types::Tick(0);
    net.send_local_lockstep_turn(t0, Vec::new(), None);
    client_net.send_local_lockstep_turn(t0, Vec::new(), None);
    let mut host_got = None;
    let mut client_got = None;
    for _ in 0..80 {
        net.poll_network_events();
        client_net.poll_network_events();
        if host_got.is_none() {
            host_got = net
                .try_pop_ready_lockstep_commands(t0)
                .expect("host lockstep pop");
        }
        if client_got.is_none() {
            client_got = client_net
                .try_pop_ready_lockstep_commands(t0)
                .expect("client lockstep pop");
        }
        if host_got.is_some() && client_got.is_some() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(
        host_got.is_some() && client_got.is_some(),
        "both peers must exchange and pop lockstep turn 0 over live QUIC"
    );
}

#[test]
fn live_client_wires_luau_hooks_native_ai_replay_and_hot_reload() {
    let root = workspace_root();
    let (mut app, tmp_data) = common::isolated_client_app("client_test");
    app.maps = MapCatalog::load_from_dir(root.join("maps"));
    // The shipping pack subscribes to ability events. Install a real periodic
    // subscriber in an isolated pack for this tick-dispatch integration test.
    let mods = tmp_data.path().join("mods");
    copy_dir_recursive_for_test(&root.join("mods/core"), &mods.join("core")).expect("stage pack");
    let script = mods.join("core/scripts/core_abilities.luau");
    let mut content = fs::read_to_string(&script).expect("read script");
    content.push_str("\nrw.on_tick(1, function(_, event) rw.state.last_tick = event.tick end)\n");
    fs::write(script, content).expect("install tick subscriber");
    app.mods = ModBridge::load_from_dir(&mods);

    assert!(app.path_bridge.enable_human_smart_pathing);
    app.launch_skirmish(false);
    assert_eq!(app.screen, ClientScreen::InGame);
    assert!(
        app.runner.mod_sink.is_some(),
        "live match must attach ClientModSink for mods/core/scripts/*.luau"
    );
    assert!(
        !app.runner.ai_commanders.is_empty(),
        "skirmish must attach AiCommander for AI opponent slot(s)"
    );

    // Step 120 ticks (~2 seconds) executing Luau hooks, Native AI Loops 1-3, and ReplayRecorder
    for _ in 0..120 {
        app.runner.advance_with_net(
            1.0 / 60.0,
            RenderQuality::High,
            &mut app.path_bridge,
            &mut app.audio,
            Some(&mut app.net),
        );
    }
    assert!(
        app.runner
            .ai_commanders
            .iter()
            .any(|c| c.directive().updated_tick.0 > 0)
    );
    assert!(app.runner.world.tick().0 >= 100);
    assert!(
        app.runner
            .perf
            .mod_profiler
            .iter()
            .any(|(_, st)| st.hook_calls > 0),
        "Luau on_tick hooks must execute during live match stepping: {:?}",
        app.runner.perf.mod_profiler
    );

    // Save real recorded .rwr replay and reload it cleanly
    let tmp_rwr = std::env::temp_dir().join(format!(
        "rw_client_live_recorded_{}.rwr",
        std::process::id()
    ));
    let save_result = app.runner.save_replay_to_path(&tmp_rwr);
    assert!(
        save_result.is_ok(),
        "live .rwr save failed: {save_result:?}"
    );
    let reloaded = ReplayArchive::load_from_path(&tmp_rwr).expect("reload saved .rwr");
    let _ = fs::remove_file(&tmp_rwr);
    assert!(reloaded.total_ticks >= 100);
    assert_eq!(reloaded.seed, app.runner.world.config().seed);

    // Trigger hot reload and confirm running world stays valid and synced
    app.trigger_mod_hot_reload();
    assert_eq!(
        app.runner.world.registry().content_hash,
        app.mods.registry_hash()
    );
}

#[test]
fn real_48_maps_and_mods_core_discovered_and_synth_audio_fallback() {
    let root = workspace_root();
    let maps = MapCatalog::load_from_dir(root.join("maps"));
    assert_eq!(
        maps.entries.len(),
        70,
        "expected all 70 playable .tmx maps in maps/ (48 skirmish + 5 survival + 7 challenge + 10 campaign), found {}",
        maps.entries.len()
    );

    let mods = ModBridge::load_from_dir(root.join("mods"));
    let reg = mods.active_registry();
    assert_eq!(
        reg.units.len(),
        121,
        "expected mods/core to load all 121 verified vanilla units/buildings/sandbox prototypes, found {}",
        reg.units.len()
    );
    assert!(reg.verify_hash());

    // Procedural cyberpunk synth SFX works silently without an audio device
    let mut audio = SynthAudioEngine::default();
    let pcm = audio.synthesize_pcm(SfxCue::SmartFlankChime);
    assert!(pcm.len() > 1_000);
    assert!(pcm.iter().any(|&s| s.abs() > 0.1));
    audio.trigger(SfxCue::UiClick);
    assert_eq!(audio.played_cues, 1);
}

#[test]
#[allow(clippy::too_many_lines)]
fn generate_three_cyberpunk_client_screenshots() {
    let root = workspace_root();
    let out_dir = screenshot_out_dir();

    // Load real 49 maps and real mods/core!
    let maps = MapCatalog::load_from_dir(root.join("maps"));
    let mods = ModBridge::load_from_dir(root.join("mods"));
    let reg = mods.active_registry();

    // =========================================================================
    // SCREENSHOT 1: Active Cyberpunk Skirmish Battle + Full PC RTS HUD
    // =========================================================================
    let (mut app1, _tmp_data1) = common::isolated_client_app("client_shot1");
    app1.maps = maps.clone();
    app1.mods = ModBridge::load_from_dir(root.join("mods"));

    let dual_idx = app1
        .maps
        .entries
        .iter()
        .position(|m| m.id == "dual_ridge")
        .unwrap_or(0);
    app1.skirmish.selected_map_idx = dual_idx;
    app1.launch_skirmish(false);

    // Stage an exciting mid-game cyberpunk clash near the central ridge with turrets,
    // shields, railgun beams, fog-of-war edge, AND a glowing Smart-Path flank ghost route!
    let cx = f32::from(app1.runner.world.map().width) * 0.5;
    let cy = f32::from(app1.runner.world.map().height) * 0.5;
    app1.runner.input.camera.center = [cx, cy];
    app1.runner.input.camera.zoom = 26.0;

    let heavy_tank = resolve_unit_type(&reg, &["heavy_tank"], unit_ids::HEAVY_TANK);
    let tank = resolve_unit_type(&reg, &["tank"], unit_ids::TANK);
    let spider = resolve_unit_type(
        &reg,
        &["experimental_spider", "basic_mech"],
        unit_ids::AMPHIBIOUS_MECH,
    );
    let gunship = resolve_unit_type(&reg, &["gunship", "light_gunship"], unit_ids::GUNSHIP);
    let aa_turret = common::require_unit_type(&reg, &["aa_turret_t2", "aa_turret_t1"]);
    let extractor = resolve_unit_type(
        &reg,
        &["extractor_t2", "extractor_t1"],
        unit_ids::EXTRACTOR_T1,
    );
    let exp_tank = resolve_unit_type(
        &reg,
        &["experimental_tank", "heavy_tank"],
        unit_ids::HEAVY_TANK,
    );

    let u1 = app1
        .runner
        .world
        .spawn_unit(TeamId(0), heavy_tank, vec2_from_f32([cx - 8.5, cy - 1.5]))
        .expect("spawn cyan heavy");
    let u2 = app1
        .runner
        .world
        .spawn_unit(TeamId(0), tank, vec2_from_f32([cx - 9.5, cy + 1.8]))
        .expect("spawn cyan tank");
    let u3 = app1
        .runner
        .world
        .spawn_unit(TeamId(0), spider, vec2_from_f32([cx - 6.0, cy + 3.0]))
        .expect("spawn cyan spider");
    let u4 = app1
        .runner
        .world
        .spawn_unit(TeamId(0), gunship, vec2_from_f32([cx - 7.0, cy - 4.8]))
        .expect("spawn cyan gunship");
    let _ =
        app1.runner
            .world
            .spawn_unit(TeamId(0), extractor, vec2_from_f32([cx - 14.0, cy - 3.5]));

    // Enemy Magenta AA Bastion + Heavy Armor + Experimental Titan
    let _ = app1
        .runner
        .world
        .spawn_unit(TeamId(1), aa_turret, vec2_from_f32([cx + 2.0, cy - 1.0]));
    let _ =
        app1.runner
            .world
            .spawn_unit(TeamId(1), heavy_tank, vec2_from_f32([cx + 6.5, cy + 1.5]));
    let _ = app1
        .runner
        .world
        .spawn_unit(TeamId(1), exp_tank, vec2_from_f32([cx + 9.2, cy - 2.0]));

    app1.runner.input.selected.clear();
    app1.runner.input.selected.insert(u1);
    app1.runner.input.selected.insert(u2);
    app1.runner.input.selected.insert(u3);
    app1.runner.input.selected.insert(u4);

    // Add Smart-Pathing neon flank ghost route curving safely north around the AA killzone!
    app1.runner.input.active_ghost_routes.push(TimedGhostRoute {
        order_id: rw_types::OrderId(77),
        route: RenderGhostRoute {
            waypoints: vec![
                [cx - 7.0, cy - 4.8],
                [cx - 2.5, cy - 7.8],
                [cx + 4.0, cy - 8.2],
                [cx + 9.5, cy - 5.2],
                [cx + 12.0, cy - 1.5],
            ],
            is_flank: true,
            confidence: 0.91,
            color: CYBERPUNK_HUD.accent_cyan,
            threat_rings: vec![RenderThreatZone {
                center: [cx + 2.0, cy - 1.0],
                radius: 4.8,
                severity: 0.9,
                is_anti_air: true,
                color: CYBERPUNK_HUD.accent_magenta,
            }],
        },
        ttl_secs: 6.0,
    });
    app1.runner.input.toast = Some(TacticalToast {
        text: String::from("SMART FLANK: avoiding AA zone (conf 0.91)"),
        is_smart_flank: true,
        ttl_secs: 5.0,
    });
    for _ in 0..4 {
        app1.runner.step_single_tick(RenderQuality::High);
    }
    app1.runner.refresh_snapshot_now(RenderQuality::High);
    app1.runner.curr_snapshot.beams.push(RenderBeam {
        start: [cx - 8.0, cy - 1.5],
        end: [cx + 2.0, cy - 1.0],
        width: 0.28,
        style: WeaponVisualStyle::RailgunSlug,
        neon_glow: CYBERPUNK_HUD.accent_cyan,
        core_color: Rgba8::from_rgb(0xFF, 0xFF, 0xFF),
        intensity: 1.0,
        is_laser_defense: false,
    });
    app1.runner.curr_snapshot.beams.push(RenderBeam {
        start: [cx + 6.5, cy + 1.5],
        end: [cx - 6.0, cy + 3.0],
        width: 0.24,
        style: WeaponVisualStyle::IonArc,
        neon_glow: CYBERPUNK_HUD.accent_magenta,
        core_color: Rgba8::from_rgb(0xFF, 0xFF, 0xFF),
        intensity: 0.95,
        is_laser_defense: false,
    });
    app1.runner.curr_snapshot.explosions.push(RenderExplosion {
        pos: [cx + 2.0, cy - 1.0],
        radius: 2.6,
        progress: 0.35,
        kind: ExplosionKind::Standard,
        primary_color: CYBERPUNK_HUD.accent_amber,
        core_color: Rgba8::from_rgb(0xFF, 0xFF, 0xFF),
    });

    let png1 = out_dir.join("client_01_skirmish_battle_hud.png");
    let stats1 =
        render_client_frame_to_png(&mut app1, 1280, 720, &png1).expect("render screenshot 1");
    assert!(stats1.draw_calls <= PERF_BUDGETS.max_draw_calls_per_frame);
    let (std1, neon1, dark1) = verify_png_metrics(&png1, 1280, 720).expect("decode png1");
    assert!(std1 > 15.0, "png1 contrast too low: {std1}");
    assert!(neon1 > 4_000, "png1 neon pixels too low: {neon1}");
    assert!(dark1 > 200_000, "png1 dark pixels too low: {dark1}");

    // =========================================================================
    // SCREENSHOT 2: Strategic Zoom Tactical View on Real 49-Map (`four_atolls.tmx`)
    // =========================================================================
    let (mut app2, _tmp_data2) = common::isolated_client_app("client_shot2");
    app2.maps = maps.clone();
    app2.mods = ModBridge::load_from_dir(root.join("mods"));
    let atolls_idx = app2
        .maps
        .entries
        .iter()
        .position(|m| m.id == "four_atolls")
        .unwrap_or(0);
    app2.skirmish.selected_map_idx = atolls_idx;
    app2.skirmish.resize_slots(4);
    for s in &mut app2.skirmish.slots {
        s.kind = rw_client::SlotKind::Ai;
    }
    app2.skirmish.slots[0].kind = rw_client::SlotKind::Human;
    app2.skirmish.fog_mode = rw_client::FogMode::None;
    app2.launch_skirmish(false);

    // Zoom all the way out into Strategic Zoom (zoom = 4.6 px/tile -> strategic_blend = 1.0!)
    let mw2 = f32::from(app2.runner.world.map().width);
    let mh2 = f32::from(app2.runner.world.map().height);
    app2.runner.input.camera.center = [mw2 * 0.5, mh2 * 0.5];
    app2.runner.input.camera.zoom = 4.6;
    app2.runner.input.show_profiler_overlay = true;

    let battleship =
        resolve_unit_type(&reg, &["battleship", "gun_boat"], unit_ids::NAVAL_DESTROYER);
    let bomber = resolve_unit_type(&reg, &["bomber", "heavy_interceptor"], unit_ids::GUNSHIP);
    let sub = resolve_unit_type(&reg, &["attack_submarine"], unit_ids::SUBMARINE);
    let hover = resolve_unit_type(&reg, &["hovertank"], unit_ids::HOVER_TANK);

    // Populate fleets & squadrons across all 4 quadrants + center atoll!
    for i in 0..8 {
        let off = i as f32 * 4.0;
        let _ = app2.runner.world.spawn_unit(
            TeamId(0),
            if i % 2 == 0 { battleship } else { bomber },
            vec2_from_f32([48.0 + off, 52.0 + (i % 3) as f32 * 5.0]),
        );
        let _ = app2.runner.world.spawn_unit(
            TeamId(1),
            if i % 2 == 0 { heavy_tank } else { sub },
            vec2_from_f32([118.0 - off, 54.0 + (i % 3) as f32 * 5.0]),
        );
        let _ = app2.runner.world.spawn_unit(
            TeamId(2),
            if i % 2 == 0 { hover } else { spider },
            vec2_from_f32([114.0 - off, 118.0 - (i % 3) as f32 * 5.0]),
        );
        let _ = app2.runner.world.spawn_unit(
            TeamId(3),
            if i % 2 == 0 { tank } else { gunship },
            vec2_from_f32([52.0 + off, 116.0 - (i % 3) as f32 * 5.0]),
        );
    }
    app2.runner.refresh_snapshot_now(RenderQuality::High);
    assert!(
        app2.runner.input.camera.strategic_blend() >= 0.99,
        "camera zoom 4.6 must engage full Strategic Zoom icons"
    );

    let png2 = out_dir.join("client_02_strategic_zoom_tactical.png");
    let stats2 =
        render_client_frame_to_png(&mut app2, 1280, 720, &png2).expect("render screenshot 2");
    assert!(stats2.draw_calls <= PERF_BUDGETS.max_draw_calls_per_frame);
    let (std2, neon2, dark2) = verify_png_metrics(&png2, 1280, 720).expect("decode png2");
    assert!(std2 > 14.0, "png2 contrast too low: {std2}");
    assert!(neon2 > 3_500, "png2 neon pixels too low: {neon2}");
    assert!(dark2 > 200_000, "png2 dark pixels too low: {dark2}");

    // =========================================================================
    // SCREENSHOT 3: Sandbox Arena & Multi-Biome (`volcanic_caldera.tmx` SlagCaldera)
    // =========================================================================
    let (mut app3, _tmp_data3) = common::isolated_client_app("client_shot3");
    app3.maps = maps;
    app3.mods = ModBridge::load_from_dir(root.join("mods"));
    let caldera_idx = app3
        .maps
        .entries
        .iter()
        .position(|m| m.id == "volcanic_caldera")
        .unwrap_or(0);
    app3.skirmish.selected_map_idx = caldera_idx;
    app3.launch_skirmish(true);
    assert_eq!(app3.screen, ClientScreen::InGame);
    assert_eq!(app3.runner.mode, GameModeKind::Sandbox);

    let cx3 = f32::from(app3.runner.world.map().width) * 0.5;
    let cy3 = f32::from(app3.runner.world.map().height) * 0.5;
    app3.runner.input.camera.center = [cx3, cy3];
    app3.runner.input.camera.zoom = 20.0;
    app3.runner.sandbox.instant_build = true;

    // Spawn multi-faction sandbox test units around the geothermal caldera core
    for (team_i, (ox, oy)) in [
        (0_u8, (-8.0_f32, -6.0_f32)),
        (1, (8.0, -6.0)),
        (2, (8.0, 6.0)),
        (3, (-8.0, 6.0)),
    ] {
        let _ = app3.runner.world.spawn_unit(
            TeamId(team_i),
            exp_tank,
            vec2_from_f32([cx3 + ox, cy3 + oy]),
        );
        let _ = app3.runner.world.spawn_unit(
            TeamId(team_i),
            spider,
            vec2_from_f32([cx3 + ox * 0.65, cy3 + oy * 0.65]),
        );
        let _ = app3.runner.world.spawn_unit(
            TeamId(team_i),
            gunship,
            vec2_from_f32([cx3 + ox * 1.15, cy3 + oy * 0.45]),
        );
    }
    app3.runner.refresh_snapshot_now(RenderQuality::High);
    app3.runner.curr_snapshot.explosions.push(RenderExplosion {
        pos: [cx3, cy3],
        radius: 6.5,
        progress: 0.4,
        kind: ExplosionKind::NukeShockwave,
        primary_color: CYBERPUNK_HUD.accent_magenta,
        core_color: CYBERPUNK_HUD.accent_amber,
    });

    let png3 = out_dir.join("client_03_sandbox_slag_caldera.png");
    let stats3 =
        render_client_frame_to_png(&mut app3, 1280, 720, &png3).expect("render screenshot 3");
    assert!(stats3.draw_calls <= PERF_BUDGETS.max_draw_calls_per_frame);
    let (std3, neon3, dark3) = verify_png_metrics(&png3, 1280, 720).expect("decode png3");
    assert!(std3 > 15.0, "png3 contrast too low: {std3}");
    assert!(neon3 > 4_000, "png3 neon pixels too low: {neon3}");
    assert!(dark3 > 180_000, "png3 dark pixels too low: {dark3}");

    eprintln!(
        "SCREENSHOT 1: {} (draw_calls={} stddev={:.1} neon={})",
        png1.display(),
        stats1.draw_calls,
        std1,
        neon1
    );
    eprintln!(
        "SCREENSHOT 2: {} (draw_calls={} stddev={:.1} neon={})",
        png2.display(),
        stats2.draw_calls,
        std2,
        neon2
    );
    eprintln!(
        "SCREENSHOT 3: {} (draw_calls={} stddev={:.1} neon={})",
        png3.display(),
        stats3.draw_calls,
        std3,
        neon3
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn render_three_iconic_official_level_verification_pngs() {
    let root = workspace_root();
    let out_dir = screenshot_out_dir();

    let maps = MapCatalog::load_from_dir(root.join("maps"));
    let mods = ModBridge::load_from_dir(root.join("mods"));
    let reg = mods.active_registry();

    let heavy_tank = resolve_unit_type(&reg, &["heavy_tank"], unit_ids::HEAVY_TANK);
    let spider = resolve_unit_type(
        &reg,
        &["experimental_spider", "basic_mech"],
        unit_ids::AMPHIBIOUS_MECH,
    );
    let battleship = resolve_unit_type(
        &reg,
        &["heavy_battleship", "battleship", "gun_boat"],
        unit_ids::NAVAL_DESTROYER,
    );
    let hover = resolve_unit_type(
        &reg,
        &["heavy_hovertank", "hovertank"],
        unit_ids::HOVER_TANK,
    );
    let gunship = resolve_unit_type(&reg, &["gunship", "heavy_interceptor"], unit_ids::GUNSHIP);
    let exp_tank = resolve_unit_type(&reg, &["experimental_tank"], unit_ids::HEAVY_TANK);

    // 1. Crossing Large (10p) — ToxicHighlands alpine snow viaducts & central river bastions
    let crossing = maps
        .entries
        .iter()
        .find(|m| m.id == "grand_bridgehead")
        .expect("grand_bridgehead.tmx must exist");
    let mut cfg1 = MatchConfig::default_skirmish(9001, "grand_bridgehead");
    cfg1.set_fog_mode(rw_types::FogMode::None);
    let mut r1 = MatchRunner::start_match(
        crossing,
        Arc::clone(&reg),
        cfg1,
        GameModeKind::Skirmish,
        RenderQuality::High,
        false,
        false,
    );
    let (cx1, cy1) = (
        f32::from(r1.world.map().width) * 0.5,
        f32::from(r1.world.map().height) * 0.5,
    );
    r1.input.camera.center = [cx1, cy1];
    r1.input.camera.zoom = 5.4;
    for i in 0..6 {
        let dy = (i as f32 - 2.5) * 24.0;
        let _ = r1.world.spawn_unit(
            TeamId(0),
            if i % 2 == 0 { heavy_tank } else { spider },
            vec2_from_f32([cx1 - 24.0, cy1 + dy]),
        );
        let _ = r1.world.spawn_unit(
            TeamId(1),
            if i % 2 == 0 { exp_tank } else { gunship },
            vec2_from_f32([cx1 + 24.0, cy1 + dy]),
        );
    }
    r1.refresh_snapshot_now(RenderQuality::High);
    let p1 = out_dir.join("level_01_crossing_large_10p.png");
    let s1 = render_snapshot_to_png(&r1.curr_snapshot, 1280, 720, &p1)
        .expect("render Crossing Large PNG");
    assert!(s1.draw_calls <= PERF_BUDGETS.max_draw_calls_per_frame);
    let (std1, _, _) = verify_png_metrics(&p1, 1280, 720).expect("verify Crossing Large PNG");
    assert!(std1 > 12.0, "Crossing Large contrast too low: {std1}");

    // 2. Volcano Crater (8p) — SlagCaldera circular lava moat, 4 stone causeways & crater floor
    let volcano = maps
        .entries
        .iter()
        .find(|m| m.id == "volcano_crater")
        .expect("volcano_crater.tmx must exist");
    let mut cfg2 = MatchConfig::default_skirmish(9002, "volcano_crater");
    cfg2.set_fog_mode(rw_types::FogMode::None);
    let mut r2 = MatchRunner::start_match(
        volcano,
        Arc::clone(&reg),
        cfg2,
        GameModeKind::Skirmish,
        RenderQuality::High,
        false,
        false,
    );
    let (cx2, cy2) = (
        f32::from(r2.world.map().width) * 0.5,
        f32::from(r2.world.map().height) * 0.5,
    );
    r2.input.camera.center = [cx2, cy2];
    r2.input.camera.zoom = 5.6;
    for (team, (ox, oy)) in [
        (0_u8, (-30.0_f32, 0.0_f32)),
        (1, (30.0, 0.0)),
        (2, (0.0, -30.0)),
        (3, (0.0, 30.0)),
    ] {
        let _ = r2
            .world
            .spawn_unit(TeamId(team), exp_tank, vec2_from_f32([cx2 + ox, cy2 + oy]));
        let _ = r2.world.spawn_unit(
            TeamId(team),
            spider,
            vec2_from_f32([cx2 + ox * 0.5, cy2 + oy * 0.5]),
        );
    }
    r2.refresh_snapshot_now(RenderQuality::High);
    let p2 = out_dir.join("level_02_volcano_crater_8p.png");
    let s2 = render_snapshot_to_png(&r2.curr_snapshot, 1280, 720, &p2)
        .expect("render Volcano Crater PNG");
    assert!(s2.draw_calls <= PERF_BUDGETS.max_draw_calls_per_frame);
    let (std2, _, _) = verify_png_metrics(&p2, 1280, 720).expect("verify Volcano Crater PNG");
    assert!(std2 > 12.0, "Volcano Crater contrast too low: {std2}");

    // 3. Beach Landing (2p) — AshDesert sandy beachheads, turquoise shallows & deep ocean bay
    let beach = maps
        .entries
        .iter()
        .find(|m| m.id == "dune_arena")
        .expect("dune_arena.tmx must exist");
    let mut cfg3 = MatchConfig::default_skirmish(9003, "dune_arena");
    cfg3.set_fog_mode(rw_types::FogMode::None);
    let mut r3 = MatchRunner::start_match(
        beach,
        Arc::clone(&reg),
        cfg3,
        GameModeKind::Skirmish,
        RenderQuality::High,
        false,
        false,
    );
    let (cx3, cy3) = (
        f32::from(r3.world.map().width) * 0.5,
        f32::from(r3.world.map().height) * 0.5,
    );
    r3.input.camera.center = [cx3, cy3];
    r3.input.camera.zoom = 7.2;
    for i in 0..5 {
        let dy = (i as f32 - 2.0) * 14.0;
        let _ = r3.world.spawn_unit(
            TeamId(0),
            if i % 2 == 0 { battleship } else { hover },
            vec2_from_f32([cx3 - 10.0, cy3 + dy]),
        );
        let _ = r3.world.spawn_unit(
            TeamId(1),
            if i % 2 == 0 { battleship } else { gunship },
            vec2_from_f32([cx3 + 10.0, cy3 + dy]),
        );
    }
    r3.refresh_snapshot_now(RenderQuality::High);
    let p3 = out_dir.join("level_03_beach_landing_2p.png");
    let s3 = render_snapshot_to_png(&r3.curr_snapshot, 1280, 720, &p3)
        .expect("render Beach Landing PNG");
    assert!(s3.draw_calls <= PERF_BUDGETS.max_draw_calls_per_frame);
    let (std3, _, _) = verify_png_metrics(&p3, 1280, 720).expect("verify Beach Landing PNG");
    assert!(std3 > 12.0, "Beach Landing contrast too low: {std3}");
}

#[test]
fn client_match_lifecycle_pause_save_rematch_and_stats() {
    let (mut app, _tmp_data) = common::isolated_client_app("client_test");
    app.launch_skirmish(false);
    assert_eq!(app.screen, ClientScreen::InGame);
    assert!(app.runner.match_outcome.is_none());

    // Step a few ticks so income accrues and match timer advances
    for _ in 0..30 {
        app.runner.step_single_tick(RenderQuality::High);
    }
    assert!(app.runner.world.tick().0 >= 30);

    // Pause menu toggles cleanly and Victory/Defeat stats track per-team telemetry
    app.runner.input.show_pause_menu = true;
    app.runner.paused = true;
    assert!(app.runner.input.show_pause_menu);

    app.runner.trigger_surrender();
    assert!(!app.runner.input.show_pause_menu);
    assert!(app.runner.match_outcome.is_some());
    assert!(app.runner.ordered_team_stats().len() >= 2);

    // Rematch launches fresh match cleanly at tick 0 with cleared outcome
    app.launch_skirmish(false);
    assert_eq!(app.runner.world.tick().0, 0);
    assert!(app.runner.match_outcome.is_none());
}

#[test]
#[allow(clippy::too_many_lines)]
fn t2_engineers_dual_build_produce_tabs_and_paginated_grid_reach_all_structures_and_units() {
    let root = workspace_root();
    let mods = ModBridge::load_from_dir(root.join("mods"));
    let reg = mods.active_registry();
    let map = rw_client::adapters::build_tactical_arena(
        "grid_test",
        "Grid Test",
        BiomeKind::NeonRidge,
        64,
        64,
        2,
    );
    let cfg = MatchConfig::default_skirmish(4242, &map.id);
    let mut runner = MatchRunner::start_match(
        &map,
        Arc::clone(&reg),
        cfg,
        GameModeKind::Skirmish,
        RenderQuality::High,
        true,
        false,
    );

    // 1. T2 Combat Engineer (17 structures, 3 units) & Mech Engineer (15 structures, 4 units)
    for (eng_slug, expected_structures) in [("combat_engineer", 17_usize), ("mech_engineer", 15)] {
        let eng_ty = resolve_unit_type(&reg, &[eng_slug], unit_ids::BUILDER);
        let eng_id = runner
            .world
            .spawn_unit(TeamId(0), eng_ty, vec2_from_f32([20.0, 20.0]))
            .expect("spawn T2 engineer");
        runner.input.selected.clear();
        runner.input.selected.insert(eng_id);
        runner.input.active_subgroup_type = None;

        runner.input.build_grid_tab = rw_client::BuildGridTab::Build;
        let build_ctx = rw_client::hud::collect_context_build_grid(&runner, &[eng_id]);
        assert!(
            build_ctx.is_dual,
            "{eng_slug} must expose dual BUILD | PROD tabs"
        );
        assert!(
            build_ctx.build_count >= expected_structures
                && build_ctx.tiles.len() == build_ctx.build_count,
            "{eng_slug} BUILD tab must expose ALL {expected_structures} structures without truncation (got {})",
            build_ctx.build_count
        );
        assert!(
            build_ctx.produce_count >= 2,
            "{eng_slug} must also expose PROD units (got {})",
            build_ctx.produce_count
        );

        // Switch to PROD tab and confirm units are reachable
        runner.input.build_grid_tab = rw_client::BuildGridTab::Produce;
        let prod_ctx = rw_client::hud::collect_context_build_grid(&runner, &[eng_id]);
        assert_eq!(prod_ctx.active_tab, rw_client::BuildGridTab::Produce);
        assert_eq!(prod_ctx.tiles.len(), prod_ctx.produce_count);
    }

    // 2. T2 Land Factory: ALL 14 T2 land units reachable (no 8-tile truncation!)
    let land_t2 = resolve_unit_type(&reg, &["land_factory_t2"], unit_ids::LAND_FACTORY);
    let fac_id = runner
        .world
        .spawn_unit(TeamId(0), land_t2, vec2_from_f32([26.0, 20.0]))
        .expect("spawn land_factory_t2");
    runner.input.selected.clear();
    runner.input.selected.insert(fac_id);
    let fac_ctx = rw_client::hud::collect_context_build_grid(&runner, &[fac_id]);
    assert!(
        fac_ctx.tiles.len() >= 14,
        "land_factory_t2 must expose ALL 14 units across pages (got {})",
        fac_ctx.tiles.len()
    );

    // 3. T1 Builder: ALL 11 T1 structures reachable
    let b1_ty = resolve_unit_type(&reg, &["builder"], unit_ids::BUILDER);
    let b1_id = runner
        .world
        .spawn_unit(TeamId(0), b1_ty, vec2_from_f32([22.0, 22.0]))
        .expect("spawn T1 builder");
    runner.input.selected.clear();
    runner.input.selected.insert(b1_id);
    runner.input.build_grid_tab = rw_client::BuildGridTab::Build;
    let b1_ctx = rw_client::hud::collect_context_build_grid(&runner, &[b1_id]);
    assert!(
        b1_ctx.tiles.len() >= 11,
        "T1 builder must expose all 11 structures (got {})",
        b1_ctx.tiles.len()
    );

    // 4. Mixed selection [Tank, Builder]: must resolve selected builder's real structures, ZERO mobile units!
    let tank_ty = resolve_unit_type(&reg, &["tank"], unit_ids::TANK);
    let tank_id = runner
        .world
        .spawn_unit(TeamId(0), tank_ty, vec2_from_f32([23.0, 22.0]))
        .expect("spawn tank");
    runner.input.selected.clear();
    runner.input.selected.insert(tank_id);
    runner.input.selected.insert(b1_id);
    runner.input.active_subgroup_type = None;
    let mixed_ctx = rw_client::hud::collect_context_build_grid(&runner, &[tank_id, b1_id]);
    assert!(
        !mixed_ctx.tiles.is_empty(),
        "mixed [Tank, Builder] selection must show builder structures"
    );
    for tile in &mixed_ctx.tiles {
        match &tile.kind {
            rw_client::hud::BuildTileKind::BuildStructure(stype) => {
                assert!(
                    runner.world.unit_profile(*stype).is_structure,
                    "mixed selection build tile {} must be a structure, not a mobile unit!",
                    tile.full_name
                );
            }
            other => panic!("expected BuildStructure tile in mixed fallback, got {other:?}"),
        }
    }

    // 5. `nukes_enabled = false` hides nuke_launcher from T2 engineer build grid
    runner.nukes_enabled = false;
    let eng_ty = resolve_unit_type(&reg, &["combat_engineer"], unit_ids::BUILDER);
    let eng_id = runner
        .world
        .spawn_unit(TeamId(0), eng_ty, vec2_from_f32([24.0, 24.0]))
        .expect("spawn eng");
    runner.input.selected.clear();
    runner.input.selected.insert(eng_id);
    runner.input.build_grid_tab = rw_client::BuildGridTab::Build;
    let no_nuke_ctx = rw_client::hud::collect_context_build_grid(&runner, &[eng_id]);
    assert!(
        no_nuke_ctx
            .tiles
            .iter()
            .all(|t| !t.full_name.to_lowercase().contains("nuke launcher")),
        "nuke launcher must be hidden when nukes_enabled == false"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn mp_lockstep_transmits_all_commands_never_overwrites_on_wait_and_detects_disconnect() {
    let reg = Arc::new(default_cyberpunk_registry());
    let map = rw_client::adapters::build_tactical_arena(
        "mp_lock",
        "MP Lock",
        BiomeKind::NeonRidge,
        64,
        64,
        2,
    );
    let mod_hash = reg.content_hash;

    let mut host_net = NetBridge::new(Vec::new(), &map, mod_hash);
    let ticket_rw1 = host_net
        .host_room(P2pMode::DirectTicket, &map, mod_hash)
        .expect("host QUIC room on 0.0.0.0:0");
    let bound = host_net.bound_quic_addr().expect("bound addr");
    assert!(
        bound.ip().is_unspecified(),
        "QUIC endpoint must bind 0.0.0.0:0 for real LAN connectivity, got {bound}"
    );

    let mut guest_net = NetBridge::new(Vec::new(), &map, mod_hash);
    guest_net
        .connect_to_ticket(
            &ticket_rw1,
            map.content_hash,
            mod_hash,
            std::time::Duration::from_secs(3),
        )
        .expect("guest connects over QUIC");
    for _ in 0..80 {
        host_net.poll_network_events();
        guest_net.poll_network_events();
        if host_net.is_p2p_connected() && guest_net.is_p2p_connected() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(host_net.is_p2p_connected() && guest_net.is_p2p_connected());
    host_net.set_match_active(true);
    guest_net.set_match_active(true);

    let cfg = MatchConfig::default_skirmish(777, &map.id);
    let mut host_runner = MatchRunner::start_match(
        &map,
        Arc::clone(&reg),
        cfg,
        GameModeKind::Multiplayer,
        RenderQuality::High,
        true,
        false,
    );
    let mut path_bridge = SmartPathBridge::new(true, false);
    host_runner.attach_ai();
    assert!(
        host_runner.micro_assist.is_some(),
        "MicroAssist is enabled in Multiplayer and routes commands through lockstep turns (#252 #10)"
    );
    let mut audio = SynthAudioEngine::default();

    // Advance Host cleanly through the bootstrap turns (0..6) WITHOUT sending extra Guest turns
    // so Host stops right at Tick(6) genuinely waiting for Guest's turn 6!
    for _ in 0..6 {
        host_runner.advance_with_net(
            1.0 / 60.0,
            RenderQuality::High,
            &mut path_bridge,
            &mut audio,
            Some(&mut host_net),
        );
    }
    let wait_tick = host_runner.world.tick();
    assert_eq!(
        wait_tick,
        rw_types::Tick(6),
        "Host should finish bootstrap turns 0..6 and wait on remote turn 6"
    );
    // Queue gameplay commands that previously were dropped locally (MoveSquad, UpgradeStructure, QueueNukeMissile)
    host_runner.enqueue_command(SimCommand::MoveSquad {
        team: TeamId(0),
        order_id: rw_types::OrderId(55),
        squad_id: None,
        units: vec![rw_types::UnitId::new(1, 0)],
        destination: vec2_from_f32([25.0, 25.0]),
        policy: rw_types::RoutePolicy::Direct,
        formation: rw_types::Formation::TanksFront,
        queued: false,
    });
    host_runner.enqueue_command(SimCommand::UpgradeStructure {
        team: TeamId(0),
        structure: rw_types::UnitId::new(2, 0),
        target_type: unit_ids::LAND_FACTORY,
    });
    host_runner.enqueue_command(SimCommand::QueueNukeMissile {
        team: TeamId(0),
        silo: rw_types::UnitId::new(3, 0),
        count: 1,
    });

    // Pump Host 10 times WITHOUT Guest sending its turn (simulating 144Hz stall waiting on peer!)
    for _ in 0..10 {
        host_runner.advance_with_net(
            1.0 / 60.0,
            RenderQuality::High,
            &mut path_bridge,
            &mut audio,
            Some(&mut host_net),
        );
    }
    assert_eq!(
        host_runner.world.tick(),
        wait_tick,
        "Host must hold at wait_tick while waiting for remote turn"
    );

    // Now have Guest deliver its turns up through scheduled target tick and verify ALL 3 Host commands arrived intact!
    let delay = u64::from(
        host_net
            .lockstep_session
            .as_ref()
            .expect("host session")
            .input_delay_ticks(),
    );
    let scheduled_tick = rw_types::Tick(wait_tick.0 + delay);
    for tick_raw in wait_tick.0..=scheduled_tick.0 {
        guest_net.send_local_lockstep_turn(rw_types::Tick(tick_raw), Vec::new(), None);
        host_net.send_local_lockstep_turn(rw_types::Tick(tick_raw), Vec::new(), None);
    }
    let mut received_on_guest = None;
    for _ in 0..80 {
        guest_net.poll_network_events();
        host_net.poll_network_events();
        if let Ok(Some(cmds)) = guest_net.try_pop_ready_lockstep_commands(scheduled_tick) {
            received_on_guest = Some(cmds);
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    let received = received_on_guest.expect("guest must receive Host's scheduled turn intact");
    assert!(
        received
            .iter()
            .any(|c| matches!(c.command, PlayerCommand::MoveSquad { .. })),
        "MoveSquad must transmit over lockstep and NOT be overwritten while waiting: {received:?}"
    );
    assert!(
        received
            .iter()
            .any(|c| matches!(c.command, PlayerCommand::UpgradeStructure { .. })),
        "UpgradeStructure must transmit over lockstep: {received:?}"
    );
    assert!(
        received
            .iter()
            .any(|c| matches!(c.command, PlayerCommand::QueueNukeMissile { .. })),
        "QueueNukeMissile must transmit over lockstep: {received:?}"
    );

    // Disconnect Guest and verify Host detects disconnect cleanly instead of freezing forever!
    guest_net.disconnect_p2p();
    for _ in 0..80 {
        host_runner.advance_with_net(
            1.0 / 60.0,
            RenderQuality::High,
            &mut path_bridge,
            &mut audio,
            Some(&mut host_net),
        );
        if host_runner.mp_disconnect_banner.is_some() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(15));
    }
    drop(guest_net);
    assert!(
        host_runner.mp_disconnect_banner.is_some(),
        "Host must surface mp_disconnect_banner when remote peer disconnects"
    );
    assert!(
        host_runner.paused,
        "Host must pause cleanly upon remote peer disconnect"
    );
    assert!(
        !host_net.is_p2p_connected(),
        "NetBridge must clear active_link on disconnect"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn modal_input_isolation_chat_enter_and_drag_release_over_hud() {
    let (mut app, _tmp_data) = common::isolated_client_app("client_test");
    app.launch_skirmish(false);
    let egui_ctx = egui::Context::default();
    let screen_rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::Vec2::new(1280.0, 720.0));

    // Settle layout (always clear TexturesDelta so egui debug drop check passes cleanly)
    let mut out = egui_ctx.run_ui(
        egui::RawInput {
            screen_rect: Some(screen_rect),
            ..Default::default()
        },
        |ui| app.draw_ui(ui),
    );
    out.textures_delta.clear();

    // 1. Modal input isolation: Pause menu blocks WASD pan, PageUp zoom, and H jump
    app.runner.input.show_pause_menu = true;
    app.runner.paused = true;
    let cam_before = app.runner.input.camera;
    let mut out = egui_ctx.run_ui(
        egui::RawInput {
            screen_rect: Some(screen_rect),
            events: vec![
                egui::Event::Key {
                    key: egui::Key::W,
                    physical_key: None,
                    pressed: true,
                    repeat: false,
                    modifiers: egui::Modifiers::NONE,
                },
                egui::Event::Key {
                    key: egui::Key::H,
                    physical_key: None,
                    pressed: true,
                    repeat: false,
                    modifiers: egui::Modifiers::NONE,
                },
                egui::Event::Key {
                    key: egui::Key::PageUp,
                    physical_key: None,
                    pressed: true,
                    repeat: false,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
            ..Default::default()
        },
        |ui| app.draw_ui(ui),
    );
    out.textures_delta.clear();
    assert_eq!(
        app.runner.input.camera.center, cam_before.center,
        "camera must NOT pan behind Pause modal"
    );
    assert_eq!(
        app.runner.input.camera.zoom, cam_before.zoom,
        "camera must NOT zoom behind Pause modal"
    );
    app.runner.input.show_pause_menu = false;
    app.runner.paused = false;

    // 2. Enter chat opens cleanly on frame 0 and does NOT self-close on the same frame!
    assert!(!app.runner.input.chat_open);
    let mut out = egui_ctx.run_ui(
        egui::RawInput {
            screen_rect: Some(screen_rect),
            events: vec![egui::Event::Key {
                key: egui::Key::Enter,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: egui::Modifiers::NONE,
            }],
            ..Default::default()
        },
        |ui| app.draw_ui(ui),
    );
    out.textures_delta.clear();
    assert!(
        app.runner.input.chat_open,
        "pressing Enter must open chat and KEEP it open on the same frame!"
    );
    app.runner.input.chat_draft = String::from("GLHF");
    let mut out = egui_ctx.run_ui(
        egui::RawInput {
            screen_rect: Some(screen_rect),
            events: vec![egui::Event::Key {
                key: egui::Key::Enter,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: egui::Modifiers::NONE,
            }],
            ..Default::default()
        },
        |ui| app.draw_ui(ui),
    );
    out.textures_delta.clear();
    assert!(
        !app.runner.input.chat_open,
        "second Enter submits and closes chat"
    );
    assert!(
        app.runner.input.chat_log.iter().any(|m| m.text == "GLHF"),
        "submitted chat message must be stored"
    );

    // 3. Releasing a box-select or RMB drag over HUD (top-left minimap at 40,40) MUST clear drag state!
    app.runner.input.box_drag_start_world = Some([12.0, 12.0]);
    app.runner.input.box_drag_end_world = Some([16.0, 16.0]);
    app.runner.input.rmb_drag_start_world = Some([14.0, 14.0]);
    app.runner.input.rmb_drag_end_world = Some([18.0, 14.0]);
    let mut out = egui_ctx.run_ui(
        egui::RawInput {
            screen_rect: Some(screen_rect),
            events: vec![
                egui::Event::PointerMoved(egui::Pos2::new(40.0, 40.0)),
                egui::Event::PointerButton {
                    pos: egui::Pos2::new(40.0, 40.0),
                    button: egui::PointerButton::Primary,
                    pressed: false,
                    modifiers: egui::Modifiers::NONE,
                },
                egui::Event::PointerButton {
                    pos: egui::Pos2::new(40.0, 40.0),
                    button: egui::PointerButton::Secondary,
                    pressed: false,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
            ..Default::default()
        },
        |ui| app.draw_ui(ui),
    );
    out.textures_delta.clear();
    assert!(
        app.runner.input.box_drag_start_world.is_none(),
        "releasing LMB over HUD panel must clear box_drag_start_world cleanly"
    );
    assert!(
        app.runner.input.rmb_drag_start_world.is_none(),
        "releasing RMB over HUD panel must clear rmb_drag_start_world cleanly"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn fog_of_war_filters_hidden_vfx_and_targeting_and_sandbox_skirmish_paused_fps_settings_work() {
    let root = workspace_root();
    let mods = ModBridge::load_from_dir(root.join("mods"));
    let reg = mods.active_registry();
    let map = rw_client::adapters::build_tactical_arena(
        "fog_and_rules",
        "Fog & Rules",
        BiomeKind::NeonRidge,
        64,
        64,
        2,
    );

    // 1. Fog of war filters hidden enemies, wrecks, beams, explosions, hover & attack-lock
    let mut fog_cfg = MatchConfig::default_skirmish(101, &map.id);
    fog_cfg.set_fog_mode(rw_types::FogMode::Los);
    let mut fog_runner = MatchRunner::start_match(
        &map,
        Arc::clone(&reg),
        fog_cfg,
        GameModeKind::Skirmish,
        RenderQuality::High,
        true,
        false,
    );
    fog_runner.step_single_tick(RenderQuality::High);
    // Spawn enemy unit far inside unexplored shroud (top-right corner far from Team 0 spawn)
    let hidden_pos = vec2_from_f32([58.0, 58.0]);
    let tank_ty = resolve_unit_type(&reg, &["tank"], unit_ids::TANK);
    let hidden_enemy = fog_runner
        .world
        .spawn_unit(TeamId(1), tank_ty, hidden_pos)
        .expect("spawn shrouded enemy");
    fog_runner.refresh_snapshot_now(RenderQuality::High);
    assert!(
        fog_runner
            .curr_snapshot
            .units
            .iter()
            .all(|u| u.id != hidden_enemy),
        "shrouded enemy must not appear in RenderSnapshot"
    );
    assert!(
        fog_runner.curr_snapshot.explosions.is_empty(),
        "explosions inside shroud must be filtered out"
    );
    assert!(
        fog_runner.curr_snapshot.beams.is_empty(),
        "beams inside shroud must be filtered out"
    );
    assert!(
        rw_client::input::find_enemy_at_world(&fog_runner.world, [58.0, 58.0], TeamId(0)).is_none(),
        "must NOT attack-lock onto shrouded enemy"
    );
    assert!(
        rw_client::input::find_visible_unit_at_world(
            &fog_runner.world,
            [58.0, 58.0],
            TeamId(0),
            false,
            None,
        )
        .is_none(),
        "must NOT hover hidden enemy under fog"
    );

    // 2. Paused selection & hover brackets update immediately without stepping ticks
    let own_unit = fog_runner
        .world
        .units()
        .dense_slice()
        .iter()
        .find(|u| u.team == TeamId(0))
        .expect("own unit")
        .id;
    fog_runner.paused = true;
    fog_runner.input.selected.clear();
    fog_runner.input.selected.insert(own_unit);
    fog_runner.input.hovered = Some(own_unit);
    let paused_snap = fog_runner.interpolated_snapshot(RenderQuality::High);
    let rendered_own = paused_snap
        .units
        .iter()
        .find(|u| u.id == own_unit)
        .expect("own unit in snapshot");
    assert!(rendered_own.selected && rendered_own.hovered);

    // 3. Sandbox initializes all 8 teams cleanly (T7 credits work!)
    let (mut app, _tmp_data) = common::isolated_client_app("client_test");
    app.launch_skirmish(true);
    app.runner.set_sandbox_team(TeamId(7));
    app.runner.enqueue_command(SimCommand::SandboxGrantCredits {
        team: TeamId(7),
        delta: 5_000,
    });
    app.runner.step_single_tick(RenderQuality::High);
    assert!(
        app.runner.world.team_credits(TeamId(7)) >= 5_000,
        "Sandbox Team 7 must have initialized economy balance"
    );

    // 4. Skirmish picks first Human slot (even when Slot 0 is AI) & honors shared_control / nukes_enabled
    app.skirmish.slots[0].kind = rw_client::SlotKind::Ai;
    app.skirmish.slots[0].team = 1;
    app.skirmish.slots[1].kind = rw_client::SlotKind::Human;
    app.skirmish.slots[1].team = 0;
    app.skirmish.shared_control = true;
    app.skirmish.nukes_enabled = false;
    app.launch_skirmish(false);
    assert_eq!(app.runner.input.local_player, rw_types::PlayerId(1));
    assert_eq!(app.runner.input.local_team, TeamId(0));
    assert!(app.runner.input.shared_control);
    assert!(!app.runner.world.config().nukes_enabled);

    // 5. Unscaled `perf.fps` at 4x speed stays near ~60 FPS (not falsely multiplied to 240!)
    app.runner.input.game_speed_multiplier = 4.0;
    let tick_start = app.runner.world.tick().0;
    for _ in 0..25 {
        app.update_simulation(1.0 / 60.0);
    }
    let tick_gain = app.runner.world.tick().0 - tick_start;
    assert!(
        tick_gain >= 80,
        "4x speed must advance ~100 sim ticks over 25 frames, got {tick_gain}"
    );
    assert!(
        app.runner.perf.fps < 100.0,
        "perf.fps must measure real wall-clock FPS (~60), not game-speed-scaled FPS (got {})",
        app.runner.perf.fps
    );

    // 6. Build ghost rejects occupied/unaffordable tiles; Shift+Repair filters builders & queues;
    //    UnloadTransport unloads ALL selected transports!
    let builder_ty = resolve_unit_type(&reg, &["builder"], unit_ids::BUILDER);
    let fac_ty = resolve_unit_type(
        &reg,
        &["land_factory_t1", "land_factory"],
        unit_ids::LAND_FACTORY,
    );
    let b_id = app
        .runner
        .world
        .spawn_unit(TeamId(0), builder_ty, vec2_from_f32([18.0, 18.0]))
        .expect("spawn builder");
    let t_id = app
        .runner
        .world
        .spawn_unit(TeamId(0), tank_ty, vec2_from_f32([19.0, 18.0]))
        .expect("spawn tank");
    let _existing_fac = app
        .runner
        .world
        .spawn_unit(TeamId(0), fac_ty, vec2_from_f32([21.0, 18.0]))
        .expect("spawn occupying structure");
    app.runner.input.mode = CommandMode::BuildPlacement(fac_ty);
    app.runner
        .input
        .update_build_ghost_with_rules(&app.runner.world, [21.0, 18.0], true);
    assert!(
        !app.runner.input.build_ghost.as_ref().expect("ghost").valid,
        "build ghost must reject tile occupied by another structure"
    );

    app.runner.input.selected.clear();
    app.runner.input.selected.insert(b_id);
    app.runner.input.selected.insert(t_id);
    app.runner.input.mode = CommandMode::Repair;
    // Target the friendly structure (`_existing_fac` at `[21.0, 18.0]`) since core `builder` has
    // `structures_only = true` in `work.rs` (`P2CU-119`), while keeping `t_id` in selection to
    // verify non-builders are strictly filtered out.
    let repair_cmds = app.runner.input.confirm_modal_command_with_rules(
        &app.runner.world,
        [21.0, 18.0],
        true,
        true,
        &mut app.audio,
    );
    assert!(
        matches!(
            repair_cmds.first(),
            Some(SimCommand::Player {
                command: PlayerCommand::RepairQueued { builders, queued: true, .. },
                ..
            }) if builders == &vec![b_id]
        ),
        "Shift+Repair must emit Player(RepairQueued(queued=true)) filtered strictly to builders: {repair_cmds:?}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn replay_tick0_checkpoint_config_commands_and_backward_scrub_mod_sink_and_path_bridge() {
    let root = workspace_root();
    let (mut app, _tmp_data) = common::isolated_client_app("client_test");
    app.maps = MapCatalog::load_from_dir(root.join("maps"));
    app.mods = ModBridge::load_from_dir(root.join("mods"));
    app.skirmish.starting_credits = 12_345;
    app.skirmish.nukes_enabled = false;
    app.launch_skirmish(false);

    let tick0_expected = app.runner.world.checksums();
    // Execute Tick(0) canonical `SandboxSpawnUnit` starting forces so live units exist at Tick(1)
    app.runner.step_single_tick(RenderQuality::High);
    let unit_id = app
        .runner
        .world
        .units()
        .dense_slice()
        .first()
        .expect("seeded unit after tick 0")
        .id;
    app.runner.enqueue_command(SimCommand::MoveSquad {
        team: TeamId(0),
        order_id: rw_types::OrderId(9),
        squad_id: None,
        units: vec![unit_id],
        destination: vec2_from_f32([24.0, 24.0]),
        policy: rw_types::RoutePolicy::Direct,
        formation: rw_types::Formation::SpreadAntiSplash,
        queued: false,
    });
    for _ in 0..9 {
        app.runner.step_single_tick(RenderQuality::High);
    }

    let archive = app.runner.export_replay_archive();
    assert_eq!(
        archive.checkpoints.first().copied(),
        Some(tick0_expected),
        "tick-0 replay checkpoint must match clean unseeded world before Tick(0) SandboxSpawnUnit frame"
    );
    assert!(
        archive.tick_frames.iter().any(|f| {
            f.tick == rw_types::Tick(0)
                && f.commands.iter().any(|c| {
                    matches!(
                        c,
                        rw_net::ReplayCommand::SandboxSpawnUnit { .. }
                            | rw_net::ReplayCommand::SandboxSpawnUnitOwned { .. }
                    )
                })
        }),
        "Tick(0) replay frame must record canonical SandboxSpawnUnit starting forces"
    );
    let rec_cfg = archive.config.as_ref().expect("recorded MatchConfig");
    assert_eq!(rec_cfg.starting_credits, 12_345);
    assert!(!rec_cfg.nukes_enabled);
    assert!(
        archive.tick_frames.iter().any(|f| {
            f.commands.iter().any(|c| {
                matches!(
                    c,
                    rw_net::ReplayCommand::MoveSquad {
                        formation: rw_types::Formation::SpreadAntiSplash,
                        ..
                    } | rw_net::ReplayCommand::Stamped(rw_types::StampedCommand {
                        command: rw_types::PlayerCommand::MoveSquad {
                            formation: rw_types::Formation::SpreadAntiSplash,
                            ..
                        },
                        ..
                    })
                )
            })
        }),
        "ReplayArchive must preserve MoveSquad formation losslessly"
    );

    // Launch replay, advance to tick 10, scrub backward to tick 2, and confirm mod_sink + config survive!
    app.launch_replay_archive(archive);
    assert_eq!(app.runner.world.config().starting_credits, 12_345);
    assert!(app.runner.mod_sink.is_some());
    for _ in 0..10 {
        app.runner.step_single_tick(RenderQuality::High);
    }
    app.runner.scrub_replay_to_tick(2, RenderQuality::High);
    assert_eq!(app.runner.world.tick().0, 2);
    assert_eq!(app.runner.world.config().starting_credits, 12_345);
    assert!(
        app.runner.mod_sink.is_some(),
        "backward replay scrub must re-attach Luau ClientModSink"
    );

    // Verify SmartPathBridge::set_toggles propagates enable_human_smart_pathing into advisor
    let mut path_bridge = SmartPathBridge::new(true, false);
    assert!(path_bridge.advisor().is_enabled());
    path_bridge.set_toggles(false, true);
    assert!(!path_bridge.enable_human_smart_pathing);
    assert!(path_bridge.enable_offscreen_self_preservation);
    assert!(!path_bridge.advisor().is_enabled());
    let _ = path_bridge.advise_smart_move(
        &mut app.runner.world,
        TeamId(0),
        rw_types::PlayerId(0),
        rw_types::OrderId(77),
        &[unit_id],
        rw_types::MoveDomain::Land,
        vec2_from_f32([10.0, 10.0]),
        vec2_from_f32([30.0, 30.0]),
        false,
    );
    assert_eq!(
        path_bridge.advisor().stats().orders_submitted,
        0,
        "Disabled smart-pathing toggle must NOT submit advisor orders"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn shift_repair_and_reclaim_queued_survive_lockstep_and_rwr_replay_bit_identically() {
    let reg = Arc::new(default_cyberpunk_registry());
    let map = rw_client::adapters::build_tactical_arena(
        "queued_repair_reclaim",
        "Queued Repair Reclaim",
        BiomeKind::NeonRidge,
        64,
        64,
        2,
    );
    let mod_hash = reg.content_hash;

    // 1. Live Skirmish -> .rwr Replay bit-identical verification for Shift+Repair & Shift+Reclaim!
    let cfg = MatchConfig::default_skirmish(9090, &map.id);
    let mut runner = MatchRunner::start_match(
        &map,
        Arc::clone(&reg),
        cfg,
        GameModeKind::Skirmish,
        RenderQuality::High,
        true,
        false,
    );
    // Step Tick(0) canonical SandboxSpawnUnit starting forces first
    runner.step_single_tick(RenderQuality::High);
    let builder_id = runner
        .world
        .units()
        .dense_slice()
        .iter()
        .find(|u| u.team == TeamId(0) && u.unit_type == unit_ids::BUILDER)
        .expect("seeded builder")
        .id;
    let cc_id = runner
        .world
        .units()
        .dense_slice()
        .iter()
        .find(|u| u.team == TeamId(0) && u.unit_type == unit_ids::COMMAND_CENTER)
        .expect("seeded CC")
        .id;

    // Issue Move, then Shift+Repair (queued: true) and Shift+Reclaim (queued: true)
    runner.enqueue_command(SimCommand::Player {
        player: rw_types::PlayerId(0),
        command: PlayerCommand::Move {
            order_id: rw_types::OrderId(1),
            units: vec![builder_id],
            destination: vec2_from_f32([26.0, 32.0]),
            policy: rw_types::RoutePolicy::Direct,
            queued: false,
        },
    });
    runner.enqueue_command(SimCommand::RepairQueued {
        team: TeamId(0),
        builders: vec![builder_id],
        target: cc_id,
        queued: true,
    });
    runner.enqueue_command(SimCommand::ReclaimQueued {
        team: TeamId(0),
        builders: vec![builder_id],
        point: vec2_from_f32([20.0, 32.0]),
        queued: true,
    });

    for _ in 0..20 {
        runner.step_single_tick(RenderQuality::High);
    }
    let live_unit = runner.world.unit(builder_id).expect("live builder");
    assert!(
        matches!(live_unit.order, rw_sim::UnitOrder::Move { .. }),
        "live Shift+Repair/Reclaim must keep Move active, got {:?}",
        live_unit.order
    );
    assert!(
        live_unit.order_queue.len() >= 2,
        "live builder must retain both queued Repair & Reclaim orders (got {})",
        live_unit.order_queue.len()
    );
    let live_checksum = runner.world.checksums();

    // Export .rwr archive, verify PlayerCommand::RepairQueued/ReclaimQueued recorded, and replay bit-identically!
    let archive = runner.export_replay_archive();
    assert!(
        archive.tick_frames.iter().any(|f| {
            f.commands.iter().any(|c| {
                matches!(
                    c,
                    rw_net::ReplayCommand::Stamped(sc)
                        if matches!(sc.command, PlayerCommand::RepairQueued { queued: true, .. })
                )
            })
        }),
        "ReplayArchive must record PlayerCommand::RepairQueued(queued=true)"
    );
    assert!(
        archive.tick_frames.iter().any(|f| {
            f.commands.iter().any(|c| {
                matches!(
                    c,
                    rw_net::ReplayCommand::Stamped(sc)
                        if matches!(sc.command, PlayerCommand::ReclaimQueued { queued: true, .. })
                )
            })
        }),
        "ReplayArchive must record PlayerCommand::ReclaimQueued(queued=true)"
    );

    let mut replayer =
        MatchRunner::start_replay(&map, Arc::clone(&reg), archive, RenderQuality::High);
    for _ in 0..21 {
        replayer.step_single_tick(RenderQuality::High);
    }
    let replay_unit = replayer.world.unit(builder_id).expect("replayed builder");
    assert!(
        matches!(replay_unit.order, rw_sim::UnitOrder::Move { .. }),
        "replayed Shift+Repair/Reclaim must preserve Move order, got {:?}",
        replay_unit.order
    );
    assert_eq!(
        replay_unit.order_queue.len(),
        live_unit.order_queue.len(),
        "replayed builder order queue must match live"
    );
    assert_eq!(
        replayer.world.checksums(),
        live_checksum,
        "live vs .rwr replay checksums must be 100% bit-identical after Shift+Repair & Shift+Reclaim"
    );

    // 2. Multiplayer P2P QUIC lockstep transmits PlayerCommand::RepairQueued & ReclaimQueued with queued: true!
    let mut host_net = NetBridge::new(Vec::new(), &map, mod_hash);
    let ticket_rw1 = host_net
        .host_room(P2pMode::DirectTicket, &map, mod_hash)
        .expect("host QUIC room");
    let mut guest_net = NetBridge::new(Vec::new(), &map, mod_hash);
    guest_net
        .connect_to_ticket(
            &ticket_rw1,
            map.content_hash,
            mod_hash,
            std::time::Duration::from_secs(3),
        )
        .expect("guest connects");
    for _ in 0..80 {
        host_net.poll_network_events();
        guest_net.poll_network_events();
        if host_net.is_p2p_connected() && guest_net.is_p2p_connected() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(host_net.is_p2p_connected() && guest_net.is_p2p_connected());
    host_net.set_match_active(true);
    guest_net.set_match_active(true);

    let mp_cfg = MatchConfig::default_skirmish(9091, &map.id);
    let mut host_runner = MatchRunner::start_match(
        &map,
        Arc::clone(&reg),
        mp_cfg,
        GameModeKind::Multiplayer,
        RenderQuality::High,
        true,
        false,
    );
    let mut path_bridge = SmartPathBridge::new(true, false);
    let mut audio = SynthAudioEngine::default();
    for _ in 0..6 {
        host_runner.advance_with_net(
            1.0 / 60.0,
            RenderQuality::High,
            &mut path_bridge,
            &mut audio,
            Some(&mut host_net),
        );
    }
    let wait_tick = host_runner.world.tick();
    host_runner.enqueue_command(SimCommand::RepairQueued {
        team: TeamId(0),
        builders: vec![builder_id],
        target: cc_id,
        queued: true,
    });
    host_runner.enqueue_command(SimCommand::ReclaimQueued {
        team: TeamId(0),
        builders: vec![builder_id],
        point: vec2_from_f32([20.0, 32.0]),
        queued: true,
    });
    host_runner.advance_with_net(
        1.0 / 60.0,
        RenderQuality::High,
        &mut path_bridge,
        &mut audio,
        Some(&mut host_net),
    );
    let delay = u64::from(
        host_net
            .lockstep_session
            .as_ref()
            .expect("host session")
            .input_delay_ticks(),
    );
    let target_tick = rw_types::Tick(wait_tick.0 + delay);
    for raw in wait_tick.0..=target_tick.0 {
        guest_net.send_local_lockstep_turn(rw_types::Tick(raw), Vec::new(), None);
        host_net.send_local_lockstep_turn(rw_types::Tick(raw), Vec::new(), None);
    }
    let mut received = None;
    for _ in 0..80 {
        guest_net.poll_network_events();
        host_net.poll_network_events();
        if let Ok(Some(cmds)) = guest_net.try_pop_ready_lockstep_commands(target_tick) {
            received = Some(cmds);
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    let cmds = received.expect("guest must receive Host's queued repair/reclaim lockstep turn");
    assert!(
        cmds.iter()
            .any(|c| matches!(c.command, PlayerCommand::RepairQueued { queued: true, .. })),
        "MP lockstep must transmit PlayerCommand::RepairQueued(queued=true): {cmds:?}"
    );
    assert!(
        cmds.iter()
            .any(|c| matches!(c.command, PlayerCommand::ReclaimQueued { queued: true, .. })),
        "MP lockstep must transmit PlayerCommand::ReclaimQueued(queued=true): {cmds:?}"
    );
    guest_net.disconnect_p2p();
}

#[test]
#[allow(clippy::too_many_lines)]
fn multi_peer_3_player_host_star_relay_roster_chat_and_lockstep() {
    let reg = Arc::new(default_cyberpunk_registry());
    let map = rw_client::adapters::build_tactical_arena(
        "star_arena_4p",
        "Star Arena 4P",
        BiomeKind::NeonRidge,
        64,
        64,
        4,
    );
    let mod_hash = reg.content_hash;

    let mut host = NetBridge::new(Vec::new(), &map, mod_hash);
    host.stun_enabled = false;
    host.callsign = String::from("HostAlpha");
    let ticket = host
        .host_room(P2pMode::DirectTicket, &map, mod_hash)
        .expect("host 4p room");

    let mut peer1 = NetBridge::new(Vec::new(), &map, mod_hash);
    peer1.stun_enabled = false;
    peer1.callsign = String::from("PeerBeta");
    peer1
        .connect_to_ticket(
            &ticket,
            map.content_hash,
            mod_hash,
            std::time::Duration::from_secs(3),
        )
        .expect("peer1 connects");

    let mut peer2 = NetBridge::new(Vec::new(), &map, mod_hash);
    peer2.stun_enabled = false;
    peer2.callsign = String::from("PeerGamma");
    peer2
        .connect_to_ticket(
            &ticket,
            map.content_hash,
            mod_hash,
            std::time::Duration::from_secs(3),
        )
        .expect("peer2 connects");

    // Poll until Host has BOTH remote peers and all 3 peers received the 3-player PeerRosterUpdate
    for _ in 0..100 {
        host.poll_network_events();
        peer1.poll_network_events();
        peer2.poll_network_events();
        if host.connected_peer_count() == 2
            && host.roster.len() == 3
            && peer1.roster.len() == 3
            && peer2.roster.len() == 3
        {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert_eq!(
        host.connected_peer_count(),
        2,
        "Host must hold 2 active peer links"
    );
    assert_eq!(host.roster.len(), 3, "Host roster must contain 3 players");
    assert_eq!(
        peer1.roster.len(),
        3,
        "Peer1 must sync 3-player PeerRosterUpdate"
    );
    assert_eq!(
        peer2.roster.len(),
        3,
        "Peer2 must sync 3-player PeerRosterUpdate"
    );

    // Verify Host relays LobbyChat from Peer1 -> Peer2!
    peer1.send_lobby_chat("Ready for 3-player lockstep!");
    for _ in 0..80 {
        host.poll_network_events();
        peer1.poll_network_events();
        peer2.poll_network_events();
        if peer2
            .lobby_chat
            .iter()
            .any(|(_, msg)| msg.contains("3-player lockstep"))
        {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(
        peer2
            .lobby_chat
            .iter()
            .any(|(_, msg)| msg.contains("3-player lockstep")),
        "Host must relay LobbyChat from Peer1 to Peer2"
    );

    // Exchange 3-player lockstep turns via Host RelayedTurn and confirm Peer2 receives Peer1's command!
    host.set_match_active(true);
    peer1.set_match_active(true);
    peer2.set_match_active(true);
    let delay = u64::from(
        host.lockstep_session
            .as_ref()
            .expect("host session")
            .input_delay_ticks(),
    );
    let target_tick = rw_types::Tick(delay);
    let peer1_cmd = PlayerCommand::SetFormation {
        units: vec![rw_types::UnitId::new(5, 0)],
        formation: rw_types::Formation::SpreadAntiSplash,
    };
    host.send_local_lockstep_turn(rw_types::Tick(0), Vec::new(), None);
    peer1.send_local_lockstep_turn(rw_types::Tick(0), vec![peer1_cmd], None);
    peer2.send_local_lockstep_turn(rw_types::Tick(0), Vec::new(), None);

    let mut p2_cmds = None;
    for _ in 0..100 {
        host.poll_network_events();
        peer1.poll_network_events();
        peer2.poll_network_events();
        if let Ok(Some(cmds)) = peer2.try_pop_ready_lockstep_commands(target_tick) {
            p2_cmds = Some(cmds);
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    let received = p2_cmds.expect("Peer2 must receive Host-relayed 3-player lockstep tick");
    assert!(
        received.iter().any(|c| matches!(
            c.command,
            PlayerCommand::SetFormation {
                formation: rw_types::Formation::SpreadAntiSplash,
                ..
            }
        )),
        "Peer2 must receive Peer1's command via Host RelayedTurn: {received:?}"
    );

    peer1.disconnect_p2p();
    peer2.disconnect_p2p();
    host.disconnect_p2p();
}

#[test]
#[allow(clippy::too_many_lines)]
fn mid_match_disconnect_reconnect_request_and_match_save_state_resync() {
    let (mut host_app, _tmp_host) = common::isolated_client_app("client_host_app");
    host_app.net.stun_enabled = false;
    host_app.net.callsign = String::from("HostNode");
    let (mut guest_app, _tmp_guest) = common::isolated_client_app("client_guest_app");
    guest_app.net.stun_enabled = false;
    guest_app.net.callsign = String::from("GuestNode");

    let map = host_app
        .maps
        .entries
        .iter()
        .find(|m| m.id == "dual_ridge")
        .or_else(|| host_app.maps.get_clamped(0))
        .expect("map")
        .clone();
    let mod_hash = host_app.mods.registry_hash();

    let ticket = host_app
        .net
        .host_room(P2pMode::DirectTicket, &map, mod_hash)
        .expect("host room");
    guest_app
        .net
        .connect_to_ticket(
            &ticket,
            map.content_hash,
            mod_hash,
            std::time::Duration::from_secs(3),
        )
        .expect("guest connect");

    for _ in 0..80 {
        host_app.net.poll_network_events();
        guest_app.net.poll_network_events();
        if host_app.net.is_p2p_connected()
            && guest_app.net.is_p2p_connected()
            && guest_app.net.roster.len() == 2
        {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(host_app.net.is_p2p_connected() && guest_app.net.is_p2p_connected());

    // Launch identical multiplayer match on both Host and Guest
    let seed = 0x5150_7777;
    host_app.launch_multiplayer_with_params(Some(&map.id), Some(seed));
    guest_app.launch_multiplayer_with_params(Some(&map.id), Some(seed));

    // Advance both peers together in real QUIC lockstep to exact tick 24
    common::advance_to_tick(&mut [&mut host_app, &mut guest_app], 24);
    assert_eq!(
        host_app.runner.world.tick(),
        guest_app.runner.world.tick(),
        "Host and Guest must land on exact tick 24 before disconnect"
    );
    assert_eq!(
        host_app.runner.world.checksums().overall,
        guest_app.runner.world.checksums().overall,
        "Host and Guest must be bit-identical before disconnect"
    );

    // Simulate Guest dropping connection mid-match (and preserve last_joined_ticket_rw1)
    let saved_ticket = guest_app
        .net
        .last_joined_ticket_rw1
        .clone()
        .expect("guest retained ticket for reconnect");
    guest_app.net.disconnect_p2p();
    guest_app.net.last_joined_ticket_rw1 = Some(saved_ticket);

    for _ in 0..80 {
        host_app.update_simulation(1.0 / 60.0);
        guest_app.update_simulation(1.0 / 60.0);
        if host_app.runner.mp_disconnect_banner.is_some()
            && guest_app.runner.mp_disconnect_banner.is_some()
        {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(
        host_app.runner.mp_disconnect_banner.is_some() && host_app.runner.paused,
        "Host must pause and show disconnect banner"
    );
    assert!(
        guest_app.runner.can_reconnect_mp,
        "Guest HUD must enable live 1-click Reconnect button after drop"
    );

    // Click Reconnect on Guest -> triggers ReconnectRequest -> Host auto-sends MatchSave StateResync!
    guest_app.trigger_mp_reconnect();
    for _ in 0..200 {
        let host_ready = !host_app.runner.paused
            && host_app.runner.mp_disconnect_banner.is_none()
            && host_app.net.is_p2p_connected();
        let guest_ready = !guest_app.runner.paused
            && guest_app.runner.mp_disconnect_banner.is_none()
            && guest_app.net.is_p2p_connected();
        let h_tick = host_app.runner.world.tick().0;
        let g_tick = guest_app.runner.world.tick().0;
        // Hold any leading peer at dt=0.0 (network poll only, no sim tick advance) so Host cannot
        // stay locked 1 tick ahead into its pre-seeded delay window while StateResync is in flight.
        let dt_host = if host_ready && (!guest_ready || h_tick > g_tick) {
            0.0
        } else {
            1.0 / 60.0
        };
        let dt_guest = if guest_ready && (!host_ready || g_tick > h_tick) {
            0.0
        } else {
            1.0 / 60.0
        };
        host_app.update_simulation(dt_host);
        guest_app.update_simulation(dt_guest);
        if !host_app.runner.paused
            && !guest_app.runner.paused
            && host_app.runner.mp_disconnect_banner.is_none()
            && guest_app.runner.mp_disconnect_banner.is_none()
            && host_app.net.is_p2p_connected()
            && guest_app.net.is_p2p_connected()
            && host_app.runner.world.tick() == guest_app.runner.world.tick()
        {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(
        !host_app.runner.paused && !guest_app.runner.paused,
        "Both Host and Guest must auto-unpause after StateResync"
    );
    assert_eq!(
        host_app.runner.world.tick(),
        guest_app.runner.world.tick(),
        "Host and Guest must synchronize to the exact same tick after StateResync"
    );
    let resumed_tick = host_app.runner.world.tick().0;
    assert_eq!(
        host_app.runner.world.checksums().overall,
        guest_app.runner.world.checksums().overall,
        "Host and Guest must match bit-identically right after StateResync"
    );

    // Advance another 30 ticks post-reconnect to the EXACT same tick `target` and verify
    // continued bit-identical lockstep!
    let target = resumed_tick + 30;
    for _ in 0..320 {
        let dt_host = if host_app.runner.world.tick().0 < target {
            1.0 / 60.0
        } else {
            0.0
        };
        let dt_guest = if guest_app.runner.world.tick().0 < target {
            1.0 / 60.0
        } else {
            0.0
        };
        host_app.update_simulation(dt_host);
        guest_app.update_simulation(dt_guest);
        if host_app.runner.world.tick().0 >= target && guest_app.runner.world.tick().0 >= target {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    assert!(
        host_app.runner.world.tick().0 >= target && guest_app.runner.world.tick().0 >= target,
        "Post-reconnect lockstep must continue advancing cleanly ({} vs {})",
        host_app.runner.world.tick().0,
        guest_app.runner.world.tick().0
    );
    assert_eq!(
        host_app.runner.world.tick(),
        guest_app.runner.world.tick(),
        "Host and Guest must land on the exact same post-reconnect tick"
    );
    assert_eq!(
        host_app.runner.world.checksums().overall,
        guest_app.runner.world.checksums().overall,
        "Post-reconnect simulation must stay 100% BLAKE3 bit-identical"
    );

    guest_app.net.disconnect_p2p();
    host_app.net.disconnect_p2p();
}

#[test]
fn audio_48khz_mixer_settings_toml_and_standalone_paths_work_end_to_end() {
    // 1. Live 48 kHz stereo mixer volume, panning, adaptive music, and soft-tanh non-clipping
    let mut audio = SynthAudioEngine::default();
    assert_eq!(audio.sample_rate_hz, MIXER_SAMPLE_RATE_HZ);
    audio.set_volumes(true, 0.9, 0.85, 0.6);
    audio.set_combat_intensity(0.9);
    audio.play_at_pan(SfxCue::Explosion, -0.8);
    audio.play_at_pan(SfxCue::SmartFlankChime, 0.8);
    let mut stereo = vec![0.0_f32; 960 * 2];
    audio.mix_stereo_frames(&mut stereo);
    assert!(stereo.iter().all(|s| s.is_finite() && s.abs() < 1.0));
    assert!(audio.peak_level() > 0.05);

    // 2. Settings TOML persistence round-trip
    let tmp = std::env::temp_dir().join(format!(
        "rw_client_settings_test_{}.toml",
        std::process::id()
    ));
    let cfg = ClientSettings {
        master_volume: 0.72,
        sfx_volume: 0.91,
        music_volume: 0.33,
        ..ClientSettings::default()
    };
    cfg.save_to_path(&tmp).expect("save settings.toml");
    let reloaded = ClientSettings::load_or_default(&tmp);
    assert!((reloaded.master_volume - 0.72).abs() < 1e-4);
    assert!((reloaded.sfx_volume - 0.91).abs() < 1e-4);
    assert!((reloaded.music_volume - 0.33).abs() < 1e-4);
    let _ = fs::remove_file(&tmp);

    // 3. Standalone paths discovery finds real mods/ and maps/ cleanly
    let paths = ClientPaths::discover();
    assert!(paths.maps_dir.is_dir(), "maps dir must resolve");
    assert!(paths.mods_dir.is_dir(), "mods dir must resolve");
}

#[test]
fn skirmish_ai_difficulty_wires_rw_income_multipliers_and_commander_tier() {
    let (mut app, _tmp_data) = common::isolated_client_app("client_app_opts");
    assert!(app.skirmish.slots.len() >= 2);

    // Impossible AI = 370% income; Human team 0 stays strictly 100%!
    app.skirmish.slots[1].difficulty = AiDifficulty::Impossible;
    app.launch_skirmish(false);
    assert_eq!(
        app.runner
            .world
            .config()
            .effective_team_income_pct(TeamId(0)),
        100,
        "Human team must always remain at 100% parity"
    );
    assert_eq!(
        app.runner
            .world
            .config()
            .effective_team_income_pct(TeamId(1)),
        370,
        "Impossible AI team must receive authentic 370% RW income multiplier"
    );
    assert_eq!(
        app.runner.ai_commanders.len(),
        1,
        "Exactly one AiCommander must attach for slot 1"
    );
    assert_eq!(
        app.runner.ai_commanders[0].difficulty(),
        AiDifficulty::Impossible
    );

    // Very Easy AI = 40% income
    app.skirmish.slots[1].difficulty = AiDifficulty::VeryEasy;
    app.launch_skirmish(false);
    assert_eq!(
        app.runner
            .world
            .config()
            .effective_team_income_pct(TeamId(1)),
        40
    );
    assert_eq!(
        app.runner.ai_commanders[0].difficulty(),
        AiDifficulty::VeryEasy
    );

    assert!(!app.runner.ai_commanders[0].stock_tactics());
    app.skirmish.stock_ai_tactics = true;
    app.launch_skirmish(false);
    assert_eq!(
        app.runner
            .world
            .config()
            .effective_team_income_pct(TeamId(1)),
        40
    );
    assert_eq!(
        app.runner.ai_commanders[0].difficulty(),
        AiDifficulty::VeryEasy
    );
    assert_eq!(
        app.runner.ai_commanders[0].decision_profile(),
        AiDifficulty::Medium
    );
    app.skirmish.stock_ai_tactics = false;
    app.launch_rematch_from_active_runner();
    assert!(app.runner.ai_commanders[0].stock_tactics());

    // Medium AI = 100% exact parity
    app.skirmish.slots[1].difficulty = AiDifficulty::Medium;
    app.launch_skirmish(false);
    assert_eq!(
        app.runner
            .world
            .config()
            .effective_team_income_pct(TeamId(1)),
        100
    );
    assert_eq!(
        app.runner.ai_commanders[0].difficulty(),
        AiDifficulty::Medium
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn guest_stays_in_lobby_until_host_start_match_with_3p_roster_and_seed() {
    let (mut host, _tmp_host) = common::isolated_client_app("client_host");
    host.net.stun_enabled = false;
    host.net.callsign = String::from("HostCommander");
    host.screen = ClientScreen::MultiplayerLobby;

    let (mut guest1, _tmp_g1) = common::isolated_client_app("client_guest1");
    guest1.net.stun_enabled = false;
    guest1.net.callsign = String::from("GuestAlpha");
    guest1.skirmish.seed = 0x1111_1111;
    guest1.screen = ClientScreen::MultiplayerLobby;

    let (mut guest2, _tmp_g2) = common::isolated_client_app("client_guest2");
    guest2.net.stun_enabled = false;
    guest2.net.callsign = String::from("GuestBeta");
    guest2.skirmish.seed = 0x2222_2222;
    guest2.screen = ClientScreen::MultiplayerLobby;

    let map = host
        .maps
        .entries
        .iter()
        .find(|m| m.max_players >= 4)
        .expect("at least one 4p+ map must exist")
        .clone();
    let mod_hash = host.mods.registry_hash();

    let ticket = host
        .net
        .host_room(P2pMode::DirectTicket, &map, mod_hash)
        .expect("host 4p room");

    // Guest 1 joins via async UI flow (`start_connect_to_ticket`) and MUST stay in MultiplayerLobby!
    guest1
        .net
        .start_connect_to_ticket(
            &ticket,
            map.content_hash,
            mod_hash,
            Some(map.id.clone()),
            std::time::Duration::from_secs(3),
        )
        .expect("guest1 async connect");

    for _ in 0..100 {
        host.update_simulation(1.0 / 60.0);
        guest1.update_simulation(1.0 / 60.0);
        if host.net.connected_peer_count() == 1
            && guest1.net.is_p2p_connected()
            && !guest1.net.connecting_in_progress
            && guest1.net.roster.len() == 2
        {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(guest1.net.is_p2p_connected());
    assert_eq!(
        guest1.screen,
        ClientScreen::MultiplayerLobby,
        "Guest 1 must stay in MultiplayerLobby after QUIC connect until Host clicks Launch"
    );
    assert!(!guest1.net.match_active);

    // Guest 2 joins the same lobby asynchronously -> all 3 receive 3-player PeerRosterUpdate!
    guest2
        .net
        .start_connect_to_ticket(
            &ticket,
            map.content_hash,
            mod_hash,
            Some(map.id.clone()),
            std::time::Duration::from_secs(3),
        )
        .expect("guest2 async connect");

    for _ in 0..100 {
        host.update_simulation(1.0 / 60.0);
        guest1.update_simulation(1.0 / 60.0);
        guest2.update_simulation(1.0 / 60.0);
        if host.net.connected_peer_count() == 2
            && guest1.net.roster.len() == 3
            && guest2.net.roster.len() == 3
            && !guest2.net.connecting_in_progress
        {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert_eq!(guest1.net.roster.len(), 3);
    assert_eq!(guest2.net.roster.len(), 3);
    assert_eq!(guest1.screen, ClientScreen::MultiplayerLobby);
    assert_eq!(guest2.screen, ClientScreen::MultiplayerLobby);

    // LobbyChat works between guests before Host clicks Launch
    guest1.net.send_lobby_chat("All 3 ready in lobby!");
    for _ in 0..60 {
        host.update_simulation(1.0 / 60.0);
        guest1.update_simulation(1.0 / 60.0);
        guest2.update_simulation(1.0 / 60.0);
        if guest2
            .net
            .lobby_chat
            .iter()
            .any(|(_, t)| t.contains("All 3 ready"))
        {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(
        guest2
            .net
            .lobby_chat
            .iter()
            .any(|(_, t)| t.contains("All 3 ready")),
        "Guest 2 must receive LobbyChat while waiting in Lobby"
    );
    assert_eq!(guest1.screen, ClientScreen::MultiplayerLobby);
    assert_eq!(guest2.screen, ClientScreen::MultiplayerLobby);

    // Host clicks Launch with an authoritative seed -> BOTH guests launch ONLY now with Host's seed!
    let host_seed = 0xDEAD_BEEF_9988_7766;
    host.net.active_lobby_seed = Some(host_seed);
    host.net.send_start_match(host_seed, map.id.clone());
    host.launch_multiplayer_with_params(Some(&map.id), Some(host_seed));

    for _ in 0..100 {
        host.update_simulation(1.0 / 60.0);
        guest1.update_simulation(1.0 / 60.0);
        guest2.update_simulation(1.0 / 60.0);
        if guest1.screen == ClientScreen::InGame && guest2.screen == ClientScreen::InGame {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert_eq!(guest1.screen, ClientScreen::InGame);
    assert_eq!(guest2.screen, ClientScreen::InGame);
    assert_eq!(
        guest1.runner.world.config().seed,
        host_seed,
        "Guest 1 must launch with Host's exact authoritative seed"
    );
    assert_eq!(
        guest2.runner.world.config().seed,
        host_seed,
        "Guest 2 must launch with Host's exact authoritative seed"
    );
    assert_eq!(guest1.runner.world.config().players.len(), 3);
    assert_eq!(guest2.runner.world.config().players.len(), 3);

    guest1.net.disconnect_p2p();
    guest2.net.disconnect_p2p();
    host.net.disconnect_p2p();
}

#[test]
#[allow(clippy::too_many_lines)]
fn three_player_mid_match_drop_reconnect_resyncs_all_peers_and_relays_chat() {
    let (mut host, _tmp_host) = common::isolated_client_app("client_host");
    host.net.stun_enabled = false;
    host.net.callsign = String::from("HostZero");
    host.screen = ClientScreen::MultiplayerLobby;

    let (mut guest_a, _tmp_ga) = common::isolated_client_app("client_guest_a");
    guest_a.net.stun_enabled = false;
    guest_a.net.callsign = String::from("GuestAlpha");
    guest_a.screen = ClientScreen::MultiplayerLobby;

    let (mut guest_b, _tmp_gb) = common::isolated_client_app("client_guest_b");
    guest_b.net.stun_enabled = false;
    guest_b.net.callsign = String::from("GuestBravo");
    guest_b.screen = ClientScreen::MultiplayerLobby;

    let map = host
        .maps
        .entries
        .iter()
        .find(|m| m.max_players >= 4)
        .expect("at least one 4p+ map must exist")
        .clone();
    let mod_hash = host.mods.registry_hash();

    let ticket = host
        .net
        .host_room(P2pMode::DirectTicket, &map, mod_hash)
        .expect("host 3p room");
    guest_a
        .net
        .start_connect_to_ticket(
            &ticket,
            map.content_hash,
            mod_hash,
            Some(map.id.clone()),
            std::time::Duration::from_secs(3),
        )
        .expect("guest A connect");
    guest_b
        .net
        .start_connect_to_ticket(
            &ticket,
            map.content_hash,
            mod_hash,
            Some(map.id.clone()),
            std::time::Duration::from_secs(3),
        )
        .expect("guest B connect");

    for _ in 0..120 {
        host.update_simulation(1.0 / 60.0);
        guest_a.update_simulation(1.0 / 60.0);
        guest_b.update_simulation(1.0 / 60.0);
        if host.net.connected_peer_count() == 2
            && guest_a.net.roster.len() == 3
            && guest_b.net.roster.len() == 3
        {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert_eq!(host.net.connected_peer_count(), 2);

    let seed = 0x3333_7777_AAAA;
    host.net.send_start_match(seed, map.id.clone());
    host.launch_multiplayer_with_params(Some(&map.id), Some(seed));

    for _ in 0..120 {
        host.update_simulation(1.0 / 60.0);
        guest_a.update_simulation(1.0 / 60.0);
        guest_b.update_simulation(1.0 / 60.0);
        if guest_a.screen == ClientScreen::InGame && guest_b.screen == ClientScreen::InGame {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert_eq!(host.screen, ClientScreen::InGame);
    assert_eq!(guest_a.screen, ClientScreen::InGame);
    assert_eq!(guest_b.screen, ClientScreen::InGame);

    // Advance 2 ticks first so canonical Tick(0) SandboxSpawnUnit starting forces exist
    for _ in 0..40 {
        host.update_simulation(1.0 / 60.0);
        guest_a.update_simulation(1.0 / 60.0);
        guest_b.update_simulation(1.0 / 60.0);
        if host.runner.world.tick().0 >= 2
            && guest_a.runner.world.tick().0 >= 2
            && guest_b.runner.world.tick().0 >= 2
        {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
    }

    // Queue a real unit command on Host so the `.rwr` replay has recorded frames before drop
    if let Some(u) = host
        .runner
        .world
        .units()
        .dense_slice()
        .iter()
        .find(|u| u.team == TeamId(0) && !u.is_structure)
    {
        let uid = u.id;
        host.runner.enqueue_command(SimCommand::Player {
            player: rw_types::PlayerId(0),
            command: PlayerCommand::SetFormation {
                units: vec![uid],
                formation: rw_types::Formation::SpreadAntiSplash,
            },
        });
    }

    common::advance_to_tick(&mut [&mut host, &mut guest_a, &mut guest_b], 24);
    assert_eq!(
        host.runner.world.checksums().overall,
        guest_a.runner.world.checksums().overall,
        "Host and Guest A must be bit-identical before drop"
    );
    assert_eq!(
        host.runner.world.checksums().overall,
        guest_b.runner.world.checksums().overall,
        "Host and Guest B must be bit-identical before drop"
    );

    // Drop Guest B (`P2`) mid-match while Guest A (`P1`) stays connected!
    let saved_ticket = guest_b
        .net
        .last_joined_ticket_rw1
        .clone()
        .expect("guest B retained ticket");
    guest_b.net.disconnect_p2p();
    guest_b.net.last_joined_ticket_rw1 = Some(saved_ticket);

    for _ in 0..100 {
        host.update_simulation(1.0 / 60.0);
        guest_a.update_simulation(1.0 / 60.0);
        guest_b.update_simulation(1.0 / 60.0);
        if host.runner.paused
            && guest_a.runner.paused
            && guest_b.runner.paused
            && host.runner.mp_disconnect_banner.is_some()
            && guest_a.runner.mp_disconnect_banner.is_some()
        {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(
        host.runner.paused && host.runner.mp_disconnect_banner.is_some(),
        "Host must pause when Guest B drops"
    );
    assert!(
        guest_a.runner.paused && guest_a.runner.mp_disconnect_banner.is_some(),
        "Already-connected Guest A must pause and show disconnect banner when Guest B drops"
    );
    assert!(guest_b.runner.can_reconnect_mp);

    // Guest B reconnects -> Host MUST broadcast StateResync to BOTH Guest A AND Guest B!
    guest_b.trigger_mp_reconnect();
    // Keep the host at the snapshot tick while its resync travels to both guests.
    for _ in 0..200 {
        host.update_simulation(0.0);
        guest_a.update_simulation(0.0);
        guest_b.update_simulation(0.0);
        if !host.runner.paused
            && !guest_a.runner.paused
            && !guest_b.runner.paused
            && host.runner.mp_disconnect_banner.is_none()
            && guest_a.runner.mp_disconnect_banner.is_none()
            && guest_b.runner.mp_disconnect_banner.is_none()
            && host.net.connected_peer_count() == 2
        {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(
        !host.runner.paused && !guest_a.runner.paused && !guest_b.runner.paused,
        "ALL 3 peers (Host, Guest A, Guest B) must unpause after StateResync (host={}, a={}, b={})",
        host.runner.paused,
        guest_a.runner.paused,
        guest_b.runner.paused
    );
    assert!(
        guest_a.runner.mp_disconnect_banner.is_none()
            && guest_b.runner.mp_disconnect_banner.is_none(),
        "Both Guest A and Guest B must clear disconnect banner on StateResync"
    );

    let resumed_tick = host.runner.world.tick().0;
    for guest in [&guest_a, &guest_b] {
        assert_eq!(guest.runner.world.tick().0, resumed_tick);
        assert_eq!(
            guest.runner.world.checksums(),
            host.runner.world.checksums()
        );
    }
    // Verify Guest B's `.rwr` recorder was synced from `save.replay` (zero tick gap!)
    let guest_b_archive = guest_b.runner.export_replay_archive();
    assert!(
        guest_b_archive.total_ticks == resumed_tick,
        "Reconnected guest's .rwr recorder must be synced up to tick {resumed_tick}, got {}",
        guest_b_archive.total_ticks
    );
    assert!(
        !guest_b_archive.tick_frames.is_empty(),
        "Reconnected guest's .rwr recorder must preserve pre-disconnect command frames"
    );

    // Test live in-game MP chat relay with real callsign across all 3 peers via typed InGameChat!
    assert_eq!(guest_a.runner.local_player_callsign(), "GuestAlpha");
    guest_a
        .runner
        .queue_outgoing_chat(false, "Back online, push center!");

    // Advance ALL 3 peers another 30 ticks post-reconnect to the EXACT same tick `target`
    // and confirm 3-way bit-identical lockstep!
    let target = resumed_tick + 30;
    common::advance_to_tick(&mut [&mut host, &mut guest_a, &mut guest_b], target);
    assert_eq!(
        host.runner.world.checksums().overall,
        guest_a.runner.world.checksums().overall,
        "Host (t={}) and Guest A (t={}) must finish 3-way bit-identical after reconnect (host={:?}, a={:?})",
        host.runner.world.tick().0,
        guest_a.runner.world.tick().0,
        host.runner.world.checksums(),
        guest_a.runner.world.checksums()
    );
    assert_eq!(
        host.runner.world.checksums().overall,
        guest_b.runner.world.checksums().overall,
        "Host (t={}) and Guest B (t={}) must finish 3-way bit-identical after reconnect (host={:?}, b={:?})",
        host.runner.world.tick().0,
        guest_b.runner.world.tick().0,
        host.runner.world.checksums(),
        guest_b.runner.world.checksums()
    );
    assert!(
        host.runner
            .input
            .chat_log
            .iter()
            .any(|c| c.sender == "GuestAlpha" && c.text.contains("push center")),
        "Host must receive GuestAlpha's in-game chat over NetBridge"
    );
    assert!(
        guest_b
            .runner
            .input
            .chat_log
            .iter()
            .any(|c| c.sender == "GuestAlpha" && c.text.contains("push center")),
        "Guest B must receive GuestAlpha's relayed in-game chat over NetBridge"
    );

    guest_a.net.disconnect_p2p();
    guest_b.net.disconnect_p2p();
    host.net.disconnect_p2p();
}

#[test]
fn disconnect_p2p_clears_host_shutdown_and_async_stun_bind_is_non_blocking() {
    let reg = Arc::new(default_cyberpunk_registry());
    let map = rw_client::adapters::build_tactical_arena(
        "async_stun_test",
        "Async STUN Test",
        BiomeKind::NeonRidge,
        64,
        64,
        2,
    );
    let mod_hash = reg.content_hash;

    // 1. Even with `stun_enabled = true`, `start_host_room` MUST return immediately (< 150 ms)
    //    without blocking the 144 Hz UI thread on STUN I/O!
    let mut host = NetBridge::new(Vec::new(), &map, mod_hash);
    host.stun_enabled = true;
    let t0 = std::time::Instant::now();
    host.start_host_room(P2pMode::DirectTicket, &map, mod_hash)
        .expect("start_host_room must succeed asynchronously");
    let elapsed_host = t0.elapsed();
    assert!(
        elapsed_host < std::time::Duration::from_millis(150),
        "start_host_room blocked UI thread for {elapsed_host:?}"
    );
    assert!(host.hosting_in_progress);

    // Poll until background STUN + QUIC bind finishes and installs hosted ticket + accept loop
    for _ in 0..150 {
        host.poll_network_events();
        if host.hosted_ticket_rw1.is_some() && !host.hosting_in_progress {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(15));
    }
    let ticket = host
        .hosted_ticket_rw1
        .clone()
        .expect("async host room must produce rw1: ticket");
    assert!(
        host.has_active_host_loop(),
        "active host must hold host_shutdown handle"
    );

    // 2. Guest `start_connect_to_ticket` with `stun_enabled = true` also returns non-blocking!
    let mut guest = NetBridge::new(Vec::new(), &map, mod_hash);
    guest.stun_enabled = true;
    let t1 = std::time::Instant::now();
    guest
        .start_connect_to_ticket(
            &ticket,
            map.content_hash,
            mod_hash,
            Some(map.id.clone()),
            std::time::Duration::from_secs(3),
        )
        .expect("async dial must queue without blocking");
    let elapsed_dial = t1.elapsed();
    assert!(
        elapsed_dial < std::time::Duration::from_millis(150),
        "start_connect_to_ticket blocked UI thread for {elapsed_dial:?}"
    );

    // 3. `disconnect_p2p()` MUST signal & clear `host_shutdown` and clear hosted ticket!
    host.disconnect_p2p();
    assert!(
        !host.has_active_host_loop(),
        "disconnect_p2p must stop and clear host_shutdown"
    );
    assert!(host.hosted_ticket_rw1.is_none());
    assert!(!host.is_host);
    guest.disconnect_p2p();
}

#[test]
#[allow(clippy::too_many_lines)]
fn audio_fog_gating_death_heat_smart_move_and_hovertank_slug_work() {
    let root = workspace_root();
    let mods = ModBridge::load_from_dir(root.join("mods"));
    let reg = mods.active_registry();

    // 1. Verify `"hovertank"` slug resolves to mods/core's real hovertank (not fallback!)
    let hover_ty = resolve_unit_type(&reg, &["hovertank"], unit_ids::TANK);
    assert_ne!(
        hover_ty,
        unit_ids::TANK,
        "hovertank slug must match mods/core hovertank prototype"
    );

    // 2. Verify fog-of-war gates spatial combat SFX (hidden enemy combat NEVER leaks audio!)
    let map = rw_client::adapters::build_tactical_arena(
        "fog_audio_test",
        "Fog Audio Test",
        BiomeKind::NeonRidge,
        64,
        64,
        4,
    );
    let mut cfg = MatchConfig::default_skirmish(7171, &map.id);
    cfg.set_fog_mode(rw_types::FogMode::Los);
    cfg.players = vec![
        rw_types::PlayerSlot {
            id: rw_types::PlayerId(0),
            team: TeamId(0),
            name: String::from("Alpha"),
            control: rw_types::PlayerControl::Human,
            color_index: 0,
        },
        rw_types::PlayerSlot {
            id: rw_types::PlayerId(1),
            team: TeamId(1),
            name: String::from("Bravo"),
            control: rw_types::PlayerControl::Ai,
            color_index: 1,
        },
        rw_types::PlayerSlot {
            id: rw_types::PlayerId(2),
            team: TeamId(2),
            name: String::from("Charlie"),
            control: rw_types::PlayerControl::Ai,
            color_index: 2,
        },
        rw_types::PlayerSlot {
            id: rw_types::PlayerId(3),
            team: TeamId(0),
            name: String::from("AllyDelta"),
            control: rw_types::PlayerControl::Human,
            color_index: 3,
        },
    ];
    let mut runner = MatchRunner::start_match(
        &map,
        Arc::clone(&reg),
        cfg,
        GameModeKind::Skirmish,
        RenderQuality::High,
        true,
        false,
    );
    let tank = resolve_unit_type(&reg, &["tank"], unit_ids::TANK);
    // Stage Team 1 vs Team 2 shootout deep inside Team 0's unexplored shroud (54, 54)
    let hidden_t1 = runner
        .world
        .spawn_unit(TeamId(1), tank, vec2_from_f32([54.0, 54.0]))
        .expect("spawn hidden Team 1 tank");
    let _hidden_t2 = runner
        .world
        .spawn_unit(TeamId(2), tank, vec2_from_f32([56.0, 54.0]))
        .expect("spawn hidden Team 2 tank");
    runner.input.camera.center = [55.0, 54.0];

    let mut path_bridge = SmartPathBridge::new(true, false);
    let mut audio = SynthAudioEngine::default();
    // Allow 75 ticks so the eastward-facing Team 2 tank completes its 180-degree turret traverse.
    for _ in 0..75 {
        runner.advance(
            1.0 / 60.0,
            RenderQuality::High,
            &mut path_bridge,
            &mut audio,
        );
    }
    assert!(
        runner.world.unit(hidden_t1).is_none_or(|u| u.hp < u.max_hp),
        "Hidden enemy tanks must actually have engaged in combat to test fog audio gating"
    );
    assert_eq!(
        audio.played_cues, 0,
        "Hidden enemy-on-enemy combat in Team 0 shroud must NOT trigger any SFX cues"
    );

    // Now stage a visible skirmish with a Team 0 scout -> spatial combat SFX fires cleanly!
    let _ = runner
        .world
        .spawn_unit(TeamId(0), tank, vec2_from_f32([51.0, 54.0]));
    let _ = runner
        .world
        .spawn_unit(TeamId(1), tank, vec2_from_f32([53.0, 54.0]));
    // Allow 75 ticks so the eastward-facing Team 2 tank completes its 180-degree turret traverse.
    for _ in 0..75 {
        runner.advance(
            1.0 / 60.0,
            RenderQuality::High,
            &mut path_bridge,
            &mut audio,
        );
    }
    assert!(
        audio.played_cues > 0,
        "Visible combat must trigger spatial SFX cues"
    );

    // 3. Verify `sample_corridor_death_heat` reads real per-team death heat from PathingEngine
    let mid_tile = rw_types::TilePos::new(20, 20);
    runner
        .world
        .pathing_mut()
        .update_danger_map(TeamId(0), &[], &[(mid_tile, 55)]);
    let heat_t0 = rw_client::adapters::sample_corridor_death_heat(
        &runner.world,
        TeamId(0),
        rw_types::TilePos::new(15, 20),
        rw_types::TilePos::new(25, 20),
    );
    let heat_t1 = rw_client::adapters::sample_corridor_death_heat(
        &runner.world,
        TeamId(1),
        rw_types::TilePos::new(15, 20),
        rw_types::TilePos::new(25, 20),
    );
    assert!(
        heat_t0 >= 55,
        "Team 0 corridor death heat must reflect stamped PathingEngine death_heat, got {heat_t0}"
    );
    assert_eq!(
        heat_t1, 0,
        "Team 1 corridor death heat must stay strictly team-scoped (0), got {heat_t1}"
    );

    // 4. Verify `advise_smart_move` accepts explicit allied `PlayerId(3)` on `TeamId(0)`
    let ally_tank = runner
        .world
        .spawn_unit_for_player(rw_types::PlayerId(3), tank, vec2_from_f32([10.0, 20.0]))
        .expect("spawn allied unit");
    let refinements = path_bridge.advise_smart_move(
        &mut runner.world,
        TeamId(0),
        rw_types::PlayerId(3),
        rw_types::OrderId(99),
        &[ally_tank],
        rw_types::MoveDomain::Land,
        vec2_from_f32([10.0, 20.0]),
        vec2_from_f32([30.0, 20.0]),
        false,
    );
    assert!(
        !refinements.is_empty(),
        "Deterministic smart-path advisor must produce SafeFlank refinement across high death_heat corridor"
    );
}

// =================================================================================================
// Wave 12 Comprehensive Regression Tests (#223 & #224)
// =================================================================================================

#[test]
#[allow(clippy::too_many_lines)]
fn w12_p0_schnorr_pop_blocks_unauthenticated_hello_host_p0_and_active_slot_hijack() {
    let reg = Arc::new(default_cyberpunk_registry());
    let map = rw_client::adapters::build_tactical_arena(
        "w12_auth_arena",
        "W12 Auth Arena",
        BiomeKind::NeonRidge,
        64,
        64,
        4,
    );
    let mod_hash = reg.content_hash;

    let mut host = NetBridge::new(Vec::new(), &map, mod_hash);
    host.stun_enabled = false;
    host.callsign = String::from("HostAuth");
    let ticket_str = host
        .host_room(P2pMode::DirectTicket, &map, mod_hash)
        .expect("host authenticated room");
    let ticket = rw_types::RoomTicket::decode_rw1(&ticket_str).expect("decode ticket");
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()
        .expect("tokio rt");
    let _rt_guard = rt.enter();

    // Attack 1: Unauthenticated attacker claiming Host's own PeerId (`PlayerId(0)` hijack!) -> REJECTED!
    let unauth_host_spoofer = rw_net::PeerIdentity::generate(host.local_peer).expect("unauth id");
    let spoof_ep = rw_net::QuicP2pEndpoint::bind(
        std::net::SocketAddr::from(([127, 0, 0, 1], 0)),
        unauth_host_spoofer,
    )
    .expect("bind spoof ep");
    let spoof_res = rt.block_on(spoof_ep.connect_ticket(
        &ticket,
        map.content_hash,
        mod_hash,
        Vec::new(),
        "AttackerHost",
        std::time::Duration::from_secs(2),
    ));
    assert!(
        spoof_res.is_err(),
        "Unauthenticated Hello claiming host_peer MUST be rejected by Schnorr PoP host"
    );
    host.poll_network_events();
    assert_eq!(host.connected_peer_count(), 0);
    assert_eq!(host.roster.len(), 1);

    // Legitimate authenticated Guest joins and claims slot P1
    let victim_kp = rw_net::NostrKeypair::generate_ephemeral().expect("victim kp");
    let victim_peer = victim_kp.peer_id();
    let victim_id =
        rw_net::PeerIdentity::generate_authenticated(victim_kp.clone()).expect("victim auth id");
    let victim_endpoint =
        rw_net::QuicP2pEndpoint::bind(std::net::SocketAddr::from(([127, 0, 0, 1], 0)), victim_id)
            .expect("bind victim ep");
    let victim_conn = rt
        .block_on(victim_endpoint.connect_ticket(
            &ticket,
            map.content_hash,
            mod_hash,
            Vec::new(),
            "LegitGuest",
            std::time::Duration::from_secs(3),
        ))
        .expect("authenticated guest connects");
    assert_eq!(victim_conn.assigned_player(), rw_types::PlayerId(1));

    for _ in 0..80 {
        host.poll_network_events();
        if host.connected_peer_count() == 1 {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert_eq!(host.connected_peer_count(), 1);

    // Attack 2: Unauthenticated attacker claiming victim's PeerId -> REJECTED!
    let unauth_victim_spoofer = rw_net::PeerIdentity::generate(victim_peer).expect("unauth id");
    let spoofer2_ep = rw_net::QuicP2pEndpoint::bind(
        std::net::SocketAddr::from(([127, 0, 0, 1], 0)),
        unauth_victim_spoofer,
    )
    .expect("bind spoofer2 ep");
    let hijack_res = rt.block_on(spoofer2_ep.connect_ticket(
        &ticket,
        map.content_hash,
        mod_hash,
        Vec::new(),
        "SlotHijacker",
        std::time::Duration::from_secs(2),
    ));
    assert!(
        hijack_res.is_err(),
        "Unauthenticated slot takeover MUST be rejected"
    );

    // Attack 3: Even with victim's keypair, an ALREADY-connected active slot CANNOT be evicted/hijacked!
    let dup_id =
        rw_net::PeerIdentity::generate_authenticated(victim_kp.clone()).expect("dup auth id");
    let dup_ep =
        rw_net::QuicP2pEndpoint::bind(std::net::SocketAddr::from(([127, 0, 0, 1], 0)), dup_id)
            .expect("bind dup ep");
    let dup_res = rt.block_on(dup_ep.connect_ticket(
        &ticket,
        map.content_hash,
        mod_hash,
        Vec::new(),
        "DupHijacker",
        std::time::Duration::from_secs(2),
    ));
    assert!(
        dup_res.is_err(),
        "Active connected slot P1 must NEVER be hijacked while victim link is alive"
    );
    assert!(
        !victim_conn.is_closed(),
        "Victim connection must remain open after blocked takeover attempt"
    );

    // Attack 4: During active match, a tampered-signature `AuthenticatedReconnectRequest` AND a
    // mismatched-peer_id `AuthenticatedReconnectRequest` MUST BOTH be strictly rejected, while a
    // legitimate signed reconnect on a fresh connection succeeds!
    host.set_match_active(true);
    let mut tampered_proof = rw_net::sign_reconnect_proof(
        &victim_kp,
        ticket.cert_fingerprint,
        &host.host_room_code,
        map.content_hash,
        mod_hash,
        11,
    )
    .expect("sign victim proof");
    tampered_proof.signature[0] ^= 0xFF;
    rt.block_on(
        victim_conn.send_control(&rw_net::NetMessage::AuthenticatedReconnectRequest {
            peer_id: victim_peer,
            player_name: String::from("LegitGuest"),
            room_code: host.host_room_code.clone(),
            map_hash: map.content_hash,
            mod_bundle_hash: mod_hash,
            proof: tampered_proof,
        }),
    )
    .expect("send tampered auth reconnect");

    for _ in 0..30 {
        host.poll_network_events();
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(
        host.take_pending_resync_requests().is_empty(),
        "Tampered-signature AuthenticatedReconnectRequest MUST be rejected"
    );
    victim_conn.close("end bad-sig probe");
    for _ in 0..80 {
        host.poll_network_events();
        if host.connected_peer_count() == 0 {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert_eq!(
        host.connected_peer_count(),
        0,
        "Host MUST observe closed victim connection before next reconnect attempt"
    );

    // Reconnect on a fresh connection and send a spoofed AuthenticatedReconnectRequest with
    // mismatched peer_id (impersonating another keypair) -> MUST also be rejected & disconnected!
    let spoof_conn = rt
        .block_on(victim_endpoint.connect_ticket(
            &ticket,
            map.content_hash,
            mod_hash,
            Vec::new(),
            "LegitGuest",
            std::time::Duration::from_secs(3),
        ))
        .expect("fresh reconnect for spoof test");
    for _ in 0..80 {
        host.poll_network_events();
        if host.connected_peer_count() == 1 {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert_eq!(host.connected_peer_count(), 1);

    let other_kp = rw_net::NostrKeypair::generate_ephemeral().expect("other kp");
    let other_proof = rw_net::sign_reconnect_proof(
        &other_kp,
        ticket.cert_fingerprint,
        &host.host_room_code,
        map.content_hash,
        mod_hash,
        42,
    )
    .expect("sign other proof");
    rt.block_on(
        spoof_conn.send_control(&rw_net::NetMessage::AuthenticatedReconnectRequest {
            peer_id: other_kp.peer_id(),
            player_name: String::from("Spoofer"),
            room_code: host.host_room_code.clone(),
            map_hash: map.content_hash,
            mod_bundle_hash: mod_hash,
            proof: other_proof,
        }),
    )
    .expect("send mismatched peer_id auth reconnect");

    for _ in 0..80 {
        host.poll_network_events();
        if host.connected_peer_count() == 0 && spoof_conn.is_closed() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(
        host.take_pending_resync_requests().is_empty(),
        "Mismatched-peer_id AuthenticatedReconnectRequest MUST be rejected"
    );
    assert_eq!(
        host.connected_peer_count(),
        0,
        "Host MUST disconnect peer sending mismatched-peer_id AuthenticatedReconnectRequest"
    );

    // Legitimate signed `AuthenticatedReconnectRequest` on a fresh connection matching
    // `link.remote_peer` IS accepted!
    let fresh_conn = rt
        .block_on(victim_endpoint.connect_ticket(
            &ticket,
            map.content_hash,
            mod_hash,
            Vec::new(),
            "LegitGuest",
            std::time::Duration::from_secs(3),
        ))
        .expect("fresh reconnect for valid auth proof");
    for _ in 0..80 {
        host.poll_network_events();
        if host.connected_peer_count() == 1 {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert_eq!(host.connected_peer_count(), 1);

    let valid_proof = rw_net::sign_reconnect_proof(
        &victim_kp,
        ticket.cert_fingerprint,
        &host.host_room_code,
        map.content_hash,
        mod_hash,
        99,
    )
    .expect("sign valid proof");
    rt.block_on(
        fresh_conn.send_control(&rw_net::NetMessage::AuthenticatedReconnectRequest {
            peer_id: victim_peer,
            player_name: String::from("LegitGuest"),
            room_code: host.host_room_code.clone(),
            map_hash: map.content_hash,
            mod_bundle_hash: mod_hash,
            proof: valid_proof,
        }),
    )
    .expect("send valid auth reconnect");

    let mut accepted = Vec::new();
    for _ in 0..60 {
        host.poll_network_events();
        accepted = host.take_pending_resync_requests();
        if !accepted.is_empty() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert_eq!(accepted.len(), 1);
    assert_eq!(accepted[0].0, rw_types::PlayerId(1));
    assert_eq!(accepted[0].1, victim_peer);

    fresh_conn.close("test done");
    host.disconnect_p2p();
}

#[test]
#[allow(clippy::too_many_lines)]
fn w12_p0_host_ignores_all_guest_sent_authoritative_control_messages() {
    let (mut host, _tmp_host) = common::isolated_client_app("client_host");
    host.net.stun_enabled = false;
    host.net.callsign = String::from("AuthoritativeHost");
    let map = host.maps.get_clamped(0).expect("map").clone();
    let mod_hash = host.mods.registry_hash();
    let ticket_str = host
        .net
        .host_room(P2pMode::DirectTicket, &map, mod_hash)
        .expect("host room");
    let ticket = rw_types::RoomTicket::decode_rw1(&ticket_str).expect("decode ticket");

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()
        .expect("tokio rt");
    let _rt_guard = rt.enter();
    let guest_kp = rw_net::NostrKeypair::generate_ephemeral().expect("guest kp");
    let guest_id = rw_net::PeerIdentity::generate_authenticated(guest_kp).expect("guest auth id");
    let guest_endpoint =
        rw_net::QuicP2pEndpoint::bind(std::net::SocketAddr::from(([127, 0, 0, 1], 0)), guest_id)
            .expect("bind guest ep");
    let guest_conn = rt
        .block_on(guest_endpoint.connect_ticket(
            &ticket,
            map.content_hash,
            mod_hash,
            Vec::new(),
            "MaliciousGuest",
            std::time::Duration::from_secs(3),
        ))
        .expect("guest connects");

    for _ in 0..80 {
        host.net.poll_network_events();
        if host.net.connected_peer_count() == 1 {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert_eq!(host.net.connected_peer_count(), 1);

    let seed = 0xCAFE_1234;
    host.net.send_start_match(seed, map.id.clone());
    host.launch_multiplayer_with_params(Some(&map.id), Some(seed));
    let credits_before = host.runner.world.team_credits(TeamId(0));
    let roster_before = host.net.roster.clone();

    // Craft a forged MatchSave granting Team 1 +999,999 credits and try to overwrite Host!
    let mut forged_rec = rw_net::ReplayRecorder::with_defaults(
        host.runner.world.config().clone(),
        map.content_hash,
        mod_hash,
    );
    let mut forged_world = rw_sim::SimWorld::with_world(
        map.map.clone(),
        host.mods.active_registry(),
        seed,
        2,
        host.runner.world.config().clone(),
    );
    forged_rec.record_checkpoint(forged_world.checksums());
    let cheat_cmd = SimCommand::SandboxGrantCredits {
        team: TeamId(1),
        delta: 999_999,
    };
    let _ = forged_world.step(&[cheat_cmd]);
    forged_rec.record_tick(
        rw_types::Tick(0),
        &[rw_net::ReplayCommand::SandboxGrantCredits {
            team: TeamId(1),
            delta: 999_999,
        }],
        Some(forged_world.checksums()),
    );
    let forged_save_bytes = rw_net::MatchSave::capture("cheat", &forged_rec, &forged_world)
        .to_bytes()
        .expect("encode forged save");

    // Malicious guest blasts Host-authoritative lobby/disconnect control messages first —
    // `rw-net`'s `recv_control` rejects forged Host-only frames with `NetError::InvalidFrame(_)`,
    // causing Host to sever the violating Guest stream without executing any forged mutation!
    rt.block_on(async {
        let _ = guest_conn
            .send_control(&rw_net::NetMessage::StartMatch {
                seed: 0xBAD_5EED,
                map_id: String::from("hijacked_map"),
                rules: rw_net::MatchRulesSync::default(),
            })
            .await;
        let _ = guest_conn
            .send_control(&rw_net::NetMessage::PeerRosterUpdate { peers: Vec::new() })
            .await;
        let _ = guest_conn
            .send_control(&rw_net::NetMessage::PeerDisconnected {
                player: rw_types::PlayerId(0),
                peer: host.net.local_peer,
                reason: String::from("forged pause attack"),
            })
            .await;
        let _ = guest_conn
            .send_control(&rw_net::NetMessage::PeerDisconnectedAtTick {
                player: rw_types::PlayerId(1),
                peer: guest_conn.remote_peer(),
                effective_tick: rw_types::Tick(0),
                reason: String::from("forged drop"),
            })
            .await;
    });

    for _ in 0..30 {
        host.update_simulation(1.0 / 60.0);
        std::thread::sleep(std::time::Duration::from_millis(5));
    }

    assert!(
        host.net.take_pending_match_launch().is_none(),
        "Host must NEVER execute guest-sent StartMatch"
    );
    assert_eq!(
        host.net.roster.len(),
        roster_before.len(),
        "Host roster must NEVER be wiped by guest-sent PeerRosterUpdate"
    );
    assert_eq!(
        host.net.roster[0], roster_before[0],
        "Host's own P0 roster entry must remain intact and connected"
    );
    assert!(
        !host.net.roster[1].connected,
        "Host transport defense must sever the violating Guest stream upon forged Host-only control frames"
    );

    // Next, malicious guest blasts forbidden StateResyncEpoch frames:
    // Host transport layer MUST reject & sever the violating stream while keeping SimWorld untouched!
    rt.block_on(async {
        let _ = guest_conn
            .send_control(&rw_net::NetMessage::StateResyncEpoch {
                resync_epoch: 99,
                target_tick: rw_types::Tick(1),
                save_bytes: forged_save_bytes,
                players: vec![rw_types::PlayerId(0), rw_types::PlayerId(1)],
                input_delay_ticks: 6,
            })
            .await;
    });

    for _ in 0..30 {
        host.update_simulation(1.0 / 60.0);
        std::thread::sleep(std::time::Duration::from_millis(5));
    }

    assert!(
        host.net.take_pending_state_resync().is_none(),
        "Host must NEVER accept guest-sent StateResync / StateResyncEpoch"
    );
    assert_eq!(
        host.runner.world.team_credits(TeamId(0)),
        credits_before,
        "Host SimWorld must remain untouched by forged guest StateResync"
    );
    assert!(
        host.runner.world.team_credits(TeamId(1)) < 500_000,
        "Forged guest credits must NOT be applied to Host SimWorld"
    );

    guest_conn.close("done");
    host.net.disconnect_p2p();
}

#[test]
#[allow(clippy::too_many_lines)]
fn w12_p1_pre_launch_eviction_late_joiner_rejection_and_host_to_join_switch() {
    let reg = Arc::new(default_cyberpunk_registry());
    let map_2p = rw_client::adapters::build_tactical_arena(
        "w12_lobby_2p",
        "W12 Lobby 2P",
        BiomeKind::NeonRidge,
        64,
        64,
        2,
    );
    let mod_hash = reg.content_hash;

    // 1. Pre-launch disconnect in 2p lobby MUST evict Guest A from slot_assignments & roster
    //    so Guest B can join without hitting false "lobby full (2/2 players)"!
    let mut host = NetBridge::new(Vec::new(), &map_2p, mod_hash);
    host.stun_enabled = false;
    let ticket_2p = host
        .host_room(P2pMode::DirectTicket, &map_2p, mod_hash)
        .expect("host 2p room");

    let mut guest_a = NetBridge::new(Vec::new(), &map_2p, mod_hash);
    guest_a.stun_enabled = false;
    guest_a
        .connect_to_ticket(
            &ticket_2p,
            map_2p.content_hash,
            mod_hash,
            std::time::Duration::from_secs(3),
        )
        .expect("guest A joins 2p lobby");
    for _ in 0..80 {
        host.poll_network_events();
        if host.connected_peer_count() == 1 && host.roster.len() == 2 {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert_eq!(host.roster.len(), 2);

    // Guest A leaves pre-launch -> slot MUST be freed!
    guest_a.disconnect_p2p();
    for _ in 0..80 {
        host.poll_network_events();
        if host.connected_peer_count() == 0 && host.roster.len() == 1 {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert_eq!(
        host.roster.len(),
        1,
        "Pre-launch guest disconnect must evict peer from Host roster"
    );

    let mut guest_b = NetBridge::new(Vec::new(), &map_2p, mod_hash);
    guest_b.stun_enabled = false;
    guest_b
        .connect_to_ticket(
            &ticket_2p,
            map_2p.content_hash,
            mod_hash,
            std::time::Duration::from_secs(3),
        )
        .expect("Guest B must join freed slot cleanly (no 'lobby full' leak!)");
    for _ in 0..80 {
        host.poll_network_events();
        if host.connected_peer_count() == 1 && host.roster.len() == 2 {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert_eq!(host.connected_peer_count(), 1);
    assert_eq!(guest_b.local_player_slot, rw_types::PlayerId(1));

    // 2. Mid-match late-joiner MUST be rejected once `match_active == true` (even on a 4p map with open slots)!
    let map_4p = rw_client::adapters::build_tactical_arena(
        "w12_lobby_4p",
        "W12 Lobby 4P",
        BiomeKind::NeonRidge,
        64,
        64,
        4,
    );
    let mut host4 = NetBridge::new(Vec::new(), &map_4p, mod_hash);
    host4.stun_enabled = false;
    let ticket_4p = host4
        .host_room(P2pMode::DirectTicket, &map_4p, mod_hash)
        .expect("host 4p room");
    let mut g1 = NetBridge::new(Vec::new(), &map_4p, mod_hash);
    g1.stun_enabled = false;
    g1.connect_to_ticket(
        &ticket_4p,
        map_4p.content_hash,
        mod_hash,
        std::time::Duration::from_secs(3),
    )
    .expect("g1 joins 4p");
    for _ in 0..80 {
        host4.poll_network_events();
        if host4.connected_peer_count() == 1 {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    host4.send_start_match(0x4444, map_4p.id.clone());
    assert!(host4.match_active);

    let mut late_joiner = NetBridge::new(Vec::new(), &map_4p, mod_hash);
    late_joiner.stun_enabled = false;
    let late_res = late_joiner.connect_to_ticket(
        &ticket_4p,
        map_4p.content_hash,
        mod_hash,
        std::time::Duration::from_secs(2),
    );
    assert!(
        late_res.is_err(),
        "Unknown late-joiner MUST be rejected once match_active == true"
    );

    // 3. Host->Join switch (`start_connect_to_ticket`) MUST tear down host accept loop,
    //    hosted ticket, and pending host state so dual-role NEVER happens!
    let mut switcher = NetBridge::new(Vec::new(), &map_2p, mod_hash);
    switcher.stun_enabled = false;
    let _own_ticket = switcher
        .host_room(P2pMode::DirectTicket, &map_2p, mod_hash)
        .expect("switcher hosts first");
    assert!(
        switcher.is_host && switcher.has_active_host_loop() && switcher.hosted_ticket_rw1.is_some()
    );

    // Switch directly from Host -> Join another room (`host` 2p after freeing slot)
    guest_b.disconnect_p2p();
    for _ in 0..80 {
        host.poll_network_events();
        if host.connected_peer_count() == 0 {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    switcher
        .start_connect_to_ticket(
            &ticket_2p,
            map_2p.content_hash,
            mod_hash,
            Some(map_2p.id.clone()),
            std::time::Duration::from_secs(3),
        )
        .expect("host->join switch must succeed");
    assert!(
        !switcher.is_host
            && !switcher.has_active_host_loop()
            && switcher.hosted_ticket_rw1.is_none(),
        "Host->Join switch must immediately tear down host_shutdown, is_host, and hosted_ticket_rw1"
    );
    for _ in 0..100 {
        host.poll_network_events();
        switcher.poll_network_events();
        if switcher.is_p2p_connected() && host.is_p2p_connected() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(switcher.is_p2p_connected() && !switcher.is_host);

    switcher.disconnect_p2p();
    g1.disconnect_p2p();
    host4.disconnect_p2p();
    host.disconnect_p2p();
}

#[test]
#[allow(clippy::too_many_lines)]
fn w12_p1_4p_partial_reconnect_stays_paused_until_host_drops_offline_peer_and_resumes_in_sync() {
    let (mut host, _tmp_host) = common::isolated_client_app("client_host");
    host.net.stun_enabled = false;
    host.net.callsign = String::from("Host0");
    host.screen = ClientScreen::MultiplayerLobby;

    let (mut p1, _tmp_p1) = common::isolated_client_app("client_p1");
    p1.net.stun_enabled = false;
    p1.net.callsign = String::from("Guest1");
    p1.screen = ClientScreen::MultiplayerLobby;

    let (mut p2, _tmp_p2) = common::isolated_client_app("client_p2");
    p2.net.stun_enabled = false;
    p2.net.callsign = String::from("Guest2");
    p2.screen = ClientScreen::MultiplayerLobby;

    let (mut p3, _tmp_p3) = common::isolated_client_app("client_p3");
    p3.net.stun_enabled = false;
    p3.net.callsign = String::from("Guest3");
    p3.screen = ClientScreen::MultiplayerLobby;

    let map = host
        .maps
        .entries
        .iter()
        .find(|m| m.max_players >= 4)
        .expect("4p map")
        .clone();
    let mod_hash = host.mods.registry_hash();
    let ticket = host
        .net
        .host_room(P2pMode::DirectTicket, &map, mod_hash)
        .expect("host 4p");

    for guest in [&mut p1, &mut p2, &mut p3] {
        guest
            .net
            .start_connect_to_ticket(
                &ticket,
                map.content_hash,
                mod_hash,
                Some(map.id.clone()),
                std::time::Duration::from_secs(3),
            )
            .expect("guest connect");
    }
    for _ in 0..160 {
        host.update_simulation(1.0 / 60.0);
        p1.update_simulation(1.0 / 60.0);
        p2.update_simulation(1.0 / 60.0);
        p3.update_simulation(1.0 / 60.0);
        if host.net.connected_peer_count() == 3
            && p1.net.roster.len() == 4
            && p2.net.roster.len() == 4
            && p3.net.roster.len() == 4
        {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert_eq!(host.net.connected_peer_count(), 3);

    let seed = 0x4444_8888;
    host.net.send_start_match(seed, map.id.clone());
    host.launch_multiplayer_with_params(Some(&map.id), Some(seed));
    for _ in 0..120 {
        host.update_simulation(1.0 / 60.0);
        p1.update_simulation(1.0 / 60.0);
        p2.update_simulation(1.0 / 60.0);
        p3.update_simulation(1.0 / 60.0);
        if p1.screen == ClientScreen::InGame
            && p2.screen == ClientScreen::InGame
            && p3.screen == ClientScreen::InGame
        {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }

    // Advance all 4 peers in lockstep to tick >= 18
    for _ in 0..240 {
        host.update_simulation(1.0 / 60.0);
        p1.update_simulation(1.0 / 60.0);
        p2.update_simulation(1.0 / 60.0);
        p3.update_simulation(1.0 / 60.0);
        if host.runner.world.tick().0 >= 18
            && p1.runner.world.tick().0 >= 18
            && p2.runner.world.tick().0 >= 18
            && p3.runner.world.tick().0 >= 18
        {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    assert!(host.runner.world.tick().0 >= 18);

    // Drop BOTH P2 and P3 simultaneously!
    let p2_ticket = p2.net.last_joined_ticket_rw1.clone().expect("p2 ticket");
    let p3_ticket = p3.net.last_joined_ticket_rw1.clone().expect("p3 ticket");
    p2.net.disconnect_p2p();
    p2.net.last_joined_ticket_rw1 = Some(p2_ticket);
    p3.net.disconnect_p2p();
    p3.net.last_joined_ticket_rw1 = Some(p3_ticket.clone());

    for _ in 0..100 {
        host.update_simulation(1.0 / 60.0);
        p1.update_simulation(1.0 / 60.0);
        p2.update_simulation(1.0 / 60.0);
        p3.update_simulation(1.0 / 60.0);
        if host.net.connected_peer_count() == 1
            && host.runner.paused
            && p1.runner.paused
            && host.net.offline_roster_players().len() == 2
        {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert_eq!(host.net.offline_roster_players().len(), 2);

    // Reconnect ONLY P2 while P3 remains offline -> ALL 3 online peers MUST STAY PAUSED with banner!
    p2.trigger_mp_reconnect();
    for _ in 0..160 {
        host.update_simulation(1.0 / 60.0);
        p1.update_simulation(1.0 / 60.0);
        p2.update_simulation(1.0 / 60.0);
        if host.net.connected_peer_count() == 2
            && p2.net.is_p2p_connected()
            && !p2.net.reconnect_in_progress
            && host.net.offline_roster_players().len() == 1
        {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    // Pump several more frames to confirm nobody falsely unpauses while P3 is still offline
    for _ in 0..20 {
        host.update_simulation(1.0 / 60.0);
        p1.update_simulation(1.0 / 60.0);
        p2.update_simulation(1.0 / 60.0);
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert!(
        host.runner.paused && host.runner.mp_disconnect_banner.is_some(),
        "Host MUST stay paused with disconnect banner while P3 is still offline!"
    );
    assert!(
        p1.runner.paused && p1.runner.mp_disconnect_banner.is_some(),
        "Surviving Guest P1 MUST stay paused with disconnect banner while P3 is still offline!"
    );
    assert!(
        p2.runner.paused && p2.runner.mp_disconnect_banner.is_some(),
        "Reconnected Guest P2 MUST stay paused with disconnect banner while P3 is still offline!"
    );
    assert!(
        host.runner.can_drop_offline_mp,
        "Host disconnect banner must enable DROP OFFLINE PEER & RESUME button"
    );

    // Host permanently drops offline P3 & resumes -> Host, P1, and P2 all unpause & finish bit-identical!
    host.trigger_mp_drop_offline_peers();
    for _ in 0..160 {
        host.update_simulation(1.0 / 60.0);
        p1.update_simulation(1.0 / 60.0);
        p2.update_simulation(1.0 / 60.0);
        if !host.runner.paused
            && !p1.runner.paused
            && !p2.runner.paused
            && p1.runner.mp_disconnect_banner.is_none()
            && p2.runner.mp_disconnect_banner.is_none()
        {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(!host.runner.paused && !p1.runner.paused && !p2.runner.paused);

    let target_tick = host
        .runner
        .world
        .tick()
        .0
        .max(p1.runner.world.tick().0)
        .max(p2.runner.world.tick().0)
        + 30;
    for _ in 0..320 {
        for peer in [&mut host, &mut p1, &mut p2] {
            if peer.runner.world.tick().0 < target_tick {
                peer.update_simulation(1.0 / 60.0);
            } else {
                peer.net.poll_network_events();
            }
        }
        if host.runner.world.tick().0 >= target_tick
            && p1.runner.world.tick().0 >= target_tick
            && p2.runner.world.tick().0 >= target_tick
        {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    assert!(
        host.runner.world.tick().0 == target_tick
            && p1.runner.world.tick().0 == target_tick
            && p2.runner.world.tick().0 == target_tick,
        "Surviving 3 peers must advance post-drop without deadlock ({}/{}/{} vs target {})",
        host.runner.world.tick().0,
        p1.runner.world.tick().0,
        p2.runner.world.tick().0,
        target_tick
    );
    assert_eq!(
        host.runner.world.checksums().overall,
        p1.runner.world.checksums().overall
    );
    assert_eq!(
        host.runner.world.checksums().overall,
        p2.runner.world.checksums().overall
    );

    // Permanently dropped P3 must be rejected if it tries to reconnect!
    let p3_retry = p3.net.connect_to_ticket(
        &p3_ticket,
        map.content_hash,
        mod_hash,
        std::time::Duration::from_secs(2),
    );
    assert!(
        p3_retry.is_err(),
        "Permanently dropped player P3 must be blocked from rejoining active match"
    );

    p1.net.disconnect_p2p();
    p2.net.disconnect_p2p();
    p3.net.disconnect_p2p();
    host.net.disconnect_p2p();
}

#[test]
#[allow(clippy::too_many_lines)]
fn w12_p1_resync_epoch_fences_stale_pre_resync_turns_from_surviving_guest() {
    let reg = Arc::new(default_cyberpunk_registry());
    let map = rw_client::adapters::build_tactical_arena(
        "w12_epoch_arena",
        "W12 Epoch Arena",
        BiomeKind::NeonRidge,
        64,
        64,
        4,
    );
    let mod_hash = reg.content_hash;

    let mut host = NetBridge::new(Vec::new(), &map, mod_hash);
    host.stun_enabled = false;
    let ticket_str = host
        .host_room(P2pMode::DirectTicket, &map, mod_hash)
        .expect("host room");
    let ticket = rw_types::RoomTicket::decode_rw1(&ticket_str).expect("decode ticket");

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()
        .expect("tokio rt");
    let _rt_guard = rt.enter();
    let p1_kp = rw_net::NostrKeypair::generate_ephemeral().expect("p1 kp");
    let p1_id = rw_net::PeerIdentity::generate_authenticated(p1_kp).expect("p1 id");
    let p1_endpoint =
        rw_net::QuicP2pEndpoint::bind(std::net::SocketAddr::from(([127, 0, 0, 1], 0)), p1_id)
            .expect("bind p1 ep");
    let p1_conn = rt
        .block_on(p1_endpoint.connect_ticket(
            &ticket,
            map.content_hash,
            mod_hash,
            Vec::new(),
            "SurvivingP1",
            std::time::Duration::from_secs(3),
        ))
        .expect("p1 connects");
    assert_eq!(p1_conn.assigned_player(), rw_types::PlayerId(1));

    let mut p2 = NetBridge::new(Vec::new(), &map, mod_hash);
    p2.stun_enabled = false;
    p2.connect_to_ticket(
        &ticket_str,
        map.content_hash,
        mod_hash,
        std::time::Duration::from_secs(3),
    )
    .expect("p2 connects");

    for _ in 0..100 {
        host.poll_network_events();
        p2.poll_network_events();
        if host.connected_peer_count() == 2 && p2.roster.len() == 3 {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    host.set_match_active(true);

    // Host broadcasts StateResyncEpoch (bumping epoch 0 -> 1 at target_tick=100, delay=6 -> live tick 106)
    let players = vec![
        rw_types::PlayerId(0),
        rw_types::PlayerId(1),
        rw_types::PlayerId(2),
    ];
    host.send_state_resync(
        rw_types::PlayerId(2),
        rw_types::Tick(100),
        vec![1, 2, 3],
        players.clone(),
        6,
    )
    .expect("host broadcasts epoch-1 resync");
    assert_eq!(
        host.lockstep_session
            .as_ref()
            .expect("host session")
            .resync_epoch(),
        1
    );

    // P2 receives epoch-1 resync and resets its LockstepSession to epoch 1
    let mut p2_resync = None;
    for _ in 0..80 {
        p2.poll_network_events();
        if let Some(r) = p2.take_pending_state_resync() {
            p2_resync = Some(r);
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    let p2_resync = p2_resync.expect("P2 must receive StateResyncEpoch");
    assert_eq!(p2_resync.resync_epoch, 1);
    p2.apply_local_resync_session(
        p2_resync.resync_epoch,
        p2_resync.target_tick,
        &p2_resync.players,
        p2_resync.input_delay_ticks,
    );

    // Surviving P1 sends a STALE epoch-0 turn for tick 106 carrying a poisoned SetFormation command,
    // followed by its clean epoch-1 turn for tick 106 with empty commands!
    let stale_poison_turn = rw_types::LockstepTurn {
        tick: rw_types::Tick(106),
        input_delay_ticks: 6,
        player: rw_types::PlayerId(1),
        commands: vec![rw_types::StampedCommand {
            tick: rw_types::Tick(106),
            player: rw_types::PlayerId(1),
            sequence: 1,
            command: PlayerCommand::SetFormation {
                units: vec![rw_types::UnitId::new(9, 0)],
                formation: rw_types::Formation::SpreadAntiSplash,
            },
        }],
        checksum: None,
    };
    let clean_epoch1_turn = rw_types::LockstepTurn {
        tick: rw_types::Tick(106),
        input_delay_ticks: 6,
        player: rw_types::PlayerId(1),
        commands: Vec::new(),
        checksum: None,
    };
    rt.block_on(async {
        p1_conn
            .send_turn_with_epoch(0, &stale_poison_turn)
            .await
            .expect("send stale epoch 0 turn");
        p1_conn
            .send_turn_with_epoch(1, &clean_epoch1_turn)
            .await
            .expect("send fresh epoch 1 turn");
    });
    host.send_local_lockstep_turn(rw_types::Tick(100), Vec::new(), None);
    p2.send_local_lockstep_turn(rw_types::Tick(100), Vec::new(), None);

    let mut host_cmds = None;
    let mut p2_cmds = None;
    for _ in 0..100 {
        host.poll_network_events();
        p2.poll_network_events();
        if host_cmds.is_none() {
            host_cmds = host
                .try_pop_ready_lockstep_commands(rw_types::Tick(106))
                .expect("host pop tick 106");
        }
        if p2_cmds.is_none() {
            p2_cmds = p2
                .try_pop_ready_lockstep_commands(rw_types::Tick(106))
                .expect("p2 pop tick 106");
        }
        if host_cmds.is_some() && p2_cmds.is_some() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    let host_cmds = host_cmds.expect("Host must pop epoch-1 tick 106");
    let p2_cmds = p2_cmds.expect("P2 must pop epoch-1 tick 106");
    assert!(
        host_cmds.is_empty(),
        "Host MUST fence stale epoch-0 poisoned turn and execute clean epoch-1 empty turn, got {host_cmds:?}"
    );
    assert!(
        p2_cmds.is_empty(),
        "Host MUST NOT relay stale epoch-0 poisoned turn to P2, got {p2_cmds:?}"
    );

    p1_conn.close("done");
    p2.disconnect_p2p();
    host.disconnect_p2p();
}

#[test]
#[allow(clippy::too_many_lines)]
fn w12_p1_cross_crate_rwr_replay_verify_all_5_sandbox_variants_allied_players_and_no_double_spawn()
{
    let root = workspace_root();
    let maps = MapCatalog::load_from_dir(root.join("maps"));
    let mods = ModBridge::load_from_dir(root.join("mods"));
    let reg = mods.active_registry();
    let map = maps
        .entries
        .iter()
        .find(|m| m.max_players >= 4)
        .expect("4p map")
        .clone();

    // Allied team layout where P0=T0, P1=T0, P2=T1 (so Team 1 is PlayerId(2), NOT PlayerId(1)!)
    let seed = 0x1234_ABCD;
    let mut cfg = MatchConfig::default_skirmish(seed, &map.id);
    cfg.biome = map.biome;
    cfg.players = vec![
        rw_types::PlayerSlot {
            id: rw_types::PlayerId(0),
            team: TeamId(0),
            name: String::from("Alpha0"),
            control: rw_types::PlayerControl::Human,
            color_index: 0,
        },
        rw_types::PlayerSlot {
            id: rw_types::PlayerId(1),
            team: TeamId(0),
            name: String::from("Ally1"),
            control: rw_types::PlayerControl::Human,
            color_index: 1,
        },
        rw_types::PlayerSlot {
            id: rw_types::PlayerId(2),
            team: TeamId(1),
            name: String::from("Enemy2"),
            control: rw_types::PlayerControl::Human,
            color_index: 2,
        },
    ];

    let mut runner = MatchRunner::start_match(
        &map,
        Arc::clone(&reg),
        cfg,
        GameModeKind::Sandbox,
        RenderQuality::High,
        true,
        false,
    );
    runner.attach_mod_sink(mods.build_match_mod_sink(seed));

    // Tick 0 executes canonical `StartingUnitsPreset::Default` starting forces (2 units * 3 players = 6 units)
    runner.step_single_tick(RenderQuality::High);
    let initial_units_after_tick0 = runner.world.units().dense_slice().len();
    assert_eq!(
        initial_units_after_tick0, 6,
        "3-player Default starting forces must spawn exactly 6 units at Tick(0)"
    );

    let tank_ty = resolve_unit_type(&reg, &["tank"], unit_ids::TANK);
    let heavy_ty = resolve_unit_type(&reg, &["heavy_tank"], unit_ids::HEAVY_TANK);
    let t0_cc_pos = runner
        .world
        .units()
        .dense_slice()
        .iter()
        .find(|u| {
            u.team == TeamId(0)
                && u.unit_type
                    == resolve_unit_type(&reg, &["command_center"], unit_ids::COMMAND_CENTER)
        })
        .expect("Team 0 CC")
        .pos;
    runner.enqueue_commands([
        SimCommand::SandboxSpawnUnit {
            team: TeamId(0),
            owner: None,
            unit_type: tank_ty,
            pos: t0_cc_pos,
            count: 1,
        },
        SimCommand::SandboxSpawnUnit {
            team: TeamId(0),
            owner: None,
            unit_type: heavy_ty,
            pos: t0_cc_pos,
            count: 1,
        },
    ]);
    runner.step_single_tick(RenderQuality::High);

    let t1_builder = runner
        .world
        .units()
        .dense_slice()
        .iter()
        .find(|u| {
            u.team == TeamId(1)
                && u.unit_type == resolve_unit_type(&reg, &["builder"], unit_ids::BUILDER)
        })
        .expect("Team 1 builder")
        .id;
    let t1_cc = runner
        .world
        .units()
        .dense_slice()
        .iter()
        .find(|u| {
            u.team == TeamId(1)
                && u.unit_type
                    == resolve_unit_type(&reg, &["command_center"], unit_ids::COMMAND_CENTER)
        })
        .expect("Team 1 CC")
        .id;
    let t0_tank = runner
        .world
        .units()
        .dense_slice()
        .iter()
        .find(|u| {
            u.team == TeamId(0) && u.unit_type == resolve_unit_type(&reg, &["tank"], unit_ids::TANK)
        })
        .expect("Team 0 tank")
        .id;
    let t0_heavy = runner
        .world
        .units()
        .dense_slice()
        .iter()
        .find(|u| {
            u.team == TeamId(0)
                && u.unit_type == resolve_unit_type(&reg, &["heavy_tank"], unit_ids::HEAVY_TANK)
        })
        .expect("Team 0 heavy")
        .id;
    let silo_ty = resolve_unit_type(&reg, &["nuke_launcher", "nuke_silo"], unit_ids::NUKE_SILO);
    let spawn_pos = runner.world.unit(t1_cc).expect("cc").pos;

    // Issue ALL 5 new Sandbox commands + allied-team RepairQueued (Team 1 -> must preserve TeamId(1)!)
    runner.enqueue_commands([
        SimCommand::SandboxRevealFog {
            team: TeamId(0),
            enabled: true,
        },
        SimCommand::SandboxSetHealth {
            unit: t0_tank,
            hp: 50,
            shield: None,
        },
        SimCommand::SandboxSetTeam {
            unit: t0_heavy,
            new_team: TeamId(1),
        },
        SimCommand::SandboxSpawnUnit {
            team: TeamId(0),
            owner: None,
            unit_type: silo_ty,
            pos: spawn_pos,
            count: 1,
        },
        SimCommand::RepairQueued {
            team: TeamId(1),
            builders: vec![t1_builder],
            target: t1_cc,
            queued: true,
        },
    ]);
    runner.step_single_tick(RenderQuality::High);

    let silo_id = runner
        .world
        .units()
        .dense_slice()
        .iter()
        .find(|u| u.unit_type == silo_ty)
        .expect("spawned nuke silo")
        .id;
    runner.enqueue_commands([
        SimCommand::SandboxStockpileOrdnance {
            unit: silo_id,
            count: 2,
        },
        SimCommand::SandboxDestroyUnit { unit: t0_tank },
    ]);
    for _ in 0..65 {
        runner.step_single_tick(RenderQuality::High);
    }

    let live_final_cs = runner.world.checksums();
    let live_final_units = runner.world.units().dense_slice().len();
    let tmp_rwr = std::env::temp_dir().join(format!(
        "rw_w12_cross_crate_verify_{}.rwr",
        std::process::id()
    ));
    let _ = runner
        .save_replay_to_path(&tmp_rwr)
        .expect("save canonical .rwr");
    let rwr = rw_net::ReplayFile::load_from_path(&tmp_rwr).expect("load ReplayFile");
    let _ = fs::remove_file(&tmp_rwr);

    // Confirm ALL 5 new Sandbox* variants AND team-scoped RepairQueued(TeamId(1)) were recorded!
    let all_cmds: Vec<&rw_net::ReplayCommand> =
        rwr.frames.iter().flat_map(|f| f.commands.iter()).collect();
    assert!(
        all_cmds
            .iter()
            .any(|c| matches!(c, rw_net::ReplayCommand::SandboxDestroyUnit { .. }))
    );
    assert!(
        all_cmds
            .iter()
            .any(|c| matches!(c, rw_net::ReplayCommand::SandboxSetTeam { .. }))
    );
    assert!(
        all_cmds
            .iter()
            .any(|c| matches!(c, rw_net::ReplayCommand::SandboxRevealFog { .. }))
    );
    assert!(
        all_cmds
            .iter()
            .any(|c| matches!(c, rw_net::ReplayCommand::SandboxSetHealth { .. }))
    );
    assert!(
        all_cmds
            .iter()
            .any(|c| matches!(c, rw_net::ReplayCommand::SandboxStockpileOrdnance { .. }))
    );
    assert!(
        all_cmds.iter().any(|c| matches!(
            c,
            rw_net::ReplayCommand::RepairQueued {
                team: TeamId(1),
                ..
            }
        )),
        "Team 1 RepairQueued on allied layout (P0=T0,P1=T0,P2=T1) MUST record team-scoped ReplayCommand::RepairQueued with TeamId(1)!"
    );

    // 1. Cross-crate Client -> rw-net/rw-headless verification MUST PASS 100%!
    let mut verify_sink = mods.build_match_mod_sink(seed).expect("mod sink");
    let report = rw_net::verify_replay_with_assets_and_hooks(
        &rwr,
        Some(map.map.clone()),
        Some(Arc::clone(&reg)),
        Some(&mut verify_sink as &mut dyn rw_sim::ModEventSink),
    )
    .expect("verify_replay_with_assets_and_hooks");
    assert!(
        report.passed && report.desync.is_none(),
        "Client-saved .rwr MUST pass rw_net::verify_replay_with_assets_and_hooks: {report:?}"
    );
    assert_eq!(report.final_checksum, live_final_cs);

    // 2. Cross-crate Headless/rw-net (.rwr with Tick(0) SandboxSpawnUnit) -> Client `start_replay`
    //    MUST NOT double starting units and MUST stay bit-identical across forward + backward scrub!
    let archive = ReplayArchive::from_net_replay_file(&rwr);
    let mut replayer =
        MatchRunner::start_replay(&map, Arc::clone(&reg), archive, RenderQuality::High);
    replayer.attach_replay_mod_pack(mods.mod_pack().cloned().map(Arc::new));
    replayer.attach_mod_sink(mods.build_match_mod_sink(seed));
    assert_eq!(
        replayer.world.units().dense_slice().len(),
        0,
        "start_replay MUST start unseeded at Tick(0) so Tick(0) SandboxSpawnUnit never doubles armies"
    );

    replayer.step_single_tick(RenderQuality::High);
    assert_eq!(
        replayer.world.units().dense_slice().len(),
        initial_units_after_tick0,
        "After Tick(0) replay frame, unit count must equal exact 18 (zero doubling!)"
    );

    replayer.scrub_replay_to_tick(live_final_cs.tick.0, RenderQuality::High);
    assert_eq!(replayer.world.units().dense_slice().len(), live_final_units);
    assert_eq!(replayer.world.checksums(), live_final_cs);

    // Backward scrub to tick 1 must ALSO not double starting forces!
    replayer.scrub_replay_to_tick(1, RenderQuality::High);
    assert_eq!(
        replayer.world.units().dense_slice().len(),
        initial_units_after_tick0,
        "Backward scrub to tick 1 must preserve exact 18 starting units without doubling"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn w12_p1_stale_flank_blocked_after_force_direct_nukes_disabled_ai_and_micro_observe_tick() {
    // 1. Stale SMART FLANK MUST NOT survive DIRECT OVERRIDE toast / ghost / chime (#223 #6)
    let map = rw_client::adapters::build_tactical_arena(
        "w12_flank_race",
        "W12 Flank Race",
        BiomeKind::NeonRidge,
        64,
        64,
        2,
    );
    let reg = Arc::new(default_cyberpunk_registry());
    let mut cfg = MatchConfig::default_skirmish(1206, &map.id);
    cfg.nukes_enabled = false;
    let mut runner = MatchRunner::start_match(
        &map,
        Arc::clone(&reg),
        cfg,
        GameModeKind::Skirmish,
        RenderQuality::High,
        false,
        false,
    );
    let mut path_bridge = SmartPathBridge::new(true, true);
    let mut diffs = std::collections::BTreeMap::new();
    diffs.insert(rw_types::PlayerId(1), AiDifficulty::Hard);
    runner.attach_ai_with_difficulties(&diffs);

    // Verify #223 #7: AiCommander inherits `nukes_enabled == false`!
    assert_eq!(runner.ai_commanders.len(), 1);
    assert!(
        !runner.ai_commanders[0].nukes_enabled(),
        "AiCommander must receive with_nukes_enabled(false) when match nukes_enabled is false"
    );

    let mut audio = SynthAudioEngine::default();
    let gunship = runner
        .world
        .spawn_unit(TeamId(0), unit_ids::GUNSHIP, vec2_from_f32([12.0, 32.0]))
        .expect("spawn gunship");
    runner.world.pathing_mut().update_danger_map(
        TeamId(0),
        &[ThreatSource {
            pos: TilePos::new(32, 32),
            radius_tiles: 8,
            ground_dps: 40,
            naval_dps: 0,
            air_dps: 240,
        }],
        &[],
    );
    runner.input.selected.clear();
    runner.input.selected.insert(gunship);

    // Click 1: normal move across dangerous AA corridor -> dispatches flank refinement (order 1)
    let smart_rep = runner.input.right_click_order(
        &mut runner.world,
        &mut path_bridge,
        [52.0, 32.0],
        false,
        false,
        10.0,
        &mut audio,
    );
    runner.enqueue_commands(smart_rep.commands);

    // Click 2: Alt+RightClick `force_direct = true` clears prior flank ghost and overrides toast/chime!
    let direct_rep = runner.input.right_click_order(
        &mut runner.world,
        &mut path_bridge,
        [52.0, 32.0],
        false,
        true,
        10.01,
        &mut audio,
    );
    assert!(direct_rep.forced_direct);
    runner.enqueue_commands(direct_rep.commands);
    audio.last_cue = None;

    // Pump `advance` -> stale flank MUST NOT reappear!
    for _ in 0..25 {
        runner.advance(
            1.0 / 60.0,
            RenderQuality::High,
            &mut path_bridge,
            &mut audio,
        );
    }
    assert!(
        runner.input.active_ghost_routes.is_empty(),
        "Stale SMART FLANK ghost route MUST NOT appear after force_direct override"
    );
    assert!(
        runner
            .input
            .toast
            .as_ref()
            .is_none_or(|t| !t.is_smart_flank),
        "Stale SMART FLANK toast MUST NOT overwrite DIRECT OVERRIDE toast: {:?}",
        runner.input.toast
    );
    assert_ne!(
        audio.last_cue,
        Some(SfxCue::SmartFlankChime),
        "Stale SmartFlankChime MUST NOT play after force_direct override"
    );

    // 2. Verify #223 #11: MicroAssist::observe_damage_tick runs on EVERY tick
    //    so inter-sweep damage healed before tick 30 is accumulated in `pending_damage`!
    // Drain any background Loop 5 sweep launched during the 25-tick flank phase (0 sim ticks)
    // so slower OS thread schedulers return `micro_assist` before we inspect it.
    let drain_deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    while runner.micro_assist.is_none() && std::time::Instant::now() < drain_deadline {
        runner.advance(0.0, RenderQuality::High, &mut path_bridge, &mut audio);
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    let victim = runner
        .world
        .spawn_unit(TeamId(0), unit_ids::HEAVY_TANK, vec2_from_f32([20.0, 20.0]))
        .expect("spawn victim");
    let full_hp = runner.world.unit(victim).expect("victim").max_hp;
    // Step tick 1 so MicroAssist records baseline full HP
    runner.advance(
        1.0 / 60.0,
        RenderQuality::High,
        &mut path_bridge,
        &mut audio,
    );
    // Damage unit on tick 2, observe, then heal it back to full HP on tick 4 (all before tick 30 sweep!)
    runner.enqueue_command(SimCommand::SandboxSetHealth {
        unit: victim,
        hp: full_hp - 120,
        shield: None,
    });
    runner.step_single_tick(RenderQuality::High);
    runner.step_single_tick(RenderQuality::High);
    runner.enqueue_command(SimCommand::SandboxSetHealth {
        unit: victim,
        hp: full_hp,
        shield: None,
    });
    runner.step_single_tick(RenderQuality::High);
    runner.step_single_tick(RenderQuality::High);

    // Drain any background MicroAssist sweep so pending_micro_snaps are replayed and attached.
    let drain_deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    while runner.micro_assist.is_none() && std::time::Instant::now() < drain_deadline {
        runner.advance(0.0, RenderQuality::High, &mut path_bridge, &mut audio);
        std::thread::sleep(std::time::Duration::from_millis(1));
    }

    let pending_dmg = runner
        .micro_assist
        .as_ref()
        .expect("micro assist attached")
        .pending_damage_for(victim);
    assert!(
        pending_dmg >= 120,
        "Inter-sweep damage healed before tick 30 must be accumulated via observe_damage_tick, got {pending_dmg}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn w12_p1_fog_stealth_and_submerged_gating_on_build_ghost_and_wreck_reclaim() {
    let root = workspace_root();
    let mods = ModBridge::load_from_dir(root.join("mods"));
    let reg = mods.active_registry();
    let map = rw_client::adapters::build_tactical_arena(
        "w12_fog_ghost_wreck",
        "W12 Fog Ghost Wreck",
        BiomeKind::NeonRidge,
        64,
        64,
        2,
    );
    let mut cfg = MatchConfig::default_skirmish(1224, &map.id);
    cfg.set_fog_mode(rw_types::FogMode::Los);
    let mut runner = MatchRunner::start_match(
        &map,
        Arc::clone(&reg),
        cfg,
        GameModeKind::Skirmish,
        RenderQuality::High,
        true,
        false,
    );
    runner.step_single_tick(RenderQuality::High);

    let tank_ty = resolve_unit_type(&reg, &["tank"], unit_ids::TANK);
    let fac_ty = resolve_unit_type(
        &reg,
        &["land_factory_t1", "land_factory"],
        unit_ids::LAND_FACTORY,
    );
    let sub_ty = resolve_unit_type(
        &reg,
        &["attack_submarine", "submarine", "sub"],
        unit_ids::NAVAL_DESTROYER,
    );
    let sea_fac_ty = resolve_unit_type(
        &reg,
        &["sea_factory_t1", "sea_factory"],
        unit_ids::LAND_FACTORY,
    );

    // 1. On UNEXPLORED shroud (52, 52), build ghost MUST refuse with `UNEXPLORED TERRITORY`
    //    (zero map-hacking of hidden nodes, shorelines, or enemies!).
    let shrouded_tile = [52.5_f32, 52.5_f32];
    let _hidden_enemy = runner
        .world
        .spawn_unit(TeamId(1), tank_ty, vec2_from_f32(shrouded_tile))
        .expect("spawn shrouded enemy");
    runner.step_single_tick(RenderQuality::High);
    runner.input.mode = CommandMode::BuildPlacement(fac_ty);
    runner
        .input
        .update_build_ghost_with_rules(&runner.world, shrouded_tile, true);
    let unexplored_ghost = runner.input.build_ghost.as_ref().expect("ghost");
    assert!(
        !unexplored_ghost.valid,
        "Unexplored shroud MUST NOT allow build-ghost placement probing"
    );
    assert_eq!(
        unexplored_ghost.invalid_reason,
        Some("UNEXPLORED TERRITORY"),
        "Unexplored shroud MUST return UNEXPLORED TERRITORY"
    );

    // 1b. Once (52, 52) & (54, 52) are EXPLORED (scout visits, then leaves so tiles return to
    //     dimmed FogState::Explored), hidden enemy units & fogged wrecks MUST NOT flip ghost red!
    let scout = runner
        .world
        .spawn_unit(TeamId(0), tank_ty, vec2_from_f32([53.5, 50.5]))
        .expect("spawn temporary scout");
    runner.step_single_tick(RenderQuality::High);
    runner.enqueue_command(SimCommand::SandboxDestroyUnit { unit: scout });
    common::step_through_los_sweep(&mut runner, TilePos::new(52, 52), 111);
    assert_eq!(
        runner
            .world
            .fog()
            .tile_state(TeamId(0), TilePos::new(54, 52)),
        rw_sim::FogState::Explored,
        "the wreck site must also be in explored fog"
    );
    runner
        .input
        .update_build_ghost_with_rules(&runner.world, shrouded_tile, true);
    assert!(
        runner.input.build_ghost.as_ref().expect("ghost").valid,
        "Hidden enemy unit in Explored fog MUST NOT flip build ghost red (fog leak!)"
    );

    // 2. Wreck created in Explored fog (54, 52) MUST NOT flip build ghost red
    //    AND MUST NOT be returned by `find_wreck_at_world` or `find_wrecks_in_area`!
    let wreck_tile = [54.5_f32, 52.5_f32];
    let doomed = runner
        .world
        .spawn_unit(TeamId(1), tank_ty, vec2_from_f32(wreck_tile))
        .expect("spawn doomed tank");
    runner.enqueue_command(SimCommand::SandboxDestroyUnit { unit: doomed });
    runner.step_single_tick(RenderQuality::High);
    assert!(
        !runner.world.wrecks().dense_slice().is_empty(),
        "Destroyed tank should leave a battlefield wreck"
    );
    runner
        .input
        .update_build_ghost_with_rules(&runner.world, wreck_tile, true);
    assert!(
        runner.input.build_ghost.as_ref().expect("ghost").valid,
        "Fogged wreck in Explored fog MUST NOT flip build ghost red"
    );
    assert!(
        rw_client::input::find_wreck_at_world(&runner.world, wreck_tile, TeamId(0)).is_none(),
        "find_wreck_at_world MUST NOT return wreck hidden in fog"
    );
    assert!(
        rw_client::input::find_wrecks_in_area(&runner.world, wreck_tile, 6.0, TeamId(0)).is_empty(),
        "find_wrecks_in_area MUST NOT snap area reclaim to wrecks hidden in fog"
    );

    // 3. Submerged enemy submarine on a VISIBLE tile (without sonar/detector) MUST NOT flip build ghost red!
    //    Place a friendly tank nearby on land next to DeepWater or give sight via a friendly scout.
    let sub_tile_pos = TilePos::new(32, 16);
    if runner.world.map().tile_at(sub_tile_pos) == Some(TerrainKind::DeepWater) {
        let sub_world = runner.world.map().tile_to_world_center(sub_tile_pos);
        let sub_f32 = [sub_world.x.to_f32(), sub_world.y.to_f32()];
        let sub = runner
            .world
            .spawn_unit(TeamId(1), sub_ty, sub_world)
            .expect("spawn sub");
        let _scout = runner
            .world
            .spawn_unit(
                TeamId(0),
                tank_ty,
                vec2_from_f32([sub_f32[0] - 4.0, sub_f32[1]]),
            )
            .expect("spawn scout");
        runner.enqueue_command(SimCommand::SetSubmerged {
            team: TeamId(1),
            units: vec![sub],
            submerged: true,
        });
        runner.step_single_tick(RenderQuality::High);
        if runner.world.unit_visibility(TeamId(0), sub) != rw_sim::UnitVisibility::Visible {
            runner.input.mode = CommandMode::BuildPlacement(sea_fac_ty);
            runner
                .input
                .update_build_ghost_with_rules(&runner.world, sub_f32, true);
            assert!(
                runner.input.build_ghost.as_ref().expect("ghost").valid,
                "Undetected submerged submarine MUST NOT flip naval build ghost red"
            );
        }
    }

    // 4. Once a friendly scout reveals (52, 52) & (54, 52):
    //    - A visible enemy STRUCTURE marks the build ghost occupied (fog-fair!), while mobile units
    //      and wrecks match `SimWorld::can_place_structure_for_team` (wrecks auto-clear / are reclaimable).
    let _revealer = runner
        .world
        .spawn_unit(TeamId(0), tank_ty, vec2_from_f32([53.5, 50.5]))
        .expect("spawn revealer");
    let enemy_struct_tile = [50.5, 52.5];
    let _enemy_struct = runner
        .world
        .spawn_unit(TeamId(1), fac_ty, vec2_from_f32(enemy_struct_tile))
        .expect("spawn enemy structure");
    runner.step_single_tick(RenderQuality::High);
    runner.input.mode = CommandMode::BuildPlacement(fac_ty);
    runner
        .input
        .update_build_ghost_with_rules(&runner.world, enemy_struct_tile, true);
    assert!(
        !runner.input.build_ghost.as_ref().expect("ghost").valid,
        "Visible enemy structure MUST mark build ghost occupied"
    );
    runner
        .input
        .update_build_ghost_with_rules(&runner.world, wreck_tile, true);
    assert!(
        runner.input.build_ghost.as_ref().expect("ghost").valid,
        "Visible wreck matches SimWorld::can_place_structure_for_team (wrecks do not block placement)"
    );
    assert!(
        rw_client::input::find_wreck_at_world(&runner.world, wreck_tile, TeamId(0)).is_some(),
        "Visible wreck MUST be targetable for reclaim"
    );
    assert!(
        !rw_client::input::find_wrecks_in_area(&runner.world, wreck_tile, 6.0, TeamId(0))
            .is_empty(),
        "Visible wreck MUST be returned by area reclaim"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn w12_p1_guest_buffers_future_epoch_turn_arriving_ahead_of_state_resync_epoch() {
    let reg = Arc::new(default_cyberpunk_registry());
    let map = rw_client::adapters::build_tactical_arena(
        "w12_future_epoch_race",
        "W12 Future Epoch Race",
        BiomeKind::NeonRidge,
        64,
        64,
        4,
    );
    let mod_hash = reg.content_hash;

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()
        .expect("tokio rt");
    let _rt_guard = rt.enter();

    let host_kp = rw_net::NostrKeypair::generate_ephemeral().expect("host kp");
    let host_peer = host_kp.peer_id();
    let host_identity =
        rw_net::PeerIdentity::generate_authenticated(host_kp).expect("host auth identity");
    let host_endpoint = Arc::new(
        rw_net::QuicP2pEndpoint::bind(
            std::net::SocketAddr::from(([127, 0, 0, 1], 0)),
            host_identity,
        )
        .expect("bind host endpoint"),
    );
    let ticket = host_endpoint.create_ticket(
        &rw_types::P2pTransportConfig::default(),
        String::from("W12RACE"),
        map.content_hash,
        mod_hash,
    );
    let ticket_str = ticket.encode_rw1().expect("encode ticket");

    let accept_ep = Arc::clone(&host_endpoint);
    let map_hash = map.content_hash;
    let accept_task = rt.spawn(async move {
        accept_ep
            .accept_authenticated_peer_with_slot_resolver(
                map_hash,
                mod_hash,
                &[],
                |_| Ok(rw_types::PlayerId(1)),
                std::time::Duration::from_secs(5),
            )
            .await
    });

    let mut guest = NetBridge::new(Vec::new(), &map, mod_hash);
    guest.stun_enabled = false;
    guest
        .connect_to_ticket(
            &ticket_str,
            map.content_hash,
            mod_hash,
            std::time::Duration::from_secs(3),
        )
        .expect("guest connects to raw host");

    let host_conn = rt
        .block_on(accept_task)
        .expect("accept task join")
        .expect("host accepts authenticated guest");
    let guest_peer = host_conn.remote_peer();
    let p2_peer = rw_net::NostrKeypair::generate_ephemeral()
        .expect("p2 kp")
        .peer_id();

    for _ in 0..80 {
        guest.poll_network_events();
        if guest.is_p2p_connected() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(guest.is_p2p_connected());

    let p0 = rw_types::PlayerId(0);
    let p1 = rw_types::PlayerId(1);
    let p2 = rw_types::PlayerId(2);
    let make_entry = |player, peer_id, name: &str, connected| rw_net::LobbyPeerEntry {
        player,
        peer_id,
        player_name: String::from(name),
        team: player.0,
        mod_verified: true,
        ready: true,
        connected,
        ai_difficulty: None,
    };

    // Initial 3-player active match at resync_epoch = 0
    rt.block_on(
        host_conn.send_control(&rw_net::NetMessage::PeerRosterUpdate {
            peers: vec![
                make_entry(p0, host_peer, "Host", true),
                make_entry(p1, guest_peer, "GuestP1", true),
                make_entry(p2, p2_peer, "OfflineP2", true),
            ],
        }),
    )
    .expect("send initial roster");
    for _ in 0..80 {
        guest.poll_network_events();
        if guest.roster.len() == 3 {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert_eq!(guest.roster.len(), 3);
    guest.set_match_active(true);
    guest.ensure_lockstep_session_for_players(&[p0, p1, p2]);
    assert_eq!(
        guest
            .lockstep_session
            .as_ref()
            .expect("guest session")
            .resync_epoch(),
        0
    );

    // 1. P2 disconnects -> Guest enters awaiting_peer_resync = true
    rt.block_on(async {
        host_conn
            .send_control(&rw_net::NetMessage::PeerDisconnected {
                player: p2,
                peer: p2_peer,
                reason: String::from("QUIC timeout"),
            })
            .await
            .expect("send PeerDisconnected");
        host_conn
            .send_control(&rw_net::NetMessage::PeerRosterUpdate {
                peers: vec![
                    make_entry(p0, host_peer, "Host", true),
                    make_entry(p1, guest_peer, "GuestP1", true),
                    make_entry(p2, p2_peer, "OfflineP2", false),
                ],
            })
            .await
            .expect("send offline roster");
    });
    let mut saw_disconnect = false;
    for _ in 0..80 {
        guest.poll_network_events();
        if guest.take_disconnect_reason().is_some() {
            saw_disconnect = true;
        }
        if saw_disconnect && !guest.offline_roster_players().is_empty() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(saw_disconnect && !guest.offline_roster_players().is_empty());

    // 2. Host drops offline P2 at Tick(100): Guest receives PeerDisconnectedAtTick + 2-player roster,
    //    which clears awaiting_peer_resync = false BEFORE StateResyncEpoch(1) arrives!
    rt.block_on(async {
        host_conn
            .send_control(&rw_net::NetMessage::PeerDisconnectedAtTick {
                player: p2,
                peer: p2_peer,
                effective_tick: rw_types::Tick(100),
                reason: String::from("dropped by host"),
            })
            .await
            .expect("send PeerDisconnectedAtTick");
        host_conn
            .send_control(&rw_net::NetMessage::PeerRosterUpdate {
                peers: vec![
                    make_entry(p0, host_peer, "Host", true),
                    make_entry(p1, guest_peer, "GuestP1", true),
                ],
            })
            .await
            .expect("send post-drop roster");
    });
    let mut dropped_events = Vec::new();
    for _ in 0..80 {
        guest.poll_network_events();
        dropped_events.extend(guest.take_pending_dropped_players());
        if guest.roster.len() == 2
            && guest.offline_roster_players().is_empty()
            && !dropped_events.is_empty()
        {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert_eq!(guest.roster.len(), 2);
    assert!(
        guest.take_disconnect_reason().is_none() && guest.offline_roster_players().is_empty(),
        "PeerDisconnectedAtTick must have cleared awaiting_peer_resync (exact race precondition)"
    );
    assert_eq!(dropped_events.len(), 1);
    assert!(guest.take_pending_state_resync().is_none());

    // 3. ADVERSARIAL CROSS-STREAM RACE: Host's post-resync EpochTurn(epoch = 1, tick = 106)
    //    AND a back-to-back future EpochTurn(epoch = 2, tick = 126) arrive on the independent
    //    QUIC turn stream BEFORE StateResyncEpoch(resync_epoch = 1) is even transmitted!
    let early_epoch1_turn = rw_types::LockstepTurn {
        tick: rw_types::Tick(106),
        input_delay_ticks: 6,
        player: p0,
        commands: vec![rw_types::StampedCommand {
            tick: rw_types::Tick(106),
            player: p0,
            sequence: 1,
            command: PlayerCommand::SetFormation {
                units: vec![rw_types::UnitId::new(42, 0)],
                formation: rw_types::Formation::SpreadAntiSplash,
            },
        }],
        checksum: None,
    };
    let early_epoch2_turn = rw_types::LockstepTurn {
        tick: rw_types::Tick(126),
        input_delay_ticks: 6,
        player: p0,
        commands: vec![rw_types::StampedCommand {
            tick: rw_types::Tick(126),
            player: p0,
            sequence: 1,
            command: PlayerCommand::SetFormation {
                units: vec![rw_types::UnitId::new(77, 0)],
                formation: rw_types::Formation::TanksFront,
            },
        }],
        checksum: None,
    };
    rt.block_on(async {
        host_conn
            .send_turn_with_epoch(1, &early_epoch1_turn)
            .await
            .expect("send early epoch 1 turn");
        host_conn
            .send_turn_with_epoch(2, &early_epoch2_turn)
            .await
            .expect("send early epoch 2 turn");
        host_conn
            .send_control(&rw_net::NetMessage::LobbyChat {
                from: host_peer,
                sender_name: String::from("Host"),
                text: String::from("marker-before-resync"),
            })
            .await
            .expect("send sync marker");
    });
    // Drain Guest while defer_for_resync == false and active_epoch == 0 so the future-epoch turns
    // MUST be buffered rather than dropped!
    for _ in 0..80 {
        guest.poll_network_events();
        if guest
            .lobby_chat
            .iter()
            .any(|(_, text)| text == "marker-before-resync")
        {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    for _ in 0..10 {
        guest.poll_network_events();
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(guest.take_pending_state_resync().is_none());

    // 4. NOW Host sends StateResyncEpoch(resync_epoch = 1, target_tick = 100, delay = 6)
    rt.block_on(
        host_conn.send_control(&rw_net::NetMessage::StateResyncEpoch {
            resync_epoch: 1,
            target_tick: rw_types::Tick(100),
            save_bytes: vec![1, 2, 3],
            players: vec![p0, p1],
            input_delay_ticks: 6,
        }),
    )
    .expect("send StateResyncEpoch(1)");

    let mut resync_ep1 = None;
    for _ in 0..80 {
        guest.poll_network_events();
        if let Some(r) = guest.take_pending_state_resync() {
            resync_ep1 = Some(r);
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    let resync_ep1 = resync_ep1.expect("Guest receives StateResyncEpoch(1)");
    assert_eq!(resync_ep1.resync_epoch, 1);
    guest.apply_local_resync_session(
        resync_ep1.resync_epoch,
        resync_ep1.target_tick,
        &resync_ep1.players,
        resync_ep1.input_delay_ticks,
    );

    // Guest sends its own Tick(100) turn -> produces Tick(106) locally -> Tick(106) pops IMMEDIATELY
    // with Host's early-arriving EpochTurn(epoch = 1) command and ZERO deadlock!
    guest.send_local_lockstep_turn(rw_types::Tick(100), Vec::new(), None);
    let cmds_106 = guest
        .try_pop_ready_lockstep_commands(rw_types::Tick(106))
        .expect("pop tick 106")
        .expect("Tick(106) MUST NOT deadlock when EpochTurn(1) beat StateResyncEpoch(1)!");
    assert_eq!(cmds_106.len(), 1);
    assert_eq!(cmds_106[0].player, p0);
    assert!(matches!(
        &cmds_106[0].command,
        PlayerCommand::SetFormation {
            units,
            formation: rw_types::Formation::SpreadAntiSplash,
        } if units == &vec![rw_types::UnitId::new(42, 0)]
    ));

    // 5. Also verify Guest immediately discards stale epoch < active_epoch (0 < 1) turns
    let stale_epoch0_turn = rw_types::LockstepTurn {
        tick: rw_types::Tick(107),
        input_delay_ticks: 6,
        player: p0,
        commands: vec![rw_types::StampedCommand {
            tick: rw_types::Tick(107),
            player: p0,
            sequence: 1,
            command: PlayerCommand::SetFormation {
                units: vec![rw_types::UnitId::new(99, 0)],
                formation: rw_types::Formation::TanksFront,
            },
        }],
        checksum: None,
    };
    let clean_epoch1_turn = rw_types::LockstepTurn {
        tick: rw_types::Tick(107),
        input_delay_ticks: 6,
        player: p0,
        commands: Vec::new(),
        checksum: None,
    };
    rt.block_on(async {
        host_conn
            .send_turn_with_epoch(0, &stale_epoch0_turn)
            .await
            .expect("send stale epoch 0 turn");
        host_conn
            .send_turn_with_epoch(1, &clean_epoch1_turn)
            .await
            .expect("send clean epoch 1 turn");
    });
    guest.send_local_lockstep_turn(rw_types::Tick(101), Vec::new(), None);
    let mut cmds_107 = None;
    for _ in 0..80 {
        guest.poll_network_events();
        if let Some(c) = guest
            .try_pop_ready_lockstep_commands(rw_types::Tick(107))
            .expect("pop tick 107")
        {
            cmds_107 = Some(c);
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(
        cmds_107.expect("pop tick 107").is_empty(),
        "Guest MUST discard stale epoch < active_epoch turns cleanly"
    );

    // 6. And verify back-to-back future-epoch turn (epoch = 2, tick = 126) survived StateResyncEpoch(1)!
    rt.block_on(
        host_conn.send_control(&rw_net::NetMessage::StateResyncEpoch {
            resync_epoch: 2,
            target_tick: rw_types::Tick(120),
            save_bytes: vec![4, 5, 6],
            players: vec![p0, p1],
            input_delay_ticks: 6,
        }),
    )
    .expect("send StateResyncEpoch(2)");
    let mut resync_ep2 = None;
    for _ in 0..80 {
        guest.poll_network_events();
        if let Some(r) = guest.take_pending_state_resync() {
            resync_ep2 = Some(r);
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    let resync_ep2 = resync_ep2.expect("Guest receives StateResyncEpoch(2)");
    assert_eq!(resync_ep2.resync_epoch, 2);
    guest.apply_local_resync_session(
        resync_ep2.resync_epoch,
        resync_ep2.target_tick,
        &resync_ep2.players,
        resync_ep2.input_delay_ticks,
    );
    guest.send_local_lockstep_turn(rw_types::Tick(120), Vec::new(), None);
    let cmds_126 = guest
        .try_pop_ready_lockstep_commands(rw_types::Tick(126))
        .expect("pop tick 126")
        .expect("Back-to-back future EpochTurn(2) must survive StateResyncEpoch(1) cleanly!");
    assert_eq!(cmds_126.len(), 1);
    assert!(matches!(
        &cmds_126[0].command,
        PlayerCommand::SetFormation {
            units,
            formation: rw_types::Formation::TanksFront,
        } if units == &vec![rw_types::UnitId::new(77, 0)]
    ));

    host_conn.close("done");
    guest.disconnect_p2p();
}

#[test]
fn replay_launch_and_backward_scrub_preserve_non_standard_game_mode() {
    let root = workspace_root();
    let (mut app, _tmp_data) = common::isolated_client_app("client_app_opts");
    app.maps = MapCatalog::load_from_dir(root.join("maps"));
    app.mods = ModBridge::load_from_dir(root.join("mods"));
    app.skirmish.seed = 0x5C80_B123;
    app.skirmish.game_mode = String::from("hq_assassination");
    app.launch_skirmish(false);

    // Step past Tick(0) so starting Command Centers & Builders spawn via canonical replay commands.
    for _ in 0..10 {
        app.runner.step_single_tick(RenderQuality::High);
    }

    let reg = app.runner.world.registry().clone();
    let hq_type = resolve_unit_type(&reg, &["command_center"], unit_ids::COMMAND_CENTER);
    let team1_hq = app
        .runner
        .world
        .units()
        .dense_slice()
        .iter()
        .find(|u| u.team == TeamId(1) && u.unit_type == hq_type)
        .map(|u| u.id)
        .expect("Team 1 Command Center spawned");

    // Destroy Team 1's HQ on tick 10 (leaving Team 1's builder alive so `hq_assassination` Luau
    // rule drives victory + `rw.state.mode_winner_team` mutation).
    app.runner
        .enqueue_command(SimCommand::SandboxDestroyUnit { unit: team1_hq });

    let mut live_cs_40 = None;
    for _ in 0..90 {
        app.runner.step_single_tick(RenderQuality::High);
        if app.runner.world.tick().0 == 40 {
            live_cs_40 = Some(app.runner.world.checksums());
        }
    }
    let live_cs_40 = live_cs_40.expect("captured live tick 40 checksum");
    let live_cs_100 = app.runner.world.checksums();
    assert_eq!(
        app.runner.world.winner_team(),
        Some(TeamId(0)),
        "live hq_assassination match must declare Team 0 winner"
    );

    let archive = app.runner.export_replay_archive();
    assert_eq!(
        archive.config.as_ref().map(|c| c.game_mode.as_str()),
        Some("hq_assassination")
    );

    // Launch into Replay Player (must attach `hq_assassination` Luau sink, NOT `standard_skirmish`!).
    app.launch_replay_archive(archive);
    app.runner.scrub_replay_to_tick(100, RenderQuality::High);
    assert_eq!(
        app.runner.world.checksums(),
        live_cs_100,
        "forward replay playback must match live hq_assassination checksum bit-for-bit"
    );
    assert_eq!(app.runner.world.winner_team(), Some(TeamId(0)));

    // Scrub BACKWARD to tick 40 (rebuilds SimWorld + ClientModSink from seed and replays forward):
    // must preserve `hq_assassination` game_mode and match tick 40 bit-for-bit!
    app.runner.scrub_replay_to_tick(40, RenderQuality::High);
    assert_eq!(
        app.runner.world.checksums(),
        live_cs_40,
        "backward scrub_replay_to_tick must preserve non-standard_skirmish game_mode bit-for-bit"
    );
    assert!(!app.runner.world.is_match_over());
    app.runner.scrub_replay_to_tick(63, RenderQuality::High);
    assert!(!app.runner.world.is_match_over());
    app.runner.scrub_replay_to_tick(64, RenderQuality::High);
    assert_eq!(app.runner.world.winner_team(), Some(TeamId(0)));
}

fn copy_dir_recursive_for_test(src: &Path, dst: &Path) -> std::io::Result<()> {
    fs::create_dir_all(dst)?;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let ty = entry.file_type()?;
        let dst_path = dst.join(entry.file_name());
        if ty.is_dir() {
            copy_dir_recursive_for_test(&entry.path(), &dst_path)?;
        } else if ty.is_file() {
            fs::copy(entry.path(), &dst_path)?;
        }
    }
    Ok(())
}

#[test]
fn mod_weapon_sfx_decodes_and_plays_during_live_match_combat() {
    let root = workspace_root();
    let staging = std::env::temp_dir().join(format!(
        "rw_client_neon_vanguard_sfx_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&staging);
    copy_dir_recursive_for_test(&root.join("mods/core"), &staging.join("core"))
        .expect("copy core mod");
    copy_dir_recursive_for_test(
        &root.join("examples/mods/neon_vanguard"),
        &staging.join("neon_vanguard"),
    )
    .expect("copy neon_vanguard mod");

    let mods = ModBridge::load_from_dir(&staging);
    let sfx_map = mods.weapon_sfx();
    let pack = mods.mod_pack().expect("loaded mod pack");
    let rail_weapon = pack
        .weapon_ids_by_name
        .get("neon_vanguard:vanguard_railgun")
        .copied()
        .expect("vanguard_railgun weapon registered");
    let striker_unit = pack
        .unit_ids_by_name
        .get("neon_vanguard:rail_striker")
        .copied()
        .expect("rail_striker unit registered");
    let enemy_tank = pack
        .unit_ids_by_name
        .get("core:tank")
        .copied()
        .expect("core:tank registered");
    assert!(
        sfx_map.contains_key(&rail_weapon),
        "ModBridge::weapon_sfx must expose neon_vanguard:vanguard_railgun WAV"
    );

    let mut audio = SynthAudioEngine::default();
    audio.set_volumes(true, 1.0, 1.0, 0.0);
    let warnings = audio.load_mod_weapon_sfx(&sfx_map);
    assert!(warnings.is_empty(), "expected 0 WAV warnings: {warnings:?}");
    assert!(audio.has_weapon_sfx(rail_weapon));

    let map = rw_client::adapters::build_tactical_arena(
        "sfx_arena",
        "SFX Arena",
        BiomeKind::NeonRidge,
        64,
        64,
        2,
    );
    let mut cfg = MatchConfig::default_skirmish(0x5F10, "sfx_arena");
    cfg.set_fog_mode(rw_types::FogMode::None);
    let mut runner = MatchRunner::start_match(
        &map,
        mods.active_registry(),
        cfg,
        GameModeKind::Sandbox,
        RenderQuality::High,
        true,
        false,
    );
    runner.apply_mod_turrets(&mods.sim_unit_turrets());
    runner.input.camera.center = [24.0, 32.0];
    let shooter = runner
        .world
        .spawn_unit(TeamId(0), striker_unit, vec2_from_f32([20.0, 32.0]))
        .expect("spawn rail_striker");
    let target = runner
        .world
        .spawn_unit(TeamId(1), enemy_tank, vec2_from_f32([27.0, 32.0]))
        .expect("spawn target tank");
    runner.enqueue_command(SimCommand::Player {
        player: rw_types::PlayerId(0),
        command: PlayerCommand::AttackTarget {
            units: vec![shooter],
            target,
            queued: false,
        },
    });

    let mut path_bridge = SmartPathBridge::new(true, false);
    for _ in 0..30 {
        runner.advance(0.05, RenderQuality::High, &mut path_bridge, &mut audio);
        if audio.played_custom_weapon_cues > 0 {
            break;
        }
    }
    assert!(
        audio.played_custom_weapon_cues >= 1,
        "firing neon_vanguard:vanguard_railgun in live MatchRunner must trigger custom WAV playback"
    );
    assert_eq!(audio.last_weapon_sfx, Some(rail_weapon));

    let mut mixed = vec![0.0_f32; 2 * 1_920];
    audio.mix_stereo_frames(&mut mixed);
    let energy: f32 = mixed.iter().map(|s| s * s).sum();
    assert!(
        energy > 0.05,
        "mixed custom mod WAV stereo output must be non-silent, energy={energy}"
    );
    assert!(mixed.iter().all(|s| s.is_finite() && s.abs() < 1.0));

    let _ = fs::remove_dir_all(&staging);
}

#[test]
#[allow(clippy::too_many_lines)]
fn rws_save_and_resume_preserves_exact_per_slot_ai_difficulty_and_commander_state() {
    let root = workspace_root();
    let (mut app, _tmp_data) = common::isolated_client_app("client_app_opts");
    app.maps = MapCatalog::load_from_dir(root.join("maps"));
    app.mods = ModBridge::load_from_dir(root.join("mods"));

    // Pick a 4+ player map so we can test 4 slots including two AI slots on the SAME team with
    // distinct difficulties (VeryHard + Impossible) plus a third AI slot (VeryEasy).
    let map_idx = app
        .maps
        .entries
        .iter()
        .position(|m| m.max_players >= 4)
        .unwrap_or(0);
    app.skirmish.selected_map_idx = map_idx;
    app.skirmish.seed = 0x5A7E_D1FF;
    app.skirmish.resize_slots(4);
    app.skirmish.slots[0].kind = rw_client::SlotKind::Human;
    app.skirmish.slots[0].team = 0;

    app.skirmish.slots[1].kind = rw_client::SlotKind::Ai;
    app.skirmish.slots[1].team = 1;
    app.skirmish.slots[1].difficulty = AiDifficulty::VeryHard;

    app.skirmish.slots[2].kind = rw_client::SlotKind::Ai;
    app.skirmish.slots[2].team = 1;
    app.skirmish.slots[2].difficulty = AiDifficulty::Impossible;

    app.skirmish.slots[3].kind = rw_client::SlotKind::Ai;
    app.skirmish.slots[3].team = 2;
    app.skirmish.slots[3].difficulty = AiDifficulty::VeryEasy;

    app.launch_skirmish(false);
    for _ in 0..20 {
        app.runner.step_single_tick(RenderQuality::High);
    }
    let expected_cs = app.runner.world.checksums();

    let tmp_guard = crate::common::TempDataDir::new("ai_diff_save");
    let tmp_rws = tmp_guard.path().join("ai_diff_save.rws");
    let saved_tick = app
        .runner
        .save_match_save_to_path(&tmp_rws, "ai_diff_test")
        .expect("save .rws");
    assert_eq!(saved_tick, 20);

    // Confirm `MatchSave.ai_difficulties` is persisted on disk and decoded cleanly.
    let loaded_save = rw_net::MatchSave::load_from_path(&tmp_rws).expect("load .rws");
    assert_eq!(
        loaded_save.ai_difficulties.len(),
        loaded_save.replay.header.config.players.len()
    );

    // Resume via `ClientApp::launch_match_save_from_path` (resets runner cleanly from disk).
    app.return_to_main_menu();
    let resumed_tick = app
        .launch_match_save_from_path(&tmp_rws)
        .expect("resume .rws");
    assert_eq!(resumed_tick, 20);
    assert_eq!(app.runner.world.checksums(), expected_cs);

    // Verify exact per-slot `AiDifficulty` preserved — NEVER downgraded to `Medium`!
    assert_eq!(
        app.runner.ai_difficulties().get(&rw_types::PlayerId(1)),
        Some(&AiDifficulty::VeryHard)
    );
    assert_eq!(
        app.runner.ai_difficulties().get(&rw_types::PlayerId(2)),
        Some(&AiDifficulty::Impossible)
    );
    assert_eq!(
        app.runner.ai_difficulties().get(&rw_types::PlayerId(3)),
        Some(&AiDifficulty::VeryEasy)
    );
    let cmd_diffs: Vec<AiDifficulty> = app
        .runner
        .ai_commanders
        .iter()
        .map(rw_ai::AiCommander::difficulty)
        .collect();
    assert_eq!(
        cmd_diffs,
        vec![
            AiDifficulty::VeryHard,
            AiDifficulty::Impossible,
            AiDifficulty::VeryEasy
        ]
    );

    // When `ai_difficulties` is empty (e.g. authored scenario AI actors), `resolve_save_ai_difficulties`
    // decodes each commander's exact difficulty directly from `ai_commander_states` rather than
    // inferring from income multipliers.
    let mut commander_state_only = loaded_save.clone();
    commander_state_only.ai_difficulties.clear();
    commander_state_only
        .replay
        .header
        .config
        .player_income_multiplier_pct
        .clear();
    commander_state_only
        .replay
        .header
        .config
        .team_income_multiplier_pct
        .insert(1, 50);
    commander_state_only
        .replay
        .header
        .config
        .team_income_multiplier_pct
        .insert(2, 50);
    let resolved = rw_client::resolve_save_ai_difficulties(&commander_state_only);
    assert_eq!(
        resolved.get(&rw_types::PlayerId(1)),
        Some(&AiDifficulty::VeryHard)
    );
    assert_eq!(
        resolved.get(&rw_types::PlayerId(2)),
        Some(&AiDifficulty::Impossible)
    );
    assert_eq!(
        resolved.get(&rw_types::PlayerId(3)),
        Some(&AiDifficulty::VeryEasy)
    );
}

#[test]
fn native_movement_preserves_queued_legs_and_force_direct() {
    let (mut app, _dir) = common::isolated_client_app("native_routes");
    app.launch_skirmish(false);
    let runner = &mut app.runner;
    let gunship = resolve_unit_type(runner.world.registry(), &["gunship"], unit_ids::GUNSHIP);
    let id = runner
        .world
        .spawn_unit(
            runner.input.local_team,
            gunship,
            vec2_from_f32([14.0, 32.0]),
        )
        .expect("spawn gunship for native pathing");
    runner.input.selected.clear();
    runner.input.selected.insert(id);
    for (time, dest, queued, direct, wanted) in [
        (
            10.0,
            [50.0, 32.0],
            false,
            false,
            rw_types::RoutePolicy::Direct,
        ),
        (
            12.0,
            [38.0, 42.0],
            true,
            false,
            rw_types::RoutePolicy::SafeFlank,
        ),
        (
            14.0,
            [45.0, 43.0],
            false,
            true,
            rw_types::RoutePolicy::ForcedDirect,
        ),
    ] {
        let report = runner.input.right_click_order(
            &mut runner.world,
            &mut app.path_bridge,
            dest,
            queued,
            direct,
            time,
            &mut app.audio,
        );
        assert_eq!(report.forced_direct, direct);
        assert!(!report.route_refined);
        assert!(
            report.commands.iter().any(|cmd| match cmd {
                SimCommand::MoveSquad {
                    policy,
                    queued: append,
                    ..
                } => *policy == wanted && *append == queued,
                SimCommand::Player {
                    command:
                        PlayerCommand::DesktopMove {
                            policy,
                            queued: append,
                            replace_near_tail: true,
                            ..
                        },
                    ..
                } => *policy == wanted && *append == queued && queued,
                _ => false,
            }),
            "{:?}",
            report.commands
        );
        runner.world.step(&report.commands);
    }
    assert_eq!(app.path_bridge.total_consultations, 0);
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies F1 allied budgets, F2 new starting presets, F3 authored starts, and F19 -share off end-to-end"
)]
fn f1_f2_f3_f19_allied_budgets_presets_authored_starts_and_share_opt_out() {
    use rw_sim::SimWorld;
    use rw_types::PlayerId;

    let (mut app, _dir) = common::isolated_client_app("f1_f2_f3_f19_integration");

    // 1. F1 + F19: Allied 2v1 skirmish (P0 Human + P1 Impossible AI on Team 0 vs P2 Easy AI on Team 1).
    app.skirmish.resize_slots(3);
    app.skirmish.slots[0].kind = rw_client::SlotKind::Human;
    app.skirmish.slots[0].team = 0;
    app.skirmish.slots[1].kind = rw_client::SlotKind::Ai;
    app.skirmish.slots[1].team = 0;
    app.skirmish.slots[1].difficulty = rw_ai::AiDifficulty::Impossible;
    app.skirmish.slots[2].kind = rw_client::SlotKind::Ai;
    app.skirmish.slots[2].team = 1;
    app.skirmish.slots[2].difficulty = rw_ai::AiDifficulty::Easy;
    app.skirmish.shared_control = true;
    app.skirmish.starting_credits = 4_000;

    let map_idx = app
        .maps
        .entries
        .iter()
        .position(|m| m.max_players >= 3)
        .expect("3+ player map for 2v1 allied budget test");
    app.skirmish.selected_map_idx = map_idx;
    let map_entry = app
        .maps
        .get_clamped(app.skirmish.selected_map_idx)
        .expect("map")
        .clone();
    let cfg = app.skirmish.to_match_config(&map_entry.id, map_entry.biome);
    assert_eq!(
        cfg.player_income_multiplier_pct.get(&1),
        Some(&370),
        "Allied Impossible AI slot P1 must preserve 370% per-player income multiplier"
    );
    assert_eq!(
        cfg.player_income_multiplier_pct.get(&2),
        Some(&70),
        "Enemy Easy AI slot P2 must preserve 70% per-player income multiplier"
    );
    assert_eq!(cfg.effective_player_income_pct(PlayerId(0), TeamId(0)), 100);
    assert_eq!(cfg.effective_player_income_pct(PlayerId(1), TeamId(0)), 370);

    let mut runner = MatchRunner::start_match(
        &map_entry,
        app.mods.active_registry(),
        cfg.clone(),
        GameModeKind::Skirmish,
        RenderQuality::High,
        true,
        true,
    );
    for _ in 0..120 {
        runner.step_single_tick(RenderQuality::High);
    }
    assert_eq!(runner.active_viewer_player(), Some(PlayerId(0)));
    assert!(
        runner.player_income_per_sec(PlayerId(1)) > runner.player_income_per_sec(PlayerId(0)),
        "Allied Impossible AI P1 income ({}) must exceed allied Human P0 income ({})",
        runner.player_income_per_sec(PlayerId(1)),
        runner.player_income_per_sec(PlayerId(0))
    );
    assert!(
        runner.world.player_credits(PlayerId(1)) > runner.world.player_credits(PlayerId(0)),
        "Allied players must accumulate independent per-player credit balances"
    );
    let (p0_mobile, _) = runner.player_unit_counts(PlayerId(0));
    let (team0_mobile, _) = runner.team_unit_counts(TeamId(0));
    assert!(
        p0_mobile < team0_mobile,
        "Per-player HUD unit count ({p0_mobile}) must track only P0's units, not allied team total ({team0_mobile})"
    );

    // F19: `-share off` / `-share on` chat command toggles SimWorld opt-out and client control gate.
    let p1_unit = runner
        .world
        .units()
        .dense_slice()
        .iter()
        .find(|u| u.owner == PlayerId(1))
        .expect("allied P1 unit")
        .id;
    let p1_pos = runner.world.unit(p1_unit).unwrap().pos;
    let vp = [1280.0, 720.0];
    runner.input.camera.center = [p1_pos.x.to_f32(), p1_pos.y.to_f32()];
    runner.input.left_click_select(
        &runner.world,
        [p1_pos.x.to_f32(), p1_pos.y.to_f32()],
        vp,
        false,
        1.0,
        &mut app.audio,
    );
    assert!(
        runner.input.selected.contains(&p1_unit),
        "With shared_control=true and no opt-out, P0 can select allied P1's unit"
    );
    let p1_name = cfg.players[1].name.clone();
    // Remote chat delivery MUST NOT mutate SimWorld share opt-out out-of-band (prevents MP/replay desync).
    runner.receive_remote_chat_message(&p1_name, TeamId(0), true, "-share off");
    assert!(
        !runner.world.is_player_share_opt_out(PlayerId(1)),
        "receive_remote_chat_message must not mutate SimWorld out-of-band"
    );
    // Deterministic lockstep PlayerCommand::SetShareOptOut applies on tick execution!
    runner.enqueue_command(SimCommand::Player {
        player: PlayerId(1),
        command: PlayerCommand::SetShareOptOut { opt_out: true },
    });
    runner.step_single_tick(RenderQuality::High);
    assert!(runner.world.is_player_share_opt_out(PlayerId(1)));
    runner.input.selected.clear();
    runner.input.left_click_select(
        &runner.world,
        [p1_pos.x.to_f32(), p1_pos.y.to_f32()],
        vp,
        false,
        2.0,
        &mut app.audio,
    );
    assert!(
        !runner.input.selected.contains(&p1_unit),
        "After allied P1 sends '-share off', P0 must NOT select P1's units"
    );
    runner.queue_outgoing_chat(true, "-share off");
    assert!(
        !runner.world.is_player_share_opt_out(PlayerId(0)),
        "queue_outgoing_chat must enqueue PlayerCommand::SetShareOptOut rather than mutating SimWorld out-of-band"
    );
    runner.step_single_tick(RenderQuality::High);
    assert!(runner.world.is_player_share_opt_out(PlayerId(0)));
    runner.queue_outgoing_chat(true, "-share on");
    runner.step_single_tick(RenderQuality::High);
    assert!(!runner.world.is_player_share_opt_out(PlayerId(0)));

    // 2. F2: New StartingUnitsPreset variants + per-player slot override on desktop.
    for (preset, expected_slug) in [
        (
            rw_types::StartingUnitsPreset::ModularSpider,
            "modular_spider",
        ),
        (
            rw_types::StartingUnitsPreset::FlyingFortress,
            "flying_fortress",
        ),
        (
            rw_types::StartingUnitsPreset::SupportHovertank,
            "support_hovertank",
        ),
    ] {
        let mut p_cfg = MatchConfig::default_skirmish(0xF200 + preset as u64, &map_entry.id);
        p_cfg.starting_units = preset;
        let mut p_runner = MatchRunner::start_match(
            &map_entry,
            app.mods.active_registry(),
            p_cfg,
            GameModeKind::Skirmish,
            RenderQuality::High,
            true,
            false,
        );
        p_runner.step_single_tick(RenderQuality::High);
        let p0_slugs: Vec<&str> = p_runner
            .world
            .units()
            .dense_slice()
            .iter()
            .filter(|u| u.owner == PlayerId(0))
            .filter_map(|u| {
                p_runner
                    .world
                    .registry()
                    .unit(u.unit_type)
                    .map(|p| p.code_name.as_str())
            })
            .collect();
        assert_eq!(
            p0_slugs.len(),
            1,
            "Preset {preset:?} must spawn 1 solo unit, got {p0_slugs:?}"
        );
        assert!(
            p0_slugs[0].ends_with(expected_slug),
            "Preset {preset:?} must spawn {expected_slug}, got {p0_slugs:?}"
        );
    }

    // 3. F3: Desktop MatchRunner spawns identical authored starting positions to SimWorld::spawn_match_starting_units.
    let authored_entry = app
        .maps
        .entries
        .iter()
        .find(|e| !e.map.authored_starting_units.is_empty())
        .expect("at least one authored official map")
        .clone();
    let f3_cfg = MatchConfig::default_skirmish(0xF300, &authored_entry.id);
    let mut ref_world = SimWorld::with_world(
        authored_entry.map.clone(),
        app.mods.active_registry(),
        f3_cfg.seed,
        2,
        f3_cfg.clone(),
    );
    ref_world
        .spawn_match_starting_units()
        .expect("valid starting forces");
    let mut desktop_runner = MatchRunner::start_match(
        &authored_entry,
        app.mods.active_registry(),
        f3_cfg,
        GameModeKind::Skirmish,
        RenderQuality::High,
        true,
        false,
    );
    desktop_runner.step_single_tick(RenderQuality::High);
    let collect_starts = |w: &SimWorld| -> Vec<(PlayerId, rw_types::UnitTypeId, i32, i32)> {
        let mut v: Vec<_> = w
            .units()
            .dense_slice()
            .iter()
            .map(|u| (u.owner, u.unit_type, u.pos.x.to_raw(), u.pos.y.to_raw()))
            .collect();
        v.sort();
        v
    };
    assert_eq!(
        collect_starts(&desktop_runner.world),
        collect_starts(&ref_world),
        "Desktop MatchRunner must spawn exact same authored starting positions as SimWorld::spawn_match_starting_units"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies F1 allied Impossible+Medium+Human income isolation on desktop skirmish and MP launch plus F2 MP player_starting_units"
)]
fn f1_f2_desktop_allied_medium_impossible_human_no_leak_and_mp_starting_units() {
    use rw_ai::AiDifficulty;
    use rw_types::{PlayerId, StartingUnitsPreset};

    let (mut app, _dir) = common::isolated_client_app("f1_f2_desktop_allied_isolation");
    let map_entry = app
        .maps
        .entries
        .iter()
        .find(|e| e.max_players >= 4)
        .unwrap_or_else(|| app.maps.get_clamped(0).expect("map"))
        .clone();

    // 1. F1 Skirmish setup in BOTH slot orders:
    //    Team 0 = Human (P0) + Impossible AI (P1) + Medium AI (P2)
    //    Team 1 = Medium AI (P3) + Impossible AI (P4) [or swapped on 2nd pass]
    for swap_pure_ai in [false, true] {
        app.skirmish.resize_slots(5);
        app.skirmish.slots[0].kind = rw_client::SlotKind::Human;
        app.skirmish.slots[0].team = 0;
        app.skirmish.slots[1].kind = rw_client::SlotKind::Ai;
        app.skirmish.slots[1].team = 0;
        app.skirmish.slots[1].difficulty = AiDifficulty::Impossible;
        app.skirmish.slots[2].kind = rw_client::SlotKind::Ai;
        app.skirmish.slots[2].team = 0;
        app.skirmish.slots[2].difficulty = AiDifficulty::Medium;
        app.skirmish.slots[3].kind = rw_client::SlotKind::Ai;
        app.skirmish.slots[3].team = 1;
        app.skirmish.slots[3].difficulty = if swap_pure_ai {
            AiDifficulty::Impossible
        } else {
            AiDifficulty::Medium
        };
        app.skirmish.slots[4].kind = rw_client::SlotKind::Ai;
        app.skirmish.slots[4].team = 1;
        app.skirmish.slots[4].difficulty = if swap_pure_ai {
            AiDifficulty::Medium
        } else {
            AiDifficulty::Impossible
        };
        app.skirmish.starting_credits = 0;

        let cfg = app.skirmish.to_match_config(&map_entry.id, map_entry.biome);
        let (p3_exp, p4_exp) = if swap_pure_ai { (370, 100) } else { (100, 370) };
        assert_eq!(cfg.player_income_multiplier_pct.get(&0), Some(&100));
        assert_eq!(cfg.player_income_multiplier_pct.get(&1), Some(&370));
        assert_eq!(cfg.player_income_multiplier_pct.get(&2), Some(&100));
        assert_eq!(cfg.player_income_multiplier_pct.get(&3), Some(&p3_exp));
        assert_eq!(cfg.player_income_multiplier_pct.get(&4), Some(&p4_exp));
        assert_eq!(cfg.effective_player_income_pct(PlayerId(0), TeamId(0)), 100);
        assert_eq!(cfg.effective_player_income_pct(PlayerId(1), TeamId(0)), 370);
        assert_eq!(cfg.effective_player_income_pct(PlayerId(2), TeamId(0)), 100);
        assert_eq!(
            cfg.effective_player_income_pct(PlayerId(3), TeamId(1)),
            u32::from(p3_exp)
        );
        assert_eq!(
            cfg.effective_player_income_pct(PlayerId(4), TeamId(1)),
            u32::from(p4_exp)
        );
    }

    // 2. Step 120 ticks on a 4-slot match (Team 0: Human P0 + Medium AI P1; Team 1: Medium AI P2 + Impossible AI P3)
    //    with $0 starting credits and verify Medium AI P2 does NOT inherit Impossible AI P3's 370% rate!
    app.skirmish.resize_slots(4);
    app.skirmish.slots[0].kind = rw_client::SlotKind::Human;
    app.skirmish.slots[0].team = 0;
    app.skirmish.slots[1].kind = rw_client::SlotKind::Ai;
    app.skirmish.slots[1].team = 0;
    app.skirmish.slots[1].difficulty = AiDifficulty::Medium;
    app.skirmish.slots[2].kind = rw_client::SlotKind::Ai;
    app.skirmish.slots[2].team = 1;
    app.skirmish.slots[2].difficulty = AiDifficulty::Medium;
    app.skirmish.slots[3].kind = rw_client::SlotKind::Ai;
    app.skirmish.slots[3].team = 1;
    app.skirmish.slots[3].difficulty = AiDifficulty::Impossible;
    app.skirmish.starting_credits = 0;
    let cfg4 = app.skirmish.to_match_config(&map_entry.id, map_entry.biome);
    let mut runner = MatchRunner::start_match(
        &map_entry,
        app.mods.active_registry(),
        cfg4,
        GameModeKind::Skirmish,
        RenderQuality::High,
        true,
        false,
    );
    for _ in 0..120 {
        runner.step_single_tick(RenderQuality::High);
    }
    assert_eq!(runner.world.player_credits(PlayerId(0)), 54);
    assert_eq!(runner.world.player_credits(PlayerId(1)), 54);
    assert_eq!(
        runner.world.player_credits(PlayerId(2)),
        54,
        "Allied Medium AI P2 must NOT leak Impossible ally P3's 370% multiplier"
    );
    assert_eq!(runner.world.player_credits(PlayerId(3)), 199);

    // 3. F1 + F2 Multiplayer Lobby launch: allied Impossible + Medium + Human + per-player starting_units.
    let (mut mp_app, _mp_dir) = common::isolated_client_app("f1_f2_mp_lobby_launch");
    mp_app.net.stun_enabled = false;
    mp_app.net.is_host = true;
    mp_app.net.local_player_slot = PlayerId(0);
    mp_app.net.set_host_max_players(4);
    let ai1 = mp_app.net.add_lobby_ai().expect("add Medium AI slot");
    let ai2 = mp_app.net.add_lobby_ai().expect("add Impossible AI slot");
    assert!(
        mp_app
            .net
            .set_lobby_ai_difficulty(ai1, AiDifficulty::Medium)
    );
    assert!(
        mp_app
            .net
            .set_lobby_ai_difficulty(ai2, AiDifficulty::Impossible)
    );
    for entry in &mut mp_app.net.roster {
        if entry.player == ai1 || entry.player == ai2 {
            entry.team = 1;
        }
    }
    mp_app.skirmish.resize_slots(4);
    mp_app
        .net
        .mp_player_starting_units
        .insert(ai1, StartingUnitsPreset::FlyingFortress);

    assert!(mp_app.try_host_start_multiplayer_match(&map_entry.id, 0xF1F2));
    mp_app.runner.step_single_tick(RenderQuality::High);
    let mp_cfg = mp_app.runner.world.config();
    assert_eq!(mp_cfg.player_income_multiplier_pct.get(&0), Some(&100));
    assert_eq!(mp_cfg.player_income_multiplier_pct.get(&ai1.0), Some(&100));
    assert_eq!(mp_cfg.player_income_multiplier_pct.get(&ai2.0), Some(&370));
    assert_eq!(
        mp_cfg.effective_player_income_pct(ai1, TeamId(1)),
        100,
        "MP lobby Medium AI must NOT leak allied Impossible AI's 370% multiplier"
    );
    assert_eq!(
        mp_cfg.player_starting_units.get(&ai1.0),
        Some(&StartingUnitsPreset::FlyingFortress),
        "MP lobby launch must wire per-slot player_starting_units"
    );
    let p1_has_ff = mp_app.runner.world.units().dense_slice().iter().any(|u| {
        u.owner == ai1
            && mp_app
                .runner
                .world
                .registry()
                .unit(u.unit_type)
                .is_some_and(|p| p.code_name.ends_with("flying_fortress"))
    });
    assert!(
        p1_has_ff,
        "MP lobby per-slot player_starting_units override must spawn Flying Fortress for AI slot 1"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn current_commander_and_sparse_tiers() {
    use rw_ai::AiDifficulty;
    use rw_client::{GameModeKind, MapCatalogEntry, MatchRunner};
    use rw_sim::{MapCategory, MapData, MapScenario, ScenarioTeamInfo};
    use rw_types::{PlayerControl, PlayerId, PlayerSlot};
    use std::collections::BTreeMap;

    let (app, tmp_dir) = common::isolated_client_app("current_cmdr_sparse_tiers");
    let reg = app.mods.active_registry();

    // Build a 64x64 scenario map with 8 spawns and an authored difficulty lock on PlayerId(6)
    // (lock level 3 = Impossible), while PlayerId(5) shares Team 1 as Easy and PlayerId(2) is
    // a Human seat taken over mid-match by a Hard AI commander.
    let mut map = MapData::flat_industrial(64, 64).with_biome(BiomeKind::NeonRidge);
    map.spawns = vec![
        TilePos::new(8, 8),
        TilePos::new(12, 8),
        TilePos::new(8, 24),
        TilePos::new(12, 24),
        TilePos::new(48, 8),
        TilePos::new(48, 20),
        TilePos::new(48, 36),
        TilePos::new(48, 52),
    ];
    map.scenario = Some(MapScenario {
        map_type: Some(String::from("mission")),
        team_info: vec![
            ScenarioTeamInfo {
                team: 0,
                credits: Some(4_000),
                ally_group: None,
                ai_mode: None,
                lock_ai_difficulty: None,
                disabled_ai: false,
                basic_ai: false,
            },
            ScenarioTeamInfo {
                team: 6,
                credits: Some(4_000),
                ally_group: Some(1),
                ai_mode: None,
                lock_ai_difficulty: Some(3),
                disabled_ai: false,
                basic_ai: false,
            },
        ],
        ..Default::default()
    });
    let content_hash = map.content_hash();
    let map_entry = MapCatalogEntry {
        id: String::from("sparse_tiers_scenario"),
        name: String::from("Sparse Tiers Scenario"),
        biome: BiomeKind::NeonRidge,
        category: MapCategory::Campaign,
        max_players: 8,
        team_layout: String::from("4v4"),
        naval_capable: false,
        source_path: None,
        map,
        content_hash,
    };

    let mut cfg = MatchConfig::default_skirmish(0x5A3E, &map_entry.id);
    cfg.set_fog_mode(rw_types::FogMode::None);
    cfg.players = vec![
        PlayerSlot {
            id: PlayerId(0),
            name: String::from("Human0"),
            team: TeamId(0),
            control: PlayerControl::Human,
            color_index: 0,
        },
        PlayerSlot {
            id: PlayerId(2),
            name: String::from("TakeoverSeat"),
            team: TeamId(0),
            control: PlayerControl::Human,
            color_index: 2,
        },
        PlayerSlot {
            id: PlayerId(5),
            name: String::from("AlliedEasy"),
            team: TeamId(1),
            control: PlayerControl::Ai,
            color_index: 5,
        },
        PlayerSlot {
            id: PlayerId(6),
            name: String::from("ScenarioLockedAI"),
            team: TeamId(1),
            control: PlayerControl::Ai,
            color_index: 6,
        },
    ];
    cfg.player_income_multiplier_pct.insert(5, 70);
    cfg.player_income_multiplier_pct.insert(6, 370);

    let mut initial_diffs = BTreeMap::new();
    initial_diffs.insert(PlayerId(5), AiDifficulty::Easy);
    // Request Medium for PlayerId(6); scenario lock MUST override it to Impossible.
    initial_diffs.insert(PlayerId(6), AiDifficulty::Medium);

    let mut live_runner = MatchRunner::start_match(
        &map_entry,
        Arc::clone(&reg),
        cfg.clone(),
        GameModeKind::Skirmish,
        RenderQuality::High,
        true,
        false,
    );
    live_runner.attach_ai_with_difficulties(&initial_diffs);
    assert!(live_runner.attach_ai_takeover_for_player(PlayerId(2), AiDifficulty::Hard));
    for cmdr in &mut live_runner.ai_commanders {
        cmdr.set_stock_tactics(true);
    }

    assert_eq!(
        live_runner.ai_difficulties().get(&PlayerId(2)),
        Some(&AiDifficulty::Hard)
    );
    assert_eq!(
        live_runner.ai_difficulties().get(&PlayerId(5)),
        Some(&AiDifficulty::Easy)
    );
    assert_eq!(
        live_runner.ai_difficulties().get(&PlayerId(6)),
        Some(&AiDifficulty::Impossible),
        "authored scenario lock_ai_difficulty=3 must lock PlayerId(6) to Impossible"
    );

    // Advance 90 ticks so stock planners build real state and timers.
    for _ in 0..90 {
        live_runner.step_single_tick(RenderQuality::High);
    }
    let save_path = tmp_dir.path().join("sparse_tiers_save.rws");
    live_runner
        .save_match_save_to_path(&save_path, "sparse_tiers_save")
        .expect("save MatchSave");
    let decoded_save = rw_net::MatchSave::load_from_path(&save_path).expect("load MatchSave");

    // `resolve_save_ai_difficulties` preserves exact sparse tiers including takeover & lock.
    let resolved = rw_client::resolve_save_ai_difficulties(&decoded_save);
    assert_eq!(resolved.get(&PlayerId(2)), Some(&AiDifficulty::Hard));
    assert_eq!(resolved.get(&PlayerId(5)), Some(&AiDifficulty::Easy));
    assert_eq!(resolved.get(&PlayerId(6)), Some(&AiDifficulty::Impossible));

    // Restored runner rejects malformed, mismatched, missing-stock_tactics, and legacy-key blobs.
    let mut bad_probe = MatchRunner::start_match(
        &map_entry,
        Arc::clone(&reg),
        cfg.clone(),
        GameModeKind::Skirmish,
        RenderQuality::High,
        true,
        false,
    );
    bad_probe.attach_ai_with_difficulties(&resolved);

    // Malformed JSON blob
    assert!(
        bad_probe
            .restore_saved_ai_commander_states(&[(PlayerId(5), b"{corrupt".to_vec())])
            .is_err()
    );
    // Swapped / mismatched slot blob (P6's blob applied to P5)
    let p6_blob = decoded_save
        .ai_commander_states
        .iter()
        .find(|(pid, _)| *pid == PlayerId(6))
        .expect("P6 blob")
        .1
        .clone();
    assert!(
        bad_probe
            .restore_saved_ai_commander_states(&[(PlayerId(5), p6_blob)])
            .is_err()
    );
    // Missing `stock_tactics`
    let p5_blob = decoded_save
        .ai_commander_states
        .iter()
        .find(|(pid, _)| *pid == PlayerId(5))
        .expect("P5 blob")
        .1
        .clone();
    let mut missing_stock: serde_json::Value = serde_json::from_slice(&p5_blob).unwrap();
    missing_stock
        .as_object_mut()
        .unwrap()
        .remove("stock_tactics");
    assert!(
        bad_probe
            .restore_saved_ai_commander_states(&[(
                PlayerId(5),
                serde_json::to_vec(&missing_stock).unwrap(),
            )])
            .is_err()
    );
    // Unknown legacy field (`scout_sector_cursor` / `was_frozen`)
    for legacy_key in ["scout_sector_cursor", "was_frozen"] {
        let mut with_legacy: serde_json::Value = serde_json::from_slice(&p5_blob).unwrap();
        with_legacy
            .as_object_mut()
            .unwrap()
            .insert(String::from(legacy_key), serde_json::json!(false));
        assert!(
            bad_probe
                .restore_saved_ai_commander_states(&[(
                    PlayerId(5),
                    serde_json::to_vec(&with_legacy).unwrap(),
                )])
                .is_err(),
            "restore_saved_ai_commander_states must reject unknown legacy key '{legacy_key}'"
        );
    }

    // Full clean restore via `apply_state_resync`: takeover, scenario lock, and stock AI
    // decisions continue bit-identically against the uninterrupted `live_runner`!
    let mut restored_runner = MatchRunner::start_match(
        &map_entry,
        Arc::clone(&reg),
        cfg,
        GameModeKind::Skirmish,
        RenderQuality::High,
        true,
        false,
    );
    restored_runner.attach_ai_with_difficulties(&resolved);
    restored_runner
        .apply_state_resync(&decoded_save, &map_entry, &reg, None, RenderQuality::High)
        .expect("clean resync restore");

    assert!(restored_runner.ai_takeover_players.contains(&PlayerId(2)));
    assert_eq!(
        restored_runner.ai_difficulties().get(&PlayerId(2)),
        Some(&AiDifficulty::Hard)
    );
    assert_eq!(
        restored_runner.ai_difficulties().get(&PlayerId(5)),
        Some(&AiDifficulty::Easy)
    );
    assert_eq!(
        restored_runner.ai_difficulties().get(&PlayerId(6)),
        Some(&AiDifficulty::Impossible)
    );
    assert!(
        restored_runner
            .ai_commanders
            .iter()
            .all(rw_ai::AiCommander::stock_tactics),
        "stock_tactics must survive restore across all commanders"
    );

    for _ in 0..120 {
        live_runner.step_single_tick(RenderQuality::High);
        restored_runner.step_single_tick(RenderQuality::High);
    }
    assert_eq!(
        restored_runner.world.checksums(),
        live_runner.world.checksums(),
        "restored sparse-tier + takeover + scenario-locked stock AI match must remain bit-identical"
    );
}
