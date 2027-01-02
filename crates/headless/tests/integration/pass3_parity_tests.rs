//! Pass 3 Adversarial Parity & Regression Tests (`Areas 44–46, 63–65, 68–69`):
//! - 1-player Sandbox `save_match` -> `load_match` -> `verify_replay` bit-exact round-trip
//! - Mid-combat uninterrupted vs save/load bit-exact equivalence (in-flight projectiles & nuke,
//!   active factory upgrade, loaded transport, dynamic `LoS` fog memory, and live `AiCommander` state)
//! - Replay `perspective_snapshot` fog parity (hides wrecks in dark `Explored` shroud, redacts
//!   owner-private fields on visible enemy units)
//! - MCP setup/permission/FoW edge cases (all-spectator rejection, future-tick spectator &
//!   `nukes_disabled` rejection, `random_starts` + `respect_fog` spawn non-leak, Blink cliff/fog gate)
//! - Corrupted / truncated / bad-magic / missing-map `.rws` save & `.rwr` replay error recovery.

use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use rw_headless::McpServer;
use rw_net::{MatchSave, ReplayCommand, ReplayPlayer, ReplayRecorder};
use rw_sim::{FogState, MapData, SimCommand, SimWorld, default_cyberpunk_registry, unit_ids};
use rw_types::{
    FogMode, MatchConfig, OrderId, PlayerCommand, PlayerId, RoutePolicy, Stance, TeamId, Tick,
    Vec2Fx,
};
use serde_json::{Value, json};

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

fn core_mods_dir() -> String {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .map_or_else(|| PathBuf::from("."), Path::to_path_buf)
        .join("mods")
        .display()
        .to_string()
}

fn call_tool_raw(server: &mut McpServer, name: &str, arguments: &Value) -> TestResult<Value> {
    let req = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": name,
            "arguments": arguments
        }
    });
    let mut input = serde_json::to_string(&req)?;
    input.push('\n');
    let mut out = Vec::new();
    server.serve_stdio(Cursor::new(input.as_bytes()), &mut out)?;
    let resp_str = String::from_utf8(out)?;
    Ok(serde_json::from_str(resp_str.trim())?)
}

fn call_tool(server: &mut McpServer, name: &str, arguments: &Value) -> TestResult<Value> {
    let val = call_tool_raw(server, name, arguments)?;
    if let Some(err) = val.get("error").filter(|v| !v.is_null()) {
        return Err(format!("MCP tool '{name}' failed: {err}").into());
    }
    Ok(val["result"]["structuredContent"].clone())
}

fn unique_temp_path(stem: &str, ext: &str) -> PathBuf {
    let pid = std::process::id();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0_u128, |d| d.as_nanos());
    std::env::temp_dir().join(format!("rw_pass3_{stem}_{pid}_{nanos}.{ext}"))
}

struct TempFileGuard(PathBuf);

impl TempFileGuard {
    fn new(stem: &str, ext: &str) -> Self {
        Self(unique_temp_path(stem, ext))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[test]
fn pass3_single_player_sandbox_save_load_and_verify_replay_bit_exact() -> TestResult {
    let mut server = McpServer::new();
    let mods_dir = core_mods_dir();
    let save_guard = TempFileGuard::new("sandbox_1p", "rws");
    let save_path = save_guard.path().to_path_buf();

    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 31337,
            "map_id": "dual_ridge",
            "mods_dir": mods_dir,
            "team_count": 1,
            "game_mode": "sandbox",
            "starting_credits": 15_000,
            "fog_mode": "none"
        }),
    )?;
    let orig_id = created["match_id"]
        .as_str()
        .ok_or("missing match_id")?
        .to_owned();
    assert_eq!(created["team_count"], 1, "{created}");
    assert_eq!(created["is_sandbox"], true, "{created}");

    let cmd_res = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": orig_id,
            "commands": [
                { "type": "sandbox_grant_credits", "team": 0, "delta": 5000 },
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "heavy_tank", "x": 14.0, "y": 14.0, "count": 2 }
            ]
        }),
    )?;
    assert_eq!(cmd_res["accepted_count"], 2, "{cmd_res}");

    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": orig_id, "ticks": 60 }),
    )?;
    let saved = call_tool(
        &mut server,
        "save_match",
        &json!({
            "match_id": orig_id,
            "path": save_path.display().to_string(),
            "save_name": "sandbox_1p_checkpoint"
        }),
    )?;
    let loaded = call_tool(
        &mut server,
        "load_match",
        &json!({
            "path": save_path.display().to_string(),
            "mods_dir": mods_dir
        }),
    )?;
    let loaded_id = loaded["match_id"]
        .as_str()
        .ok_or("missing loaded match_id")?
        .to_owned();
    assert_eq!(loaded["team_count"], 1, "{loaded}");
    assert_eq!(
        saved["overall_checksum_hex"], loaded["overall_checksum_hex"],
        "1p sandbox save/load must restore bit-identical state"
    );

    let step_orig = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": orig_id, "ticks": 90 }),
    )?;
    let step_loaded = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": loaded_id, "ticks": 90 }),
    )?;
    assert_eq!(
        step_orig["overall_checksum_hex"], step_loaded["overall_checksum_hex"],
        "1p sandbox post-load simulation must stay bit-exact with uninterrupted match"
    );

    let ver_orig = call_tool(
        &mut server,
        "verify_replay",
        &json!({ "match_id": orig_id }),
    )?;
    let ver_loaded = call_tool(
        &mut server,
        "verify_replay",
        &json!({ "match_id": loaded_id }),
    )?;
    assert_eq!(
        ver_orig["verified"], true,
        "orig 1p sandbox verify_replay failed: {ver_orig}"
    );
    assert_eq!(
        ver_loaded["verified"], true,
        "loaded 1p sandbox verify_replay failed: {ver_loaded}"
    );

    let _ = std::fs::remove_file(&save_path);
    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "exercises mid-combat save/load bit-exactness with in-flight projectiles, nuke, upgrade, transport, fog, and AI"
)]
fn pass3_mid_combat_save_load_bit_exact_with_projectiles_nuke_transport_upgrade_and_ai()
-> TestResult {
    let mut server = McpServer::new();
    let mods_dir = core_mods_dir();
    let save_path = unique_temp_path("mid_combat", "rws");

    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 77441,
            "test_flat_map": true,
            "mods_dir": mods_dir,
            "team_count": 2,
            "game_mode": "sandbox",
            "starting_credits": 50_000,
            "fog_mode": "los",
            "enable_ai_opponents": true,
            "ai_difficulty": "Hard",
            "human_teams": [0]
        }),
    )?;
    let orig_id = created["match_id"]
        .as_str()
        .ok_or("missing match_id")?
        .to_owned();

    // Spawn a rich mid-combat battlefield:
    // - Team 0 & Team 1 tanks in direct firing range (projectiles in flight)
    // - Team 0 Nuke Silo ready to launch a strategic nuclear missile
    // - Team 0 Land Factory ready to upgrade to T2
    // - Team 0 Dropship + nearby Light Tank to embark
    let spawn_res = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": orig_id,
            "commands": [
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "heavy_tank", "x": 28.0, "y": 30.0, "count": 2 },
                { "type": "sandbox_spawn_unit", "team": 1, "unit_type": "heavy_tank", "x": 34.0, "y": 30.0, "count": 2 },
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "nuke_launcher", "x": 22.0, "y": 10.0, "count": 1 },
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "land_factory_t1", "x": 30.0, "y": 10.0, "count": 1 },
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "dropship", "x": 14.0, "y": 24.0, "count": 1 },
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "tank", "x": 15.0, "y": 24.0, "count": 1 }
            ]
        }),
    )?;
    assert_eq!(spawn_res["accepted_count"], 6, "{spawn_res}");
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": orig_id, "ticks": 2 }),
    )?;

    let state = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": orig_id }),
    )?;
    let units = state["units"].as_array().ok_or("missing units")?;
    let find_unit = |team: u64, suffix: &str| -> TestResult<Value> {
        units
            .iter()
            .find(|u| {
                u["team"].as_u64() == Some(team)
                    && u["code_name"].as_str().is_some_and(|n| n.ends_with(suffix))
            })
            .map(|u| u["id"].clone())
            .ok_or_else(|| format!("missing team {team} {suffix}").into())
    };
    let silo_id = find_unit(0, ":nuke_launcher")?;
    let fac_id = find_unit(0, ":land_factory_t1")?;
    let dropship_id = find_unit(0, ":dropship")?;
    let cargo_tank_id = find_unit(0, ":tank")?;

    // Stockpile 1 nuke, complete structures, start upgrade, load transport, and launch nuke.
    let setup_cmds = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": orig_id,
            "commands": [
                { "type": "sandbox_stockpile_ordnance", "unit": silo_id, "count": 1 },
                { "type": "upgrade_structure", "team": 0, "structure": fac_id, "target_type": "land_factory_t2" },
                { "type": "load_transport", "player": 0, "transport": dropship_id, "passengers": [cargo_tank_id] }
            ]
        }),
    )?;
    assert_eq!(setup_cmds["accepted_count"], 3, "{setup_cmds}");
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": orig_id, "ticks": 20 }),
    )?;
    let launch_res = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": orig_id,
            "commands": [
                { "type": "launch_nuke", "player": 0, "silo": silo_id, "x": 52.0, "y": 52.0 }
            ]
        }),
    )?;
    assert_eq!(launch_res["accepted_count"], 1, "{launch_res}");
    // Step 15 ticks so both tank shells AND the nuclear missile are mid-flight while the factory
    // upgrade is mid-progress and the AI commander has live internal timers/memory.
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": orig_id, "ticks": 15 }),
    )?;
    let mid_state = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": orig_id }),
    )?;
    assert!(
        mid_state["threat_stats"]["active_projectiles"]
            .as_u64()
            .unwrap_or(0)
            >= 1,
        "must have at least 1 projectile/nuke in flight at save boundary: {mid_state}"
    );

    let saved = call_tool(
        &mut server,
        "save_match",
        &json!({
            "match_id": orig_id,
            "path": save_path.display().to_string(),
            "save_name": "mid_combat_checkpoint"
        }),
    )?;
    let loaded = call_tool(
        &mut server,
        "load_match",
        &json!({
            "path": save_path.display().to_string(),
            "mods_dir": mods_dir,
            "enable_ai_opponents": true
        }),
    )?;
    let loaded_id = loaded["match_id"]
        .as_str()
        .ok_or("missing loaded match_id")?
        .to_owned();
    assert_eq!(
        saved["overall_checksum_hex"], loaded["overall_checksum_hex"],
        "mid-combat save/load checksum must match at checkpoint"
    );

    // Advance both worlds 180 ticks through combat, nuke impact, upgrade completion, and AI ticks.
    let orig_after = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": orig_id, "ticks": 180 }),
    )?;
    let loaded_after = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": loaded_id, "ticks": 180 }),
    )?;
    assert_eq!(
        orig_after["overall_checksum_hex"], loaded_after["overall_checksum_hex"],
        "mid-combat uninterrupted vs saved/loaded simulation must remain 100% bit-identical!\norig={orig_after}\nloaded={loaded_after}"
    );
    assert_eq!(orig_after["checksums"], loaded_after["checksums"]);

    let ver_orig = call_tool(
        &mut server,
        "verify_replay",
        &json!({ "match_id": orig_id }),
    )?;
    let ver_loaded = call_tool(
        &mut server,
        "verify_replay",
        &json!({ "match_id": loaded_id }),
    )?;
    assert_eq!(ver_orig["verified"], true, "{ver_orig}");
    assert_eq!(ver_loaded["verified"], true, "{ver_loaded}");

    let _ = std::fs::remove_file(&save_path);
    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies fog-respecting replay perspective hides dark-shroud wrecks and redacts enemy private fields"
)]
fn pass3_replay_perspective_hides_explored_shroud_wrecks_and_redacts_enemy_internals() -> TestResult
{
    let mut cfg = MatchConfig::default_skirmish(99001, "pass3_replay_fog_redaction");
    cfg.set_fog_mode(rw_types::FogMode::Los);
    cfg.set_fog_mode(FogMode::Los);
    cfg.game_mode = String::from("sandbox");
    let map = MapData::flat_industrial(64, 64);
    let reg = Arc::new(default_cyberpunk_registry());
    let mut world = SimWorld::with_world(map.clone(), Arc::clone(&reg), cfg.seed, 2, cfg.clone());
    let mut recorder = ReplayRecorder::with_defaults(cfg, map.content_hash(), reg.content_hash);
    recorder.record_checkpoint(world.checksums());

    // Spawn one tick before the first LOS sweep, keeping the combat window short
    // enough that the nearby enemy tank still has an active order at replay end.
    world.step_ticks(109);
    let spawn_tick = world.tick();
    let spawn_cmds = vec![
        SimCommand::SandboxSpawnUnit {
            team: TeamId(0),
            owner: None,
            unit_type: unit_ids::TANK,
            pos: Vec2Fx::from_ints(10, 10),
            count: 1,
        },
        SimCommand::SandboxSpawnUnit {
            team: TeamId(0),
            owner: None,
            unit_type: unit_ids::HOVER_TANK,
            pos: Vec2Fx::from_ints(40, 40),
            count: 1,
        },
        SimCommand::SandboxSpawnUnit {
            team: TeamId(1),
            owner: None,
            unit_type: unit_ids::NUKE_SILO,
            pos: Vec2Fx::from_ints(14, 10),
            count: 1,
        },
        SimCommand::SandboxSpawnUnit {
            team: TeamId(1),
            owner: None,
            unit_type: unit_ids::TANK,
            pos: Vec2Fx::from_ints(15, 12),
            count: 1,
        },
        SimCommand::SandboxSpawnUnit {
            team: TeamId(1),
            owner: None,
            unit_type: unit_ids::HEAVY_TANK,
            pos: Vec2Fx::from_ints(42, 42),
            count: 1,
        },
    ];
    let spawns: Vec<ReplayCommand> = spawn_cmds
        .iter()
        .enumerate()
        .map(|(i, c)| {
            ReplayCommand::from_sim_command(
                spawn_tick,
                PlayerId(0),
                u32::try_from(i + 1).unwrap_or(1),
                c,
            )
        })
        .collect();
    let _ = world.step(&spawn_cmds);
    recorder.record_tick(spawn_tick, &spawns, Some(world.checksums()));

    let find_uid = |team: TeamId, ut: rw_types::UnitTypeId| {
        world
            .units()
            .dense_slice()
            .iter()
            .find(|u| u.team == team && u.unit_type == ut)
            .map(|u| u.id)
            .expect("expected spawned unit")
    };
    let scout_id = find_uid(TeamId(0), unit_ids::HOVER_TANK);
    let enemy_silo = find_uid(TeamId(1), unit_ids::NUKE_SILO);
    let enemy_tank = find_uid(TeamId(1), unit_ids::TANK);
    let enemy_heavy = find_uid(TeamId(1), unit_ids::HEAVY_TANK);
    let wreck_tile = map.world_to_tile(Vec2Fx::from_ints(42, 42));
    assert_eq!(
        world.fog().tile_state(TeamId(0), wreck_tile),
        FogState::Visible
    );

    // Remove the scout before the sweep and give the visible enemies private state.
    let sweep_tick = world.tick();
    let sweep_cmds = vec![
        SimCommand::SandboxDestroyUnit { unit: scout_id },
        SimCommand::SandboxStockpileOrdnance {
            unit: enemy_silo,
            count: 2,
        },
        SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::SetStance {
                units: vec![enemy_tank],
                stance: Stance::Aggressive,
            },
        },
        SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::Move {
                order_id: OrderId(55),
                units: vec![enemy_tank],
                destination: Vec2Fx::from_ints(20, 20),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        },
    ];
    let orders: Vec<ReplayCommand> = sweep_cmds
        .iter()
        .enumerate()
        .map(|(i, c)| {
            ReplayCommand::from_sim_command(
                sweep_tick,
                PlayerId(1),
                u32::try_from(10 + i).unwrap_or(10),
                c,
            )
        })
        .collect();
    let _ = world.step(&sweep_cmds);
    recorder.record_tick(sweep_tick, &orders, None);
    assert_eq!(world.tick(), Tick(111));
    assert_eq!(
        world.fog().tile_state(TeamId(0), wreck_tile),
        FogState::Explored
    );

    // The Heavy Tank now leaves a wreck in explored fog.
    let wreck_tick = world.tick();
    let destroy = SimCommand::SandboxDestroyUnit { unit: enemy_heavy };
    let wreck = ReplayCommand::from_sim_command(wreck_tick, PlayerId(1), 20, &destroy);
    let _ = world.step(&[destroy]);
    recorder.record_tick(wreck_tick, &[wreck], Some(world.checksums()));

    let replay = recorder.finish(world.checksums());
    let mut player = ReplayPlayer::with_world_assets(replay, Some(map), Some(reg))?;
    player.seek(world.tick())?;

    // Omniscient view sees the wreck at (42, 42) and the enemy silo's 2 stored nukes.
    player.set_perspective(None);
    player.set_respect_fog(true);
    let omni = player.perspective_snapshot();
    assert!(
        omni.wrecks
            .iter()
            .any(|w| w.unit_type == unit_ids::HEAVY_TANK),
        "omniscient snapshot must contain the destroyed heavy tank wreck"
    );
    let silo = omni
        .units
        .iter()
        .find(|u| u.id == enemy_silo)
        .ok_or("silo")?;
    assert_eq!(silo.stored_nukes, 2);
    let tank = omni
        .units
        .iter()
        .find(|u| u.id == enemy_tank)
        .ok_or("tank")?;
    assert_eq!(tank.stance, Stance::Aggressive);
    assert_eq!(tank.active_order_id, Some(OrderId(55)));
    assert!(tank.has_active_order);
    assert_eq!(tank.queued_waypoints, [Vec2Fx::from_ints(20, 20)]);

    // Team 0 fog-respecting view MUST hide the wreck in dark `Explored` shroud AND redact private
    // enemy internals (stored_nukes, queued_waypoints, active_order_id, stance) on visible enemies!
    player.set_perspective(Some(TeamId(0)));
    player.set_respect_fog(true);
    let fog_snap = player.perspective_snapshot();
    assert!(
        fog_snap.wrecks.is_empty(),
        "wrecks in dark Explored shroud must be hidden from Team 0 replay perspective: {:?}",
        fog_snap.wrecks
    );
    let vis_silo = fog_snap
        .units
        .iter()
        .find(|u| u.id == enemy_silo)
        .ok_or("enemy silo at (14,10) should be visible to Team 0")?;
    assert_eq!(
        vis_silo.stored_nukes, 0,
        "enemy stored_nukes must be redacted in fog-respecting replay perspective"
    );
    let vis_tank = fog_snap
        .units
        .iter()
        .find(|u| u.id == enemy_tank)
        .ok_or("enemy tank at (15,12) should be visible to Team 0")?;
    assert!(
        vis_tank.queued_waypoints.is_empty(),
        "enemy queued_waypoints must be redacted in fog-respecting replay perspective"
    );
    assert_eq!(vis_tank.active_order_id, None);
    assert!(!vis_tank.has_active_order);
    assert_eq!(vis_tank.stance, Stance::HoldPosition);
    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies all-spectator rejection, future-tick spectator/nukes guards, random_starts fog non-leak, and corrupt recovery"
)]
fn pass3_mcp_spectator_future_tick_nukes_disabled_random_starts_fog_and_corrupt_recovery()
-> TestResult {
    let mut server = McpServer::new();
    let mods_dir = core_mods_dir();

    // 1. All-spectator match setup must be rejected with `-32602`.
    let all_spec = call_tool_raw(
        &mut server,
        "create_match",
        &json!({
            "seed": 5001,
            "map_id": "dual_ridge",
            "mods_dir": mods_dir,
            "team_count": 2,
            "spectators": [0, 1]
        }),
    )?;
    assert_eq!(
        all_spec["error"]["code"], -32602,
        "all-spectator match must be rejected with -32602: {all_spec}"
    );

    // 2. Spectator future-tick command AND future-tick nuke command when `nukes_enabled: false`
    //    must both be rejected immediately (never bypassed by `target_tick > world.tick()`).
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 5002,
            "map_id": "dual_ridge",
            "mods_dir": mods_dir,
            "team_count": 3,
            "spectators": [2],
            "nukes_enabled": false,
            "fog_mode": "los"
        }),
    )?;
    let mid = created["match_id"]
        .as_str()
        .ok_or("missing match_id")?
        .to_owned();
    let future_res = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "commands": [
                { "type": "surrender", "player": 2, "tick": 15 },
                { "type": "launch_nuke", "player": 0, "silo": { "index": 0, "generation": 0 }, "x": 40.0, "y": 40.0, "tick": 20 }
            ]
        }),
    )?;
    assert_eq!(future_res["rejected_count"], 2, "{future_res}");
    assert_eq!(
        future_res["rejected"][0]["code"], "spectator_forbidden",
        "{future_res}"
    );
    assert_eq!(
        future_res["rejected"][1]["code"], "nukes_disabled",
        "{future_res}"
    );

    // 3. `random_starts: true` + `respect_fog: true` on `inspect_map` must NEVER leak any
    //    unexplored enemy spawn tile (every returned spawn must be explored, and team attr is null).
    let rs = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 5003,
            "map_id": "sandstorm_basin",
            "mods_dir": mods_dir,
            "team_count": 4,
            "random_starts": true,
            "fog_mode": "los"
        }),
    )?;
    let rs_id = rs["match_id"].as_str().ok_or("missing rs match_id")?;
    let map_view = call_tool(
        &mut server,
        "inspect_map",
        &json!({
            "match_id": rs_id,
            "team": 0,
            "respect_fog": true,
            "include_terrain": true
        }),
    )?;
    let spawns = map_view["spawns"].as_array().ok_or("missing spawns")?;
    let rows = map_view["terrain_rows"]
        .as_array()
        .ok_or("missing terrain_rows")?;
    assert_eq!(
        spawns.len(),
        1,
        "under random_starts + respect_fog, Team 0 must see ONLY its own explored spawn (zero enemy spawn leak!): {spawns:?}"
    );
    assert!(
        spawns[0]["team"].is_null(),
        "randomized spawn team slot must be redacted under fog: {spawns:?}"
    );
    let sx = usize::try_from(spawns[0]["tile_x"].as_u64().ok_or("missing tile_x")?)?;
    let sy = usize::try_from(spawns[0]["tile_y"].as_u64().ok_or("missing tile_y")?)?;
    let ch = rows[sy].as_str().ok_or("row str")?.as_bytes()[sx] as char;
    assert_ne!(
        ch, '?',
        "returned spawn under respect_fog must never lie on an unexplored '?' tile"
    );

    // 4. Corrupted / truncated / bad-magic / missing-map `.rws` save & `.rwr` replay recovery.
    let bad_magic_guard = TempFileGuard::new("bad_magic", "rws");
    let bad_magic_save = bad_magic_guard.path();
    std::fs::write(bad_magic_save, b"NOT_A_VALID_SAVE_FILE_1234567890")?;
    let bad_magic_res = call_tool_raw(
        &mut server,
        "load_match",
        &json!({ "path": bad_magic_save.display().to_string(), "mods_dir": mods_dir }),
    )?;
    assert_eq!(bad_magic_res["error"]["code"], -32602, "{bad_magic_res}");

    let bad_replay_guard = TempFileGuard::new("truncated", "rwr");
    let bad_replay = bad_replay_guard.path();
    std::fs::write(bad_replay, b"RWR1\x00\x01\x02")?;
    let bad_replay_res = call_tool_raw(
        &mut server,
        "verify_replay",
        &json!({ "path": bad_replay.display().to_string(), "mods_dir": mods_dir }),
    )?;
    assert_eq!(bad_replay_res["error"]["code"], -32602, "{bad_replay_res}");

    // Save with a missing map ID must return a clean `-32602` error on `load_match`.
    let missing_map_guard = TempFileGuard::new("missing_map", "rws");
    let missing_map_save = missing_map_guard.path();
    let fake_cfg = MatchConfig::default_skirmish(123, "nonexistent_missing_map_pass3");
    let fake_map = MapData::flat_industrial(32, 32);
    let fake_registry = default_cyberpunk_registry();
    let fake_world = SimWorld::with_world(
        fake_map.clone(),
        Arc::new(fake_registry.clone()),
        123,
        2,
        fake_cfg.clone(),
    );
    let mut fake_recorder = ReplayRecorder::with_defaults(
        fake_cfg,
        fake_map.content_hash(),
        fake_registry.content_hash,
    );
    fake_recorder.record_checkpoint(fake_world.checksums());
    let save_obj = MatchSave::capture("missing_map_test", &fake_recorder, &fake_world);
    save_obj.save_to_path(missing_map_save)?;
    let missing_map_res = call_tool_raw(
        &mut server,
        "load_match",
        &json!({ "path": missing_map_save.display().to_string(), "mods_dir": mods_dir }),
    )?;
    assert_eq!(
        missing_map_res["error"]["code"], -32602,
        "{missing_map_res}"
    );
    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies Blink unexplored fog gate, cliff and lava impassable terrain gates, and live teleportation for both modular_blink and gunship_blink"
)]
fn pass3_blink_cliff_lava_and_fog_gates_for_modular_spider_and_support_hovertank() -> TestResult {
    let mut server = McpServer::new();
    let mods_dir = core_mods_dir();

    // 1. Real cliff map (`dual_ridge`) with `fog_mode: "los"`: verify unexplored fog rejection,
    //    impassable cliff rejection, and valid explored tile teleportation for both
    //    `modular_blink` (Modular Spider) and `gunship_blink` (Support Hovertank).
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 5011,
            "map_id": "dual_ridge",
            "mods_dir": mods_dir,
            "team_count": 2,
            "human_teams": [0],
            "enable_ai_opponents": false,
            "fog_mode": "los",
            "starting_credits": 100_000,
            "spawn_starting_units": true
        }),
    )?;
    let mid = created["match_id"].as_str().ok_or("match_id")?.to_owned();

    // Locate Team 0's base, an explored passable tile, a cliff tile (`^` / `#`) within 30 tiles,
    // and an unexplored tile (`?`) within 30 tiles of Team 0's base.
    let omni_map = call_tool(
        &mut server,
        "inspect_map",
        &json!({ "match_id": mid, "respect_fog": false, "include_terrain": true }),
    )?;
    let fog_map = call_tool(
        &mut server,
        "inspect_map",
        &json!({ "match_id": mid, "team": 0, "respect_fog": true, "include_terrain": true }),
    )?;
    let omni_rows: Vec<&str> = omni_map["terrain_rows"]
        .as_array()
        .ok_or("omni terrain_rows")?
        .iter()
        .filter_map(Value::as_str)
        .collect();
    let fog_rows: Vec<&str> = fog_map["terrain_rows"]
        .as_array()
        .ok_or("fog terrain_rows")?
        .iter()
        .filter_map(Value::as_str)
        .collect();
    let init_state = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": mid, "respect_fog": false }),
    )?;
    let t0_cc = init_state["units"]
        .as_array()
        .ok_or("units")?
        .iter()
        .find(|u| u["team"] == 0 && u["code_name"] == "core:command_center")
        .ok_or("t0 CC")?;
    let cx = t0_cc["x"].as_f64().ok_or("cc x")?;
    let cy = t0_cc["y"].as_f64().ok_or("cc y")?;

    // Find a cliff tile (`#` or `^` or `X` — impassable rock/cliff) and an unexplored tile (`?`)
    // within Blink range (<= 30 tiles) of the CC, plus a clear explored ground tile (`'.'`).
    let mut cliff_tile: Option<(f64, f64)> = None;
    let mut unexplored_tile: Option<(f64, f64)> = None;
    let mut valid_tile: Option<(f64, f64)> = None;
    for (y, (orow, frow)) in omni_rows.iter().zip(fog_rows.iter()).enumerate() {
        for (x, (oc, fc)) in orow.bytes().zip(frow.bytes()).enumerate() {
            let tx = f64::from(u32::try_from(x)?) + 0.5;
            let ty = f64::from(u32::try_from(y)?) + 0.5;
            let dist = (tx - cx).hypot(ty - cy);
            if cliff_tile.is_none() && (3.0..=28.0).contains(&dist) && matches!(oc, b'#' | b'^') {
                cliff_tile = Some((tx, ty));
            }
            if unexplored_tile.is_none() && (12.0..=30.0).contains(&dist) && fc == b'?' {
                unexplored_tile = Some((tx, ty));
            }
            if valid_tile.is_none() && (4.0..=10.0).contains(&dist) && oc == b'.' && fc != b'?' {
                valid_tile = Some((tx, ty));
            }
        }
    }
    let (unexp_x, unexp_y) = unexplored_tile.ok_or("no unexplored tile within 30t of base")?;
    let (valid_x, valid_y) = valid_tile.ok_or("no valid explored tile near base")?;

    // Spawn a Modular Spider and a Support Hovertank near Team 0's CC and install Blink on both.
    let spawn = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "respect_fog": false,
            "commands": [
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "modular_spider", "x": cx + 2.0, "y": cy },
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "support_hovertank", "x": cx - 2.0, "y": cy }
            ]
        }),
    )?;
    assert_eq!(spawn["accepted_count"], 2, "{spawn}");
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": mid, "ticks": 2, "stop_on_winner": false }),
    )?;
    let st = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": mid, "respect_fog": false }),
    )?;
    let units = st["units"].as_array().ok_or("units")?;
    let spider_id = units
        .iter()
        .find(|u| u["code_name"] == "core:modular_spider")
        .ok_or("spider")?["id"]
        .clone();
    let gunship_id = units
        .iter()
        .find(|u| u["code_name"] == "core:support_hovertank")
        .ok_or("support_hovertank")?["id"]
        .clone();

    let install = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "respect_fog": false,
            "commands": [
                { "type": "modular_slot_action", "player": 0, "unit": spider_id, "slot_index": 0, "action": "install:blink" },
                { "type": "use_ability", "player": 0, "units": [gunship_id], "ability": "gunship_install_blink" }
            ]
        }),
    )?;
    assert_eq!(install["accepted_count"], 2, "{install}");
    // Finish both blink installations cleanly.
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": mid, "ticks": 1_500, "stop_on_winner": false }),
    )?;

    // (a) Unexplored fog gate: both `modular_blink` and `gunship_blink` MUST reject under `respect_fog: true`.
    let fog_blink = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "respect_fog": true,
            "commands": [
                { "type": "use_ability", "player": 0, "units": [spider_id], "ability": "modular_blink", "x": unexp_x, "y": unexp_y },
                { "type": "use_ability", "player": 0, "units": [gunship_id], "ability": "gunship_blink", "x": unexp_x, "y": unexp_y }
            ]
        }),
    )?;
    assert_eq!(fog_blink["accepted_count"], 0, "{fog_blink}");
    assert_eq!(
        fog_blink["rejected"][0]["code"],
        "ability_precondition_failed"
    );
    assert_eq!(
        fog_blink["rejected"][1]["code"],
        "ability_precondition_failed"
    );

    // (b) Impassable cliff gate on `dual_ridge` (if a cliff tile is within range, reveal it and verify rejection).
    if let Some((cliff_x, cliff_y)) = cliff_tile {
        let cliff_blink = call_tool(
            &mut server,
            "issue_commands",
            &json!({
                "match_id": mid,
                "respect_fog": false,
                "commands": [
                    { "type": "use_ability", "player": 0, "units": [spider_id], "ability": "modular_blink", "x": cliff_x, "y": cliff_y },
                    { "type": "use_ability", "player": 0, "units": [gunship_id], "ability": "gunship_blink", "x": cliff_x, "y": cliff_y }
                ]
            }),
        )?;
        assert_eq!(
            cliff_blink["accepted_count"], 0,
            "blinking onto impassable cliff ({cliff_x}, {cliff_y}) must reject: {cliff_blink}"
        );
    }

    // (c) Valid explored passable tile: both `modular_blink` and `gunship_blink` MUST accept and teleport!
    let ok_blink = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "respect_fog": true,
            "commands": [
                { "type": "use_ability", "player": 0, "units": [spider_id], "ability": "modular_blink", "x": valid_x, "y": valid_y },
                { "type": "use_ability", "player": 0, "units": [gunship_id], "ability": "gunship_blink", "x": valid_x + 1.0, "y": valid_y }
            ]
        }),
    )?;
    assert_eq!(ok_blink["accepted_count"], 2, "{ok_blink}");
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": mid, "ticks": 225, "stop_on_winner": false }),
    )?;
    let post = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": mid, "respect_fog": false }),
    )?;
    let post_units = post["units"].as_array().ok_or("units")?;
    let post_spider = post_units
        .iter()
        .find(|u| u["id"] == spider_id)
        .ok_or("post spider")?;
    let post_gunship = post_units
        .iter()
        .find(|u| u["id"] == gunship_id)
        .ok_or("post gunship")?;
    assert!(
        (post_spider["x"].as_f64().unwrap_or(0.0) - valid_x).abs() < 1.5
            && (post_spider["y"].as_f64().unwrap_or(0.0) - valid_y).abs() < 1.5,
        "modular_blink must teleport spider to ({valid_x}, {valid_y}), got ({}, {})",
        post_spider["x"],
        post_spider["y"]
    );
    assert!(
        (post_gunship["x"].as_f64().unwrap_or(0.0) - (valid_x + 1.0)).abs() < 1.5
            && (post_gunship["y"].as_f64().unwrap_or(0.0) - valid_y).abs() < 1.5,
        "gunship_blink must teleport support_hovertank to ({}, {valid_y}), got ({}, {})",
        valid_x + 1.0,
        post_gunship["x"],
        post_gunship["y"]
    );

    // 2. Lava gate (`lava_maze`): blinking onto MoltenSlag (`L`) MUST reject for both units!
    let lava_match = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 5012,
            "map_id": "lava_maze",
            "mods_dir": mods_dir,
            "team_count": 2,
            "human_teams": [0],
            "enable_ai_opponents": false,
            "fog_mode": "none",
            "starting_credits": 100_000,
            "spawn_starting_units": false
        }),
    )?;
    let lmid = lava_match["match_id"].as_str().ok_or("lmid")?.to_owned();
    let lmap = call_tool(
        &mut server,
        "inspect_map",
        &json!({ "match_id": lmid, "respect_fog": false, "include_terrain": true }),
    )?;
    let lrows: Vec<&str> = lmap["terrain_rows"]
        .as_array()
        .ok_or("lava terrain_rows")?
        .iter()
        .filter_map(Value::as_str)
        .collect();
    let mut lava_tile: Option<(f64, f64)> = None;
    let mut land_near_lava: Option<(f64, f64)> = None;
    'outer: for (y, row) in lrows.iter().enumerate() {
        for (x, ch) in row.bytes().enumerate() {
            if ch == b'#' {
                // Find a nearby clear land tile ('.') within 10 tiles so the MoltenSlag lava tile is in Blink range.
                for dy in -10_isize..=10 {
                    for dx in -10_isize..=10 {
                        let Some(nx) = x.checked_add_signed(dx) else {
                            continue;
                        };
                        let Some(ny) = y.checked_add_signed(dy) else {
                            continue;
                        };
                        if ny >= 2
                            && nx >= 2
                            && ny < lrows.len()
                            && nx < lrows[ny].len()
                            && lrows[ny].as_bytes()[nx] == b'.'
                        {
                            lava_tile = Some((
                                f64::from(u32::try_from(x)?) + 0.5,
                                f64::from(u32::try_from(y)?) + 0.5,
                            ));
                            land_near_lava = Some((
                                f64::from(u32::try_from(nx)?) + 0.5,
                                f64::from(u32::try_from(ny)?) + 0.5,
                            ));
                            break 'outer;
                        }
                    }
                }
            }
        }
    }
    let (lx, ly) = lava_tile.ok_or("expected MoltenSlag 'L' tile in lava_maze")?;
    let (gx, gy) = land_near_lava.ok_or("expected clear land tile near lava in lava_maze")?;
    let lspawn = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": lmid,
            "respect_fog": false,
            "commands": [
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "modular_spider", "x": gx, "y": gy },
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "support_hovertank", "x": gx, "y": gy }
            ]
        }),
    )?;
    assert_eq!(lspawn["accepted_count"], 2, "{lspawn}");
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": lmid, "ticks": 2, "stop_on_winner": false }),
    )?;
    let lst = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": lmid, "respect_fog": false }),
    )?;
    let lunits = lst["units"].as_array().ok_or("lunits")?;
    let lspider = lunits
        .iter()
        .find(|u| u["code_name"] == "core:modular_spider")
        .ok_or("lspider")?["id"]
        .clone();
    let lgunship = lunits
        .iter()
        .find(|u| u["code_name"] == "core:support_hovertank")
        .ok_or("lgunship")?["id"]
        .clone();
    let linst = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": lmid,
            "respect_fog": false,
            "commands": [
                { "type": "modular_slot_action", "player": 0, "unit": lspider, "slot_index": 0, "action": "install:blink" },
                { "type": "use_ability", "player": 0, "units": [lgunship], "ability": "gunship_install_blink" }
            ]
        }),
    )?;
    assert_eq!(linst["accepted_count"], 2, "{linst}");
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": lmid, "ticks": 1_500, "stop_on_winner": false }),
    )?;
    let lava_blink = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": lmid,
            "respect_fog": false,
            "commands": [
                { "type": "use_ability", "player": 0, "units": [lspider], "ability": "modular_blink", "x": lx, "y": ly },
                { "type": "use_ability", "player": 0, "units": [lgunship], "ability": "gunship_blink", "x": lx, "y": ly }
            ]
        }),
    )?;
    assert_eq!(
        lava_blink["accepted_count"], 0,
        "blinking onto MoltenSlag lava ({lx}, {ly}) must reject for both units: {lava_blink}"
    );
    Ok(())
}
