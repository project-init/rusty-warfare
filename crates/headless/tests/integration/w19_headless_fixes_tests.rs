//! Wave 19 Stage 19B Headless & MCP regression test suite:
//!
//! 1. `[Wave 19 P1-4a]` MCP `issue_commands` with `cancel_construction` cleanly cancels an
//!    in-progress timed `revert_structure` on completed `extractor_reinforced` and
//!    `extractor_overclocked` structures without destroying them or paying refund, while still
//!    rejecting `cancel_construction` on normal completed non-reverting structures, forward
//!    upgrades, and ally-owned reverting structures under `shared_control: false`.

use std::io::Cursor;
use std::path::{Path, PathBuf};

use rw_headless::McpServer;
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

fn call_tool(server: &mut McpServer, name: &str, arguments: &Value) -> TestResult<Value> {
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
    let val: Value = serde_json::from_str(resp_str.trim())?;
    if let Some(err) = val.get("error").filter(|v| !v.is_null()) {
        return Err(format!("MCP tool '{name}' failed: {err}").into());
    }
    Ok(val["result"]["structuredContent"].clone())
}

fn find_unit_by_id<'a>(state: &'a Value, id: &Value) -> TestResult<&'a Value> {
    state["units"]
        .as_array()
        .ok_or("missing units array")?
        .iter()
        .find(|u| &u["id"] == id)
        .ok_or_else(|| format!("unit {id} not found in state").into())
}

fn find_unit_near<'a>(
    state: &'a Value,
    team: u64,
    slug: &str,
    target_xy: (f64, f64),
) -> TestResult<&'a Value> {
    state["units"]
        .as_array()
        .ok_or("missing units array")?
        .iter()
        .filter(|u| {
            u["team"].as_u64() == Some(team)
                && u["code_name"]
                    .as_str()
                    .is_some_and(|c| c == slug || c.ends_with(&format!(":{slug}")))
        })
        .min_by(|a, b| {
            let da = (a["x"].as_f64().unwrap_or(0.0) - target_xy.0)
                .hypot(a["y"].as_f64().unwrap_or(0.0) - target_xy.1);
            let db = (b["x"].as_f64().unwrap_or(0.0) - target_xy.0)
                .hypot(b["y"].as_f64().unwrap_or(0.0) - target_xy.1);
            da.total_cmp(&db)
        })
        .ok_or_else(|| format!("unit '{slug}' for team {team} near {target_xy:?} not found").into())
}

fn code_name_matches(unit: &Value, slug: &str) -> bool {
    unit["code_name"]
        .as_str()
        .is_some_and(|c| c == slug || c.ends_with(&format!(":{slug}")))
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end MCP test covering cancel_construction on reverting extractor_reinforced and extractor_overclocked, normal completed and forward-upgrade rejections, shared_control=false ownership enforcement, and verify_replay"
)]
fn w19_p1_4a_mcp_cancel_construction_cancels_active_timed_revert_and_respects_ownership()
-> TestResult {
    let mut server = McpServer::new();

    // 2v2 match with shared_control: false (P0 + P1 on Team 0, P2 + P3 on Team 1) so we verify
    // both active timed-revert cancellation AND shared_control == false ownership enforcement!
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 19_104,
            "test_flat_map": true, "map_id": "w19_cancel_revert_arena",
            "mods_dir": core_mods_dir(),
            "team_count": 4,
            "alliances": [0, 0, 1, 1],
            "human_teams": [0, 1],
            "shared_control": false,
            "starting_credits": 50_000,
            "spawn_starting_units": false
        }),
    )?;
    let match_id = created["match_id"].as_str().ok_or("match_id")?.to_owned();

    let spawn = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "sandbox_spawn_unit", "team": 0, "owner": 0, "unit_type": "extractor_reinforced", "x": 14.0, "y": 14.0 },
                { "type": "sandbox_spawn_unit", "team": 0, "owner": 0, "unit_type": "extractor_overclocked", "x": 20.0, "y": 14.0 },
                { "type": "sandbox_spawn_unit", "team": 0, "owner": 0, "unit_type": "land_factory_t1", "x": 26.0, "y": 14.0 },
                { "type": "sandbox_spawn_unit", "team": 0, "owner": 0, "unit_type": "extractor_t1", "x": 32.0, "y": 14.0 },
                { "type": "sandbox_spawn_unit", "team": 0, "owner": 1, "unit_type": "extractor_reinforced", "x": 38.0, "y": 14.0 },
                { "type": "sandbox_spawn_unit", "team": 1, "owner": 2, "unit_type": "command_center", "x": 50.0, "y": 50.0 }
            ]
        }),
    )?;
    assert_eq!(spawn["accepted_count"], 6, "{spawn}");
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 2 }),
    )?;

    let st0 = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id }),
    )?;
    let p0_reinf = find_unit_near(&st0, 0, "extractor_reinforced", (14.0, 14.0))?["id"].clone();
    let p0_over = find_unit_near(&st0, 0, "extractor_overclocked", (20.0, 14.0))?["id"].clone();
    let p0_fac = find_unit_near(&st0, 0, "land_factory_t1", (26.0, 14.0))?["id"].clone();
    let p0_ext_t1 = find_unit_near(&st0, 0, "extractor_t1", (32.0, 14.0))?["id"].clone();
    let p1_reinf = find_unit_near(&st0, 0, "extractor_reinforced", (38.0, 14.0))?["id"].clone();
    assert_ne!(p0_reinf, p1_reinf);

    // 1. Before any revert is started, `cancel_construction` MUST reject all completed structures
    //    (including revertible extractors and normal completed factory) with "not_under_construction"!
    let pre_cancel = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "cancel_construction", "player": 0, "structure": p0_reinf },
                { "type": "cancel_construction", "player": 0, "structure": p0_over },
                { "type": "cancel_construction", "player": 0, "structure": p0_fac }
            ]
        }),
    )?;
    assert_eq!(pre_cancel["accepted_count"], 0, "{pre_cancel}");
    assert_eq!(pre_cancel["rejected_count"], 3, "{pre_cancel}");
    for entry in pre_cancel["rejected"].as_array().ok_or("rejected")? {
        assert_eq!(entry["code"], "not_under_construction", "{entry}");
    }

    // 2. Start timed reverts on P0's extractor_reinforced (333t), P0's extractor_overclocked (3000t),
    //    P1's extractor_reinforced (333t), plus a forward upgrade on P0's extractor_t1 -> extractor_t2.
    let start_ops = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "revert_structure", "player": 0, "structure": p0_reinf },
                { "type": "revert_structure", "player": 0, "structure": p0_over },
                { "type": "revert_structure", "player": 1, "structure": p1_reinf },
                { "type": "upgrade_structure", "player": 0, "structure": p0_ext_t1, "target_type": "extractor_t2" }
            ]
        }),
    )?;
    assert_eq!(start_ops["accepted_count"], 4, "{start_ops}");
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 15 }),
    )?;

    // 3. Issue `cancel_construction` while all timed reverts + forward upgrade are active:
    //    - P0 on P0's reverting `extractor_reinforced` -> ACCEPTED!
    //    - P0 on P0's reverting `extractor_overclocked` -> ACCEPTED!
    //    - P0 on P0's normal completed `land_factory_t1` -> REJECTED ("not_under_construction")!
    //    - P0 on P0's forward-upgrading `extractor_t1` -> REJECTED ("not_under_construction")!
    //    - P0 on P1's reverting `extractor_reinforced` (shared_control: false) -> REJECTED ("not_owned")!
    //    - P1 on P1's own reverting `extractor_reinforced` -> ACCEPTED!
    let cancel_res = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "cancel_construction", "player": 0, "structure": p0_reinf },
                { "type": "cancel_construction", "player": 0, "structure": p0_over },
                { "type": "cancel_construction", "player": 0, "structure": p0_fac },
                { "type": "cancel_construction", "player": 0, "structure": p0_ext_t1 },
                { "type": "cancel_construction", "player": 0, "structure": p1_reinf },
                { "type": "cancel_construction", "player": 1, "structure": p1_reinf }
            ]
        }),
    )?;
    assert_eq!(
        cancel_res["accepted_count"], 3,
        "cancel_construction must accept active timed reverts for their owners: {cancel_res}"
    );
    assert_eq!(cancel_res["rejected_count"], 3, "{cancel_res}");
    let rejected = cancel_res["rejected"].as_array().ok_or("rejected")?;
    assert_eq!(rejected[0]["index"], 2);
    assert_eq!(rejected[0]["code"], "not_under_construction");
    assert_eq!(rejected[1]["index"], 3);
    assert_eq!(rejected[1]["code"], "not_under_construction");
    assert_eq!(rejected[2]["index"], 4);
    assert_eq!(rejected[2]["code"], "not_owned");

    // 4. Advance past the 333-tick reinforced revert duration (400 ticks).
    //    All three canceled extractors MUST remain alive at their original upgraded types
    //    (NOT reverted to extractor_t3 and NOT destroyed)!
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 400 }),
    )?;
    let st_after = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id }),
    )?;
    let u_p0_reinf = find_unit_by_id(&st_after, &p0_reinf)?;
    let u_p0_over = find_unit_by_id(&st_after, &p0_over)?;
    let u_p1_reinf = find_unit_by_id(&st_after, &p1_reinf)?;
    assert!(
        code_name_matches(u_p0_reinf, "extractor_reinforced"),
        "canceled revert must keep p0 extractor_reinforced intact, got {u_p0_reinf}"
    );
    assert!(
        code_name_matches(u_p0_over, "extractor_overclocked"),
        "canceled revert must keep p0 extractor_overclocked intact, got {u_p0_over}"
    );
    assert!(
        code_name_matches(u_p1_reinf, "extractor_reinforced"),
        "canceled revert must keep p1 extractor_reinforced intact, got {u_p1_reinf}"
    );

    // 5. Once the timed revert has been canceled, issuing `cancel_construction` again MUST reject
    //    with "not_under_construction", while re-issuing `revert_structure` MUST succeed!
    let post_check = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "cancel_construction", "player": 0, "structure": p0_reinf },
                { "type": "cancel_construction", "player": 0, "structure": p0_over },
                { "type": "revert_structure", "player": 0, "structure": p0_over }
            ]
        }),
    )?;
    assert_eq!(post_check["rejected_count"], 2, "{post_check}");
    assert_eq!(post_check["rejected"][0]["code"], "not_under_construction");
    assert_eq!(post_check["rejected"][1]["code"], "not_under_construction");
    assert_eq!(
        post_check["accepted_count"], 1,
        "revert_structure must be accepted again after prior timed revert was canceled: {post_check}"
    );

    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 5 }),
    )?;
    let verified = call_tool(
        &mut server,
        "verify_replay",
        &json!({ "match_id": match_id }),
    )?;
    assert_eq!(verified["passed"], true, "{verified}");
    Ok(())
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

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "exercises sandbox_only, spectators, 1p sandbox, random_starts, and corrupt save recovery"
)]
fn w19_sandbox_only_restrictions_spectators_random_starts_and_corrupt_save_recovery() -> TestResult
{
    let mut server = McpServer::new();
    let mods_dir = core_mods_dir();

    // 1. Non-sandbox skirmish with spectator slot 2:
    //    - Slot 2 spawns zero units
    //    - Slot 2 gameplay commands rejected with `spectator_forbidden`
    //    - `sandbox_only` units/structures rejected with `sandbox_only` outside sandbox
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 9101,
            "map_id": "dual_ridge",
            "mods_dir": mods_dir,
            "team_count": 3,
            "spectators": [2],
            "game_mode": "standard_skirmish",
            "starting_credits": 20_000,
            "fog_mode": "los"
        }),
    )?;
    let match_id = created["match_id"].as_str().ok_or("missing match_id")?;
    assert_eq!(created["spectators"], json!([2]), "{created}");
    assert_eq!(created["unit_counts_per_team"]["2"], 0, "{created}");
    assert_eq!(created["structure_counts_per_team"]["2"], 0, "{created}");

    let state = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id }),
    )?;
    let p0_builder = state["units"]
        .as_array()
        .ok_or("missing units")?
        .iter()
        .find(|u| {
            u["team"] == 0
                && u["code_name"]
                    .as_str()
                    .is_some_and(|n| n.ends_with("builder"))
        })
        .ok_or("missing p0 builder")?["id"]
        .clone();

    let res = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "surrender", "player": 2 },
                {
                    "type": "build_structure",
                    "player": 0,
                    "builders": [p0_builder],
                    "structure": "laboratory",
                    "tile_x": 16,
                    "tile_y": 16
                }
            ]
        }),
    )?;
    assert_eq!(res["rejected_count"], 2, "{res}");
    assert_eq!(res["rejected"][0]["code"], "spectator_forbidden", "{res}");
    assert_eq!(res["rejected"][1]["code"], "sandbox_only", "{res}");

    // 2. Single-player Sandbox (`team_count: 1`) succeeds.
    let sb = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 9102,
            "map_id": "dual_ridge",
            "mods_dir": mods_dir,
            "team_count": 1,
            "game_mode": "sandbox"
        }),
    )?;
    assert_eq!(sb["is_sandbox"], true, "{sb}");
    assert_eq!(sb["player_count"], 1, "{sb}");

    // 3. `random_starts: true` deterministically shuffles spawns while preserving map_hash & replay parity.
    let rs = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 9103,
            "map_id": "sandstorm_basin",
            "mods_dir": mods_dir,
            "team_count": 4,
            "random_starts": true,
            "game_mode": "standard_skirmish"
        }),
    )?;
    let rs_id = rs["match_id"].as_str().ok_or("missing match_id")?;
    assert_eq!(rs["random_starts"], true, "{rs}");
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": rs_id, "ticks": 60 }),
    )?;
    let verified = call_tool(&mut server, "verify_replay", &json!({ "match_id": rs_id }))?;
    assert_eq!(verified["passed"], true, "{verified}");

    // 4. Corrupted save file returns clean JSON-RPC `-32602` error without crashing or dropping active matches.
    let tmp_bad =
        std::env::temp_dir().join(format!("rw_w19_corrupt_save_{}.rws", std::process::id()));
    std::fs::write(&tmp_bad, b"RWS1_CORRUPTED_GARBAGE_BYTES")?;
    let bad_resp = call_tool_raw(
        &mut server,
        "load_match",
        &json!({ "path": tmp_bad.display().to_string() }),
    )?;
    let _ = std::fs::remove_file(&tmp_bad);
    assert_eq!(bad_resp["error"]["code"], -32602, "{bad_resp}");
    assert!(
        server.active_match_count() >= 3,
        "failed load must not disturb active matches"
    );
    Ok(())
}

#[test]
fn w19_replay_player_perspective_fow_pause_and_speed_hooks() -> TestResult {
    use rw_net::replay::{ReplayPlayer, ReplayRecorder, ReplaySpeed};
    use rw_sim::{MapData, SimWorld, default_cyberpunk_registry, unit_ids};
    use rw_types::{FogMode, MatchConfig, TeamId, Tick, Vec2Fx};
    use std::sync::Arc;

    let map = MapData::flat_industrial(64, 64);
    let registry = Arc::new(default_cyberpunk_registry());
    let mut cfg = MatchConfig::default_skirmish(777, "flat_replay_fow");
    cfg.set_fog_mode(FogMode::Los);
    let mut world = SimWorld::with_world(map.clone(), Arc::clone(&registry), 777, 2, cfg.clone());
    let mut recorder =
        ReplayRecorder::with_defaults(cfg, map.content_hash(), registry.content_hash);
    recorder.record_checkpoint(world.checksums());

    let spawn_cmds = vec![
        rw_net::replay::ReplayCommand::SandboxSpawnUnit {
            team: TeamId(0),
            unit_type: unit_ids::COMMAND_CENTER,
            pos: Vec2Fx::from_ints(8, 8),
            count: 1,
        },
        rw_net::replay::ReplayCommand::SandboxSpawnUnit {
            team: TeamId(1),
            unit_type: unit_ids::COMMAND_CENTER,
            pos: Vec2Fx::from_ints(56, 56),
            count: 1,
        },
    ];
    let sim_cmds: Vec<_> = spawn_cmds
        .iter()
        .map(rw_net::replay::ReplayCommand::to_sim_command)
        .collect();
    world.step(&sim_cmds);
    recorder.record_tick(Tick::ZERO, &spawn_cmds, Some(world.checksums()));
    for t in 1..20_u64 {
        world.step(&[]);
        recorder.record_tick(Tick(t), &[], None);
    }
    let replay = recorder.finish(world.checksums());

    let mut player = ReplayPlayer::with_world_assets(replay, Some(map), Some(registry))?;
    player.set_speed(ReplaySpeed::X4);
    player.set_paused(true);
    assert_eq!(
        player.step_at_speed().map_err(|d| format!("{d:?}"))?,
        0,
        "paused replay must not advance"
    );
    player.set_paused(false);
    assert_eq!(
        player
            .step_at_speed_with_hooks(None)
            .map_err(|d| format!("{d:?}"))?,
        4
    );
    assert_eq!(player.current_tick(), Tick(4));

    // Omniscient observer sees both teams' Command Centers.
    player.set_perspective(None);
    player.set_respect_fog(true);
    assert_eq!(player.perspective_snapshot().units.len(), 2);

    // Team 0 perspective under FoW sees ONLY Team 0's HQ (Team 1 HQ at (56,56) is fogged!).
    player.set_perspective(Some(TeamId(0)));
    let p0_snap = player.perspective_snapshot();
    assert_eq!(p0_snap.units.len(), 1);
    assert_eq!(p0_snap.units[0].team, TeamId(0));
    assert_eq!(p0_snap.teams.len(), 1);
    assert_eq!(p0_snap.teams[0].team, TeamId(0));
    Ok(())
}

#[test]
fn pass4_mcp_tick0_ai_override_save_reload_step_verify_replay_succeeds() -> TestResult {
    let mut server = McpServer::new();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let tmp_dir = std::env::temp_dir().join(format!(
        "rw_pass4_tick0_override_{}_{nanos}",
        std::process::id()
    ));
    std::fs::create_dir_all(&tmp_dir)?;
    let save1 = tmp_dir.join("save1.rws");
    let save2 = tmp_dir.join("save2.rws");

    let res = (|| -> TestResult {
        let created = call_tool(
            &mut server,
            "create_match",
            &json!({
                "seed": 40_401,
                "test_flat_map": true,
                "map_id": "pass4_tick0_override",
                "mods_dir": core_mods_dir(),
                "enable_ai_opponents": true,
                "ai_difficulty": "Medium",
                "human_teams": [0]
            }),
        )?;
        let m1 = created["match_id"].as_str().ok_or("m1")?.to_owned();

        // Save at tick 0 before any step.
        let _ = call_tool(
            &mut server,
            "save_match",
            &json!({ "match_id": m1, "path": save1.display().to_string(), "save_name": "t0_a" }),
        )?;

        // Load at tick 0 with an explicit AI difficulty override (records tick-0 income transition)
        // and immediately save again at tick 0 (capturing post-transition tick-0 checkpoint).
        let loaded1 = call_tool(
            &mut server,
            "load_match",
            &json!({
                "path": save1.display().to_string(),
                "mods_dir": core_mods_dir(),
                "enable_ai_opponents": true,
                "ai_difficulty": "Hard"
            }),
        )?;
        let m2 = loaded1["match_id"].as_str().ok_or("m2")?.to_owned();
        let _ = call_tool(
            &mut server,
            "save_match",
            &json!({ "match_id": m2, "path": save2.display().to_string(), "save_name": "t0_b" }),
        )?;

        // Load save2, step forward, and verify replay cleanly without false tick-0 desync!
        let loaded2 = call_tool(
            &mut server,
            "load_match",
            &json!({
                "path": save2.display().to_string(),
                "mods_dir": core_mods_dir(),
                "enable_ai_opponents": true
            }),
        )?;
        let m3 = loaded2["match_id"].as_str().ok_or("m3")?.to_owned();
        let _ = call_tool(
            &mut server,
            "step_ticks",
            &json!({ "match_id": m3, "ticks": 60 }),
        )?;
        let verify = call_tool(&mut server, "verify_replay", &json!({ "match_id": m3 }))?;
        assert_eq!(
            verify["passed"], true,
            "verify_replay after tick-0 override save/load + step must pass: {verify}"
        );
        Ok(())
    })();

    let _ = std::fs::remove_dir_all(&tmp_dir);
    res
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies future-tick nukes_disabled, ModularSpider AaTurret 500 reclaim refund, and scoped replay mod loading"
)]
fn pass5_nukes_disabled_future_modular_and_aa_turret_reclaim_refund_and_scoped_replay_mods()
-> TestResult {
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    let mut server = McpServer::new();

    // 1. Future-tick `nukes_disabled` enforcement for `modular_slot_action` (`install:anti_nuke`)
    //    and non-stamped `ReplayCommand::{QueueNukeMissile, QueueAntiNuke, ModularSlotAction}`.
    let no_nuke = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 50501,
            "map_id": "dual_ridge",
            "nukes_enabled": false,
            "starting_credits": 50_000,
            "spawn_starting_units": true
        }),
    )?;
    let no_nuke_id = no_nuke["match_id"].as_str().ok_or("no_nuke_id")?.to_owned();
    let future_res = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": no_nuke_id,
            "commands": [
                {
                    "type": "modular_slot_action",
                    "tick": 100,
                    "player": 0,
                    "spider": { "index": 0, "generation": 0 },
                    "slot_index": 0,
                    "action": "install:anti_nuke"
                },
                {
                    "QueueNukeMissile": {
                        "team": 0,
                        "silo": { "index": 0, "generation": 0 },
                        "count": 1
                    }
                },
                {
                    "QueueAntiNuke": {
                        "team": 0,
                        "launcher": { "index": 0, "generation": 0 },
                        "count": 1
                    }
                },
                {
                    "ModularSlotAction": {
                        "team": 0,
                        "spider": { "index": 0, "generation": 0 },
                        "slot_index": 0,
                        "action": { "Install": "AntiNuke" }
                    }
                }
            ]
        }),
    )?;
    assert_eq!(future_res["accepted_count"], 0);
    assert_eq!(future_res["rejected_count"], 4);
    for rej in future_res["rejected"].as_array().ok_or("rejected array")? {
        assert_eq!(
            rej["code"], "nukes_disabled",
            "all nuke/anti-nuke commands must fail with nukes_disabled: {rej}"
        );
    }

    // Reclaiming a completed AA turret pays 500 when the timed work finishes.
    let spider_match = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 50502,
            "map_id": "dual_ridge",
            "game_mode": "sandbox",
            "starting_credits": 2_000,
            "spawn_starting_units": false
        }),
    )?;
    let sm_id = spider_match["match_id"].as_str().ok_or("sm_id")?.to_owned();
    let _ = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": sm_id,
            "commands": [{
                "type": "sandbox_spawn_unit",
                "team": 0,
                "owner": 0,
                "unit_type": "modular_spider",
                "x": 20.0,
                "y": 20.0,
                "count": 1
            }]
        }),
    )?;
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": sm_id, "ticks": 1 }),
    )?;
    let sm_st = call_tool(&mut server, "inspect_state", &json!({ "match_id": sm_id }))?;
    let spider_id = sm_st["units"][0]["id"].clone();
    // Install `aa_turret` (costs 2,000 -> leaves 0 credits).
    let install_aa = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": sm_id,
            "commands": [{
                "type": "modular_slot_action",
                "player": 0,
                "spider": spider_id,
                "slot_index": 0,
                "action": "install:aa_turret"
            }]
        }),
    )?;
    assert_eq!(install_aa["accepted_count"], 1, "{install_aa}");
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": sm_id, "ticks": 1 }),
    )?;

    let finish = call_tool(
        &mut server,
        "issue_commands",
        &json!({"match_id":sm_id,"commands":[
            {"type":"sandbox_finish_queue_at","x":20,"y":20,"radius":3}
        ]}),
    )?;
    assert_eq!(finish["accepted_count"], 1);
    call_tool(
        &mut server,
        "step_ticks",
        &json!({"match_id":sm_id,"ticks":1}),
    )?;

    // The refund cannot fund another installation in this batch.
    let batch = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": sm_id,
            "commands": [
                {
                    "type": "modular_slot_action",
                    "player": 0,
                    "spider": spider_id,
                    "slot_index": 0,
                    "action": "reclaim"
                },
                {
                    "type": "modular_slot_action",
                    "player": 0,
                    "spider": spider_id,
                    "slot_index": 1,
                    "action": "install:small_gun"
                }
            ]
        }),
    )?;
    assert_eq!(batch["accepted_count"], 1, "reclaim must pass: {batch}");
    assert_eq!(
        batch["rejected_count"], 1,
        "$700 small_gun must fail after $500 AA reclaim at $0 balance: {batch}"
    );
    assert_eq!(batch["rejected"][0]["code"], "insufficient_credits");
    assert!(
        batch["rejected"][0]["reason"]
            .as_str()
            .is_some_and(|r| r.contains("only has 0"))
    );
    call_tool(
        &mut server,
        "step_ticks",
        &json!({"match_id":sm_id,"ticks":1}),
    )?;
    let pending = call_tool(&mut server, "inspect_state", &json!({"match_id":sm_id}))?;
    assert_eq!(pending["players"][0]["credits"], 0);
    // Finish before the next income pulse so we can check the exact amount.
    let finish_reclaim = call_tool(
        &mut server,
        "issue_commands",
        &json!({"match_id":sm_id,"commands":[
            {"type":"sandbox_finish_queue_at","x":20,"y":20,"radius":3}
        ]}),
    )?;
    assert_eq!(finish_reclaim["accepted_count"], 1);
    call_tool(
        &mut server,
        "step_ticks",
        &json!({"match_id":sm_id,"ticks":1}),
    )?;
    let paid = call_tool(&mut server, "inspect_state", &json!({"match_id":sm_id}))?;
    assert_eq!(paid["players"][0]["credits"], 500);
    let retry = call_tool(
        &mut server,
        "issue_commands",
        &json!({"match_id":sm_id,"commands":[
            {"type":"modular_slot_action","player":0,"spider":spider_id,"slot_index":1,"action":"install:small_gun"}
        ]}),
    )?;
    assert_eq!(retry["rejected_count"], 1);
    assert_eq!(retry["rejected"][0]["code"], "insufficient_credits");
    assert!(
        retry["rejected"][0]["reason"]
            .as_str()
            .is_some_and(|r| r.contains("only has 500")),
        "expected exact 500 credit balance after AaTurret reclaim: {batch}"
    );

    // 3. Loading a `core`-only `.rws` save when an unrelated community mod exists in `mods_dir`
    //    must scope `ModLoadOptions` to `header.mod_hashes` and succeed cleanly!
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let tmp_dir = std::env::temp_dir().join(format!(
        "rw_pass5_scoped_mods_{}_{}",
        std::process::id(),
        nanos
    ));
    let res: TestResult = (|| {
        std::fs::create_dir_all(&tmp_dir)?;
        let mods_dir = tmp_dir.join("mods");
        std::fs::create_dir_all(&mods_dir)?;
        let repo_core = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../mods/core");
        copy_dir_all(&repo_core, &mods_dir.join("core"))?;
        let save_path = tmp_dir.join("core_only.rws");

        let m = call_tool(
            &mut server,
            "create_match",
            &json!({
                "seed": 50503,
                "map_id": "dual_ridge",
                "mods_dir": mods_dir.display().to_string(),
                "spawn_starting_units": true
            }),
        )?;
        let mid = m["match_id"].as_str().ok_or("mid")?.to_owned();
        let _ = call_tool(
            &mut server,
            "step_ticks",
            &json!({ "match_id": mid, "ticks": 10 }),
        )?;
        let _ = call_tool(
            &mut server,
            "save_match",
            &json!({
                "match_id": mid,
                "path": save_path.display().to_string()
            }),
        )?;

        // Install an unrelated community mod into `mods_dir` AFTER the save was recorded.
        let extra_mod = mods_dir.join("extra_community_mod");
        std::fs::create_dir_all(&extra_mod)?;
        std::fs::write(
            extra_mod.join("mod.toml"),
            "id = \"extra_community_mod\"\nname = \"Extra Mod\"\nversion = \"0.1.0\"\n",
        )?;

        let loaded = call_tool(
            &mut server,
            "load_match",
            &json!({
                "path": save_path.display().to_string(),
                "mods_dir": mods_dir.display().to_string()
            }),
        )?;
        assert_eq!(
            loaded["status"], "resumed",
            "core-only save must load cleanly with extra mod present: {loaded}"
        );
        Ok(())
    })();

    let _ = std::fs::remove_dir_all(&tmp_dir);
    res
}

fn copy_dir_all(src: &std::path::Path, dst: &std::path::Path) -> std::io::Result<()> {
    std::fs::create_dir_all(dst)?;
    for entry in std::fs::read_dir(src)? {
        let entry = entry?;
        let ty = entry.file_type()?;
        if ty.is_dir() {
            copy_dir_all(&entry.path(), &dst.join(entry.file_name()))?;
        } else {
            std::fs::copy(entry.path(), dst.join(entry.file_name()))?;
        }
    }
    Ok(())
}

#[test]
fn pass5_central_lake_ai_vs_ai_medium_resolves_without_center_island_stall() -> TestResult {
    let mut server = McpServer::new();
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 4242,
            "map_id": "central_lake",
            "team_count": 2,
            "human_teams": [],
            "enable_ai_opponents": true,
            "ai_difficulty": "Medium",
            "spawn_starting_units": true
        }),
    )?;
    let match_id = created["match_id"].as_str().ok_or("match_id")?.to_owned();

    let mut resolved = false;
    let mut final_tick = 0_u64;
    for _ in 0..10 {
        let step = call_tool(
            &mut server,
            "step_ticks",
            &json!({
                "match_id": match_id,
                "ticks": 24_000,
                "stop_on_winner": true
            }),
        )?;
        final_tick = step["tick"].as_u64().unwrap_or(0);
        if !step["winner_team"].is_null() || step["is_draw"] == true {
            resolved = true;
            break;
        }
    }
    assert!(
        resolved,
        "Medium-vs-Medium AI skirmish on central_lake (seed 4242) must resolve within 66 min without stalling on center lake island (stopped at tick {final_tick})"
    );
    Ok(())
}
