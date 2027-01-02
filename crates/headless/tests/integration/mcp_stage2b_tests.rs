//! Comprehensive Stage 2B integration tests for `rw-headless`:
//! - Explicit per-shorthand `issue_commands` JSON schema (`oneOf`) + all 58 shorthands
//!   (including all 6 previously missing `Sandbox*` commands and Stage 2A commands) + per-command
//!   `accepted`/`rejected` diagnostics
//! - Fog-safe structured `events` deltas in `step_ticks` (strict zero-leak verification for
//!   fogged enemy spawns, pings, and nuke launches)
//! - Full combat/economy/movement/weapon/game-mode stats in `inspect_catalog`
//! - `suggest_build_tile` candidate validation & playable tile recommendations
//! - Enhanced `create_match` (`alliances`, `team_groups`, per-slot `ai_difficulties`, `game_mode`,
//!   `unit_cap_per_team`, `win_condition`, `export_replay_path`)
//! - `.rws` `save_match` & `load_match` bit-identical resume & replay verification
//! - `render_frame` fog-respecting CPU PNG rendering + MCP `image` content block
//! - `verify_replay(match_id)` strict preservation of original `LoadedModPack` after disk tamper
//! - MCP `resources/list` & `resources/read` (`rw://catalog`, `rw://controls`, `rw://modding-api`,
//!   `rw://typedefs.d.luau`)
//! - CLI `rw-headless mod-init` & `rw-headless mod-check` end-to-end validation

use std::collections::BTreeSet;
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use rw_headless::{
    MCP_PROTOCOL_VERSION, MCP_RESOURCE_URIS, MCP_TOOL_NAMES, McpServer, SHORTHAND_COMMAND_TYPES,
    run_mod_init,
};
use serde_json::{Value, json};

type TestResult<T = ()> = Result<T, Box<dyn Error>>;

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .map_or_else(|| PathBuf::from("."), Path::to_path_buf)
}

fn unique_temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    std::env::temp_dir().join(format!("rw_stage2b_{tag}_{}_{nanos}", std::process::id()))
}

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> TestResult<Self> {
        let dir = unique_temp_dir(tag);
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir)?;
        Ok(Self(dir))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn call_rpc(server: &mut McpServer, method: &str, params: &Value) -> TestResult<Value> {
    let req = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": method,
        "params": params
    });
    let mut input = serde_json::to_string(&req)?;
    input.push('\n');
    let mut out = Vec::new();
    server.serve_stdio(std::io::Cursor::new(input.as_bytes()), &mut out)?;
    let resp_str = String::from_utf8(out)?;
    let line = resp_str.trim();
    assert!(!line.is_empty(), "expected JSON-RPC response for {method}");
    Ok(serde_json::from_str(line)?)
}

fn call_tool_raw(server: &mut McpServer, name: &str, arguments: &Value) -> TestResult<Value> {
    let resp = call_rpc(
        server,
        "tools/call",
        &json!({
            "name": name,
            "arguments": arguments
        }),
    )?;
    if let Some(err) = resp.get("error") {
        return Err(format!("tool '{name}' returned RPC error: {err}").into());
    }
    Ok(resp["result"].clone())
}

fn call_tool(server: &mut McpServer, name: &str, arguments: &Value) -> TestResult<Value> {
    let result = call_tool_raw(server, name, arguments)?;
    assert_eq!(
        result["isError"], false,
        "tool '{name}' returned isError=true: {result}"
    );
    Ok(result["structuredContent"].clone())
}

fn code_matches(actual: &str, expected: &str) -> bool {
    actual == expected || actual.strip_prefix("core:") == Some(expected)
}

fn find_unit_id(state: &Value, team: u64, code_name: &str) -> TestResult<Value> {
    let units = state["units"].as_array().ok_or("missing units array")?;
    for u in units {
        if u["team"].as_u64() == Some(team)
            && u["code_name"]
                .as_str()
                .is_some_and(|c| code_matches(c, code_name))
        {
            return Ok(u["id"].clone());
        }
    }
    Err(format!("unit '{code_name}' for team {team} not found").into())
}

fn copy_dir_all(src: &Path, dst: &Path) -> TestResult {
    fs::create_dir_all(dst)?;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let src_path = entry.path();
        let dst_path = dst.join(entry.file_name());
        if src_path.is_dir() {
            copy_dir_all(&src_path, &dst_path)?;
        } else {
            fs::copy(&src_path, &dst_path)?;
        }
    }
    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end verification of all 58 shorthand schemas, Stage 2A + Sandbox commands, and all rejection diagnostics"
)]
fn stage2b_issue_commands_schema_all_shorthands_and_rejection_diagnostics() -> TestResult {
    let mut server = McpServer::new();

    // 1. Verify tools/list advertises all 14 tools & explicit oneOf schema for all 58 shorthands.
    let list_resp = call_rpc(&mut server, "tools/list", &json!({}))?;
    let tools = list_resp["result"]["tools"]
        .as_array()
        .ok_or("missing tools array")?;
    assert_eq!(tools.len(), 14);
    assert_eq!(tools.len(), MCP_TOOL_NAMES.len());

    let issue_tool = tools
        .iter()
        .find(|t| t["name"] == "issue_commands")
        .ok_or("missing issue_commands tool")?;
    let one_of = issue_tool["inputSchema"]["properties"]["commands"]["items"]["oneOf"]
        .as_array()
        .ok_or("issue_commands commands.items.oneOf missing")?;

    let mut advertised_types = BTreeSet::new();
    for variant in one_of {
        if let Some(t) = variant["properties"]["type"]["const"].as_str() {
            advertised_types.insert(t.to_owned());
        }
    }
    assert_eq!(SHORTHAND_COMMAND_TYPES.len(), 62);
    for expected in SHORTHAND_COMMAND_TYPES {
        assert!(
            advertised_types.contains(expected),
            "issue_commands oneOf schema missing shorthand '{expected}'"
        );
    }

    // 2. Create match with starting units, execute newly added Stage 2A & Sandbox shorthands,
    //    and verify per-command accepted/rejected diagnostics.
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 4242,
            "test_flat_map": true, "map_id": "neon_ridge_1v1",
            "starting_credits": 200,
            "nukes_enabled": false,
            "spawn_starting_units": true
        }),
    )?;
    let match_id = created["match_id"]
        .as_str()
        .ok_or("missing match_id")?
        .to_owned();
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 2 }),
    )?;

    let state = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id }),
    )?;
    let cc_id = find_unit_id(&state, 0, "command_center")?;
    let builder_id = find_unit_id(&state, 0, "builder")?;
    let enemy_cc_id = find_unit_id(&state, 1, "command_center")?;

    // Test explicit per-command rejection diagnostics without failing the whole call.
    let rej_resp = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                {
                    "type": "move",
                    "units": [{ "index": 99999, "generation": 1 }],
                    "x": 10.0,
                    "y": 10.0
                },
                {
                    "type": "queue_unit",
                    "factory": cc_id,
                    "unit_type": "heavy_tank"
                },
                {
                    "type": "build_structure",
                    "builder": builder_id,
                    "structure": "extractor_t1",
                    "tile_x": 0,
                    "tile_y": 0
                },
                {
                    "type": "move",
                    "player": 0,
                    "units": [enemy_cc_id],
                    "x": 15.0,
                    "y": 15.0
                },
                {
                    "type": "queue_nuke",
                    "silo": cc_id
                },
                {
                    "type": "team_ping",
                    "player": 0,
                    "x": 20.0,
                    "y": 20.0,
                    "kind": "attack"
                }
            ]
        }),
    )?;
    assert_eq!(rej_resp["accepted_count"], 1);
    assert_eq!(rej_resp["rejected_count"], 5);
    let rejected = rej_resp["rejected"].as_array().ok_or("rejected missing")?;
    let codes: Vec<&str> = rejected.iter().filter_map(|r| r["code"].as_str()).collect();
    assert!(codes.contains(&"unknown_unit_id"), "got codes: {codes:?}");
    assert!(
        codes.contains(&"factory_cannot_produce"),
        "got codes: {codes:?}"
    );
    assert!(
        codes.contains(&"requires_resource_node") || codes.contains(&"invalid_terrain"),
        "got codes: {codes:?}"
    );
    assert!(codes.contains(&"wrong_team"), "got codes: {codes:?}");
    assert!(codes.contains(&"nukes_disabled"), "got codes: {codes:?}");

    // 3. Test insufficient_credits specifically with a valid producible unit (`builder` costs 500 > 200).
    let credits_rej = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                {
                    "type": "queue_unit",
                    "factory": cc_id,
                    "unit_type": "builder"
                }
            ]
        }),
    )?;
    assert_eq!(credits_rej["rejected_count"], 1);
    assert_eq!(credits_rej["rejected"][0]["code"], "insufficient_credits");

    // 4. Test all newly added Sandbox* & Stage 2A shorthands end-to-end and verify replay.
    let sandbox_batch = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "sandbox_grant_credits", "team": 0, "delta": 50000 },
                { "type": "sandbox_reveal_fog", "team": 0, "enabled": true },
                { "type": "sandbox_spawn_unit", "unit_type": "anti_nuke_defense", "team": 0, "x": 18.0, "y": 18.0 },
                { "type": "sandbox_spawn_unit", "unit_type": "dropship", "team": 0, "x": 20.0, "y": 20.0 },
                { "type": "sandbox_spawn_unit", "unit_type": "heavy_tank", "team": 0, "x": 22.0, "y": 20.0 },
                { "type": "sandbox_spawn_unit", "unit_type": "tank", "team": 0, "x": 24.0, "y": 20.0 }
            ]
        }),
    )?;
    assert_eq!(sandbox_batch["accepted_count"], 6);
    assert_eq!(sandbox_batch["rejected_count"], 0);
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 5 }),
    )?;

    let state2 = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id }),
    )?;
    let anti_nuke_id = find_unit_id(&state2, 0, "anti_nuke_defense")?;
    let dropship_id = find_unit_id(&state2, 0, "dropship")?;
    let tank_id = find_unit_id(&state2, 0, "heavy_tank")?;
    let scout_id = find_unit_id(&state2, 0, "tank")?;

    // Complete construction, stockpile ordnance, set health, set rally mode/target, set formation,
    // guard_queued, load/unload transport queued, queue_anti_nuke, set_team, destroy_unit.
    let stage2a_batch = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "sandbox_complete_construction", "unit": anti_nuke_id },
                { "type": "sandbox_stockpile_ordnance", "unit": anti_nuke_id, "count": 2 },
                { "type": "sandbox_set_health", "unit": tank_id, "hp": 100, "shield": 10 },
                { "type": "set_rally_mode", "factory": cc_id, "x": 22.0, "y": 22.0, "mode": "attack_move" },
                { "type": "set_rally_target", "factory": cc_id, "target": tank_id },
                { "type": "set_formation", "units": [tank_id], "formation": "SpreadAntiSplash" },
                { "type": "guard_queued", "units": [tank_id], "target": cc_id },
                { "type": "load_transport_queued", "transport": dropship_id, "passengers": [tank_id] },
                { "type": "unload_transport_queued", "transport": dropship_id, "x": 21.0, "y": 21.0 },
                { "type": "sandbox_set_team", "unit": scout_id, "new_team": 1 },
                { "type": "sandbox_destroy_unit", "unit": scout_id }
            ]
        }),
    )?;
    assert_eq!(stage2a_batch["accepted_count"], 11, "{stage2a_batch}");
    assert_eq!(stage2a_batch["rejected_count"], 0, "{stage2a_batch}");
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 5 }),
    )?;

    // In a `nukes_enabled: false` match, `queue_anti_nuke` must reject with `nukes_disabled`
    // while `sell_structure` succeeds on the completed anti-nuke launcher.
    let anti_nuke_ops = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "queue_anti_nuke", "launcher": anti_nuke_id },
                { "type": "sell_structure", "structure": anti_nuke_id }
            ]
        }),
    )?;
    assert_eq!(anti_nuke_ops["accepted_count"], 1, "{anti_nuke_ops}");
    assert_eq!(anti_nuke_ops["rejected_count"], 1, "{anti_nuke_ops}");
    assert_eq!(
        anti_nuke_ops["rejected"][0]["code"], "nukes_disabled",
        "{anti_nuke_ops}"
    );

    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 5 }),
    )?;
    let verify = call_tool(
        &mut server,
        "verify_replay",
        &json!({ "match_id": match_id }),
    )?;
    assert_eq!(verify["passed"], true);

    // 5. Verify `unit_cap_reached` and `submerged_only` rejections explicitly.
    let cap_match = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 9001,
            "test_flat_map": true, "map_id": "neon_ridge_1v1",
            "unit_cap_per_team": 1,
            "starting_credits": 20000,
            "spawn_starting_units": true
        }),
    )?;
    let cap_id = cap_match["match_id"]
        .as_str()
        .ok_or("missing match_id")?
        .to_owned();
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": cap_id, "ticks": 2 }),
    )?;
    let cap_state = call_tool(&mut server, "inspect_state", &json!({ "match_id": cap_id }))?;
    let cap_cc = find_unit_id(&cap_state, 0, "command_center")?;
    let cap_rej = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": cap_id,
            "commands": [
                { "type": "queue_unit", "factory": cap_cc, "unit_type": "builder" }
            ]
        }),
    )?;
    assert_eq!(cap_rej["rejected_count"], 1);
    assert_eq!(cap_rej["rejected"][0]["code"], "unit_cap_reached");

    // Test `submerged_only` rejection on `heavy_sub` trying to surface (`submerged: false`).
    let sub_match = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 9002,
            "test_flat_map": true, "map_id": "archipelago_1v1",
            "spawn_starting_units": false
        }),
    )?;
    let sub_id = sub_match["match_id"]
        .as_str()
        .ok_or("missing match_id")?
        .to_owned();
    let _ = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": sub_id,
            "commands": [
                { "type": "sandbox_spawn_unit", "unit_type": "heavy_sub", "team": 0, "x": 32.0, "y": 32.0 }
            ]
        }),
    )?;
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": sub_id, "ticks": 2 }),
    )?;
    let sub_state = call_tool(&mut server, "inspect_state", &json!({ "match_id": sub_id }))?;
    let heavy_sub_id = find_unit_id(&sub_state, 0, "heavy_sub")?;
    let sub_rej = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": sub_id,
            "commands": [
                { "type": "set_submerged", "units": [heavy_sub_id], "submerged": false }
            ]
        }),
    )?;
    assert_eq!(sub_rej["rejected_count"], 1);
    assert_eq!(sub_rej["rejected"][0]["code"], "submerged_only");

    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies fog-safe step_ticks event deltas including zero-leak enemy spawns, pings, and nuke launch warnings"
)]
fn stage2b_step_ticks_fog_safe_event_deltas_never_leak_hidden_enemies() -> TestResult {
    let mut server = McpServer::new();
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 7711,
            "test_flat_map": true, "map_id": "neon_ridge_1v1",
            "fog_of_war": true,
            "nukes_enabled": true,
            "starting_credits": 50000,
            "spawn_starting_units": true
        }),
    )?;
    let match_id = created["match_id"]
        .as_str()
        .ok_or("missing match_id")?
        .to_owned();

    // Inspect map spawns to locate Team 0 and Team 1 bases (already live & visible immediately!).
    let map_info = call_tool(&mut server, "inspect_map", &json!({ "match_id": match_id }))?;
    let t0_x = map_info["spawns"][0]["x"].as_f64().ok_or("t0 x")?;
    let t0_y = map_info["spawns"][0]["y"].as_f64().ok_or("t0 y")?;
    let t1_x = map_info["spawns"][1]["x"].as_f64().ok_or("t1 x")?;
    let t1_y = map_info["spawns"][1]["y"].as_f64().ok_or("t1 y")?;

    // Spawn a visible Team 0 unit AND a hidden Team 1 unit, then advance 2 ticks under Team 0's
    // fogged perspective: Team 0 sees own spawn & idle builders/factories, NEVER Team 1 in fog!
    let _ = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "sandbox_spawn_unit", "unit_type": "tank", "team": 0, "x": t0_x + 2.0, "y": t0_y },
                { "type": "sandbox_spawn_unit", "unit_type": "tank", "team": 1, "x": t1_x - 2.0, "y": t1_y }
            ]
        }),
    )?;
    let step0 = call_tool(
        &mut server,
        "step_ticks",
        &json!({
            "match_id": match_id,
            "ticks": 2,
            "perspective_team": 0,
            "respect_fog": true
        }),
    )?;
    let ev0 = &step0["events"];
    assert_eq!(ev0["perspective_team"], 0);
    assert_eq!(ev0["respect_fog"], true);
    let spawned0 = ev0["units_spawned"]
        .as_array()
        .ok_or("missing units_spawned")?;
    assert_eq!(spawned0.len(), 1, "team 0 must see only its own spawn");
    assert!(
        spawned0.iter().all(|s| s["team"].as_u64() == Some(0)),
        "fogged perspective_team=0 leaked enemy spawns: {spawned0:?}"
    );
    let idle_builders0 = ev0["idle_builders"]
        .as_array()
        .ok_or("missing idle_builders")?;
    let idle_factories0 = ev0["idle_factories"]
        .as_array()
        .ok_or("missing idle_factories")?;
    assert!(
        !idle_builders0.is_empty(),
        "team 0 starting builder should be idle"
    );
    assert!(
        !idle_factories0.is_empty(),
        "team 0 starting CC should be idle"
    );
    assert!(idle_builders0.iter().all(|u| u["team"].as_u64() == Some(0)));
    assert!(
        idle_factories0
            .iter()
            .all(|u| u["team"].as_u64() == Some(0))
    );

    // Spawn a hidden Team 1 tank and Team 1 nuke silo in Team 1's fogged base, plus both teams ping.
    let _ = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "sandbox_spawn_unit", "unit_type": "heavy_tank", "team": 1, "x": t1_x, "y": t1_y },
                { "type": "sandbox_spawn_unit", "unit_type": "nuke_launcher", "team": 1, "x": t1_x + 2.0, "y": t1_y },
                { "type": "team_ping", "player": 0, "x": t0_x, "y": t0_y, "kind": "defend" },
                { "type": "team_ping", "player": 1, "x": t1_x, "y": t1_y, "kind": "alert" }
            ]
        }),
    )?;
    let step1 = call_tool(
        &mut server,
        "step_ticks",
        &json!({
            "match_id": match_id,
            "ticks": 2,
            "perspective_team": 0,
            "respect_fog": true
        }),
    )?;
    let ev1 = &step1["events"];
    // Hidden Team 1 spawns MUST NOT appear in Team 0's fogged delta!
    assert_eq!(
        ev1["units_spawned"].as_array().map(Vec::len),
        Some(0),
        "fogged enemy spawns leaked: {}",
        ev1["units_spawned"]
    );
    // Only Team 0's ping should be visible; Team 1's ping MUST NOT leak!
    let pings1 = ev1["pings"].as_array().ok_or("missing pings")?;
    assert_eq!(pings1.len(), 1);
    assert_eq!(pings1[0]["team"], 0);

    // Find Team 1's fogged nuke silo (via omniscient inspect for test setup), load 1 nuke, and launch at Team 0's base.
    let omni_state = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id }),
    )?;
    let enemy_silo = find_unit_id(&omni_state, 1, "nuke_launcher")?;
    let _ = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "sandbox_stockpile_ordnance", "unit": enemy_silo, "count": 1 }
            ]
        }),
    )?;
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 1 }),
    )?;
    let launch_res = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "launch_nuke", "player": 1, "silo": enemy_silo, "x": t0_x, "y": t0_y }
            ]
        }),
    )?;
    assert_eq!(launch_res["accepted_count"], 1, "{launch_res}");

    let step_launch = call_tool(
        &mut server,
        "step_ticks",
        &json!({
            "match_id": match_id,
            "ticks": 215,
            "perspective_team": 0,
            "respect_fog": true
        }),
    )?;
    let launches = step_launch["events"]["nukes_launched"]
        .as_array()
        .ok_or("missing nukes_launched")?;
    assert_eq!(launches.len(), 1, "strategic nuke launch warning must fire");
    assert_eq!(
        launches[0]["launch_origin_visible"], false,
        "fogged enemy silo origin must NOT be marked visible"
    );
    assert!(
        launches[0]["origin_x"].is_null() && launches[0]["origin_y"].is_null(),
        "fogged enemy silo coordinates MUST be redacted to null: {}",
        launches[0]
    );
    assert!(
        launches[0]["target_x"].is_number() && launches[0]["target_y"].is_number(),
        "nuke target inside Team 0's own visible base should be visible"
    );

    // Step until nuke impacts Team 0's base -> verify nuke_detonations, under_attack_positions, and units_destroyed.
    let step_impact = call_tool(
        &mut server,
        "step_ticks",
        &json!({
            "match_id": match_id,
            "ticks": 1800,
            "perspective_team": 0,
            "respect_fog": true,
            "stop_on_winner": false
        }),
    )?;
    let ev_imp = &step_impact["events"];
    let dets = ev_imp["nuke_detonations"]
        .as_array()
        .ok_or("missing nuke_detonations")?;
    assert!(!dets.is_empty(), "nuke detonation event must be recorded");
    assert!(
        !ev_imp["under_attack_positions"]
            .as_array()
            .ok_or("missing under_attack_positions")?
            .is_empty()
            || !ev_imp["units_destroyed"]
                .as_array()
                .ok_or("missing units_destroyed")?
                .is_empty(),
        "nuke impact at Team 0 base must report damage or unit deaths"
    );
    assert!(ev_imp.get("structures_completed").is_some());
    assert!(ev_imp.get("notifications").is_some());
    assert!(ev_imp.get("winner_team").is_some());
    assert!(ev_imp.get("is_draw").is_some());

    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies full combat/economy/movement/weapon/game-mode catalog fields and include_* toggles"
)]
fn stage2b_inspect_catalog_exposes_full_unit_weapon_and_game_mode_stats() -> TestResult {
    let mut server = McpServer::new();
    let cat = call_tool(
        &mut server,
        "inspect_catalog",
        &json!({
            "include_maps": true,
            "include_units": true,
            "include_weapons": true,
            "include_abilities": true,
            "include_game_modes": true
        }),
    )?;
    assert_eq!(cat["map_count"], 70);
    assert_eq!(cat["unit_count"], 121);
    assert_eq!(cat["weapon_count"], 104);
    assert_eq!(cat["ability_count"], 32);
    assert_eq!(cat["game_mode_count"], 8);

    let units = cat["units"].as_array().ok_or("units missing")?;
    let find_unit = |name: &str| -> Result<&Value, Box<dyn Error>> {
        units
            .iter()
            .find(|u| {
                u["code_name"]
                    .as_str()
                    .is_some_and(|c| code_matches(c, name))
            })
            .ok_or_else(|| format!("unit '{name}' not found").into())
    };

    // Check comprehensive combat/movement/weapon fields on representative units.
    assert_eq!(
        units.iter().filter(|u| u["show_in_editor"] == true).count(),
        108
    );
    assert_eq!(find_unit("bug_extractor_t2")?["show_in_editor"], false);
    assert_eq!(find_unit("bug_ranged_t2")?["tech_level"], 1);
    assert_eq!(find_unit("extractor_reinforced")?["declared_price"], 10_100);
    let heavy_tank = find_unit("heavy_tank")?;
    for key in [
        "cumulative_cost",
        "upgrade_cost",
        "move_speed",
        "water_move_speed",
        "sight_range",
        "radar_range",
        "is_stealth",
        "detects_stealth_range",
        "can_submerge",
        "submerged_only",
        "over_cliff",
        "tech_tier",
        "transport_capacity",
        "transport_slot_cost",
        "laser_defense",
        "nuke_spec",
        "anti_nuke_spec",
        "max_energy",
        "production_speed_mult_pct",
        "embark_on_produce",
        "can_build",
        "can_produce",
        "upgrade_to",
        "abilities",
        "weapons",
    ] {
        assert!(
            heavy_tank.get(key).is_some(),
            "heavy_tank catalog entry missing '{key}'"
        );
    }
    let ht_weapons = heavy_tank["weapons"].as_array().ok_or("weapons missing")?;
    assert!(
        !ht_weapons.is_empty(),
        "heavy_tank must expose at least one attached weapon"
    );
    for wkey in [
        "dps",
        "damage",
        "reload_sec",
        "range_tiles",
        "splash_radius",
        "target_domains",
        "anti_air",
        "anti_sub",
        "deflection_cost",
        "flame_cone",
    ] {
        assert!(
            ht_weapons[0].get(wkey).is_some(),
            "attached weapon missing '{wkey}'"
        );
    }

    let heavy_sub = find_unit("heavy_sub")?;
    assert_eq!(heavy_sub["can_submerge"], true);
    assert_eq!(heavy_sub["submerged_only"], true);

    let nuke_silo = find_unit("nuke_launcher")?;
    assert!(nuke_silo["nuke_spec"].is_object());
    let anti_nuke = find_unit("anti_nuke_defense")?;
    assert!(anti_nuke["anti_nuke_spec"].is_object());

    let dropship = find_unit("dropship")?;
    assert!(dropship["transport_capacity"].as_u64().unwrap_or(0) > 0);

    let extractor = find_unit("extractor_t1")?;
    let ext_upgrades = extractor["upgrade_to"]
        .as_array()
        .ok_or("extractor_t1 upgrade_to array missing")?;
    assert!(
        ext_upgrades
            .iter()
            .any(|u| { u.as_str().is_some_and(|s| code_matches(s, "extractor_t2")) }),
        "expected extractor_t2 in upgrade_to: {ext_upgrades:?}"
    );

    // Check game_modes & weapons standalone arrays.
    let game_modes = cat["game_modes"].as_array().ok_or("game_modes missing")?;
    assert_eq!(game_modes.len(), 8);
    assert!(
        game_modes
            .iter()
            .any(|g| g["code_name"] == "core:survival" && g["starting_credits"] == 2_100)
    );
    assert!(
        game_modes
            .iter()
            .any(|g| g["code_name"] == "core:experimental_wars"
                && g["experimental_wars"] == true
                && g["starting_credits"] == 20_000)
    );
    assert!(game_modes.iter().any(|g| {
        g["code_name"]
            .as_str()
            .is_some_and(|s| s.ends_with("standard_skirmish"))
    }));

    // Verify omitting weapons & game_modes returns null for those fields.
    let partial = call_tool(
        &mut server,
        "inspect_catalog",
        &json!({
            "include_maps": false,
            "include_units": true,
            "include_weapons": false,
            "include_abilities": false,
            "include_game_modes": false
        }),
    )?;
    assert!(partial["weapons"].is_null());
    assert!(partial["game_modes"].is_null());
    assert!(partial["units"].is_array());

    // All five false must return -32602.
    let bad = call_rpc(
        &mut server,
        "tools/call",
        &json!({
            "name": "inspect_catalog",
            "arguments": {
                "include_maps": false,
                "include_units": false,
                "include_weapons": false,
                "include_abilities": false,
                "include_game_modes": false
            }
        }),
    )?;
    assert_eq!(bad["error"]["code"], -32602);

    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies candidate validation, fog rejection, resource node & factory suggestions, and live build execution"
)]
fn stage2b_suggest_build_tile_validates_candidates_and_guides_valid_builds() -> TestResult {
    let mut server = McpServer::new();
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 31337,
            "test_flat_map": true, "map_id": "neon_ridge_1v1",
            "fog_of_war": true,
            "starting_credits": 10000,
            "spawn_starting_units": true
        }),
    )?;
    let match_id = created["match_id"]
        .as_str()
        .ok_or("missing match_id")?
        .to_owned();
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 2 }),
    )?;

    let state = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id }),
    )?;
    let builder_id = find_unit_id(&state, 0, "builder")?;
    let map_info = call_tool(&mut server, "inspect_map", &json!({ "match_id": match_id }))?;
    let spawn0_x = map_info["spawns"][0]["tile_x"]
        .as_i64()
        .ok_or("spawn0 tile_x")?;
    let spawn0_y = map_info["spawns"][0]["tile_y"]
        .as_i64()
        .ok_or("spawn0 tile_y")?;
    let enemy_spawn_x = map_info["spawns"][1]["tile_x"]
        .as_i64()
        .ok_or("spawn1 tile_x")?;
    let enemy_spawn_y = map_info["spawns"][1]["tile_y"]
        .as_i64()
        .ok_or("spawn1 tile_y")?;

    // 1. Validate extractor_t1 on CC tile (invalid) + get valid resource node suggestions.
    let ext_sug = call_tool(
        &mut server,
        "suggest_build_tile",
        &json!({
            "match_id": match_id,
            "team": 0,
            "structure": "extractor_t1",
            "builder": builder_id,
            "tile_x": spawn0_x,
            "tile_y": spawn0_y,
            "max_suggestions": 4
        }),
    )?;
    assert_eq!(ext_sug["requires_resource_node"], true);
    assert_eq!(ext_sug["candidate"]["valid"], false);
    assert_eq!(ext_sug["candidate"]["code"], "requires_resource_node");
    let ext_list = ext_sug["suggestions"]
        .as_array()
        .ok_or("missing suggestions")?;
    assert!(!ext_list.is_empty(), "must suggest valid resource nodes");
    let top_ext_x = ext_list[0]["tile_x"].as_i64().ok_or("tile_x")?;
    let top_ext_y = ext_list[0]["tile_y"].as_i64().ok_or("tile_y")?;

    // Confirm top suggested extractor tile validates as valid=true and passes issue_commands!
    let ext_check = call_tool(
        &mut server,
        "suggest_build_tile",
        &json!({
            "match_id": match_id,
            "team": 0,
            "structure": "extractor_t1",
            "builder": builder_id,
            "tile_x": top_ext_x,
            "tile_y": top_ext_y
        }),
    )?;
    assert_eq!(ext_check["candidate"]["valid"], true);

    // 2. Suggest land_factory near Team 0 builder under fog-of-war, also checking fogged enemy spawn.
    let lf_sug = call_tool(
        &mut server,
        "suggest_build_tile",
        &json!({
            "match_id": match_id,
            "team": 0,
            "structure": "land_factory",
            "builder": builder_id,
            "tile_x": enemy_spawn_x,
            "tile_y": enemy_spawn_y,
            "respect_fog": true,
            "max_suggestions": 4
        }),
    )?;
    assert_eq!(lf_sug["candidate"]["valid"], false);
    assert_eq!(lf_sug["candidate"]["code"], "unexplored_territory");
    let lf_list = lf_sug["suggestions"]
        .as_array()
        .ok_or("missing suggestions")?;
    assert!(!lf_list.is_empty(), "must suggest valid land_factory tiles");

    // Issue build_structure at the top suggested tiles -> both must be accepted!
    let build_res = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                {
                    "type": "build_structure",
                    "builder": builder_id,
                    "structure": "extractor_t1",
                    "tile_x": top_ext_x,
                    "tile_y": top_ext_y
                },
                {
                    "type": "build_structure",
                    "builder": builder_id,
                    "structure": "land_factory",
                    "tile_x": lf_list[0]["tile_x"],
                    "tile_y": lf_list[0]["tile_y"]
                }
            ]
        }),
    )?;
    assert_eq!(build_res["accepted_count"], 2, "{build_res}");
    assert_eq!(build_res["rejected_count"], 0, "{build_res}");

    Ok(())
}

#[test]
fn stage2b_create_match_alliances_per_slot_difficulties_game_mode_and_export_replay() -> TestResult
{
    let tmp = TempDirGuard::new("create_match_2v2")?;
    let replay_path = tmp.path().join("match_2v2.rwr");

    let mut server = McpServer::new();
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 2026,
            "test_flat_map": true, "map_id": "slag_caldera_2v2",
            "team_count": 4,
            "alliances": [0, 0, 1, 1],
            "human_teams": [0],
            "enable_ai_opponents": true,
            "ai_difficulties": {
                "1": "Easy",
                "2": "Hard",
                "3": "Impossible"
            },
            "game_mode": "hq_assassination",
            "unit_cap_per_team": 250,
            "export_replay_path": replay_path.display().to_string()
        }),
    )?;
    let match_id = created["match_id"]
        .as_str()
        .ok_or("missing match_id")?
        .to_owned();
    assert_eq!(created["player_count"], 4);
    assert_eq!(created["team_count"], 2);
    assert_eq!(created["alliances"], json!([0, 0, 1, 1]));
    assert_eq!(created["game_mode"], "hq_assassination");
    assert_eq!(created["win_condition"], "CommandCenterOnly");
    assert_eq!(created["unit_cap_per_team"], 250);
    assert_eq!(created["ai_difficulties"]["1"], "Easy");
    assert_eq!(created["ai_difficulties"]["2"], "Hard");
    assert_eq!(created["ai_difficulties"]["3"], "Impossible");

    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 90 }),
    )?;
    assert!(
        replay_path.is_file(),
        "export_replay_path .rwr file must be written"
    );

    // Verify both live match_id and exported .rwr disk file!
    // (create_match materialized tick-0 spawns -> tick 1, plus 90 stepped ticks = 91 total ticks.)
    let verify_live = call_tool(
        &mut server,
        "verify_replay",
        &json!({ "match_id": match_id }),
    )?;
    assert_eq!(verify_live["passed"], true);
    assert_eq!(verify_live["ticks_simulated"], 91);

    let verify_disk = call_tool(
        &mut server,
        "verify_replay",
        &json!({ "path": replay_path.display().to_string() }),
    )?;
    assert_eq!(verify_disk["passed"], true);
    assert_eq!(verify_disk["ticks_simulated"], 91);

    // Also verify `team_groups` syntax produces identical 2v2 alliance mapping.
    let created_groups = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 2027,
            "test_flat_map": true, "map_id": "slag_caldera_2v2",
            "team_count": 4,
            "team_groups": [[0, 1], [2, 3]],
            "ai_difficulties": ["Medium", "VeryEasy", "VeryHard", "Impossible"]
        }),
    )?;
    assert_eq!(created_groups["alliances"], json!([0, 0, 1, 1]));
    assert_eq!(created_groups["team_count"], 2);

    Ok(())
}

#[test]
fn stage2b_save_match_and_load_match_preserve_bit_identical_determinism() -> TestResult {
    let tmp = TempDirGuard::new("save_load_rws")?;
    let save_path = tmp.path().join("saves").join("midgame.rws");

    let mut server = McpServer::new();
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 55123,
            "test_flat_map": true, "map_id": "neon_ridge_1v1",
            "starting_credits": 8000,
            "spawn_starting_units": true
        }),
    )?;
    let orig_id = created["match_id"]
        .as_str()
        .ok_or("missing match_id")?
        .to_owned();
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": orig_id, "ticks": 30 }),
    )?;

    let state = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": orig_id }),
    )?;
    let cc_id = find_unit_id(&state, 0, "command_center")?;
    let builder_id = find_unit_id(&state, 0, "builder")?;

    let _ = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": orig_id,
            "commands": [
                { "type": "queue_unit", "factory": cc_id, "unit_type": "builder" },
                { "type": "move", "units": [builder_id], "x": 20.0, "y": 20.0 }
            ]
        }),
    )?;
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": orig_id, "ticks": 90 }),
    )?;

    // Save to .rws file (tick 1 from create_match + 30 + 90 = tick 121).
    let saved = call_tool(
        &mut server,
        "save_match",
        &json!({
            "match_id": orig_id,
            "path": save_path.display().to_string(),
            "save_name": "stage2b_checkpoint"
        }),
    )?;
    assert_eq!(saved["tick"], 121);
    assert!(save_path.is_file());
    let saved_hash = saved["overall_checksum_hex"]
        .as_str()
        .ok_or("missing checksum")?
        .to_owned();

    // Load into a new match_id and confirm bit-identical checksum at tick 121.
    let loaded = call_tool(
        &mut server,
        "load_match",
        &json!({
            "path": save_path.display().to_string()
        }),
    )?;
    let loaded_id = loaded["match_id"]
        .as_str()
        .ok_or("missing match_id")?
        .to_owned();
    assert_ne!(loaded_id, orig_id);
    assert_eq!(loaded["tick"], 121);
    assert_eq!(loaded["overall_checksum_hex"], saved_hash);

    // Step both original and loaded match identically for another 120 ticks -> checksums MUST match!
    let step_orig = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": orig_id, "ticks": 120 }),
    )?;
    let step_loaded = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": loaded_id, "ticks": 120 }),
    )?;
    assert_eq!(step_orig["tick"], 241);
    assert_eq!(step_loaded["tick"], 241);
    assert_eq!(
        step_orig["overall_checksum_hex"], step_loaded["overall_checksum_hex"],
        "resumed .rws match diverged from original match!"
    );

    // Full replay verification on the loaded match must pass across all 241 ticks!
    let verify = call_tool(
        &mut server,
        "verify_replay",
        &json!({ "match_id": loaded_id }),
    )?;
    assert_eq!(verify["passed"], true);
    assert_eq!(verify["ticks_simulated"], 241);

    Ok(())
}

#[test]
fn stage2b_render_frame_outputs_valid_png_and_respects_fog() -> TestResult {
    let tmp = TempDirGuard::new("render_frame")?;
    let fog_png_path = tmp.path().join("fog_t0.png");
    let omni_png_path = tmp.path().join("omni.png");

    let mut server = McpServer::new();
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 8080,
            "test_flat_map": true, "map_id": "neon_ridge_1v1",
            "fog_of_war": true,
            "spawn_starting_units": true
        }),
    )?;
    let match_id = created["match_id"]
        .as_str()
        .ok_or("missing match_id")?
        .to_owned();
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 5 }),
    )?;

    let fog_raw = call_tool_raw(
        &mut server,
        "render_frame",
        &json!({
            "match_id": match_id,
            "team": 0,
            "respect_fog": true,
            "width": 256,
            "height": 256,
            "output_path": fog_png_path.display().to_string(),
            "include_image_content": true
        }),
    )?;
    assert_eq!(fog_raw["isError"], false);
    let content = fog_raw["content"]
        .as_array()
        .ok_or("content array missing")?;
    let image_block = content
        .iter()
        .find(|c| c["type"] == "image")
        .ok_or("MCP image content block missing")?;
    assert_eq!(image_block["mimeType"], "image/png");
    assert!(
        image_block["data"].as_str().is_some_and(|s| s.len() > 256),
        "base64 PNG image data unexpectedly small"
    );

    let fog_bytes = fs::read(&fog_png_path)?;
    assert!(
        fog_bytes.starts_with(b"\x89PNG\r\n\x1a\n"),
        "rendered file does not start with PNG signature"
    );
    let decoder = png::Decoder::new(std::io::Cursor::new(&fog_bytes));
    let mut reader = decoder.read_info()?;
    let mut rgba = vec![0_u8; reader.output_buffer_size().ok_or("buffer size")?];
    let info = reader.next_frame(&mut rgba)?;
    assert_eq!(info.width, 256);
    assert_eq!(info.height, 256);

    // Render omniscient frame and confirm fogged vs omniscient images differ and visible_units differs.
    let omni_sc = call_tool(
        &mut server,
        "render_frame",
        &json!({
            "match_id": match_id,
            "team": 0,
            "respect_fog": false,
            "width": 256,
            "height": 256,
            "output_path": omni_png_path.display().to_string(),
            "include_image_content": false
        }),
    )?;
    let omni_bytes = fs::read(&omni_png_path)?;
    assert!(omni_bytes.starts_with(b"\x89PNG\r\n\x1a\n"));
    assert_ne!(
        fog_bytes, omni_bytes,
        "fog-respecting frame and omniscient frame should differ"
    );
    assert!(
        fog_raw["structuredContent"]["visible_units"]
            .as_u64()
            .unwrap_or(0)
            < omni_sc["visible_units"].as_u64().unwrap_or(0),
        "fogged frame must render fewer visible units than omniscient frame"
    );

    Ok(())
}

#[test]
fn stage2b_verify_replay_preserves_original_mod_pack_after_disk_tamper() -> TestResult {
    let tmp = TempDirGuard::new("mod_tamper")?;
    let mods_root = tmp.path().join("mods");
    fs::create_dir_all(&mods_root)?;

    // Copy `core` and scaffold a fresh custom mod inside the temporary mods root.
    copy_dir_all(&workspace_root().join("mods/core"), &mods_root.join("core"))?;
    let custom_dir = mods_root.join("tamper_probe");
    let _ = run_mod_init(&custom_dir, Some("tamper_probe"))?;

    let mut server = McpServer::new();
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 6060,
            "test_flat_map": true, "map_id": "neon_ridge_1v1",
            "mods_dir": mods_root.display().to_string(),
            "spawn_starting_units": true
        }),
    )?;
    let match_id = created["match_id"]
        .as_str()
        .ok_or("missing match_id")?
        .to_owned();
    assert_eq!(created["mod_count"], 2);

    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 60 }),
    )?;

    // Tamper & delete the custom mod on disk AFTER match creation!
    fs::write(
        custom_dir.join("scripts/init.luau"),
        "THIS IS CORRUPTED LUAU SYNTAX (((",
    )?;
    fs::remove_dir_all(&mods_root)?;

    // verify_replay(match_id) MUST reuse the original immutable LoadedModPack and PASS!
    let verified = call_tool(
        &mut server,
        "verify_replay",
        &json!({ "match_id": match_id }),
    )?;
    assert_eq!(verified["passed"], true);
    assert_eq!(verified["ticks_simulated"], 61);

    Ok(())
}

#[test]
fn stage2b_mcp_resources_list_and_read_all_four_uris() -> TestResult {
    let mut server = McpServer::new();
    let init = call_rpc(
        &mut server,
        "initialize",
        &json!({
            "protocolVersion": MCP_PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": { "name": "stage2b-test", "version": "1.0" }
        }),
    )?;
    assert!(init["result"]["capabilities"]["resources"].is_object());

    let listed = call_rpc(&mut server, "resources/list", &json!({}))?;
    let resources = listed["result"]["resources"]
        .as_array()
        .ok_or("resources missing")?;
    assert_eq!(resources.len(), 4);
    for uri in MCP_RESOURCE_URIS {
        assert!(resources.iter().any(|r| r["uri"] == uri));
    }

    // rw://catalog -> valid JSON with 70 maps, 121 units, 104 weapons, 32 abilities, 8 game modes
    let cat_res = call_rpc(
        &mut server,
        "resources/read",
        &json!({ "uri": "rw://catalog" }),
    )?;
    let cat_text = cat_res["result"]["contents"][0]["text"]
        .as_str()
        .ok_or("catalog text missing")?;
    let cat_json: Value = serde_json::from_str(cat_text)?;
    assert_eq!(cat_json["map_count"], 70);
    assert_eq!(cat_json["unit_count"], 121);
    assert_eq!(cat_json["weapon_count"], 104);
    assert_eq!(cat_json["ability_count"], 32);
    assert_eq!(cat_json["game_mode_count"], 8);

    // rw://controls -> markdown containing keybind defaults
    let ctrl_res = call_rpc(
        &mut server,
        "resources/read",
        &json!({ "uri": "rw://controls" }),
    )?;
    let ctrl_text = ctrl_res["result"]["contents"][0]["text"]
        .as_str()
        .ok_or("controls text missing")?;
    assert!(ctrl_text.contains("settings.toml"));
    assert!(ctrl_text.contains("Pan camera across the map"));
    assert!(ctrl_text.contains("WASD"));

    // rw://modding-api -> markdown containing @rw/api and neon_vanguard
    let mod_res = call_rpc(
        &mut server,
        "resources/read",
        &json!({ "uri": "rw://modding-api" }),
    )?;
    let mod_text = mod_res["result"]["contents"][0]["text"]
        .as_str()
        .ok_or("modding-api text missing")?;
    assert!(mod_text.contains("neon_vanguard"));
    assert!(mod_text.contains("resolve_unit"));

    // rw://typedefs.d.luau -> Luau type definitions
    let td_res = call_rpc(
        &mut server,
        "resources/read",
        &json!({ "uri": "rw://typedefs.d.luau" }),
    )?;
    let td_text = td_res["result"]["contents"][0]["text"]
        .as_str()
        .ok_or("typedefs text missing")?;
    assert!(td_text.contains("on_tick"));
    assert!(td_text.contains("resolve_unit"));

    // Unknown URI -> -32602
    let unknown = call_rpc(
        &mut server,
        "resources/read",
        &json!({ "uri": "rw://nope" }),
    )?;
    assert_eq!(unknown["error"]["code"], -32602);

    Ok(())
}

#[test]
fn stage2b_cli_mod_init_and_mod_check_end_to_end() -> TestResult {
    let bin = env!("CARGO_BIN_EXE_rw-headless");
    let root = workspace_root();
    let tmp = TempDirGuard::new("mod_cli")?;
    let scaffold_dir = tmp.path().join("orbital_vanguard");

    // 1. `rw-headless mod-init <dir> --id orbital_vanguard`
    let init_out = Command::new(bin)
        .current_dir(&root)
        .args([
            "mod-init",
            &scaffold_dir.display().to_string(),
            "--id",
            "orbital_vanguard",
        ])
        .output()?;
    assert!(
        init_out.status.success(),
        "mod-init failed: stdout={} stderr={}",
        String::from_utf8_lossy(&init_out.stdout),
        String::from_utf8_lossy(&init_out.stderr)
    );
    for rel in [
        "mod.toml",
        "data/weapons/starter_weapons.toml",
        "data/units/starter_units.toml",
        "data/abilities/starter_abilities.toml",
        "scripts/init.luau",
        "rusty_warfare.d.luau",
    ] {
        assert!(
            scaffold_dir.join(rel).is_file(),
            "mod-init missing generated file '{rel}'"
        );
    }

    // Re-running mod-init on the same dir must refuse to overwrite (non-zero exit).
    let init_dup = Command::new(bin)
        .current_dir(&root)
        .args(["mod-init", &scaffold_dir.display().to_string()])
        .output()?;
    assert!(
        !init_dup.status.success(),
        "mod-init must fail if mod.toml already exists"
    );

    // 2. `rw-headless mod-check <scaffold_dir>` -> PASS (exit 0)
    let check_ok = Command::new(bin)
        .current_dir(&root)
        .args(["mod-check", &scaffold_dir.display().to_string()])
        .output()?;
    let ok_stdout = String::from_utf8_lossy(&check_ok.stdout);
    assert!(
        check_ok.status.success(),
        "mod-check failed on scaffolded mod: stdout={ok_stdout} stderr={}",
        String::from_utf8_lossy(&check_ok.stderr)
    );
    assert!(
        ok_stdout.contains("rw-headless mod-check PASS:"),
        "expected PASS header in stdout: {ok_stdout}"
    );
    assert!(
        ok_stdout.contains("[OK] orbital_vanguard"),
        "expected [OK] orbital_vanguard entry in stdout: {ok_stdout}"
    );

    // 3. `rw-headless mod-check examples/mods/neon_vanguard` -> PASS (exit 0)
    let neon_dir = root.join("examples/mods/neon_vanguard");
    let check_neon = Command::new(bin)
        .current_dir(&root)
        .args(["mod-check", &neon_dir.display().to_string()])
        .output()?;
    let neon_stdout = String::from_utf8_lossy(&check_neon.stdout);
    assert!(
        check_neon.status.success(),
        "mod-check failed on examples/mods/neon_vanguard: stdout={neon_stdout} stderr={}",
        String::from_utf8_lossy(&check_neon.stderr)
    );
    assert!(
        neon_stdout.contains("rw-headless mod-check PASS:")
            && neon_stdout.contains("[OK] neon_vanguard"),
        "unexpected neon_vanguard mod-check output: {neon_stdout}"
    );

    // 4. Corrupt `scripts/init.luau` -> `rw-headless mod-check` MUST fail (non-zero exit + diagnostics)
    fs::write(
        scaffold_dir.join("scripts/init.luau"),
        "function broken( end\n",
    )?;
    let check_bad = Command::new(bin)
        .current_dir(&root)
        .args(["mod-check", &scaffold_dir.display().to_string()])
        .output()?;
    let bad_stdout = String::from_utf8_lossy(&check_bad.stdout);
    let bad_stderr = String::from_utf8_lossy(&check_bad.stderr);
    assert!(
        !check_bad.status.success(),
        "mod-check must exit non-zero on broken Luau script"
    );
    assert!(
        bad_stdout.contains("rw-headless mod-check FAIL:")
            && bad_stdout.contains("[ERR] orbital_vanguard"),
        "expected FAIL + [ERR] diagnostic in stdout: {bad_stdout}"
    );
    assert!(
        bad_stderr.contains("rw-headless mod-check ERROR:"),
        "expected ERROR diagnostic on stderr: {bad_stderr}"
    );

    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies non-factory queue_unit and all negative validator diagnostics without simulated_credits leakage"
)]
fn w13_issue_commands_rejects_non_factory_queue_unit_and_non_capable_units_without_credit_deduction()
-> TestResult {
    let mut server = McpServer::new();
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 4141,
            "test_flat_map": true, "map_id": "neon_ridge_1v1",
            "starting_credits": 500,
            "nukes_enabled": true,
            "spawn_starting_units": true
        }),
    )?;
    let match_id = created["match_id"]
        .as_str()
        .ok_or("missing match_id")?
        .to_owned();

    // Starting units are already materialized; spawn a tank, dropship, and combat_engineer.
    let map_info = call_tool(&mut server, "inspect_map", &json!({ "match_id": match_id }))?;
    let t0_x = map_info["spawns"][0]["x"].as_f64().ok_or("t0 x")?;
    let t0_y = map_info["spawns"][0]["y"].as_f64().ok_or("t0 y")?;
    let spawn_res = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "tank", "x": t0_x + 3.0, "y": t0_y },
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "dropship", "x": t0_x + 4.0, "y": t0_y + 2.0 },
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "combat_engineer", "x": t0_x + 4.0, "y": t0_y + 2.0 }
            ]
        }),
    )?;
    assert_eq!(spawn_res["accepted_count"], 3);
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 2 }),
    )?;

    let state = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id }),
    )?;
    let cc_id = find_unit_id(&state, 0, "command_center")?;
    let builder_id = find_unit_id(&state, 0, "builder")?;
    let tank_id = find_unit_id(&state, 0, "tank")?;
    let dropship_id = find_unit_id(&state, 0, "dropship")?;
    let engineer_id = find_unit_id(&state, 0, "combat_engineer")?;

    // Find a valid ground build tile so build_structure rejects solely due to non-builder tank.
    let sug = call_tool(
        &mut server,
        "suggest_build_tile",
        &json!({
            "match_id": match_id,
            "team": 0,
            "structure": "land_factory",
            "builder": builder_id,
            "max_suggestions": 1
        }),
    )?;
    let valid_tile_x = sug["suggestions"][0]["tile_x"]
        .as_i64()
        .ok_or("valid tile_x")?;
    let valid_tile_y = sug["suggestions"][0]["tile_y"]
        .as_i64()
        .ok_or("valid tile_y")?;

    // Team 0 has EXACTLY 500 credits (`builder` costs 500). If ANY of the 9 preceding rejected
    // commands deducted `simulated_credits`, the final valid `queue_unit` would fail with
    // `insufficient_credits`!
    let batch = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "queue_unit", "factory": builder_id, "unit_type": "tank" },
                { "type": "queue_unit", "factory": tank_id, "unit_type": "tank" },
                { "type": "build_structure", "builder": tank_id, "structure": "land_factory", "tile_x": valid_tile_x, "tile_y": valid_tile_y },
                { "type": "upgrade_structure", "structure": tank_id, "target_type": "extractor_t2" },
                { "type": "queue_nuke", "silo": tank_id, "count": 1 },
                { "type": "launch_nuke", "silo": tank_id, "x": t0_x + 10.0, "y": t0_y + 10.0 },
                { "type": "queue_anti_nuke", "launcher": tank_id, "count": 1 },
                { "type": "load_transport", "transport": tank_id, "units": [builder_id] },
                { "type": "unload_transport", "transport": tank_id, "x": t0_x + 2.0, "y": t0_y + 2.0 },
                { "type": "queue_unit", "factory": cc_id, "unit_type": "builder" }
            ]
        }),
    )?;
    assert_eq!(batch["rejected_count"], 9, "batch: {batch}");
    assert_eq!(
        batch["accepted_count"], 1,
        "valid CC queue_unit must succeed with zero credit deduction from rejected commands: {batch}"
    );
    let rejected = batch["rejected"].as_array().ok_or("rejected array")?;
    let expected_codes = [
        "factory_cannot_produce",
        "factory_cannot_produce",
        "builder_cannot_build",
        "invalid_upgrade_target",
        "not_a_nuke_silo",
        "not_a_nuke_silo",
        "not_an_anti_nuke",
        "not_a_transport",
        "not_a_transport",
    ];
    for (idx, expected_code) in expected_codes.iter().enumerate() {
        assert_eq!(
            rejected[idx]["status"], "rejected",
            "entry {idx} missing status=rejected: {}",
            rejected[idx]
        );
        assert_eq!(
            rejected[idx]["code"], *expected_code,
            "entry {idx} wrong rejection code: {}",
            rejected[idx]
        );
    }

    // Embark combat_engineer inside dropship and verify embarked producer is rejected without credit loss.
    let embark = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "sandbox_grant_credits", "team": 0, "delta": 5000 },
                { "type": "load_transport", "transport": dropship_id, "units": [engineer_id] }
            ]
        }),
    )?;
    assert_eq!(embark["accepted_count"], 2, "{embark}");
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 40 }),
    )?;
    let embarked_rej = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "queue_unit", "factory": engineer_id, "unit_type": "tank" }
            ]
        }),
    )?;
    assert_eq!(embarked_rej["rejected_count"], 1, "{embarked_rej}");
    assert_eq!(embarked_rej["rejected"][0]["status"], "rejected");
    assert_eq!(
        embarked_rej["rejected"][0]["code"],
        "factory_cannot_produce"
    );

    // Start building a land_factory (real worker-placed site under construction) and verify
    // B01 admits queued production while holding work until construction completes.
    let start_build = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "build_structure", "builder": builder_id, "structure": "land_factory", "tile_x": valid_tile_x, "tile_y": valid_tile_y }
            ]
        }),
    )?;
    assert_eq!(start_build["accepted_count"], 1, "{start_build}");
    // Under E13/E14, the builder turns its hull toward the target site before placing.
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 60 }),
    )?;
    let state_uc = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id }),
    )?;
    let uc_fac_id = find_unit_id(&state_uc, 0, "land_factory_t1")?;
    let uc_admit = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "queue_unit", "factory": uc_fac_id, "unit_type": "tank" }
            ]
        }),
    )?;
    assert_eq!(uc_admit["accepted_count"], 1, "{uc_admit}");
    assert_eq!(uc_admit["rejected_count"], 0, "{uc_admit}");

    let verify = call_tool(
        &mut server,
        "verify_replay",
        &json!({ "match_id": match_id }),
    )?;
    assert_eq!(verify["passed"], true, "{verify}");
    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies immediate tick-0 materialization across inspect_state, inspect_map, suggest_build_tile, step_ticks, and live/disk verify_replay"
)]
fn w13_create_match_materializes_starting_units_and_fog_immediately_with_bit_identical_replay()
-> TestResult {
    let tmp = TempDirGuard::new("tick0_materialize")?;
    let replay_path = tmp.path().join("immediate_materialize.rwr");

    let mut server = McpServer::new();
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 1337,
            "test_flat_map": true, "map_id": "neon_ridge_1v1",
            "fog_of_war": true,
            "spawn_starting_units": true,
            "export_replay_path": replay_path.display().to_string()
        }),
    )?;
    let match_id = created["match_id"]
        .as_str()
        .ok_or("missing match_id")?
        .to_owned();
    assert_eq!(created["tick"], 1);
    assert_eq!(created["unit_counts_per_team"]["0"], 1);
    assert_eq!(created["unit_counts_per_team"]["1"], 1);
    assert_eq!(created["structure_counts_per_team"]["0"], 1);
    assert_eq!(created["structure_counts_per_team"]["1"], 1);

    // 1. IMMEDIATE inspect_state (before ANY step_ticks) sees starting units & refreshed fog!
    let fog_state = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id, "team": 0, "respect_fog": true }),
    )?;
    let fog_units = fog_state["units"].as_array().ok_or("missing units")?;
    assert_eq!(
        fog_units.len(),
        2,
        "Team 0 must immediately see CC + builder (and never fogged enemy units): {fog_units:?}"
    );
    assert!(fog_units.iter().all(|u| u["team"] == 0));
    let _cc_id = find_unit_id(&fog_state, 0, "command_center")?;
    let builder_id = find_unit_id(&fog_state, 0, "builder")?;
    assert!(
        fog_state["fog_visibility_pct"][0]["visible_pct"]
            .as_f64()
            .unwrap_or(0.0)
            > 0.0,
        "fog must already be refreshed immediately after create_match"
    );

    let omni_state = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id }),
    )?;
    assert_eq!(
        omni_state["units"].as_array().map(Vec::len),
        Some(4),
        "1v1 starting units must be exact 4 (2 CCs + 2 builders)"
    );

    // 2. IMMEDIATE inspect_map(respect_fog: true) sees visible resource nodes & revealed spawn tiles!
    let fog_map = call_tool(
        &mut server,
        "inspect_map",
        &json!({ "match_id": match_id, "team": 0, "respect_fog": true }),
    )?;
    let visible_nodes = fog_map["resource_nodes"]
        .as_array()
        .ok_or("missing resource_nodes")?;
    assert!(
        !visible_nodes.is_empty(),
        "Team 0 must immediately see nearby resource nodes under fog"
    );
    let rows = fog_map["terrain_rows"]
        .as_array()
        .ok_or("missing terrain_rows")?;
    assert!(
        rows.iter().any(|r| r
            .as_str()
            .is_some_and(|s| s.contains('.') || s.contains('$'))),
        "fogged map must immediately reveal spawn terrain"
    );

    // 3. IMMEDIATE suggest_build_tile(respect_fog: true) returns valid build tiles (never empty)!
    let ext_sug = call_tool(
        &mut server,
        "suggest_build_tile",
        &json!({
            "match_id": match_id,
            "team": 0,
            "structure": "extractor_t1",
            "builder": builder_id,
            "respect_fog": true,
            "max_suggestions": 4
        }),
    )?;
    assert!(
        !ext_sug["suggestions"]
            .as_array()
            .ok_or("missing extractor suggestions")?
            .is_empty(),
        "immediate suggest_build_tile(extractor_t1, respect_fog: true) must return valid tiles"
    );

    let fac_sug = call_tool(
        &mut server,
        "suggest_build_tile",
        &json!({
            "match_id": match_id,
            "team": 0,
            "structure": "land_factory",
            "builder": builder_id,
            "respect_fog": true,
            "max_suggestions": 4
        }),
    )?;
    assert!(
        !fac_sug["suggestions"]
            .as_array()
            .ok_or("missing factory suggestions")?
            .is_empty(),
        "immediate suggest_build_tile(land_factory, respect_fog: true) must return valid tiles"
    );

    // 4. IMMEDIATE verify_replay (live match_id AND disk .rwr) PASSES bit-identically!
    let verify_t0_live = call_tool(
        &mut server,
        "verify_replay",
        &json!({ "match_id": match_id }),
    )?;
    assert_eq!(verify_t0_live["passed"], true, "{verify_t0_live}");
    assert_eq!(verify_t0_live["ticks_simulated"], 1);
    assert_eq!(
        verify_t0_live["actual_checksum_hex"],
        created["overall_checksum_hex"]
    );

    let verify_t0_disk = call_tool(
        &mut server,
        "verify_replay",
        &json!({ "path": replay_path.display().to_string() }),
    )?;
    assert_eq!(verify_t0_disk["passed"], true, "{verify_t0_disk}");
    assert_eq!(verify_t0_disk["ticks_simulated"], 1);
    assert_eq!(
        verify_t0_disk["actual_checksum_hex"],
        created["overall_checksum_hex"]
    );

    // 5. step_ticks(10) MUST NOT double-spawn starting units AND replay verification PASSES!
    let stepped = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 10 }),
    )?;
    assert_eq!(stepped["tick"], 11);
    assert_eq!(stepped["unit_counts_per_team"]["0"], 1);
    assert_eq!(stepped["unit_counts_per_team"]["1"], 1);
    assert_eq!(stepped["structure_counts_per_team"]["0"], 1);
    assert_eq!(stepped["structure_counts_per_team"]["1"], 1);

    let after_state = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id }),
    )?;
    assert_eq!(
        after_state["units"].as_array().map(Vec::len),
        Some(4),
        "step_ticks(10) must not double-spawn starting units"
    );

    let verify_live = call_tool(
        &mut server,
        "verify_replay",
        &json!({ "match_id": match_id }),
    )?;
    assert_eq!(verify_live["passed"], true, "{verify_live}");
    assert_eq!(verify_live["ticks_simulated"], 11);
    assert_eq!(
        verify_live["actual_checksum_hex"],
        stepped["overall_checksum_hex"]
    );

    let verify_disk = call_tool(
        &mut server,
        "verify_replay",
        &json!({ "path": replay_path.display().to_string() }),
    )?;
    assert_eq!(verify_disk["passed"], true, "{verify_disk}");
    assert_eq!(verify_disk["ticks_simulated"], 11);
    assert_eq!(
        verify_disk["actual_checksum_hex"],
        stepped["overall_checksum_hex"]
    );

    Ok(())
}

#[test]
fn w13_official_tmx_map_export_replay_uses_canonical_slug_and_verifies_on_disk() -> TestResult {
    let tmp = TempDirGuard::new("official_tmx_slug")?;
    let replay_by_id = tmp.path().join("two_sides_remake_by_id.rwr");
    let replay_by_path = tmp.path().join("two_sides_remake_by_path.rwr");

    let mut server = McpServer::new();

    // 1. Create match via canonical slug `map_id: "two_sides_remake"` (whose display name is
    //    `"Two Sides Remake"` with spaces!) and export `.rwr` to disk.
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 2027,
            "map_id": "two_sides_remake",
            "spawn_starting_units": true,
            "export_replay_path": replay_by_id.display().to_string()
        }),
    )?;
    assert_eq!(
        created["map_id"], "two_sides_remake",
        "create_match must record canonical map_id slug, not spaced display name: {created}"
    );
    let match_id = created["match_id"]
        .as_str()
        .ok_or("missing match_id")?
        .to_owned();

    let map_info = call_tool(
        &mut server,
        "inspect_map",
        &json!({ "match_id": match_id, "include_terrain": false }),
    )?;
    assert_eq!(map_info["map_id"], "two_sides_remake");

    let stepped = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 20 }),
    )?;
    assert_eq!(stepped["tick"], 21);
    assert!(
        replay_by_id.is_file(),
        "exported .rwr replay must exist on disk"
    );

    let verified = call_tool(
        &mut server,
        "verify_replay",
        &json!({ "path": replay_by_id.display().to_string() }),
    )?;
    assert_eq!(verified["passed"], true, "{verified}");
    assert_eq!(verified["verified"], true, "{verified}");
    assert_eq!(verified["ticks_simulated"], 21);
    assert_eq!(
        verified["actual_checksum_hex"],
        stepped["overall_checksum_hex"]
    );
    assert!(verified["desync"].is_null(), "{verified}");

    // 2. Also verify `create_match(map_path: ".../maps/two_sides_remake.tmx")` (without explicit
    //    `map_id`) records canonical slug `"two_sides_remake"` and verifies cleanly on disk.
    let map_tmx_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .ok_or("workspace root")?
        .join("maps")
        .join("two_sides_remake.tmx");
    let created_path = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 2028,
            "map_path": map_tmx_path.display().to_string(),
            "spawn_starting_units": true,
            "export_replay_path": replay_by_path.display().to_string()
        }),
    )?;
    assert_eq!(created_path["map_id"], "two_sides_remake");
    let match_id_path = created_path["match_id"]
        .as_str()
        .ok_or("missing match_id")?
        .to_owned();
    let stepped_path = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id_path, "ticks": 5 }),
    )?;
    let verified_path = call_tool(
        &mut server,
        "verify_replay",
        &json!({ "path": replay_by_path.display().to_string() }),
    )?;
    assert_eq!(verified_path["passed"], true, "{verified_path}");
    assert_eq!(verified_path["verified"], true, "{verified_path}");
    assert_eq!(
        verified_path["actual_checksum_hex"],
        stepped_path["overall_checksum_hex"]
    );

    Ok(())
}

fn write_hq_modes(mods: &Path) -> TestResult {
    copy_dir_all(&workspace_root().join("mods/core"), &mods.join("core"))?;
    let path = mods.join("core/data/game_modes/game_modes.toml");
    let source = fs::read_to_string(&path)?;
    let template = source
        .split("[[game_modes]]")
        .nth(2)
        .ok_or("missing HQ mode")?;
    let copy = template.replace("hq_assassination", "hold_the_base");
    fs::write(path, format!("{source}\n[[game_modes]]{copy}"))?;
    let addon = mods.join("mod");
    fs::create_dir_all(addon.join("data/game_modes"))?;
    fs::write(
        addon.join("mod.toml"),
        "id = 'mod'\nname = 'Rules'\nversion = '1.0.0'\n",
    )?;
    fs::write(
        addon.join("data/game_modes/rules.toml"),
        format!(
            "[[game_modes]]{copy}\n[[game_modes]]{}",
            template.replace("allow_no_hq_start = true", "allow_no_hq_start = false")
        ),
    )?;
    Ok(())
}

#[test]
fn renamed_hq_modes_keep_their_opening_rules() -> TestResult {
    let tmp = TempDirGuard::new("hq_rules")?;
    let mods = tmp.path().join("mods");
    write_hq_modes(&mods)?;
    let mut server = McpServer::new();
    for map in ["central_atoll", "lava_maze"] {
        for mode in [
            "hq_assassination",
            "hold_the_base",
            "mod:hold_the_base",
            "mod:hq_assassination",
        ] {
            for start in ["default", "three_engineers_no_cc", "experimental_spider"] {
                let created = call_tool(
                    &mut server,
                    "create_match",
                    &json!({
                        "mods_dir":mods,"map_id":map,"seed":4741,"game_mode":mode,
                        "starting_units":start,"enable_ai_opponents":false
                    }),
                )?;
                let strict = mode == "mod:hq_assassination";
                assert_eq!(created["game_mode"], mode);
                assert_eq!(created["allow_no_hq_start"], !strict);
                assert_eq!(created["win_condition"], "CommandCenterOnly");
                let state = call_tool(
                    &mut server,
                    "inspect_state",
                    &json!({"match_id":created["match_id"]}),
                )?;
                assert_eq!(
                    state["is_draw"],
                    strict && start != "default",
                    "{mode} {map} {start}"
                );
                assert!(state["winner_team"].is_null());
                if start == "default" {
                    destroy_enemy_headquarters(&mut server, &created, &state, true)?;
                }
                if mode == "mod:hold_the_base" && start == "experimental_spider" {
                    let save = tmp.path().join(format!("{map}.rws"));
                    let saved = call_tool(
                        &mut server,
                        "save_match",
                        &json!({"path":save,"match_id":created["match_id"]}),
                    )?;
                    let loaded = call_tool(
                        &mut server,
                        "load_match",
                        &json!({"path":save,"mods_dir":mods}),
                    )?;
                    assert_eq!(loaded["game_mode"], mode);
                    assert_eq!(
                        loaded["overall_checksum_hex"],
                        saved["overall_checksum_hex"]
                    );
                    let id = &loaded["match_id"];
                    call_tool(
                        &mut server,
                        "step_ticks",
                        &json!({"match_id":id,"ticks":65}),
                    )?;
                    let state = call_tool(&mut server, "inspect_state", &json!({"match_id":id}))?;
                    assert_eq!(state["is_draw"], false);
                    let report = call_tool(
                        &mut server,
                        "verify_replay",
                        &json!({"match_id":id,"mods_dir":mods}),
                    )?;
                    assert_eq!(report["passed"], true);
                }
            }
        }
    }
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "mods_dir":mods,"map_id":"central_atoll","seed":4741,"game_mode":"mod:hq_assassination",
            "win_condition":"Annihilation","starting_units":"default","enable_ai_opponents":false
        }),
    )?;
    let state = call_tool(
        &mut server,
        "inspect_state",
        &json!({"match_id":created["match_id"]}),
    )?;
    destroy_enemy_headquarters(&mut server, &created, &state, false)
}

fn destroy_enemy_headquarters(
    server: &mut McpServer,
    created: &Value,
    state: &Value,
    decisive: bool,
) -> TestResult {
    let hq = state["units"]
        .as_array()
        .ok_or("units")?
        .iter()
        .find(|u| {
            u["team"] == 1
                && u["code_name"]
                    .as_str()
                    .is_some_and(|s| s.ends_with("command_center"))
        })
        .ok_or("enemy HQ")?;
    let id = &created["match_id"];
    let issued = call_tool(
        server,
        "issue_commands",
        &json!({"match_id":id,"commands":[{"type":"sandbox_destroy_unit","unit":hq["id"]}]}),
    )?;
    assert_eq!(issued["rejected_count"], 0);
    let result = call_tool(
        server,
        "step_ticks",
        &json!({"match_id":id,"ticks":2,"stop_on_winner":true}),
    )?;
    assert!(result["winner_team"].is_null());
    assert_eq!(result["is_draw"], false);
    let result = call_tool(
        server,
        "step_ticks",
        &json!({"match_id":id,"ticks":61,"stop_on_winner":true}),
    )?;
    assert_eq!(
        result["winner_team"],
        if decisive { json!(0) } else { Value::Null }
    );
    assert_eq!(result["is_draw"], false);
    Ok(())
}

#[test]
fn validate_assets_reports_unsupported_packages_even_alongside_core() -> TestResult {
    let tmp = TempDirGuard::new("ini_content")?;
    let mods = tmp.path().join("mods");
    let legacy = mods.join("old_pack");
    fs::create_dir_all(legacy.join("units"))?;
    let mut server = McpServer::new();
    for (marker, core) in [("units/tank.INI", false), ("mod-info.txt", true)] {
        if core {
            copy_dir_all(&workspace_root().join("mods/core"), &mods.join("core"))?;
        }
        fs::write(legacy.join(marker), "[core]\nname: tank\n")?;
        let result = call_tool(
            &mut server,
            "validate_assets",
            &json!({"mods_dir":mods,"maps_dir":workspace_root().join("maps")}),
        )?;
        assert_eq!(result["valid"], false);
        let report = &result["mods"];
        assert_eq!(report["unit_count"], if core { 121 } else { 0 });
        let diagnoses = report["mod_diagnostics"].as_array().ok_or("diagnostics")?;
        assert_eq!(diagnoses.len(), 1);
        assert_eq!(diagnoses[0]["mod_id"], "old_pack");
        let message = diagnoses[0]["message"].as_str().ok_or("diagnostic")?;
        for word in ["unsupported", "INI", "mod.toml", "TOML", "Luau"] {
            assert!(message.contains(word), "{message}");
        }
        fs::remove_file(legacy.join(marker))?;
    }
    fs::write(
        legacy.join("mod.toml"),
        "id = 'old_pack'\nname = 'Converted'\nversion = '1.0.0'\n",
    )?;
    fs::write(legacy.join("notes.ini"), "old data")?;
    let clean = call_tool(
        &mut server,
        "validate_assets",
        &json!({"mods_dir":mods,"maps_dir":workspace_root().join("maps")}),
    )?;
    assert_eq!(clean["valid"], true);
    assert_eq!(clean["mods"]["mod_diagnostics"], json!([]));
    Ok(())
}

fn edited_registry(
    root: &Path,
    name: &str,
    unit: &str,
    edit: impl FnOnce(&str) -> String,
) -> TestResult<std::sync::Arc<rw_types::BakedRegistry>> {
    let mods = root.join("mods");
    copy_dir_all(&workspace_root().join("mods/core"), &mods.join("core"))?;
    let path = mods.join(format!("core/data/units/{name}.toml"));
    let source = fs::read_to_string(&path)?;
    let start = source
        .find(&format!("[[units]]\ncode_name = \"{unit}\""))
        .ok_or("missing prototype")?;
    let end = source[start + 1..]
        .find("[[units]]")
        .map_or(source.len(), |n| start + 1 + n);
    fs::write(
        path,
        format!(
            "{}{}{}",
            &source[..start],
            edit(&source[start..end]),
            &source[end..]
        ),
    )?;
    Ok(std::sync::Arc::new(
        rw_modding::ModLoader::new().load_directory(&mods)?.registry,
    ))
}

#[test]
fn fortress_cruise_uses_the_loaded_height() -> TestResult {
    let tmp = TempDirGuard::new("cruise")?;
    let registry = edited_registry(tmp.path(), "experimentals", "flying_fortress", |block| {
        block
            .lines()
            .map(|s| {
                if s.starts_with("target_height =") {
                    "target_height = 0.9"
                } else {
                    s
                }
            })
            .collect::<Vec<_>>()
            .join("\n")
            + "\n"
    })?;
    let proto = registry
        .unit_by_code_name("flying_fortress")
        .ok_or("fortress")?;
    let profile = rw_sim::UnitSimProfile::derive_from_proto_in_registry(proto, &registry);
    let world = rw_sim::SimWorld::with_world(
        rw_sim::MapData::flat_industrial(180, 180),
        registry.clone(),
        19697,
        2,
        rw_types::MatchConfig::default_skirmish(19697, "level"),
    );
    assert_eq!(
        world.unit_profile(proto.id).cruise_altitude,
        profile.cruise_altitude
    );
    assert_eq!(profile.cruise_altitude, rw_types::Fixed::from_ratio(9, 10));
    Ok(())
}

#[test]
fn copied_tank_has_the_same_steering() -> TestResult {
    use rw_types::{MatchConfig, OrderId, PlayerCommand, PlayerId, RoutePolicy, TeamId, Vec2Fx};
    let tmp = TempDirGuard::new("steering")?;
    let registry = edited_registry(tmp.path(), "land_t1", "tank", |block| {
        format!(
            "{block}\n{}\n",
            block.replacen("code_name = \"tank\"", "code_name = \"probe_tank\"", 1)
        )
    })?;
    let drive = |name: &str| -> TestResult<_> {
        let proto = registry.unit_by_code_name(name).ok_or("tank")?;
        let mut world = rw_sim::SimWorld::with_world(
            rw_sim::MapData::flat_industrial(180, 180),
            registry.clone(),
            19697,
            2,
            MatchConfig::default_skirmish(19697, "level"),
        );
        let start = Vec2Fx::from_ints(27, 25);
        let id = world
            .spawn_unit(TeamId(0), proto.id, start)
            .ok_or("spawn")?;
        world.step(&[rw_sim::SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                units: vec![id],
                order_id: OrderId(37),
                destination: start + Vec2Fx::from_ints(0, 40),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        }]);
        world.step_ticks(119);
        let u = world.unit(id).ok_or("live tank")?;
        Ok((u.pos - start, u.heading))
    };
    let tank = drive("tank")?;
    assert!((tank.0.x.to_f64() + 0.0011).abs() < 0.00005);
    assert_eq!(tank, drive("probe_tank")?);
    Ok(())
}

// A second independent bake, a mid-route save and a complete replay must
// reproduce the same live states, including the first steering prefix refill.
fn recorded_route(mods: &Path, name: &str) -> TestResult<(rw_types::Vec2Fx, rw_types::Fixed)> {
    use rw_net::{MatchSave, ReplayCommand, ReplayFile, ReplayRecorder, verify_replay_with_assets};
    use rw_sim::{MapData, SimWorld, UnitOrder};
    use rw_types::{
        MatchConfig, OrderId, PlayerCommand, PlayerId, RoutePolicy, StampedCommand, TeamId, Tick,
        Vec2Fx,
    };
    use std::sync::Arc;
    let bake = || {
        rw_modding::ModLoader::new()
            .load_directory(mods)
            .map(|p| Arc::new(p.registry))
    };
    let registry = bake()?;
    let peer = bake()?;
    assert_eq!(registry.content_hash, peer.content_hash);
    let unit_type = registry.unit_by_code_name(name).ok_or("prototype")?.id;
    let map = MapData::flat_industrial(48, 180);
    let mut config = MatchConfig::default_skirmish(197, "course");
    config.set_fog_mode(rw_types::FogMode::None);
    let mut world = SimWorld::with_world(
        map.clone(),
        registry.clone(),
        config.seed,
        2,
        config.clone(),
    );
    let mut other = SimWorld::with_world(map.clone(), peer.clone(), config.seed, 2, config.clone());
    let mut recorder =
        ReplayRecorder::with_defaults(config, map.content_hash(), registry.content_hash);
    let pos = Vec2Fx::from_ints(21, 15);
    let end = Vec2Fx::from_ints(21, 151);
    let spawn = ReplayCommand::SandboxSpawnUnit {
        team: TeamId(0),
        unit_type,
        pos,
        count: 1,
    };
    world.step(&[spawn.to_sim_command()]);
    other.step(&[spawn.to_sim_command()]);
    recorder.record_tick(Tick(0), &[spawn], Some(world.checksums()));
    let id = world.units().dense_slice()[0].id;
    let order = ReplayCommand::Stamped(StampedCommand {
        tick: Tick(1),
        player: PlayerId(0),
        sequence: 1,
        command: PlayerCommand::Move {
            units: vec![id],
            order_id: OrderId(37),
            destination: end,
            policy: RoutePolicy::Direct,
            queued: false,
        },
    });
    world.step(&[order.to_sim_command()]);
    other.step(&[order.to_sim_command()]);
    recorder.record_tick(Tick(1), &[order], Some(world.checksums()));
    let mut early = None;
    for tick in [31, 121, 241, 1200, 2400, 3600, 5000] {
        let elapsed = tick - world.tick().0;
        let state = world.step_ticks(elapsed);
        assert_eq!(other.step_ticks(elapsed), state, "peer {name} tick {tick}");
        recorder.record_tick(Tick(tick - 1), &[], Some(state));
        let u = world.unit(id).ok_or("live mover")?;
        let sample_tick = if u.move_domain == rw_types::MoveDomain::Air {
            241
        } else {
            121
        };
        if tick == sample_tick {
            early = Some((u.pos - pos, u.altitude));
        }
        if tick == 1200 {
            assert!(matches!(u.order, UnitOrder::Move { .. }));
            let save = MatchSave::capture("moving", &recorder, &world);
            let loaded = MatchSave::from_bytes(&save.to_bytes()?)?;
            other = loaded.restore_world(Some(map.clone()), Some(peer.clone()))?;
            assert_eq!(other.checksums(), world.checksums());
            assert_eq!(other.unit(id).ok_or("restored mover")?.order, u.order);
        }
    }
    let u = world.unit(id).ok_or("arrival")?;
    assert_eq!(u.order, UnitOrder::Idle);
    let arrival = if u.move_domain == rw_types::MoveDomain::Air {
        u.radius + rw_types::Fixed::HALF
    } else {
        rw_types::Fixed::HALF
    };
    assert!(u.pos.distance(end) < arrival, "{name} {:?}", u.pos);
    let replay = ReplayFile::from_bytes(&recorder.finish(world.checksums()).to_bytes()?)?;
    let report = verify_replay_with_assets(&replay, Some(map), Some(peer))?;
    assert!(report.passed);
    assert_eq!(report.checkpoints_verified, replay.checkpoints.len());
    assert_eq!(report.final_checksum, world.checksums());
    early.ok_or_else(|| "missing route sample".into())
}

#[test]
fn patched_steering_and_acceleration_survive_recording() -> TestResult {
    let tmp = TempDirGuard::new("tracked_peer")?;
    let registry = edited_registry(tmp.path(), "land_t1", "tank", |b| {
        format!(
            "{b}\n{}\n",
            b.replacen("code_name = \"tank\"", "code_name = \"probe_tank\"", 1)
        )
    })?;
    let mods = tmp.path().join("mods");
    let base = recorded_route(&mods, "tank")?;
    assert_eq!(base, recorded_route(&mods, "probe_tank")?);
    let patch = mods.join("core/data/patches.luau");
    fs::write(
        &patch,
        "data.units['core:probe_tank'].move_acceleration = 0.035",
    )?;
    let slow = recorded_route(&mods, "probe_tank")?;
    assert!(slow.0.y < base.0.y);
    fs::write(
        &patch,
        "data.units['core:probe_tank'].steering_model = 'standard'",
    )?;
    let standard = recorded_route(&mods, "probe_tank")?;
    assert!(
        standard.0.y > base.0.y,
        "standard steering removes tracked turn-accel ramp and advances farther south ({standard:?} vs {base:?})"
    );
    assert_eq!(base, recorded_route(&mods, "tank")?);
    let changed = rw_modding::ModLoader::new().load_directory(&mods)?;
    assert_ne!(registry.content_hash, changed.registry.content_hash);
    fs::write(
        &patch,
        "data.units['core:probe_tank'].steering_model = 'unknown'",
    )?;
    assert!(rw_modding::ModLoader::new().load_directory(&mods).is_err());
    Ok(())
}

#[test]
fn edited_and_copied_flight_survive_recording() -> TestResult {
    use rw_types::Fixed;
    let tmp = TempDirGuard::new("flight_peer")?;
    let registry = edited_registry(tmp.path(), "experimentals", "flying_fortress", |b| {
        format!(
            "{b}\n{}\n",
            b.replacen(
                "code_name = \"flying_fortress\"",
                "code_name = \"probe_fortress\"",
                1
            )
        )
    })?;
    let mods = tmp.path().join("mods");
    for name in ["flying_fortress", "probe_fortress"] {
        let unit = registry.unit_by_code_name(name).ok_or("fortress")?;
        let profile = rw_sim::UnitSimProfile::derive_from_proto_in_registry(unit, &registry);
        assert_eq!(profile.cruise_altitude, Fixed::from_ratio(35, 20));
        assert_eq!(
            profile.rendered_altitude(profile.cruise_altitude),
            Fixed::from_ratio(15, 2)
        );
    }
    let base = recorded_route(&mods, "flying_fortress")?;
    assert_eq!(base, recorded_route(&mods, "probe_fortress")?);
    fs::write(
        mods.join("core/data/patches.luau"),
        "data.units['core:flying_fortress'].target_height = 0.9",
    )?;
    let changed = recorded_route(&mods, "flying_fortress")?;
    assert_eq!(base, recorded_route(&mods, "probe_fortress")?);
    // The hover oscillator moves up to 1.5 px either side of cruise.
    assert!((base.1 - Fixed::from_ratio(35, 20)).saturating_abs() < Fixed::from_ratio(2, 20));
    assert!((changed.1 - Fixed::from_ratio(9, 10)).saturating_abs() < Fixed::from_ratio(2, 20));
    Ok(())
}

#[test]
fn rc029_ai_surrender_on_decision_tick_produces_strictly_verifiable_replay() -> TestResult {
    let tmp = TempDirGuard::new("rc029_ai_surrender")?;
    let replay_path = tmp.path().join("ai_surrender.rwr");
    let save_path = tmp.path().join("ai_surrender.rws");

    let mut server = McpServer::new();
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 42,
            "test_flat_map": true,
            "map_id": "rc029_atoll_like",
            "enable_ai_opponents": true,
            "spawn_starting_units": true,
            "export_replay_path": replay_path.display().to_string()
        }),
    )?;
    let match_id = created["match_id"]
        .as_str()
        .ok_or("missing match_id")?
        .to_owned();

    // Queue player 1 surrender right on tick 1 (AI's first decision tick).
    let issued = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [{ "type": "surrender", "player_id": 1, "tick": 1 }]
        }),
    )?;
    assert_eq!(issued["accepted_count"], 1);

    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 65 }),
    )?;
    let _ = call_tool(
        &mut server,
        "save_match",
        &json!({ "match_id": match_id, "path": save_path.display().to_string() }),
    )?;

    let verify_live = call_tool(
        &mut server,
        "verify_replay",
        &json!({ "match_id": match_id }),
    )?;
    assert_eq!(
        verify_live["passed"], true,
        "AI surrender on decision tick must pass live replay verify: {verify_live}"
    );
    let verify = call_tool(
        &mut server,
        "verify_replay",
        &json!({ "path": replay_path.display().to_string() }),
    )?;
    assert_eq!(
        verify["passed"], true,
        "AI surrender on decision tick must produce a strictly verifiable replay: {verify}"
    );
    let loaded = call_tool(
        &mut server,
        "load_match",
        &json!({ "path": save_path.display().to_string() }),
    )?;
    assert!(loaded["match_id"].as_str().is_some());
    Ok(())
}

#[test]
fn rc689_issue_commands_enforces_4096_pending_tick_limit_with_multiple_orders_per_tick()
-> TestResult {
    let tmp = TempDirGuard::new("rc689_mcp_limit")?;
    let save_path = tmp.path().join("cap4096.rws");

    let mut server = McpServer::new();
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 689,
            "test_flat_map": true,
            "map_id": "rc689_flat",
            "spawn_starting_units": true
        }),
    )?;
    let match_id = created["match_id"]
        .as_str()
        .ok_or("missing match_id")?
        .to_owned();
    let state = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id }),
    )?;
    let p0_unit = find_unit_id(&state, 0, "command_center")?;

    // Schedule Stop orders on 4096 distinct future ticks (1..=4096) in bounded batches.
    for start in (1_u64..=4096).step_by(rw_headless::mcp::MAX_COMMANDS_PER_BATCH) {
        let end = (start + rw_headless::mcp::MAX_COMMANDS_PER_BATCH as u64 - 1).min(4096);
        let mut cmds = Vec::with_capacity(usize::try_from(end - start + 1).unwrap_or(256));
        for tick in start..=end {
            cmds.push(json!({ "type": "stop", "player_id": 0, "units": [p0_unit], "tick": tick }));
        }
        let expected_len = cmds.len();
        let res = call_tool(
            &mut server,
            "issue_commands",
            &json!({ "match_id": match_id, "commands": cmds }),
        )?;
        assert_eq!(res["accepted_count"], expected_len);
        assert_eq!(res["rejected_count"], 0);
    }

    // An extra command on an already-occupied tick (tick 10) is accepted, while a 4097th
    // distinct tick (tick 4097) is rejected cleanly before creating an unpersistable save.
    let res2 = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "stop", "player_id": 0, "units": [p0_unit], "tick": 10 },
                { "type": "stop", "player_id": 0, "units": [p0_unit], "tick": 4097 }
            ]
        }),
    )?;
    assert_eq!(res2["accepted_count"], 1);
    assert_eq!(res2["rejected_count"], 1);
    assert_eq!(res2["rejected"][0]["code"], "pending_tick_limit");

    // The resulting match saves and reloads cleanly.
    let _ = call_tool(
        &mut server,
        "save_match",
        &json!({ "match_id": match_id, "path": save_path.display().to_string() }),
    )?;
    let loaded = call_tool(
        &mut server,
        "load_match",
        &json!({ "path": save_path.display().to_string() }),
    )?;
    assert!(loaded["match_id"].as_str().is_some());
    Ok(())
}
