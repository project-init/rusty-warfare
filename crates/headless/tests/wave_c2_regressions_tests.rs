//! Wave C2 production-readiness regression tests for `rw-headless`:
//! - `[H-20]`: Future-tick MCP fog-of-war bypass prevention
//! - `[H-21]`: Rejection of unstamped canonical `ReplayCommand` envelopes
//! - `[H-22]` & `T2-M4` & `[M-28]`: Non-factory `cancel_work_action` / `cancel_queue`,
//!   Carrier refund projection, all 58 shorthands & schemas, `inspect_state` wrecks/modular fields
//! - `[H-23]`: Modded `tech_level_cap` propagation & round-trip through save/load/verify
//! - `[H-24]`: Bounded `issue_commands` batch/per-tick limits & `EventDeltaAccumulator` truncation
//! - `[M-27]`: `load_transport` rejects `unloading_active` transports
//! - `[M-29]`: `LaunchNuke` map-bounds clamping & `stored_nukes` decrement; `modular_ability_cost`
//! - `[M-30]` & `[M-31]`: Soak hook-error failure, accurate `rwr_verified`, `LuauModSink::from_pack`
//! - `[L-3]`, `[L-10]`, `[L-11]`, `[L-12]`: Atomic `render_frame` + `structuredContent` dedup,
//!   multi-mod `--core-mods-dir`, `load_match` AI income parity, `--full` CLI flag order,
//!   `create_match` `team_count.minimum == 1`, explicit JSON-RPC `"id": null` vs notification.

#![forbid(unsafe_code)]
#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::too_many_lines,
    clippy::cast_possible_truncation
)]

use std::collections::BTreeSet;
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use rw_headless::mcp::{
    MAX_COMMANDS_PER_BATCH, MAX_EVENT_DELTA_PER_CATEGORY, MAX_PENDING_COMMANDS_PER_TICK,
};
use rw_headless::soak::{SoakConfig, run_soak_suite};
use rw_headless::{
    LuauModSink, McpServer, SHORTHAND_COMMAND_TYPES, issue_commands_item_schema, run_mod_check,
    run_mod_init,
};
use rw_modding::{LuauRuntime, LuauRuntimeConfig, ModLoader};
use rw_sim::SimWorld;
use rw_types::{MatchConfig, PlayerId, TeamId, UnitId};
use serde_json::{Value, json};

type TestResult<T = ()> = Result<T, Box<dyn Error>>;

fn copy_dir_recursive(src: &Path, dst: &Path) -> std::io::Result<()> {
    fs::create_dir_all(dst)?;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let ty = entry.file_type()?;
        let to = dst.join(entry.file_name());
        if ty.is_dir() {
            copy_dir_recursive(&entry.path(), &to)?;
        } else if ty.is_file() {
            fs::copy(entry.path(), to)?;
        }
    }
    Ok(())
}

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
    std::env::temp_dir().join(format!("rw_wave_c2_{tag}_{}_{nanos}", std::process::id()))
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
    Ok(serde_json::from_str(resp_str.trim())?)
}

fn call_tool_raw(server: &mut McpServer, name: &str, arguments: &Value) -> TestResult<Value> {
    let resp = call_rpc(
        server,
        "tools/call",
        &json!({ "name": name, "arguments": arguments }),
    )?;
    if let Some(err) = resp.get("error") {
        return Err(format!("MCP tool '{name}' failed: {err}").into());
    }
    Ok(resp["result"].clone())
}

fn call_tool(server: &mut McpServer, name: &str, arguments: &Value) -> TestResult<Value> {
    Ok(call_tool_raw(server, name, arguments)?["structuredContent"].clone())
}

fn call_tool_expect_err(server: &mut McpServer, name: &str, arguments: &Value) -> TestResult<i64> {
    let resp = call_rpc(
        server,
        "tools/call",
        &json!({ "name": name, "arguments": arguments }),
    )?;
    let err = resp
        .get("error")
        .ok_or_else(|| format!("expected error from tool '{name}', got {resp}"))?;
    Ok(err["code"].as_i64().unwrap_or(0))
}

#[test]
fn h20_future_tick_fog_bypass_blocked_on_step_ticks() -> TestResult {
    let mut server = McpServer::new();
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 4201,
            "map_id": "central_lake",
            "team_count": 2,
            "human_teams": [0],
            "enable_ai_opponents": false,
            "fog_of_war": true,
            "starting_credits": 20_000,
            "spawn_starting_units": true
        }),
    )?;
    let match_id = created["match_id"].as_str().ok_or("match_id")?.to_owned();
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 2, "stop_on_winner": false }),
    )?;

    // Reveal full state only to get real handles and spawn a real armed unit for Team 0.
    let initial = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id, "respect_fog": false }),
    )?;
    let init_units = initial["units"].as_array().ok_or("units")?;
    let t0_builder = init_units
        .iter()
        .find(|u| u["team"] == 0 && u["code_name"] == "core:builder")
        .ok_or("team 0 builder")?;
    let bx = t0_builder["x"].as_f64().ok_or("builder x")?;
    let by = t0_builder["y"].as_f64().ok_or("builder y")?;
    let spawn_tank = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "respect_fog": false,
            "commands": [{
                "type": "sandbox_spawn_unit",
                "team": 0,
                "unit_type": "tank",
                "x": (bx + 2.0).min(125.0),
                "y": by
            }]
        }),
    )?;
    assert_eq!(spawn_tank["accepted_count"], 1);
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 1, "stop_on_winner": false }),
    )?;

    let full = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id, "respect_fog": false }),
    )?;
    let units = full["units"].as_array().ok_or("units")?;
    let t0_builder = units
        .iter()
        .find(|u| u["team"] == 0 && u["code_name"] == "core:builder")
        .ok_or("team 0 builder")?;
    let t0_combat = units
        .iter()
        .find(|u| u["team"] == 0 && u["code_name"] == "core:tank")
        .ok_or("team 0 tank")?;
    let t1_enemy = units
        .iter()
        .find(|u| u["team"] == 1)
        .ok_or("team 1 enemy")?;

    let t0_combat_id = t0_combat["id"].clone();
    let t0_builder_id = t0_builder["id"].clone();
    let t1_enemy_id = t1_enemy["id"].clone();
    // `inspect_state` reports unit coordinates in tiles (`~61.5, 10.5`), NOT pixels.
    let enemy_tile_x = t1_enemy["x"].as_f64().ok_or("enemy x")?.floor() as i32;
    let enemy_tile_y = t1_enemy["y"].as_f64().ok_or("enemy y")?.floor() as i32;
    assert!(
        (4..126).contains(&enemy_tile_x) && (4..126).contains(&enemy_tile_y),
        "enemy tile ({enemy_tile_x}, {enemy_tile_y}) must be strictly in-bounds so fog check runs before OOB"
    );

    // Find a valid explored build tile near Team 0's base as a positive control.
    let sug = call_tool(
        &mut server,
        "suggest_build_tile",
        &json!({
            "match_id": match_id,
            "team": 0,
            "structure": "land_factory_t1",
            "builder": t0_builder_id,
            "respect_fog": true,
            "max_suggestions": 4
        }),
    )?;
    let valid_tile = sug["suggestions"]
        .as_array()
        .and_then(|arr| arr.first())
        .ok_or("missing explored valid build tile suggestion")?;
    let valid_col = valid_tile["tile_x"].as_i64().ok_or("valid tile_x")?;
    let valid_row = valid_tile["tile_y"].as_i64().ok_or("valid tile_y")?;

    // Schedule two fogged future-tick commands plus one valid explored control order with respect_fog: true.
    let cur_tick = full["tick"].as_u64().unwrap_or(3);
    let target_tick = cur_tick + 3;
    let issued = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "respect_fog": true,
            "commands": [
                {
                    "type": "attack_target",
                    "tick": target_tick,
                    "player": 0,
                    "units": [t0_combat_id],
                    "target": t1_enemy_id
                },
                {
                    "type": "build_structure",
                    "tick": target_tick,
                    "player": 0,
                    "builder": t0_builder_id,
                    "structure": "land_factory_t1",
                    "tile_x": enemy_tile_x,
                    "tile_y": enemy_tile_y
                },
                {
                    "type": "build_structure",
                    "tick": target_tick,
                    "player": 0,
                    "builder": t0_builder_id,
                    "structure": "land_factory_t1",
                    "tile_x": valid_col,
                    "tile_y": valid_row
                }
            ]
        }),
    )?;
    let immediate_rejected = issued["rejected"].as_array().map_or(0, Vec::len);
    assert_eq!(
        immediate_rejected, 0,
        "future-tick orders must be provisionally accepted at issue_commands: {issued}"
    );
    assert_eq!(issued["accepted_count"], 3, "{issued}");

    // Step with respect_fog: false — the two fog-submitted commands MUST still be rejected at dispatch
    // with exact fog codes while the valid explored positive-control build succeeds!
    let step = call_tool(
        &mut server,
        "step_ticks",
        &json!({
            "match_id": match_id,
            "ticks": 5,
            "respect_fog": false,
            "stop_on_winner": false
        }),
    )?;
    let deferred = step["events"]["commands_rejected"]
        .as_array()
        .ok_or("commands_rejected")?;
    assert_eq!(
        deferred.len(),
        2,
        "both fogged future-tick commands must reject at execution tick (and positive control must succeed): {deferred:?}"
    );
    let codes: BTreeSet<&str> = deferred.iter().filter_map(|r| r["code"].as_str()).collect();
    assert!(
        codes.contains("unknown_unit_id"),
        "expected fogged attack_target rejection 'unknown_unit_id', got {deferred:?}"
    );
    assert!(
        codes.contains("unexplored_territory"),
        "expected fogged build_structure rejection 'unexplored_territory', got {deferred:?}"
    );
    let after = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id, "respect_fog": false }),
    )?;
    let b_after = after["units"]
        .as_array()
        .ok_or("units")?
        .iter()
        .find(|u| u["id"] == t0_builder_id)
        .ok_or("builder after")?;
    assert_ne!(
        b_after["active_order"], "Idle",
        "positive control build_structure on explored tile must execute: {b_after}"
    );
    Ok(())
}

#[test]
fn h21_unstamped_canonical_replay_commands_rejected() -> TestResult {
    let mut server = McpServer::new();
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 4202,
            "map_id": "central_lake",
            "team_count": 2,
            "human_teams": [0],
            "enable_ai_opponents": false,
            "spawn_starting_units": true
        }),
    )?;
    let match_id = created["match_id"].as_str().ok_or("match_id")?.to_owned();
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 1, "stop_on_winner": false }),
    )?;
    let state = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id, "respect_fog": false }),
    )?;
    let t1_hq = state["units"]
        .as_array()
        .ok_or("units")?
        .iter()
        .find(|u| u["team"] == 1 && u["code_name"] == "core:command_center")
        .ok_or("team 1 HQ")?;
    let t1_hq_id = t1_hq["id"].clone();

    let res = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "respect_fog": false,
            "commands": [
                { "SellStructure": { "team": 1, "structure": t1_hq_id } },
                { "SetSubmerged": { "team": 1, "units": [t1_hq_id], "submerged": true } }
            ]
        }),
    )?;
    assert_eq!(res["accepted_count"], 0);
    let rejected = res["rejected"].as_array().ok_or("rejected")?;
    assert_eq!(rejected.len(), 2);
    for rej in rejected {
        assert_eq!(rej["code"], "unstamped_command_forbidden");
    }
    Ok(())
}

#[test]
fn h22_t2m4_non_factory_cancel_work_and_carrier_refund_projection() -> TestResult {
    let mut server = McpServer::new();
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 4203,
            "map_id": "central_lake",
            "team_count": 2,
            "human_teams": [0],
            "enable_ai_opponents": false,
            "starting_credits": 80_000,
            "spawn_starting_units": false
        }),
    )?;
    let match_id = created["match_id"].as_str().ok_or("match_id")?.to_owned();

    // Spawn a NukeLauncher, AntiNukeLauncher (on land tiles), and AircraftCarrier (on DeepWater) for team 0.
    let spawn = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "respect_fog": false,
            "commands": [
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "nuke_launcher", "x": 14.0, "y": 14.0 },
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "anti_nuke_defense", "x": 20.0, "y": 14.0 },
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "carrier", "x": 65.0, "y": 65.0 }
            ]
        }),
    )?;
    assert_eq!(spawn["accepted_count"], 3);
    let after_spawn = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 2, "stop_on_winner": false }),
    )?;
    let state = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id, "respect_fog": false }),
    )?;
    let units = state["units"].as_array().ok_or("units")?;
    let nuke_id = units
        .iter()
        .find(|u| u["code_name"] == "core:nuke_launcher")
        .ok_or("nuke")?["id"]
        .clone();
    let anti_id = units
        .iter()
        .find(|u| u["code_name"] == "core:anti_nuke_defense")
        .ok_or("anti_nuke")?["id"]
        .clone();
    let carrier_id = units
        .iter()
        .find(|u| u["code_name"] == "core:carrier")
        .ok_or("carrier")?["id"]
        .clone();

    // 1. Non-factory same-tick queue_nuke + cancel_work_action AND queue_anti_nuke + cancel_queue.
    let before_credits = after_spawn["team_credits"]["0"].as_i64().ok_or("credits")?;
    let non_factory = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "respect_fog": false,
            "commands": [
                { "type": "queue_nuke", "player": 0, "silo": nuke_id },
                { "type": "cancel_work_action", "player": 0, "unit": nuke_id, "action": "build_nuke" },
                { "type": "queue_anti_nuke", "player": 0, "launcher": anti_id },
                { "type": "cancel_queue", "player": 0, "factory": anti_id, "slot_index": 0 }
            ]
        }),
    )?;
    assert_eq!(
        non_factory["accepted_count"], 4,
        "non-factory cancel_work_action & cancel_queue must succeed: {non_factory}"
    );
    let after_nf = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 1, "stop_on_winner": false }),
    )?;
    // Full refund on both same-tick cancellations -> net credit delta from orders is 0 (only passive income if any).
    let after_nf_credits = after_nf["team_credits"]["0"].as_i64().ok_or("credits")?;
    assert!(
        after_nf_credits >= before_credits,
        "same-tick non-factory queue+cancel must fully refund: before={before_credits} after={after_nf_credits}"
    );

    // 2. Carrier T2-M4: queue Anti-Nuke (slot 0, $6,000) + Light Gunship (slot 1), then cancel slot 0.
    //    Verify Carrier slot 0 cancellation refunds $6,000 (not $250 Light Gunship cost).
    let c_before = after_nf_credits;
    let carrier_orders = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "respect_fog": false,
            "commands": [
                { "type": "queue_anti_nuke", "player": 0, "launcher": carrier_id },
                { "type": "queue_unit", "player": 0, "factory": carrier_id, "unit_type": "light_gunship" },
                { "type": "cancel_queue", "player": 0, "factory": carrier_id, "slot_index": 0 }
            ]
        }),
    )?;
    assert_eq!(
        carrier_orders["accepted_count"], 3,
        "carrier mixed work_queue cancel slot 0 must succeed: {carrier_orders}"
    );
    let after_carrier = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 1, "stop_on_winner": false }),
    )?;
    let c_after = after_carrier["team_credits"]["0"]
        .as_i64()
        .ok_or("credits")?;
    // Only the Light Gunship cost (~$250) should remain deducted, NOT $6,000 Anti-Nuke!
    assert!(
        c_before - c_after < 1_000,
        "canceling Carrier slot 0 (Anti-Nuke) must refund $6,000, leaving only LightGunship deducted (before={c_before}, after={c_after})"
    );
    Ok(())
}

#[test]
fn h22_m28_shorthand_schemas_and_inspect_state_wrecks_and_modular_fields() -> TestResult {
    assert_eq!(
        SHORTHAND_COMMAND_TYPES.len(),
        62,
        "expected exactly 62 MCP shorthands"
    );
    let expected_new = [
        "pickup_passenger",
        "cancel_work_action",
        "unload_transport_now",
        "cancel_unload_transport",
        "reclaim_target",
        "set_share_opt_out",
    ];
    for name in expected_new {
        assert!(
            SHORTHAND_COMMAND_TYPES.contains(&name),
            "SHORTHAND_COMMAND_TYPES missing '{name}'"
        );
    }

    let schema = issue_commands_item_schema();
    let one_of = schema["oneOf"].as_array().ok_or("oneOf")?;
    let schema_types: BTreeSet<&str> = one_of
        .iter()
        .filter_map(|entry| entry["properties"]["type"]["const"].as_str())
        .collect();
    for name in SHORTHAND_COMMAND_TYPES {
        assert!(
            schema_types.contains(name),
            "issue_commands JSON schema missing explicit oneOf entry for '{name}'"
        );
    }
    let schema_str = serde_json::to_string(&schema)?;
    assert!(
        schema_str.contains("ForcedDirect"),
        "schema must expose RoutePolicy::ForcedDirect"
    );
    for action_kw in [
        "build_interceptor",
        "toggle_anti_nuke",
        "cancel:<reclaim|build_interceptor|kind>",
    ] {
        assert!(
            schema_str.contains(action_kw),
            "ModularSlotAction schema must document '{action_kw}'"
        );
    }

    // Exercise set_share_opt_out, inspect_state fields (wrecks, is_deployed, unloading_active,
    // modular_slot_work, modular_slot_children), and reclaim_target.
    let mut server = McpServer::new();
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 4204,
            "map_id": "central_lake",
            "team_count": 2,
            "human_teams": [0],
            "enable_ai_opponents": false,
            "starting_credits": 50_000,
            "spawn_starting_units": false
        }),
    )?;
    let match_id = created["match_id"].as_str().ok_or("match_id")?.to_owned();
    let setup = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "respect_fog": false,
            "commands": [
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "builder", "x": 14.0, "y": 14.0 },
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "modular_spider", "x": 18.0, "y": 14.0 },
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "heavy_tank", "x": 16.0, "y": 16.0 },
                { "type": "set_share_opt_out", "player": 0, "opt_out": true }
            ]
        }),
    )?;
    assert_eq!(setup["accepted_count"], 4, "{setup}");
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 2, "stop_on_winner": false }),
    )?;
    let st = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id, "respect_fog": false }),
    )?;
    let units = st["units"].as_array().ok_or("units")?;
    let spider = units
        .iter()
        .find(|u| u["code_name"] == "core:modular_spider")
        .ok_or("spider")?;
    assert!(spider.get("is_deployed").is_some());
    assert!(spider.get("unloading_active").is_some());
    assert!(spider.get("modular_slot_work").is_some());
    assert!(spider.get("modular_slot_children").is_some());

    let tank_id = units
        .iter()
        .find(|u| u["code_name"] == "core:heavy_tank")
        .ok_or("tank")?["id"]
        .clone();
    let builder_id = units
        .iter()
        .find(|u| u["code_name"] == "core:builder")
        .ok_or("builder")?["id"]
        .clone();

    // Kill the HeavyTank via sandbox_destroy_unit to create a wreck, then verify `wrecks` in inspect_state
    // and issue `reclaim_target`.
    let _ = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "respect_fog": false,
            "commands": [
                { "type": "sandbox_destroy_unit", "unit": tank_id }
            ]
        }),
    )?;
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 2, "stop_on_winner": false }),
    )?;
    let st2 = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id, "respect_fog": false }),
    )?;
    let wrecks = st2["wrecks"].as_array().ok_or("wrecks array")?;
    assert!(
        !wrecks.is_empty(),
        "destroyed HeavyTank should leave a visible wreck"
    );
    let wreck_id = wrecks[0]["id"].clone();
    assert!(wreck_id.get("index").is_some() && wreck_id.get("generation").is_some());

    let reclaim = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "respect_fog": false,
            "commands": [
                { "type": "reclaim_target", "player": 0, "units": [builder_id], "target_wreck": wreck_id }
            ]
        }),
    )?;
    assert_eq!(
        reclaim["accepted_count"], 1,
        "reclaim_target must be accepted: {reclaim}"
    );
    Ok(())
}

#[test]
fn h24_bounded_issue_commands_and_event_delta_truncation() -> TestResult {
    let mut server = McpServer::new();
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 4205,
            "map_id": "central_lake",
            "team_count": 2,
            "human_teams": [0],
            "enable_ai_opponents": false,
            "spawn_starting_units": false
        }),
    )?;
    let match_id = created["match_id"].as_str().ok_or("match_id")?.to_owned();

    // 1. Batch exceeding MAX_COMMANDS_PER_BATCH returns JSON-RPC -32602.
    let over_batch: Vec<Value> = (0..=MAX_COMMANDS_PER_BATCH)
        .map(|_| json!({ "type": "set_share_opt_out", "player": 0, "opt_out": false }))
        .collect();
    let code = call_tool_expect_err(
        &mut server,
        "issue_commands",
        &json!({ "match_id": match_id, "respect_fog": false, "commands": over_batch }),
    )?;
    assert_eq!(code, -32602);

    // 2. Per-tick exceeding MAX_PENDING_COMMANDS_PER_TICK returns -32602.
    let batch_256: Vec<Value> = (0..256)
        .map(|_| json!({ "type": "set_share_opt_out", "tick": 50, "player": 0, "opt_out": false }))
        .collect();
    assert_eq!(
        call_tool(
            &mut server,
            "issue_commands",
            &json!({ "match_id": match_id, "respect_fog": false, "commands": batch_256 }),
        )?["accepted_count"],
        256
    );
    assert_eq!(
        call_tool(
            &mut server,
            "issue_commands",
            &json!({ "match_id": match_id, "respect_fog": false, "commands": batch_256 }),
        )?["accepted_count"],
        256
    );
    let one_more = call_tool_expect_err(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "respect_fog": false,
            "commands": [{ "type": "set_share_opt_out", "tick": 50, "player": 0, "opt_out": false }]
        }),
    )?;
    assert_eq!(MAX_PENDING_COMMANDS_PER_TICK, 512);
    assert_eq!(one_more, -32602);

    // 3. EventDeltaAccumulator caps per-category entries at MAX_EVENT_DELTA_PER_CATEGORY and sets
    //    `truncated: true` + `omitted_count > 0`.
    let created2 = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 4206,
            "map_id": "central_lake",
            "team_count": 2,
            "human_teams": [0],
            "enable_ai_opponents": false,
            "spawn_starting_units": false
        }),
    )?;
    let match_id2 = created2["match_id"].as_str().ok_or("match_id")?.to_owned();
    // Queue 5 ticks * 220 deferred invalid/spawn events = 1,100 > 1,024 spawns in one step_ticks.
    for tick in 1_u64..=5 {
        let cmds: Vec<Value> = (0..220)
            .map(|i| {
                json!({
                    "type": "sandbox_spawn_unit",
                    "tick": tick,
                    "team": 0,
                    "unit_type": "scout",
                    "x": 10.0 + f64::from(i % 20),
                    "y": 10.0 + f64::from(i / 20)
                })
            })
            .collect();
        let _ = call_tool(
            &mut server,
            "issue_commands",
            &json!({ "match_id": match_id2, "respect_fog": false, "commands": cmds }),
        )?;
    }
    let step = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id2, "ticks": 6, "respect_fog": false, "stop_on_winner": false }),
    )?;
    let events = &step["events"];
    let spawned = events["units_spawned"].as_array().ok_or("units_spawned")?;
    assert_eq!(spawned.len(), MAX_EVENT_DELTA_PER_CATEGORY);
    assert_eq!(events["truncated"], true);
    assert!(events["omitted_count"].as_u64().unwrap_or(0) >= 76);
    Ok(())
}

#[test]
fn m27_load_transport_rejects_unloading_active_and_m29_nuke_and_modular_checks() -> TestResult {
    let mut server = McpServer::new();
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 4207,
            "map_id": "central_lake",
            "team_count": 2,
            "human_teams": [0],
            "enable_ai_opponents": false,
            "starting_credits": 500,
            "spawn_starting_units": false
        }),
    )?;
    let match_id = created["match_id"].as_str().ok_or("match_id")?.to_owned();

    // Spawn Dropship + two LightTanks + ModularSpider + NukeLauncher on valid in-bounds land tiles.
    let spawn_m27 = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "respect_fog": false,
            "commands": [
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "dropship", "x": 10.0, "y": 10.0 },
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "tank", "x": 10.8, "y": 10.0 },
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "tank", "x": 12.5, "y": 10.0 },
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "modular_spider", "x": 15.0, "y": 10.0 },
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "nuke_launcher", "x": 2.0, "y": 2.0 }
            ]
        }),
    )?;
    assert_eq!(spawn_m27["accepted_count"], 5, "{spawn_m27}");
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 2, "stop_on_winner": false }),
    )?;
    let st = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id, "respect_fog": false }),
    )?;
    let units = st["units"].as_array().ok_or("units")?;
    let dropship_id = units
        .iter()
        .find(|u| u["code_name"] == "core:dropship")
        .ok_or("dropship")?["id"]
        .clone();
    let tanks: Vec<Value> = units
        .iter()
        .filter(|u| u["code_name"] == "core:tank")
        .map(|u| u["id"].clone())
        .collect();
    let spider_id = units
        .iter()
        .find(|u| u["code_name"] == "core:modular_spider")
        .ok_or("spider")?["id"]
        .clone();
    let nuke_id = units
        .iter()
        .find(|u| u["code_name"] == "core:nuke_launcher")
        .ok_or("nuke")?["id"]
        .clone();

    // [M-29] ModularSpider with only 500 credits cannot afford a slot module -> insufficient_credits.
    let mod_fail = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "respect_fog": false,
            "commands": [{
                "type": "modular_slot_action",
                "player": 0,
                "unit": spider_id,
                "slot_index": 0,
                "action": "install:laser_defense"
            }]
        }),
    )?;
    assert_eq!(mod_fail["accepted_count"], 0);
    assert_eq!(mod_fail["rejected"][0]["code"], "insufficient_credits");

    // [M-27] Load first tank, trigger unload_transport_now, then attempt loading second tank while unloading_active.
    let _ = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "respect_fog": false,
            "commands": [{
                "type": "load_transport",
                "player": 0,
                "transport": dropship_id,
                "units": [tanks[0]]
            }]
        }),
    )?;
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 120, "stop_on_winner": false }),
    )?;
    let unload_now = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "respect_fog": false,
            "commands": [{
                "type": "unload_transport_now",
                "player": 0,
                "transport": dropship_id
            }]
        }),
    )?;
    assert_eq!(unload_now["accepted_count"], 1, "{unload_now}");
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 1, "stop_on_winner": false }),
    )?;
    let st_unloading = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id, "respect_fog": false }),
    )?;
    let ds = st_unloading["units"]
        .as_array()
        .ok_or("units")?
        .iter()
        .find(|u| u["id"] == dropship_id)
        .ok_or("dropship")?;
    assert_eq!(
        ds["unloading_active"], true,
        "dropship must be actively unloading before testing boarding_unavailable: {ds}"
    );
    let board_rej = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "respect_fog": false,
            "commands": [{
                "type": "load_transport",
                "player": 0,
                "transport": dropship_id,
                "units": [tanks[1]]
            }]
        }),
    )?;
    assert_eq!(board_rej["accepted_count"], 0);
    assert_eq!(board_rej["rejected"][0]["code"], "boarding_unavailable");

    // [M-29] Build 1 nuke missile (grant credits + step), then verify:
    //   (a) out-of-bounds target near silo clamps into min_range -> rejected with `target_too_close`
    //   (b) valid target succeeds once, and a 2nd same-tick launch on the same 1-nuke silo rejects with `no_stored_nukes`.
    let grant_nuke = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "respect_fog": false,
            "commands": [
                { "type": "sandbox_grant_credits", "team": 0, "delta": 50_000 },
                { "type": "queue_nuke", "player": 0, "silo": nuke_id }
            ]
        }),
    )?;
    assert_eq!(grant_nuke["accepted_count"], 2, "{grant_nuke}");
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 5_000, "stop_on_winner": false }),
    )?;
    // Silo is at (2, 2):
    // - (-99999, -99999) exceeds max launch range -> `target_out_of_range`.
    // - (4, 4) is ~2.8 tiles < min launch range -> `target_too_close`.
    let range_rej = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "respect_fog": false,
            "commands": [
                {
                    "type": "launch_nuke",
                    "player": 0,
                    "silo": nuke_id,
                    "x": -99_999.0,
                    "y": -99_999.0
                },
                {
                    "type": "launch_nuke",
                    "player": 0,
                    "silo": nuke_id,
                    "x": 4.0,
                    "y": 4.0
                }
            ]
        }),
    )?;
    assert_eq!(
        range_rej["accepted_count"], 0,
        "out-of-range and too-close nuke launches must be rejected: {range_rej}"
    );
    assert_eq!(
        range_rej["rejected"][0]["code"], "target_out_of_range",
        "extreme OOB nuke launch must return target_out_of_range: {range_rej}"
    );
    assert_eq!(
        range_rej["rejected"][1]["code"], "target_too_close",
        "too-close nuke launch must return target_too_close: {range_rej}"
    );
    // Double-launch in same tick on 1-nuke silo: first accepted, second rejected with no_stored_nukes!
    let double_launch = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "respect_fog": false,
            "commands": [
                { "type": "launch_nuke", "player": 0, "silo": nuke_id, "x": 80.0, "y": 80.0 },
                { "type": "launch_nuke", "player": 0, "silo": nuke_id, "x": 80.0, "y": 80.0 }
            ]
        }),
    )?;
    assert_eq!(double_launch["accepted_count"], 1);
    assert_eq!(double_launch["rejected"].as_array().map_or(0, Vec::len), 1);
    assert_eq!(
        double_launch["rejected"][0]["code"], "no_stored_nukes",
        "second same-tick launch on 1-nuke silo must return no_stored_nukes: {double_launch}"
    );
    Ok(())
}

#[test]
fn m30_m31_h23_soak_rwr_verified_hook_errors_and_modded_tech_cap_roundtrip() -> TestResult {
    // 1. [M-30] Soak with verify_rwr=false reports rwr_verified == false.
    let cfg = SoakConfig {
        matches: 1,
        ticks: 30,
        base_seed: 9301,
        verify_rwr: false,
        ..SoakConfig::default()
    };
    let report = run_soak_suite(&cfg)?;
    assert!(!report.verify_rwr_enabled);
    assert!(!report.matches[0].rwr_verified);
    assert_eq!(report.budget_failures(false), Vec::<String>::new());

    // 2. [M-30] SoakSuiteReport::budget_failures fails when hook_errors > 0.
    let mut bad_report = report;
    bad_report.matches[0].hook_errors = 1;
    let failures = bad_report.budget_failures(false);
    assert!(
        failures.iter().any(|f| f.contains("Luau hook_errors")),
        "hook_errors > 0 must fail soak budgets: {failures:?}"
    );

    // 3. [M-31] & [H-23] Mod with tech_level_cap = 1 AND Luau hook resolving weapon/ability names
    //    via LuauModSink::from_pack, round-tripping through MCP save_match -> load_match -> verify_replay.
    let temp = TempDirGuard::new("mod_tech_cap")?;
    let mods_dir = temp.path().join("mods");
    let core_dir = workspace_root().join("mods/core");
    let probe_dir = mods_dir.join("tier1_probe");
    fs::create_dir_all(probe_dir.join("scripts"))?;
    fs::create_dir_all(probe_dir.join("data/game_modes"))?;
    fs::write(
        probe_dir.join("mod.toml"),
        r#"id = "tier1_probe"
name = "Tier 1 Probe"
version = "0.1.0"
runtime_scripts = ["scripts/probe.luau"]
"#,
    )?;
    fs::write(
        probe_dir.join("data/game_modes/game_modes.toml"),
        r#"[[game_modes]]
code_name = "tier1_only"
display_name = "Tier 1 Only"
description = "Caps tech level at T1"
allow_no_hq_start = false
is_sandbox = false
allow_nukes = true
experimental_wars = false
starting_credits = 4000
income_multiplier_pct = 100
fog_of_war = true
nukes_enabled = true
max_players = 10
tech_level_cap = 1
win_condition = "all_factories_and_builders"
"#,
    )?;
    fs::write(
        probe_dir.join("scripts/probe.luau"),
        r#"rw.state.checked = false
rw.on_tick(1, function(ctx, _ev)
    if not rw.state.checked then
        -- Verify weapon and ability IDs are wired via LuauModSink::from_pack
        local w = ctx:resolve_weapon("core:tank_cannon")
        local a = ctx:resolve_ability("core:gunship_blink")
        if w == nil or a == nil then
            error("missing weapon or ability registry lookup")
        end
        rw.state.checked = true
    end
end)
"#,
    )?;

    // Direct check of LuauModSink::from_pack weapon/ability resolution (copy core without symlinks).
    copy_dir_recursive(&core_dir, &mods_dir.join("core"))?;
    let pack = ModLoader::new()
        .load_directory(&mods_dir)
        .map_err(|e| format!("ModLoader failed: {e}"))?;
    let mut runtime = LuauRuntime::new(LuauRuntimeConfig {
        seed: 777,
        ..LuauRuntimeConfig::default()
    })
    .map_err(|e| format!("LuauRuntime::new failed: {e}"))?;
    let _ = runtime
        .load_mod_pack_isolated(&pack)
        .map_err(|e| format!("load_mod_pack_isolated failed: {e}"))?;
    let mut sink = LuauModSink::from_pack(runtime, &pack);
    let mut world = SimWorld::new(MatchConfig::default_skirmish(777, "industrial_flat"))?;
    for _ in 0..2 {
        let _ = world.step_with_hooks(&[], Some(&mut sink));
    }
    assert_eq!(
        sink.hook_error_count(),
        0,
        "LuauModSink::from_pack must wire weapon_ids_by_name and ability_ids_by_name"
    );
    assert!(
        sink.eval_bool("tier1_probe", "rw.state.checked == true")
            .map_err(|e| format!("eval_bool failed: {e}"))?,
        "Luau rw.on_tick hook must genuinely execute and resolve weapon + ability IDs"
    );

    // MCP end-to-end save_match -> load_match -> verify_replay with tech_level_cap = 1 mode.
    let mut server = McpServer::new();
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 777,
            "map_id": "central_lake",
            "mods_dir": mods_dir.to_string_lossy(),
            "game_mode": "tier1_probe:tier1_only",
            "team_count": 2,
            "human_teams": [0],
            "enable_ai_opponents": false,
            "spawn_starting_units": true
        }),
    )?;
    let mid = created["match_id"].as_str().ok_or("match_id")?.to_owned();
    let spawn_t1 = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "respect_fog": false,
            "commands": [
                { "type": "sandbox_grant_credits", "team": 0, "delta": 20_000 },
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "mech_factory_t1", "x": 16.0, "y": 14.0 },
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "land_factory_t2", "x": 20.0, "y": 14.0 }
            ]
        }),
    )?;
    assert_eq!(spawn_t1["accepted_count"], 3, "{spawn_t1}");
    let stepped = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": mid, "ticks": 30, "stop_on_winner": false }),
    )?;
    let pre_state = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": mid, "respect_fog": false }),
    )?;
    let pre_units = pre_state["units"].as_array().ok_or("units")?;
    let mech_fac_id = pre_units
        .iter()
        .find(|u| u["team"] == 0 && u["code_name"] == "core:mech_factory_t1")
        .ok_or("mech_factory_t1")?["id"]
        .clone();
    let land_fac_t2_id = pre_units
        .iter()
        .find(|u| u["team"] == 0 && u["code_name"] == "core:land_factory_t2")
        .ok_or("land_factory_t2")?["id"]
        .clone();
    // [H-23] Verify tech_level_cap = 1 actively rejects T2 upgrade and T2 production BEFORE save_match!
    let pre_cap_rej = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "respect_fog": false,
            "commands": [
                { "type": "upgrade_structure", "player": 0, "structure": mech_fac_id, "target_type": "mech_factory_t2" },
                { "type": "queue_unit", "player": 0, "factory": land_fac_t2_id, "unit_type": "plasma_tank" }
            ]
        }),
    )?;
    assert_eq!(pre_cap_rej["accepted_count"], 0, "{pre_cap_rej}");
    assert_eq!(pre_cap_rej["rejected"][0]["code"], "tech_level_capped");
    assert_eq!(pre_cap_rej["rejected"][1]["code"], "tech_level_capped");

    let save_path = temp.path().join("tier1.rws");
    let _ = call_tool(
        &mut server,
        "save_match",
        &json!({ "match_id": mid, "path": save_path.to_string_lossy() }),
    )?;
    let loaded = call_tool(
        &mut server,
        "load_match",
        &json!({
            "path": save_path.to_string_lossy(),
            "mods_dir": mods_dir.to_string_lossy()
        }),
    )?;
    assert_eq!(loaded["checksums"], stepped["checksums"]);
    let loaded_mid = loaded["match_id"].as_str().ok_or("loaded match_id")?;
    // [H-23] Verify tech_level_cap = 1 STILL rejects T2 upgrade and T2 production AFTER load_match!
    let post_cap_rej = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": loaded_mid,
            "respect_fog": false,
            "commands": [
                { "type": "upgrade_structure", "player": 0, "structure": mech_fac_id, "target_type": "mech_factory_t2" },
                { "type": "queue_unit", "player": 0, "factory": land_fac_t2_id, "unit_type": "plasma_tank" }
            ]
        }),
    )?;
    assert_eq!(post_cap_rej["accepted_count"], 0, "{post_cap_rej}");
    assert_eq!(post_cap_rej["rejected"][0]["code"], "tech_level_capped");
    assert_eq!(post_cap_rej["rejected"][1]["code"], "tech_level_capped");

    let verified = call_tool(
        &mut server,
        "verify_replay",
        &json!({ "match_id": loaded_mid }),
    )?;
    assert_eq!(verified["verified"], true);
    Ok(())
}

#[test]
fn l3_l10_l11_l12_render_mod_cli_ai_income_and_jsonrpc_fixes() -> TestResult {
    let temp = TempDirGuard::new("low_fixes")?;
    let mut server = McpServer::new();

    // [L-12] create_match schema team_count.minimum == 1.
    let tools = call_rpc(&mut server, "tools/list", &json!({}))?;
    let create_tool = tools["result"]["tools"]
        .as_array()
        .ok_or("tools")?
        .iter()
        .find(|t| t["name"] == "create_match")
        .ok_or("create_match tool")?;
    assert_eq!(
        create_tool["inputSchema"]["properties"]["team_count"]["minimum"],
        1
    );

    // [L-12] Explicit `"id": null` returns a JSON-RPC response; missing `id` (notification) returns nothing.
    let mut out_null = Vec::new();
    server.serve_stdio(
        std::io::Cursor::new(
            b"{\"jsonrpc\":\"2.0\",\"id\":null,\"method\":\"tools/list\",\"params\":{}}\n",
        ),
        &mut out_null,
    )?;
    let null_resp: Value = serde_json::from_str(String::from_utf8(out_null)?.trim())?;
    assert!(null_resp.get("id").is_some() && null_resp["id"].is_null());
    assert!(null_resp.get("result").is_some());

    let mut out_notif = Vec::new();
    server.serve_stdio(
        std::io::Cursor::new(b"{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n"),
        &mut out_notif,
    )?;
    assert!(
        out_notif.is_empty(),
        "notification without id must not emit a response"
    );

    // [L-11] create_match(enable_ai_opponents: false, ai_difficulty: "Hard") -> save -> load keeps 100% income.
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 4211,
            "map_id": "central_lake",
            "team_count": 2,
            "human_teams": [0],
            "enable_ai_opponents": false,
            "ai_difficulty": "Hard",
            "spawn_starting_units": true
        }),
    )?;
    let mid = created["match_id"].as_str().ok_or("match_id")?.to_owned();
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": mid, "ticks": 10, "stop_on_winner": false }),
    )?;
    let pre_income_state = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": mid, "respect_fog": false }),
    )?;
    assert_eq!(
        pre_income_state["players"][1]["income_multiplier_pct"], 100,
        "AI-disabled match must keep 100% income multiplier before save: {}",
        pre_income_state["players"]
    );
    assert_eq!(
        pre_income_state["economy"][1]["income_per_sec"], 27,
        "AI-disabled match must have 27/s CC income (100%, not Hard 140%) before save: {}",
        pre_income_state["economy"]
    );
    let save_path = temp.path().join("no_ai_hard.rws");
    let _ = call_tool(
        &mut server,
        "save_match",
        &json!({ "match_id": mid, "path": save_path.to_string_lossy() }),
    )?;
    let loaded = call_tool(
        &mut server,
        "load_match",
        &json!({
            "path": save_path.to_string_lossy(),
            "enable_ai_opponents": false
        }),
    )?;
    assert_eq!(loaded["tick"], 11);
    let loaded_mid = loaded["match_id"].as_str().ok_or("loaded match_id")?;
    let post_income_state = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": loaded_mid, "respect_fog": false }),
    )?;
    assert_eq!(
        post_income_state["players"][1]["income_multiplier_pct"], 100,
        "AI-disabled match must keep 100% income multiplier after load: {}",
        post_income_state["players"]
    );
    assert_eq!(
        post_income_state["economy"][1]["income_per_sec"], 27,
        "AI-disabled match must keep 27/s CC income after load: {}",
        post_income_state["economy"]
    );

    // [L-3] & [L-12] render_frame atomic write + no png_base64 duplication when include_image_content: true.
    let png_path = temp.path().join("frame.png");
    let raw_img = call_tool_raw(
        &mut server,
        "render_frame",
        &json!({
            "match_id": mid,
            "output_path": png_path.to_string_lossy(),
            "include_image_content": true,
            "width": 128,
            "height": 128
        }),
    )?;
    assert!(png_path.is_file());
    assert!(
        raw_img["structuredContent"].get("png_base64").is_none(),
        "structuredContent must omit png_base64 when include_image_content is true"
    );
    assert!(
        raw_img["content"]
            .as_array()
            .is_some_and(|arr| arr.iter().any(|c| c["type"] == "image")),
        "content must include the MCP image block"
    );

    let raw_no_img = call_tool_raw(
        &mut server,
        "render_frame",
        &json!({
            "match_id": mid,
            "include_image_content": false,
            "width": 128,
            "height": 128
        }),
    )?;
    assert!(raw_no_img["structuredContent"]["png_base64"].is_string());

    // [L-10] run_mod_check honors `--core-mods-dir` pointing to a multi-mod directory (e.g. `mods/`).
    let sample_mod = temp.path().join("sample_mod");
    let _ = run_mod_init(&sample_mod, Some("sample_mod"))?;
    let check_report = run_mod_check(&sample_mod, Some(&workspace_root().join("mods")));
    assert!(
        check_report.valid,
        "mod-check must honor multi-mod core directory: {check_report:?}"
    );

    // [L-12] CLI `--ticks 5 --full` keeps `--ticks 5` instead of overwriting it with 108,000.
    let bin = env!("CARGO_BIN_EXE_rw-headless");
    let out = Command::new(bin)
        .args([
            "--soak",
            "--matches",
            "1",
            "--ticks",
            "5",
            "--full",
            "--seed",
            "42",
        ])
        .output()?;
    assert!(
        out.status.success(),
        "soak with --ticks 5 --full failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("1 match(es) x 5 ticks"),
        "explicit --matches 1 --ticks 5 must not be overwritten by trailing --full; stdout={stdout}"
    );

    let _ = (
        PlayerId(0),
        TeamId(0),
        UnitId {
            index: 0,
            generation: 1,
        },
    );
    Ok(())
}

#[test]
fn mcp_survival_create_inspect_step_save_load_verify() -> TestResult {
    let temp = TempDirGuard::new("mcp_survival")?;
    let mut server = McpServer::new();

    // Solo defender (team_count == 1) in survival mode with modern waves.
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 4242,
            "map_id": "dual_ridge",
            "game_mode": "survival",
            "team_count": 1,
            "human_teams": [0],
            "enable_ai_opponents": false,
            "survival_classic_waves": false,
            "survival_difficulty": 0
        }),
    )?;
    let mid = created["match_id"].as_str().ok_or("match_id")?.to_owned();
    let st0 = call_tool(&mut server, "inspect_state", &json!({ "match_id": mid }))?;
    assert_eq!(st0["game_mode"], "survival");
    assert_eq!(st0["survival"]["wave_number"], 0);
    assert_eq!(st0["survival"]["classic_waves"], false);
    assert_eq!(st0["survival"]["difficulty"], 0);
    assert!(st0["survival"]["spawn_point_count"].as_u64().unwrap_or(0) >= 1);

    // Step across the initial 1,200-tick countdown so Wave 1 spawns.
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": mid, "ticks": 1205, "stop_on_winner": false }),
    )?;
    let st1 = call_tool(&mut server, "inspect_state", &json!({ "match_id": mid }))?;
    assert_eq!(st1["survival"]["wave_number"], 1);
    assert!(st1["survival"]["last_wave_summary"].is_string());

    // Save, reload, and verify deterministic replay bit-for-bit.
    let save_path = temp.path().join("survival_wave1.rws");
    let _ = call_tool(
        &mut server,
        "save_match",
        &json!({ "match_id": mid, "path": save_path.to_string_lossy() }),
    )?;
    let loaded = call_tool(
        &mut server,
        "load_match",
        &json!({
            "path": save_path.to_string_lossy()
        }),
    )?;
    assert_eq!(loaded["checksums"], st1["checksums"]);
    let verified = call_tool(
        &mut server,
        "verify_replay",
        &json!({ "match_id": loaded["match_id"] }),
    )?;
    assert_eq!(verified["verified"], true);
    Ok(())
}
