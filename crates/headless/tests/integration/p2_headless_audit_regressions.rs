//! Pass 2 headless/MCP/CLI audit regression tests (`P2AH-001`, `P2AH-005`..`P2AH-009`,
//! `P2AH-012`, `P2AH-031`..`P2AH-036`, `P2AH-058`, `P2AH-060`).

use std::collections::BTreeMap;
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use rw_headless::mcp_commands::{HeadlessCommand, validate_command_pre_execution};
use rw_headless::{
    McpServer, SHORTHAND_COMMAND_TYPES, SoakConfig, issue_commands_item_schema, run_mod_check,
    run_mod_init, run_soak_suite,
};
use rw_modding::ModLoader;
use rw_net::replay::ReplayCommand;
use rw_sim::{MapData, SimWorld};
use rw_types::{
    FogMode, MatchConfig, PlayerCommand, PlayerId, StampedCommand, TeamId, TerrainKind, UnitTypeId,
    Vec2Fx,
};
use serde_json::{Value, json};

type TestResult = Result<(), Box<dyn std::error::Error>>;

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Result<Self, std::io::Error> {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("rw_p2ah_reg_{tag}_{}_{seq}", std::process::id()));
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

fn workspace_root() -> PathBuf {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    manifest_dir
        .parent()
        .and_then(Path::parent)
        .map_or_else(|| manifest_dir.to_path_buf(), Path::to_path_buf)
}

fn core_mods_dir() -> String {
    workspace_root().join("mods").display().to_string()
}

fn stock_maps_dir() -> String {
    workspace_root().join("maps").display().to_string()
}

fn call_tool_raw(server: &mut McpServer, name: &str, arguments: &Value) -> Result<Value, String> {
    let req = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": { "name": name, "arguments": arguments }
    });
    let input = format!("{req}\n");
    let mut out = Vec::new();
    server
        .serve_stdio(Cursor::new(input.into_bytes()), &mut out)
        .map_err(|e| format!("serve_stdio failed for '{name}': {e}"))?;
    let text = String::from_utf8(out).map_err(|e| format!("utf8 error: {e}"))?;
    let line = text
        .lines()
        .next()
        .ok_or_else(|| format!("no response for tool '{name}'"))?;
    serde_json::from_str(line).map_err(|e| format!("invalid json response for '{name}': {e}"))
}

fn call_tool(server: &mut McpServer, name: &str, arguments: &Value) -> Result<Value, String> {
    let resp = call_tool_raw(server, name, arguments)?;
    if let Some(err) = resp.get("error") {
        return Err(format!("tool '{name}' RPC error: {err}"));
    }
    let result = &resp["result"];
    if result["isError"] != false {
        return Err(format!("tool '{name}' returned error: {result}"));
    }
    Ok(result["structuredContent"].clone())
}

fn call_tool_err_code(
    server: &mut McpServer,
    name: &str,
    arguments: &Value,
) -> Result<(i64, String), String> {
    let resp = call_tool_raw(server, name, arguments)?;
    let err = resp
        .get("error")
        .ok_or_else(|| format!("expected RPC error for '{name}', got {resp}"))?;
    let code = err["code"]
        .as_i64()
        .ok_or_else(|| format!("missing error code in {resp}"))?;
    let msg = err["message"].as_str().unwrap_or_default().to_owned();
    Ok((code, msg))
}

fn find_unit(state: &Value, team: u64, slug: &str) -> Result<Value, String> {
    state["units"]
        .as_array()
        .ok_or("units array")?
        .iter()
        .find(|u| {
            u["team"].as_u64() == Some(team)
                && u["code_name"]
                    .as_str()
                    .is_some_and(|c| c == slug || c.ends_with(&format!(":{slug}")))
        })
        .map(|u| u["id"].clone())
        .ok_or_else(|| format!("unit '{slug}' not found for team {team}"))
}

fn load_core_world(
    w: u16,
    h: u16,
    terrain: TerrainKind,
    fog_mode: FogMode,
) -> Result<SimWorld, String> {
    let pack = ModLoader::new()
        .load_directory(&workspace_root().join("mods"))
        .map_err(|e| format!("load core mods: {e}"))?;
    let mut map = MapData::flat_industrial(w, h);
    map.tiles.fill(terrain);
    let mut cfg = MatchConfig::default_skirmish(9001, "p2_flat");
    cfg.set_fog_mode(fog_mode);
    cfg.starting_credits = 100_000;
    cfg.nukes_enabled = true;
    Ok(SimWorld::with_world(
        map,
        Arc::new(pack.registry),
        9001,
        2,
        cfg,
    ))
}

fn uid_by_code(world: &SimWorld, code: &str) -> Result<UnitTypeId, String> {
    world
        .registry()
        .unit_by_code_name(code)
        .or_else(|| {
            world
                .registry()
                .units
                .iter()
                .find(|u| u.code_name.ends_with(&format!(":{code}")))
        })
        .map(|u| u.id)
        .ok_or_else(|| format!("missing unit code '{code}'"))
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end EnqueuePending ordering, empty-selection rejection, surrender suppression, and verify_replay test"
)]
fn p2ah001_enqueue_pending_live_vs_replay_ordering_empty_selection_and_surrender() -> TestResult {
    let mut server = McpServer::new();
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 4101,
            "map_id": "p2ah001_flat",
            "test_flat_map": true,
            "mods_dir": core_mods_dir(),
            "game_mode": "sandbox",
            "team_count": 2,
            "human_teams": [0],
            "enable_ai_opponents": true,
            "starting_credits": 50_000,
            "spawn_starting_units": true
        }),
    )?;
    let mid = created["match_id"].as_str().ok_or("match_id")?.to_owned();

    // 1. Spawn a factory and tank for player 0.
    let sp = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "commands": [
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "land_factory_t1", "x": 18.0, "y": 18.0 },
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "tank", "x": 22.0, "y": 18.0 }
            ]
        }),
    )?;
    assert_eq!(sp["accepted_count"], 2, "{sp}");
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": mid, "ticks": 1 }),
    )?;
    let st = call_tool(&mut server, "inspect_state", &json!({ "match_id": mid }))?;
    let tick = st["tick"].as_u64().ok_or("tick")?;
    let fac = find_unit(&st, 0, "land_factory_t1")?;
    let tank = find_unit(&st, 0, "tank")?;

    // 2. Empty selection in EnqueuePending MUST be rejected with -32602.
    let (code, _) = call_tool_err_code(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "commands": [{
                "EnqueuePending": {
                    "tick": tick,
                    "sequence": 100,
                    "player": 0,
                    "command": { "Stop": { "units": [] } }
                }
            }]
        }),
    )?;
    assert_eq!(
        code, -32602,
        "EnqueuePending empty selection must return -32602"
    );

    // 3. Submit mixed `[Stamped(Move), EnqueuePending(Stop)]` on current tick and
    // `[Stamped(SellStructure), EnqueuePending(QueueProduction)]` on `tick + 1`.
    // Live execution MUST execute EnqueuePending via `world.queue_command` (draining before
    // direct Stamped commands) so `verify_replay` matches 100% bit-identically.
    let mixed = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "commands": [
                {
                    "Stamped": {
                        "tick": tick,
                        "sequence": 201,
                        "player": 0,
                        "command": {
                            "Move": {
                                "order_id": 201,
                                "units": [tank],
                                "destination": { "x": 2_621_440, "y": 1_310_720 },
                                "policy": "Direct",
                                "queued": false
                            }
                        }
                    }
                },
                {
                    "EnqueuePending": {
                        "tick": tick,
                        "sequence": 202,
                        "player": 0,
                        "command": { "Stop": { "units": [tank, tank] } }
                    }
                },
                {
                    "Stamped": {
                        "tick": tick + 1,
                        "sequence": 203,
                        "player": 0,
                        "command": { "SellStructure": { "structure": fac } }
                    }
                },
                {
                    "EnqueuePending": {
                        "tick": tick + 1,
                        "sequence": 204,
                        "player": 0,
                        "command": { "QueueProduction": { "factory": fac, "unit_type": 2, "count": 1 } }
                    }
                }
            ]
        }),
    )?;
    assert_eq!(mixed["accepted_count"], 4, "{mixed}");
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": mid, "ticks": 3 }),
    )?;

    // 4. Surrender AI player 1 via EnqueuePending(Surrender) and advance ticks.
    let st2 = call_tool(&mut server, "inspect_state", &json!({ "match_id": mid }))?;
    let tick2 = st2["tick"].as_u64().ok_or("tick2")?;
    let surr = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "commands": [{
                "EnqueuePending": {
                    "tick": tick2,
                    "sequence": 300,
                    "player": 1,
                    "command": "Surrender"
                }
            }]
        }),
    )?;
    assert_eq!(surr["accepted_count"], 1, "{surr}");
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": mid, "ticks": 5, "stop_on_winner": false }),
    )?;

    let verified = call_tool(&mut server, "verify_replay", &json!({ "match_id": mid }))?;
    assert_eq!(
        verified["passed"], true,
        "P2AH-001: mixed Stamped + EnqueuePending + EnqueuePending(Surrender) must verify bit-identically: {verified}"
    );
    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "exercises UBA-001/UBA-002 shorthands, fog terrain oracle rejection, same-tick double blink, and replay parity"
)]
fn p2ah005_uba001_uba002_blink_from_slot_fog_oracle_cost_projection_and_shorthands() -> TestResult {
    // Verify all 4 new shorthands are synced across SHORTHAND_COMMAND_TYPES and schema.
    for name in [
        "attack_attachment",
        "blink_from_slot",
        "sandbox_brush",
        "sandbox_cycle_alliance",
    ] {
        assert!(
            SHORTHAND_COMMAND_TYPES.contains(&name),
            "SHORTHAND_COMMAND_TYPES missing '{name}'"
        );
    }
    let schema = issue_commands_item_schema();
    let one_of = schema["oneOf"].as_array().ok_or("oneOf")?;
    for name in [
        "attack_attachment",
        "blink_from_slot",
        "sandbox_brush",
        "sandbox_cycle_alliance",
    ] {
        assert!(
            one_of
                .iter()
                .any(|v| v["properties"]["type"]["const"] == name),
            "issue_commands_item_schema missing '{name}'"
        );
    }

    let mut server = McpServer::new();
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 4105,
            "map_id": "central_lake",
            "maps_dir": stock_maps_dir(),
            "mods_dir": core_mods_dir(),
            "game_mode": "sandbox",
            "fog_mode": "los",
            "team_count": 2,
            "human_teams": [0, 1],
            "enable_ai_opponents": false,
            "starting_credits": 200_000,
            "spawn_starting_units": false
        }),
    )?;
    let mid = created["match_id"].as_str().ok_or("match_id")?.to_owned();

    // Spawn player 0 modular spider and enemy player 1 modular spider with an installed gun turret.
    let sp = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "commands": [
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "modular_spider", "x": 16.0, "y": 16.0 },
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "tank", "x": 18.0, "y": 16.0 },
                { "type": "sandbox_spawn_unit", "team": 1, "unit_type": "modular_spider", "x": 22.0, "y": 16.0 }
            ]
        }),
    )?;
    assert_eq!(sp["accepted_count"], 3, "{sp}");
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": mid, "ticks": 1 }),
    )?;
    let st = call_tool(&mut server, "inspect_state", &json!({ "match_id": mid }))?;
    let spider0 = find_unit(&st, 0, "modular_spider")?;
    let tank0 = find_unit(&st, 0, "tank")?;
    let spider1 = find_unit(&st, 1, "modular_spider")?;

    // Install Blink on spider0 slot 0 and SmallGun on spider1 slot 0.
    let inst = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "commands": [
                { "type": "modular_slot_action", "player": 0, "spider": spider0, "slot_index": 0, "action": "install:blink" },
                { "type": "modular_slot_action", "player": 1, "spider": spider1, "slot_index": 0, "action": "install:small_gun" }
            ]
        }),
    )?;
    assert_eq!(inst["accepted_count"], 2, "{inst}");
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": mid, "ticks": 1 }),
    )?;

    // 1. Canonical slot >= 6 MUST be rejected with -32602 for both AttackAttachment & BlinkFromSlot.
    let cur_tick = call_tool(&mut server, "inspect_state", &json!({ "match_id": mid }))?["tick"]
        .as_u64()
        .ok_or("tick")?;
    for bad_cmd in [
        json!({
            "tick": cur_tick, "sequence": 1, "player": 0,
            "command": { "AttackAttachment": { "units": [tank0], "target": spider1, "slot": 6, "generation": 1, "queued": false } }
        }),
        json!({
            "tick": cur_tick, "sequence": 2, "player": 0,
            "command": { "BlinkFromSlot": { "spider": spider0, "slot": 6, "destination": { "x": 1_310_720, "y": 1_310_720 } } }
        }),
    ] {
        let (code, _) = call_tool_err_code(
            &mut server,
            "issue_commands",
            &json!({ "match_id": mid, "commands": [bad_cmd] }),
        )?;
        assert_eq!(code, -32602, "slot >= 6 must fail with -32602");
    }

    // 2. Fog terrain oracle check: BlinkFromSlot under respect_fog: true MUST reject unexplored
    // destinations identically with `unexplored_territory` (not passability check).
    let fog_probe = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "respect_fog": true,
            "commands": [
                { "type": "blink_from_slot", "player": 0, "spider": spider0, "slot": 0, "x": 40.0, "y": 40.0 }
            ]
        }),
    )?;
    assert_eq!(fog_probe["rejected_count"], 1, "{fog_probe}");
    assert_eq!(fog_probe["rejected"][0]["code"], "unexplored_territory");

    // 3. Same-tick double blink on same slot MUST reject the second blink!
    let double_blink = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "respect_fog": true,
            "commands": [
                { "type": "blink_from_slot", "player": 0, "spider": spider0, "slot": 0, "x": 18.0, "y": 18.0 },
                { "type": "blink_from_slot", "player": 0, "spider": spider0, "slot": 0, "x": 19.0, "y": 18.0 }
            ]
        }),
    )?;
    assert_eq!(double_blink["accepted_count"], 1, "{double_blink}");
    assert_eq!(double_blink["rejected_count"], 1, "{double_blink}");
    assert_eq!(double_blink["rejected"][0]["code"], "ability_unavailable");

    // 4. Exercise `attack_attachment` shorthand using visible enemy spider1's target_sockets!
    let st_fog = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": mid, "team": 0, "respect_fog": true }),
    )?;
    let enemy_u = st_fog["units"]
        .as_array()
        .ok_or("units")?
        .iter()
        .find(|u| u["id"] == spider1)
        .ok_or("enemy spider1 visible")?;
    let sock = enemy_u["target_sockets"]
        .as_array()
        .and_then(|a| a.first())
        .ok_or("enemy spider1 target_socket")?;
    let atk_att = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "respect_fog": true,
            "commands": [{
                "type": "attack_attachment",
                "player": 0,
                "units": [tank0],
                "target": spider1,
                "slot": sock["slot"],
                "generation": sock["generation"]
            }]
        }),
    )?;
    assert_eq!(atk_att["accepted_count"], 1, "{atk_att}");

    // 5. Exercise `sandbox_brush` and `sandbox_cycle_alliance` shorthands and verify_replay!
    let sb = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "commands": [
                { "type": "sandbox_brush", "x": 18.0, "y": 16.0, "tool": "Clone" },
                { "type": "sandbox_cycle_alliance", "player": 0 }
            ]
        }),
    )?;
    assert_eq!(sb["accepted_count"], 2, "{sb}");
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": mid, "ticks": 3 }),
    )?;
    let verified = call_tool(&mut server, "verify_replay", &json!({ "match_id": mid }))?;
    assert_eq!(verified["passed"], true, "{verified}");
    Ok(())
}

#[test]
fn p2ah006_dynamic_team_count_cycle_alliance_survival_and_scenario_ai() -> TestResult {
    let mut server = McpServer::new();
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 4106,
            "map_id": "p2ah006_flat",
            "test_flat_map": true,
            "mods_dir": core_mods_dir(),
            "game_mode": "sandbox",
            "team_count": 2,
            "human_teams": [0],
            "enable_ai_opponents": true,
            "spawn_starting_units": true
        }),
    )?;
    let mid = created["match_id"].as_str().ok_or("match_id")?.to_owned();

    // Cycle player 0 twice: team 0 -> 1 -> 2 (expanding SimWorld team_count to 3).
    let cyc = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "commands": [
                { "type": "sandbox_cycle_alliance", "player": 0 },
                { "type": "sandbox_cycle_alliance", "player": 0 },
                { "type": "sandbox_cycle_alliance", "target_player": 1 }
            ]
        }),
    )?;
    assert_eq!(cyc["accepted_count"], 3, "{cyc}");
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": mid, "ticks": 5 }),
    )?;

    // All perspective-checked tools MUST now accept `team: 2`!
    let st = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": mid, "team": 2, "respect_fog": true }),
    )?;
    assert_eq!(st["players"][0]["team_id"], 2, "{st}");
    let _ = call_tool(
        &mut server,
        "inspect_map",
        &json!({ "match_id": mid, "team": 2, "respect_fog": true }),
    )?;
    let _ = call_tool(
        &mut server,
        "suggest_build_tile",
        &json!({ "match_id": mid, "team": 2, "structure": "turret_t1" }),
    )?;
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": mid, "ticks": 2, "team": 2, "respect_fog": true }),
    )?;
    let _ = call_tool(
        &mut server,
        "render_frame",
        &json!({ "match_id": mid, "team": 2, "respect_fog": true, "width": 128, "height": 128, "include_image_content": false }),
    )?;

    // Survival map created with default game_mode must report dynamic team_count >= 2,
    // accept `inspect_state(team: 1)`, and verify_replay cleanly.
    let surv = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 4107,
            "map_id": "survival_surrounded",
            "maps_dir": stock_maps_dir(),
            "mods_dir": core_mods_dir(),
            "spawn_starting_units": true
        }),
    )?;
    let surv_id = surv["match_id"].as_str().ok_or("surv match_id")?.to_owned();
    assert!(
        surv["team_count"].as_u64().unwrap_or(0) >= 2,
        "survival_surrounded must report live world team_count >= 2: {surv}"
    );
    let _ = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": surv_id, "team": 1, "respect_fog": false }),
    )?;
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": surv_id, "ticks": 10 }),
    )?;
    let surv_ver = call_tool(
        &mut server,
        "verify_replay",
        &json!({ "match_id": surv_id }),
    )?;
    assert_eq!(surv_ver["passed"], true, "{surv_ver}");
    Ok(())
}

#[test]
fn p2ah007_save_load_preserves_pending_respect_fog_policy() -> TestResult {
    let tmp = TempDirGuard::new("p2ah007_save_fog")?;
    let save_path = tmp.path().join("fog_pending.rws");

    let mut server = McpServer::new();
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 4108,
            "map_id": "p2ah007_flat",
            "test_flat_map": true,
            "mods_dir": core_mods_dir(),
            "game_mode": "sandbox",
            "fog_mode": "los",
            "team_count": 2,
            "human_teams": [0, 1],
            "enable_ai_opponents": false,
            "spawn_starting_units": false
        }),
    )?;
    let mid = created["match_id"].as_str().ok_or("match_id")?.to_owned();

    // Spawn team 0 tank at (10,10) and fogged team 1 tank far away at (55,55).
    let _ = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "commands": [
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "tank", "x": 10.0, "y": 10.0 },
                { "type": "sandbox_spawn_unit", "team": 1, "unit_type": "tank", "x": 55.0, "y": 55.0 }
            ]
        }),
    )?;
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": mid, "ticks": 1 }),
    )?;
    let st = call_tool(&mut server, "inspect_state", &json!({ "match_id": mid }))?;
    let t0 = find_unit(&st, 0, "tank")?;
    let t1 = find_unit(&st, 1, "tank")?;
    let future_tick = st["tick"].as_u64().ok_or("tick")? + 5;

    // Schedule a future-tick attack_target against fogged enemy `t1` under `respect_fog: true`.
    let fut = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "respect_fog": true,
            "commands": [{
                "type": "attack_target",
                "tick": future_tick,
                "player": 0,
                "units": [t0],
                "target": t1
            }]
        }),
    )?;
    assert_eq!(fut["accepted_count"], 1, "{fut}");

    // Save and reload BEFORE `future_tick`.
    let _ = call_tool(
        &mut server,
        "save_match",
        &json!({ "match_id": mid, "path": save_path.display().to_string() }),
    )?;
    let loaded = call_tool(
        &mut server,
        "load_match",
        &json!({
            "path": save_path.display().to_string(),
            "mods_dir": core_mods_dir()
        }),
    )?;
    let mid2 = loaded["match_id"]
        .as_str()
        .ok_or("loaded match_id")?
        .to_owned();

    // Step past `future_tick` with omniscient observer (`respect_fog: false`):
    // restored pending command MUST STILL enforce its saved `respect_fog: true`, reject the fogged
    // target, and keep `reason` redacted (`null`)!
    let stepped = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": mid2, "ticks": 6, "respect_fog": false }),
    )?;
    let rej = stepped["events"]["commands_rejected"]
        .as_array()
        .ok_or("commands_rejected")?;
    assert_eq!(
        rej.len(),
        1,
        "restored pending fogged command must be rejected at dispatch: {stepped}"
    );
    assert_eq!(rej[0]["code"], "unknown_unit_id");
    assert!(
        rej[0]["reason"].is_null(),
        "restored respect_fog: true command must keep rejection reason redacted: {rej:?}"
    );
    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies same-tick LaunchNuke work-queue rollback, modular slot projection, cross-team rejection, and child runtime reset"
)]
fn p2ah008_p2ah031_p2ah034_same_tick_work_queue_and_modular_slot_projection() -> TestResult {
    let mut server = McpServer::new();
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 4109,
            "map_id": "p2ah008_flat",
            "test_flat_map": true,
            "mods_dir": core_mods_dir(),
            "game_mode": "sandbox",
            "fog_mode": "none",
            "nukes_enabled": true,
            "team_count": 2,
            "human_teams": [0, 1],
            "enable_ai_opponents": false,
            "starting_credits": 200_000,
            "spawn_starting_units": false
        }),
    )?;
    let mid = created["match_id"].as_str().ok_or("match_id")?.to_owned();

    let _ = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "commands": [
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "nuke_launcher", "x": 16.0, "y": 16.0 },
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "modular_spider", "x": 24.0, "y": 16.0 }
            ]
        }),
    )?;
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": mid, "ticks": 1 }),
    )?;
    let st = call_tool(&mut server, "inspect_state", &json!({ "match_id": mid }))?;
    let silo = find_unit(&st, 0, "nuke_launcher")?;
    let spider = find_unit(&st, 0, "modular_spider")?;

    // Stockpile 1 nuke on silo, then step 1 tick.
    let _ = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "commands": [{ "type": "sandbox_stockpile_ordnance", "unit": silo, "count": 1 }]
        }),
    )?;
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": mid, "ticks": 1 }),
    )?;

    // P2AH-008: Same-tick `[launch_nuke, cancel_queue(0), launch_nuke, cancel_work_action("launch_nuke"), launch_nuke]`
    // MUST all be accepted by Admission!
    let nuke_seq = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "commands": [
                { "type": "launch_nuke", "silo": silo, "x": 50.0, "y": 50.0 },
                { "type": "cancel_queue", "factory": silo, "slot_index": 0 },
                { "type": "launch_nuke", "silo": silo, "x": 50.0, "y": 50.0 },
                { "type": "cancel_work_action", "factory": silo, "action": "launch_nuke" },
                { "type": "launch_nuke", "silo": silo, "x": 50.0, "y": 50.0 }
            ]
        }),
    )?;
    assert_eq!(nuke_seq["accepted_count"], 5, "{nuke_seq}");

    // P2AH-008: Same-tick `[use_ability("modular_install_turret"), modular_slot_action("install:small_gun", slot_index: 0)]`
    // MUST reject the second install with `slot_occupied`.
    let mod_conflict = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "commands": [
                { "type": "use_ability", "unit": spider, "ability": "modular_install_turret" },
                { "type": "modular_slot_action", "spider": spider, "slot_index": 0, "action": "install:small_gun" }
            ]
        }),
    )?;
    assert_eq!(mod_conflict["accepted_count"], 1, "{mod_conflict}");
    assert_eq!(mod_conflict["rejected_count"], 1, "{mod_conflict}");
    assert_eq!(mod_conflict["rejected"][0]["code"], "slot_occupied");

    // P2AH-031: Cross-team `modular_slot_action` shorthand MUST return -32602 even when `respect_fog: false`.
    let (code, msg) = call_tool_err_code(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "respect_fog": false,
            "commands": [
                { "type": "modular_slot_action", "player": 0, "team": 1, "spider": spider, "slot_index": 1, "action": "install:small_gun" }
            ]
        }),
    )?;
    assert_eq!(
        code, -32602,
        "expected -32602 for cross-team modular_slot_action, got {msg}"
    );

    // P2AH-034: Same-tick `install:blink` -> `blink_from_slot` -> `cancel` resets child `queued_blink`
    // (and applies cancel cooldown cleanly in Admission).
    let reset_seq = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "commands": [
                { "type": "modular_slot_action", "spider": spider, "slot_index": 2, "action": "install:blink" },
                { "type": "blink_from_slot", "spider": spider, "slot": 2, "x": 28.0, "y": 16.0 },
                { "type": "modular_slot_action", "spider": spider, "slot_index": 2, "action": "cancel" },
                { "type": "blink_from_slot", "spider": spider, "slot": 2, "x": 28.0, "y": 16.0 }
            ]
        }),
    )?;
    assert_eq!(reset_seq["accepted_count"], 3, "{reset_seq}");
    assert_eq!(reset_seq["rejected_count"], 1, "{reset_seq}");
    assert_eq!(reset_seq["rejected"][0]["code"], "ability_unavailable");
    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies all 5 MCP-vs-sim admission parity fixes (CancelConstruction, CancelUpgrade, effective_unit_cap, cargo_policy, Nautilus)"
)]
fn p2ah009_sim_admission_parity_cancel_construction_upgrade_cap_cargo_and_nautilus() -> TestResult {
    // 1. `CancelConstruction` on an `under_construction` force_nano_build mobile unit (`experimental_spider`).
    let mut world = load_core_world(64, 64, TerrainKind::IndustrialFloor, FogMode::None)?;
    let exp_spider_ty = uid_by_code(&world, "experimental_spider")?;
    let spider = world
        .spawn_unit_for_player(PlayerId(0), exp_spider_ty, Vec2Fx::from_ints(20, 20))
        .ok_or("spawn experimental_spider")?;
    world.unit_mut(spider).ok_or("spider")?.under_construction = true;
    let mut credits = BTreeMap::new();
    let cancel_mobile_constr = validate_command_pre_execution(
        &world,
        world.tick(),
        &HeadlessCommand::Replay(ReplayCommand::Stamped(StampedCommand {
            tick: world.tick(),
            player: PlayerId(0),
            sequence: 1,
            command: PlayerCommand::CancelConstruction { structure: spider },
        })),
        false,
        &mut credits,
        false,
    );
    assert!(
        cancel_mobile_constr.is_ok(),
        "P2AH-009: CancelConstruction must be admitted on under_construction force-nano mobile unit: {cancel_mobile_constr:?}"
    );

    // 2. `CancelUpgrade` on a non-structure mobile unit with a queued upgrade.
    let tank_ty = uid_by_code(&world, "tank")?;
    let heavy_ty = uid_by_code(&world, "heavy_tank")?;
    let mob = world
        .spawn_unit_for_player(PlayerId(0), tank_ty, Vec2Fx::from_ints(24, 20))
        .ok_or("spawn tank")?;
    world.unit_mut(mob).ok_or("mob")?.upgrade = Some(rw_sim::UpgradeState {
        target_type: heavy_ty,
        paid_credits: 500,
        progress_ticks: 0,
        total_ticks: 100,
    });
    let cancel_mobile_upg = validate_command_pre_execution(
        &world,
        world.tick(),
        &HeadlessCommand::Replay(ReplayCommand::Stamped(StampedCommand {
            tick: world.tick(),
            player: PlayerId(0),
            sequence: 2,
            command: PlayerCommand::CancelUpgrade { structure: mob },
        })),
        false,
        &mut credits,
        false,
    );
    assert!(
        cancel_mobile_upg.is_ok(),
        "P2AH-009: CancelUpgrade must be admitted on mobile units with an active upgrade: {cancel_mobile_upg:?}"
    );

    // 3. `force_nano_build` placement with `unit_cap_per_team == 0` uses `effective_unit_cap()` (>= 1).
    let pack = ModLoader::new()
        .load_directory(&workspace_root().join("mods"))
        .map_err(|e| format!("core mods: {e}"))?;
    let mut cfg0 = MatchConfig::default_skirmish(9002, "cap0");
    cfg0.set_fog_mode(FogMode::None);
    cfg0.unit_cap_per_team = 0; // effective_unit_cap() == 1
    cfg0.starting_credits = 100_000;
    let mut w0 = SimWorld::with_world(
        MapData::flat_industrial(64, 64),
        Arc::new(pack.registry.clone()),
        9002,
        2,
        cfg0,
    );
    let eng_ty = uid_by_code(&w0, "combat_engineer")?;
    let nano_mobile_ty = w0
        .unit_profile(eng_ty)
        .can_force_nano_build
        .iter()
        .copied()
        .find(|&t| !w0.unit_profile(t).is_structure)
        .ok_or("combat_engineer must have a force_nano_build mobile unit")?;
    let eng = w0
        .spawn_unit_for_player(PlayerId(0), eng_ty, Vec2Fx::from_ints(20, 20))
        .ok_or("spawn combat_engineer")?;
    let diag = rw_headless::diagnose_build_placement(
        &w0,
        TeamId(0),
        nano_mobile_ty,
        rw_types::TilePos::new(22, 20),
        Some(eng),
        false,
    );
    assert!(
        diag.as_ref().is_err_and(|(_, msg)| msg.contains("/1)")),
        "P2AH-009: force_nano_build cap check must use effective_unit_cap() == 1, got {diag:?}"
    );

    // 4. `cargo_policy`-only transport (`transport_capacity == 0`, `traits.cargo_policy.capacity = Some(4)`)
    // is admitted by `UnloadTransport` and `CancelUnloadTransport`.
    let mut mod_reg = pack.registry.clone();
    let base_idx = mod_reg
        .units
        .iter()
        .position(|u| u.code_name == "core:tank")
        .ok_or("tank")?;
    let mut custom_carrier = mod_reg.units[base_idx].clone();
    custom_carrier.id = UnitTypeId(u16::try_from(mod_reg.units.len())?);
    custom_carrier.code_name = String::from("test:policy_carrier");
    custom_carrier.traits.transport_capacity = None;
    custom_carrier.traits.cargo_policy = Some(rw_types::CargoPolicyProto {
        capacity: Some(4),
        ..rw_types::CargoPolicyProto::default()
    });
    let policy_ty = custom_carrier.id;
    mod_reg.units.push(custom_carrier);
    let mut w_mod = SimWorld::with_world(
        MapData::flat_industrial(64, 64),
        Arc::new(mod_reg),
        9003,
        2,
        MatchConfig::default_skirmish(9003, "mod_carrier"),
    );
    let carrier = w_mod
        .spawn_unit_for_player(PlayerId(0), policy_ty, Vec2Fx::from_ints(20, 20))
        .ok_or("spawn policy carrier")?;
    w_mod.unit_mut(carrier).ok_or("carrier")?.unloading_active = true;
    let unload_ok = validate_command_pre_execution(
        &w_mod,
        w_mod.tick(),
        &HeadlessCommand::Replay(ReplayCommand::Stamped(StampedCommand {
            tick: w_mod.tick(),
            player: PlayerId(0),
            sequence: 1,
            command: PlayerCommand::UnloadTransport {
                transport: carrier,
                destination: Vec2Fx::from_ints(22, 20),
            },
        })),
        false,
        &mut credits,
        false,
    );
    assert!(
        unload_ok.is_ok(),
        "UnloadTransport failed for cargo_policy carrier: {unload_ok:?}"
    );
    let cancel_unload_ok = validate_command_pre_execution(
        &w_mod,
        w_mod.tick(),
        &HeadlessCommand::Replay(ReplayCommand::Stamped(StampedCommand {
            tick: w_mod.tick(),
            player: PlayerId(0),
            sequence: 2,
            command: PlayerCommand::CancelUnloadTransport {
                transports: vec![carrier],
            },
        })),
        false,
        &mut credits,
        false,
    );
    assert!(
        cancel_unload_ok.is_ok(),
        "CancelUnloadTransport failed for cargo_policy carrier: {cancel_unload_ok:?}"
    );

    // 5. Nautilus `unload_terrain_permits`: reject when Nautilus is in sub form (`laser_recharge` bit 31|30)
    // OR on dry land, and admit on surface DeepWater!
    let mut w_water = load_core_world(64, 64, TerrainKind::DeepWater, FogMode::None)?;
    let naut_ty = uid_by_code(&w_water, "nautilus")?;
    let naut = w_water
        .spawn_unit_for_player(PlayerId(0), naut_ty, Vec2Fx::from_ints(20, 20))
        .ok_or("spawn nautilus")?;
    let pass = w_water
        .spawn_unit_for_player(
            PlayerId(0),
            uid_by_code(&w_water, "tank")?,
            Vec2Fx::from_ints(20, 20),
        )
        .ok_or("spawn passenger")?;
    w_water.unit_mut(naut).ok_or("naut")?.passengers.push(pass);
    w_water.unit_mut(pass).ok_or("pass")?.transported_by = Some(naut);
    // Mark sub-form via laser_recharge bits (bit 31 | bit 30) while `is_submerged == false`!
    w_water.unit_mut(naut).ok_or("naut")?.laser_recharge = (1_u32 << 31) | (1_u32 << 30);
    w_water.unit_mut(naut).ok_or("naut")?.is_submerged = false;
    let sub_rej = validate_command_pre_execution(
        &w_water,
        w_water.tick(),
        &HeadlessCommand::Replay(ReplayCommand::Stamped(StampedCommand {
            tick: w_water.tick(),
            player: PlayerId(0),
            sequence: 1,
            command: PlayerCommand::UnloadTransportNow {
                transports: vec![naut],
            },
        })),
        false,
        &mut credits,
        false,
    );
    assert_eq!(
        sub_rej.err().map(|e| e.code),
        Some("boarding_unavailable"),
        "sub-form Nautilus must be rejected"
    );
    // Clear bit 30 (surface form on DeepWater) -> MUST succeed!
    w_water.unit_mut(naut).ok_or("naut")?.laser_recharge = 1_u32 << 31;
    let surf_ok = validate_command_pre_execution(
        &w_water,
        w_water.tick(),
        &HeadlessCommand::Replay(ReplayCommand::Stamped(StampedCommand {
            tick: w_water.tick(),
            player: PlayerId(0),
            sequence: 2,
            command: PlayerCommand::UnloadTransportNow {
                transports: vec![naut],
            },
        })),
        false,
        &mut credits,
        false,
    );
    assert!(
        surf_ok.is_ok(),
        "surface Nautilus on DeepWater must admit UnloadTransportNow: {surf_ok:?}"
    );
    Ok(())
}

#[test]
fn p2ah012_p2ah058_mod_cli_security_budgets_core_id_and_non_destructive_rollback() -> TestResult {
    let tmp = TempDirGuard::new("p2ah012_mod_cli")?;

    // 1. Fake `--core-mods-dir` whose mod.toml has id != "core" MUST fail.
    let fake_core = tmp.path().join("fake_core");
    fs::create_dir_all(&fake_core)?;
    fs::write(
        fake_core.join("mod.toml"),
        "id = \"not_core\"\nname = \"Fake\"\nversion = \"0.1.0\"\n",
    )?;
    let valid_mod = tmp.path().join("good_mod");
    let _ = run_mod_init(&valid_mod, Some("good_mod"))?;
    let fake_core_rep = run_mod_check(&valid_mod, Some(&fake_core));
    assert!(
        !fake_core_rep.valid,
        "fake core dir with id != 'core' must fail mod-check"
    );
    assert!(
        fake_core_rep
            .errors
            .iter()
            .any(|e| e.contains("instead of 'core'")),
        "expected manifest id error, got {:?}",
        fake_core_rep.errors
    );

    // 2. Oversized mod.toml (> 256 KiB) MUST fail before full read.
    let huge_toml_mod = tmp.path().join("huge_toml");
    fs::create_dir_all(&huge_toml_mod)?;
    fs::write(huge_toml_mod.join("mod.toml"), vec![b'#'; 300 * 1024])?;
    let huge_rep = run_mod_check(&huge_toml_mod, None);
    assert!(!huge_rep.valid);
    assert!(
        huge_rep
            .errors
            .iter()
            .any(|e| e.contains("exceeds maximum allowed size")),
        "expected oversized mod.toml rejection, got {:?}",
        huge_rep.errors
    );

    // 3. Oversized staged asset (> 16 MiB) MUST fail copy budget before copying.
    let huge_asset_mod = tmp.path().join("huge_asset");
    let _ = run_mod_init(&huge_asset_mod, Some("huge_asset"))?;
    {
        let f = fs::File::create(huge_asset_mod.join("blob.bin"))?;
        f.set_len(17 * 1024 * 1024)?;
    }
    let asset_rep = run_mod_check(&huge_asset_mod, None);
    assert!(!asset_rep.valid);
    assert!(
        asset_rep
            .errors
            .iter()
            .any(|e| e.contains("exceeds maximum file size")),
        "expected oversized asset rejection, got {:?}",
        asset_rep.errors
    );

    // 4. Multi-mod `run_mod_check` with local `core/mod.toml` MUST still reject an explicit invalid `--core-mods-dir`.
    let multi_dir = tmp.path().join("multi_with_local_core");
    fs::create_dir_all(multi_dir.join("core"))?;
    fs::write(
        multi_dir.join("core/mod.toml"),
        "id = \"core\"\nname = \"Core\"\nversion = \"1.0.0\"\n",
    )?;
    let bad_explicit = run_mod_check(&multi_dir, Some(&fake_core));
    assert!(
        !bad_explicit.valid,
        "explicit invalid --core-mods-dir must not be silently ignored when local core/mod.toml exists"
    );

    // 5. `run_mod_init` preserves pre-existing files on partial failure & rejects symlinks.
    let pre_dir = tmp.path().join("pre_existing");
    fs::create_dir_all(pre_dir.join("scripts"))?;
    let keep_file = pre_dir.join("scripts/init.luau");
    fs::write(&keep_file, "-- keep me")?;
    // Force a failure during init by creating a directory where `rusty_warfare.d.luau` belongs.
    fs::create_dir_all(pre_dir.join("rusty_warfare.d.luau"))?;
    let init_err = run_mod_init(&pre_dir, Some("pre_mod")).expect_err("must fail on collision");
    assert!(init_err.contains("is a directory"), "err={init_err}");
    assert_eq!(
        fs::read_to_string(&keep_file)?,
        "-- keep me",
        "P2AH-058: run_mod_init rollback must NOT delete pre-existing files"
    );
    assert!(
        !pre_dir.join("mod.toml").exists(),
        "newly created mod.toml should not remain after failed init"
    );

    #[cfg(unix)]
    {
        let sym_mod = tmp.path().join("sym_mod");
        fs::create_dir_all(&sym_mod)?;
        std::os::unix::fs::symlink(valid_mod.join("mod.toml"), sym_mod.join("mod.toml"))?;
        let sym_rep = run_mod_check(&sym_mod, None);
        assert!(!sym_rep.valid, "symlinked mod.toml must fail mod-check");
    }
    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies friendly target_sockets fog parity, scenario summary telemetry, and suggest_build_tile search beyond radius 36"
)]
fn p2ah032_p2ah033_telemetry_target_sockets_scenario_and_suggest_beyond_36() -> TestResult {
    let mut server = McpServer::new();
    // 1. Friendly spider `target_sockets` must match under respect_fog: true and false.
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 4132,
            "map_id": "p2ah032_flat",
            "test_flat_map": true,
            "mods_dir": core_mods_dir(),
            "game_mode": "sandbox",
            "fog_mode": "los",
            "team_count": 2,
            "starting_credits": 100_000,
            "spawn_starting_units": false
        }),
    )?;
    let mid = created["match_id"].as_str().ok_or("match_id")?.to_owned();
    let _ = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "commands": [{ "type": "sandbox_spawn_unit", "team": 0, "unit_type": "modular_spider", "x": 16.0, "y": 16.0 }]
        }),
    )?;
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": mid, "ticks": 1 }),
    )?;
    let st0 = call_tool(&mut server, "inspect_state", &json!({ "match_id": mid }))?;
    let sp0 = find_unit(&st0, 0, "modular_spider")?;
    let _ = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "commands": [{ "type": "modular_slot_action", "player": 0, "spider": sp0, "slot_index": 0, "action": "install:small_gun" }]
        }),
    )?;
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": mid, "ticks": 1 }),
    )?;

    let st_omni = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": mid, "team": 0, "respect_fog": false }),
    )?;
    let st_fog = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": mid, "team": 0, "respect_fog": true }),
    )?;
    let sockets_omni = &st_omni["units"][0]["target_sockets"];
    let sockets_fog = &st_fog["units"][0]["target_sockets"];
    assert_eq!(
        sockets_fog, sockets_omni,
        "P2AH-032: friendly target_sockets must match across respect_fog true/false"
    );
    assert_eq!(sockets_fog.as_array().map(Vec::len), Some(1));

    // 2. Scenario map `inspect_state` includes fog-safe `scenario` summary.
    let camp = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 4133,
            "map_id": "campaign_m01_dividing_river",
            "maps_dir": stock_maps_dir(),
            "mods_dir": core_mods_dir(),
            "spawn_starting_units": true
        }),
    )?;
    let camp_id = camp["match_id"].as_str().ok_or("camp match_id")?.to_owned();
    let camp_state = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": camp_id, "team": 0, "player": 0, "respect_fog": true }),
    )?;
    assert!(
        camp_state["scenario"].is_object(),
        "P2AH-032: campaign map inspect_state must expose scenario summary: {}",
        camp_state["scenario"]
    );
    assert!(camp_state["scenario"]["objectives_total"].is_u64());

    // 3. `suggest_build_tile` searches beyond 36 tiles on a large map (`central_lake` / `dual_ridge`).
    let large = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 4134,
            "map_id": "central_lake",
            "maps_dir": stock_maps_dir(),
            "mods_dir": core_mods_dir(),
            "fog_mode": "none",
            "spawn_starting_units": false
        }),
    )?;
    let large_id = large["match_id"]
        .as_str()
        .ok_or("large match_id")?
        .to_owned();
    let sug = call_tool(
        &mut server,
        "suggest_build_tile",
        &json!({
            "match_id": large_id,
            "team": 0,
            "structure": "sea_factory_t1",
            "near_tile_x": 0,
            "near_tile_y": 0,
            "max_suggestions": 4
        }),
    )?;
    assert!(
        sug["suggestion_count"].as_u64().unwrap_or(0) > 0,
        "P2AH-033: suggest_build_tile must find distant naval_factory tiles beyond radius 36: {sug}"
    );
    Ok(())
}

#[test]
fn p2ah035_p2ah036_maps_scenario_discovery_and_soak_ai_commander() -> TestResult {
    // 1. `discover_maps_dir_with` discovers a maps directory with `.tmx` only in `survival/`.
    let tmp = TempDirGuard::new("p2ah035_maps")?;
    let cwd = tmp.path().join("cwd");
    let surv_dir = cwd.join("maps").join("survival");
    fs::create_dir_all(&surv_dir)?;
    fs::write(surv_dir.join("only_survival.tmx"), "<map/>")?;
    let found = rw_headless::paths::discover_maps_dir_with(None, None, Some(&cwd), None, false);
    assert_eq!(
        found,
        Some(cwd.join("maps")),
        "P2AH-035: dir_has_tmx_file must scan non-symlink scenario subdirs"
    );

    // 2. `run_soak_suite` drives AiCommanders deterministically, lazily loads selected maps,
    // and reports `peak_unit_count > 0` with bit-exact `.rwr` verification.
    let soak = run_soak_suite(&SoakConfig {
        matches: 1,
        ticks: 240,
        base_seed: 4136,
        verify_rwr: true,
        maps_dir: Some(workspace_root().join("maps")),
        mods_dir: Some(workspace_root().join("mods")),
    })?;
    assert!(
        soak.deterministic_match,
        "soak must stay dual-world deterministic: {soak:?}"
    );
    assert!(soak.rwr_verified, "soak .rwr replay must verify: {soak:?}");
    assert_eq!(soak.hook_errors, 0, "soak Luau hook_errors must be 0");
    assert!(
        soak.matches[0].peak_unit_count > 0,
        "P2AH-036: soak must track positive peak_unit_count"
    );
    Ok(())
}
