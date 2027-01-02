//! Wave 18 Stage 18C Headless & MCP regression test suite:
//!
//! 1. `[Headless P1-12]` MCP `issue_commands` enforces `shared_control == false` on
//!    `modular_slot_action` (emits `PlayerCommand::ModularSlotAction` when no explicit cross-team
//!    override is present) AND rejects ally-owned units with `"not_owned"` across ALL unit-owning
//!    command validators without bogus `simulated_credits` deduction.
//! 2. `[Headless P2-5]` `step_ticks(stop_on_winner: true)` breaks early when
//!    `spawn_starting_units: false` once `SimWorld::is_match_over()` becomes `true`.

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

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies shared_control=false modular_slot_action isolation, comprehensive not_owned pre-validation, zero simulated_credits deduction, shared_control=true contrast, and replay verification"
)]
fn w18_p1_12_shared_control_false_enforces_modular_slot_action_and_not_owned_without_credit_deduction()
-> TestResult {
    let mut server = McpServer::new();

    // 1. Create 2v2 match (P0 + P1 on Team 0, P2 + P3 on Team 1) with `shared_control: false`.
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 18_112,
            // Team 1 has only a tank, so production-based victory would end setup on tick 1.
            "win_condition": "Annihilation",
            "map_id": "central_atoll",
            "mods_dir": core_mods_dir(),
            "team_count": 4,
            "alliances": [0, 0, 1, 1],
            "human_teams": [0, 1],
            "shared_control": false,
            "nukes_enabled": true,
            "starting_credits": 100_000,
            "spawn_starting_units": false
        }),
    )?;
    let match_id = created["match_id"].as_str().ok_or("match_id")?.to_owned();
    assert_eq!(created["shared_control"], false);

    // Find a valid deep-water tile and land tiles on central_atoll.
    let nmap = call_tool(&mut server, "inspect_map", &json!({ "match_id": match_id }))?;
    let rows = nmap["terrain_rows"].as_array().ok_or("terrain_rows")?;
    let mut deep_xy: Option<(f64, f64)> = None;
    let mut land_tiles: Vec<(i64, i64)> = Vec::new();
    for (y, row) in rows.iter().enumerate() {
        let s = row.as_str().unwrap_or("");
        for (x, ch) in s.chars().enumerate() {
            if ch == 'W' && deep_xy.is_none() {
                #[expect(clippy::cast_precision_loss, reason = "map coords <= 256")]
                let pt = (x as f64 + 0.5, y as f64 + 0.5);
                deep_xy = Some(pt);
            } else if ch == '.' && x > 6 && y > 6 {
                land_tiles.push((i64::try_from(x)?, i64::try_from(y)?));
            }
        }
    }
    let (dx, dy) = deep_xy.ok_or("no deep water tile on central_atoll")?;
    // Pick well-spaced land coordinates for spawning test fixtures.
    let mut picked: Vec<(i64, i64)> = Vec::new();
    for &(x, y) in &land_tiles {
        if picked
            .iter()
            .all(|&(px, py)| (px - x).abs().max((py - y).abs()) >= 4)
        {
            picked.push((x, y));
            if picked.len() >= 18 {
                break;
            }
        }
    }
    assert!(picked.len() >= 16, "need at least 16 spaced land tiles");
    let pt = |idx: usize| {
        #[expect(clippy::cast_precision_loss, reason = "map coords <= 256")]
        (picked[idx].0 as f64 + 0.5, picked[idx].1 as f64 + 0.5)
    };

    // Spawn P0-owned and P1-owned (allied Team 0!) units plus a Team 1 enemy tank.
    let mut spawn_cmds = vec![
        // P1 ally units on Team 0
        json!({ "type": "sandbox_spawn_unit", "team": 0, "owner": 1, "unit_type": "modular_spider", "x": pt(0).0, "y": pt(0).1 }),
        json!({ "type": "sandbox_spawn_unit", "team": 0, "owner": 1, "unit_type": "tank", "x": pt(1).0, "y": pt(1).1 }),
        json!({ "type": "sandbox_spawn_unit", "team": 0, "owner": 1, "unit_type": "builder", "x": pt(2).0, "y": pt(2).1 }),
        json!({ "type": "sandbox_spawn_unit", "team": 0, "owner": 1, "unit_type": "land_factory_t1", "x": pt(3).0, "y": pt(3).1 }),
        json!({ "type": "sandbox_spawn_unit", "team": 0, "owner": 1, "unit_type": "extractor_t1", "x": pt(4).0, "y": pt(4).1 }),
        json!({ "type": "sandbox_spawn_unit", "team": 0, "owner": 1, "unit_type": "extractor_reinforced", "x": pt(5).0, "y": pt(5).1 }),
        json!({ "type": "sandbox_spawn_unit", "team": 0, "owner": 1, "unit_type": "nuke_launcher", "x": pt(6).0, "y": pt(6).1 }),
        json!({ "type": "sandbox_spawn_unit", "team": 0, "owner": 1, "unit_type": "anti_nuke_defense", "x": pt(7).0, "y": pt(7).1 }),
        json!({ "type": "sandbox_spawn_unit", "team": 0, "owner": 1, "unit_type": "dropship", "x": pt(8).0, "y": pt(8).1 }),
        json!({ "type": "sandbox_spawn_unit", "team": 0, "owner": 1, "unit_type": "mobile_turret", "x": pt(9).0, "y": pt(9).1 }),
        json!({ "type": "sandbox_spawn_unit", "team": 0, "owner": 1, "unit_type": "attack_submarine", "x": dx, "y": dy }),
        // P0 own units on Team 0
        json!({ "type": "sandbox_spawn_unit", "team": 0, "owner": 0, "unit_type": "tank", "x": pt(10).0, "y": pt(10).1 }),
        json!({ "type": "sandbox_spawn_unit", "team": 0, "owner": 0, "unit_type": "builder", "x": pt(11).0, "y": pt(11).1 }),
        json!({ "type": "sandbox_spawn_unit", "team": 0, "owner": 0, "unit_type": "land_factory_t1", "x": pt(12).0, "y": pt(12).1 }),
        // Enemy target on Team 1
        json!({ "type": "sandbox_spawn_unit", "team": 1, "owner": 2, "unit_type": "tank", "x": pt(13).0, "y": pt(13).1 }),
    ];
    let seeded = call_tool(
        &mut server,
        "issue_commands",
        &json!({ "match_id": match_id, "commands": spawn_cmds }),
    )?;
    assert_eq!(seeded["accepted_count"], 15, "{seeded}");
    let opening = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 2 }),
    )?;

    assert_eq!(opening["tick"], 2);
    assert_eq!(opening["winner_team"], Value::Null);
    assert_eq!(opening["is_draw"], false);
    let st0 = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id }),
    )?;
    let p1_spider = find_unit_near(&st0, 0, "modular_spider", pt(0))?["id"].clone();
    let p1_tank = find_unit_near(&st0, 0, "tank", pt(1))?["id"].clone();
    let p1_builder = find_unit_near(&st0, 0, "builder", pt(2))?["id"].clone();
    let p1_fac = find_unit_near(&st0, 0, "land_factory_t1", pt(3))?["id"].clone();
    let p1_ext_t1 = find_unit_near(&st0, 0, "extractor_t1", pt(4))?["id"].clone();
    let p1_ext_reinf = find_unit_near(&st0, 0, "extractor_reinforced", pt(5))?["id"].clone();
    let p1_silo = find_unit_near(&st0, 0, "nuke_launcher", pt(6))?["id"].clone();
    let p1_anti = find_unit_near(&st0, 0, "anti_nuke_defense", pt(7))?["id"].clone();
    let p1_dropship = find_unit_near(&st0, 0, "dropship", pt(8))?["id"].clone();
    let p1_mt = find_unit_near(&st0, 0, "mobile_turret", pt(9))?["id"].clone();
    let p1_sub = find_unit_near(&st0, 0, "attack_submarine", (dx, dy))?["id"].clone();

    let p0_tank = find_unit_near(&st0, 0, "tank", pt(10))?["id"].clone();
    let p0_builder = find_unit_near(&st0, 0, "builder", pt(11))?["id"].clone();
    let p0_fac = find_unit_near(&st0, 0, "land_factory_t1", pt(12))?["id"].clone();
    let enemy_tank = find_unit_near(&st0, 1, "tank", pt(13))?["id"].clone();
    assert_ne!(p0_tank, p1_tank);
    assert_ne!(p0_builder, p1_builder);
    assert_ne!(p0_fac, p1_fac);

    // Let P1 install slot 0 on P1's own spider, stockpile 1 nuke on P1's silo, and queue 1 tank on P1's factory.
    let setup_p1 = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "modular_slot_action", "player": 1, "spider": p1_spider, "slot_index": 0, "action": "install:small_gun" },
                { "type": "sandbox_stockpile_ordnance", "unit": p1_silo, "count": 1 },
                { "type": "queue_unit", "player": 1, "factory": p1_fac, "unit_type": "tank", "count": 1 }
            ]
        }),
    )?;
    assert_eq!(setup_p1["accepted_count"], 3, "{setup_p1}");
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 2 }),
    )?;

    // 2. P0 attempts ALL unit-owning commands against P1's ally-owned units -> EVERY ONE MUST reject with "not_owned"!
    let (build_col, build_row) = picked[14];
    let ally_attacks = vec![
        json!({ "type": "modular_slot_action", "player": 0, "spider": p1_spider, "slot_index": 0, "action": "reclaim" }),
        json!({ "type": "modular_slot_action", "player": 0, "spider": p1_spider, "slot_index": 1, "action": "install:small_gun" }),
        json!({ "type": "move", "player": 0, "units": [p1_tank], "x": pt(15).0, "y": pt(15).1 }),
        json!({ "type": "attack_move", "player": 0, "units": [p1_tank], "x": pt(15).0, "y": pt(15).1 }),
        json!({ "type": "attack_target", "player": 0, "units": [p1_tank], "target": enemy_tank }),
        json!({ "type": "patrol", "player": 0, "units": [p1_tank], "x": pt(15).0, "y": pt(15).1 }),
        json!({ "type": "guard", "player": 0, "units": [p1_tank], "target": p0_tank }),
        json!({ "type": "stop", "player": 0, "units": [p1_tank] }),
        json!({ "type": "set_formation", "player": 0, "units": [p1_tank], "formation": "TanksFront" }),
        json!({ "type": "set_stance", "player": 0, "units": [p1_tank], "stance": "Defensive" }),
        json!({ "type": "move_squad", "player": 0, "units": [p1_tank], "x": pt(15).0, "y": pt(15).1 }),
        json!({ "type": "refine_route", "player": 0, "units": [p1_tank], "waypoints": [{ "x": pt(15).0, "y": pt(15).1 }] }),
        json!({ "type": "sell_structure", "player": 0, "structure": p1_fac }),
        json!({ "type": "queue_unit", "player": 0, "factory": p1_fac, "unit_type": "tank", "count": 1 }),
        json!({ "type": "cancel_queue", "player": 0, "factory": p1_fac, "slot_index": 0 }),
        json!({ "type": "set_rally", "player": 0, "factory": p1_fac, "x": pt(15).0, "y": pt(15).1 }),
        json!({ "type": "set_rally_mode", "player": 0, "factory": p1_fac, "x": pt(15).0, "y": pt(15).1, "mode": "AttackMove" }),
        json!({ "type": "set_rally_target", "player": 0, "factory": p1_fac, "target": p0_tank }),
        json!({ "type": "upgrade_structure", "player": 0, "structure": p1_ext_t1, "target_type": "extractor_t2" }),
        json!({ "type": "revert_structure", "player": 0, "structure": p1_ext_reinf }),
        json!({ "type": "use_ability", "player": 0, "unit": p1_mt, "ability": "deploy_fortify" }),
        json!({ "type": "queue_nuke", "player": 0, "silo": p1_silo, "count": 1 }),
        json!({ "type": "launch_nuke", "player": 0, "silo": p1_silo, "x": pt(13).0, "y": pt(13).1 }),
        json!({ "type": "queue_anti_nuke", "player": 0, "launcher": p1_anti, "count": 1 }),
        json!({ "type": "set_submerged", "player": 0, "units": [p1_sub], "submerged": true }),
        json!({ "type": "load_transport", "player": 0, "transport": p1_dropship, "units": [p1_tank] }),
        json!({ "type": "unload_transport", "player": 0, "transport": p1_dropship, "x": pt(15).0, "y": pt(15).1 }),
        json!({ "type": "build_structure", "player": 0, "builders": [p1_builder], "structure": "turret_t1", "tile_x": build_col, "tile_y": build_row }),
        json!({ "type": "repair", "player": 0, "builders": [p1_builder], "target": p0_tank }),
        json!({ "type": "reclaim", "player": 0, "builders": [p1_builder], "target": p1_fac }),
        json!({ "type": "reclaim", "player": 0, "builders": [p0_builder], "target": p1_fac }),
    ];
    let total_ally_cmds = ally_attacks.len();
    let rej_res = call_tool(
        &mut server,
        "issue_commands",
        &json!({ "match_id": match_id, "commands": ally_attacks }),
    )?;
    assert_eq!(
        rej_res["accepted_count"], 0,
        "ALL {total_ally_cmds} cross-owner commands under shared_control=false must be rejected: {rej_res}"
    );
    assert_eq!(rej_res["rejected_count"], total_ally_cmds, "{rej_res}");
    for entry in rej_res["rejected"].as_array().ok_or("rejected array")? {
        assert_eq!(
            entry["code"], "not_owned",
            "expected 'not_owned' rejection, got: {entry}"
        );
    }

    // Step and verify P1's spider slot 0 is STILL occupied (reclaim bypass is closed!).
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 2 }),
    )?;
    let st_after = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id }),
    )?;
    let p1_spider_after = find_unit_near(&st_after, 0, "modular_spider", pt(0))?;
    assert_eq!(
        p1_spider_after["modular_slots"][0]["occupied"], true,
        "P0 must NEVER reclaim P1's modular_spider slot under shared_control=false"
    );
    assert_eq!(
        p1_spider_after["modular_slots"][1]["occupied"], false,
        "P0 must NEVER install onto P1's modular_spider slot under shared_control=false"
    );

    // 3. Verify rejected ally commands NEVER deduct `simulated_credits` in a same-batch sequence!
    // The grant changes only the first active owner's wallet. Leave that
    // factory owner precisely enough for one tank.
    let drain_delta = 350
        - st_after["players"][0]["credits"]
            .as_i64()
            .ok_or("player 0 credits")?;
    let _ = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [{ "type": "sandbox_grant_credits", "team": 0, "delta": drain_delta }]
        }),
    )?;
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 1 }),
    )?;

    // Batch: 1st tries to queue tank on P1's ally factory (rejected "not_owned", MUST NOT deduct 350),
    //        2nd queues tank on P0's own factory (MUST be accepted!).
    let batch_res = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "queue_unit", "player": 0, "factory": p1_fac, "unit_type": "tank", "count": 1 },
                { "type": "queue_unit", "player": 0, "factory": p0_fac, "unit_type": "tank", "count": 1 }
            ]
        }),
    )?;
    assert_eq!(batch_res["rejected_count"], 1, "{batch_res}");
    assert_eq!(batch_res["rejected"][0]["code"], "not_owned");
    assert_eq!(
        batch_res["accepted_count"], 1,
        "own factory command after rejected ally command must succeed without bogus credit deduction: {batch_res}"
    );

    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 2 }),
    )?;
    let produced = call_tool(&mut server, "inspect_state", &json!({"match_id":match_id}))?;
    let own_factory = find_unit_near(&produced, 0, "land_factory_t1", pt(12))?;
    assert_eq!(own_factory["production_queue"][0]["code_name"], "core:tank");
    assert_eq!(produced["players"][0]["credits"], 0);
    let verified = call_tool(
        &mut server,
        "verify_replay",
        &json!({ "match_id": match_id }),
    )?;
    assert_eq!(verified["passed"], true, "{verified}");

    // 4. Contrast: with `shared_control: true`, P0 CAN issue `modular_slot_action` & `queue_unit` on P1's units!
    let shared_m = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 18_113,
            "test_flat_map": true, "map_id": "w18_shared_ok",
            "mods_dir": core_mods_dir(),
            "team_count": 4,
            "alliances": [0, 0, 1, 1],
            "human_teams": [0, 1],
            "shared_control": true,
            "starting_credits": 50_000,
            "spawn_starting_units": false
        }),
    )?;
    let shared_id = shared_m["match_id"].as_str().ok_or("shared_id")?.to_owned();
    spawn_cmds.clear();
    let _ = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": shared_id,
            "commands": [
                { "type": "sandbox_spawn_unit", "team": 0, "owner": 1, "unit_type": "modular_spider", "x": 18.0, "y": 18.0 },
                { "type": "sandbox_spawn_unit", "team": 0, "owner": 1, "unit_type": "land_factory_t1", "x": 24.0, "y": 18.0 }
            ]
        }),
    )?;
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": shared_id, "ticks": 2 }),
    )?;
    let st_sh = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": shared_id }),
    )?;
    let sh_spider = find_unit_near(&st_sh, 0, "modular_spider", (18.0, 18.0))?["id"].clone();
    let sh_fac = find_unit_near(&st_sh, 0, "land_factory_t1", (24.0, 18.0))?["id"].clone();
    let sh_ok = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": shared_id,
            "commands": [
                { "type": "modular_slot_action", "player": 0, "spider": sh_spider, "slot_index": 0, "action": "install:small_gun" },
                { "type": "queue_unit", "player": 0, "factory": sh_fac, "unit_type": "tank", "count": 1 }
            ]
        }),
    )?;
    assert_eq!(sh_ok["accepted_count"], 2, "{sh_ok}");
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": shared_id, "ticks": 2 }),
    )?;
    let sh_verify = call_tool(
        &mut server,
        "verify_replay",
        &json!({ "match_id": shared_id }),
    )?;
    assert_eq!(sh_verify["passed"], true, "{sh_verify}");
    Ok(())
}

#[test]
fn w18_p2_5_step_ticks_stop_on_winner_breaks_early_when_spawn_starting_units_false() -> TestResult {
    let mut server = McpServer::new();

    // Non-sandbox, default win_condition match with `spawn_starting_units: false`!
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 18_205,
            "test_flat_map": true, "map_id": "w18_stop_winner_arena",
            "mods_dir": core_mods_dir(),
            "team_count": 2,
            "spawn_starting_units": false
        }),
    )?;
    let match_id = created["match_id"].as_str().ok_or("match_id")?.to_owned();

    // Spawn forces for Team 0 and Team 1 on tick 0, step 1 tick so SimWorld observes both teams.
    let spawn = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "command_center", "x": 14.0, "y": 14.0 },
                { "type": "sandbox_spawn_unit", "team": 1, "unit_type": "command_center", "x": 46.0, "y": 46.0 }
            ]
        }),
    )?;
    assert_eq!(spawn["accepted_count"], 2, "{spawn}");
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 2, "stop_on_winner": true }),
    )?;

    // Team 1 surrenders -> SimWorld declares Team 0 winner; step_ticks(200, stop_on_winner: true) MUST stop early!
    let sur = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [{ "type": "surrender", "player": 1 }]
        }),
    )?;
    assert_eq!(sur["accepted_count"], 1, "{sur}");

    let stepped = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 200, "stop_on_winner": true }),
    )?;
    assert_eq!(
        stepped["stopped_early"], true,
        "step_ticks(stop_on_winner: true) must break early on world.is_match_over() even when spawn_starting_units=false: {stepped}"
    );
    assert_eq!(stepped["winner_team"], 0, "{stepped}");
    let advanced = stepped["ticks_advanced"].as_u64().ok_or("ticks_advanced")?;
    assert!(
        advanced < 10,
        "expected immediate early stop after surrender, got ticks_advanced={advanced}"
    );
    Ok(())
}
