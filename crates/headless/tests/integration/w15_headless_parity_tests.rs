//! Wave 15 headless parity regression tests.
//!
//! Verifies all Stage 15C `rw-headless` features end-to-end:
//! 1. `create_match` with `starting_units` presets (`three_engineers`, `three_engineers_no_cc`,
//!    `small_army`, `experimental_spider`), `starting_credits: 0`, and `revealed_map: true` under
//!    `fog_mode: "los"` (100% explored terrain while keeping enemy units fogged), plus
//!    `save_match`/`load_match` and `verify_replay` round-trip determinism.
//! 2. `modular_slot_action` (`install:<kind>`, `upgrade:<kind>`, `reclaim`) on `modular_spider`,
//!    `inspect_state` exposure of `kills`, `armour`, `energy`, `energy_max`, and `modular_slots`,
//!    and strict `respect_fog: true` redaction on visible enemies.
//! 3. `sandbox_set_freeze_ai` wired directly into `AiCommander::set_frozen(world.is_ai_frozen(team))`
//!    (freezing Team 1 Impossible AI to 0 actions and cleanly resuming once unfrozen).
//! 4. `set_stance` `"return_fire"` + `"guard_area"` + default `HoldPosition`, plus all remaining
//!    Wave 15 sandbox shorthands (`sandbox_set_invincible`, `sandbox_clone_at`,
//!    `sandbox_finish_queue_at`, `sandbox_set_unit_team_at`, `sandbox_drop_nuke`,
//!    `sandbox_kill_at`, `sandbox_delete_at`).

use std::error::Error;
use std::io::Cursor;
use std::path::{Path, PathBuf};

use rw_headless::McpServer;
use serde_json::{Value, json};

type TestResult<T = ()> = Result<T, Box<dyn Error>>;

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .map_or_else(|| PathBuf::from("."), Path::to_path_buf)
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
    server.serve_stdio(Cursor::new(input.as_bytes()), &mut out)?;
    let resp_str = String::from_utf8(out)?;
    Ok(serde_json::from_str(resp_str.trim())?)
}

fn call_tool(server: &mut McpServer, name: &str, arguments: &Value) -> TestResult<Value> {
    let resp = call_rpc(
        server,
        "tools/call",
        &json!({ "name": name, "arguments": arguments }),
    )?;
    if let Some(err) = resp.get("error") {
        return Err(format!("tool '{name}' returned RPC error: {err}").into());
    }
    Ok(resp["result"]["structuredContent"].clone())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end verification of starting_units presets, zero credits, revealed_map, save/load, and replay"
)]
fn w15_create_match_starting_units_zero_credits_revealed_map_and_save_load() -> TestResult {
    let root = workspace_root();
    let mods_dir = root.join("mods").display().to_string();
    let mut server = McpServer::new();

    // 1. `three_engineers` + `starting_credits: 0` + `revealed_map: true` under `fog_mode: "los"`.
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 15001,
            "map_id": "dual_ridge",
            "mods_dir": mods_dir,
            "starting_credits": 0,
            "starting_units": "three_engineers",
            "revealed_map": true,
            "fog_mode": "los"
        }),
    )?;
    let match_id = created["match_id"].as_str().ok_or("match_id")?.to_owned();
    assert_eq!(created["starting_units"], "three_engineers");
    assert_eq!(created["revealed_map"], true);
    assert_eq!(created["fog_mode"], "los");

    let state = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id, "team": 0, "respect_fog": true }),
    )?;
    assert_eq!(state["starting_units"], "three_engineers");
    assert_eq!(state["revealed_map"], true);

    // Zero starting credits preserved cleanly at tick 1 (before first 10-tick payout).
    let team0_econ = state["economy"]
        .as_array()
        .ok_or("economy")?
        .iter()
        .find(|e| e["team"] == 0)
        .ok_or("team 0 economy")?;
    assert_eq!(
        team0_econ["credits"], 0,
        "starting_credits: 0 must be honored without fallback"
    );

    // Team 0 must have 1 command_center + 3 combat_engineers (and Team 1 units hidden in Los fog!).
    let units = state["units"].as_array().ok_or("units")?;
    assert!(
        units.iter().all(|u| u["team"] == 0),
        "revealed_map under FogMode::Los must keep distant enemy units hidden: {units:?}"
    );
    let cc_count = units
        .iter()
        .filter(|u| {
            u["code_name"]
                .as_str()
                .is_some_and(|c| c.ends_with("command_center"))
        })
        .count();
    let eng_count = units
        .iter()
        .filter(|u| {
            u["code_name"]
                .as_str()
                .is_some_and(|c| c.ends_with("combat_engineer"))
        })
        .count();
    assert_eq!(cc_count, 1, "three_engineers must spawn 1 command_center");
    assert_eq!(
        eng_count, 3,
        "three_engineers must spawn 3 combat_engineers"
    );
    // Default stance in Wave 15 is HoldPosition (`onlyInRange`).
    assert!(
        units.iter().all(|u| u["stance"] == "HoldPosition"),
        "default unit stance must be HoldPosition: {units:?}"
    );

    // `revealed_map: true` marks 100% of terrain explored while active LoS remains localized.
    let fog0 = state["fog_visibility_pct"]
        .as_array()
        .ok_or("fog_visibility_pct")?
        .iter()
        .find(|f| f["team"] == 0)
        .ok_or("team 0 fog")?;
    let explored_pct = fog0["explored_pct"].as_f64().ok_or("explored_pct")?;
    let visible_pct = fog0["visible_pct"].as_f64().ok_or("visible_pct")?;
    assert!(
        (explored_pct - 100.0).abs() < 0.01,
        "revealed_map: true must mark 100% of tiles explored, got {explored_pct}"
    );
    assert!(
        visible_pct < 50.0,
        "FogMode::Los must keep active vision localized even with revealed_map, got {visible_pct}"
    );

    // Step, save_match, load_match, and verify_replay must all preserve starting_units & revealed_map!
    let stepped = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 30 }),
    )?;
    let expected_overall = stepped["checksums"]["overall"]
        .as_str()
        .ok_or("overall checksum")?
        .to_owned();

    let save_path =
        std::env::temp_dir().join(format!("rw_w15_save_roundtrip_{}.rws", std::process::id()));
    let saved = call_tool(
        &mut server,
        "save_match",
        &json!({
            "match_id": match_id,
            "path": save_path.display().to_string(),
            "save_name": "w15_three_engineers"
        }),
    )?;
    assert_eq!(saved["starting_units"], "three_engineers");
    assert_eq!(saved["revealed_map"], true);

    let loaded = call_tool(
        &mut server,
        "load_match",
        &json!({ "path": save_path.display().to_string() }),
    )?;
    assert_eq!(loaded["starting_units"], "three_engineers");
    assert_eq!(loaded["revealed_map"], true);
    assert_eq!(
        loaded["checksums"]["overall"],
        Value::String(expected_overall),
        "save_match -> load_match must restore bit-identical checksum"
    );
    let _ = std::fs::remove_file(&save_path);

    let replay_check = call_tool(
        &mut server,
        "verify_replay",
        &json!({ "match_id": match_id }),
    )?;
    assert_eq!(
        replay_check["passed"], true,
        "verify_replay must pass for three_engineers + revealed_map: {replay_check}"
    );

    // 2. Verify remaining starting_units presets (`three_engineers_no_cc`, `small_army`,
    //    `experimental_spider`, `modular_spider`, `flying_fortress`, `support_hovertank`).
    for (preset, expected_cc, expected_unit_suffix, expected_unit_count) in [
        ("three_engineers_no_cc", 0_usize, "combat_engineer", 3_usize),
        ("small_army", 1_usize, "heavy_tank", 3_usize),
        (
            "experimental_spider",
            0_usize,
            "experimental_spider",
            1_usize,
        ),
        ("modular_spider", 0_usize, "modular_spider", 1_usize),
        ("flying_fortress", 0_usize, "flying_fortress", 1_usize),
        ("support_hovertank", 0_usize, "support_hovertank", 1_usize),
    ] {
        let m = call_tool(
            &mut server,
            "create_match",
            &json!({
                "seed": 15002,
                "mods_dir": mods_dir,
                "starting_credits": 0,
                "starting_units": preset
            }),
        )?;
        assert_eq!(m["starting_units"], preset);
        let mid = m["match_id"].as_str().ok_or("match_id")?;
        let st = call_tool(
            &mut server,
            "inspect_state",
            &json!({ "match_id": mid, "respect_fog": false }),
        )?;
        let team0_units: Vec<&Value> = st["units"]
            .as_array()
            .ok_or("units")?
            .iter()
            .filter(|u| u["team"] == 0)
            .collect();
        let got_cc = team0_units
            .iter()
            .filter(|u| {
                u["code_name"]
                    .as_str()
                    .is_some_and(|c| c.ends_with("command_center"))
            })
            .count();
        let got_special = team0_units
            .iter()
            .filter(|u| {
                u["code_name"]
                    .as_str()
                    .is_some_and(|c| c.ends_with(expected_unit_suffix))
            })
            .count();
        assert_eq!(got_cc, expected_cc, "preset '{preset}' CC count mismatch");
        assert_eq!(
            got_special, expected_unit_count,
            "preset '{preset}' '{expected_unit_suffix}' count mismatch"
        );
    }

    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies modular_slot_action install/upgrade/reclaim, validation, and fog-safe inspect_state fields"
)]
fn w15_modular_slot_action_and_fog_safe_unit_state_fields() -> TestResult {
    let root = workspace_root();
    let mods_dir = root.join("mods").display().to_string();
    let mut server = McpServer::new();

    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 15010,
            "mods_dir": mods_dir,
            "fog_mode": "los",
            "starting_credits": 100_000,
            "spawn_starting_units": false
        }),
    )?;
    let match_id = created["match_id"].as_str().ok_or("match_id")?.to_owned();

    // Spawn Team 0 & Team 1 Modular Spiders within direct sight of each other.
    let spawn = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "modular_spider", "x": 20.0, "y": 20.0, "count": 1 },
                { "type": "sandbox_spawn_unit", "team": 1, "unit_type": "modular_spider", "x": 28.0, "y": 20.0, "count": 1 }
            ]
        }),
    )?;
    assert_eq!(spawn["accepted_count"], 2, "{spawn}");
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 4 }),
    )?;

    let omni = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id, "respect_fog": false }),
    )?;
    let omni_units = omni["units"].as_array().ok_or("units")?;
    let spider0_id = omni_units
        .iter()
        .find(|u| u["team"] == 0)
        .map(|u| u["id"].clone())
        .ok_or("spider0")?;
    let spider1_id = omni_units
        .iter()
        .find(|u| u["team"] == 1)
        .map(|u| u["id"].clone())
        .ok_or("spider1")?;

    // Install small_gun into slot 0 and fabricator into slot 1 on Team 0 spider, plus small_gun on Team 1 spider.
    let install_res = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "modular_slot_action", "player": 0, "spider": spider0_id, "slot_index": 0, "action": "install:small_gun" },
                { "type": "modular_slot_action", "player": 0, "spider": spider0_id, "slot_index": 1, "action": "install:fabricator" },
                { "type": "modular_slot_action", "player": 1, "spider": spider1_id, "slot_index": 0, "action": "install:small_gun" }
            ]
        }),
    )?;
    assert_eq!(install_res["accepted_count"], 3, "{install_res}");
    // Allow both 1,000-tick modular installs (small_gun + fabricator) to complete.
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 2005 }),
    )?;

    // Inspect from Team 0 with `respect_fog: true`!
    let fog_state = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id, "team": 0, "respect_fog": true }),
    )?;
    let fog_units = fog_state["units"].as_array().ok_or("fog units")?;
    let my_spider = fog_units
        .iter()
        .find(|u| u["team"] == 0)
        .ok_or("my_spider")?;
    let enemy_spider = fog_units
        .iter()
        .find(|u| u["team"] == 1)
        .ok_or("visible enemy_spider")?;

    // Friendly spider exposes `kills`, `armour`, `energy`, `energy_max`, and all 6 `modular_slots`!
    assert!(
        my_spider["kills"].is_u64(),
        "friendly kills must be exposed"
    );
    assert!(
        my_spider["armour"].is_i64(),
        "friendly armour must be exposed"
    );
    assert!(
        my_spider["energy"].is_f64(),
        "friendly energy must be exposed"
    );
    assert!(
        my_spider["energy_max"].is_f64(),
        "friendly energy_max must be exposed"
    );
    let my_slots = my_spider["modular_slots"]
        .as_array()
        .ok_or("modular_slots")?;
    assert_eq!(my_slots.len(), 6);
    assert_eq!(my_slots[0]["kind_slug"], "small_gun");
    assert_eq!(my_slots[0]["occupied"], true);
    assert!(my_slots[0]["max_hp"].as_i64().unwrap_or(0) > 0);
    assert_eq!(my_slots[1]["kind_slug"], "fabricator");
    assert_eq!(my_slots[1]["occupied"], true);
    assert_eq!(my_slots[2]["occupied"], false);

    // Visible enemy spider MUST redact private `kills`, `energy`, and `modular_slots` under `respect_fog: true`!
    assert!(
        enemy_spider["kills"].is_null(),
        "visible enemy kills must be redacted under respect_fog: {enemy_spider}"
    );
    assert!(
        enemy_spider["energy"].is_null(),
        "visible enemy energy must be redacted under respect_fog: {enemy_spider}"
    );
    assert_eq!(
        enemy_spider["modular_slots"]
            .as_array()
            .ok_or("enemy modular_slots")?
            .len(),
        0,
        "visible enemy modular_slots must be redacted under respect_fog: {enemy_spider}"
    );

    // Upgrade slot 0 (`small_gun` -> `small_gun_t2`) and reclaim slot 1 (`fabricator` -> 50% refund).
    let credits_before_reclaim = fog_state["economy"]
        .as_array()
        .ok_or("economy")?
        .iter()
        .find(|e| e["team"] == 0)
        .and_then(|e| e["credits"].as_i64())
        .ok_or("team 0 credits")?;
    let upg_and_reclaim = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "modular_slot_action", "player": 0, "spider": spider0_id, "slot_index": 0, "action": "upgrade:small_gun_t2" },
                { "type": "modular_slot_action", "player": 0, "spider": spider0_id, "slot_index": 1, "action": "reclaim" }
            ]
        }),
    )?;
    assert_eq!(upg_and_reclaim["accepted_count"], 2, "{upg_and_reclaim}");
    // Allow 960-tick upgrade (small_gun -> small_gun_t2) and 180-tick reclaim (fabricator) to complete.
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 1150 }),
    )?;

    let post_state = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id, "team": 0, "respect_fog": true }),
    )?;
    let post_spider = post_state["units"]
        .as_array()
        .ok_or("units")?
        .iter()
        .find(|u| u["team"] == 0)
        .ok_or("post_spider")?;
    let post_slots = post_spider["modular_slots"]
        .as_array()
        .ok_or("post modular_slots")?;
    assert_eq!(post_slots[0]["kind_slug"], "small_gun_t2");
    assert_eq!(post_slots[0]["occupied"], true);
    assert_eq!(post_slots[1]["kind_slug"], "empty");
    assert_eq!(post_slots[1]["occupied"], false);
    // Small Gun T2 upgrade costs $3,000; Fabricator ($3,000) reclaim refunds 50% (+$1,500) -> net delta = -$1,500 (+ any small passive ticks).
    let credits_after = post_state["economy"]
        .as_array()
        .ok_or("economy")?
        .iter()
        .find(|e| e["team"] == 0)
        .and_then(|e| e["credits"].as_i64())
        .ok_or("team 0 credits after")?;
    assert!(
        credits_after >= credits_before_reclaim - 1_500
            && credits_after <= credits_before_reclaim - 500,
        "expected upgrade (-$3000) + reclaim 50% (+$1500) = -$1500 net delta (+ fabricator passive ticks before reclaim completes), got before={credits_before_reclaim}, after={credits_after}"
    );

    // Invalid modular_slot_action diagnostics: upgrading an empty slot or enemy spider MUST reject cleanly!
    let bad = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "modular_slot_action", "player": 0, "spider": spider0_id, "slot_index": 2, "action": "upgrade:small_gun_t2" },
                { "type": "modular_slot_action", "player": 0, "spider": spider1_id, "slot_index": 0, "action": "reclaim" }
            ]
        }),
    )?;
    assert_eq!(bad["accepted_count"], 0, "{bad}");
    assert_eq!(bad["rejected_count"], 2, "{bad}");

    Ok(())
}

#[test]
fn w15_sandbox_set_freeze_ai_freezes_and_resumes_ai_commander() -> TestResult {
    let root = workspace_root();
    let mods_dir = root.join("mods").display().to_string();
    let mut server = McpServer::new();

    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 15020,
            "map_id": "dual_ridge",
            "mods_dir": mods_dir,
            "starting_credits": 12_000,
            "enable_ai_opponents": true,
            "ai_difficulty": "Impossible",
            "human_teams": [0]
        }),
    )?;
    let match_id = created["match_id"].as_str().ok_or("match_id")?.to_owned();

    // Freeze Team 1 AI right on tick 1 for 600 ticks.
    let freeze_res = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "sandbox_set_freeze_ai", "team": 1, "ticks": 600 }
            ]
        }),
    )?;
    assert_eq!(freeze_res["accepted_count"], 1, "{freeze_res}");

    // Step 240 ticks (4s — well past Impossible AI's 24-tick tactics & 60-tick econ loops!).
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 240 }),
    )?;
    let frozen_state = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id, "respect_fog": false }),
    )?;
    let frozen_t1_units: Vec<&Value> = frozen_state["units"]
        .as_array()
        .ok_or("units")?
        .iter()
        .filter(|u| u["team"] == 1)
        .collect();
    assert_eq!(
        frozen_t1_units.len(),
        2,
        "frozen Team 1 AI must NOT build structures or produce units (still 2 starting units): {frozen_t1_units:?}"
    );
    assert!(
        frozen_t1_units.iter().all(|u| u["is_idle"] == true),
        "frozen Team 1 AI units must remain idle: {frozen_t1_units:?}"
    );
    let frozen_t1_credits = frozen_state["economy"]
        .as_array()
        .ok_or("economy")?
        .iter()
        .find(|e| e["team"] == 1)
        .and_then(|e| e["credits"].as_i64())
        .ok_or("team 1 credits")?;
    assert!(
        frozen_t1_credits >= 12_000,
        "frozen Team 1 AI must spend 0 credits, got {frozen_t1_credits}"
    );

    // Unfreeze Team 1 AI via `frozen: false` alias (`ticks: 0`) and step 240 ticks -> AI must resume acting!
    let unfreeze_res = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "sandbox_set_freeze_ai", "team": 1, "frozen": false }
            ]
        }),
    )?;
    assert_eq!(unfreeze_res["accepted_count"], 1, "{unfreeze_res}");

    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 240 }),
    )?;
    let active_state = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id, "respect_fog": false }),
    )?;
    let active_t1_units: Vec<&Value> = active_state["units"]
        .as_array()
        .ok_or("units")?
        .iter()
        .filter(|u| u["team"] == 1)
        .collect();
    let any_busy_or_built = active_t1_units.len() > 2
        || active_t1_units.iter().any(|u| {
            u["is_idle"] == false || !u["production_queue"].as_array().is_none_or(Vec::is_empty)
        });
    assert!(
        any_busy_or_built,
        "unfrozen Team 1 Impossible AI must resume issuing build/production commands: {active_t1_units:?}"
    );

    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "smoke-tests return_fire/guard_area stances plus all remaining Wave 15 sandbox command shorthands"
)]
fn w15_return_fire_stance_and_all_new_sandbox_shorthands() -> TestResult {
    let root = workspace_root();
    let mods_dir = root.join("mods").display().to_string();
    let mut server = McpServer::new();

    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 15030,
            "mods_dir": mods_dir,
            "fog_mode": "none",
            "starting_credits": 20_000,
            "spawn_starting_units": false
        }),
    )?;
    let match_id = created["match_id"].as_str().ok_or("match_id")?.to_owned();

    // Spawn 2 Team 0 tanks + 1 Team 0 land_factory_t1.
    let _ = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "tank", "x": 14.0, "y": 14.0, "count": 1 },
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "tank", "x": 20.0, "y": 14.0, "count": 1 },
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "land_factory_t1", "x": 30.0, "y": 30.0, "count": 1 }
            ]
        }),
    )?;
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 2, "stop_on_winner": false }),
    )?;
    let st0 = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id, "respect_fog": false }),
    )?;
    let units0 = st0["units"].as_array().ok_or("units0")?;
    let tank_a = units0[0]["id"].clone();
    let tank_b = units0[1]["id"].clone();
    let factory = units0[2]["id"].clone();

    // 1. Stances: `return_fire` & `guard_area`, plus `queue_unit` + `sandbox_finish_queue_at`,
    //    plus `sandbox_clone_at`, plus `sandbox_set_unit_team_at`, plus `sandbox_set_invincible`.
    let batch1 = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "set_stance", "player": 0, "units": [tank_a], "stance": "return_fire" },
                { "type": "set_stance", "player": 0, "units": [tank_b], "stance": "guard_area" },
                { "type": "queue_unit", "player": 0, "factory": factory, "unit_type": "tank", "count": 1 },
                { "type": "sandbox_clone_at", "x": 14.0, "y": 14.0, "count": 2 },
                { "type": "sandbox_set_unit_team_at", "x": 20.0, "y": 14.0, "radius": 1.5, "new_team": 1 },
                { "type": "sandbox_set_invincible", "team": 0, "enabled": true }
            ]
        }),
    )?;
    assert_eq!(batch1["accepted_count"], 6, "{batch1}");
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 2, "stop_on_winner": false }),
    )?;

    // Finish the factory production queue immediately via `sandbox_finish_queue_at`.
    let finish_q = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "sandbox_finish_queue_at", "x": 30.0, "y": 30.0, "radius": 3.0 }
            ]
        }),
    )?;
    assert_eq!(finish_q["accepted_count"], 1, "{finish_q}");
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 2, "stop_on_winner": false }),
    )?;

    let st1 = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id, "respect_fog": false }),
    )?;
    let units1 = st1["units"].as_array().ok_or("units1")?;
    let u_a = units1.iter().find(|u| u["id"] == tank_a).ok_or("tank_a")?;
    let u_b = units1.iter().find(|u| u["id"] == tank_b).ok_or("tank_b")?;
    assert_eq!(u_a["stance"], "ReturnFire");
    assert_eq!(u_b["stance"], "Defensive");
    assert_eq!(
        u_b["team"], 1,
        "sandbox_set_unit_team_at must convert tank_b to team 1"
    );
    let fac_after = units1
        .iter()
        .find(|u| u["id"] == factory)
        .ok_or("factory")?;
    assert!(
        fac_after["production_queue"]
            .as_array()
            .is_some_and(Vec::is_empty),
        "sandbox_finish_queue_at must immediately complete factory queue"
    );
    // Total units: 3 original + 2 clones + 1 finished factory tank = 6!
    assert_eq!(
        units1.len(),
        6,
        "expected 3 original + 2 cloned + 1 finished-queue tank = 6 units: {units1:?}"
    );

    // 2. Drop a sandbox nuke at (14, 14): Team 0 is invincible so tank_a survives with full HP,
    //    while the nuke detonation event fires!
    let nuke_cmd = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "sandbox_drop_nuke", "x": 14.0, "y": 14.0, "team": 1 }
            ]
        }),
    )?;
    assert_eq!(nuke_cmd["accepted_count"], 1, "{nuke_cmd}");
    // NU008: sandbox_drop_nuke spawns a height-100 sourceless descending warhead.
    let nuke_step = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 120, "stop_on_winner": false }),
    )?;
    assert!(
        !nuke_step["events"]["nuke_detonations"]
            .as_array()
            .is_none_or(Vec::is_empty),
        "sandbox_drop_nuke must emit a nuke detonation event: {nuke_step}"
    );
    let st2 = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id, "respect_fog": false }),
    )?;
    let tank_a_after_nuke = st2["units"]
        .as_array()
        .ok_or("units2")?
        .iter()
        .find(|u| u["id"] == tank_a)
        .ok_or("invincible tank_a must survive nuke")?;
    assert_eq!(
        tank_a_after_nuke["hp"], tank_a_after_nuke["max_hp"],
        "sandbox_set_invincible must protect Team 0 from nuke damage"
    );

    // 3. `sandbox_kill_at` on Team 1 tank_b (spawns death event), and `sandbox_delete_at` on factory!
    let kill_and_del = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "sandbox_kill_at", "x": 20.0, "y": 14.0, "radius": 2.0 },
                { "type": "sandbox_delete_at", "x": 30.0, "y": 30.0, "radius": 2.0 }
            ]
        }),
    )?;
    assert_eq!(kill_and_del["accepted_count"], 2, "{kill_and_del}");
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 2, "stop_on_winner": false }),
    )?;
    let st3 = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id, "respect_fog": false }),
    )?;
    let units3 = st3["units"].as_array().ok_or("units3")?;
    assert!(
        !units3.iter().any(|u| u["id"] == tank_b),
        "sandbox_kill_at must kill Team 1 tank_b"
    );
    assert!(
        !units3.iter().any(|u| u["id"] == factory),
        "sandbox_delete_at must erase factory cleanly"
    );

    Ok(())
}
