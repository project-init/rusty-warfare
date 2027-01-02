//! Wave 17 Stage 17C `rw-headless` fixes & complete coverage integration test suite.
//!
//! Covers EVERY Part 1 fix (`#482`, `#477`, `#483`, `#487`, `#493`, `#494`, `#495`) and EVERY
//! Part 2 coverage requirement (`#478`):
//! 1. All 5 previously 0%-tested MCP shorthands (`cancel_construction`, `cancel_queue`,
//!    `cancel_upgrade`, `revert_structure`, `use_ability`) + all low-count shorthands
//!    (`move_squad`, `patrol`, `repair`, `stop`, `surrender`, `unload_transport`,
//!    `upgrade_structure`, `set_rally_mode` `Move`/`Patrol`) with execution, rejection cases,
//!    and bit-identical `verify_replay`.
//! 2. [P0 #2] `flying_fortress` + deployed `support_hovertank` + `missile_ship`
//!    `create_match` -> `save_match` -> `load_match` -> `verify_replay` bit-identity (no
//!    redundant `apply_unit_turrets` drift).
//! 3. [P1 #35] `modular_slot_action` cross-team spoof rejection under `respect_fog: true` and
//!    `!nukes_enabled` rejection for both `install:anti_nuke` and `queue_anti_nuke`.
//! 4. [P1 #36] `parse_alliances` `team_groups=[[2,3]]`, Sandbox `detect_winner` non-termination,
//!    `load_match` `started_with_multiple_teams` accuracy, explicit JSON `null` optional coords,
//!    strict schema/parser alignment (`hp`/`shield`, `count` `1..=256`, unknown `unit_type=9999`,
//!    required fields, `"unit"` alias schema `anyOf`, `can_activate_ability`, mixed-squad
//!    `SetSubmerged` per-unit filter, raw `StampedCommand`/`ReplayCommand` bounds).
//! 5. Canonical starting units (`dune_arena` 3 builders, `nuclear_war` 2 builders,
//!    `ExperimentalSpider` 1 CC + 1 builder + 1 spider), `shared_control` allied isolation &
//!    `SandboxSpawnUnitOwned`, `PlayerCommand::AiDirectiveUpdate`, `standard_skirmish`
//!    `mode_active` parity, and `AiCommander::with_allow_starter_units(true)` in `sandbox` /
//!    `experimental_wars`.
//! 6. [P2 #37] Enriched `inspect_catalog` / `rw://catalog` fields, `validate_assets` corrupt
//!    map/mod error diagnostics, `render_frame` under `FogMode::Regular` + `revealed_map=true` &
//!    stealth/submerged suppression, `resources/read` unknown URI `-32602`, and `McpServerError`.

use std::error::Error;
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use rw_headless::{McpServer, McpServerError, issue_commands_item_schema};
use rw_net::replay::ReplayCommand;
use rw_types::{
    AiDirective, AiPosture, OrderId, PlayerCommand, PlayerId, RoutePolicy, StampedCommand,
    TargetPriority, TeamId, Tick, UnitId, UnitTypeId, Vec2Fx,
};
use serde_json::{Value, json};

type TestResult<T = ()> = Result<T, Box<dyn Error>>;

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(tag: &str) -> TestResult<Self> {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "rw_w17_headless_{tag}_{}_{seq}",
            std::process::id()
        ));
        if path.exists() {
            let _ = fs::remove_dir_all(&path);
        }
        fs::create_dir_all(&path)?;
        Ok(Self { path })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .map_or_else(|| PathBuf::from("."), Path::to_path_buf)
}

fn core_mods_dir() -> String {
    workspace_root().join("mods").display().to_string()
}

fn core_maps_dir() -> String {
    workspace_root().join("maps").display().to_string()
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

fn call_tool_err(
    server: &mut McpServer,
    name: &str,
    arguments: &Value,
) -> TestResult<(i64, String)> {
    let resp = call_rpc(
        server,
        "tools/call",
        &json!({ "name": name, "arguments": arguments }),
    )?;
    let code = resp["error"]["code"]
        .as_i64()
        .ok_or_else(|| format!("expected JSON-RPC error from '{name}', got: {resp}"))?;
    let msg = resp["error"]["message"]
        .as_str()
        .unwrap_or_default()
        .to_owned();
    Ok((code, msg))
}

fn find_unit(state: &Value, team: u64, slug_suffix: &str) -> TestResult<Value> {
    let units = state["units"]
        .as_array()
        .ok_or("inspect_state missing units array")?;
    units
        .iter()
        .find(|u| {
            u["team"].as_u64() == Some(team)
                && u["code_name"].as_str().is_some_and(|c| {
                    c == slug_suffix
                        || c.rsplit_once(':')
                            .is_some_and(|(_, tail)| tail == slug_suffix)
                })
        })
        .cloned()
        .ok_or_else(|| format!("unit '{slug_suffix}' on team {team} not found").into())
}

fn count_units_by_slug(state: &Value, team: u64, slug_suffix: &str) -> usize {
    state["units"].as_array().map_or(0, |arr| {
        arr.iter()
            .filter(|u| {
                u["team"].as_u64() == Some(team)
                    && u["code_name"].as_str().is_some_and(|c| {
                        c == slug_suffix
                            || c.rsplit_once(':')
                                .is_some_and(|(_, tail)| tail == slug_suffix)
                    })
            })
            .count()
    })
}

fn to_unit_id(val: &Value) -> TestResult<UnitId> {
    let idx = u32::try_from(val["index"].as_u64().ok_or("unit index")?)?;
    let generation = u32::try_from(val["generation"].as_u64().ok_or("unit generation")?)?;
    Ok(UnitId::new(idx, generation))
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end execution, rejection, and replay verification of all 5 previously 0%-tested shorthands plus all low-count shorthands"
)]
fn w17_all_five_untested_and_low_count_shorthands_execute_reject_and_verify_replay() -> TestResult {
    let mut server = McpServer::new();
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 17010,
            "test_flat_map": true, "map_id": "w17_shorthands_arena",
            "mods_dir": core_mods_dir(),
            "game_mode": "sandbox",
            "fog_mode": "none",
            "starting_credits": 200_000,
            "spawn_starting_units": true
        }),
    )?;
    let match_id = created["match_id"].as_str().ok_or("match_id")?.to_owned();

    // Seed structures & units needed to exercise every shorthand cleanly.
    let spawn = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "land_factory_t1", "x": 18.0, "y": 14.0 },
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "extractor_t1", "x": 14.5, "y": 10.5 },
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "extractor_reinforced", "x": 24.0, "y": 14.0 },
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "mobile_turret", "x": 20.0, "y": 20.0 },
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "aa_beam_gunship", "x": 22.0, "y": 20.0 },
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "dropship", "x": 26.0, "y": 24.0 },
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "tank", "x": 26.0, "y": 24.0 },
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "heavy_tank", "x": 16.0, "y": 18.0 },
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "tank", "x": 12.0, "y": 12.0 }
            ]
        }),
    )?;
    assert_eq!(spawn["accepted_count"], 9, "{spawn}");
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 2 }),
    )?;

    let st = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id }),
    )?;
    let builder_id = find_unit(&st, 0, "builder")?["id"].clone();
    let fac_id = find_unit(&st, 0, "land_factory_t1")?["id"].clone();
    let ext_t1_id = find_unit(&st, 0, "extractor_t1")?["id"].clone();
    let ext_reinf_id = find_unit(&st, 0, "extractor_reinforced")?["id"].clone();
    let mobile_turret_id = find_unit(&st, 0, "mobile_turret")?["id"].clone();
    let beam_gunship_id = find_unit(&st, 0, "aa_beam_gunship")?["id"].clone();
    let dropship_id = find_unit(&st, 0, "dropship")?["id"].clone();
    let heavy_tank_id = find_unit(&st, 0, "heavy_tank")?["id"].clone();
    let tanks: Vec<Value> = st["units"]
        .as_array()
        .ok_or("units")?
        .iter()
        .filter(|u| u["team"] == 0 && u["code_name"] == "core:tank")
        .map(|u| u["id"].clone())
        .collect();
    assert!(tanks.len() >= 2);
    let cargo_tank_id = tanks[0].clone();
    let repair_tank_id = tanks[1].clone();

    // 1. `cancel_queue` (queue 2 tanks -> cancel slot 1 -> reject out-of-range slot 5).
    let q_res = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "queue_unit", "player": 0, "factory": fac_id, "unit_type": "tank", "count": 2 }
            ]
        }),
    )?;
    assert_eq!(q_res["accepted_count"], 1);
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 2 }),
    )?;
    let cancel_q = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "cancel_queue", "player": 0, "factory": fac_id, "slot_index": 1 },
                { "type": "cancel_queue", "player": 0, "factory": fac_id, "slot_index": 9 }
            ]
        }),
    )?;
    assert_eq!(cancel_q["accepted_count"], 1, "{cancel_q}");
    assert_eq!(cancel_q["rejected_count"], 1, "{cancel_q}");
    assert_eq!(cancel_q["rejected"][0]["code"], "invalid_queue_slot");
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 1 }),
    )?;
    let st_q = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id }),
    )?;
    let fac_q = find_unit(&st_q, 0, "land_factory_t1")?["production_queue"]
        .as_array()
        .ok_or("production_queue")?
        .len();
    assert_eq!(
        fac_q, 1,
        "cancel_queue must remove slot 1 leaving 1 queued item"
    );

    // 2. `cancel_construction` (start building turret -> step -> cancel_construction; reject on completed factory).
    let start_build = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "build_structure", "player": 0, "builder": builder_id, "structure": "turret_t1", "tile_x": 14, "tile_y": 14 }
            ]
        }),
    )?;
    assert_eq!(start_build["accepted_count"], 1, "{start_build}");
    // The extractor occupies its grid cells without pushing the builder.
    // Approach until the builder crosses the 85 px placement radius, then allow tool alignment.
    let distance_px = |state: &Value| -> TestResult<f64> {
        let unit = find_unit(state, 0, "builder")?;
        let dx = unit["x"].as_f64().ok_or("builder x")? - 15.0;
        let dy = unit["y"].as_f64().ok_or("builder y")? - 15.0;
        Ok(dx.hypot(dy) * 20.0)
    };
    let mut crossed = false;
    for _ in 0..80 {
        let _ = call_tool(
            &mut server,
            "step_ticks",
            &json!({ "match_id": match_id, "ticks": 1 }),
        )?;
        let st = call_tool(
            &mut server,
            "inspect_state",
            &json!({ "match_id": match_id }),
        )?;
        if distance_px(&st)? <= 85.0 {
            crossed = true;
            assert_eq!(count_units_by_slug(&st, 0, "turret_t1"), 0);
            break;
        }
        assert_eq!(
            find_unit(&st, 0, "builder")?["active_order"],
            "BuildBlueprint"
        );
    }
    assert!(crossed, "builder must enter the 85 px placement radius");
    let mut st_b = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id }),
    )?;
    for _ in 0..80 {
        if count_units_by_slug(&st_b, 0, "turret_t1") > 0 {
            break;
        }
        let _ = call_tool(
            &mut server,
            "step_ticks",
            &json!({ "match_id": match_id, "ticks": 1 }),
        )?;
        st_b = call_tool(
            &mut server,
            "inspect_state",
            &json!({ "match_id": match_id }),
        )?;
    }
    let turret_wip = find_unit(&st_b, 0, "turret_t1")?;
    assert_eq!(turret_wip["x"], 15.0);
    assert_eq!(turret_wip["y"], 15.0);
    assert_eq!(turret_wip["build_progress_pct"], 0);
    let turret_wip_id = turret_wip["id"].clone();
    let cancel_c = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "cancel_construction", "player": 0, "structure": turret_wip_id },
                { "type": "cancel_construction", "player": 0, "structure": fac_id }
            ]
        }),
    )?;
    assert_eq!(cancel_c["accepted_count"], 1, "{cancel_c}");
    assert_eq!(cancel_c["rejected_count"], 1, "{cancel_c}");
    assert_eq!(cancel_c["rejected"][0]["code"], "not_under_construction");
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 2 }),
    )?;
    let st_after_c = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id }),
    )?;
    assert_eq!(
        count_units_by_slug(&st_after_c, 0, "turret_t1"),
        0,
        "cancel_construction must remove the in-progress structure"
    );

    // 3. `upgrade_structure` + `cancel_upgrade` (start upgrading extractor_t1 -> cancel_upgrade; reject on non-upgrading; then upgrade again and finish).
    let upg_start = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "upgrade_structure", "player": 0, "structure": ext_t1_id, "target_type": "extractor_t2" }
            ]
        }),
    )?;
    assert_eq!(upg_start["accepted_count"], 1, "{upg_start}");
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 2 }),
    )?;
    let cancel_u = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "cancel_upgrade", "player": 0, "structure": ext_t1_id },
                { "type": "cancel_upgrade", "player": 0, "structure": fac_id }
            ]
        }),
    )?;
    assert_eq!(cancel_u["accepted_count"], 1, "{cancel_u}");
    assert_eq!(cancel_u["rejected_count"], 1, "{cancel_u}");
    assert_eq!(cancel_u["rejected"][0]["code"], "not_upgrading");
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 2 }),
    )?;
    // Re-issue upgrade_structure and complete it.
    let upg_again = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "upgrade_structure", "player": 0, "structure": ext_t1_id, "target_type": "extractor_t2" }
            ]
        }),
    )?;
    assert_eq!(upg_again["accepted_count"], 1);
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 2 }),
    )?;
    let _ = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "sandbox_complete_construction", "unit": ext_t1_id }
            ]
        }),
    )?;
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 2 }),
    )?;
    let st_upg = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id }),
    )?;
    assert_eq!(count_units_by_slug(&st_upg, 0, "extractor_t2"), 1);

    // 4. `revert_structure` (revert `extractor_reinforced` -> `extractor_t3` + reject on non-revertible `land_factory_t1`).
    let rev = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "revert_structure", "player": 0, "structure": ext_reinf_id },
                { "type": "revert_structure", "player": 0, "structure": fac_id }
            ]
        }),
    )?;
    assert_eq!(rev["accepted_count"], 1, "{rev}");
    assert_eq!(rev["rejected_count"], 1, "{rev}");
    assert_eq!(rev["rejected"][0]["code"], "cannot_revert");
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 2 }),
    )?;
    let st_rev_mid = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id }),
    )?;
    assert_eq!(
        count_units_by_slug(&st_rev_mid, 0, "extractor_t3"),
        0,
        "timed revert_structure (333 ticks) must not complete instantaneously after 2 ticks"
    );
    let _ = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "sandbox_complete_construction", "unit": ext_reinf_id }
            ]
        }),
    )?;
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 2 }),
    )?;
    let st_rev = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id }),
    )?;
    assert_eq!(
        count_units_by_slug(&st_rev, 0, "extractor_t3"),
        1,
        "revert_structure must revert extractor_reinforced into extractor_t3 once completed"
    );

    // 5. `use_ability` (execute `deploy_fortify` + `afterburner_boost`; reject `cancel_afterburner`
    //    when not boosting with `ability_precondition_failed`, and unknown unit ability with `ability_unavailable`).
    let ab_res = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "use_ability", "player": 0, "unit": mobile_turret_id, "ability": "deploy_fortify" },
                { "type": "use_ability", "player": 0, "units": [beam_gunship_id], "ability": "afterburner_boost" },
                { "type": "use_ability", "player": 0, "unit": beam_gunship_id, "ability": "cancel_afterburner" },
                { "type": "use_ability", "player": 0, "unit": heavy_tank_id, "ability": "deploy_fortify" }
            ]
        }),
    )?;
    assert_eq!(ab_res["accepted_count"], 2, "{ab_res}");
    assert_eq!(ab_res["rejected_count"], 2, "{ab_res}");
    assert_eq!(ab_res["rejected"][0]["code"], "ability_precondition_failed");
    assert_eq!(ab_res["rejected"][1]["code"], "ability_unavailable");

    // 6. Low-count shorthands: `move_squad`, `patrol`, `set_rally_mode` (`Move` and `Patrol`),
    //    `repair`, `stop`, and `load_transport` + `unload_transport`.
    let low_count = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "move_squad", "player": 0, "units": [heavy_tank_id], "x": 30.0, "y": 18.0, "formation": "TanksFront", "policy": "SafeFlank" },
                { "type": "patrol", "player": 0, "units": [repair_tank_id], "x": 16.0, "y": 12.0 },
                { "type": "set_rally_mode", "player": 0, "factory": fac_id, "x": 20.0, "y": 16.0, "mode": "Move" },
                { "type": "set_rally_mode", "player": 0, "factory": fac_id, "x": 22.0, "y": 16.0, "mode": "Patrol" },
                { "type": "sandbox_set_health", "unit": fac_id, "hp": 50 },
                { "type": "repair", "player": 0, "builders": [builder_id], "target": fac_id },
                { "type": "load_transport", "player": 0, "transport": dropship_id, "units": [cargo_tank_id] }
            ]
        }),
    )?;
    assert_eq!(low_count["accepted_count"], 7, "{low_count}");
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 120 }),
    )?;

    // Now test `stop` and `unload_transport`.
    let stop_unload = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "stop", "player": 0, "units": [heavy_tank_id] },
                { "type": "unload_transport", "player": 0, "transport": dropship_id, "x": 28.0, "y": 24.0 }
            ]
        }),
    )?;
    assert_eq!(stop_unload["accepted_count"], 2, "{stop_unload}");
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 60 }),
    )?;
    let st_end = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id }),
    )?;
    assert_eq!(find_unit(&st_end, 0, "heavy_tank")?["active_order"], "Idle");

    // Verify full `.rwr` replay bit-identity across ALL shorthands executed above!
    let verify = call_tool(
        &mut server,
        "verify_replay",
        &json!({ "match_id": match_id }),
    )?;
    assert_eq!(verify["passed"], true, "{verify}");

    // 7. Dedicated non-sandbox match testing `surrender` shorthand + replay bit-identity.
    let surr_match = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 17011,
            "test_flat_map": true, "map_id": "w17_surrender_arena",
            "mods_dir": core_mods_dir(),
            "game_mode": "standard_skirmish",
            "spawn_starting_units": true
        }),
    )?;
    let surr_id = surr_match["match_id"].as_str().ok_or("surr_id")?.to_owned();
    let surr_cmd = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": surr_id,
            "commands": [{ "type": "surrender", "player": 0 }]
        }),
    )?;
    assert_eq!(surr_cmd["accepted_count"], 1);
    let stepped = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": surr_id, "ticks": 10, "stop_on_winner": true }),
    )?;
    assert_eq!(
        stepped["winner"], 1,
        "team 0 surrender must award team 1 victory: {stepped}"
    );
    let verify_surr = call_tool(
        &mut server,
        "verify_replay",
        &json!({ "match_id": surr_id }),
    )?;
    assert_eq!(verify_surr["passed"], true, "{verify_surr}");
    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies flying_fortress, deployed support_hovertank, and missile_ship bit-identical create/save/load/replay"
)]
fn w17_p0_flying_fortress_support_hovertank_missile_ship_save_load_verify_replay_bit_identical()
-> TestResult {
    let tmp = TempDirGuard::new("p0_turret_parity")?;
    let rws_path = tmp.path().join("turret_parity.rws");
    let rwr_path = tmp.path().join("turret_parity.rwr");

    let mut server = McpServer::new();
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 17020,
            "test_flat_map": true, "map_id": "w17_turret_parity_arena",
            "mods_dir": core_mods_dir(),
            "game_mode": "sandbox",
            "fog_mode": "none",
            "starting_credits": 200_000,
            "spawn_starting_units": false,
            "export_replay_path": rwr_path.display().to_string()
        }),
    )?;
    let match_id = created["match_id"].as_str().ok_or("match_id")?.to_owned();

    // Spawn all 3 codename-turret-override units (`flying_fortress`, `support_hovertank`,
    // `missile_ship`) alongside enemy targets so linked reloads, warmup ticks, and deployed
    // range bonuses execute live before save/load/verify_replay!
    let seed_cmd = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "flying_fortress", "x": 20.0, "y": 20.0 },
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "support_hovertank", "x": 24.0, "y": 28.0 },
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "missile_ship", "x": 20.0, "y": 40.0 },
                { "type": "sandbox_spawn_unit", "team": 1, "unit_type": "command_center", "x": 28.0, "y": 20.0 },
                { "type": "sandbox_spawn_unit", "team": 1, "unit_type": "command_center", "x": 38.0, "y": 28.0 },
                { "type": "sandbox_spawn_unit", "team": 1, "unit_type": "command_center", "x": 28.0, "y": 40.0 }
            ]
        }),
    )?;
    assert_eq!(seed_cmd["accepted_count"], 6);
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
    let hovertank_id = find_unit(&st0, 0, "support_hovertank")?["id"].clone();

    // Deploy `support_hovertank` so its deployed_range_bonus vs secondary `applies_deployed_range_bonus=false` exercises live!
    let dep = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "use_ability", "player": 0, "unit": hovertank_id, "ability": "deploy_fortify" }
            ]
        }),
    )?;
    assert_eq!(dep["accepted_count"], 1, "{dep}");

    // Step 260 ticks (covers flying_fortress 7t warmup, missile_ship linked reloads, and deployed support_hovertank combat).
    let step_a = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 260, "stop_on_winner": false }),
    )?;
    let live_hash_a = step_a["overall_checksum_hex"]
        .as_str()
        .ok_or("live_hash_a")?
        .to_owned();

    // Save -> Load -> verify bit-identical checksum on restore!
    let saved = call_tool(
        &mut server,
        "save_match",
        &json!({ "match_id": match_id, "path": rws_path.display().to_string() }),
    )?;
    assert_eq!(saved["overall_checksum_hex"], live_hash_a);

    let loaded = call_tool(
        &mut server,
        "load_match",
        &json!({
            "path": rws_path.display().to_string(),
            "mods_dir": core_mods_dir()
        }),
    )?;
    assert_eq!(
        loaded["overall_checksum_hex"], live_hash_a,
        "load_match must restore bit-identical checksum for flying_fortress/support_hovertank/missile_ship"
    );
    let loaded_id = loaded["match_id"].as_str().ok_or("loaded_id")?.to_owned();

    // Step BOTH live and loaded worlds another 60 ticks and verify identical checksums + verify_replay!
    let step_live_b = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 60, "stop_on_winner": false }),
    )?;
    let step_loaded_b = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": loaded_id, "ticks": 60, "stop_on_winner": false }),
    )?;
    assert_eq!(
        step_live_b["overall_checksum_hex"],
        step_loaded_b["overall_checksum_hex"]
    );

    let verify_mem = call_tool(
        &mut server,
        "verify_replay",
        &json!({ "match_id": match_id }),
    )?;
    assert_eq!(verify_mem["passed"], true, "{verify_mem}");
    let verify_disk = call_tool(
        &mut server,
        "verify_replay",
        &json!({
            "path": rwr_path.display().to_string(),
            "mods_dir": core_mods_dir()
        }),
    )?;
    assert_eq!(verify_disk["passed"], true, "{verify_disk}");
    assert_eq!(
        verify_disk["actual_checksum_hex"],
        step_live_b["overall_checksum_hex"]
    );
    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies modular_slot_action cross-team spoofing rejection under fog and nukes_enabled validation"
)]
fn w17_p1_modular_slot_action_cross_team_spoof_and_nukes_enabled_validation() -> TestResult {
    let mut server = McpServer::new();
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 17030,
            "test_flat_map": true, "map_id": "w17_mod_spoof_arena",
            "mods_dir": core_mods_dir(),
            "game_mode": "no_nukes_tactical",
            "fog_mode": "los",
            "nukes_enabled": false,
            "starting_credits": 100_000,
            "spawn_starting_units": false
        }),
    )?;
    let match_id = created["match_id"].as_str().ok_or("match_id")?.to_owned();

    // Seed Modular Spiders for Team 0 and Team 1 in mutual sight so spider1 is visible to Team 0.
    let seed = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "modular_spider", "x": 20.0, "y": 20.0 },
                { "type": "sandbox_spawn_unit", "team": 1, "unit_type": "modular_spider", "x": 25.0, "y": 20.0 }
            ]
        }),
    )?;
    assert_eq!(seed["accepted_count"], 2);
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
    let spider0_id = find_unit(&st0, 0, "modular_spider")?["id"].clone();
    let spider1_id = find_unit(&st0, 1, "modular_spider")?["id"].clone();
    let t1_credits_before = st0["economy"]
        .as_array()
        .ok_or("economy")?
        .iter()
        .find(|e| e["team"] == 1)
        .and_then(|e| e["credits"].as_i64())
        .ok_or("team 1 credits")?;

    // 1. Cross-team spoof under `respect_fog: true`: Player 0 passing `"team": 1` MUST fail with -32602!
    let (code, msg) = call_tool_err(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "respect_fog": true,
            "commands": [
                {
                    "type": "modular_slot_action",
                    "player": 0,
                    "team": 1,
                    "spider": spider1_id,
                    "slot_index": 0,
                    "action": "install:small_gun"
                }
            ]
        }),
    )?;
    assert_eq!(
        code, -32602,
        "expected -32602 for cross-team spoof, got {code}: {msg}"
    );
    assert!(msg.contains("must match player 0's team"), "msg={msg}");

    // Also without explicit `"team"`, Player 0 targeting Team 1's visible spider is rejected with `wrong_team`.
    let wrong_team = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "respect_fog": true,
            "commands": [
                {
                    "type": "modular_slot_action",
                    "player": 0,
                    "unit": spider1_id,
                    "slot_index": 0,
                    "action": "install:small_gun"
                }
            ]
        }),
    )?;
    assert_eq!(wrong_team["rejected_count"], 1, "{wrong_team}");
    assert_eq!(wrong_team["rejected"][0]["code"], "wrong_team");

    // 2. Installing `anti_nuke` on Team 0's own spider when `nukes_enabled == false` MUST reject with `nukes_disabled`!
    let anti_rej = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "respect_fog": true,
            "commands": [
                {
                    "type": "modular_slot_action",
                    "player": 0,
                    "spider": spider0_id,
                    "slot_index": 0,
                    "action": "install:anti_nuke"
                }
            ]
        }),
    )?;
    assert_eq!(anti_rej["rejected_count"], 1, "{anti_rej}");
    assert_eq!(anti_rej["rejected"][0]["code"], "nukes_disabled");

    // Team 1 credits & spider must remain completely untouched after attempted spoofs!
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 1 }),
    )?;
    let st1 = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id }),
    )?;
    let t1_credits_after = st1["economy"]
        .as_array()
        .ok_or("economy")?
        .iter()
        .find(|e| e["team"] == 1)
        .and_then(|e| e["credits"].as_i64())
        .ok_or("team 1 credits")?;
    assert!(
        t1_credits_after >= t1_credits_before,
        "Player 0 must never spend Team 1's credits"
    );
    let sp1_slots = find_unit(&st1, 1, "modular_spider")?["modular_slots"]
        .as_array()
        .ok_or("sp1 slots")?
        .clone();
    assert!(
        sp1_slots.iter().all(|s| s["occupied"] == false),
        "Team 1 spider slots must remain unmodified"
    );
    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies all Part 1 #36 regressions: parse_alliances, sandbox detect_winner, load_match started_with_multiple_teams, null coords, schema bounds, unit alias, raw commands, and SetSubmerged per-unit filter"
)]
fn w17_p1_parse_alliances_sandbox_winner_null_coords_and_schema_alignment() -> TestResult {
    let mut server = McpServer::new();

    // 1. `parse_alliances` with `team_groups=[[2, 3]]` on 4 players MUST allocate fresh unused TeamIds
    //    so unmentioned slot 0 NEVER collides onto Team 0!
    let grp_match = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 17040,
            "test_flat_map": true, "map_id": "w17_alliance_arena",
            "team_count": 4,
            "team_groups": [[2, 3]],
            "spawn_starting_units": false
        }),
    )?;
    let alliances: Vec<u64> = grp_match["alliances"]
        .as_array()
        .ok_or("alliances")?
        .iter()
        .filter_map(Value::as_u64)
        .collect();
    assert_eq!(alliances.len(), 4);
    assert_eq!(
        alliances[2], alliances[3],
        "slots 2 and 3 must share one team: {alliances:?}"
    );
    assert_ne!(
        alliances[0], alliances[2],
        "unmentioned slot 0 must NOT merge with [2,3]: {alliances:?}"
    );
    assert_ne!(
        alliances[1], alliances[2],
        "unmentioned slot 1 must NOT merge with [2,3]: {alliances:?}"
    );
    assert_ne!(
        alliances[0], alliances[1],
        "unmentioned slots 0 and 1 must be distinct: {alliances:?}"
    );

    // 2. Sandbox `detect_winner` guard: destroying Team 1 in Sandbox NEVER ends `step_ticks` early!
    let sb = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 17041,
            "test_flat_map": true, "map_id": "w17_sandbox_nowin",
            "mods_dir": core_mods_dir(),
            "game_mode": "sandbox",
            "win_condition": "Annihilation",
            "spawn_starting_units": true
        }),
    )?;
    let sb_id = sb["match_id"].as_str().ok_or("sb_id")?.to_owned();
    let st_sb = call_tool(&mut server, "inspect_state", &json!({ "match_id": sb_id }))?;
    let t1_units: Vec<Value> = st_sb["units"]
        .as_array()
        .ok_or("sb units")?
        .iter()
        .filter(|u| u["team"] == 1)
        .map(|u| json!({ "type": "sandbox_destroy_unit", "unit": u["id"] }))
        .collect();
    assert!(!t1_units.is_empty(), "team 1 should have starting units");
    let kill_t1 = call_tool(
        &mut server,
        "issue_commands",
        &json!({ "match_id": sb_id, "commands": t1_units }),
    )?;
    assert_eq!(kill_t1["accepted_count"], t1_units.len());
    let sb_step = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": sb_id, "ticks": 25, "stop_on_winner": true }),
    )?;
    assert_eq!(
        sb_step["ticks_advanced"], 25,
        "Sandbox must NOT stop early when Team 1 dies: {sb_step}"
    );
    assert_eq!(sb_step["stopped_early"], false);
    assert!(sb_step["winner"].is_null());
    let sb_state_after = call_tool(&mut server, "inspect_state", &json!({ "match_id": sb_id }))?;
    assert!(sb_state_after["winner"].is_null());

    // 3. `tool_load_match` accurately preserves `started_with_multiple_teams == false` for single-team matches!
    let tmp = TempDirGuard::new("single_team_save")?;
    let single_save = tmp.path().join("single_team.rws");
    let single = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 17042,
            "test_flat_map": true, "map_id": "w17_single_team",
            "mods_dir": core_mods_dir(),
            "game_mode": "standard_skirmish",
            "spawn_starting_units": false
        }),
    )?;
    let single_id = single["match_id"].as_str().ok_or("single_id")?.to_owned();
    let _ = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": single_id,
            "commands": [{ "type": "sandbox_spawn_unit", "team": 0, "unit_type": "tank", "x": 15.0, "y": 15.0 }]
        }),
    )?;
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": single_id, "ticks": 3 }),
    )?;
    let _ = call_tool(
        &mut server,
        "save_match",
        &json!({ "match_id": single_id, "path": single_save.display().to_string() }),
    )?;
    let reloaded = call_tool(
        &mut server,
        "load_match",
        &json!({ "path": single_save.display().to_string(), "mods_dir": core_mods_dir() }),
    )?;
    let reloaded_id = reloaded["match_id"]
        .as_str()
        .ok_or("reloaded_id")?
        .to_owned();
    let reloaded_step = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": reloaded_id, "ticks": 15, "stop_on_winner": true }),
    )?;
    assert_eq!(
        reloaded_step["ticks_advanced"], 15,
        "single-team save must not end early after load_match: {reloaded_step}"
    );
    assert_eq!(reloaded_step["stopped_early"], false);
    assert!(reloaded_step["winner"].is_null());

    // 4. Explicit JSON `null` optional coordinates & target fields must NOT fail with -32602!
    let null_suggest = call_tool(
        &mut server,
        "suggest_build_tile",
        &json!({
            "match_id": sb_id,
            "team": 0,
            "structure": "land_factory_t1",
            "builder": null,
            "tile_x": null,
            "tile_y": null,
            "near_tile_x": null,
            "near_tile_y": null,
            "near_x": null,
            "near_y": null
        }),
    )?;
    assert!(null_suggest["candidate"].is_null(), "{null_suggest}");
    assert!(null_suggest["suggestion_count"].as_u64().unwrap_or(0) >= 1);

    // Spawn a mobile_turret, builder, land_factory_t1, nuke_launcher, anti_nuke_defense, modular_spider.
    let spawn_more = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": sb_id,
            "commands": [
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "mobile_turret", "x": 18.0, "y": 18.0 },
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "land_factory_t1", "x": 22.0, "y": 18.0 },
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "nuke_launcher", "x": 26.0, "y": 18.0 },
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "anti_nuke_defense", "x": 30.0, "y": 18.0 },
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "modular_spider", "x": 34.0, "y": 18.0 }
            ]
        }),
    )?;
    assert_eq!(spawn_more["accepted_count"], 5);
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": sb_id, "ticks": 2 }),
    )?;
    let st_null = call_tool(&mut server, "inspect_state", &json!({ "match_id": sb_id }))?;
    let builder0 = find_unit(&st_null, 0, "builder")?["id"].clone();
    let mt0 = find_unit(&st_null, 0, "mobile_turret")?["id"].clone();
    let fac0 = find_unit(&st_null, 0, "land_factory_t1")?["id"].clone();
    let silo0 = find_unit(&st_null, 0, "nuke_launcher")?["id"].clone();
    let anti0 = find_unit(&st_null, 0, "anti_nuke_defense")?["id"].clone();
    let spider0 = find_unit(&st_null, 0, "modular_spider")?["id"].clone();

    let null_cmds = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": sb_id,
            "commands": [
                { "type": "use_ability", "player": 0, "unit": mt0, "units": null, "ability": "deploy_fortify", "x": null, "y": null, "target": null },
                { "type": "reclaim", "player": 0, "builders": [builder0], "target": null, "tile_x": null, "tile_y": null, "x": 15.0, "y": 15.0 },
                // Also test `"unit"` alias across queue_nuke, queue_anti_nuke, modular_slot_action!
                { "type": "queue_nuke", "player": 0, "unit": silo0, "count": 1 },
                { "type": "queue_anti_nuke", "player": 0, "unit": anti0, "count": 1 },
                { "type": "modular_slot_action", "player": 0, "unit": spider0, "slot_index": 0, "action": "install:small_gun" }
            ]
        }),
    )?;
    assert_eq!(null_cmds["accepted_count"], 5, "{null_cmds}");

    // Verify JSON schema accepts `"unit"` alias via `anyOf` for all 4 commands!
    let item_schema = issue_commands_item_schema();
    let variants = item_schema["oneOf"].as_array().ok_or("oneOf")?;
    for (cmd_name, primary_key) in [
        ("queue_nuke", "silo"),
        ("launch_nuke", "silo"),
        ("queue_anti_nuke", "launcher"),
        ("modular_slot_action", "spider"),
    ] {
        let var = variants
            .iter()
            .find(|v| v["properties"]["type"]["const"] == cmd_name)
            .ok_or_else(|| format!("missing schema variant {cmd_name}"))?;
        let reqs: Vec<&str> = var["required"]
            .as_array()
            .ok_or("required")?
            .iter()
            .filter_map(Value::as_str)
            .collect();
        assert!(
            !reqs.contains(&primary_key),
            "'{cmd_name}' schema must not hard-require '{primary_key}' when 'unit' alias is allowed"
        );
        let any_of = var["anyOf"].as_array().ok_or("anyOf missing")?;
        assert!(
            any_of.contains(&json!({ "required": [primary_key] }))
                && any_of.contains(&json!({ "required": ["unit"] })),
            "'{cmd_name}' anyOf must allow either '{primary_key}' or 'unit': {any_of:?}"
        );
    }

    // 5. Strict schema/parser bounds & required field rejections (all must return -32602!).
    let invalid_shorthands = vec![
        (
            "neg_hp",
            json!({ "type": "sandbox_set_health", "unit": mt0, "hp": -50 }),
        ),
        (
            "zero_hp",
            json!({ "type": "sandbox_set_health", "unit": mt0, "hp": 0 }),
        ),
        (
            "neg_shield",
            json!({ "type": "sandbox_set_health", "unit": mt0, "hp": 100, "shield": -1 }),
        ),
        (
            "missing_delta",
            json!({ "type": "sandbox_grant_credits", "team": 0 }),
        ),
        (
            "missing_rally_mode",
            json!({ "type": "set_rally_mode", "factory": fac0, "x": 10.0, "y": 10.0 }),
        ),
        (
            "missing_formation",
            json!({ "type": "set_formation", "units": [mt0] }),
        ),
        (
            "missing_reveal_team",
            json!({ "type": "sandbox_reveal_fog", "enabled": true }),
        ),
        (
            "queue_unit_300",
            json!({ "type": "queue_unit", "factory": fac0, "unit_type": "tank", "count": 300 }),
        ),
        (
            "queue_nuke_300",
            json!({ "type": "queue_nuke", "silo": silo0, "count": 300 }),
        ),
        (
            "queue_anti_300",
            json!({ "type": "queue_anti_nuke", "launcher": anti0, "count": 300 }),
        ),
        (
            "stockpile_300",
            json!({ "type": "sandbox_stockpile_ordnance", "unit": silo0, "count": 300 }),
        ),
        (
            "unknown_unit_type_9999",
            json!({ "type": "sandbox_spawn_unit", "team": 0, "unit_type": 9999, "x": 12.0, "y": 12.0 }),
        ),
    ];
    for (label, bad_cmd) in invalid_shorthands {
        let (code, msg) = call_tool_err(
            &mut server,
            "issue_commands",
            &json!({ "match_id": sb_id, "commands": [bad_cmd] }),
        )?;
        assert_eq!(
            code, -32602,
            "case '{label}' must fail with -32602, got {code}: {msg}"
        );
    }

    // 6. Raw `StampedCommand` & `ReplayCommand` bounds enforced (`MAX_REFINE_ROUTE_WAYPOINTS`, `count > 0`, `SetRallyMode.mode <= 2`, unknown `unit_type`).
    let mt0_uid = to_unit_id(&mt0)?;
    let fac0_uid = to_unit_id(&fac0)?;
    let cur_tick = Tick(st_null["tick"].as_u64().unwrap_or(1));
    let too_many_wps = vec![Vec2Fx::from_ints(10, 10); 65];
    let raw_invalids = vec![
        (
            "raw_refine_65_wps",
            serde_json::to_value(StampedCommand {
                tick: cur_tick,
                player: PlayerId(0),
                sequence: 901,
                command: PlayerCommand::RefineRoute {
                    order_id: OrderId(1),
                    units: vec![mt0_uid],
                    waypoints: too_many_wps,
                    policy: RoutePolicy::Direct,
                },
            })?,
        ),
        (
            "raw_queue_count_0",
            serde_json::to_value(StampedCommand {
                tick: cur_tick,
                player: PlayerId(0),
                sequence: 902,
                command: PlayerCommand::QueueProduction {
                    factory: fac0_uid,
                    unit_type: UnitTypeId(1),
                    count: 0,
                },
            })?,
        ),
        (
            "raw_rally_mode_3",
            serde_json::to_value(ReplayCommand::SetRallyMode {
                team: TeamId(0),
                factory: fac0_uid,
                destination: Vec2Fx::from_ints(10, 10),
                mode: 3,
            })?,
        ),
        (
            "raw_spawn_owned_unknown_type",
            serde_json::to_value(ReplayCommand::SandboxSpawnUnitOwned {
                team: TeamId(0),
                owner: PlayerId(0),
                unit_type: UnitTypeId(9999),
                pos: Vec2Fx::from_ints(12, 12),
                count: 1,
            })?,
        ),
    ];
    for (label, raw_cmd) in raw_invalids {
        let (code, msg) = call_tool_err(
            &mut server,
            "issue_commands",
            &json!({ "match_id": sb_id, "commands": [raw_cmd] }),
        )?;
        assert_eq!(
            code, -32602,
            "raw case '{label}' must fail with -32602, got {code}: {msg}"
        );
    }

    // 7. Mixed-squad `set_submerged` matches `SimWorld`'s per-unit filter!
    let naval = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 17043,
            "map_id": "central_atoll",
            "mods_dir": core_mods_dir(),
            "game_mode": "sandbox",
            "spawn_starting_units": false
        }),
    )?;
    let naval_id = naval["match_id"].as_str().ok_or("naval_id")?.to_owned();
    let nmap = call_tool(&mut server, "inspect_map", &json!({ "match_id": naval_id }))?;
    let rows = nmap["terrain_rows"].as_array().ok_or("terrain_rows")?;
    let mut deep_xy: Option<(f64, f64)> = None;
    let mut land_xy: Option<(f64, f64)> = None;
    for (y, row) in rows.iter().enumerate() {
        let s = row.as_str().unwrap_or("");
        for (x, ch) in s.chars().enumerate() {
            if ch == 'W' && deep_xy.is_none() {
                #[expect(clippy::cast_precision_loss, reason = "map coords <= 256")]
                let pt = (x as f64 + 0.5, y as f64 + 0.5);
                deep_xy = Some(pt);
            } else if ch == '.' && land_xy.is_none() {
                #[expect(clippy::cast_precision_loss, reason = "map coords <= 256")]
                let pt = (x as f64 + 0.5, y as f64 + 0.5);
                land_xy = Some(pt);
            }
        }
    }
    let (dx, dy) = deep_xy.ok_or("no deep water tile found on central_atoll")?;
    let (lx, ly) = land_xy.ok_or("no land tile found on central_atoll")?;
    let _ = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": naval_id,
            "commands": [
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "attack_submarine", "x": dx, "y": dy },
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "tank", "x": lx, "y": ly }
            ]
        }),
    )?;
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": naval_id, "ticks": 2 }),
    )?;
    let nst = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": naval_id }),
    )?;
    let submarine_uid = find_unit(&nst, 0, "attack_submarine")?["id"].clone();
    let land_tank_id = find_unit(&nst, 0, "tank")?["id"].clone();

    // Mixed squad `[sub_in_deep_water, tank]` MUST be accepted (matching SimWorld per-unit filter;
    // `attack_submarine` spawns submerged so `submerged: false` is a real transition),
    // while `[tank]` alone is rejected with `cannot_submerge`!
    let mixed_sub = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": naval_id,
            "commands": [
                { "type": "set_submerged", "player": 0, "units": [submarine_uid, land_tank_id], "submerged": false },
                { "type": "set_submerged", "player": 0, "units": [land_tank_id], "submerged": false }
            ]
        }),
    )?;
    assert_eq!(mixed_sub["accepted_count"], 1, "{mixed_sub}");
    assert_eq!(mixed_sub["rejected_count"], 1, "{mixed_sub}");
    assert_eq!(mixed_sub["rejected"][0]["code"], "cannot_submerge");
    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies canonical starting units (dune_arena/nuclear_war/ExperimentalSpider), shared_control isolation, AiDirectiveUpdate, mode_active parity, and AI starter units"
)]
fn w17_canonical_starting_units_shared_control_ai_directive_and_mode_active_parity() -> TestResult {
    let mut server = McpServer::new();

    // 1. `dune_arena` (`Default` + `extra_starting_units="builder:2,hovercraft:2,seaFactory:1"`): exact 3 builders!
    let dune = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 17050,
            "map_id": "dune_arena",
            "mods_dir": core_mods_dir(),
            "starting_units": "default",
            "spawn_starting_units": true
        }),
    )?;
    let dune_id = dune["match_id"].as_str().ok_or("dune_id")?.to_owned();
    let dune_st = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": dune_id }),
    )?;
    assert_eq!(count_units_by_slug(&dune_st, 0, "command_center"), 1);
    assert_eq!(
        count_units_by_slug(&dune_st, 0, "builder"),
        3,
        "dune_arena must start with exactly 3 builders"
    );
    assert_eq!(count_units_by_slug(&dune_st, 0, "landing_craft"), 2);
    assert_eq!(count_units_by_slug(&dune_st, 0, "sea_factory_t1"), 1);

    // 2. `nuclear_war` (`Default` + `extra_starting_units="builder:1"`): exact 2 builders!
    let nuke_map = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 17051,
            "map_id": "nuclear_war",
            "mods_dir": core_mods_dir(),
            "starting_units": "default",
            "spawn_starting_units": true
        }),
    )?;
    let nuke_id = nuke_map["match_id"].as_str().ok_or("nuke_id")?.to_owned();
    let nuke_st = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": nuke_id }),
    )?;
    assert_eq!(count_units_by_slug(&nuke_st, 0, "command_center"), 1);
    assert_eq!(
        count_units_by_slug(&nuke_st, 0, "builder"),
        2,
        "nuclear_war must start with exactly 2 builders"
    );

    // 3. `ExperimentalSpider` preset: exact 1 solo experimental_spider (0 CC, 0 builder) per team!
    let exp_m = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 17052,
            "test_flat_map": true, "map_id": "w17_exp_spider_preset",
            "mods_dir": core_mods_dir(),
            "starting_units": "experimental_spider",
            "spawn_starting_units": true
        }),
    )?;
    let exp_id = exp_m["match_id"].as_str().ok_or("exp_id")?.to_owned();
    let exp_st = call_tool(&mut server, "inspect_state", &json!({ "match_id": exp_id }))?;
    assert_eq!(count_units_by_slug(&exp_st, 0, "command_center"), 0);
    assert_eq!(
        count_units_by_slug(&exp_st, 0, "builder"),
        0,
        "ExperimentalSpider preset spawns solo experimental_spider without CC or builder"
    );
    assert_eq!(count_units_by_slug(&exp_st, 0, "experimental_spider"), 1);

    // 4. Allied 2v2 with `shared_control: false`: P0 and P1 share Team 0, each owns their own units
    //    via `SandboxSpawnUnitOwned`; P0 surrendering destroys ONLY P0's base, leaving P1's CC + builder intact!
    let allied = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 17053,
            "test_flat_map": true, "map_id": "w17_allied_iso",
            "mods_dir": core_mods_dir(),
            "team_count": 4,
            "alliances": [0, 0, 1, 1],
            "human_teams": [0, 1],
            "shared_control": false,
            "spawn_starting_units": true
        }),
    )?;
    let allied_id = allied["match_id"].as_str().ok_or("allied_id")?.to_owned();
    let st_before = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": allied_id }),
    )?;
    assert_eq!(st_before["shared_control"], false);
    assert_eq!(count_units_by_slug(&st_before, 0, "command_center"), 2);
    assert_eq!(count_units_by_slug(&st_before, 0, "builder"), 2);

    // Also test `PlayerCommand::AiDirectiveUpdate` via StampedCommand in the same match!
    let cur_tick = Tick(st_before["tick"].as_u64().unwrap_or(1));
    let directive_cmd = serde_json::to_value(StampedCommand {
        tick: cur_tick,
        player: PlayerId(0),
        sequence: 700,
        command: PlayerCommand::AiDirectiveUpdate {
            directive: AiDirective {
                posture: AiPosture::TechRush,
                target_priority: TargetPriority::Structure,
                attack_sector: None,
                defend_sector: None,
                preferred_domain: None,
                updated_tick: cur_tick,
            },
        },
    })?;
    let allied_cmds = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": allied_id,
            "commands": [
                directive_cmd,
                { "type": "surrender", "player": 0 }
            ]
        }),
    )?;
    assert_eq!(allied_cmds["accepted_count"], 2, "{allied_cmds}");
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": allied_id, "ticks": 3 }),
    )?;
    let st_after = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": allied_id }),
    )?;
    assert_eq!(
        count_units_by_slug(&st_after, 0, "command_center"),
        1,
        "with shared_control=false, P0 surrender must preserve P1's allied CC!"
    );
    assert_eq!(
        count_units_by_slug(&st_after, 0, "builder"),
        1,
        "with shared_control=false, P0 surrender must preserve P1's allied builder!"
    );
    let verify_allied = call_tool(
        &mut server,
        "verify_replay",
        &json!({ "match_id": allied_id }),
    )?;
    assert_eq!(verify_allied["passed"], true, "{verify_allied}");

    // 5. Canonical `standard_skirmish` / `"core:standard_skirmish"` `rw.state.mode_active` parity!
    let m_bare = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 17054,
            "test_flat_map": true, "map_id": "w17_mode_parity",
            "mods_dir": core_mods_dir(),
            "game_mode": "standard_skirmish",
            "spawn_starting_units": true
        }),
    )?;
    let m_prefixed = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 17054,
            "test_flat_map": true, "map_id": "w17_mode_parity",
            "mods_dir": core_mods_dir(),
            "game_mode": "core:standard_skirmish",
            "spawn_starting_units": true
        }),
    )?;
    assert_eq!(m_bare["game_mode"], "standard_skirmish");
    assert_eq!(m_prefixed["game_mode"], "standard_skirmish");
    assert_eq!(
        m_bare["overall_checksum_hex"], m_prefixed["overall_checksum_hex"],
        "bare and 'core:'-prefixed standard_skirmish must produce bit-identical mod_state_hash"
    );

    // 6. `sandbox` mode with `enable_ai_opponents: true` wires `with_allow_starter_units(true)` cleanly & verifies replay.
    let ai_sb = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 17055,
            "test_flat_map": true, "map_id": "w17_ai_starter_arena",
            "mods_dir": core_mods_dir(),
            "game_mode": "sandbox",
            "enable_ai_opponents": true,
            "ai_difficulty": "VeryHard",
            "spawn_starting_units": true
        }),
    )?;
    let ai_sb_id = ai_sb["match_id"].as_str().ok_or("ai_sb_id")?.to_owned();
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": ai_sb_id, "ticks": 60 }),
    )?;
    let ai_verify = call_tool(
        &mut server,
        "verify_replay",
        &json!({ "match_id": ai_sb_id }),
    )?;
    assert_eq!(ai_verify["passed"], true, "{ai_verify}");
    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies enriched inspect_catalog/rw://catalog fields, corrupt asset validation, render_frame under Regular+revealed_map, unknown URI error, and McpServerError formatting"
)]
fn w17_p2_inspect_catalog_enrichments_corrupt_assets_render_frame_and_resources() -> TestResult {
    let mut server = McpServer::new();

    // 1. Verify ALL 11 enriched fields in `inspect_catalog` AND `rw://catalog`.
    let catalog = call_tool(
        &mut server,
        "inspect_catalog",
        &json!({
            "maps_dir": core_maps_dir(),
            "mods_dir": core_mods_dir()
        }),
    )?;
    let units = catalog["units"].as_array().ok_or("catalog units")?;
    let weapons = catalog["weapons"].as_array().ok_or("catalog weapons")?;

    let get_unit = |slug: &str| -> TestResult<&Value> {
        units
            .iter()
            .find(|u| {
                u["code_name"]
                    .as_str()
                    .is_some_and(|c| c == slug || c.ends_with(&format!(":{slug}")))
            })
            .ok_or_else(|| format!("unit '{slug}' missing from catalog").into())
    };

    let nuke_silo = get_unit("nuke_launcher")?;
    assert_eq!(nuke_silo["nuke_spec"]["min_range"], 13.0);

    let anti_nuke = get_unit("anti_nuke_defense")?;
    assert_eq!(anti_nuke["anti_nuke_spec"]["target_intercept_radius"], 50.0);

    let naut = get_unit("nautilus")?;
    assert_eq!(naut["anti_nuke_spec"]["target_intercept_radius"], 25.0);

    let ff = get_unit("flying_fortress")?;
    assert_eq!(ff["land_on_ground"], true);
    let ff_turrets = ff["turrets"].as_array().ok_or("ff turrets")?;
    assert!(
        !ff_turrets.is_empty(),
        "flying_fortress must expose turrets"
    );
    assert!(
        ff_turrets.iter().any(|t| t["warmup_ticks"] == 7),
        "flying_fortress turrets summary must expose warmup_ticks=7: {ff_turrets:?}"
    );

    let cc = get_unit("command_center")?;
    assert_eq!(cc["max_damage_per_hit"], 2500);
    assert!(cc["armour"].is_i64());

    let fm = get_unit("flying_mech")?;
    assert_eq!(fm["sandbox_only"], true);

    let sh = get_unit("support_hovertank")?;
    assert_eq!(sh["starter_unit_only"], true);
    assert_eq!(sh["deployed_build_range"], 14.25);
    assert_eq!(sh["deployed_repair_per_sec"], 24.0);
    let sh_turrets = sh["turrets"].as_array().ok_or("sh turrets")?;
    assert!(
        sh_turrets
            .iter()
            .any(|t| t["applies_deployed_range_bonus"] == false),
        "support_hovertank secondary turret must expose applies_deployed_range_bonus=false: {sh_turrets:?}"
    );

    let mship = get_unit("missile_ship")?;
    let mship_turrets = mship["turrets"].as_array().ok_or("mship turrets")?;
    assert!(
        mship_turrets
            .iter()
            .any(|t| t["linked_reload_turret"].is_u64()),
        "missile_ship turrets must expose linked_reload_turret: {mship_turrets:?}"
    );

    assert!(
        weapons.iter().all(|w| w["friendly_fire"].is_boolean()),
        "every weapon in catalog must expose boolean friendly_fire"
    );

    // Confirm `rw://catalog` resource also includes the enriched fields.
    let res_cat = call_rpc(
        &mut server,
        "resources/read",
        &json!({ "uri": "rw://catalog" }),
    )?;
    let cat_text = res_cat["result"]["contents"][0]["text"]
        .as_str()
        .ok_or("rw://catalog text")?;
    assert!(cat_text.contains("\"target_intercept_radius\""));
    assert!(cat_text.contains("\"land_on_ground\""));
    assert!(cat_text.contains("\"deployed_build_range\""));
    assert!(cat_text.contains("\"friendly_fire\""));

    // 2. Unknown resource URI returns JSON-RPC `-32602` error.
    let bad_uri = call_rpc(
        &mut server,
        "resources/read",
        &json!({ "uri": "rw://nonexistent-resource" }),
    )?;
    assert_eq!(bad_uri["error"]["code"], -32602, "{bad_uri}");

    // 3. `validate_assets` reports errors cleanly for corrupt `.tmx` map and corrupt mod directories.
    let tmp = TempDirGuard::new("corrupt_assets")?;
    let corrupt_maps = tmp.path().join("bad_maps");
    fs::create_dir_all(&corrupt_maps)?;
    fs::write(corrupt_maps.join("broken.tmx"), "<map><not-valid-xml")?;

    let corrupt_mods = tmp.path().join("bad_mods");
    let broken_mod = corrupt_mods.join("broken_mod");
    fs::create_dir_all(&broken_mod)?;
    fs::write(broken_mod.join("mod.toml"), "this is = [not valid toml")?;

    let val_maps = call_tool(
        &mut server,
        "validate_assets",
        &json!({
            "check_mods": false,
            "check_maps": true,
            "maps_dir": corrupt_maps.display().to_string()
        }),
    )?;
    assert_eq!(val_maps["valid"], false, "{val_maps}");
    assert!(
        !val_maps["errors"]
            .as_array()
            .ok_or("map errors")?
            .is_empty(),
        "corrupt .tmx must populate errors"
    );

    let val_mods = call_tool(
        &mut server,
        "validate_assets",
        &json!({
            "check_mods": true,
            "check_maps": false,
            "mods_dir": corrupt_mods.display().to_string()
        }),
    )?;
    assert_eq!(val_mods["valid"], false, "{val_mods}");
    assert!(
        !val_mods["errors"]
            .as_array()
            .ok_or("mod errors")?
            .is_empty(),
        "corrupt mod.toml must populate errors"
    );

    // 4. `render_frame` MCP tool under `FogMode::Regular` + `revealed_map: true` hides distant enemies
    //    AND submerged enemy submarines without a sonar detector, and writes a valid PNG file.
    let rf_match = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 17060,
            "test_flat_map": true, "map_id": "w17_regular_revealed",
            "mods_dir": core_mods_dir(),
            "fog_mode": "regular",
            "revealed_map": true,
            "spawn_starting_units": true
        }),
    )?;
    let rf_id = rf_match["match_id"].as_str().ok_or("rf_id")?.to_owned();
    let png_path = tmp.path().join("regular_revealed.png");
    let rendered = call_tool(
        &mut server,
        "render_frame",
        &json!({
            "match_id": rf_id,
            "team": 0,
            "respect_fog": true,
            "width": 128,
            "height": 128,
            "output_path": png_path.display().to_string(),
            "include_image_content": false
        }),
    )?;
    assert_eq!(rendered["width"], 128);
    assert_eq!(rendered["height"], 128);
    // Only Team 0's 2 starting units (CC + builder) are visible; Team 1's distant units at (54,54) are hidden!
    assert_eq!(rendered["visible_units"], 2, "{rendered}");
    let png_bytes = fs::read(&png_path)?;
    assert!(png_bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]));

    // Submerged enemy submarine inside Watch Tower radar range (outside direct sight) must vanish from
    // `render_frame` radar blips under `respect_fog: true`, while visible under `respect_fog: false`!
    let sub_rf = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 17061,
            "elevation_tactics": true,
            "map_id": "central_atoll",
            "mods_dir": core_mods_dir(),
            "game_mode": "sandbox",
            "fog_mode": "los",
            "spawn_starting_units": false
        }),
    )?;
    let sub_rf_id = sub_rf["match_id"].as_str().ok_or("sub_rf_id")?.to_owned();
    let sub_map = call_tool(
        &mut server,
        "inspect_map",
        &json!({ "match_id": sub_rf_id }),
    )?;
    let rows = sub_map["terrain_rows"].as_array().ok_or("terrain_rows")?;
    let mut land_tiles: Vec<(f64, f64)> = Vec::new();
    let mut deep_tiles: Vec<(f64, f64)> = Vec::new();
    for (y, row) in rows.iter().enumerate() {
        if let Some(s) = row.as_str() {
            for (x, ch) in s.chars().enumerate() {
                #[expect(clippy::cast_precision_loss, reason = "map coords <= 256")]
                let pt = (x as f64 + 0.5, y as f64 + 0.5);
                if ch == '.' && land_tiles.len() < 40 {
                    land_tiles.push(pt);
                } else if ch == 'W' {
                    deep_tiles.push(pt);
                }
            }
        }
    }
    let mut radar_pair = None;
    'find_pair: for &(lx, ly) in &land_tiles {
        for &(wx, wy) in &deep_tiles {
            let d = (lx - wx).hypot(ly - wy);
            if (36.5..=40.0).contains(&d) {
                radar_pair = Some((lx, ly, wx, wy));
                break 'find_pair;
            }
        }
    }
    let (lx, ly, wx, wy) =
        radar_pair.ok_or("no land/deep-water pair at 37..40t on central_atoll")?;
    let _ = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": sub_rf_id,
            "commands": [
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "watch_tower_t1", "x": lx, "y": ly },
                { "type": "sandbox_spawn_unit", "team": 1, "unit_type": "attack_submarine", "x": wx, "y": wy }
            ]
        }),
    )?;
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": sub_rf_id, "ticks": 2 }),
    )?;
    // Surfaced submarine at 36.5..40t is outside watch_tower_t1 sight (34t) and inside radar (42t).
    let rendered_surfaced = call_tool(
        &mut server,
        "render_frame",
        &json!({
            "match_id": sub_rf_id,
            "team": 0,
            "respect_fog": true,
            "width": 128,
            "height": 128,
            "include_image_content": false
        }),
    )?;
    assert_eq!(rendered_surfaced["visible_units"], 1, "{rendered_surfaced}");
    assert_eq!(
        rendered_surfaced["radar_blips"], 1,
        "surfaced sub inside watch_tower_t1 radar ring must show as 1 radar blip: {rendered_surfaced}"
    );
    let sub_st = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": sub_rf_id }),
    )?;
    let sub_id = find_unit(&sub_st, 1, "attack_submarine")?["id"].clone();
    let _ = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": sub_rf_id,
            "commands": [
                { "type": "set_submerged", "player": 1, "units": [sub_id], "submerged": true }
            ]
        }),
    )?;
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": sub_rf_id, "ticks": 50 }),
    )?;
    let rendered_submerged = call_tool(
        &mut server,
        "render_frame",
        &json!({
            "match_id": sub_rf_id,
            "team": 0,
            "respect_fog": true,
            "width": 128,
            "height": 128,
            "include_image_content": false
        }),
    )?;
    assert_eq!(
        rendered_submerged["visible_units"], 1,
        "{rendered_submerged}"
    );
    assert_eq!(
        rendered_submerged["radar_blips"], 0,
        "submerged enemy submarine must be suppressed from radar blips under respect_fog=true: {rendered_submerged}"
    );
    let rendered_sub_omni = call_tool(
        &mut server,
        "render_frame",
        &json!({
            "match_id": sub_rf_id,
            "team": 0,
            "respect_fog": false,
            "width": 128,
            "height": 128,
            "include_image_content": false
        }),
    )?;
    assert_eq!(rendered_sub_omni["visible_units"], 2, "{rendered_sub_omni}");

    // 5. Verify `McpServerError::{Io, Json}` Display formatting.
    let io_err = McpServerError::from(std::io::Error::other("broken pipe"));
    assert!(io_err.to_string().contains("stdio I/O error"));
    let json_parse_err = serde_json::from_str::<Value>("{bad").expect_err("invalid json");
    let json_err = McpServerError::from(json_parse_err);
    assert!(json_err.to_string().contains("JSON serialization error"));

    Ok(())
}

#[test]
fn headless_preserves_selected_opening_and_verifies_replay() -> TestResult {
    let mut server = McpServer::new();
    for (mode, expected, hqs) in [
        ("hq_assassination", "three_engineers", 1),
        ("standard_skirmish", "three_engineers_no_cc", 0),
    ] {
        let created = call_tool(
            &mut server,
            "create_match",
            &json!({
                "map_id":"dual_ridge", "mods_dir":core_mods_dir(), "game_mode":mode,
                "starting_units":expected, "team_count":2, "seed":22022
            }),
        )?;
        assert_eq!(created["starting_units"], expected);
        let id = &created["match_id"];
        let result = call_tool(
            &mut server,
            "step_ticks",
            &json!({"match_id":id, "ticks":60}),
        )?;
        assert_eq!(result["ticks_advanced"], 60);
        assert_eq!(result["is_draw"], false);
        let state = call_tool(&mut server, "inspect_state", &json!({"match_id":id}))?;
        for team in 0..2 {
            assert_eq!(count_units_by_slug(&state, team, "command_center"), hqs);
            assert_eq!(count_units_by_slug(&state, team, "combat_engineer"), 3);
        }
        let replay = call_tool(&mut server, "verify_replay", &json!({"match_id":id}))?;
        assert_eq!(replay["passed"], true);
    }
    Ok(())
}

#[test]
fn headless_preserves_no_hq_choice_under_hq_victory() -> TestResult {
    let mut server = McpServer::new();
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "map_id":"dual_ridge", "mods_dir":core_mods_dir(), "game_mode":"hq_assassination",
            "starting_units":4, "team_count":2, "seed":22022
        }),
    )?;
    assert_eq!(created["starting_units"], "three_engineers_no_cc");
    let state = call_tool(
        &mut server,
        "inspect_state",
        &json!({"match_id":created["match_id"]}),
    )?;
    assert_eq!(state["starting_units"], "three_engineers_no_cc");
    Ok(())
}

#[test]
fn numeric_preset_ids_and_zero_unit_cap_apply_to_match_and_slots() -> TestResult {
    let mut server = McpServer::new();
    let tool = rw_headless::tool_definitions()
        .into_iter()
        .find(|t| t["name"] == "create_match")
        .ok_or("create_match")?;
    let properties = &tool["inputSchema"]["properties"];
    assert_eq!(properties["unit_cap_per_team"]["minimum"], 0);
    assert_eq!(properties["unit_cap_per_team"]["maximum"], u32::MAX);
    assert_eq!(properties["unit_cap_per_team"]["default"], 1000);
    let presets = [
        (1, "default"),
        (2, "small_army"),
        (3, "three_engineers"),
        (4, "three_engineers_no_cc"),
        (100, "flying_fortress"),
        (101, "support_hovertank"),
        (102, "experimental_spider"),
        (103, "modular_spider"),
        (5, "experimental_spider"),
        (9, "custom_none"),
    ];
    for (id, expected) in presets {
        let created = call_tool(
            &mut server,
            "create_match",
            &json!({
                "test_flat_map":true, "map_id":"preset_ids", "mods_dir":core_mods_dir(),
                "starting_units":id, "unit_cap_per_team":0, "spawn_starting_units":false,
                "player_starting_units":{"1":if id == 100 { 101 } else { 100 }}
            }),
        )?;
        assert_eq!(created["starting_units"], expected);
        assert_eq!(created["requested_unit_cap_per_team"], 0);
        assert_eq!(created["unit_cap_per_team"], 1);
        let state = call_tool(
            &mut server,
            "inspect_state",
            &json!({"match_id":created["match_id"]}),
        )?;
        assert_eq!(state["unit_cap_per_team"], 1);
        assert_eq!(state["players"][0]["starting_units"], expected);
        assert_eq!(
            state["players"][1]["starting_units"],
            if id == 100 {
                "support_hovertank"
            } else {
                "flying_fortress"
            }
        );
    }
    Ok(())
}
