//! Wave 3A Headless & MCP Audit Regression Suite.
//!
//! Covers every confirmed production defect in `crates/headless/**` plus Wave 1 handoff `DA-005`
//! and high-priority coverage gaps (`AH-001`..`AH-005`, `HMCP-005`..`HMCP-015`, `HCLI-001`..`HCLI-006`,
//! `DA-005`, `HTST-004`, `HTST-008`, `HTST-010`).

use std::error::Error;
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use rw_headless::mcp::MAX_TOTAL_PENDING_COMMANDS;
#[cfg(unix)]
use rw_headless::paths;
use rw_headless::{
    McpServer, RenderFrameRequest, issue_commands_item_schema, render_world_frame_png,
    run_mod_check,
};
use rw_sim::{MapData, SimWorld, default_cyberpunk_registry};
use rw_types::MatchConfig;
use serde_json::{Value, json};

type TestResult<T = ()> = Result<T, Box<dyn Error>>;

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .map_or_else(|| PathBuf::from("."), Path::to_path_buf)
}

fn core_mods_dir() -> String {
    workspace_root().join("mods").display().to_string()
}

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> TestResult<Self> {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("rw_w3a_{tag}_{}_{nanos}_{seq}", std::process::id()));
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

fn copy_dir_recursive(src: &Path, dst: &Path) -> TestResult {
    fs::create_dir_all(dst)?;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let ty = entry.file_type()?;
        let dst_path = dst.join(entry.file_name());
        if ty.is_dir() {
            copy_dir_recursive(&entry.path(), &dst_path)?;
        } else if ty.is_file() {
            fs::copy(entry.path(), dst_path)?;
        }
    }
    Ok(())
}

fn send_raw_line(server: &mut McpServer, line: &str) -> TestResult<Option<Value>> {
    let mut input = line.to_owned();
    input.push('\n');
    let mut out = Vec::new();
    server.serve_stdio(Cursor::new(input.as_bytes()), &mut out)?;
    let resp_str = String::from_utf8(out)?;
    let trimmed = resp_str.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    Ok(Some(serde_json::from_str(trimmed)?))
}

fn call_rpc(server: &mut McpServer, method: &str, params: &Value) -> TestResult<Value> {
    let req = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": method,
        "params": params
    });
    send_raw_line(server, &serde_json::to_string(&req)?)?
        .ok_or_else(|| format!("missing JSON-RPC response for {method}").into())
}

fn call_tool_raw(server: &mut McpServer, name: &str, arguments: &Value) -> TestResult<Value> {
    call_rpc(
        server,
        "tools/call",
        &json!({ "name": name, "arguments": arguments }),
    )
}

fn call_tool(server: &mut McpServer, name: &str, arguments: &Value) -> TestResult<Value> {
    let resp = call_tool_raw(server, name, arguments)?;
    if let Some(err) = resp.get("error").filter(|v| !v.is_null()) {
        return Err(format!("tool '{name}' returned RPC error: {err}").into());
    }
    assert_eq!(
        resp["result"]["isError"], false,
        "tool '{name}' returned isError=true: {resp}"
    );
    Ok(resp["result"]["structuredContent"].clone())
}

fn call_tool_err_code(server: &mut McpServer, name: &str, arguments: &Value) -> TestResult<i64> {
    let resp = call_tool_raw(server, name, arguments)?;
    let code = resp["error"]["code"]
        .as_i64()
        .ok_or_else(|| format!("expected RPC error from '{name}', got: {resp}"))?;
    Ok(code)
}

#[test]
fn ah001_hcli001_path_confinement_blocks_trailing_slash_and_dot_on_file_symlinks() -> TestResult {
    let tmp = TempDirGuard::new("hcli001")?;
    let inside_target = tmp.path().join("inside.txt");
    fs::write(&inside_target, b"ok")?;

    #[cfg(unix)]
    {
        let escape_link = tmp.path().join("escape_link");
        std::os::unix::fs::symlink("/etc/passwd", &escape_link)?;
        let inside_link = tmp.path().join("inside_link");
        std::os::unix::fs::symlink(&inside_target, &inside_link)?;

        for suffix in ["/", "/.", "/./."] {
            let escape_str = format!("{}{suffix}", escape_link.display());
            let escape_path = Path::new(&escape_str);
            assert!(
                paths::confine_read_path(escape_path).is_err(),
                "confine_read_path must reject trailing '{suffix}' on escaping file symlink"
            );
            assert!(
                paths::confine_write_path(escape_path).is_err(),
                "confine_write_path must reject trailing '{suffix}' on escaping file symlink"
            );
            assert!(
                paths::confine_read_dir(escape_path).is_err(),
                "confine_read_dir must reject trailing '{suffix}' on escaping file symlink"
            );

            let inside_str = format!("{}{suffix}", inside_link.display());
            let inside_path = Path::new(&inside_str);
            assert!(
                paths::confine_write_path(inside_path).is_err(),
                "confine_write_path must reject trailing '{suffix}' on in-root file symlink"
            );
            assert!(
                paths::confine_read_path(inside_path).is_err(),
                "confine_read_path must reject trailing '{suffix}' on file path"
            );
        }
    }
    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies attack_submarine ShallowWater dive, land rejections, and duplicate state rejection"
)]
fn ah002_hmcp001_set_submerged_matches_sim_dive_model_and_shallow_water() -> TestResult {
    let mut server = McpServer::new();
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 3101,
            "map_id": "central_lake",
            "mods_dir": core_mods_dir(),
            "team_count": 2,
            "human_teams": [0],
            "enable_ai_opponents": false,
            "fog_mode": "none",
            "spawn_starting_units": false
        }),
    )?;
    let mid = created["match_id"].as_str().ok_or("match_id")?.to_owned();

    // Find a ShallowWater tile ('~') and a clear Land tile ('.') on central_lake.
    let map_info = call_tool(
        &mut server,
        "inspect_map",
        &json!({ "match_id": mid, "respect_fog": false, "include_terrain": true }),
    )?;
    let rows: Vec<&str> = map_info["terrain_rows"]
        .as_array()
        .ok_or("rows")?
        .iter()
        .filter_map(Value::as_str)
        .collect();
    let mut shallow: Option<(f64, f64)> = None;
    let mut land: Option<(f64, f64)> = None;
    for (y, row) in rows.iter().enumerate() {
        for (x, ch) in row.bytes().enumerate() {
            if shallow.is_none() && ch == b'~' {
                shallow = Some((
                    f64::from(u32::try_from(x)?) + 0.5,
                    f64::from(u32::try_from(y)?) + 0.5,
                ));
            }
            if land.is_none() && x > 5 && y > 5 && ch == b'.' {
                land = Some((
                    f64::from(u32::try_from(x)?) + 0.5,
                    f64::from(u32::try_from(y)?) + 0.5,
                ));
            }
        }
    }
    let (sx, sy) = shallow.ok_or("missing ShallowWater tile")?;
    let (lx, ly) = land.ok_or("missing Land tile")?;

    let sp = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "respect_fog": false,
            "commands": [
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "attack_submarine", "x": sx, "y": sy },
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "amphibious_jet", "x": lx, "y": ly },
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "nautilus", "x": lx + 3.0, "y": ly }
            ]
        }),
    )?;
    assert_eq!(sp["accepted_count"], 3, "{sp}");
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
    let sub_id = units
        .iter()
        .find(|u| u["code_name"] == "core:attack_submarine")
        .ok_or("attack_submarine")?["id"]
        .clone();
    let jet_id = units
        .iter()
        .find(|u| u["code_name"] == "core:amphibious_jet")
        .ok_or("amphibious_jet")?["id"]
        .clone();
    let naut_id = units
        .iter()
        .find(|u| u["code_name"] == "core:nautilus")
        .ok_or("nautilus")?["id"]
        .clone();

    // 1. Attack Submarine spawns submerged (`submerge_target == true`).
    //    Verify duplicate `set_submerged(true)` rejects with `cannot_submerge`,
    //    then surface (`set_submerged(false)`) AND re-dive (`set_submerged(true)`) over ShallowWater!
    let noop_dive = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "respect_fog": false,
            "commands": [
                { "type": "set_submerged", "player": 0, "units": [sub_id], "submerged": true }
            ]
        }),
    )?;
    assert_eq!(noop_dive["accepted_count"], 0, "{noop_dive}");
    assert_eq!(noop_dive["rejected"][0]["code"], "cannot_submerge");

    let surface_sub = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "respect_fog": false,
            "commands": [
                { "type": "set_submerged", "player": 0, "units": [sub_id], "submerged": false }
            ]
        }),
    )?;
    assert_eq!(
        surface_sub["accepted_count"], 1,
        "attack_submarine on ShallowWater must accept set_submerged(false): {surface_sub}"
    );
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": mid, "ticks": 90, "stop_on_winner": false }),
    )?;
    let surf_st = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": mid, "respect_fog": false }),
    )?;
    let surf_sub = surf_st["units"]
        .as_array()
        .ok_or("units")?
        .iter()
        .find(|u| u["id"] == sub_id)
        .ok_or("surf sub")?;
    assert_eq!(
        surf_sub["submerged"], false,
        "attack_submarine must surface over ShallowWater: {surf_sub}"
    );

    // Re-dive over ShallowWater MUST accept `set_submerged(true)` (DiveModel::Submarine)!
    let dive_sub = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "respect_fog": false,
            "commands": [
                { "type": "set_submerged", "player": 0, "units": [sub_id], "submerged": true }
            ]
        }),
    )?;
    assert_eq!(
        dive_sub["accepted_count"], 1,
        "attack_submarine on ShallowWater must accept set_submerged(true): {dive_sub}"
    );

    // 2. AmphibiousJet and Nautilus over dry Land MUST reject `set_submerged(true)` with `requires_deep_water`.
    let dive_land = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "respect_fog": false,
            "commands": [
                { "type": "set_submerged", "player": 0, "units": [jet_id], "submerged": true },
                { "type": "set_submerged", "player": 0, "units": [naut_id], "submerged": true }
            ]
        }),
    )?;
    assert_eq!(dive_land["accepted_count"], 0, "{dive_land}");
    assert_eq!(dive_land["rejected"][0]["code"], "requires_deep_water");
    assert_eq!(dive_land["rejected"][1]["code"], "requires_deep_water");

    // 3. Step until Attack Submarine finishes diving over ShallowWater!
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": mid, "ticks": 90, "stop_on_winner": false }),
    )?;
    let post = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": mid, "respect_fog": false }),
    )?;
    let post_sub = post["units"]
        .as_array()
        .ok_or("units")?
        .iter()
        .find(|u| u["id"] == sub_id)
        .ok_or("post sub")?;
    assert_eq!(
        post_sub["submerged"], true,
        "attack_submarine must submerge over ShallowWater: {post_sub}"
    );
    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies pickup_passenger admission/execution, water unload rejection, and cancel_unload_transport"
)]
fn ah003_hmcp002_hmcp007_htst004_pickup_passenger_and_cancel_unload_transport() -> TestResult {
    let mut server = McpServer::new();
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 3102,
            "map_id": "central_lake",
            "mods_dir": core_mods_dir(),
            "team_count": 2,
            "human_teams": [0],
            "enable_ai_opponents": false,
            "fog_mode": "none",
            "spawn_starting_units": false
        }),
    )?;
    let mid = created["match_id"].as_str().ok_or("match_id")?.to_owned();

    // Find a DeepWater tile ('W') and clear land tiles for transport tests.
    let map_info = call_tool(
        &mut server,
        "inspect_map",
        &json!({ "match_id": mid, "respect_fog": false, "include_terrain": true }),
    )?;
    let rows: Vec<&str> = map_info["terrain_rows"]
        .as_array()
        .ok_or("rows")?
        .iter()
        .filter_map(Value::as_str)
        .collect();
    let mut deep_water: Option<(f64, f64)> = None;
    for (y, row) in rows.iter().enumerate() {
        for (x, ch) in row.bytes().enumerate() {
            if ch == b'W' {
                deep_water = Some((
                    f64::from(u32::try_from(x)?) + 0.5,
                    f64::from(u32::try_from(y)?) + 0.5,
                ));
                break;
            }
        }
        if deep_water.is_some() {
            break;
        }
    }
    let (wx, wy) = deep_water.ok_or("missing DeepWater tile")?;

    let sp = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "respect_fog": false,
            "commands": [
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "dropship", "x": 16.0, "y": 14.0 },
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "tank", "x": 17.0, "y": 14.0 },
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "command_center", "x": 22.0, "y": 14.0 },
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "gunship", "x": 26.0, "y": 14.0 },
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "dropship", "x": wx, "y": wy },
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "hovertank", "x": wx + 0.5, "y": wy }
            ]
        }),
    )?;
    assert_eq!(sp["accepted_count"], 6, "{sp}");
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
    let dropship_land = units
        .iter()
        .find(|u| u["code_name"] == "core:dropship" && u["x"].as_f64().unwrap_or(0.0) < 30.0)
        .ok_or("land dropship")?["id"]
        .clone();
    let dropship_water = units
        .iter()
        .find(|u| u["code_name"] == "core:dropship" && u["id"] != dropship_land)
        .ok_or("water dropship")?["id"]
        .clone();
    let tank_id = units
        .iter()
        .find(|u| u["code_name"] == "core:tank")
        .ok_or("tank")?["id"]
        .clone();
    let cc_id = units
        .iter()
        .find(|u| u["code_name"] == "core:command_center")
        .ok_or("cc")?["id"]
        .clone();
    let gunship_id = units
        .iter()
        .find(|u| u["code_name"] == "core:gunship")
        .ok_or("gunship")?["id"]
        .clone();
    let hover_id = units
        .iter()
        .find(|u| u["code_name"] == "core:hovertank")
        .ok_or("hovertank")?["id"]
        .clone();

    // 1. AH-003: `pickup_passenger` rejects non-transport, structure, self, and incompatible domain.
    let bad_pickups = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "respect_fog": false,
            "commands": [
                { "type": "pickup_passenger", "player": 0, "transports": [tank_id], "passenger": tank_id },
                { "type": "pickup_passenger", "player": 0, "transports": [dropship_land], "passenger": cc_id },
                { "type": "pickup_passenger", "player": 0, "transports": [dropship_land], "passenger": dropship_land },
                { "type": "pickup_passenger", "player": 0, "transports": [dropship_land], "passenger": gunship_id }
            ]
        }),
    )?;
    assert_eq!(bad_pickups["accepted_count"], 0, "{bad_pickups}");
    assert_eq!(bad_pickups["rejected"][0]["code"], "not_a_transport");
    assert_eq!(bad_pickups["rejected"][1]["code"], "invalid_passenger");
    assert_eq!(bad_pickups["rejected"][2]["code"], "invalid_passenger");
    assert_eq!(
        bad_pickups["rejected"][3]["code"],
        "incompatible_passenger_domain"
    );

    // 2. HTST-004: Valid `pickup_passenger` embarks the tank (and water dropship embarks hovertank).
    let ok_pickups = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "respect_fog": false,
            "commands": [
                { "type": "pickup_passenger", "player": 0, "transports": [dropship_land], "passenger": tank_id },
                { "type": "pickup_passenger", "player": 0, "transports": [dropship_water], "passenger": hover_id }
            ]
        }),
    )?;
    assert_eq!(ok_pickups["accepted_count"], 2, "{ok_pickups}");
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": mid, "ticks": 120, "stop_on_winner": false }),
    )?;
    let loaded_st = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": mid, "respect_fog": false }),
    )?;
    let loaded_units = loaded_st["units"].as_array().ok_or("units")?;
    let ds_land_st = loaded_units
        .iter()
        .find(|u| u["id"] == dropship_land)
        .ok_or("ds_land")?;
    let ds_water_st = loaded_units
        .iter()
        .find(|u| u["id"] == dropship_water)
        .ok_or("ds_water")?;
    assert_eq!(
        ds_land_st["cargo_count"], 1,
        "pickup_passenger must embark tank: {ds_land_st}"
    );
    assert_eq!(
        ds_water_st["cargo_count"], 1,
        "pickup_passenger must embark hovertank: {ds_water_st}"
    );

    // 3. HMCP-007: `unload_transport_now` over DeepWater MUST reject (`boarding_unavailable`),
    //    and `cancel_unload_transport` when not unloading MUST reject (`not_unloading`).
    let water_unload = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "respect_fog": false,
            "commands": [
                { "type": "unload_transport_now", "player": 0, "transports": [dropship_water] },
                { "type": "cancel_unload_transport", "player": 0, "transports": [dropship_land] }
            ]
        }),
    )?;
    assert_eq!(water_unload["accepted_count"], 0, "{water_unload}");
    assert_eq!(water_unload["rejected"][0]["code"], "boarding_unavailable");
    assert_eq!(water_unload["rejected"][1]["code"], "not_unloading");

    // 4. HTST-004: Start `unload_transport_now` over land, verify `unloading_active == true`,
    //    reject duplicate (`already_unloading`), then execute `cancel_unload_transport` and verify
    //    `unloading_active == false` + `cargo_count == 1` + `verify_replay` passes!
    let start_unload = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "respect_fog": false,
            "commands": [
                { "type": "unload_transport_now", "player": 0, "transports": [dropship_land] },
                { "type": "unload_transport_now", "player": 0, "transports": [dropship_land] }
            ]
        }),
    )?;
    assert_eq!(start_unload["accepted_count"], 1, "{start_unload}");
    assert_eq!(start_unload["rejected"][0]["code"], "already_unloading");
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": mid, "ticks": 1, "stop_on_winner": false }),
    )?;
    let cancel_unload = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "respect_fog": false,
            "commands": [
                { "type": "cancel_unload_transport", "player": 0, "transports": [dropship_land] }
            ]
        }),
    )?;
    assert_eq!(cancel_unload["accepted_count"], 1, "{cancel_unload}");
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": mid, "ticks": 5, "stop_on_winner": false }),
    )?;
    let post_cancel = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": mid, "respect_fog": false }),
    )?;
    let ds_after = post_cancel["units"]
        .as_array()
        .ok_or("units")?
        .iter()
        .find(|u| u["id"] == dropship_land)
        .ok_or("ds_after")?;
    assert_eq!(ds_after["unloading_active"], false, "{ds_after}");
    assert_eq!(ds_after["cargo_count"], 1, "{ds_after}");

    let verified = call_tool(&mut server, "verify_replay", &json!({ "match_id": mid }))?;
    assert_eq!(verified["passed"], true, "{verified}");
    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies production_completed redacts hidden enemy producer handle under fog"
)]
fn ah004_hmcp003_production_completed_redacts_fogged_enemy_producer_handle() -> TestResult {
    let mut server = McpServer::new();
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 3103,
            "map_id": "prod_fog_leak_arena",
            "test_flat_map": true,
            "mods_dir": core_mods_dir(),
            "team_count": 2,
            "human_teams": [0, 1],
            "enable_ai_opponents": false,
            "fog_mode": "los",
            "starting_credits": 20_000,
            "spawn_starting_units": false
        }),
    )?;
    let mid = created["match_id"].as_str().ok_or("match_id")?.to_owned();

    // `support_hovertank` (mobile hover producer, radius=2.25, factory_speed=3.0) spawns produced
    // units at `pos + (radius + 3.5, 0) = +5.75t` east!
    // Place Team 1 `support_hovertank` at (20.5, 32.5) -> spawns `scout` at (26.25, 32.5).
    // Place Team 0 `tank` (`sight_range = 15.0`) at (38.5, 32.5):
    // distance to `support_hovertank` = 18.0t > 15.0 (HIDDEN), distance to `scout` = 12.25t < 15.0 (VISIBLE!).
    let sp = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "respect_fog": false,
            "commands": [
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "tank", "x": 38.5, "y": 32.5 },
                { "type": "sandbox_spawn_unit", "team": 1, "unit_type": "support_hovertank", "x": 20.5, "y": 32.5 }
            ]
        }),
    )?;
    assert_eq!(sp["accepted_count"], 2, "{sp}");
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": mid, "ticks": 3, "stop_on_winner": false }),
    )?;
    let fog_pre = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": mid, "perspective_team": 0, "respect_fog": true }),
    )?;
    assert!(
        fog_pre["units"]
            .as_array()
            .ok_or("units")?
            .iter()
            .all(|u| u["team"] == 0),
        "enemy support_hovertank at 18.0t must be hidden from Team 0 before production completes: {fog_pre}"
    );
    let omni_pre = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": mid, "respect_fog": false }),
    )?;
    let fac_id = omni_pre["units"]
        .as_array()
        .ok_or("units")?
        .iter()
        .find(|u| u["team"] == 1 && u["code_name"] == "core:support_hovertank")
        .ok_or("enemy support_hovertank")?["id"]
        .clone();

    let queue = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "respect_fog": false,
            "commands": [
                { "type": "set_stance", "player": 1, "units": [fac_id], "stance": "hold_position" },
                { "type": "queue_unit", "player": 1, "factory": fac_id, "unit_type": "scout" }
            ]
        }),
    )?;
    assert_eq!(queue["accepted_count"], 2, "{queue}");

    let stepped = call_tool(
        &mut server,
        "step_ticks",
        &json!({
            "match_id": mid,
            "ticks": 450,
            "perspective_team": 0,
            "respect_fog": true,
            "stop_on_winner": false
        }),
    )?;
    let prod_events = stepped["events"]["production_completed"]
        .as_array()
        .ok_or("production_completed")?;
    assert!(
        !prod_events.is_empty(),
        "visible produced enemy unit should emit production_completed event: {stepped}"
    );
    for ev in prod_events {
        if ev["team"] == 1 {
            assert!(
                ev["producer"].is_null(),
                "fogged enemy factory UnitId MUST be redacted to null in production_completed: {ev}"
            );
        }
    }
    Ok(())
}

#[test]
fn ah005_hmcp004_step_ticks_perspective_never_mutates_simulation_execution() -> TestResult {
    let run_branch = |pass_perspective: bool| -> TestResult<Value> {
        let mut server = McpServer::new();
        let created = call_tool(
            &mut server,
            "create_match",
            &json!({
                "seed": 3104,
                "map_id": "central_lake",
                "mods_dir": core_mods_dir(),
                "team_count": 2,
                "human_teams": [0],
                "enable_ai_opponents": false,
                "fog_mode": "los",
                "starting_credits": 20_000,
                "spawn_starting_units": true
            }),
        )?;
        let mid = created["match_id"].as_str().ok_or("match_id")?.to_owned();
        let full = call_tool(
            &mut server,
            "inspect_state",
            &json!({ "match_id": mid, "respect_fog": false }),
        )?;
        let units = full["units"].as_array().ok_or("units")?;
        let builder_id = units
            .iter()
            .find(|u| u["team"] == 0 && u["code_name"] == "core:builder")
            .ok_or("builder")?["id"]
            .clone();
        let enemy = units.iter().find(|u| u["team"] == 1).ok_or("enemy")?;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "map tile coordinates fit comfortably in i32"
        )]
        let ex = enemy["x"].as_f64().ok_or("ex")?.floor() as i32;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "map tile coordinates fit comfortably in i32"
        )]
        let ey = enemy["y"].as_f64().ok_or("ey")?.floor() as i32;

        // Schedule a future-tick build on an unexplored tile with `respect_fog: false` (omniscient).
        let issued = call_tool(
            &mut server,
            "issue_commands",
            &json!({
                "match_id": mid,
                "respect_fog": false,
                "commands": [{
                    "type": "build_structure",
                    "tick": 4,
                    "player": 0,
                    "builder": builder_id,
                    "structure": "land_factory_t1",
                    "tile_x": ex,
                    "tile_y": ey
                }]
            }),
        )?;
        assert_eq!(issued["accepted_count"], 1, "{issued}");

        let step_args = if pass_perspective {
            json!({ "match_id": mid, "ticks": 6, "perspective_team": 0, "stop_on_winner": false })
        } else {
            json!({ "match_id": mid, "ticks": 6, "stop_on_winner": false })
        };
        let _ = call_tool(&mut server, "step_ticks", &step_args)?;
        let final_state = call_tool(
            &mut server,
            "inspect_state",
            &json!({ "match_id": mid, "respect_fog": false }),
        )?;
        Ok(final_state["checksums"].clone())
    };

    let omni_checksums = run_branch(false)?;
    let persp_checksums = run_branch(true)?;
    assert_eq!(
        omni_checksums, persp_checksums,
        "step_ticks(perspective_team: 0) must NEVER mutate simulation execution or checksums"
    );
    Ok(())
}

#[test]
fn da005_live_mcp_survival_match_wires_custom_survival_rosters_and_replays() -> TestResult {
    let tmp = TempDirGuard::new("da005_survival")?;
    let mods_dir = tmp.path().join("mods");
    copy_dir_recursive(&workspace_root().join("mods/core"), &mods_dir.join("core"))?;
    let pack_dir = mods_dir.join("custom_surv");
    fs::create_dir_all(pack_dir.join("data/game_modes"))?;
    fs::write(
        pack_dir.join("mod.toml"),
        "id = \"custom_surv\"\nname = \"Custom Survival\"\nversion = \"0.1.0\"\n[dependencies]\ncore = \"^1.0.0\"\n",
    )?;
    fs::write(
        pack_dir.join("data/game_modes/game_modes.toml"),
        r#"[[game_modes]]
code_name = "hover_survival"
display_name = "Hover Survival"
description = "Survival mode with custom hovertank normal & boss rosters"
allow_no_hq_start = false
is_sandbox = false
allow_nukes = false
experimental_wars = false
starting_credits = 4000
income_multiplier_pct = 100
fog_of_war = false
nukes_enabled = false
max_players = 4
tech_level_cap = 3
win_condition = "hq_kill"

[game_modes.extra_rules]
is_survival = "true"
survival_classic_waves = "false"
survival_difficulty = "0"
survival_normal_roster = "core:hovertank:1.0"
survival_boss_roster = "core:heavy_hovertank:1.0"
"#,
    )?;

    let mut server = McpServer::new();
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 3105,
            "map_id": "surv_roster_arena",
            "test_flat_map": true,
            "mods_dir": mods_dir.to_string_lossy(),
            "game_mode": "custom_surv:hover_survival",
            "team_count": 1,
            "human_teams": [0],
            "enable_ai_opponents": false,
            "spawn_starting_units": true
        }),
    )?;
    let mid = created["match_id"].as_str().ok_or("match_id")?.to_owned();

    // Advance past Wave 1 spawn (~65s = 3,900 ticks) and verify spawned attackers come strictly
    // from the custom `core:hovertank` roster!
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": mid, "ticks": 4_200, "stop_on_winner": false }),
    )?;
    let st = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": mid, "respect_fog": false }),
    )?;
    let wave_units: Vec<&str> = st["units"]
        .as_array()
        .ok_or("units")?
        .iter()
        .filter(|u| u["team"] != 0)
        .filter_map(|u| u["code_name"].as_str())
        .collect();
    assert!(
        !wave_units.is_empty(),
        "custom survival wave 1 must spawn enemy units: {st}"
    );
    assert!(
        wave_units.iter().all(|&c| c == "core:hovertank"),
        "custom survival_normal_roster must spawn only core:hovertank, got: {wave_units:?}"
    );

    // Save -> Load -> Verify replay bit-identity!
    let save_path = tmp.path().join("custom_surv.rws");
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
    let loaded_mid = loaded["match_id"].as_str().ok_or("loaded mid")?;
    let verified = call_tool(
        &mut server,
        "verify_replay",
        &json!({ "match_id": loaded_mid }),
    )?;
    assert_eq!(verified["passed"], true, "{verified}");
    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end verification of HMCP-005..015 schema, parser, admission, and JSON-RPC fixes"
)]
fn hmcp005_hmcp006_hmcp008_hmcp009_hmcp011_hmcp012_hmcp013_hmcp015_regressions() -> TestResult {
    let mut server = McpServer::new();

    // HMCP-013: JSON-RPC 2.0 `-32600` vs `-32700` vs `-32601`, invalid jsonrpc without id, non-scalar id.
    let syntax_err = send_raw_line(&mut server, "{not valid json")?.ok_or("syntax err")?;
    assert_eq!(syntax_err["error"]["code"], -32700, "{syntax_err}");

    for bad_req in [
        "{}",
        "[]",
        "{\"jsonrpc\":\"2.0\"}",
        "{\"jsonrpc\":\"1.0\",\"method\":\"ping\"}",
        "{\"jsonrpc\":\"2.0\",\"id\":true,\"method\":\"ping\"}",
        "{\"jsonrpc\":\"2.0\",\"id\":[1],\"method\":\"ping\"}",
    ] {
        let resp = send_raw_line(&mut server, bad_req)?
            .ok_or_else(|| format!("expected -32600 response for {bad_req}"))?;
        assert_eq!(
            resp["error"]["code"], -32600,
            "expected -32600 for {bad_req}, got {resp}"
        );
    }
    let unknown_method = call_rpc(&mut server, "nonexistent/method", &json!({}))?;
    assert_eq!(unknown_method["error"]["code"], -32601, "{unknown_method}");

    // HMCP-005 & HMCP-012: Schema checks (EnqueuePending, sandbox_set_freeze_ai.enabled, stance aliases).
    let item_schema = issue_commands_item_schema();
    let item_schema_str = serde_json::to_string(&item_schema)?;
    assert!(
        item_schema_str.contains("\"EnqueuePending\""),
        "canonical schema must expose EnqueuePending"
    );
    let one_of = item_schema["oneOf"].as_array().ok_or("oneOf")?;
    let freeze_schema = one_of
        .iter()
        .find(|v| v["properties"]["type"]["const"] == "sandbox_set_freeze_ai")
        .ok_or("freeze schema")?;
    assert!(
        freeze_schema["properties"].get("enabled").is_some(),
        "sandbox_set_freeze_ai schema must declare 'enabled' property"
    );
    let stance_schema = one_of
        .iter()
        .find(|v| v["properties"]["type"]["const"] == "set_stance")
        .ok_or("stance schema")?;
    let stance_vals: Vec<&str> = stance_schema["properties"]["stance"]["enum"]
        .as_array()
        .ok_or("stance enum")?
        .iter()
        .filter_map(Value::as_str)
        .collect();
    assert!(stance_vals.contains(&"defensive"));
    assert!(stance_vals.contains(&"only_in_range"));

    // HMCP-011: `parse_starting_units` rejects arbitrary integers and maps "6"/"7"/"8" accurately.
    for bad_su in [json!(999), json!(0), json!(-5), json!(42)] {
        let code = call_tool_err_code(
            &mut server,
            "create_match",
            &json!({
                "seed": 3111,
                "map_id": "bad_su_flat",
                "test_flat_map": true,
                "starting_units": bad_su
            }),
        )?;
        assert_eq!(code, -32602, "starting_units={bad_su} must return -32602");
    }
    for (num_str, expected_slug) in [
        ("6", "modular_spider"),
        ("7", "flying_fortress"),
        ("8", "support_hovertank"),
    ] {
        let m = call_tool(
            &mut server,
            "create_match",
            &json!({
                "seed": 3112,
                "map_id": "good_su_flat",
                "test_flat_map": true,
                "mods_dir": core_mods_dir(),
                "starting_units": num_str,
                "spawn_starting_units": false
            }),
        )?;
        assert_eq!(
            m["starting_units"], expected_slug,
            "starting_units='{num_str}' must map to '{expected_slug}'"
        );
    }

    // HMCP-012: `share_opt_out_players` enforces `slot_id < slot_count`.
    let bad_opt_out = call_tool_err_code(
        &mut server,
        "create_match",
        &json!({
            "seed": 3113,
            "map_id": "opt_out_flat",
            "test_flat_map": true,
            "team_count": 2,
            "share_opt_out_players": [9]
        }),
    )?;
    assert_eq!(bad_opt_out, -32602);

    // Create a 3-slot match (player 0 + ally player 1 on team 0, spectator player 2) for HMCP-005/006/008/009/012/015.
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 3114,
            "map_id": "hmcp_reg_arena",
            "test_flat_map": true,
            "mods_dir": core_mods_dir(),
            "team_count": 3,
            "alliances": [0, 0, 1],
            "spectators": [2],
            "human_teams": [0, 1],
            "shared_control": true,
            "fog_mode": "los",
            "starting_credits": 50_000,
            "spawn_starting_units": false
        }),
    )?;
    let mid = created["match_id"].as_str().ok_or("match_id")?.to_owned();

    // HMCP-005: `EnqueuePending` canonical command decodes cleanly and runs raw validation.
    let enq_bad = call_tool_err_code(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "respect_fog": false,
            "commands": [{
                "EnqueuePending": {
                    "tick": 1,
                    "sequence": 1,
                    "player": 0,
                    "command": { "QueueProduction": { "factory": { "index": 0, "generation": 1 }, "unit_type": 1, "count": 9999 } }
                }
            }]
        }),
    )?;
    assert_eq!(
        enq_bad, -32602,
        "EnqueuePending must enforce raw player command bounds"
    );
    let enq_ok = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "respect_fog": false,
            "commands": [{
                "EnqueuePending": {
                    "tick": 2,
                    "sequence": 1,
                    "player": 1,
                    "command": "Surrender"
                }
            }]
        }),
    )?;
    assert_eq!(enq_ok["accepted_count"], 1, "{enq_ok}");

    // HMCP-012: Observer omitting `team` on `sandbox_spawn_unit` returns structured `rejected` (not -32602),
    // and under `respect_fog: true` returns `sandbox_forbidden_under_fog`.
    let spec_sandbox = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "respect_fog": false,
            "commands": [
                { "type": "sandbox_spawn_unit", "player": 2, "unit_type": "tank", "x": 10.0, "y": 10.0 }
            ]
        }),
    )?;
    assert_eq!(spec_sandbox["accepted_count"], 0, "{spec_sandbox}");
    assert_eq!(spec_sandbox["rejected"][0]["code"], "spectator_forbidden");

    let fog_sandbox = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "respect_fog": true,
            "commands": [
                { "type": "sandbox_spawn_unit", "player": 2, "unit_type": "tank", "x": 10.0, "y": 10.0 }
            ]
        }),
    )?;
    assert_eq!(fog_sandbox["accepted_count"], 0, "{fog_sandbox}");
    assert_eq!(
        fog_sandbox["rejected"][0]["code"],
        "sandbox_forbidden_under_fog"
    );

    // Spawn units for HMCP-006/008/009/012/015 checks.
    let sp = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "respect_fog": false,
            "commands": [
                { "type": "sandbox_spawn_unit", "team": 0, "owner": 0, "unit_type": "builder", "x": 14.0, "y": 14.0 },
                { "type": "sandbox_spawn_unit", "team": 0, "owner": 0, "unit_type": "command_center", "x": 10.0, "y": 10.0 },
                { "type": "sandbox_spawn_unit", "team": 0, "owner": 0, "unit_type": "extractor_overclocked", "x": 20.0, "y": 14.0 },
                { "type": "sandbox_spawn_unit", "team": 0, "owner": 0, "unit_type": "dropship", "x": 26.0, "y": 14.0 },
                { "type": "sandbox_spawn_unit", "team": 0, "owner": 0, "unit_type": "tank", "x": 27.0, "y": 14.0 },
                { "type": "sandbox_spawn_unit", "team": 0, "owner": 0, "unit_type": "modular_spider", "x": 32.0, "y": 14.0 }
            ]
        }),
    )?;
    assert_eq!(sp["accepted_count"], 6, "{sp}");
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": mid, "ticks": 1, "stop_on_winner": false }),
    )?;
    let st = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": mid, "respect_fog": false }),
    )?;
    let units = st["units"].as_array().ok_or("units")?;
    let builder_id = units
        .iter()
        .find(|u| u["code_name"] == "core:builder")
        .ok_or("builder")?["id"]
        .clone();
    let cc_id = units
        .iter()
        .find(|u| u["code_name"] == "core:command_center")
        .ok_or("cc")?["id"]
        .clone();
    let ext_id = units
        .iter()
        .find(|u| u["code_name"] == "core:extractor_overclocked")
        .ok_or("ext")?["id"]
        .clone();
    let dropship_id = units
        .iter()
        .find(|u| u["code_name"] == "core:dropship")
        .ok_or("dropship")?["id"]
        .clone();
    let tank_id = units
        .iter()
        .find(|u| u["code_name"] == "core:tank")
        .ok_or("tank")?["id"]
        .clone();
    let spider_id = units
        .iter()
        .find(|u| u["code_name"] == "core:modular_spider")
        .ok_or("spider")?["id"]
        .clone();

    // HMCP-012: `reclaim` with unknown `target` returns structured rejected `"unknown_unit_id"`, NOT -32602!
    let reclaim_unk = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "respect_fog": false,
            "commands": [
                { "type": "reclaim", "player": 0, "builders": [builder_id], "target": { "index": 99_999, "generation": 1 } }
            ]
        }),
    )?;
    assert_eq!(reclaim_unk["accepted_count"], 0, "{reclaim_unk}");
    assert_eq!(reclaim_unk["rejected"][0]["code"], "unknown_unit_id");

    // HMCP-009: `guard` rejects structure actor (`command_center`) with `cannot_guard`, and embarked target with `unit_embarked`.
    let guard_struct = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "respect_fog": false,
            "commands": [
                { "type": "guard", "player": 0, "units": [cc_id], "target": builder_id }
            ]
        }),
    )?;
    assert_eq!(guard_struct["accepted_count"], 0, "{guard_struct}");
    assert_eq!(guard_struct["rejected"][0]["code"], "cannot_guard");

    // Embark tank in dropship, then verify guarding embarked target & guarding with embarked actor reject!
    let _ = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "respect_fog": false,
            "commands": [
                { "type": "load_transport", "player": 0, "transport": dropship_id, "units": [tank_id] }
            ]
        }),
    )?;
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": mid, "ticks": 120, "stop_on_winner": false }),
    )?;
    let guard_emb = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "respect_fog": false,
            "commands": [
                { "type": "guard", "player": 0, "units": [builder_id], "target": tank_id },
                { "type": "guard", "player": 0, "units": [tank_id], "target": builder_id }
            ]
        }),
    )?;
    assert_eq!(guard_emb["accepted_count"], 0, "{guard_emb}");
    assert_eq!(guard_emb["rejected"][0]["code"], "unit_embarked");
    assert_eq!(guard_emb["rejected"][1]["code"], "unit_embarked");

    // HMCP-006: Unshifted same-builder replacement of a queued BuildBlueprint succeeds under `respect_fog: false`!
    let queue_bp = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "respect_fog": false,
            "commands": [
                { "type": "move", "player": 0, "units": [builder_id], "x": 14.0, "y": 24.0 },
                { "type": "build_structure", "player": 0, "builders": [builder_id], "structure": "land_factory_t1", "tile_x": 38, "tile_y": 38, "queued": true }
            ]
        }),
    )?;
    assert_eq!(queue_bp["accepted_count"], 2, "{queue_bp}");
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": mid, "ticks": 2, "stop_on_winner": false }),
    )?;
    let replace_bp = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "respect_fog": false,
            "commands": [
                { "type": "build_structure", "player": 0, "builders": [builder_id], "structure": "land_factory_t1", "tile_x": 38, "tile_y": 38, "queued": false }
            ]
        }),
    )?;
    assert_eq!(
        replace_bp["accepted_count"], 1,
        "unshifted same-builder replacement of queued blueprint must succeed under respect_fog=false: {replace_bp}"
    );

    // HMCP-008: Same-tick `[revert_structure, revert_structure]` rejects 2nd with `already_upgrading`;
    // `[revert_structure, cancel_construction]` succeeds; `[cancel_construction, cancel_construction]` rejects 2nd!
    let rev_batch = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "respect_fog": false,
            "commands": [
                { "type": "revert_structure", "player": 0, "structure": ext_id },
                { "type": "revert_structure", "player": 0, "structure": ext_id },
                { "type": "cancel_construction", "player": 0, "structure": ext_id },
                { "type": "cancel_construction", "player": 0, "structure": ext_id }
            ]
        }),
    )?;
    assert_eq!(rev_batch["accepted_count"], 2, "{rev_batch}");
    assert_eq!(rev_batch["rejected"][0]["code"], "already_upgrading");
    assert_eq!(rev_batch["rejected"][1]["code"], "not_under_construction");

    // HMCP-008: Modular Spider `CancelKind` during cooldown on incomplete slot must NOT be blocked by cooldown precedence!
    // Install a slot, cancel it immediately to trigger cooldown, install another slot (or test slot cooldown behavior).
    let mod_install = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "respect_fog": false,
            "commands": [
                { "type": "modular_slot_action", "player": 0, "unit": spider_id, "slot_index": 0, "action": "install:gun_turret" },
                { "type": "modular_slot_action", "player": 0, "unit": spider_id, "slot_index": 0, "action": "cancel" }
            ]
        }),
    )?;
    assert_eq!(mod_install["accepted_count"], 2, "{mod_install}");
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": mid, "ticks": 1, "stop_on_winner": false }),
    )?;
    let cd_rej = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "respect_fog": false,
            "commands": [
                { "type": "modular_slot_action", "player": 0, "unit": spider_id, "slot_index": 0, "action": "install:gun_turret" }
            ]
        }),
    )?;
    assert_eq!(cd_rej["accepted_count"], 0, "{cd_rej}");
    assert_eq!(cd_rej["rejected"][0]["code"], "slot_on_cooldown");

    Ok(())
}

#[test]
fn hcli003_hcli005_hcli006_mod_check_tmx_case_and_render_nonfinite() -> TestResult {
    let tmp = TempDirGuard::new("hcli_checks")?;
    let core_mods = workspace_root().join("mods");

    // HCLI-003: `run_mod_check` with `--core-mods-dir` MUST FAIL on empty dir and root-level legacy `.ini` dir!
    let empty_dir = tmp.path().join("empty_mods");
    fs::create_dir_all(&empty_dir)?;
    let empty_report = run_mod_check(&empty_dir, Some(&core_mods));
    assert!(
        !empty_report.valid,
        "run_mod_check with --core-mods-dir must FAIL on empty dir: {empty_report:?}"
    );

    let legacy_ini_dir = tmp.path().join("legacy_ini_mod");
    fs::create_dir_all(&legacy_ini_dir)?;
    fs::write(
        legacy_ini_dir.join("mod-info.txt"),
        "[mod]\ntitle: Legacy\n",
    )?;
    fs::write(legacy_ini_dir.join("sample_unit.ini"), "[core]\nname: x\n")?;
    let legacy_report = run_mod_check(&legacy_ini_dir, Some(&core_mods));
    assert!(
        !legacy_report.valid,
        "run_mod_check with --core-mods-dir must FAIL on root-level legacy .ini package: {legacy_report:?}"
    );

    // HCLI-005: Case-insensitive `.TMX` suffix resolves installed `dual_ridge` cleanly (never synthetic!).
    let mut server = McpServer::new();
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 3120,
            "map_id": "dual_ridge.TMX",
            "test_flat_map": true,
            "mods_dir": core_mods_dir(),
            "spawn_starting_units": false
        }),
    )?;
    assert_eq!(
        created["map_id"], "dual_ridge",
        "dual_ridge.TMX must resolve installed 'dual_ridge', not synthetic flat map: {created}"
    );
    assert_eq!(created["map_source"], "maps", "{created}");

    // HCLI-006: Direct `render_world_frame_png` rejects `NaN`/`Inf` center and `NaN`/`Inf`/`<= 0` zoom!
    let reg = Arc::new(default_cyberpunk_registry());
    let world = SimWorld::with_world(
        MapData::flat_industrial(24, 24),
        reg,
        7,
        2,
        MatchConfig::default_skirmish(7, "render_nan_test"),
    );
    assert!(
        render_world_frame_png(
            &world,
            RenderFrameRequest {
                width: 128,
                height: 128,
                center: Some([f32::NAN, 10.0]),
                ..RenderFrameRequest::default()
            },
            None,
        )
        .is_err()
    );
    assert!(
        render_world_frame_png(
            &world,
            RenderFrameRequest {
                width: 128,
                height: 128,
                center: Some([10.0, f32::INFINITY]),
                ..RenderFrameRequest::default()
            },
            None,
        )
        .is_err()
    );
    for bad_zoom in [f32::NAN, f32::INFINITY, 0.0, -2.0] {
        assert!(
            render_world_frame_png(
                &world,
                RenderFrameRequest {
                    width: 128,
                    height: 128,
                    zoom: Some(bad_zoom),
                    ..RenderFrameRequest::default()
                },
                None,
            )
            .is_err(),
            "zoom={bad_zoom} must be rejected"
        );
    }
    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies live stance suppression, negative rejection codes, pending command cap, and cliff LOS occlusion"
)]
fn htst004_htst008_htst010_negative_rejection_codes_cliff_los_and_stance_suppression() -> TestResult
{
    let mut server = McpServer::new();

    // 1. HTST-010: Live stance firing suppression (`HoldFire` vs `Aggressive`) & `MAX_TOTAL_PENDING_COMMANDS`.
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 3130,
            "map_id": "stance_arena",
            "test_flat_map": true,
            "mods_dir": core_mods_dir(),
            "team_count": 2,
            "human_teams": [0, 1],
            "enable_ai_opponents": false,
            "fog_mode": "none",
            "starting_credits": 50_000,
            "spawn_starting_units": false
        }),
    )?;
    let mid = created["match_id"].as_str().ok_or("match_id")?.to_owned();
    let sp = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "respect_fog": false,
            "commands": [
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "heavy_tank", "x": 20.0, "y": 20.0 },
                { "type": "sandbox_spawn_unit", "team": 1, "unit_type": "extractor_t1", "x": 24.0, "y": 20.0 },
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "command_center", "x": 10.0, "y": 10.0 },
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "builder", "x": 12.0, "y": 12.0 },
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "nuke_launcher", "x": 40.0, "y": 40.0 },
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "modular_spider", "x": 36.0, "y": 14.0 }
            ]
        }),
    )?;
    assert_eq!(sp["accepted_count"], 6, "{sp}");
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": mid, "ticks": 1, "stop_on_winner": false }),
    )?;
    let st = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": mid, "respect_fog": false }),
    )?;
    let units = st["units"].as_array().ok_or("units")?;
    let tank_id = units
        .iter()
        .find(|u| u["code_name"] == "core:heavy_tank")
        .ok_or("heavy_tank")?["id"]
        .clone();
    let target_id = units
        .iter()
        .find(|u| u["code_name"] == "core:extractor_t1")
        .ok_or("extractor_t1")?["id"]
        .clone();
    let builder_id = units
        .iter()
        .find(|u| u["code_name"] == "core:builder")
        .ok_or("builder")?["id"]
        .clone();
    let silo_id = units
        .iter()
        .find(|u| u["code_name"] == "core:nuke_launcher")
        .ok_or("nuke_launcher")?["id"]
        .clone();
    let spider_id = units
        .iter()
        .find(|u| u["code_name"] == "core:modular_spider")
        .ok_or("modular_spider")?["id"]
        .clone();

    // Set `HoldFire` on heavy_tank -> target takes ZERO damage over 60 ticks!
    let hf = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "respect_fog": false,
            "commands": [{ "type": "set_stance", "player": 0, "units": [tank_id], "stance": "hold_fire" }]
        }),
    )?;
    assert_eq!(hf["accepted_count"], 1);
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": mid, "ticks": 60, "stop_on_winner": false }),
    )?;
    let st_hf = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": mid, "respect_fog": false }),
    )?;
    let target_hf = st_hf["units"]
        .as_array()
        .ok_or("units")?
        .iter()
        .find(|u| u["id"] == target_id)
        .ok_or("target_hf")?;
    assert_eq!(
        target_hf["hp"], target_hf["max_hp"],
        "HoldFire must suppress firing against nearby enemy: {target_hf}"
    );

    // Switch to `Aggressive` -> heavy_tank MUST engage and damage target!
    let agg = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "respect_fog": false,
            "commands": [{ "type": "set_stance", "player": 0, "units": [tank_id], "stance": "aggressive" }]
        }),
    )?;
    assert_eq!(agg["accepted_count"], 1);
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": mid, "ticks": 90, "stop_on_winner": false }),
    )?;
    let st_agg = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": mid, "respect_fog": false }),
    )?;
    let target_agg = st_agg["units"]
        .as_array()
        .ok_or("units")?
        .iter()
        .find(|u| u["id"] == target_id);
    assert!(
        target_agg
            .is_none_or(|t| t["hp"].as_i64().unwrap_or(9999) < t["max_hp"].as_i64().unwrap_or(0)),
        "Aggressive stance must engage nearby enemy"
    );

    // 2. HTST-004: Exercise previously untested CommandRejection codes cleanly in one batch!
    let neg_batch = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "respect_fog": false,
            "commands": [
                { "type": "build_structure", "player": 0, "builders": [builder_id], "structure": "command_center", "tile_x": 18, "tile_y": 10 },
                { "type": "reclaim", "player": 0, "builders": [tank_id], "tile_x": 10, "tile_y": 10 },
                { "type": "repair", "player": 0, "builders": [tank_id], "target": builder_id },
                { "type": "sell_structure", "player": 0, "structure": tank_id },
                { "type": "modular_slot_action", "player": 0, "unit": tank_id, "slot_index": 0, "action": "reclaim" },
                { "type": "modular_slot_action", "player": 0, "unit": spider_id, "slot_index": 0, "action": "reclaim" },
                { "type": "modular_slot_action", "player": 0, "unit": spider_id, "slot_index": 0, "action": "install:gun_turret_t2" },
                { "type": "modular_slot_action", "player": 0, "unit": spider_id, "slot_index": 0, "action": "toggle_anti_nuke" },
                { "type": "reclaim_target", "player": 0, "builders": [builder_id], "target_wreck": { "index": 99_999, "generation": 1 } },
                { "type": "sandbox_spawn_unit", "team": 9, "unit_type": "tank", "x": 10.0, "y": 10.0 },
                { "type": "sandbox_spawn_unit", "team": 0, "owner": 1, "unit_type": "tank", "x": 10.0, "y": 10.0 },
                { "type": "launch_nuke", "player": 0, "silo": silo_id, "x": 10.0, "y": 10.0 },
                { "type": "stop", "player": 9, "units": [tank_id] }
            ]
        }),
    )?;
    assert_eq!(neg_batch["accepted_count"], 0, "{neg_batch}");
    let rej_codes: Vec<&str> = neg_batch["rejected"]
        .as_array()
        .ok_or("rejected")?
        .iter()
        .filter_map(|r| r["code"].as_str())
        .collect();
    let expected_codes = [
        "command_center_limit",
        "builder_cannot_reclaim",
        "builder_cannot_repair",
        "not_a_structure",
        "not_a_modular_unit",
        "slot_empty",
        "invalid_module_kind",
        "invalid_module_action",
        "unknown_wreck_id",
        "invalid_team",
        "invalid_owner",
        "no_stored_nukes",
        "unknown_player",
    ];
    assert_eq!(rej_codes, expected_codes, "{neg_batch}");

    // 3. HTST-010: `MAX_TOTAL_PENDING_COMMANDS` cap returns `-32602` cleanly across ticks.
    let created_cap = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 3131,
            "map_id": "cap_arena",
            "test_flat_map": true,
            "spawn_starting_units": false
        }),
    )?;
    let cap_mid = created_cap["match_id"]
        .as_str()
        .ok_or("cap_mid")?
        .to_owned();
    let batches = MAX_TOTAL_PENDING_COMMANDS / 256;
    for b in 0..batches {
        let tick = 10 + (b as u64);
        let cmds: Vec<Value> = (0..256)
            .map(|_| json!({ "type": "set_share_opt_out", "tick": tick, "player": 0, "opt_out": false }))
            .collect();
        let r = call_tool(
            &mut server,
            "issue_commands",
            &json!({ "match_id": cap_mid, "respect_fog": false, "commands": cmds }),
        )?;
        assert_eq!(r["accepted_count"], 256);
    }
    let overflow_code = call_tool_err_code(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": cap_mid,
            "respect_fog": false,
            "commands": [{ "type": "set_share_opt_out", "tick": 500, "player": 0, "opt_out": false }]
        }),
    )?;
    assert_eq!(overflow_code, -32602);

    // 4. HTST-008: Real-map (`dual_ridge`) cliff LOS occlusion with `elevation_tactics: true`!
    let cliff_m = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 3132,
            "map_id": "dual_ridge",
            "mods_dir": core_mods_dir(),
            "team_count": 2,
            "human_teams": [0],
            "enable_ai_opponents": false,
            "fog_mode": "los",
            "elevation_tactics": true,
            "spawn_starting_units": false
        }),
    )?;
    let cmid = cliff_m["match_id"].as_str().ok_or("cmid")?.to_owned();
    let cmap = call_tool(
        &mut server,
        "inspect_map",
        &json!({ "match_id": cmid, "respect_fog": false, "include_terrain": true }),
    )?;
    let crows: Vec<&str> = cmap["terrain_rows"]
        .as_array()
        .ok_or("crows")?
        .iter()
        .filter_map(Value::as_str)
        .collect();
    // Find a horizontal slice `'.' ... '#' ... '.'` where low ground sits on opposite sides of a cliff ridge <= 10 tiles apart.
    let mut pair: Option<((f64, f64), (f64, f64))> = None;
    'find_ridge: for (y, row) in crows.iter().enumerate() {
        let bytes = row.as_bytes();
        for x in 4..bytes.len().saturating_sub(12) {
            if bytes[x] == b'.' && matches!(bytes[x + 4], b'#' | b'^') && bytes[x + 8] == b'.' {
                let fx = f64::from(u32::try_from(x)?);
                let fy = f64::from(u32::try_from(y)?);
                pair = Some(((fx + 0.5, fy + 0.5), (fx + 8.5, fy + 0.5)));
                break 'find_ridge;
            }
        }
    }
    if let Some(((ax, ay), (bx, by))) = pair {
        let sp_c = call_tool(
            &mut server,
            "issue_commands",
            &json!({
                "match_id": cmid,
                "respect_fog": false,
                "commands": [
                    { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "tank", "x": ax, "y": ay },
                    { "type": "sandbox_spawn_unit", "team": 1, "unit_type": "tank", "x": bx, "y": by }
                ]
            }),
        )?;
        assert_eq!(sp_c["accepted_count"], 2, "{sp_c}");
        let _ = call_tool(
            &mut server,
            "step_ticks",
            &json!({ "match_id": cmid, "ticks": 5, "stop_on_winner": false }),
        )?;
        let fog_c = call_tool(
            &mut server,
            "inspect_state",
            &json!({ "match_id": cmid, "perspective_team": 0, "respect_fog": true }),
        )?;
        let visible_enemies: Vec<&Value> = fog_c["units"]
            .as_array()
            .ok_or("units")?
            .iter()
            .filter(|u| u["team"] == 1)
            .collect();
        assert!(
            visible_enemies.is_empty(),
            "cliff ridge between ({ax},{ay}) and ({bx},{by}) at 8t (< 14t tank sight) must occlude LOS under elevation_tactics: {visible_enemies:?}"
        );
    }

    Ok(())
}

#[test]
fn hmcp010_load_match_propagates_max_income_transitions_overflow() -> TestResult {
    let tmp = TempDirGuard::new("hmcp010_income_cap")?;
    let mut server = McpServer::new();
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 3140,
            "map_id": "income_cap_arena",
            "test_flat_map": true,
            "mods_dir": core_mods_dir(),
            "team_count": 2,
            "human_teams": [0],
            "enable_ai_opponents": true,
            "ai_difficulty": "Medium",
            "spawn_starting_units": true
        }),
    )?;
    let mid = created["match_id"].as_str().ok_or("match_id")?.to_owned();
    // Advance past `MAX_INCOME_TRANSITIONS` ticks so replay validation accepts all 4,096
    // historical transitions (at ticks `0..MAX_INCOME_TRANSITIONS`), then add 1 more on load!
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({
            "match_id": mid,
            "ticks": rw_net::replay::MAX_INCOME_TRANSITIONS + 2,
            "stop_on_winner": false
        }),
    )?;
    let save_path = tmp.path().join("cap.rws");
    let _ = call_tool(
        &mut server,
        "save_match",
        &json!({ "match_id": mid, "path": save_path.to_string_lossy() }),
    )?;
    let mut save = rw_net::MatchSave::load_from_path(&save_path)?;
    // Fill `player_income_multiplier_transitions` right up to `MAX_INCOME_TRANSITIONS` (4096)
    // using distinct ticks `0..4096` (all with 100% so replay checksums stay unchanged!),
    // so one more load-time override at the current tick MUST overflow and return `-32602`!
    save.replay.player_income_multiplier_transitions.clear();
    for i in 0..rw_net::replay::MAX_INCOME_TRANSITIONS {
        save.replay.player_income_multiplier_transitions.push((
            rw_types::Tick(i as u64),
            rw_types::PlayerId(1),
            100,
        ));
    }
    save.save_to_path(&save_path)?;

    let err_code = call_tool_err_code(
        &mut server,
        "load_match",
        &json!({
            "path": save_path.to_string_lossy(),
            "mods_dir": core_mods_dir(),
            "enable_ai_opponents": true,
            "ai_difficulty": "Impossible"
        }),
    )?;
    assert_eq!(
        err_code, -32602,
        "load_match must reject MAX_INCOME_TRANSITIONS overflow with -32602 instead of silently desyncing"
    );
    Ok(())
}

#[test]
fn fr001_headless_team_scoped_replay_conversion_and_canonical_schema() -> TestResult {
    use rw_headless::mcp_commands::{issue_commands_item_schema, sim_command_to_replay_command};
    use rw_net::ReplayCommand;
    use rw_sim::SimCommand;
    use rw_types::{PlayerId, TeamId, Tick, UnitId, Vec2Fx};

    let team = TeamId(5);
    let fallback_player = PlayerId(0);
    let u0 = UnitId::new(4, 1);
    let u1 = UnitId::new(5, 1);
    let pt = Vec2Fx::from_ints(16, 16);
    let mut seq = 1_u32;

    let cases = [
        SimCommand::CancelUpgrade {
            team,
            structure: u0,
        },
        SimCommand::CancelConstruction {
            team,
            structure: u0,
        },
        SimCommand::RepairQueued {
            team,
            builders: vec![u0],
            target: u1,
            queued: true,
        },
        SimCommand::ReclaimQueued {
            team,
            builders: vec![u0],
            point: pt,
            queued: true,
        },
        SimCommand::GuardQueued {
            team,
            units: vec![u0],
            target: u1,
            queued: true,
        },
        SimCommand::LoadTransportQueued {
            team,
            transport: u0,
            passengers: vec![u1],
            queued: true,
        },
        SimCommand::UnloadTransportQueued {
            team,
            transport: u0,
            destination: pt,
            queued: true,
        },
    ];
    for cmd in cases {
        let rc = sim_command_to_replay_command(cmd.clone(), Tick(10), fallback_player, &mut seq)
            .ok_or("expected ReplayCommand")?;
        assert!(
            !matches!(rc, ReplayCommand::Stamped(_)),
            "FR-001: team-scoped SimCommand must not be erased into Stamped: {rc:?}"
        );
        assert_eq!(
            rc.to_sim_command(),
            cmd,
            "FR-001: ReplayCommand round-trip must preserve team={team:?} and payload"
        );
    }

    let item_schema = issue_commands_item_schema();
    let canonical_one_of = item_schema["oneOf"]
        .as_array()
        .ok_or("oneOf")?
        .iter()
        .find_map(|v| v.get("oneOf").and_then(Value::as_array))
        .ok_or("canonical oneOf")?;
    for tag in [
        "CancelUpgrade",
        "CancelConstruction",
        "RepairQueued",
        "ReclaimQueued",
        "GuardQueued",
        "LoadTransportQueued",
        "UnloadTransportQueued",
    ] {
        let has_team_variant = canonical_one_of.iter().any(|v| {
            v.get("properties")
                .and_then(|p| p.get(tag))
                .and_then(|inner| inner.get("properties"))
                .and_then(|p| p.get("team"))
                .is_some()
        });
        assert!(
            has_team_variant,
            "FR-001: canonical MCP schema must expose team-scoped ReplayCommand::{tag}"
        );
    }
    Ok(())
}

#[test]
fn fr003_headless_cancel_work_target_schema_and_slugs_expose_all_variants() -> TestResult {
    let schema_str = serde_json::to_string(&issue_commands_item_schema())?;
    for variant in [
        "\"LaunchNuke\"",
        "\"LaunchScoutPod\"",
        "\"CastBlink\"",
        "\"DeployConvert\"",
        "\"TransformConvert\"",
        "\"NautilusSubmerge\"",
        "launch_nuke",
        "launch_scout_pod",
        "cast_blink",
        "deploy_convert",
        "transform_convert",
        "nautilus_submerge",
    ] {
        assert!(
            schema_str.contains(variant),
            "FR-003: MCP schema must expose CancelWorkTarget variant/slug {variant}"
        );
    }
    Ok(())
}

#[test]
fn fr002_soak_verify_rwr_succeeds_with_custom_survival_rosters() -> TestResult {
    let tmp = TempDirGuard::new("fr002_soak_survival")?;
    let mods_dir = tmp.path().join("mods");
    copy_dir_recursive(&workspace_root().join("mods/core"), &mods_dir.join("core"))?;
    let gm_path = mods_dir.join("core/data/game_modes/game_modes.toml");
    let mut gm_toml = fs::read_to_string(&gm_path)?;
    // Override the stock `standard_skirmish` mode (`DEFAULT_GAME_MODE_ID`, used by soak) to enable
    // survival with custom rosters so `matched_mode` carries custom survival rosters into
    // `run_soak_suite(..., verify_rwr = true)` across Wave 1 spawn (~3,900 ticks).
    let needle = "code_name = \"standard_skirmish\"";
    let start = gm_toml.find(needle).ok_or("standard_skirmish mode")?;
    let next_section = gm_toml[start + needle.len()..]
        .find("[[game_modes]]")
        .map_or(gm_toml.len(), |off| start + needle.len() + off);
    gm_toml.insert_str(
        next_section,
        "\n[game_modes.extra_rules]\nis_survival = \"true\"\nsurvival_classic_waves = \"false\"\nsurvival_difficulty = \"0\"\nsurvival_normal_roster = \"core:hovertank:1.0\"\nsurvival_boss_roster = \"core:heavy_hovertank:1.0\"\n\n",
    );
    fs::write(&gm_path, gm_toml)?;

    let report = rw_headless::soak::run_soak_suite(&rw_headless::soak::SoakConfig {
        matches: 1,
        ticks: 4_200,
        base_seed: 7102,
        verify_rwr: true,
        maps_dir: Some(workspace_root().join("maps")),
        mods_dir: Some(mods_dir),
    })?;
    assert_eq!(
        report.matches.first().map(|m| m.ticks),
        Some(4_200),
        "FR-002: soak must execute past Wave 1 survival spawn (4,200 ticks): {report:?}"
    );
    assert!(
        report.deterministic_match,
        "soak must remain dual-world deterministic under custom survival rosters: {report:?}"
    );
    assert!(
        report.rwr_verified,
        "FR-002: soak --verify-rwr must pass matched_mode so custom survival rosters verify cleanly: {report:?}"
    );
    Ok(())
}
