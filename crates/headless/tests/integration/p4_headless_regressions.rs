//! Pass 4 Wave 4.2B headless & MCP regressions covering `P4AH-001`, `P4AH-008`, `P4AH-009`,
//! `P4AH-010`, `P4AH-011`, and `P4AH-013`.

#![forbid(unsafe_code)]
#![allow(clippy::expect_used, clippy::unwrap_used, clippy::too_many_lines)]

use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use rw_ai::AiCommanderState;
use rw_headless::{McpServer, SHORTHAND_COMMAND_TYPES, issue_commands_item_schema};
use rw_net::replay::MatchSave;
use rw_types::{AiPosture, PlayerId, TargetPriority, TeamId, TilePos};
use serde_json::{Value, json};

type TestResult = Result<(), Box<dyn std::error::Error>>;

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Result<Self, std::io::Error> {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("rw_p4_ah_{tag}_{}_{seq}", std::process::id()));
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

fn copy_dir_recursive(src: &Path, dst: &Path) -> std::io::Result<()> {
    fs::create_dir_all(dst)?;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let target = dst.join(entry.file_name());
        if entry.file_type()?.is_dir() {
            copy_dir_recursive(&entry.path(), &target)?;
        } else {
            fs::copy(entry.path(), target)?;
        }
    }
    Ok(())
}

fn core_mods_dir() -> String {
    workspace_root().join("mods").display().to_string()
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

/// `P4AH-001`: Isolated per-player Fog-of-War (`!world.shares_fog_with_allies()`) must be enforced
/// consistently across `inspect_state`, `inspect_map`, `suggest_build_tile`, `render_frame`,
/// `step_ticks`, and `issue_commands` (`Admission`).
#[test]
fn p4ah001_isolated_player_fog_enforced_across_all_mcp_tools_and_admission() -> TestResult {
    let tmp = TempDirGuard::new("p4ah001_iso_fog")?;
    let tmx_path = tmp.path().join("coop_isolated_fog.tmx");

    // 64x64 non-skirmish scenario (`type="mission"`, `shareFogWithAllies` omitted => false) with:
    // - Resource node at tile (54, 54) (visible ONLY to Player 1, unexplored for Player 0)
    // - Player 0 (Team 0) tank + builder at tile (6, 6)
    // - Allied Player 1 (Team 0) tank + factory at tile (54, 50)
    // - Enemy Player 2 (Team 1) tank at tile (56, 50) (right beside Player 1, far in fog for P0)
    let mut rows = Vec::with_capacity(64);
    for y in 0..64 {
        let mut cols = Vec::with_capacity(64);
        for x in 0..64 {
            cols.push(if x == 54 && y == 54 { "9" } else { "1" });
        }
        rows.push(cols.join(","));
    }
    let csv_grid = rows.join(",\n");
    let tmx = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<map version="1.0" orientation="orthogonal" width="64" height="64" tilewidth="20" tileheight="20">
 <tileset firstgid="1" name="ground" tilewidth="20" tileheight="20">
  <image source="ground.png" width="20" height="20"/>
 </tileset>
 <layer name="terrain" width="64" height="64">
  <data encoding="csv">
{csv_grid}
  </data>
 </layer>
 <objectgroup name="resources">
  <object id="7" name="r1" x="1080" y="1080" width="20" height="20"/>
 </objectgroup>
 <objectgroup name="Triggers">
  <object id="1" name="map_info" type="map_info" x="0" y="0" width="20" height="20">
   <properties>
    <property name="type" value="mission"/>
    <property name="winCondition" value="none"/>
   </properties>
  </object>
 </objectgroup>
 <objectgroup name="Units">
  <object id="2" name="p0_tank" type="tank" x="120" y="120" width="20" height="20">
   <properties><property name="team" value="0"/></properties>
  </object>
  <object id="3" name="p0_builder" type="builder" x="160" y="120" width="20" height="20">
   <properties><property name="team" value="0"/></properties>
  </object>
  <object id="4" name="p1_tank" type="tank" x="1080" y="1000" width="20" height="20">
   <properties><property name="team" value="1"/></properties>
  </object>
  <object id="5" name="p1_fac" type="land_factory_t1" x="1000" y="1000" width="20" height="20">
   <properties><property name="team" value="1"/></properties>
  </object>
  <object id="6" name="p2_enemy" type="tank" x="1140" y="1000" width="20" height="20">
   <properties><property name="team" value="2"/></properties>
  </object>
 </objectgroup>
</map>
"#
    );
    fs::write(&tmx_path, tmx)?;

    let mut server = McpServer::new();
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 4201,
            "map_path": tmx_path.display().to_string(),
            "mods_dir": core_mods_dir(),
            "team_count": 3,
            "alliances": [0, 0, 1],
            "human_teams": [0, 1],
            "enable_ai_opponents": false,
            "fog_mode": "los"
        }),
    )?;
    let mid = created["match_id"].as_str().ok_or("match_id")?.to_owned();
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": mid, "ticks": 1 }),
    )?;

    // 1. Ambiguous team-only call (`team: 0` without `player`) MUST fail with -32602 when multiple
    //    players share Team 0 under isolated fog.
    let ambig = call_tool_raw(
        &mut server,
        "inspect_state",
        &json!({ "match_id": mid, "team": 0, "respect_fog": true }),
    )?;
    assert_eq!(
        ambig["error"]["code"], -32602,
        "ambiguous team-only inspect_state under isolated fog must fail with -32602: {ambig}"
    );

    // 2. Omniscient view locates unit handles for P0, allied P1, and enemy P2.
    let omni = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": mid, "respect_fog": false }),
    )?;
    let omni_units = omni["units"].as_array().ok_or("omni units")?;
    let p0_tank = omni_units
        .iter()
        .find(|u| u["owner"] == 0 && u["code_name"].as_str().is_some_and(|c| c.contains("tank")))
        .ok_or("p0 tank")?["id"]
        .clone();
    let p1_tank = omni_units
        .iter()
        .find(|u| u["owner"] == 1 && u["code_name"].as_str().is_some_and(|c| c.contains("tank")))
        .ok_or("p1 tank")?["id"]
        .clone();
    let p1_fac = omni_units
        .iter()
        .find(|u| {
            u["owner"] == 1
                && u["code_name"]
                    .as_str()
                    .is_some_and(|c| c.contains("land_factory"))
        })
        .ok_or("p1 fac")?["id"]
        .clone();
    let p2_enemy = omni_units
        .iter()
        .find(|u| u["owner"] == 2)
        .ok_or("p2 enemy")?["id"]
        .clone();

    // 3. `inspect_state`: Player 0 sees ONLY Player 0's 2 units (neither ally P1 nor enemy P2!).
    //    Player 1 sees P1's 2 units + enemy P2 (not fogged ally P0).
    let st_p0 = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": mid, "player": 0, "respect_fog": true }),
    )?;
    let p0_ids: Vec<Value> = st_p0["units"]
        .as_array()
        .ok_or("p0 units")?
        .iter()
        .map(|u| u["id"].clone())
        .collect();
    assert_eq!(p0_ids.len(), 2, "P0 must see only its own 2 units: {st_p0}");
    assert!(!p0_ids.contains(&p1_tank), "P0 must not see fogged ally P1");
    assert!(
        !p0_ids.contains(&p2_enemy),
        "P0 must not see enemy lit only by P1"
    );

    let st_p1 = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": mid, "player": 1, "respect_fog": true }),
    )?;
    let p1_ids: Vec<Value> = st_p1["units"]
        .as_array()
        .ok_or("p1 units")?
        .iter()
        .map(|u| u["id"].clone())
        .collect();
    assert!(p1_ids.contains(&p1_tank));
    assert!(p1_ids.contains(&p2_enemy), "P1 must see adjacent enemy P2");
    assert!(!p1_ids.contains(&p0_tank), "P1 must not see fogged ally P0");

    // 4. `inspect_map`: Resource node at (54, 54) is hidden from P0 and visible to P1; tile (54, 50)
    //    is '?' for P0 and '.' for P1.
    let map_p0 = call_tool(
        &mut server,
        "inspect_map",
        &json!({ "match_id": mid, "player": 0, "respect_fog": true, "include_terrain": true }),
    )?;
    let map_p1 = call_tool(
        &mut server,
        "inspect_map",
        &json!({ "match_id": mid, "player": 1, "respect_fog": true, "include_terrain": true }),
    )?;
    assert_eq!(
        map_p0["resource_nodes"].as_array().map(Vec::len),
        Some(0),
        "P0 must not see resource node explored only by ally P1: {map_p0}"
    );
    assert_eq!(
        map_p1["resource_nodes"].as_array().map(Vec::len),
        Some(1),
        "P1 must see adjacent resource node at (54, 54): {map_p1}"
    );
    let p0_row50 = map_p0["terrain_rows"][50].as_str().ok_or("p0 row 50")?;
    let p1_row50 = map_p1["terrain_rows"][50].as_str().ok_or("p1 row 50")?;
    assert_eq!(
        p0_row50.as_bytes()[54],
        b'?',
        "tile (54,50) must be '?' for P0"
    );
    assert_ne!(
        p1_row50.as_bytes()[54],
        b'?',
        "tile (54,50) must be explored for P1"
    );

    // 5. `suggest_build_tile`: tile (54, 52) explored only by P1 must report `unexplored_territory`
    //    for P0 and `ok` for P1.
    let sug_p0 = call_tool(
        &mut server,
        "suggest_build_tile",
        &json!({
            "match_id": mid,
            "player": 0,
            "structure": "turret_t1",
            "tile_x": 54,
            "tile_y": 52,
            "respect_fog": true
        }),
    )?;
    assert_eq!(
        sug_p0["candidate"]["code"], "unexplored_territory",
        "P0 must not probe ally-explored build tile: {sug_p0}"
    );
    let sug_p1 = call_tool(
        &mut server,
        "suggest_build_tile",
        &json!({
            "match_id": mid,
            "player": 1,
            "structure": "turret_t1",
            "tile_x": 54,
            "tile_y": 52,
            "respect_fog": true
        }),
    )?;
    assert_eq!(
        sug_p1["candidate"]["code"], "ok",
        "P1 must see its own explored tile as buildable: {sug_p1}"
    );

    // 6. `render_frame`: P0 renders only 2 visible units (its own), P1 renders 3 (its 2 + enemy P2).
    let frame_p0 = call_tool(
        &mut server,
        "render_frame",
        &json!({
            "match_id": mid,
            "player": 0,
            "respect_fog": true,
            "width": 128,
            "height": 128,
            "include_image_content": false
        }),
    )?;
    assert_eq!(
        frame_p0["visible_units"], 2,
        "P0 frame must render only P0's 2 units: {frame_p0}"
    );
    let frame_p1 = call_tool(
        &mut server,
        "render_frame",
        &json!({
            "match_id": mid,
            "player": 1,
            "respect_fog": true,
            "width": 128,
            "height": 128,
            "include_image_content": false
        }),
    )?;
    assert_eq!(
        frame_p1["visible_units"], 3,
        "P1 frame must render P1's 2 units + enemy P2: {frame_p1}"
    );

    // 7. `issue_commands` Admission: P0 attacking P2 (visible only to ally P1) under respect_fog
    //    MUST be rejected with `unknown_unit_id`, while P1 attacking P2 MUST be accepted!
    let p0_attack = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "respect_fog": true,
            "commands": [{
                "type": "attack_target",
                "player": 0,
                "units": [p0_tank],
                "target": p2_enemy
            }]
        }),
    )?;
    assert_eq!(
        p0_attack["accepted_count"], 0,
        "P0 must not target enemy lit only by P1: {p0_attack}"
    );
    assert_eq!(p0_attack["rejected"][0]["code"], "unknown_unit_id");

    let p1_orders = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "respect_fog": true,
            "commands": [
                {
                    "type": "attack_target",
                    "player": 1,
                    "units": [p1_tank],
                    "target": p2_enemy
                },
                {
                    "type": "queue_unit",
                    "player": 1,
                    "factory": p1_fac,
                    "unit_type": "scout",
                    "count": 1
                }
            ]
        }),
    )?;
    assert_eq!(
        p1_orders["accepted_count"], 2,
        "P1 must be able to target visible P2 and queue scout: {p1_orders}"
    );

    // 8. `step_ticks` EventDeltaAccumulator: combat & production in P1's corner must NOT leak into
    //    P0's fog-filtered event deltas (`units_spawned`, `units_destroyed`, `production_completed`,
    //    `under_attack_positions`).
    let step_p0 = call_tool(
        &mut server,
        "step_ticks",
        &json!({
            "match_id": mid,
            "ticks": 900,
            "player": 0,
            "respect_fog": true
        }),
    )?;
    let ev = &step_p0["events"];
    assert!(
        ev["units_spawned"].as_array().is_some_and(Vec::is_empty),
        "P0 must not see P1's fogged scout spawn delta: {ev}"
    );
    assert!(
        ev["production_completed"]
            .as_array()
            .is_some_and(Vec::is_empty),
        "P0 must not see P1's fogged production completion: {ev}"
    );
    assert!(
        ev["units_destroyed"].as_array().is_some_and(Vec::is_empty),
        "P0 must not see fogged combat deaths around P1: {ev}"
    );
    assert!(
        ev["under_attack_positions"]
            .as_array()
            .is_some_and(Vec::is_empty),
        "P0 must not receive P1's fogged under_attack alerts: {ev}"
    );
    // Confirm BOTH production completion (scout spawned) AND combat kill happened in P1's corner.
    let st_p1_after = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": mid, "player": 1, "respect_fog": true }),
    )?;
    let p1_after_units = st_p1_after["units"].as_array().ok_or("p1 after units")?;
    assert!(
        p1_after_units
            .iter()
            .any(|u| u["code_name"].as_str().is_some_and(|c| c.contains("scout"))),
        "scout production should have completed in P1's corner: {st_p1_after}"
    );
    assert!(
        !p1_after_units.iter().any(|u| u["id"] == p2_enemy),
        "tank duel should have destroyed enemy tank in P1's corner: {st_p1_after}"
    );
    Ok(())
}

/// `P4AH-008`: `SandboxCycleAlliance` on an AI player must preserve `stock_tactics`, active
/// `AiDirective`, and freeze state on the rebound `AiCommander`.
#[test]
fn p4ah008_sandbox_cycle_alliance_preserves_ai_stock_tactics_directive_and_freeze() -> TestResult {
    let tmp = TempDirGuard::new("p4ah008_cycle_ai")?;
    let base_rws = tmp.path().join("base.rws");
    let seeded_rws = tmp.path().join("seeded.rws");
    let after_rws = tmp.path().join("after_cycle.rws");

    let mut server = McpServer::new();
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 4208,
            "map_id": "p4ah008_flat",
            "test_flat_map": true,
            "mods_dir": core_mods_dir(),
            "game_mode": "sandbox",
            "team_count": 3,
            "human_teams": [0],
            "enable_ai_opponents": true,
            "ai_difficulty": "Hard"
        }),
    )?;
    let mid = created["match_id"].as_str().ok_or("match_id")?.to_owned();
    let _ = call_tool(
        &mut server,
        "save_match",
        &json!({ "match_id": mid, "path": base_rws.display().to_string() }),
    )?;

    // Seed saved AI state for Player 1 with `stock_tactics = true`, custom `AiDirective`, and
    // `frozen = true`, then reload through `load_match` so `McpServer` holds that exact state.
    let mut save = MatchSave::load_from_path(&base_rws)?;
    let mut patched_states = Vec::with_capacity(save.ai_commander_states.len());
    let mut found_p1 = false;
    for (pid, blob) in &save.ai_commander_states {
        let mut st: AiCommanderState = serde_json::from_slice(blob)?;
        if *pid == PlayerId(1) {
            found_p1 = true;
            st.stock_tactics = true;
            st.frozen = true;
            st.directive.posture = AiPosture::AllIn;
            st.directive.target_priority = TargetPriority::Structure;
            st.directive.attack_sector = Some(TilePos::new(10, 12));
        }
        patched_states.push((*pid, serde_json::to_vec(&st)?));
    }
    assert!(found_p1, "save must include AI state for Player 1");
    save.ai_commander_states = patched_states;
    save.save_to_path(&seeded_rws)?;

    let loaded = call_tool(
        &mut server,
        "load_match",
        &json!({
            "path": seeded_rws.display().to_string(),
            "mods_dir": core_mods_dir(),
            "enable_ai_opponents": true
        }),
    )?;
    let loaded_mid = loaded["match_id"].as_str().ok_or("loaded mid")?.to_owned();

    // Freeze Team 1 and cycle Player 1's alliance on the same tick, then step and re-save.
    let issued = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": loaded_mid,
            "commands": [
                { "type": "sandbox_set_freeze_ai", "team": 1, "ticks": 600 },
                { "type": "sandbox_cycle_alliance", "target_player": 1 }
            ]
        }),
    )?;
    assert_eq!(issued["accepted_count"], 2, "{issued}");
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": loaded_mid, "ticks": 1 }),
    )?;
    let _ = call_tool(
        &mut server,
        "save_match",
        &json!({ "match_id": loaded_mid, "path": after_rws.display().to_string() }),
    )?;

    let post_save = MatchSave::load_from_path(&after_rws)?;
    let (_, p1_blob) = post_save
        .ai_commander_states
        .iter()
        .find(|(pid, _)| *pid == PlayerId(1))
        .ok_or("post-cycle P1 state")?;
    let p1_state: AiCommanderState = serde_json::from_slice(p1_blob)?;
    assert_ne!(
        p1_state.team,
        TeamId(1),
        "P4AH-008: Player 1 commander must rebind to its cycled team"
    );
    assert!(
        p1_state.stock_tactics,
        "P4AH-008: SandboxCycleAlliance must preserve stock_tactics"
    );
    assert_eq!(
        p1_state.directive.posture,
        AiPosture::AllIn,
        "P4AH-008: SandboxCycleAlliance must preserve active AiDirective posture"
    );
    assert_eq!(
        p1_state.directive.attack_sector,
        Some(TilePos::new(10, 12)),
        "P4AH-008: SandboxCycleAlliance must preserve active AiDirective attack_sector"
    );
    assert!(
        p1_state.frozen,
        "P4AH-008: SandboxCycleAlliance must preserve freeze state"
    );
    Ok(())
}

/// `P4AH-009`: All 14 MCP tools reject unknown top-level arguments with JSON-RPC `-32602`, and
/// `inspect_catalog` accepts documented `map_category`.
#[test]
fn p4ah009_all_14_mcp_tools_reject_unknown_arguments_and_document_map_category() -> TestResult {
    let mut server = McpServer::new();
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 4209,
            "map_id": "p4ah009_flat",
            "test_flat_map": true,
            "mods_dir": core_mods_dir()
        }),
    )?;
    let mid = created["match_id"].as_str().ok_or("match_id")?.to_owned();

    // Documented `map_category` filter works on `inspect_catalog`.
    let cat = call_tool(
        &mut server,
        "inspect_catalog",
        &json!({
            "include_maps": true,
            "include_units": false,
            "include_weapons": false,
            "include_abilities": false,
            "include_game_modes": false,
            "map_category": "skirmish"
        }),
    )?;
    assert!(cat["maps"].is_array());

    // Every single one of the 14 MCP tools must reject bogus top-level keys with `-32602`.
    let cases: Vec<(&str, Value)> = vec![
        ("inspect_catalog", json!({ "respect_fow": true })),
        ("create_match", json!({ "bogus_opt": 123 })),
        ("list_matches", json!({ "bogus_opt": true })),
        ("close_match", json!({ "match_id": mid, "bogus_opt": 1 })),
        (
            "inspect_map",
            json!({ "match_id": mid, "respect_fow": true }),
        ),
        (
            "suggest_build_tile",
            json!({ "match_id": mid, "structure": "turret_t1", "anchor_tile_x": 4 }),
        ),
        (
            "issue_commands",
            json!({ "match_id": mid, "commands": [], "respect_fow": true }),
        ),
        (
            "step_ticks",
            json!({ "match_id": mid, "ticks": 1, "respect_fow": true }),
        ),
        (
            "inspect_state",
            json!({ "match_id": mid, "team_id": 0, "respect_fow": true }),
        ),
        (
            "save_match",
            json!({ "match_id": mid, "path": "x.rws", "bogus_opt": 1 }),
        ),
        ("load_match", json!({ "path": "x.rws", "bogus_opt": 1 })),
        (
            "render_frame",
            json!({ "match_id": mid, "respect_fow": true }),
        ),
        (
            "verify_replay",
            json!({ "match_id": mid, "bogus_opt": true }),
        ),
        ("validate_assets", json!({ "bogus_opt": true })),
    ];
    assert_eq!(cases.len(), 14);

    for (tool, args) in cases {
        let resp = call_tool_raw(&mut server, tool, &args)?;
        assert_eq!(
            resp["error"]["code"], -32602,
            "P4AH-009: tool '{tool}' must reject unknown argument with -32602, got: {resp}"
        );
        let msg = resp["error"]["message"].as_str().unwrap_or("");
        assert!(
            msg.contains("unknown argument"),
            "P4AH-009: tool '{tool}' error must name unknown argument, got: {msg}"
        );
    }
    Ok(())
}

/// `P4AH-010`: `Admission::spawn` resolves an explicit `owner`'s same-tick team after
/// `SandboxCycleAlliance` instead of rejecting valid spawns with `invalid_owner`.
#[test]
fn p4ah010_admission_spawn_honors_same_tick_sandbox_cycle_alliance() -> TestResult {
    let mut server = McpServer::new();
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 4210,
            "map_id": "p4ah010_flat",
            "test_flat_map": true,
            "mods_dir": core_mods_dir(),
            "game_mode": "sandbox",
            "team_count": 3,
            "enable_ai_opponents": false,
            "spawn_starting_units": false
        }),
    )?;
    let mid = created["match_id"].as_str().ok_or("match_id")?.to_owned();

    // Player 1 starts on Team 1; cycling alliance in a 3-team match moves Player 1 to Team 2.
    // Issuing `sandbox_spawn_unit` with `team: 2, owner: 1` on the SAME tick must be admitted!
    let batch = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "commands": [
                { "type": "sandbox_cycle_alliance", "target_player": 1 },
                { "type": "sandbox_spawn_unit", "team": 2, "owner": 1, "unit_type": "tank", "x": 16.0, "y": 16.0 },
                { "type": "sandbox_spawn_unit", "team": 1, "owner": 1, "unit_type": "tank", "x": 18.0, "y": 16.0 }
            ]
        }),
    )?;
    assert_eq!(
        batch["accepted_count"], 2,
        "P4AH-010: cycle + same-tick spawn on new team 2 must accept while stale team 1 rejects: {batch}"
    );
    assert_eq!(batch["rejected_count"], 1);
    assert_eq!(batch["rejected"][0]["code"], "invalid_owner");

    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": mid, "ticks": 1 }),
    )?;
    let st = call_tool(&mut server, "inspect_state", &json!({ "match_id": mid }))?;
    let spawned = st["units"]
        .as_array()
        .ok_or("units")?
        .iter()
        .find(|u| u["owner"] == 1)
        .ok_or("spawned unit owned by player 1")?;
    assert_eq!(
        spawned["team"], 2,
        "P4AH-010: unit spawned after same-tick SandboxCycleAlliance must belong to team 2: {spawned}"
    );
    Ok(())
}

/// `P4AH-011`: `tool_load_match` must report resolved `is_sandbox_save` (`save.is_sandbox ||
/// world.is_sandbox()`) rather than raw `save.is_sandbox`.
#[test]
fn p4ah011_load_match_reports_resolved_is_sandbox_save() -> TestResult {
    let tmp = TempDirGuard::new("p4ah011_sandbox")?;
    let mods_dir = tmp.path().join("mods");
    copy_dir_recursive(&workspace_root().join("mods/core"), &mods_dir.join("core"))?;
    let pack_dir = mods_dir.join("p4_sandbox_surv");
    fs::create_dir_all(pack_dir.join("data/game_modes"))?;
    fs::write(
        pack_dir.join("mod.toml"),
        "id = \"p4_sandbox_surv\"\nname = \"P4 Sandbox Surv\"\nversion = \"0.1.0\"\n[dependencies]\ncore = \"^1.0.0\"\n",
    )?;
    fs::write(
        pack_dir.join("data/game_modes/game_modes.toml"),
        r#"[[game_modes]]
code_name = "sandbox_surv"
display_name = "Sandbox Survival"
description = "Sandbox mode with custom survival roster to exercise mode_rules backfill"
allow_no_hq_start = true
is_sandbox = true
allow_nukes = true
experimental_wars = false
starting_credits = 4000
income_multiplier_pct = 100
fog_of_war = false
nukes_enabled = true
max_players = 4
tech_level_cap = 4
win_condition = "none"

[game_modes.extra_rules]
is_survival = "true"
survival_classic_waves = "false"
survival_difficulty = "0"
survival_normal_roster = "core:tank:1.0"
survival_boss_roster = "core:tank:1.0"
"#,
    )?;

    let base_rws = tmp.path().join("sandbox_base.rws");
    let patched_rws = tmp.path().join("sandbox_flag_false.rws");

    let mut server = McpServer::new();
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 4211,
            "map_id": "p4ah011_flat",
            "test_flat_map": true,
            "mods_dir": mods_dir.display().to_string(),
            "game_mode": "p4_sandbox_surv:sandbox_surv",
            "team_count": 1,
            "human_teams": [0],
            "enable_ai_opponents": false,
            "spawn_starting_units": false,
            "fog_mode": "none"
        }),
    )?;
    let mid = created["match_id"].as_str().ok_or("match_id")?.to_owned();
    let _ = call_tool(
        &mut server,
        "save_match",
        &json!({ "match_id": mid, "path": base_rws.display().to_string() }),
    )?;

    // Clear `mode_rules` (simulating a legacy pre-`mode_rules` save) and set `save.is_sandbox = false`
    // while `restore_for_resume` resolves `world.is_sandbox() == true` from the loaded game mode.
    let mut save = MatchSave::load_from_path(&base_rws)?.with_sandbox(false);
    save.replay.header.config.mode_rules = None;
    assert!(!save.is_sandbox);
    save.save_to_path(&patched_rws)?;

    let res = call_tool(
        &mut server,
        "load_match",
        &json!({
            "path": patched_rws.display().to_string(),
            "mods_dir": mods_dir.display().to_string()
        }),
    )?;
    assert_eq!(
        res["is_sandbox"], true,
        "P4AH-011: load_match must serialize resolved is_sandbox_save (true), not raw save.is_sandbox: {res}"
    );
    Ok(())
}

/// `P4AH-013`: Schema exposes all `62` documented shorthand types and `use_ability` resolves
/// self-destruct abilities data-driven via `SimWorld` with zero hardcoded fallback strings.
#[test]
fn p4ah013_schema_shorthand_count_and_data_driven_detonate_ability_lookup() -> TestResult {
    assert_eq!(SHORTHAND_COMMAND_TYPES.len(), 62);
    let schema = issue_commands_item_schema();
    assert!(schema["oneOf"].is_array());

    let mut server = McpServer::new();
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 4213,
            "map_id": "p4ah013_flat",
            "test_flat_map": true,
            "mods_dir": core_mods_dir(),
            "game_mode": "sandbox",
            "spawn_starting_units": false
        }),
    )?;
    let mid = created["match_id"].as_str().ok_or("match_id")?.to_owned();
    let _ = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "commands": [{ "type": "sandbox_spawn_unit", "team": 0, "unit_type": "bug_bee", "x": 16.0, "y": 16.0 }]
        }),
    )?;
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": mid, "ticks": 1 }),
    )?;
    let st = call_tool(&mut server, "inspect_state", &json!({ "match_id": mid }))?;
    let bee = st["units"][0]["id"].clone();

    let cast = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "commands": [{
                "type": "use_ability",
                "player": 0,
                "unit": bee,
                "ability": "bug_bee_explode"
            }]
        }),
    )?;
    assert_eq!(
        cast["accepted_count"], 1,
        "P4AH-013: data-driven detonate ability resolution must accept 'bug_bee_explode': {cast}"
    );
    Ok(())
}
