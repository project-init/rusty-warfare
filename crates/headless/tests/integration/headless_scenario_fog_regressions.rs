//! Scenario AI, difficulty lock, defeat latch, and pending fog policy regression tests
//! for `rw-headless` & `rw-ai`.

#![forbid(unsafe_code)]
#![allow(clippy::expect_used, clippy::unwrap_used, clippy::too_many_lines)]

use std::collections::BTreeMap;
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use rw_headless::McpServer;
use rw_modding::ModLoader;
use rw_net::replay::{MatchSave, ReplayCommand, ReplayRecorder};
use rw_sim::{SimCommand, SimWorld};
use rw_types::{MatchConfig, PlayerId, Tick};
use serde_json::{Value, json};

type TestResult = Result<(), Box<dyn std::error::Error>>;

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Result<Self, std::io::Error> {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "rw_headless_scen_{tag}_{}_{seq}",
            std::process::id()
        ));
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

fn find_unit(state: &Value, team: u64, code_substr: &str) -> Result<Value, String> {
    state["units"]
        .as_array()
        .ok_or("missing units array")?
        .iter()
        .find(|u| {
            u["team"].as_u64() == Some(team)
                && u["code_name"]
                    .as_str()
                    .is_some_and(|c| c.contains(code_substr))
        })
        .map(|u| u["id"].clone())
        .ok_or_else(|| format!("no unit matching '{code_substr}' for team {team}"))
}

fn player_entry(state: &Value, player_id: u64) -> Result<&Value, String> {
    state["players"]
        .as_array()
        .ok_or("missing players array")?
        .iter()
        .find(|p| p["player_id"].as_u64() == Some(player_id))
        .ok_or_else(|| format!("missing player_id {player_id} in inspect_state"))
}

/// `challenge_1v3_island` with `enable_ai_opponents=true` and default single human
/// slot attaches live `AiCommander`s to sparse authored owners `1, 2, 4` who actively spend
/// credits and issue orders, and persists them across save/load and replay verification.
#[test]
fn challenge_1v3_island_attaches_sparse_ai_commanders_who_spend_and_order() -> TestResult {
    let tmp = TempDirGuard::new("scen_1v3")?;
    let save_path = tmp.path().join("1v3.rws");

    let mut server = McpServer::new();
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 2002,
            "map_id": "challenge_1v3_island",
            "maps_dir": stock_maps_dir(),
            "mods_dir": core_mods_dir(),
            "enable_ai_opponents": true,
            "ai_difficulty": "Hard"
        }),
    )?;
    let mid = created["match_id"].as_str().ok_or("match_id")?.to_owned();
    let diffs = created["ai_difficulties"]
        .as_object()
        .ok_or("ai_difficulties")?;
    assert_eq!(
        diffs.keys().cloned().collect::<Vec<_>>(),
        vec![String::from("1"), String::from("2"), String::from("4")],
        "challenge_1v3_island must attach AI commanders to sparse authored owners 1, 2, 4: {diffs:?}"
    );
    for pid in ["1", "2", "4"] {
        assert_eq!(diffs[pid], "Hard", "expected Hard for owner {pid}");
    }

    let before = call_tool(&mut server, "inspect_state", &json!({ "match_id": mid }))?;
    let initial_exec = before["executed_commands"].as_u64().unwrap_or(0);
    let mut initial_credits = BTreeMap::new();
    for pid in [1_u64, 2, 4] {
        let p = player_entry(&before, pid)?;
        assert_eq!(p["team_id"], 1, "owner {pid} must belong to enemy team 1");
        initial_credits.insert(pid, p["credits"].as_i64().unwrap_or(0));
    }

    let stepped = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": mid, "ticks": 360 }),
    )?;
    let after = call_tool(&mut server, "inspect_state", &json!({ "match_id": mid }))?;
    let final_exec = after["executed_commands"].as_u64().unwrap_or(0);
    assert!(
        final_exec > initial_exec,
        "sparse AI commanders (1, 2, 4) must issue live orders: before={initial_exec} after={final_exec}"
    );
    let any_ai_spent_or_queued = [1_u64, 2, 4].iter().any(|&pid| {
        let p = player_entry(&after, pid).expect("player entry");
        let cur_credits = p["credits"].as_i64().unwrap_or(0);
        let init = initial_credits[&pid];
        let queued =
            p["unit_and_queue_count"].as_u64().unwrap_or(0) > p["unit_count"].as_u64().unwrap_or(0);
        cur_credits != init || queued
    });
    assert!(
        any_ai_spent_or_queued,
        "authored AI owners 1, 2, 4 must spend credits or queue production: {after}"
    );

    // Save/load preserves sparse AI commanders 1, 2, 4 and identical checksums.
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
            "maps_dir": stock_maps_dir(),
            "mods_dir": core_mods_dir(),
            "enable_ai_opponents": true
        }),
    )?;
    assert_eq!(
        loaded["overall_checksum_hex"],
        stepped["overall_checksum_hex"]
    );
    let loaded_diffs = loaded["ai_difficulties"]
        .as_object()
        .ok_or("loaded ai_difficulties")?;
    assert_eq!(
        loaded_diffs.keys().cloned().collect::<Vec<_>>(),
        vec![String::from("1"), String::from("2"), String::from("4")],
        "resumed 1v3 Island must retain sparse AI commanders 1, 2, 4: {loaded_diffs:?}"
    );

    let verified = call_tool(&mut server, "verify_replay", &json!({ "match_id": mid }))?;
    assert_eq!(verified["passed"], true, "{verified}");
    Ok(())
}

/// `campaign_m10_carrier_group` attaches AI commanders to owners `1` (enemy team `1`)
/// and `3` (allied team `0`), preserving alliances across live play, save/load, and replay.
#[test]
fn campaign_m10_carrier_group_attaches_allied_and_enemy_ai_commanders() -> TestResult {
    let tmp = TempDirGuard::new("scen_m10")?;
    let save_path = tmp.path().join("m10.rws");

    let mut server = McpServer::new();
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 2010,
            "map_id": "campaign_m10_carrier_group",
            "maps_dir": stock_maps_dir(),
            "mods_dir": core_mods_dir(),
            "enable_ai_opponents": true,
            "ai_difficulty": "Medium"
        }),
    )?;
    let mid = created["match_id"].as_str().ok_or("match_id")?.to_owned();
    let diffs = created["ai_difficulties"]
        .as_object()
        .ok_or("ai_difficulties")?;
    assert_eq!(
        diffs.keys().cloned().collect::<Vec<_>>(),
        vec![String::from("1"), String::from("3")],
        "Mission 10 must attach AI commanders to owners 1 and 3: {diffs:?}"
    );

    let st = call_tool(&mut server, "inspect_state", &json!({ "match_id": mid }))?;
    assert_eq!(
        player_entry(&st, 0)?["team_id"],
        0,
        "human seat 0 on team 0"
    );
    assert_eq!(
        player_entry(&st, 1)?["team_id"],
        1,
        "authored enemy AI owner 1 must be on team 1"
    );
    assert_eq!(
        player_entry(&st, 3)?["team_id"],
        0,
        "authored allied AI owner 3 must be on team 0"
    );

    let stepped = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": mid, "ticks": 180 }),
    )?;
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
            "maps_dir": stock_maps_dir(),
            "mods_dir": core_mods_dir(),
            "enable_ai_opponents": true
        }),
    )?;
    assert_eq!(
        loaded["overall_checksum_hex"],
        stepped["overall_checksum_hex"]
    );
    let loaded_diffs = loaded["ai_difficulties"]
        .as_object()
        .ok_or("loaded ai_difficulties")?;
    assert_eq!(
        loaded_diffs.keys().cloned().collect::<Vec<_>>(),
        vec![String::from("1"), String::from("3")],
        "resumed Mission 10 must preserve AI commanders 1 and 3: {loaded_diffs:?}"
    );

    let verified = call_tool(&mut server, "verify_replay", &json!({ "match_id": mid }))?;
    assert_eq!(verified["passed"], true, "{verified}");
    Ok(())
}

/// A map with `lockAiDifficulty=3` on team 1 accrues `370%` passive income and
/// reports `Impossible` regardless of requested `VeryEasy` / `Medium` / `Impossible`, including
/// across `save_match` and `load_match` with a conflicting `ai_difficulty` override.
#[test]
fn locked_ai_difficulty_enforces_370_pct_income_and_persists_across_save_load() -> TestResult {
    let tmp = TempDirGuard::new("scen_lockai")?;
    let crossfire_src = workspace_root().join("maps/campaign/campaign_m03_crossfire.tmx");
    let raw_tmx = fs::read_to_string(&crossfire_src)?;
    let team1_target = r#"    <object id="80" name="team_1_info" type="team_info" x="23" y="457.5" width="173" height="154">
      <properties>
        <property name="credits" value="4000"/>
        <property name="team" value="1"/>
      </properties>
    </object>"#;
    let team1_locked = r#"    <object id="80" name="team_1_info" type="team_info" x="23" y="457.5" width="173" height="154">
      <properties>
        <property name="credits" value="4000"/>
        <property name="team" value="1"/>
        <property name="lockAiDifficulty" value="3"/>
      </properties>
    </object>"#;
    let patched_tmx = raw_tmx.replacen(team1_target, team1_locked, 1);
    assert_ne!(
        patched_tmx, raw_tmx,
        "failed injecting team_info lockAiDifficulty=3 into Crossfire TMX"
    );
    let locked_maps_dir = tmp.path().join("maps");
    fs::create_dir_all(&locked_maps_dir)?;
    let locked_tmx_path = locked_maps_dir.join("locked_crossfire.tmx");
    fs::write(&locked_tmx_path, patched_tmx)?;

    let mut server = McpServer::new();
    let mut income_per_sec_samples = Vec::new();
    for (idx, requested) in ["VeryEasy", "Medium", "Impossible"].iter().enumerate() {
        let created = call_tool(
            &mut server,
            "create_match",
            &json!({
                "seed": 3100,
                "map_path": locked_tmx_path.display().to_string(),
                "mods_dir": core_mods_dir(),
                "enable_ai_opponents": true,
                "ai_difficulty": requested
            }),
        )?;
        let mid = created["match_id"].as_str().ok_or("match_id")?.to_owned();
        assert_eq!(
            created["ai_difficulties"]["1"], "Impossible",
            "requested {requested}: lockAiDifficulty=3 must report Impossible"
        );
        let _ = call_tool(
            &mut server,
            "step_ticks",
            &json!({ "match_id": mid, "ticks": 120 }),
        )?;
        let st = call_tool(&mut server, "inspect_state", &json!({ "match_id": mid }))?;
        let p1 = player_entry(&st, 1)?;
        assert_eq!(
            p1["income_multiplier_pct"], 370,
            "requested {requested}: lockAiDifficulty=3 must enforce 370% passive income: {p1}"
        );
        let ips = p1["income_per_sec"].as_i64().unwrap_or(0);
        assert!(
            ips >= 80,
            "requested {requested}: 370% income_per_sec should be elevated (got {ips})"
        );
        income_per_sec_samples.push(ips);

        // Save and reload while requesting `VeryEasy` — lock MUST remain `Impossible` / `370%`!
        let save_path = tmp.path().join(format!("locked_{idx}.rws"));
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
                "maps_dir": locked_maps_dir.display().to_string(),
                "mods_dir": core_mods_dir(),
                "enable_ai_opponents": true,
                "ai_difficulty": "VeryEasy"
            }),
        )?;
        assert_eq!(
            loaded["ai_difficulties"]["1"], "Impossible",
            "resumed lockAiDifficulty=3 must remain Impossible even when VeryEasy is requested"
        );
        let mid2 = loaded["match_id"].as_str().ok_or("mid2")?.to_owned();
        let st2 = call_tool(&mut server, "inspect_state", &json!({ "match_id": mid2 }))?;
        assert_eq!(
            player_entry(&st2, 1)?["income_multiplier_pct"],
            370,
            "resumed player 1 income_multiplier_pct must remain 370%"
        );
        let _ = call_tool(
            &mut server,
            "step_ticks",
            &json!({ "match_id": mid2, "ticks": 60 }),
        )?;
        let ver = call_tool(&mut server, "verify_replay", &json!({ "match_id": mid2 }))?;
        assert_eq!(ver["passed"], true, "{ver}");
    }
    assert_eq!(
        income_per_sec_samples[0], income_per_sec_samples[1],
        "VeryEasy and Medium must accrue identical 370% locked income"
    );
    assert_eq!(
        income_per_sec_samples[1], income_per_sec_samples[2],
        "Medium and Impossible must accrue identical 370% locked income"
    );
    Ok(())
}

/// Solo 1-seat mission (`win_condition = none`, default loss rule, 1 tank) with
/// surrender at tick 0 emits `DEFEAT` strictly ONCE, `stop_on_winner` halts immediately, and
/// `step_ticks` / `inspect_state` report `is_defeat == true` and `match_over == true`.
#[test]
fn solo_mission_defeat_emits_once_and_stops_immediately() -> TestResult {
    let tmp = TempDirGuard::new("scen_solo_defeat")?;
    let tmx_path = tmp.path().join("solo_defeat_mission.tmx");
    let csv_row = vec!["1"; 32].join(",");
    let csv_grid = vec![csv_row; 32].join(",\n");
    let tmx = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<map version="1.0" orientation="orthogonal" width="32" height="32" tilewidth="20" tileheight="20">
 <tileset firstgid="1" name="ground" tilewidth="20" tileheight="20">
  <image source="ground.png" width="20" height="20"/>
 </tileset>
 <layer name="Ground" width="32" height="32">
  <data encoding="csv">
{csv_grid}
  </data>
 </layer>
 <objectgroup name="Triggers">
  <object id="1" name="map_info" type="map_info" x="0" y="0" width="20" height="20">
   <properties>
    <property name="type" value="mission"/>
    <property name="winCondition" value="none"/>
   </properties>
  </object>
 </objectgroup>
 <objectgroup name="Units">
  <object id="2" name="p0_tank" type="tank" x="160" y="160" width="20" height="20">
   <properties>
    <property name="team" value="0"/>
   </properties>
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
            "seed": 1101,
            "map_path": tmx_path.display().to_string(),
            "mods_dir": core_mods_dir(),
            "team_count": 1,
            "human_teams": [0],
            "enable_ai_opponents": false
        }),
    )?;
    let mid = created["match_id"].as_str().ok_or("match_id")?.to_owned();

    // Surrender on tick 1 (immediately after tick-0 authored spawn).
    let surr = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "commands": [{ "type": "surrender", "player": 0 }]
        }),
    )?;
    assert_eq!(surr["accepted_count"], 1, "{surr}");

    let stepped = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": mid, "ticks": 300, "stop_on_winner": true }),
    )?;
    assert_eq!(
        stepped["stopped_early"], true,
        "stop_on_winner must stop immediately upon solo terminal defeat: {stepped}"
    );
    assert_eq!(stepped["is_defeat"], true, "{stepped}");
    assert_eq!(stepped["match_over"], true, "{stepped}");
    assert!(stepped["winner"].is_null(), "{stepped}");
    assert_eq!(stepped["events"]["is_defeat"], true, "{stepped}");
    assert_eq!(stepped["events"]["match_over"], true, "{stepped}");

    let defeat_notifs: usize = stepped["events"]["notifications"]
        .as_array()
        .map_or(0, |arr| {
            arr.iter()
                .filter(|n| {
                    n["title"].as_str().is_some_and(|t| t.contains("DEFEAT"))
                        || n["message"].as_str().is_some_and(|m| m.contains("DEFEAT"))
                })
                .count()
        });
    assert_eq!(
        defeat_notifs, 1,
        "DEFEAT notification must be emitted exactly once: {stepped}"
    );

    let st = call_tool(&mut server, "inspect_state", &json!({ "match_id": mid }))?;
    assert_eq!(st["is_defeat"], true, "{st}");
    assert_eq!(st["match_over"], true, "{st}");
    assert!(st["winner"].is_null(), "{st}");

    // Stepping further with `stop_on_winner: false` must NEVER repeat DEFEAT!
    let extra = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": mid, "ticks": 200, "stop_on_winner": false }),
    )?;
    let extra_defeats: usize = extra["events"]["notifications"]
        .as_array()
        .map_or(0, |arr| {
            arr.iter()
                .filter(|n| {
                    n["title"].as_str().is_some_and(|t| t.contains("DEFEAT"))
                        || n["message"].as_str().is_some_and(|m| m.contains("DEFEAT"))
                })
                .count()
        });
    assert_eq!(
        extra_defeats, 0,
        "solo defeat must not repeat after initial emission: {extra}"
    );
    Ok(())
}

/// Copying ONLY the `.rws` bytes to a completely new filename/directory preserves
/// embedded per-command `pending_respect_fog` policy (including mixed `true`/`false` queues) with
/// zero checksum drift and zero sidecar files written.
#[test]
fn transferred_rws_preserves_pending_fog_and_mixed_policies() -> TestResult {
    let dir_a = TempDirGuard::new("scen_rws_src")?;
    let dir_b = TempDirGuard::new("scen_rws_dst")?;
    let orig_path = dir_a.path().join("orig.rws");
    let copied_path = dir_b.path().join("transferred_renamed.rws");

    let mut server = McpServer::new();
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 1313,
            "map_id": "pending_fog_flat",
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
    let tick_a = st["tick"].as_u64().ok_or("tick")? + 5;
    let tick_b = tick_a + 2;

    // 1. Single fog-enforced attack_target -> save -> copy ONLY .rws to new dir/name -> identical.
    let fut = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "respect_fog": true,
            "commands": [{
                "type": "attack_target",
                "tick": tick_a,
                "player": 0,
                "units": [t0],
                "target": t1
            }]
        }),
    )?;
    assert_eq!(fut["accepted_count"], 1, "{fut}");

    let _ = call_tool(
        &mut server,
        "save_match",
        &json!({ "match_id": mid, "path": orig_path.display().to_string() }),
    )?;
    let sidecar = PathBuf::from(format!("{}.pending_fog.json", orig_path.display()));
    assert!(
        !sidecar.exists(),
        "new saves must embed pending fog policy in .rws instead of writing fragile sidecar"
    );

    // Transfer ONLY the .rws bytes to a brand new directory and filename, and drop a conflicting
    // external `.pending_fog.json` sidecar beside it to confirm sidecars are completely ignored.
    fs::copy(&orig_path, &copied_path)?;
    let fake_sidecar = PathBuf::from(format!("{}.pending_fog.json", copied_path.display()));
    fs::write(
        &fake_sidecar,
        r#"{"entries":[{"tick":0,"respect_fog":[false]}]}"#,
    )?;

    let loaded_orig = call_tool(
        &mut server,
        "load_match",
        &json!({ "path": orig_path.display().to_string(), "mods_dir": core_mods_dir() }),
    )?;
    let loaded_copy = call_tool(
        &mut server,
        "load_match",
        &json!({ "path": copied_path.display().to_string(), "mods_dir": core_mods_dir() }),
    )?;
    let mid_orig = loaded_orig["match_id"]
        .as_str()
        .ok_or("mid_orig")?
        .to_owned();
    let mid_copy = loaded_copy["match_id"]
        .as_str()
        .ok_or("mid_copy")?
        .to_owned();

    let step_orig = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": mid_orig, "ticks": 6, "respect_fog": false }),
    )?;
    let step_copy = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": mid_copy, "ticks": 6, "respect_fog": false }),
    )?;
    assert_eq!(
        step_orig["overall_checksum_hex"], step_copy["overall_checksum_hex"],
        "transferred .rws must produce bit-identical checksums with zero drift"
    );
    let rej_copy = step_copy["events"]["commands_rejected"]
        .as_array()
        .ok_or("commands_rejected")?;
    assert_eq!(rej_copy.len(), 1, "{step_copy}");
    assert_eq!(rej_copy[0]["code"], "unknown_unit_id");
    assert!(rej_copy[0]["reason"].is_null());

    // 2. Mixed `true`/`false` pending fog queue on the same tick AND a second future tick.
    let mixed_orig = dir_a.path().join("mixed.rws");
    let mixed_copy = dir_b.path().join("mixed_moved.rws");
    let _ = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "respect_fog": false,
            "commands": [{
                "type": "attack_target",
                "tick": tick_a,
                "player": 0,
                "units": [t0],
                "target": t1
            }]
        }),
    )?;
    let _ = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "respect_fog": true,
            "commands": [{
                "type": "attack_target",
                "tick": tick_b,
                "player": 0,
                "units": [t0],
                "target": t1
            }]
        }),
    )?;
    let _ = call_tool(
        &mut server,
        "save_match",
        &json!({ "match_id": mid, "path": mixed_orig.display().to_string() }),
    )?;
    fs::copy(&mixed_orig, &mixed_copy)?;

    let loaded_mixed = call_tool(
        &mut server,
        "load_match",
        &json!({ "path": mixed_copy.display().to_string(), "mods_dir": core_mods_dir() }),
    )?;
    let mid_mixed = loaded_mixed["match_id"]
        .as_str()
        .ok_or("mid_mixed")?
        .to_owned();
    let stepped_mixed = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": mid_mixed, "ticks": 9, "respect_fog": false }),
    )?;
    let rej_mixed = stepped_mixed["events"]["commands_rejected"]
        .as_array()
        .ok_or("mixed commands_rejected")?;
    // Both `respect_fog: true` orders (at tick_a and tick_b) are rejected, while the
    // `respect_fog: false` order at tick_a is admitted!
    assert_eq!(
        rej_mixed.len(),
        2,
        "mixed queue must reject exactly the two respect_fog=true orders and admit the respect_fog=false order: {stepped_mixed}"
    );
    assert_eq!(rej_mixed[0]["tick"], tick_a);
    assert_eq!(rej_mixed[0]["code"], "unknown_unit_id");
    assert_eq!(rej_mixed[1]["tick"], tick_b);
    assert_eq!(rej_mixed[1]["code"], "unknown_unit_id");
    Ok(())
}

/// `P3AH-003`: Build-placement admission parity for (a) 2v2 co-op allied HQ rebuild,
/// (b) multi-tile extractor on a single-tile `ResourceNode`, and (c) `map.block_buildings`.
#[test]
fn p3ah003_build_placement_coop_hq_multitile_extractor_and_block_buildings() -> TestResult {
    use rw_sim::MapData;
    use rw_types::{
        FogMode, ModularSlotKind, PlayerCommand, PlayerControl, PlayerSlot, StampedCommand, TeamId,
        TerrainKind, TilePos,
    };

    let _ = ModularSlotKind::Empty;
    let mods_path = workspace_root().join("mods");
    let reg = Arc::new(ModLoader::new().load_directory(&mods_path)?.registry);
    let uid = |code: &str| {
        reg.units
            .iter()
            .find(|u| u.code_name == code || u.code_name.ends_with(&format!(":{code}")))
            .expect(code)
            .id
    };

    // (a) 2v2 co-op allied HQ rebuild: Player 0 and Player 1 share Team 0; Player 1 keeps HQ
    // while Player 0 has lost HQ -> Player 0's builder MUST be admitted to rebuild command_center,
    // while Player 1's builder is still rejected with `command_center_limit`.
    let mut reg_hq = (*reg).clone();
    let builder_id = uid("builder");
    let cc_id = uid("command_center");
    if let Some(bp) = reg_hq.units.iter_mut().find(|u| u.id == builder_id) {
        bp.traits.can_build.push(cc_id);
    }
    let reg_hq = Arc::new(reg_hq);
    let map = MapData::flat_industrial(48, 48);
    let mut cfg = MatchConfig::default_skirmish(3003, "p3ah003_coop_hq");
    cfg.set_fog_mode(FogMode::None);
    cfg.starting_credits = 10_000;
    cfg.players = vec![
        PlayerSlot {
            id: PlayerId(0),
            team: TeamId(0),
            control: PlayerControl::Human,
            name: String::from("P0"),
            color_index: 0,
        },
        PlayerSlot {
            id: PlayerId(1),
            team: TeamId(0),
            control: PlayerControl::Human,
            name: String::from("P1"),
            color_index: 1,
        },
        PlayerSlot {
            id: PlayerId(2),
            team: TeamId(1),
            control: PlayerControl::Ai,
            name: String::from("P2"),
            color_index: 2,
        },
        PlayerSlot {
            id: PlayerId(3),
            team: TeamId(1),
            control: PlayerControl::Ai,
            name: String::from("P3"),
            color_index: 3,
        },
    ];
    let mut w_hq = SimWorld::with_world(map.clone(), reg_hq, 3003, 2, cfg);
    let p1_cc = w_hq
        .spawn_unit(
            TeamId(0),
            uid("command_center"),
            map.tile_to_world_center(TilePos::new(10, 10)),
        )
        .ok_or("spawn p1 cc")?;
    if let Some(u) = w_hq.unit_mut(p1_cc) {
        u.owner = PlayerId(1);
    }
    let p0_builder = w_hq
        .spawn_unit(
            TeamId(0),
            builder_id,
            map.tile_to_world_center(TilePos::new(22, 22)),
        )
        .ok_or("spawn p0 builder")?;
    if let Some(u) = w_hq.unit_mut(p0_builder) {
        u.owner = PlayerId(0);
    }
    let p1_builder = w_hq
        .spawn_unit(
            TeamId(0),
            builder_id,
            map.tile_to_world_center(TilePos::new(26, 22)),
        )
        .ok_or("spawn p1 builder")?;
    if let Some(u) = w_hq.unit_mut(p1_builder) {
        u.owner = PlayerId(1);
    }
    let p2_cc = w_hq
        .spawn_unit(
            TeamId(1),
            uid("command_center"),
            map.tile_to_world_center(TilePos::new(40, 40)),
        )
        .ok_or("spawn p2 cc")?;
    if let Some(u) = w_hq.unit_mut(p2_cc) {
        u.owner = PlayerId(2);
    }
    let _ = w_hq.step(&[]);

    let hq_tile = TilePos::new(22, 26);
    assert!(
        rw_headless::diagnose_build_placement(
            &w_hq,
            TeamId(0),
            uid("command_center"),
            hq_tile,
            Some(p0_builder),
            true,
        )
        .is_ok(),
        "P3AH-003(a): Player 0 must be allowed to rebuild Command Center while allied Player 1 has HQ"
    );
    let p1_err = rw_headless::diagnose_build_placement(
        &w_hq,
        TeamId(0),
        uid("command_center"),
        hq_tile,
        Some(p1_builder),
        true,
    )
    .expect_err("P3AH-003(a): Player 1 still owns an HQ and must still hit command_center_limit");
    assert_eq!(p1_err.0, "command_center_limit");
    let mut credits = BTreeMap::new();
    let hq_cmd = rw_headless::HeadlessCommand::Replay(ReplayCommand::Stamped(StampedCommand {
        tick: w_hq.tick(),
        player: PlayerId(0),
        sequence: 1,
        command: PlayerCommand::BuildStructure {
            builders: vec![p0_builder],
            structure_type: uid("command_center"),
            tile: hq_tile,
            queued: false,
        },
    }));
    rw_headless::mcp_commands::validate_command_pre_execution(
        &w_hq,
        w_hq.tick(),
        &hq_cmd,
        false,
        &mut credits,
        true,
    )
    .map_err(|e| format!("P3AH-003(a) command rejected: {e:?}"))?;

    // (b) Multi-tile (2x2) extractor (`requires_resource_node: true`) on a single-tile ResourceNode
    // surrounded by Land MUST pass `diagnose_build_placement` matching `SimWorld`.
    let mut reg_ext = (*reg).clone();
    let ext_id = uid("extractor_t1");
    let ext_proto = reg_ext
        .units
        .iter_mut()
        .find(|u| u.id == ext_id)
        .ok_or("extractor_t1 proto")?;
    ext_proto.traits.footprint_tiles = Some([2, 2]);
    let reg_ext = Arc::new(reg_ext);

    let mut map_ext = MapData::flat_industrial(32, 32);
    let node_tile = TilePos::new(16, 16);
    let _ = map_ext.set_tile(node_tile, TerrainKind::ResourceNode);
    map_ext.resource_nodes.push(node_tile);
    let mut cfg_ext = MatchConfig::default_skirmish(3004, "p3ah003_ext");
    cfg_ext.set_fog_mode(FogMode::None);
    let mut w_ext = SimWorld::with_world(map_ext.clone(), reg_ext, 3004, 2, cfg_ext);
    let b_ext = w_ext
        .spawn_unit(
            TeamId(0),
            uid("builder"),
            map_ext.tile_to_world_center(TilePos::new(14, 16)),
        )
        .ok_or("spawn ext builder")?;
    let _ = w_ext.step(&[]);
    assert!(w_ext.can_place_structure_for_player(PlayerId(0), TeamId(0), ext_id, node_tile, &[]));
    assert!(
        rw_headless::diagnose_build_placement(
            &w_ext,
            TeamId(0),
            ext_id,
            node_tile,
            Some(b_ext),
            false,
        )
        .is_ok(),
        "P3AH-003(b): multi-tile extractor anchored on a single-tile ResourceNode must be admitted"
    );

    // (c) `map.block_buildings` MUST reject build placement (including unqueued `respect_fog=false`)
    // while still honoring `unexplored_territory` first under `respect_fog=true`.
    let mut map_blk = MapData::flat_industrial(32, 32);
    map_blk.block_buildings.resize(map_blk.tiles.len(), false);
    let blocked_tile = TilePos::new(18, 18);
    let idx = map_blk.tile_index(blocked_tile).ok_or("tile_index")?;
    map_blk.block_buildings[idx] = true;
    let mut cfg_blk = MatchConfig::default_skirmish(3005, "p3ah003_blk");
    cfg_blk.set_fog_mode(FogMode::Los);
    let mut w_blk = SimWorld::with_world(map_blk.clone(), Arc::clone(&reg), 3005, 2, cfg_blk);
    let b_blk = w_blk
        .spawn_unit(
            TeamId(0),
            uid("builder"),
            map_blk.tile_to_world_center(TilePos::new(14, 18)),
        )
        .ok_or("spawn blk builder")?;
    let _ = w_blk.step(&[]);
    let mut blk_credits = BTreeMap::new();
    let blk_cmd = rw_headless::HeadlessCommand::Replay(ReplayCommand::Stamped(StampedCommand {
        tick: w_blk.tick(),
        player: PlayerId(0),
        sequence: 1,
        command: PlayerCommand::BuildStructure {
            builders: vec![b_blk],
            structure_type: uid("turret_t1"),
            tile: blocked_tile,
            queued: false,
        },
    }));
    let err_omni = rw_headless::mcp_commands::validate_command_pre_execution(
        &w_blk,
        w_blk.tick(),
        &blk_cmd,
        false,
        &mut blk_credits,
        false,
    )
    .expect_err("P3AH-003(c): block_buildings tile must reject under respect_fog=false");
    assert_eq!(err_omni.code, "invalid_terrain");

    let unexp_blk_tile = TilePos::new(28, 28);
    let unexp_idx = map_blk.tile_index(unexp_blk_tile).ok_or("unexp idx")?;
    let mut map_blk2 = map_blk;
    map_blk2.block_buildings[unexp_idx] = true;
    let mut cfg_blk2 = MatchConfig::default_skirmish(3006, "p3ah003_blk_fog");
    cfg_blk2.set_fog_mode(FogMode::Los);
    let mut w_blk2 = SimWorld::with_world(map_blk2.clone(), Arc::clone(&reg), 3006, 2, cfg_blk2);
    let b_blk2 = w_blk2
        .spawn_unit(
            TeamId(0),
            uid("builder"),
            map_blk2.tile_to_world_center(TilePos::new(6, 6)),
        )
        .ok_or("spawn blk2 builder")?;
    let _ = w_blk2.step(&[]);
    let fog_err = rw_headless::diagnose_build_placement(
        &w_blk2,
        TeamId(0),
        uid("turret_t1"),
        unexp_blk_tile,
        Some(b_blk2),
        true,
    )
    .expect_err("unexplored block_buildings tile must fail with unexplored_territory");
    assert_eq!(fog_err.0, "unexplored_territory");
    Ok(())
}

/// `P3AH-004`: Boundary-tick cooldown admission for `BlinkFromSlot`, `UseAbility(Blink)`, and
/// modular `UseAbility(ModularInstall*)` MUST compare against `upcoming_sim_clock_ms(world)`.
#[test]
fn p3ah004_boundary_tick_cooldown_admission_matches_sim_world() -> TestResult {
    use rw_sim::MapData;
    use rw_types::{
        AbilityEffect, FogMode, ModularSlotKind, PlayerCommand, StampedCommand, TeamId, TilePos,
    };

    let mods_path = workspace_root().join("mods");
    let reg = Arc::new(ModLoader::new().load_directory(&mods_path)?.registry);
    let uid = |code: &str| {
        reg.units
            .iter()
            .find(|u| u.code_name == code || u.code_name.ends_with(&format!(":{code}")))
            .expect(code)
            .id
    };
    let map = MapData::flat_industrial(48, 48);
    let mut cfg = MatchConfig::default_skirmish(3004, "p3ah004");
    cfg.set_fog_mode(FogMode::None);
    cfg.starting_credits = 50_000;
    let mut world = SimWorld::with_world(map.clone(), Arc::clone(&reg), 3004, 2, cfg);
    let _ = world.spawn_unit(
        TeamId(0),
        uid("command_center"),
        map.tile_to_world_center(TilePos::new(10, 10)),
    );
    let _ = world.spawn_unit(
        TeamId(1),
        uid("command_center"),
        map.tile_to_world_center(TilePos::new(38, 38)),
    );
    let spider = world
        .spawn_unit(
            TeamId(0),
            uid("modular_spider"),
            map.tile_to_world_center(TilePos::new(20, 20)),
        )
        .ok_or("spawn spider")?;
    let _ = world.step(&[]);

    // Configure slot 0 with a completed Blink module expiring on the very next tick
    // (`sim_clock_ms < expiry <= upcoming_sim_clock_ms`), and fill slots 1..6 with a
    // cancel-cooldown also expiring on that exact next tick.
    let pre_clock = world.sim_clock_ms();
    let boundary_expiry = pre_clock + 10; // SimWorld::step advances by ~16.67 ms before draining cmds!
    if let Some(u) = world.unit_mut(spider) {
        u.modular_slots[0].kind = ModularSlotKind::Blink;
        u.modular_slot_work[0].completed = true;
        u.modular_has_blink = true;
        u.modular_slot_children[0].blink_cooldown_until_ms = boundary_expiry;
        u.modular_slot_children[0].cooldown_until_ms = boundary_expiry;
        for idx in 1..6 {
            u.modular_slot_children[idx].cooldown_until_ms = boundary_expiry;
        }
    }

    let dest = map.tile_to_world_center(TilePos::new(25, 20));
    let blink_ab = reg
        .abilities
        .iter()
        .find(|a| a.code_name.ends_with("modular_blink"))
        .ok_or("modular_blink")?
        .id;
    let install_ab = reg
        .abilities
        .iter()
        .find(|a| a.effect_kind() == AbilityEffect::ModularInstallSmallGun)
        .ok_or("modular_install_small_gun")?
        .id;

    // 1. `BlinkFromSlot` must be admitted on the boundary tick.
    let mut c1 = BTreeMap::new();
    let cmd_bfs = rw_headless::HeadlessCommand::Replay(ReplayCommand::Stamped(StampedCommand {
        tick: world.tick(),
        player: PlayerId(0),
        sequence: 1,
        command: PlayerCommand::BlinkFromSlot {
            spider,
            slot: 0,
            destination: dest,
        },
    }));
    rw_headless::mcp_commands::validate_command_pre_execution(
        &world,
        world.tick(),
        &cmd_bfs,
        false,
        &mut c1,
        false,
    )
    .map_err(|e| format!("P3AH-004: BlinkFromSlot falsely rejected on boundary tick: {e:?}"))?;

    // 2. `UseAbility(Blink)` must be admitted on the boundary tick.
    let mut c2 = BTreeMap::new();
    let cmd_ub = rw_headless::HeadlessCommand::Replay(ReplayCommand::Stamped(StampedCommand {
        tick: world.tick(),
        player: PlayerId(0),
        sequence: 2,
        command: PlayerCommand::UseAbility {
            units: vec![spider],
            ability: blink_ab,
            target_point: Some(dest),
            target_unit: None,
        },
    }));
    rw_headless::mcp_commands::validate_command_pre_execution(
        &world,
        world.tick(),
        &cmd_ub,
        false,
        &mut c2,
        false,
    )
    .map_err(|e| format!("P3AH-004: UseAbility(Blink) falsely rejected on boundary tick: {e:?}"))?;

    // 3. `UseAbility(ModularInstallSmallGun)` must be admitted on the boundary tick.
    let mut c3 = BTreeMap::new();
    let cmd_inst = rw_headless::HeadlessCommand::Replay(ReplayCommand::Stamped(StampedCommand {
        tick: world.tick(),
        player: PlayerId(0),
        sequence: 3,
        command: PlayerCommand::UseAbility {
            units: vec![spider],
            ability: install_ab,
            target_point: None,
            target_unit: None,
        },
    }));
    rw_headless::mcp_commands::validate_command_pre_execution(
        &world,
        world.tick(),
        &cmd_inst,
        false,
        &mut c3,
        false,
    )
    .map_err(|e| {
        format!("P3AH-004: UseAbility(ModularInstall) falsely rejected on boundary tick: {e:?}")
    })?;

    // Verify SimWorld actually executes the boundary-tick BlinkFromSlot on the very next step!
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::BlinkFromSlot {
            spider,
            slot: 0,
            destination: dest,
        },
    }]);
    let spider_after = world.unit(spider).ok_or("spider after")?;
    assert!(
        spider_after.modular_slot_children[0].blink_cooldown_until_ms > boundary_expiry
            || spider_after.pos.distance(dest) < rw_types::Fixed::from_int(2),
        "P3AH-004: SimWorld must execute the admitted boundary-tick blink on the next step"
    );
    Ok(())
}

/// `P3AH-005`: Same-tick `BuildStructure` admission MUST project reservations to block double-build
/// on the same tile, allow same-tick `sell_structure` + `build_structure`, and enforce
/// `MAX_ORDER_QUEUE` on queued builds.
#[test]
fn p3ah005_same_tick_build_structure_reservations_sell_rebuild_and_queue_cap() -> TestResult {
    use rw_sim::MapData;
    use rw_types::FogMode;

    let tmp = TempDirGuard::new("p3ah005_batch")?;
    let save_path = tmp.path().join("flat_batch.rws");
    let map = MapData::flat_industrial(64, 64);
    let reg = Arc::new(
        ModLoader::new()
            .load_directory(&workspace_root().join("mods"))?
            .registry,
    );
    let mut cfg = MatchConfig::default_skirmish(3005, "p3ah005_flat");
    cfg.set_fog_mode(FogMode::None);
    cfg.starting_credits = 50_000;
    let world = SimWorld::with_world(map.clone(), Arc::clone(&reg), 3005, 2, cfg.clone());
    let mut rec = ReplayRecorder::with_defaults(cfg, map.content_hash(), reg.content_hash);
    rec.record_checkpoint(world.checksums());
    MatchSave::capture("p3ah005_flat", &rec, &world).save_to_path(&save_path)?;

    let mut server = McpServer::new();
    let loaded = call_tool(
        &mut server,
        "load_match",
        &json!({
            "path": save_path.display().to_string(),
            "mods_dir": core_mods_dir(),
            "enable_ai_opponents": false
        }),
    )?;
    let mid = loaded["match_id"].as_str().ok_or("match_id")?.to_owned();
    let _ = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "commands": [
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "command_center", "x": 6.0, "y": 6.0 },
                { "type": "sandbox_spawn_unit", "team": 1, "unit_type": "command_center", "x": 58.0, "y": 58.0 },
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "builder", "x": 14.0, "y": 14.0 },
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "builder", "x": 16.0, "y": 14.0 },
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "turret_t1", "x": 28.5, "y": 28.5 }
            ]
        }),
    )?;
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": mid, "ticks": 1 }),
    )?;
    let state = call_tool(&mut server, "inspect_state", &json!({ "match_id": mid }))?;
    let builders: Vec<Value> = state["units"]
        .as_array()
        .ok_or("units")?
        .iter()
        .filter(|u| {
            u["team"].as_u64() == Some(0)
                && u["code_name"]
                    .as_str()
                    .is_some_and(|c| c.ends_with(":builder") || c == "builder")
        })
        .map(|u| u["id"].clone())
        .collect();
    assert!(builders.len() >= 2, "expected >= 2 builders");
    let b1 = builders[0].clone();
    let b2 = builders[1].clone();
    let turret = find_unit(&state, 0, "turret_t1")?;

    // 1. Same-tick double-build on identical tile (20, 20) -> first accepted, second rejected!
    let dbl = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "commands": [
                { "type": "build_structure", "player": 0, "builders": [b1], "structure": "land_factory_t1", "tile_x": 20, "tile_y": 20 },
                { "type": "build_structure", "player": 0, "builders": [b2], "structure": "land_factory_t1", "tile_x": 20, "tile_y": 20 }
            ]
        }),
    )?;
    assert_eq!(dbl["accepted_count"], 1, "P3AH-005(1): {dbl}");
    assert_eq!(dbl["rejected_count"], 1, "P3AH-005(1): {dbl}");
    assert_eq!(dbl["rejected"][0]["code"], "footprint_blocked");

    // 2. Same-tick sell_structure + build_structure on turret tile (28, 28) -> BOTH accepted!
    let sell_rebuild = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": mid,
            "commands": [
                { "type": "sell_structure", "player": 0, "structure": turret },
                { "type": "build_structure", "player": 0, "builders": [b2], "structure": "turret_t1", "tile_x": 28, "tile_y": 28 }
            ]
        }),
    )?;
    assert_eq!(
        sell_rebuild["accepted_count"], 2,
        "P3AH-005(2): {sell_rebuild}"
    );
    assert_eq!(
        sell_rebuild["rejected_count"], 0,
        "P3AH-005(2): {sell_rebuild}"
    );

    // 3. Queue overflow: active order + `MAX_ORDER_QUEUE` queued build_structure orders fills
    //    `MAX_ORDER_QUEUE`, and the next queued build_structure is rejected with `queue_full`.
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": mid, "ticks": 1 }),
    )?;
    let max_q = rw_sim::unit::MAX_ORDER_QUEUE;
    let mut queue_cmds: Vec<Value> = Vec::with_capacity(max_q + 2);
    // Active unqueued build at (4, 14), then `max_q + 1` distinct queued builds on open land.
    queue_cmds.push(json!({
        "type": "build_structure",
        "player": 0,
        "builders": [b1],
        "structure": "turret_t1",
        "tile_x": 4,
        "tile_y": 14,
        "queued": false
    }));
    let mut placed = 0_usize;
    'grid: for y in (34_i32..56).step_by(3) {
        for x in (4_i32..52).step_by(3) {
            queue_cmds.push(json!({
                "type": "build_structure",
                "player": 0,
                "builders": [b1],
                "structure": "turret_t1",
                "tile_x": x,
                "tile_y": y,
                "queued": true
            }));
            placed += 1;
            if placed == max_q + 1 {
                break 'grid;
            }
        }
    }
    assert_eq!(placed, max_q + 1, "expected max_q + 1 candidate tiles");
    let q_resp = call_tool(
        &mut server,
        "issue_commands",
        &json!({ "match_id": mid, "commands": queue_cmds }),
    )?;
    assert_eq!(
        q_resp["accepted_count"].as_u64(),
        Some((1 + max_q) as u64),
        "1 active + MAX_ORDER_QUEUE queued must succeed: {q_resp}"
    );
    assert_eq!(
        q_resp["rejected_count"], 1,
        "MAX_ORDER_QUEUE + 1 queued build must reject: {q_resp}"
    );
    assert_eq!(q_resp["rejected"][0]["code"], "queue_full");
    Ok(())
}

/// `P3AH-010`: `step_ticks` MUST filter fogged `events.commands_rejected` using
/// `headless_command_owner_team_in_world` so sparse authored scenario seats (e.g. Player 4 on
/// Team 1 in `challenge_1v3_island`) deliver rejections to their resolved team and never leak
/// to unrelated teams.
#[test]
fn p3ah010_step_ticks_fog_filtered_rejection_uses_world_resolved_team() -> TestResult {
    use rw_types::{PlayerCommand, StampedCommand, UnitId};

    let tmp = TempDirGuard::new("p3ah010_sparse_rej")?;
    let base_path = tmp.path().join("sparse_base.rws");
    let save_path = tmp.path().join("sparse_pending.rws");

    // Create `challenge_1v3_island`, where sparse authored PlayerId(4) belongs to TeamId(1)
    // (absent from default 2-player `config.players`), save it, inject a future-tick failing
    // pending command for PlayerId(4), and verify `step_ticks` delivers the rejection to Team 1
    // (and hides it from Team 0) under `respect_fog: true`.
    let mut server = McpServer::new();
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 3010,
            "map_id": "challenge_1v3_island",
            "maps_dir": stock_maps_dir(),
            "mods_dir": core_mods_dir(),
            "fog_mode": "los",
            "enable_ai_opponents": false
        }),
    )?;
    let seed_mid = created["match_id"].as_str().ok_or("match_id")?.to_owned();
    let _ = call_tool(
        &mut server,
        "save_match",
        &json!({ "match_id": seed_mid, "path": base_path.display().to_string() }),
    )?;
    let pending_cmd = ReplayCommand::Stamped(StampedCommand {
        tick: Tick(2),
        player: PlayerId(4),
        sequence: 1,
        command: PlayerCommand::Stop {
            units: vec![UnitId::new(9999, 1)],
        },
    });
    let save = MatchSave::load_from_path(&base_path)?
        .with_pending_commands(vec![(Tick(2), vec![pending_cmd])]);
    save.save_to_path(&save_path)?;

    let load_copy = |srv: &mut McpServer| -> Result<String, Box<dyn std::error::Error>> {
        let loaded = call_tool(
            srv,
            "load_match",
            &json!({
                "path": save_path.display().to_string(),
                "mods_dir": core_mods_dir(),
                "enable_ai_opponents": false
            }),
        )?;
        Ok(loaded["match_id"].as_str().ok_or("match_id")?.to_owned())
    };

    let mid_t1 = load_copy(&mut server)?;
    let mid_t0 = load_copy(&mut server)?;

    let step_t1 = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": mid_t1, "ticks": 3, "perspective_team": 1, "perspective_player": 4, "respect_fog": true }),
    )?;
    let rej_t1 = step_t1["events"]["commands_rejected"]
        .as_array()
        .ok_or("rej_t1")?;
    assert_eq!(
        rej_t1.len(),
        1,
        "P3AH-010: Team 1 viewer MUST receive rejection for sparse authored Player 4 (team 1): {step_t1}"
    );

    let step_t0 = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": mid_t0, "ticks": 3, "perspective_team": 0, "respect_fog": true }),
    )?;
    let rej_t0 = step_t0["events"]["commands_rejected"]
        .as_array()
        .ok_or("rej_t0")?;
    assert!(
        rej_t0.is_empty(),
        "P3AH-010: Team 0 viewer MUST NOT receive Team 1 sparse seat's rejection: {step_t0}"
    );
    Ok(())
}
