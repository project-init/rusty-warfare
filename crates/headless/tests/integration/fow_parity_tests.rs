//! Comprehensive Stage 5B Fog-of-War & Visibility parity tests for `rw-headless` MCP and
//! offscreen `render_frame` PNG rendering.
//!
//! Covers EVERY P0/P1/P2 MCP Fog-of-War & Visibility invariant:
//! 1. `step_ticks(respect_fog: true)` strictly filters `unit_counts_per_team`,
//!    `structure_counts_per_team`, and `team_credits` to `perspective_team` only.
//! 2. `create_match(fog_mode: "none" | "regular" | "los")` + backwards-compatible `fog_of_war`
//!    and effective `fog_mode` in `create_match` & `inspect_state`.
//! 3. `inspect_state(respect_fog: true)` emits unidentified `radar_blips` (`{x, y, domain}`,
//!    excluding submerged subs & cloaked stealth) AND fog-memory `remembered_structures`
//!    (`{unit_type, code_name, team, tile_x, tile_y, is_complete}`).
//! 4. `nuke_detonations` redacts `x`, `y`, and `team` to `null` when `visible: false`.
//! 5. Cloaked `units_destroyed` (`actor_stealth: true`) hidden without `stealth_detect`, shown
//!    with `stealth_detect`.
//! 6. `suggest_build_tile(respect_fog: true)` & `issue_commands(respect_fog: true)` reject
//!    unexplored tiles as `"unexplored_territory"` and NEVER probe fogged enemy buildings or
//!    hidden enemy `UnitId`s.
//! 7. `inspect_map(respect_fog: true)` redacts unexplored non-viewer enemy spawns.
//! 8. `render_frame(respect_fog: true)` outputs exact pitch-black RGB `(0, 0, 0)` on pure
//!    unexplored shroud (zero cliff/terrain/water layout leak!) and renders `fog_ghosts`.

use std::error::Error;
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use rw_headless::McpServer;
use rw_modding::ModLoader;
use rw_net::{MatchSave, ReplayRecorder};
use rw_sim::{MapData, SimWorld};
use rw_types::{FogMode, MatchConfig, WinCondition};
use serde_json::{Value, json};

type TestResult<T = ()> = Result<T, Box<dyn Error>>;

static TEMP_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

/// RAII temp `mods/` directory bundling a copy of `mods/core` plus a tiny `stealth_test` mod
/// defining `stealth_test:cloaked_recon` (`stealth = true`) to exercise cloaked FOW invariants
/// without modifying core `mods/core` units (where `spy_drone` has `stealth = false`).
struct TempStealthModsDir {
    root: PathBuf,
    mods_dir: PathBuf,
}

impl TempStealthModsDir {
    fn create(workspace_root: &Path) -> TestResult<Self> {
        let seq = TEMP_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let root =
            std::env::temp_dir().join(format!("rw_fow_stealth_mods_{}_{seq}", std::process::id()));
        if root.exists() {
            let _ = fs::remove_dir_all(&root);
        }
        let mods_dir = root.join("mods");
        copy_dir_recursive(
            &workspace_root.join("mods").join("core"),
            &mods_dir.join("core"),
        )?;
        let stealth_mod = mods_dir.join("stealth_test");
        fs::create_dir_all(stealth_mod.join("data").join("units"))?;
        fs::write(
            stealth_mod.join("mod.toml"),
            r#"id = "stealth_test"
name = "Stealth Recon FOW Test Mod"
version = "0.1.0"
description = "Adds a stealth=true recon drone for FOW radar & death redaction tests."
author = "RW Tests"

[dependencies]
core = "^1.0.0"
"#,
        )?;
        fs::write(
            stealth_mod
                .join("data")
                .join("units")
                .join("cloaked_recon.toml"),
            r#"[[units]]
code_name = "cloaked_recon"
display_name = "Cloaked Recon Drone"
move_domain = "air"
max_hp = 500
cost_credits = 1500
build_time_seconds = 8.0
move_speed = 2.40
turn_rate_deg_per_sec = 220.0
radius = 0.75
sight_range = 15.0
stealth = true
"#,
        )?;
        Ok(Self { root, mods_dir })
    }

    // The match creation tool does not expose elevation tactics. Load a tick-zero
    // checkpoint so the simulation and the recorded match both opt in.
    fn load_radar_match(&self, server: &mut McpServer, seed: u64) -> TestResult<String> {
        let mut cfg = MatchConfig::default_skirmish(seed, "fog_fixture");
        cfg.set_fog_mode(FogMode::Los);
        cfg.win_condition = WinCondition::Annihilation;
        cfg.elevation_tactics = true;
        let map = MapData::flat_industrial(64, 64)
            .with_name(cfg.map_id.clone())
            .with_biome(cfg.biome);
        let registry = ModLoader::new().load_directory(&self.mods_dir)?.registry;
        let mut recorder =
            ReplayRecorder::with_defaults(cfg.clone(), map.content_hash(), registry.content_hash);
        let world = SimWorld::with_world(map, Arc::new(registry), seed, 2, cfg);
        recorder.record_checkpoint(world.checksums());
        let path = self.root.join("radar.rws");
        MatchSave::capture("radar", &recorder, &world).save_to_path(&path)?;
        let loaded = call_tool(
            server,
            "load_match",
            &json!({
                "path": path, "mods_dir": self.mods_dir,
            }),
        )?;
        Ok(loaded["match_id"].as_str().ok_or("match_id")?.to_owned())
    }
}

impl Drop for TempStealthModsDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> TestResult {
    fs::create_dir_all(dst)?;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let src_path = entry.path();
        let dst_path = dst.join(entry.file_name());
        if entry.file_type()?.is_dir() {
            copy_dir_recursive(&src_path, &dst_path)?;
        } else {
            let _ = fs::copy(&src_path, &dst_path)?;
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

fn decode_png_rgba(png_bytes: &[u8]) -> TestResult<(u32, u32, Vec<u8>)> {
    let decoder = png::Decoder::new(Cursor::new(png_bytes));
    let mut reader = decoder.read_info()?;
    let mut buf = vec![0_u8; reader.output_buffer_size().ok_or("png buffer size")?];
    let info = reader.next_frame(&mut buf)?;
    buf.truncate(info.buffer_size());
    Ok((info.width, info.height, buf))
}

fn decode_base64(input: &str) -> TestResult<Vec<u8>> {
    let mut out = Vec::with_capacity((input.len() / 4) * 3);
    let val = |b: u8| -> Option<u32> {
        match b {
            b'A'..=b'Z' => Some(u32::from(b - b'A')),
            b'a'..=b'z' => Some(u32::from(b - b'a') + 26),
            b'0'..=b'9' => Some(u32::from(b - b'0') + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    };
    let bytes = input.as_bytes();
    for chunk in bytes.chunks(4) {
        if chunk.len() < 4 {
            return Err("invalid base64 length".into());
        }
        let a = val(chunk[0]).ok_or("bad base64 char")?;
        let b = val(chunk[1]).ok_or("bad base64 char")?;
        out.push(u8::try_from((a << 2) | (b >> 4)).unwrap_or(0));
        if chunk[2] != b'=' {
            let c = val(chunk[2]).ok_or("bad base64 char")?;
            out.push(u8::try_from(((b & 0x0F) << 4) | (c >> 2)).unwrap_or(0));
            if chunk[3] != b'=' {
                let d = val(chunk[3]).ok_or("bad base64 char")?;
                out.push(u8::try_from(((c & 0x03) << 6) | d).unwrap_or(0));
            }
        }
    }
    Ok(out)
}

#[test]
fn fow_step_ticks_hides_enemy_credits_and_counts_under_respect_fog() -> TestResult {
    let root = workspace_root();
    let mods_dir = root.join("mods").display().to_string();
    let mut server = McpServer::new();

    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 5001,
            "mods_dir": mods_dir,
            "fog_mode": "los",
            "team_count": 2,
            "starting_credits": 4000,
            "spawn_starting_units": true
        }),
    )?;
    let match_id = created["match_id"].as_str().ok_or("match_id")?;

    // Grant Team 1 extra credits & units so we can prove Team 0 never sees them under respect_fog.
    let _ = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "sandbox_grant_credits", "team": 1, "delta": 9999 },
                { "type": "sandbox_spawn_unit", "team": 1, "unit_type": "tank", "x": 52.0, "y": 52.0, "count": 4 }
            ]
        }),
    )?;

    // Fog-filtered step_ticks for Team 0: MUST contain ONLY team "0"!
    let fog_step = call_tool(
        &mut server,
        "step_ticks",
        &json!({
            "match_id": match_id,
            "ticks": 5,
            "perspective_team": 0,
            "respect_fog": true
        }),
    )?;
    let unit_counts = fog_step["unit_counts_per_team"]
        .as_object()
        .ok_or("unit_counts_per_team")?;
    let struct_counts = fog_step["structure_counts_per_team"]
        .as_object()
        .ok_or("structure_counts_per_team")?;
    let credits = fog_step["team_credits"].as_object().ok_or("team_credits")?;

    assert_eq!(
        unit_counts.len(),
        1,
        "leaked enemy unit_counts: {unit_counts:?}"
    );
    assert!(unit_counts.contains_key("0") && !unit_counts.contains_key("1"));
    assert_eq!(
        struct_counts.len(),
        1,
        "leaked enemy structure_counts: {struct_counts:?}"
    );
    assert!(struct_counts.contains_key("0") && !struct_counts.contains_key("1"));
    assert_eq!(credits.len(), 1, "leaked enemy credits: {credits:?}");
    assert!(credits.contains_key("0") && !credits.contains_key("1"));

    // Omniscient step_ticks (`respect_fog: false`): returns BOTH teams!
    let omni_step = call_tool(
        &mut server,
        "step_ticks",
        &json!({
            "match_id": match_id,
            "ticks": 1,
            "respect_fog": false
        }),
    )?;
    assert_eq!(
        omni_step["team_credits"]
            .as_object()
            .map(serde_json::Map::len),
        Some(2)
    );
    assert!(omni_step["unit_counts_per_team"]["1"].as_u64().unwrap_or(0) >= 5);
    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies all 3 RW fog modes (none, regular, los) plus invalid input and legacy fog_of_war"
)]
fn fow_create_match_supports_none_regular_and_los_fog_modes() -> TestResult {
    let root = workspace_root();
    let mods_dir = root.join("mods").display().to_string();
    let mut server = McpServer::new();

    // 1. Invalid fog_mode returns JSON-RPC -32602.
    let bad_resp = call_rpc(
        &mut server,
        "tools/call",
        &json!({
            "name": "create_match",
            "arguments": { "fog_mode": "invalid_mode", "mods_dir": mods_dir }
        }),
    )?;
    assert_eq!(bad_resp["error"]["code"], -32602);

    // 2. `fog_mode: "none"` -> enemy non-stealth units across the map are visible immediately!
    let m_none = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 5010,
            "map_id": "fog_fixture",
            "test_flat_map": true,
            "mods_dir": mods_dir,
            "fog_mode": "none",
            "spawn_starting_units": true
        }),
    )?;
    assert_eq!(m_none["fog_mode"], "none");
    assert_eq!(m_none["fog_of_war"], false);
    let none_id = m_none["match_id"].as_str().ok_or("none_id")?;
    let none_state = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": none_id, "team": 0, "respect_fog": true }),
    )?;
    assert_eq!(none_state["fog_mode"], "none");
    let none_units = none_state["units"].as_array().ok_or("units")?;
    assert!(
        none_units.iter().any(|u| u["team"] == 1),
        "fog_mode='none' must expose enemy non-stealth units across the map"
    );

    // 3. `fog_mode: "regular"` -> unexplored stays hidden, explored stays PERMANENTLY visible
    //    even after the scout dies!
    let m_reg = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 5011,
            "map_id": "fog_fixture",
            "test_flat_map": true,
            "mods_dir": mods_dir,
            "fog_mode": "regular",
            "spawn_starting_units": true
        }),
    )?;
    assert_eq!(m_reg["fog_mode"], "regular");
    assert_eq!(m_reg["fog_of_war"], true);
    let reg_id = m_reg["match_id"].as_str().ok_or("reg_id")?;

    let reg_before = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": reg_id, "team": 0, "respect_fog": true }),
    )?;
    assert_eq!(reg_before["fog_mode"], "regular");
    assert!(
        !reg_before["units"]
            .as_array()
            .ok_or("units")?
            .iter()
            .any(|u| u["team"] == 1),
        "fog_mode='regular' must hide unexplored enemy base initially"
    );

    // Scout Team 1's spawn at (54, 54) briefly, then destroy the scout -> in Regular mode,
    // explored tiles STAY permanently visible so Team 1's CC stays live in `units`!
    let _ = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": reg_id,
            "commands": [
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "tank", "x": 50.0, "y": 54.0, "count": 1 }
            ]
        }),
    )?;
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": reg_id, "ticks": 10 }),
    )?;
    let reg_scouted = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": reg_id, "team": 0, "respect_fog": true }),
    )?;
    let scout_id = reg_scouted["units"]
        .as_array()
        .ok_or("units")?
        .iter()
        .find(|u| u["team"] == 0 && u["code_name"].as_str().is_some_and(|c| c.contains("tank")))
        .map(|u| u["id"].clone())
        .ok_or("scout_id")?;
    let _ = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": reg_id,
            "commands": [
                { "type": "sandbox_destroy_unit", "unit": scout_id }
            ]
        }),
    )?;
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": reg_id, "ticks": 15 }),
    )?;
    let reg_after = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": reg_id, "team": 0, "respect_fog": true }),
    )?;
    assert!(
        reg_after["units"]
            .as_array()
            .ok_or("units")?
            .iter()
            .any(|u| u["team"] == 1),
        "fog_mode='regular' MUST keep explored enemy base permanently visible after scout dies!"
    );

    // 4. Backwards-compatible `fog_of_war: false` resolves to `fog_mode: "none"`.
    let m_legacy = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 5012,
            "map_id": "fog_fixture",
            "test_flat_map": true,
            "mods_dir": mods_dir,
            "fog_of_war": false
        }),
    )?;
    assert_eq!(m_legacy["fog_mode"], "none");
    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies radar_blips, remembered_structures, and render_frame fog_ghosts end-to-end"
)]
fn fow_inspect_state_emits_radar_blips_and_remembered_structures() -> TestResult {
    let root = workspace_root();
    let temp_mods = TempStealthModsDir::create(&root)?;
    let mut server = McpServer::new();
    let match_id = temp_mods.load_radar_match(&mut server, 5020)?;

    // Place a Team 0 Watch Tower T1 at (10, 10) (sight 34, extended detection 22, radar 42).
    // At (48, 10) (distance 38: OUTSIDE sight 34 & detect 22, INSIDE radar 42!):
    //   - Team 1 surface Tank -> MUST appear in `radar_blips` (unidentified: x, y, domain ONLY!)
    //   - Team 1 cloaked modded Stealth Recon -> MUST NOT appear in `radar_blips` or `units`!
    //   - Team 1 submerged Heavy Sub -> MUST NOT appear in `radar_blips` or `units`!
    // Also place a Team 1 Land Factory at (52, 52) (dist 59.4 > 42), scout it briefly with a Team 0 Scout Tank,
    // then remove the scout -> MUST appear in `remembered_structures`!
    let _ = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "watch_tower_t1", "x": 10.0, "y": 10.0, "count": 1 },
                { "type": "sandbox_spawn_unit", "team": 1, "unit_type": "tank", "x": 48.0, "y": 10.0, "count": 1 },
                { "type": "sandbox_spawn_unit", "team": 1, "unit_type": "cloaked_recon", "x": 48.0, "y": 12.0, "count": 1 },
                { "type": "sandbox_spawn_unit", "team": 1, "unit_type": "heavy_sub", "x": 48.0, "y": 8.0, "count": 1 },
                { "type": "sandbox_spawn_unit", "team": 1, "unit_type": "land_factory", "x": 52.0, "y": 52.0, "count": 1 },
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "tank", "x": 50.0, "y": 52.0, "count": 1 }
            ]
        }),
    )?;
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 10 }),
    )?;

    // The forward scout's sight lasts until the first LOS sweep.
    let mid_state = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id, "team": 0, "respect_fog": true }),
    )?;
    let scout_id = mid_state["units"]
        .as_array()
        .ok_or("units")?
        .iter()
        .find(|u| u["team"] == 0 && u["code_name"].as_str().is_some_and(|c| c.contains("tank")))
        .map(|u| u["id"].clone())
        .ok_or("scout_id")?;
    let _ = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [{ "type": "sandbox_destroy_unit", "unit": scout_id }]
        }),
    )?;
    let remaining = 110 - mid_state["tick"].as_u64().ok_or("tick")?;
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": remaining }),
    )?;
    let retained = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id, "team": 0, "respect_fog": true }),
    )?;
    assert_eq!(retained["tick"], 110);
    assert!(
        retained["units"]
            .as_array()
            .ok_or("units")?
            .iter()
            .any(|u| u["team"] == 1
                && u["code_name"]
                    .as_str()
                    .is_some_and(|c| c.contains("land_factory")))
    );
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 1 }),
    )?;

    let state = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id, "team": 0, "respect_fog": true }),
    )?;
    assert_eq!(state["tick"], 111);
    let visible_units = state["units"].as_array().ok_or("units")?;
    assert!(
        visible_units.iter().all(|u| u["team"] == 0),
        "no enemy unit should be directly visible after the LOS sweep: {visible_units:?}"
    );

    // Verify `radar_blips` contains ONLY the unidentified surface tank (x, y, domain ONLY!).
    let blips = state["radar_blips"].as_array().ok_or("radar_blips")?;
    assert_eq!(
        blips.len(),
        1,
        "expected exactly 1 radar blip (surface tank only, excluding spy_drone & attack_submarine): {blips:?}"
    );
    let blip = blips[0].as_object().ok_or("blip object")?;
    assert_eq!(
        blip.len(),
        3,
        "radar blip MUST contain only x, y, domain: {blip:?}"
    );
    assert!(blip.contains_key("x") && blip.contains_key("y"));
    assert_eq!(blip.get("domain").and_then(Value::as_str), Some("Land"));
    assert!(
        !blip.contains_key("unit_type") && !blip.contains_key("hp") && !blip.contains_key("id")
    );

    // Verify `remembered_structures` contains the previously scouted enemy land_factory!
    let remembered = state["remembered_structures"]
        .as_array()
        .ok_or("remembered_structures")?;
    assert_eq!(
        remembered.len(),
        1,
        "expected 1 remembered enemy land_factory in fog memory: {remembered:?}"
    );
    let rem = &remembered[0];
    assert!(
        rem["code_name"]
            .as_str()
            .is_some_and(|c| c.contains("land_factory")),
        "expected remembered land_factory, got {rem}"
    );
    assert_eq!(rem["team"], 1);
    assert_eq!(rem["tile_x"], 52);
    assert_eq!(rem["tile_y"], 52);
    assert_eq!(rem["is_complete"], true);
    assert!(rem["unit_type"].as_u64().is_some());

    // Also verify `render_frame` populates `fog_ghosts == 1` for that remembered structure!
    let frame = call_tool(
        &mut server,
        "render_frame",
        &json!({
            "match_id": match_id,
            "team": 0,
            "respect_fog": true,
            "width": 128,
            "height": 128,
            "include_image_content": false
        }),
    )?;
    assert_eq!(
        frame["fog_ghosts"], 1,
        "render_frame must emit remembered fog_ghost: {frame}"
    );
    assert_eq!(
        frame["radar_blips"], 1,
        "render_frame must emit 1 radar_blip: {frame}"
    );
    Ok(())
}

#[test]
fn fow_nuke_detonations_redact_fogged_coords_and_team_to_null() -> TestResult {
    let root = workspace_root();
    let mods_dir = root.join("mods").display().to_string();
    let mut server = McpServer::new();

    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 5030,
            "map_id": "fog_fixture",
            "test_flat_map": true,
            "mods_dir": mods_dir,
            "fog_mode": "los",
            "nukes_enabled": true,
            "spawn_starting_units": true
        }),
    )?;
    let match_id = created["match_id"].as_str().ok_or("match_id")?;

    // Spawn a Team 1 nuke silo in fog at (52, 52), stockpile a warhead, and fire at a fogged
    // target (28, 52) (distance 24.0 >= 13.0 min range, and 45.6 tiles from Team 0's base at (10, 10)).
    let _ = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "sandbox_spawn_unit", "team": 1, "unit_type": "nuke_launcher", "x": 52.0, "y": 52.0, "count": 1 }
            ]
        }),
    )?;
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 2 }),
    )?;
    let omni = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id, "respect_fog": false }),
    )?;
    let silo_id = omni["units"]
        .as_array()
        .ok_or("units")?
        .iter()
        .find(|u| u["team"] == 1 && u["code_name"].as_str().is_some_and(|c| c.contains("nuke")))
        .map(|u| u["id"].clone())
        .ok_or("silo_id")?;

    let _ = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "sandbox_stockpile_ordnance", "unit": silo_id, "nukes": 1 }
            ]
        }),
    )?;
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 2 }),
    )?;
    let launch_res = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "launch_nuke", "player": 1, "silo": silo_id, "x": 28.0, "y": 52.0 }
            ]
        }),
    )?;
    assert_eq!(launch_res["accepted_count"], 1, "{launch_res}");

    let stepped = call_tool(
        &mut server,
        "step_ticks",
        &json!({
            "match_id": match_id,
            "ticks": 650,
            "perspective_team": 0,
            "respect_fog": true
        }),
    )?;
    let dets = stepped["events"]["nuke_detonations"]
        .as_array()
        .ok_or("nuke_detonations")?;
    assert!(
        !dets.is_empty(),
        "expected fogged nuke detonation event: {stepped}"
    );
    let det = &dets[0];
    assert_eq!(
        det["visible"], false,
        "fogged detonation must be visible=false: {det}"
    );
    assert!(det["x"].is_null(), "fogged nuke detonation leaked x: {det}");
    assert!(det["y"].is_null(), "fogged nuke detonation leaked y: {det}");
    assert!(
        det["team"].is_null(),
        "fogged nuke detonation leaked team: {det}"
    );
    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies cloaked enemy death suppression without detector and reporting with detector"
)]
fn fow_cloaked_units_destroyed_hidden_without_detector_and_visible_with_detector() -> TestResult {
    let root = workspace_root();
    let temp_mods = TempStealthModsDir::create(&root)?;
    let mut server = McpServer::new();
    let match_id = temp_mods.load_radar_match(&mut server, 5040)?;

    // Team 0 Tank at (20, 20) (normal sight 14, ZERO stealth_detect!) + Team 1 cloaked Stealth Recon
    // right next to it at (22, 20).
    let _ = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "tank", "x": 20.0, "y": 20.0, "count": 1 },
                { "type": "sandbox_spawn_unit", "team": 1, "unit_type": "cloaked_recon", "x": 22.0, "y": 20.0, "count": 1 }
            ]
        }),
    )?;
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 8 }),
    )?;
    let omni = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id, "respect_fog": false }),
    )?;
    let spy1_id = omni["units"]
        .as_array()
        .ok_or("units")?
        .iter()
        .find(|u| u["team"] == 1)
        .map(|u| u["id"].clone())
        .ok_or("spy1_id")?;

    // Destroy cloaked spy drone WITHOUT stealth_detect -> MUST NOT appear in Team 0's `units_destroyed`!
    let _ = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [{ "type": "sandbox_destroy_unit", "unit": spy1_id }]
        }),
    )?;
    let step_no_det = call_tool(
        &mut server,
        "step_ticks",
        &json!({
            "match_id": match_id,
            "ticks": 2,
            "perspective_team": 0,
            "respect_fog": true
        }),
    )?;
    let deaths_no_det = step_no_det["events"]["units_destroyed"]
        .as_array()
        .ok_or("units_destroyed")?;
    assert!(
        deaths_no_det.is_empty(),
        "cloaked enemy death without stealth_detect MUST be hidden: {deaths_no_det:?}"
    );

    // Now spawn a completed Team 0 Watch Tower (detects_stealth_range = 22) + another Team 1 cloaked_recon!
    let _ = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "watch_tower_t1", "x": 20.0, "y": 22.0, "count": 1 },
                { "type": "sandbox_spawn_unit", "team": 1, "unit_type": "cloaked_recon", "x": 22.0, "y": 20.0, "count": 1 }
            ]
        }),
    )?;
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 8 }),
    )?;
    let omni2 = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id, "respect_fog": false }),
    )?;
    let spy2_id = omni2["units"]
        .as_array()
        .ok_or("units")?
        .iter()
        .find(|u| u["team"] == 1)
        .map(|u| u["id"].clone())
        .ok_or("spy2_id")?;
    let _ = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [{ "type": "sandbox_destroy_unit", "unit": spy2_id }]
        }),
    )?;
    let step_with_det = call_tool(
        &mut server,
        "step_ticks",
        &json!({
            "match_id": match_id,
            "ticks": 2,
            "perspective_team": 0,
            "respect_fog": true
        }),
    )?;
    let deaths_with_det = step_with_det["events"]["units_destroyed"]
        .as_array()
        .ok_or("units_destroyed")?;
    assert_eq!(
        deaths_with_det.len(),
        1,
        "cloaked enemy death WITH active stealth_detect MUST be reported: {deaths_with_det:?}"
    );
    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies suggest_build_tile and issue_commands prevent probing hidden enemy buildings and UnitIds"
)]
fn fow_suggest_build_tile_and_issue_commands_cannot_probe_hidden_buildings_or_unit_ids()
-> TestResult {
    let root = workspace_root();
    let mods_dir = root.join("mods").display().to_string();
    let mut server = McpServer::new();

    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 5050,
            "mods_dir": mods_dir,
            "fog_mode": "los",
            "spawn_starting_units": true
        }),
    )?;
    let match_id = created["match_id"].as_str().ok_or("match_id")?;

    // Inspect omniscient map to locate a hidden resource node far from Team 0 (52, 52 area) and
    // an open tile at (40, 40).
    let omni_map = call_tool(
        &mut server,
        "inspect_map",
        &json!({ "match_id": match_id, "respect_fog": false }),
    )?;
    let nodes = omni_map["resource_nodes"].as_array().ok_or("nodes")?;
    let far_node = nodes
        .iter()
        .find(|n| n["tile_x"].as_i64().unwrap_or(0) > 40)
        .ok_or("far resource node")?;
    let node_col = far_node["tile_x"].as_i64().ok_or("tile_x")?;
    let node_row = far_node["tile_y"].as_i64().ok_or("tile_y")?;
    let node_world_x = far_node["x"].as_f64().ok_or("world x")?;
    let node_world_y = far_node["y"].as_f64().ok_or("world y")?;

    let omni_state = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id, "respect_fog": false }),
    )?;
    let builder0 = omni_state["units"]
        .as_array()
        .ok_or("units")?
        .iter()
        .find(|u| {
            u["team"] == 0
                && u["code_name"]
                    .as_str()
                    .is_some_and(|c| c.contains("builder"))
        })
        .map(|u| u["id"].clone())
        .ok_or("builder0")?;
    let hidden_enemy_cc = omni_state["units"]
        .as_array()
        .ok_or("units")?
        .iter()
        .find(|u| {
            u["team"] == 1
                && u["code_name"]
                    .as_str()
                    .is_some_and(|c| c.contains("command"))
        })
        .map(|u| u["id"].clone())
        .ok_or("hidden_enemy_cc")?;

    // 1. Unexplored tile MUST be rejected as `"unexplored_territory"` (even over a resource pool!).
    let unexp_sug = call_tool(
        &mut server,
        "suggest_build_tile",
        &json!({
            "match_id": match_id,
            "team": 0,
            "structure": "extractor_t1",
            "builder": builder0,
            "tile_x": node_col,
            "tile_y": node_row,
            "respect_fog": true
        }),
    )?;
    assert_eq!(unexp_sug["candidate"]["valid"], false);
    assert_eq!(unexp_sug["candidate"]["code"], "unexplored_territory");

    // 2. Explore (40, 40) briefly with a scout, remove the scout, then place a hidden Team 1
    //    land_factory at (40, 40) AND a hidden Team 1 extractor on the explored far node!
    let _ = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "tank", "x": node_world_x, "y": node_world_y, "count": 1 },
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "tank", "x": 40.0, "y": 40.0, "count": 1 }
            ]
        }),
    )?;
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 8 }),
    )?;
    let mid = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id, "respect_fog": false }),
    )?;
    let scout_ids: Vec<Value> = mid["units"]
        .as_array()
        .ok_or("units")?
        .iter()
        .filter(|u| u["team"] == 0 && u["code_name"].as_str().is_some_and(|c| c.contains("tank")))
        .map(|u| u["id"].clone())
        .collect();
    assert_eq!(scout_ids.len(), 2);
    let cleanup_cmds: Vec<Value> = scout_ids
        .into_iter()
        .map(|id| json!({ "type": "sandbox_destroy_unit", "unit": id }))
        .collect();
    let _ = call_tool(
        &mut server,
        "issue_commands",
        &json!({ "match_id": match_id, "commands": cleanup_cmds }),
    )?;
    // Buildings placed before the sweep would be seen and remembered.
    let remaining = 111 - mid["tick"].as_u64().ok_or("tick")?;
    let swept = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": remaining }),
    )?;
    assert_eq!(swept["tick"], 111);
    let placed = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "sandbox_spawn_unit", "team": 1, "unit_type": "land_factory", "x": 40.0, "y": 40.0, "count": 1 },
                { "type": "sandbox_spawn_unit", "team": 1, "unit_type": "extractor_t1", "x": node_world_x, "y": node_world_y, "count": 1 }
            ]
        }),
    )?;
    assert_eq!(placed["accepted_count"], 2);
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 12 }),
    )?;

    // Both (40, 40) and (node_col, node_row) are Explored (NOT Visible) and occupied by hidden enemy
    // buildings: `suggest_build_tile(respect_fog: true)` MUST NOT leak `footprint_blocked` or
    // `resource_node_occupied`!
    let explored_fac = call_tool(
        &mut server,
        "suggest_build_tile",
        &json!({
            "match_id": match_id,
            "team": 0,
            "structure": "land_factory",
            "builder": builder0,
            "tile_x": 40,
            "tile_y": 40,
            "respect_fog": true
        }),
    )?;
    assert_eq!(
        explored_fac["candidate"]["valid"], true,
        "suggest_build_tile(respect_fog: true) leaked hidden enemy land_factory in explored fog: {explored_fac}"
    );
    let explored_ext = call_tool(
        &mut server,
        "suggest_build_tile",
        &json!({
            "match_id": match_id,
            "team": 0,
            "structure": "extractor_t1",
            "builder": builder0,
            "tile_x": node_col,
            "tile_y": node_row,
            "respect_fog": true
        }),
    )?;
    assert_eq!(
        explored_ext["candidate"]["valid"], true,
        "suggest_build_tile(respect_fog: true) leaked hidden enemy extractor in explored fog: {explored_ext}"
    );

    // 3. `issue_commands(respect_fog: true)`:
    //    - Probing hidden enemy UnitId via `attack_target`, `guard`, `sell_structure`, `move`
    //      MUST return `"unknown_unit_id"` (100% indistinguishable from bogus UnitId(9999)!).
    //    - Building on an Unexplored tile returns `"unexplored_territory"`.
    //    - Building on an Explored tile with a hidden enemy factory is accepted (non-probing blueprint!).
    let fake_id = json!({ "index": 9999, "generation": 1 });
    let probe_res = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "respect_fog": true,
            "commands": [
                { "type": "attack_target", "player": 0, "units": [builder0], "target": hidden_enemy_cc },
                { "type": "attack_target", "player": 0, "units": [builder0], "target": fake_id },
                { "type": "sell_structure", "player": 0, "structure": hidden_enemy_cc },
                { "type": "guard", "player": 0, "units": [builder0], "target": hidden_enemy_cc },
                { "type": "build_structure", "player": 0, "builder": builder0, "structure": "land_factory", "tile_x": 58, "tile_y": 6 },
                { "type": "build_structure", "player": 0, "builder": builder0, "structure": "land_factory", "tile_x": 40, "tile_y": 40 }
            ]
        }),
    )?;
    assert_eq!(
        probe_res["accepted_count"], 1,
        "only non-probing explored build should accept: {probe_res}"
    );
    assert_eq!(probe_res["rejected_count"], 5, "{probe_res}");
    let rejected = probe_res["rejected"].as_array().ok_or("rejected")?;
    for (idx, item) in rejected.iter().enumerate().take(4) {
        assert_eq!(
            item["code"], "unknown_unit_id",
            "command {idx} leaked hidden enemy UnitId existence/team: {item}"
        );
    }
    assert_eq!(rejected[4]["code"], "unexplored_territory");
    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies inspect_map enemy spawn redaction and exact RGB (0, 0, 0) unexplored shroud in render_frame"
)]
fn fow_inspect_map_hides_unexplored_enemy_spawns_and_render_frame_shroud_is_exact_black()
-> TestResult {
    let root = workspace_root();
    let mods_dir = root.join("mods").display().to_string();
    let maps_dir = root.join("maps").display().to_string();
    let mut server = McpServer::new();

    // Use real `dual_ridge` map with cliffs, ridges, and resource nodes under pitch-black shroud!
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 5060,
            "map_id": "dual_ridge",
            "map_path": format!("{maps_dir}/dual_ridge.tmx"),
            "mods_dir": mods_dir,
            "fog_mode": "los",
            "spawn_starting_units": true
        }),
    )?;
    let match_id = created["match_id"].as_str().ok_or("match_id")?;

    // 1. `inspect_map(team: 0, respect_fog: true)` MUST expose ONLY Team 0's own spawn (NOT Team 1!).
    let fog_map = call_tool(
        &mut server,
        "inspect_map",
        &json!({
            "match_id": match_id,
            "team": 0,
            "respect_fog": true,
            "include_terrain": false
        }),
    )?;
    let fog_spawns = fog_map["spawns"].as_array().ok_or("spawns")?;
    assert_eq!(
        fog_spawns.len(),
        1,
        "inspect_map(respect_fog: true) leaked unexplored enemy spawns: {fog_spawns:?}"
    );
    assert_eq!(fog_spawns[0]["team"], 0);

    // Omniscient `inspect_map(respect_fog: false)` exposes both spawns.
    let omni_map = call_tool(
        &mut server,
        "inspect_map",
        &json!({
            "match_id": match_id,
            "respect_fog": false,
            "include_terrain": false
        }),
    )?;
    let omni_spawns = omni_map["spawns"].as_array().ok_or("omni spawns")?;
    assert!(omni_spawns.len() >= 2);
    let enemy_x = omni_spawns[1]["x"].as_f64().ok_or("enemy_x")?;
    let enemy_y = omni_spawns[1]["y"].as_f64().ok_or("enemy_y")?;

    // 2. `render_frame` centered directly on Team 1's pitch-black unexplored base (100, 60)
    //    MUST output **EXACT RGB (0, 0, 0)** across EVERY single pixel (zero cliff/terrain leak!).
    let rendered = call_tool(
        &mut server,
        "render_frame",
        &json!({
            "match_id": match_id,
            "team": 0,
            "respect_fog": true,
            "width": 128,
            "height": 128,
            "center_x": enemy_x,
            "center_y": enemy_y,
            "zoom": 6.0,
            "include_image_content": false
        }),
    )?;
    let b64 = rendered["png_base64"].as_str().ok_or("png_base64")?;
    let png_bytes = decode_base64(b64)?;
    let (w, h, rgba) = decode_png_rgba(&png_bytes)?;
    assert_eq!((w, h), (128, 128));

    let mut max_rgb: u8 = 0;
    for px in rgba.as_chunks::<4>().0 {
        max_rgb = max_rgb.max(px[0]).max(px[1]).max(px[2]);
    }
    assert_eq!(
        max_rgb, 0,
        "pure unexplored shroud in render_frame MUST be exact RGB (0, 0, 0), got max channel {max_rgb}"
    );

    // 3. Once Team 0 explores Team 1's spawn tile, `inspect_map(respect_fog: true)` legally exposes it!
    let _ = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "tank", "x": enemy_x, "y": enemy_y, "count": 1 }
            ]
        }),
    )?;
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 8 }),
    )?;
    let explored_map = call_tool(
        &mut server,
        "inspect_map",
        &json!({
            "match_id": match_id,
            "team": 0,
            "respect_fog": true,
            "include_terrain": false
        }),
    )?;
    assert!(
        explored_map["spawns"]
            .as_array()
            .ok_or("spawns")?
            .iter()
            .any(|s| s["team"] == 1),
        "explored enemy spawn should be exposed once explored"
    );
    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies team and perspective_team parity across all 5 fog-aware MCP tools plus JSON schemas and conflict rejection"
)]
fn fow_perspective_team_alias_matches_team_across_all_five_fog_aware_tools() -> TestResult {
    let root = workspace_root();
    let mods_dir = root.join("mods").display().to_string();
    let mut server = McpServer::new();

    // 1. Verify JSON Schemas for all 5 fog-aware MCP tools document both `team` and `perspective_team`.
    let tools_resp = call_rpc(&mut server, "tools/list", &json!({}))?;
    let tools = tools_resp["result"]["tools"]
        .as_array()
        .ok_or("tools array")?;
    for tool_name in [
        "inspect_state",
        "render_frame",
        "suggest_build_tile",
        "inspect_map",
        "step_ticks",
    ] {
        let spec = tools
            .iter()
            .find(|t| t["name"] == tool_name)
            .ok_or_else(|| format!("missing tool schema for '{tool_name}'"))?;
        let props = spec["inputSchema"]["properties"]
            .as_object()
            .ok_or("properties object")?;
        assert!(
            props.contains_key("team") && props.contains_key("perspective_team"),
            "tool '{tool_name}' schema must document both 'team' and 'perspective_team': {props:?}"
        );
    }

    // 2. Create two identical matches so `step_ticks` can also be compared bit-for-bit.
    let created_a = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 5077,
            "mods_dir": mods_dir,
            "fog_mode": "los",
            "team_count": 2,
            "spawn_starting_units": true
        }),
    )?;
    let match_a = created_a["match_id"].as_str().ok_or("match_a")?.to_owned();

    let created_b = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 5077,
            "mods_dir": mods_dir,
            "fog_mode": "los",
            "team_count": 2,
            "spawn_starting_units": true
        }),
    )?;
    let match_b = created_b["match_id"].as_str().ok_or("match_b")?.to_owned();

    // 3. `inspect_state`: `perspective_team: 0` == `team: 0`.
    let state_team = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_a, "team": 0, "respect_fog": true }),
    )?;
    let state_persp = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_a, "perspective_team": 0, "respect_fog": true }),
    )?;
    assert_eq!(
        state_team, state_persp,
        "inspect_state(perspective_team: 0) must match inspect_state(team: 0)"
    );

    // 4. `render_frame`: `perspective_team: 0` == `team: 0` (exact PNG bytes + metadata).
    let frame_team = call_tool(
        &mut server,
        "render_frame",
        &json!({
            "match_id": match_a,
            "team": 0,
            "respect_fog": true,
            "width": 128,
            "height": 128,
            "include_image_content": false
        }),
    )?;
    let frame_persp = call_tool(
        &mut server,
        "render_frame",
        &json!({
            "match_id": match_a,
            "perspective_team": 0,
            "respect_fog": true,
            "width": 128,
            "height": 128,
            "include_image_content": false
        }),
    )?;
    assert_eq!(
        frame_team, frame_persp,
        "render_frame(perspective_team: 0) must match render_frame(team: 0)"
    );

    // 5. `suggest_build_tile`: `perspective_team: 0` == `team: 0` AND `perspective_team: 1` == `team: 1`
    //    (proving `perspective_team` is actually honored rather than defaulting to team 0!).
    let sug0_team = call_tool(
        &mut server,
        "suggest_build_tile",
        &json!({
            "match_id": match_a,
            "team": 0,
            "structure": "extractor_t1",
            "respect_fog": true,
            "max_suggestions": 4
        }),
    )?;
    let sug0_persp = call_tool(
        &mut server,
        "suggest_build_tile",
        &json!({
            "match_id": match_a,
            "perspective_team": 0,
            "structure": "extractor_t1",
            "respect_fog": true,
            "max_suggestions": 4
        }),
    )?;
    assert_eq!(
        sug0_team, sug0_persp,
        "suggest_build_tile(perspective_team: 0) must match suggest_build_tile(team: 0)"
    );

    let sug1_team = call_tool(
        &mut server,
        "suggest_build_tile",
        &json!({
            "match_id": match_a,
            "team": 1,
            "structure": "extractor_t1",
            "respect_fog": true,
            "max_suggestions": 4
        }),
    )?;
    let sug1_persp = call_tool(
        &mut server,
        "suggest_build_tile",
        &json!({
            "match_id": match_a,
            "perspective_team": 1,
            "structure": "extractor_t1",
            "respect_fog": true,
            "max_suggestions": 4
        }),
    )?;
    assert_eq!(sug1_persp["team"], 1);
    assert_eq!(
        sug1_team, sug1_persp,
        "suggest_build_tile(perspective_team: 1) must match suggest_build_tile(team: 1)"
    );
    assert_ne!(
        sug0_persp["anchor_tile"], sug1_persp["anchor_tile"],
        "team 0 and team 1 anchors should differ to confirm perspective_team was honored"
    );

    // 6. `inspect_map`: `perspective_team: 0` == `team: 0`.
    let map_team = call_tool(
        &mut server,
        "inspect_map",
        &json!({ "match_id": match_a, "team": 0, "respect_fog": true }),
    )?;
    let map_persp = call_tool(
        &mut server,
        "inspect_map",
        &json!({ "match_id": match_a, "perspective_team": 0, "respect_fog": true }),
    )?;
    assert_eq!(
        map_team, map_persp,
        "inspect_map(perspective_team: 0) must match inspect_map(team: 0)"
    );

    // 7. `step_ticks`: `perspective_team: 0` == `team: 0` on identical seeded matches.
    let step_team = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_a, "ticks": 5, "team": 0, "respect_fog": true }),
    )?;
    let step_persp = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_b, "ticks": 5, "perspective_team": 0, "respect_fog": true }),
    )?;
    assert_eq!(step_team["events"], step_persp["events"]);
    assert_eq!(
        step_team["unit_counts_per_team"],
        step_persp["unit_counts_per_team"]
    );
    assert_eq!(
        step_team["structure_counts_per_team"],
        step_persp["structure_counts_per_team"]
    );
    assert_eq!(step_team["team_credits"], step_persp["team_credits"]);
    assert_eq!(
        step_team["overall_checksum_hex"],
        step_persp["overall_checksum_hex"]
    );

    // 8. Contradictory `team` + `perspective_team` returns JSON-RPC -32602 error.
    let conflict = call_rpc(
        &mut server,
        "tools/call",
        &json!({
            "name": "inspect_state",
            "arguments": {
                "match_id": match_a,
                "team": 0,
                "perspective_team": 1,
                "respect_fog": true
            }
        }),
    )?;
    assert_eq!(conflict["error"]["code"], -32602);
    Ok(())
}

/// `P3AH-001`: `use_ability` for `SpawnPods` (`launch_scout_bot`) and `Transform`
/// (`flying_mech_transform`) MUST NOT leak hidden fogged or stealth enemy structures under
/// `respect_fog: true`, and `SpawnPods` MUST reject `FogState::Unexplored` tiles.
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers both SpawnPods fog-oracle parity and airborne Transform stealth-oracle parity"
)]
fn p3ah001_use_ability_spawn_pods_and_transform_no_fow_oracle() -> TestResult {
    use rw_types::{Fixed, PlayerId, TeamId, TilePos, Vec2Fx};

    let ws = workspace_root();
    let mods_dir = ws.join("mods");
    let reg = Arc::new(ModLoader::new().load_directory(&mods_dir)?.registry);
    let uid = |code: &str| {
        reg.units
            .iter()
            .find(|u| u.code_name == code || u.code_name.ends_with(&format!(":{code}")))
            .expect(code)
            .id
    };

    // Part A: `SpawnPods` (`launch_scout_bot` on Nautilus) under `FogMode::Los`.
    let map = MapData::flat_industrial(64, 64);
    let mut cfg = MatchConfig::default_skirmish(3001, "p3ah001_pods");
    cfg.set_fog_mode(FogMode::Los);
    cfg.starting_credits = 50_000;
    let mut world = SimWorld::with_world(map.clone(), Arc::clone(&reg), 3001, 2, cfg);
    let _cc0 = world
        .spawn_unit(
            TeamId(0),
            uid("command_center"),
            map.tile_to_world_center(TilePos::new(8, 32)),
        )
        .ok_or("spawn cc0")?;
    let _cc1 = world
        .spawn_unit(
            TeamId(1),
            uid("command_center"),
            map.tile_to_world_center(TilePos::new(56, 32)),
        )
        .ok_or("spawn cc1")?;
    let nautilus = world
        .spawn_unit(
            TeamId(0),
            uid("nautilus"),
            map.tile_to_world_center(TilePos::new(20, 32)),
        )
        .ok_or("spawn nautilus")?;
    // Place an enemy factory 24.33 tiles away (inside 25-tile `launch_scout_bot` range,
    // outside Nautilus's 24-tile direct sight range).
    let occupied_tile = TilePos::new(44, 36);
    let empty_tile = TilePos::new(44, 28);
    let unexplored_tile = TilePos::new(24, 8);
    // Explore `occupied_tile` and `empty_tile` for Team 0 with a temporary scout, then pull
    // the scout back and advance past the fog sweep window (`120` ticks) BEFORE placing the
    // hidden enemy factory so both tiles are Explored (not Visible) and `unexplored_tile` stays
    // strictly Unexplored!
    let temp_scout = world
        .spawn_unit(
            TeamId(0),
            uid("tank"),
            map.tile_to_world_center(TilePos::new(44, 32)),
        )
        .ok_or("spawn temp_scout")?;
    world.step_ticks(10);
    if let Some(sc) = world.unit_mut(temp_scout) {
        sc.pos = map.tile_to_world_center(TilePos::new(8, 32));
    }
    world.step_ticks(120);
    let enemy_fac = world
        .spawn_unit(
            TeamId(1),
            uid("land_factory_t1"),
            map.tile_to_world_center(occupied_tile),
        )
        .ok_or("spawn enemy_fac")?;
    world.step_ticks(5);
    assert_eq!(
        world.fog().tile_state(TeamId(0), occupied_tile),
        rw_sim::fog::FogState::Explored
    );
    assert_eq!(
        world.fog().tile_state(TeamId(0), empty_tile),
        rw_sim::fog::FogState::Explored
    );
    assert_eq!(
        world.fog().tile_state(TeamId(0), unexplored_tile),
        rw_sim::fog::FogState::Unexplored
    );
    assert_ne!(
        world.unit_visibility(TeamId(0), enemy_fac),
        rw_sim::fog::UnitVisibility::Visible
    );

    let pods_ab = reg
        .abilities
        .iter()
        .find(|a| a.code_name.ends_with("launch_scout_bot"))
        .ok_or("launch_scout_bot")?
        .id;
    let mk_pods_cmd = |pt: Vec2Fx, seq: u32| {
        rw_headless::HeadlessCommand::Replay(rw_net::replay::ReplayCommand::Stamped(
            rw_types::StampedCommand {
                tick: world.tick(),
                player: PlayerId(0),
                sequence: seq,
                command: rw_types::PlayerCommand::UseAbility {
                    units: vec![nautilus],
                    ability: pods_ab,
                    target_point: Some(pt),
                    target_unit: None,
                },
            },
        ))
    };

    // 1. Unexplored tile MUST be rejected under `respect_fog: true`.
    let mut c_unexp = std::collections::BTreeMap::new();
    let res_unexp = rw_headless::mcp_commands::validate_command_pre_execution(
        &world,
        world.tick(),
        &mk_pods_cmd(map.tile_to_world_center(unexplored_tile), 1),
        false,
        &mut c_unexp,
        true,
    );
    assert!(
        res_unexp.is_err(),
        "P3AH-001: SpawnPods onto Unexplored tile must be rejected under respect_fog=true"
    );

    // 2. Fogged occupied tile vs fogged empty tile MUST receive identical admission responses!
    let mut c_occ = std::collections::BTreeMap::new();
    let res_occ = rw_headless::mcp_commands::validate_command_pre_execution(
        &world,
        world.tick(),
        &mk_pods_cmd(map.tile_to_world_center(occupied_tile), 2),
        false,
        &mut c_occ,
        true,
    );
    let mut c_emp = std::collections::BTreeMap::new();
    let res_emp = rw_headless::mcp_commands::validate_command_pre_execution(
        &world,
        world.tick(),
        &mk_pods_cmd(map.tile_to_world_center(empty_tile), 3),
        false,
        &mut c_emp,
        true,
    );
    assert!(
        res_occ.is_ok(),
        "P3AH-001: fogged enemy structure must not reject SpawnPods admission: {res_occ:?}"
    );
    assert_eq!(
        res_occ.is_ok(),
        res_emp.is_ok(),
        "P3AH-001: occupied vs empty fogged tile must produce identical SpawnPods admission"
    );

    // Part B: Airborne `Transform` (`flying_mech_transform`) over an undetected stealth structure
    // vs empty land MUST produce identical admission under `respect_fog: true`.
    let mut cfg_t = MatchConfig::default_skirmish(3002, "p3ah001_transform");
    cfg_t.set_fog_mode(FogMode::None);
    cfg_t.starting_credits = 50_000;
    let mut w_t = SimWorld::with_world(map.clone(), Arc::clone(&reg), 3002, 2, cfg_t);
    let _ = w_t.spawn_unit(
        TeamId(0),
        uid("command_center"),
        map.tile_to_world_center(TilePos::new(8, 32)),
    );
    let _ = w_t.spawn_unit(
        TeamId(1),
        uid("command_center"),
        map.tile_to_world_center(TilePos::new(56, 32)),
    );
    let mech_over_stealth = w_t
        .spawn_unit(
            TeamId(0),
            uid("flying_mech"),
            map.tile_to_world_center(TilePos::new(24, 24)),
        )
        .ok_or("spawn mech_over_stealth")?;
    let mech_over_empty = w_t
        .spawn_unit(
            TeamId(0),
            uid("flying_mech"),
            map.tile_to_world_center(TilePos::new(24, 34)),
        )
        .ok_or("spawn mech_over_empty")?;
    let stealth_bldg = w_t
        .spawn_unit(
            TeamId(1),
            uid("turret_t1"),
            map.tile_to_world_center(TilePos::new(24, 24)),
        )
        .ok_or("spawn stealth_bldg")?;
    if let Some(st) = w_t.unit_mut(stealth_bldg) {
        st.is_stealth = true;
    }
    for mid_u in [mech_over_stealth, mech_over_empty] {
        if let Some(m) = w_t.unit_mut(mid_u) {
            m.move_domain = rw_types::MoveDomain::Air;
            m.altitude = Fixed::from_int(30);
        }
    }
    let _ = w_t.step(&[]);
    assert_ne!(
        w_t.unit_visibility(TeamId(0), stealth_bldg),
        rw_sim::fog::UnitVisibility::Visible
    );

    let transform_ab = reg
        .abilities
        .iter()
        .find(|a| a.code_name.ends_with("flying_mech_transform"))
        .ok_or("flying_mech_transform")?
        .id;
    let mut credits_a = std::collections::BTreeMap::new();
    let mut credits_b = std::collections::BTreeMap::new();
    let cmd_stealth = rw_headless::HeadlessCommand::Replay(rw_net::replay::ReplayCommand::Stamped(
        rw_types::StampedCommand {
            tick: w_t.tick(),
            player: PlayerId(0),
            sequence: 1,
            command: rw_types::PlayerCommand::UseAbility {
                units: vec![mech_over_stealth],
                ability: transform_ab,
                target_point: None,
                target_unit: None,
            },
        },
    ));
    let cmd_empty = rw_headless::HeadlessCommand::Replay(rw_net::replay::ReplayCommand::Stamped(
        rw_types::StampedCommand {
            tick: w_t.tick(),
            player: PlayerId(0),
            sequence: 2,
            command: rw_types::PlayerCommand::UseAbility {
                units: vec![mech_over_empty],
                ability: transform_ab,
                target_point: None,
                target_unit: None,
            },
        },
    ));
    let res_stealth = rw_headless::mcp_commands::validate_command_pre_execution(
        &w_t,
        w_t.tick(),
        &cmd_stealth,
        false,
        &mut credits_a,
        true,
    );
    let res_empty = rw_headless::mcp_commands::validate_command_pre_execution(
        &w_t,
        w_t.tick(),
        &cmd_empty,
        false,
        &mut credits_b,
        true,
    );
    assert_eq!(
        res_stealth.is_ok(),
        res_empty.is_ok(),
        "P3AH-001: Transform over undetected stealth structure must match empty land under respect_fog: stealth={res_stealth:?}, empty={res_empty:?}"
    );
    assert!(res_stealth.is_ok());

    Ok(())
}
