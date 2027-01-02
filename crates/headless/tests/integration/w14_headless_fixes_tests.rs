//! Stage 2C Wave-14 security, Fog-of-War, mod-isolation, replay-verification,
//! and MCP protocol regression tests for `rw-headless`.

use std::error::Error;
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use rw_headless::mod_cli::safe_mod_check_staging_name;
use rw_headless::{
    MAX_MCP_LINE_BYTES, MAX_MCP_STEP_TICKS, MAX_SANDBOX_SPAWN_COUNT, McpServer, RenderFrameRequest,
    SHORTHAND_COMMAND_TYPES, render_world_frame_png, run_mod_check,
};
use rw_net::replay::ReplayFile;
use rw_sim::SimWorld;
use rw_types::{MatchConfig, TeamId};
use serde_json::{Value, json};

type TestResult<T = ()> = Result<T, Box<dyn Error>>;

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(tag: &str) -> TestResult<Self> {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "rw_w14_headless_{tag}_{}_{nanos}_{seq}",
            std::process::id()
        ));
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

fn copy_dir_recursive(src: &Path, dst: &Path) -> TestResult {
    fs::create_dir_all(dst)?;
    for entry_res in fs::read_dir(src)? {
        let entry = entry_res?;
        let src_path = entry.path();
        let dst_path = dst.join(entry.file_name());
        let meta = fs::symlink_metadata(&src_path)?;
        if meta.is_dir() {
            copy_dir_recursive(&src_path, &dst_path)?;
        } else if meta.is_file() {
            fs::copy(&src_path, &dst_path)?;
        }
    }
    Ok(())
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

fn call_tool_err_code(server: &mut McpServer, name: &str, arguments: &Value) -> TestResult<i64> {
    let resp = call_rpc(
        server,
        "tools/call",
        &json!({ "name": name, "arguments": arguments }),
    )?;
    let code = resp["error"]["code"]
        .as_i64()
        .ok_or_else(|| format!("expected RPC error from '{name}', got: {resp}"))?;
    Ok(code)
}

#[test]
fn w14_step_ticks_and_sandbox_spawn_unit_caps_enforced() -> TestResult {
    let mut server = McpServer::new();
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({ "seed": 1401, "test_flat_map": true, "map_id": "cap_arena", "spawn_starting_units": false }),
    )?;
    let match_id = created["match_id"].as_str().ok_or("match_id")?.to_owned();

    // 1. step_ticks bounds: 0 and > MAX_MCP_STEP_TICKS rejected immediately with -32602.
    assert_eq!(
        call_tool_err_code(
            &mut server,
            "step_ticks",
            &json!({ "match_id": match_id, "ticks": 0 })
        )?,
        -32602
    );
    assert_eq!(
        call_tool_err_code(
            &mut server,
            "step_ticks",
            &json!({ "match_id": match_id, "ticks": MAX_MCP_STEP_TICKS + 1 })
        )?,
        -32602
    );
    assert_eq!(
        call_tool_err_code(
            &mut server,
            "step_ticks",
            &json!({ "match_id": match_id, "ticks": 1_000_000_000_u64 })
        )?,
        -32602
    );

    // 2. sandbox_spawn_unit shorthand count > MAX_SANDBOX_SPAWN_COUNT (256) rejected with -32602.
    assert_eq!(
        call_tool_err_code(
            &mut server,
            "issue_commands",
            &json!({
                "match_id": match_id,
                "commands": [
                    { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "tank", "x": 12.0, "y": 12.0, "count": MAX_SANDBOX_SPAWN_COUNT + 1 }
                ]
            })
        )?,
        -32602
    );
    assert_eq!(
        call_tool_err_code(
            &mut server,
            "issue_commands",
            &json!({
                "match_id": match_id,
                "commands": [
                    { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "tank", "x": 12.0, "y": 12.0, "count": 2500 }
                ]
            })
        )?,
        -32602
    );
    // Raw ReplayCommand::SandboxSpawnUnit JSON must also enforce the exact same cap!
    assert_eq!(
        call_tool_err_code(
            &mut server,
            "issue_commands",
            &json!({
                "match_id": match_id,
                "commands": [
                    {
                        "SandboxSpawnUnit": {
                            "team": 0,
                            "unit_type": 2,
                            "pos": { "x": 786_432, "y": 786_432 },
                            "count": MAX_SANDBOX_SPAWN_COUNT + 1
                        }
                    }
                ]
            })
        )?,
        -32602
    );

    // Exact boundary count == MAX_SANDBOX_SPAWN_COUNT (256) is accepted.
    let ok_boundary = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "tank", "x": 12.0, "y": 12.0, "count": MAX_SANDBOX_SPAWN_COUNT }
            ]
        }),
    )?;
    assert_eq!(ok_boundary["accepted_count"], 1, "{ok_boundary}");
    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies all 4 W14 Fog-of-War leaks in a unified scenario"
)]
fn w14_all_four_fow_information_leaks_are_closed() -> TestResult {
    let root = workspace_root();
    let mods_dir = root.join("mods").display().to_string();
    let mut server = McpServer::new();

    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 1402,
            "mods_dir": mods_dir,
            "fog_mode": "los",
            "nukes_enabled": true,
            "spawn_starting_units": true
        }),
    )?;
    let match_id = created["match_id"].as_str().ok_or("match_id")?.to_owned();

    // Obtain omniscient handles for Team 0 builder and fogged Team 1 HQ.
    let omni = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id, "respect_fog": false }),
    )?;
    let units = omni["units"].as_array().ok_or("units")?;
    let t0_builder = units
        .iter()
        .find(|u| {
            u["team"] == 0
                && u["code_name"]
                    .as_str()
                    .is_some_and(|c| c.contains("builder"))
        })
        .map(|u| u["id"].clone())
        .ok_or("t0_builder")?;
    let t1_cc_obj = units
        .iter()
        .find(|u| {
            u["team"] == 1
                && u["code_name"]
                    .as_str()
                    .is_some_and(|c| c.contains("command_center"))
        })
        .ok_or("t1_cc")?;
    let t1_cc = t1_cc_obj["id"].clone();
    let t1_builder = units
        .iter()
        .find(|u| {
            u["team"] == 1
                && u["code_name"]
                    .as_str()
                    .is_some_and(|c| c.contains("builder"))
        })
        .map(|u| u["id"].clone())
        .ok_or("t1_builder")?;
    #[expect(clippy::cast_possible_truncation, reason = "tile coords fit in i64")]
    let t1_tile_x = t1_cc_obj["x"].as_f64().ok_or("x")?.floor() as i64;
    #[expect(clippy::cast_possible_truncation, reason = "tile coords fit in i64")]
    let t1_tile_y = t1_cc_obj["y"].as_f64().ok_or("y")?.floor() as i64;

    // --- Leak (a): suggest_build_tile `builder` param MUST NOT leak fogged enemy coordinates ---
    let baseline_sug = call_tool(
        &mut server,
        "suggest_build_tile",
        &json!({
            "match_id": match_id,
            "team": 0,
            "structure": "land_factory",
            "respect_fog": true
        }),
    )?;
    let probe_sug = call_tool(
        &mut server,
        "suggest_build_tile",
        &json!({
            "match_id": match_id,
            "team": 0,
            "structure": "land_factory",
            "builder": t1_cc,
            "respect_fog": true
        }),
    )?;
    assert_eq!(
        probe_sug["anchor_tile"], baseline_sug["anchor_tile"],
        "passing fogged enemy handle as builder MUST NOT shift anchor_tile to enemy coords"
    );
    assert_ne!(
        probe_sug["anchor_tile"],
        json!({ "tile_x": t1_tile_x, "tile_y": t1_tile_y }),
        "anchor_tile leaked fogged enemy HQ tile!"
    );

    // --- Leak (b): issue_commands `reclaim` `target` MUST NOT distinguish fogged enemy from nonexistent handle ---
    let fake_id = json!({ "index": 999_999, "generation": 99 });
    let fog_reclaim = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "respect_fog": true,
            "commands": [
                { "type": "reclaim", "player": 0, "builders": [t0_builder], "target": t1_cc }
            ]
        }),
    )?;
    let fake_reclaim = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "respect_fog": true,
            "commands": [
                { "type": "reclaim", "player": 0, "builders": [t0_builder], "target": fake_id }
            ]
        }),
    )?;
    assert_eq!(fog_reclaim["accepted_count"], 0, "{fog_reclaim}");
    assert_eq!(fake_reclaim["accepted_count"], 0, "{fake_reclaim}");
    assert_eq!(fog_reclaim["rejected"][0]["code"], "unknown_unit_id");
    assert_eq!(fake_reclaim["rejected"][0]["code"], "unknown_unit_id");
    assert!(
        fog_reclaim["rejected"][0]["reason"]
            .as_str()
            .is_some_and(|m| m.contains("does not exist") && !m.contains("fog")),
        "fogged reclaim target must look identical to nonexistent handle: {fog_reclaim}"
    );
    assert!(
        fake_reclaim["rejected"][0]["reason"]
            .as_str()
            .is_some_and(|m| m.contains("does not exist")),
        "nonexistent reclaim target must return matching unknown_unit_id reason: {fake_reclaim}"
    );

    // --- Leak (d): step_ticks & inspect_state executed_commands & checksums under respect_fog ---
    let state_t0_before = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id, "team": 0, "respect_fog": true }),
    )?;
    let t0_cmds_before = state_t0_before["executed_commands"]
        .as_u64()
        .ok_or("t0 executed_commands")?;
    assert!(
        state_t0_before["checksums"].is_null(),
        "inspect_state(respect_fog: true) must redact global checksums: {state_t0_before}"
    );
    assert!(
        state_t0_before["mod_profiler_stats"].is_null(),
        "inspect_state(respect_fog: true) must redact global mod_profiler_stats"
    );

    // Issue 3 fogged Team 1 commands -> MUST NOT change Team 0's fog-scoped executed_commands!
    let enemy_issue = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "move", "player": 1, "units": [t1_builder], "x": 52.0, "y": 52.0 },
                { "type": "stop", "player": 1, "units": [t1_builder] },
                { "type": "set_stance", "player": 1, "units": [t1_builder], "stance": "Defensive" }
            ]
        }),
    )?;
    assert_eq!(enemy_issue["accepted_count"], 3);

    let step_fog = call_tool(
        &mut server,
        "step_ticks",
        &json!({
            "match_id": match_id,
            "ticks": 3,
            "perspective_team": 0,
            "respect_fog": true
        }),
    )?;
    assert_eq!(
        step_fog["executed_commands"].as_u64(),
        Some(t0_cmds_before),
        "fogged enemy commands MUST NOT increment Team 0's executed_commands"
    );
    assert!(
        step_fog["checksums"].is_null(),
        "step_ticks(respect_fog: true) must redact global checksums"
    );
    assert!(
        step_fog["overall_checksum_hex"].is_null(),
        "step_ticks(respect_fog: true) must redact overall_checksum_hex"
    );

    let state_t0_after = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id, "team": 0, "respect_fog": true }),
    )?;
    assert_eq!(
        state_t0_after["executed_commands"].as_u64(),
        Some(t0_cmds_before),
        "inspect_state(respect_fog: true) must not reflect fogged enemy commands"
    );

    // Observer mode (respect_fog: false) still exposes full global executed_commands & checksums!
    let omni_after = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id, "respect_fog": false }),
    )?;
    assert!(
        omni_after["executed_commands"].as_u64().unwrap_or(0) >= t0_cmds_before + 3,
        "observer mode must keep global executed_commands"
    );
    assert!(
        omni_after["checksums"]["overall"].is_string(),
        "observer mode must keep global checksums"
    );

    // --- Leak (c): step_ticks `nukes_launched.team` redacted when origin_visible == false ---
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
    let omni_silo = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id, "respect_fog": false }),
    )?;
    let silo_id = omni_silo["units"]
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
                { "type": "sandbox_stockpile_ordnance", "unit": silo_id, "count": 1 }
            ]
        }),
    )?;
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 2 }),
    )?;
    let launch_cmd = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "launch_nuke", "player": 1, "silo": silo_id, "x": 10.0, "y": 10.0 }
            ]
        }),
    )?;
    assert_eq!(launch_cmd["accepted_count"], 1, "{launch_cmd}");

    let step_nuke = call_tool(
        &mut server,
        "step_ticks",
        &json!({
            "match_id": match_id,
            "ticks": 215,
            "perspective_team": 0,
            "respect_fog": true
        }),
    )?;
    let launches = step_nuke["events"]["nukes_launched"]
        .as_array()
        .ok_or("nukes_launched")?;
    assert_eq!(launches.len(), 1, "expected 1 nuke launch event");
    assert_eq!(launches[0]["launch_origin_visible"], false);
    assert!(
        launches[0]["team"].is_null(),
        "fogged nuke launch MUST redact 'team' to null: {}",
        launches[0]
    );
    assert!(launches[0]["origin_x"].is_null() && launches[0]["origin_y"].is_null());

    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies map_id traversal rejection and read/write path confinement across all MCP tools"
)]
fn w14_map_id_traversal_and_file_path_confinement_rejected() -> TestResult {
    let mut server = McpServer::new();

    // 1. Path-traversal & malformed `map_id` values rejected with -32602.
    for bad_map_id in [
        "../../../../../tmp/evil_map",
        "../maps/dual_ridge",
        "foo/bar",
        "foo\\bar",
        ".hidden_map",
        "mod_a:mod_b:map_c",
        "bad\0id",
    ] {
        assert_eq!(
            call_tool_err_code(
                &mut server,
                "create_match",
                &json!({ "seed": 1403, "map_id": bad_map_id })
            )?,
            -32602,
            "create_match must reject malicious map_id '{bad_map_id}'"
        );
    }

    // 2. Outside-root & `..` paths rejected on export_replay_path & map_path.
    assert_eq!(
        call_tool_err_code(
            &mut server,
            "create_match",
            &json!({ "seed": 1404, "export_replay_path": "/etc/rw_evil_export.rwr" })
        )?,
        -32602
    );
    assert_eq!(
        call_tool_err_code(
            &mut server,
            "create_match",
            &json!({ "seed": 1404, "export_replay_path": "../../outside.rwr" })
        )?,
        -32602
    );
    assert_eq!(
        call_tool_err_code(
            &mut server,
            "create_match",
            &json!({ "seed": 1404, "map_path": "/etc/passwd" })
        )?,
        -32602
    );
    assert_eq!(
        call_tool_err_code(
            &mut server,
            "create_match",
            &json!({ "seed": 1404, "map_path": "../../outside.tmx" })
        )?,
        -32602
    );

    let created = call_tool(
        &mut server,
        "create_match",
        &json!({ "seed": 1405, "test_flat_map": true, "map_id": "confine_arena" }),
    )?;
    let match_id = created["match_id"].as_str().ok_or("match_id")?.to_owned();

    // 3. save_match, load_match, verify_replay, render_frame reject outside-root & `..` paths.
    for (tool, args) in [
        (
            "save_match",
            json!({ "match_id": match_id, "path": "/etc/rw_evil_save.rws" }),
        ),
        (
            "save_match",
            json!({ "match_id": match_id, "path": "../../outside.rws" }),
        ),
        ("load_match", json!({ "path": "/etc/passwd" })),
        ("load_match", json!({ "path": "../../outside.rws" })),
        ("verify_replay", json!({ "path": "/etc/passwd" })),
        ("verify_replay", json!({ "path": "../../outside.rwr" })),
        (
            "render_frame",
            json!({ "match_id": match_id, "output_path": "/etc/rw_evil_frame.png", "width": 64, "height": 64 }),
        ),
        (
            "render_frame",
            json!({ "match_id": match_id, "output_path": "../../outside.png", "width": 64, "height": 64 }),
        ),
    ] {
        assert_eq!(
            call_tool_err_code(&mut server, tool, &args)?,
            -32602,
            "tool '{tool}' must reject outside-root/traversal args: {args}"
        );
    }

    // Direct library call `render_world_frame_png` also enforces confinement.
    let world = SimWorld::new(MatchConfig::default_skirmish(1405, "direct_confine"))?;
    let direct_err = render_world_frame_png(
        &world,
        RenderFrameRequest {
            viewer_team: TeamId(0),
            viewer_player: None,
            respect_fog: false,
            width: 64,
            height: 64,
            center: None,
            zoom: None,
        },
        Some(Path::new("/etc/rw_direct_evil.png")),
    );
    assert!(
        direct_err.is_err(),
        "render_world_frame_png must reject outside-root write paths"
    );

    // 4. Tampered `.rwr` header with traversal `map_id` rejected by `verify_replay`.
    let tmp = TempDirGuard::new("traversal_rwr")?;
    let rwr_path = tmp.path().join("trav.rwr");
    let created_rwr = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 1406,
            "test_flat_map": true, "map_id": "flat_ok",
            "export_replay_path": rwr_path.display().to_string()
        }),
    )?;
    let _ = created_rwr;
    let mut replay = ReplayFile::load_from_path(&rwr_path)?;
    replay.header.config.map_id = String::from("../../etc/evil_map");
    replay.save_to_path(&rwr_path)?;
    assert_eq!(
        call_tool_err_code(
            &mut server,
            "verify_replay",
            &json!({ "path": rwr_path.display().to_string() })
        )?,
        -32602
    );

    // 5. Symlink escapes inside temp_dir() rejected cleanly on Unix.
    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;

        let link_read = tmp.path().join("link_to_passwd");
        symlink("/etc/passwd", &link_read)?;
        assert_eq!(
            call_tool_err_code(
                &mut server,
                "load_match",
                &json!({ "path": link_read.display().to_string() })
            )?,
            -32602
        );

        let link_dir = tmp.path().join("link_to_etc");
        symlink("/etc", &link_dir)?;
        assert_eq!(
            call_tool_err_code(
                &mut server,
                "save_match",
                &json!({
                    "match_id": match_id,
                    "path": link_dir.join("rw_symlink_escape.rws").display().to_string()
                })
            )?,
            -32602
        );

        let dangling = tmp.path().join("dangling_to_etc");
        symlink("/etc/rw_nonexistent_dangling_target", &dangling)?;
        assert_eq!(
            call_tool_err_code(
                &mut server,
                "save_match",
                &json!({
                    "match_id": match_id,
                    "path": dangling.display().to_string()
                })
            )?,
            -32602
        );
    }

    Ok(())
}

#[test]
fn w14_broken_community_mod_isolated_in_validate_assets_and_create_match() -> TestResult {
    let root = workspace_root();
    let tmp = TempDirGuard::new("mod_isolation")?;
    let mods_dir = tmp.path().join("mods");
    copy_dir_recursive(&root.join("mods/core"), &mods_dir.join("core"))?;
    copy_dir_recursive(
        &root.join("examples/mods/neon_vanguard"),
        &mods_dir.join("neon_vanguard"),
    )?;

    // Add a broken community mod with invalid TOML alongside healthy core + neon_vanguard.
    let broken_dir = mods_dir.join("broken_community");
    fs::create_dir_all(&broken_dir)?;
    fs::write(
        broken_dir.join("mod.toml"),
        "id = \"broken_community\"\nname = [INVALID TOML\n",
    )?;

    let mods_dir_str = mods_dir.display().to_string();
    let mut server = McpServer::new();

    // 1. validate_assets isolates the broken community mod instead of aborting with mods=[], unit_count=0!
    let val = call_tool(
        &mut server,
        "validate_assets",
        &json!({
            "check_mods": true,
            "check_maps": false,
            "mods_dir": mods_dir_str
        }),
    )?;
    assert_eq!(
        val["mods"]["mod_count"], 2,
        "healthy core + neon_vanguard must load: {val}"
    );
    assert_eq!(
        val["mods"]["unit_count"], 122,
        "121 core + 1 neon_vanguard unit must load: {val}"
    );
    let diags = val["mods"]["mod_diagnostics"]
        .as_array()
        .ok_or("mod_diagnostics")?;
    assert!(
        diags
            .iter()
            .any(|d| d["mod_id"] == "broken_community" && d["skipped"] == true),
        "broken community mod must surface in validate_assets mod_diagnostics: {diags:?}"
    );

    // 2. create_match succeeds with healthy core + neon_vanguard and surfaces isolated mod_diagnostics!
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 1407,
            "mods_dir": mods_dir_str,
            "map_id": "neon_vanguard:vanguard_proving_ground"
        }),
    )?;
    assert_eq!(created["mod_count"], 2, "{created}");
    let create_diags = created["mod_diagnostics"]
        .as_array()
        .ok_or("create_match mod_diagnostics")?;
    assert!(
        create_diags
            .iter()
            .any(|d| d["mod_id"] == "broken_community" && d["skipped"] == true),
        "broken community mod must surface in create_match mod_diagnostics: {create_diags:?}"
    );

    Ok(())
}

#[test]
fn w14_mod_map_replay_verifies_cleanly_in_standard_skirmish() -> TestResult {
    let root = workspace_root();
    let tmp = TempDirGuard::new("mod_map_skirmish")?;
    let mods_dir = tmp.path().join("mods");
    copy_dir_recursive(&root.join("mods/core"), &mods_dir.join("core"))?;
    copy_dir_recursive(
        &root.join("examples/mods/neon_vanguard"),
        &mods_dir.join("neon_vanguard"),
    )?;
    let mods_dir_str = mods_dir.display().to_string();
    let replay_path = tmp.path().join("vanguard_skirmish.rwr");

    let mut server = McpServer::new();
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 1408,
            "game_mode": "standard_skirmish",
            "map_id": "neon_vanguard:vanguard_proving_ground",
            "mods_dir": mods_dir_str,
            "export_replay_path": replay_path.display().to_string()
        }),
    )?;
    let match_id = created["match_id"].as_str().ok_or("match_id")?.to_owned();
    assert_eq!(created["game_mode"], "standard_skirmish");

    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 90 }),
    )?;
    assert!(replay_path.is_file());

    // 1. Verify headless-exported .rwr on disk in `standard_skirmish` mode!
    let verified_headless = call_tool(
        &mut server,
        "verify_replay",
        &json!({
            "path": replay_path.display().to_string(),
            "mods_dir": mods_dir_str
        }),
    )?;
    assert_eq!(
        verified_headless["passed"], true,
        "mod-map standard_skirmish replay must verify: {verified_headless}"
    );
    assert!(verified_headless["desync"].is_null());

    // 2. Also verify a client-style namespaced `map_id = "neon_vanguard:vanguard_proving_ground"` `.rwr`!
    let client_replay_path = tmp.path().join("vanguard_client_namespaced.rwr");
    let mut replay = ReplayFile::load_from_path(&replay_path)?;
    replay.header.config.map_id = String::from("neon_vanguard:vanguard_proving_ground");
    replay.save_to_path(&client_replay_path)?;
    let verified_namespaced = call_tool(
        &mut server,
        "verify_replay",
        &json!({
            "path": client_replay_path.display().to_string(),
            "mods_dir": mods_dir_str
        }),
    )?;
    assert_eq!(
        verified_namespaced["passed"], true,
        "namespaced mod-map standard_skirmish replay must verify: {verified_namespaced}"
    );
    assert!(verified_namespaced["desync"].is_null());

    Ok(())
}

#[test]
fn w14_mod_check_staging_never_escapes_temp_dir() -> TestResult {
    // 1. Direct unit check of staging name sanitizer against malicious IDs.
    for malicious in [
        "x/../w14_audit/stage_escaped",
        "../../etc/passwd",
        "..\\..\\windows\\system32",
        "bad\0id/../../escape",
        "///...",
    ] {
        let staged = safe_mod_check_staging_name(malicious, 1234, 5678, 9);
        assert!(staged.starts_with("rw_mod_check_"));
        assert!(!staged.contains('/'), "staged name contained '/': {staged}");
        assert!(
            !staged.contains('\\'),
            "staged name contained '\\': {staged}"
        );
        assert!(
            !staged.contains(".."),
            "staged name contained '..': {staged}"
        );
        assert!(
            !staged.contains('\0'),
            "staged name contained NUL: {staged}"
        );
    }

    // 2. End-to-end `run_mod_check` on a mod with a path-traversal manifest id must fail cleanly
    //    and MUST NOT create or delete any path outside `rw_mod_check_*`.
    let tmp = TempDirGuard::new("mod_check_escape")?;
    let sentinel_dir = tmp.path().join("sentinel_must_survive");
    fs::create_dir_all(&sentinel_dir)?;
    let sentinel_file = sentinel_dir.join("intact.txt");
    fs::write(&sentinel_file, "ok")?;

    let bad_mod_dir = tmp.path().join("bad_mod");
    fs::create_dir_all(&bad_mod_dir)?;
    fs::write(
        bad_mod_dir.join("mod.toml"),
        "id = \"x/../w14_escaped_target\"\nname = \"Bad\"\nversion = \"0.1.0\"\nauthor = \"Test\"\n",
    )?;
    let report = run_mod_check(&bad_mod_dir, None);
    assert!(!report.valid, "traversal manifest.id must fail mod-check");
    assert!(
        sentinel_file.is_file(),
        "sentinel file must remain untouched"
    );
    assert!(
        !std::env::temp_dir().join("w14_escaped_target").exists(),
        "mod-check MUST NOT create escaped directory in temp_dir"
    );

    // 3. Valid single mod (`examples/mods/neon_vanguard`) still passes `run_mod_check`.
    let root = workspace_root();
    let ok_report = run_mod_check(
        &root.join("examples/mods/neon_vanguard"),
        Some(&root.join("mods")),
    );
    assert!(
        ok_report.valid,
        "valid neon_vanguard mod must pass mod-check: {:?}",
        ok_report.errors
    );
    Ok(())
}

#[test]
fn w14_inspect_catalog_exposes_fog_mode_on_all_game_modes() -> TestResult {
    let root = workspace_root();
    let mut server = McpServer::new();
    let catalog = call_tool(
        &mut server,
        "inspect_catalog",
        &json!({
            "mods_dir": root.join("mods").display().to_string(),
            "include_maps": false,
            "include_units": false,
            "include_weapons": false,
            "include_abilities": false,
            "include_game_modes": true
        }),
    )?;
    let modes = catalog["game_modes"]
        .as_array()
        .ok_or("game_modes missing")?;
    assert!(!modes.is_empty(), "expected game modes in catalog");
    for gm in modes {
        let fog_mode = gm["fog_mode"]
            .as_str()
            .ok_or_else(|| format!("missing fog_mode on game mode: {gm}"))?;
        assert!(
            matches!(fog_mode, "none" | "regular" | "los"),
            "unexpected fog_mode '{fog_mode}' on {gm}"
        );
    }
    let skirmish = modes
        .iter()
        .find(|m| {
            m["code_name"]
                .as_str()
                .is_some_and(|c| c.ends_with("standard_skirmish"))
        })
        .ok_or("standard_skirmish missing")?;
    assert_eq!(skirmish["fog_mode"], "los");
    let sandbox = modes
        .iter()
        .find(|m| {
            m["code_name"]
                .as_str()
                .is_some_and(|c| c.ends_with("sandbox"))
        })
        .ok_or("sandbox missing")?;
    assert_eq!(sandbox["fog_mode"], "none");
    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end test covering schema, move, refine_route steering, and replay verification"
)]
fn w14_refine_route_shorthand_executes_and_replays_identically() -> TestResult {
    assert!(
        SHORTHAND_COMMAND_TYPES.contains(&"refine_route"),
        "SHORTHAND_COMMAND_TYPES must include 'refine_route'"
    );

    let mut server = McpServer::new();
    let list = call_rpc(&mut server, "tools/list", &json!({}))?;
    let issue_tool = list["result"]["tools"]
        .as_array()
        .ok_or("tools")?
        .iter()
        .find(|t| t["name"] == "issue_commands")
        .ok_or("issue_commands")?;
    let one_of = issue_tool["inputSchema"]["properties"]["commands"]["items"]["oneOf"]
        .as_array()
        .ok_or("oneOf")?;
    assert!(
        one_of
            .iter()
            .any(|v| v["properties"]["type"]["const"] == "refine_route"),
        "issue_commands schema must document 'refine_route'"
    );

    let created = call_tool(
        &mut server,
        "create_match",
        &json!({ "seed": 1409, "test_flat_map": true, "map_id": "refine_route_arena", "spawn_starting_units": true }),
    )?;
    let match_id = created["match_id"].as_str().ok_or("match_id")?.to_owned();
    let state = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id }),
    )?;
    let builder_id = state["units"]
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
        .ok_or("builder_id")?;

    // Start moving toward (30, 10), step 1 tick, then refine_route to steer toward (18, 28) via SafeFlank.
    let mv = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "move", "player": 0, "units": [builder_id], "x": 30.0, "y": 10.0 }
            ]
        }),
    )?;
    assert_eq!(mv["accepted_count"], 1);
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 2 }),
    )?;

    let refined = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                {
                    "type": "refine_route",
                    "player": 0,
                    "units": [builder_id],
                    "waypoints": [{ "x": 16.0, "y": 18.0 }, { "x": 18.0, "y": 28.0 }],
                    "policy": "SafeFlank"
                }
            ]
        }),
    )?;
    assert_eq!(refined["accepted_count"], 1, "{refined}");
    assert_eq!(refined["rejected_count"], 0, "{refined}");

    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 60 }),
    )?;
    let after = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id }),
    )?;
    let moved_y = after["units"]
        .as_array()
        .ok_or("units")?
        .iter()
        .find(|u| u["id"] == builder_id)
        .and_then(|u| u["y"].as_f64())
        .ok_or("builder y")?;
    assert!(
        moved_y > 11.5,
        "refine_route should steer unit south along refined waypoints (y={moved_y})"
    );

    let verify = call_tool(
        &mut server,
        "verify_replay",
        &json!({ "match_id": match_id }),
    )?;
    assert_eq!(verify["passed"], true, "{verify}");
    Ok(())
}

#[test]
fn w14_serve_stdio_rejects_oversized_line_and_recovers_cleanly() -> TestResult {
    let mut server = McpServer::new();

    // Build an oversized line (> 4 MiB) followed by a normal JSON-RPC `ping` request.
    let mut input = Vec::with_capacity(MAX_MCP_LINE_BYTES + 2048);
    input.extend_from_slice(br#"{"jsonrpc":"2.0","id":1,"method":"ping","params":{"pad":""#);
    input.resize(MAX_MCP_LINE_BYTES + 512, b'A');
    input.extend_from_slice(b"\"}}\n");
    input.extend_from_slice(br#"{"jsonrpc":"2.0","id":2,"method":"ping","params":{}}"#);
    input.push(b'\n');

    let mut out = Vec::new();
    server.serve_stdio(Cursor::new(input), &mut out)?;
    let output_str = String::from_utf8(out)?;
    let lines: Vec<&str> = output_str.lines().collect();
    assert_eq!(
        lines.len(),
        2,
        "expected 2 JSON-RPC responses, got: {lines:?}"
    );

    let err_resp: Value = serde_json::from_str(lines[0])?;
    assert_eq!(err_resp["jsonrpc"], "2.0");
    assert_eq!(err_resp["error"]["code"], -32600);
    assert!(
        err_resp["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains(&MAX_MCP_LINE_BYTES.to_string())),
        "oversized line error must cite MAX_MCP_LINE_BYTES: {err_resp}"
    );

    let ok_resp: Value = serde_json::from_str(lines[1])?;
    assert_eq!(ok_resp["jsonrpc"], "2.0");
    assert_eq!(ok_resp["id"], 2);
    assert_eq!(ok_resp["result"], json!({}));
    Ok(())
}
