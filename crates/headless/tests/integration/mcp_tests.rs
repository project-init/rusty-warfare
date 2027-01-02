//! Comprehensive end-to-end stdio MCP integration tests driving all 14 tools of
//! `rw-headless` (`inspect_catalog`, `create_match`, `inspect_map`, `suggest_build_tile`,
//! `issue_commands`, `step_ticks`, `inspect_state`, `save_match`, `load_match`, `render_frame`,
//! `verify_replay`, `validate_assets`), full AI-piloting
//! match tests with fog-of-war & live `AiCommander` opponents, regression tests,
//! plus `--soak` CLI mode over real stdin/stdout pipes.

use std::error::Error;
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::Arc;

use rw_headless::{LuauModSink, MAX_ACTIVE_MATCHES, MCP_PROTOCOL_VERSION};
use rw_modding::{LuauRuntime, LuauRuntimeConfig, ModLoader};
use rw_net::replay::{ReplayCommand, ReplayFile, ReplayRecorder};
use rw_sim::SimWorld;
use rw_sim::tmx::load_tmx_map;
use rw_types::{
    Fixed, MatchConfig, OrderId, PlayerCommand, PlayerId, RoutePolicy, StampedCommand, TeamId,
    Tick, UnitId, Vec2Fx,
};
use serde_json::{Value, json};

type TestResult<T = ()> = Result<T, Box<dyn Error>>;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .map_or_else(|| PathBuf::from("."), Path::to_path_buf)
}

struct McpHarness {
    child: Child,
    stdin: Option<ChildStdin>,
    reader: BufReader<ChildStdout>,
    next_id: u64,
}

impl McpHarness {
    fn spawn() -> TestResult<Self> {
        Self::spawn_with_bin(Path::new(env!("CARGO_BIN_EXE_rw-headless")), None, false)
    }

    fn spawn_with_bin(bin: &Path, cwd: Option<&Path>, clear_asset_env: bool) -> TestResult<Self> {
        let mut cmd = Command::new(bin);
        if let Some(dir) = cwd {
            cmd.current_dir(dir);
        }
        if clear_asset_env {
            cmd.env_remove("RW_MODS_DIR").env_remove("RW_MAPS_DIR");
        }
        let mut child = cmd
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()?;
        let stdin = child.stdin.take().ok_or("missing stdin")?;
        let stdout = child.stdout.take().ok_or("missing stdout")?;
        Ok(Self {
            child,
            stdin: Some(stdin),
            reader: BufReader::new(stdout),
            next_id: 1,
        })
    }

    fn send(&mut self, msg: &Value) -> TestResult {
        let stdin = self.stdin.as_mut().ok_or("stdin closed")?;
        writeln!(stdin, "{}", serde_json::to_string(msg)?)?;
        stdin.flush()?;
        Ok(())
    }

    fn recv(&mut self) -> TestResult<Value> {
        let mut line = String::new();
        let n = self.reader.read_line(&mut line)?;
        assert!(n > 0, "unexpected EOF from rw-headless");
        Ok(serde_json::from_str(&line)?)
    }

    fn call_tool_raw(&mut self, name: &str, arguments: &Value) -> TestResult<Value> {
        let id = self.next_id;
        self.next_id += 1;
        self.send(&json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "tools/call",
            "params": {
                "name": name,
                "arguments": arguments
            }
        }))?;
        let resp = self.recv()?;
        assert_eq!(resp["id"], id);
        Ok(resp)
    }

    fn call_tool(&mut self, name: &str, arguments: &Value) -> TestResult<Value> {
        let resp = self.call_tool_raw(name, arguments)?;
        assert!(
            resp.get("error").is_none(),
            "tool '{name}' returned JSON-RPC error: {resp}"
        );
        assert_eq!(resp["result"]["isError"], false);
        Ok(resp["result"]["structuredContent"].clone())
    }

    fn expect_error(&mut self, name: &str, arguments: &Value, expected_code: i64) -> TestResult {
        let resp = self.call_tool_raw(name, arguments)?;
        assert_eq!(
            resp["error"]["code"].as_i64(),
            Some(expected_code),
            "expected error code {expected_code} from tool '{name}', got: {resp}"
        );
        Ok(())
    }

    fn initialize(&mut self) -> TestResult {
        let id = self.next_id;
        self.next_id += 1;
        self.send(&json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "initialize",
            "params": {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": { "name": "mcp-e2e-suite", "version": "0.1.0" }
            }
        }))?;
        let resp = self.recv()?;
        assert_eq!(resp["result"]["protocolVersion"], MCP_PROTOCOL_VERSION);

        self.send(&json!({
            "jsonrpc": "2.0",
            "method": "notifications/initialized",
            "params": {}
        }))?;

        let ping_id = self.next_id;
        self.next_id += 1;
        self.send(&json!({
            "jsonrpc": "2.0",
            "id": ping_id,
            "method": "ping",
            "params": {}
        }))?;
        let ping_resp = self.recv()?;
        assert_eq!(ping_resp["id"], ping_id);
        Ok(())
    }

    fn shutdown(mut self) -> TestResult {
        drop(self.stdin.take());
        let status = self.child.wait()?;
        assert!(status.success(), "rw-headless exited with {status}");
        Ok(())
    }
}

fn create_temp_mod_dir(tag: &str) -> TestResult<PathBuf> {
    let dir = std::env::temp_dir().join(format!("rw_mcp_test_mods_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let mod_root = dir.join("test_cyber");
    fs::create_dir_all(mod_root.join("data/units"))?;
    fs::create_dir_all(mod_root.join("data/weapons"))?;
    fs::create_dir_all(mod_root.join("scripts"))?;

    fs::write(
        mod_root.join("mod.toml"),
        r#"
id = "test_cyber"
name = "Test Cyber Mod"
version = "0.1.0"
entry_luau = "scripts/init.luau"
"#,
    )?;
    fs::write(
        mod_root.join("data/weapons/pulse.toml"),
        r#"
[[weapons]]
code_name = "pulse_cannon"
kind = "Ballistic"
damage = 30
range = 14.0
reload_seconds = 1.0
projectile_speed = 28.0
can_target_domains = ["Land", "Hover"]
"#,
    )?;
    fs::write(
        mod_root.join("data/units/tank.toml"),
        r#"
[[units]]
code_name = "command_center"
display_name = "Command Center"
role = "command_center"
is_structure = true
income_per_sec = 18
move_domain = "Land"
max_hp = 4000
cost_credits = 5000
build_time_seconds = 30.0
move_speed = 0.0
radius = 1.5
sight_range = 16.0
weapons = ["test_cyber:pulse_cannon"]

[[units]]
code_name = "builder"
display_name = "Builder"
role = "builder"
move_domain = "Land"
max_hp = 200
cost_credits = 400
build_time_seconds = 6.0
move_speed = 3.5
radius = 0.5
sight_range = 12.0
"#,
    )?;
    fs::write(
        mod_root.join("scripts/init.luau"),
        r"
rw.state.ticks_seen = 0
rw.on_tick(30, function(ctx, ev)
    rw.state.ticks_seen = (rw.state.ticks_seen or 0) + 1
end)
",
    )?;
    Ok(dir)
}

fn create_temp_tmx_dir(tag: &str) -> TestResult<PathBuf> {
    let dir = std::env::temp_dir().join(format!("rw_mcp_test_maps_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir)?;

    let w = 24_usize;
    let h = 24_usize;
    let mut rows = Vec::with_capacity(h);
    for y in 0..h {
        let mut cols = Vec::with_capacity(w);
        for x in 0..w {
            let gid = if (x == 4 || x == 20) && (y == 10 || y == 14) {
                9 // ResourceNode
            } else {
                1 // IndustrialFloor
            };
            cols.push(gid.to_string());
        }
        rows.push(cols.join(","));
    }
    let csv = rows.join(",\n");
    let xml = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<map version="1.10" orientation="orthogonal" renderorder="right-down" width="{w}" height="{h}" tilewidth="20" tileheight="20">
  <properties>
    <property name="id" value="mcp_arena"/>
    <property name="name" value="MCP Arena"/>
    <property name="biome" value="NeonRidge"/>
    <property name="max_players" type="int" value="2"/>
    <property name="symmetry_check" value="mirror_x_pairs"/>
    <property name="team_layout" value="1v1"/>
    <property name="naval_capable" type="bool" value="false"/>
  </properties>
  <layer id="1" name="terrain" width="{w}" height="{h}">
    <data encoding="csv">
{csv}
    </data>
  </layer>
  <objectgroup id="2" name="spawns">
    <object id="1" name="spawn_1" x="120" y="240">
      <properties>
        <property name="slot" type="int" value="1"/>
        <property name="team" type="int" value="1"/>
      </properties>
    </object>
    <object id="2" name="spawn_2" x="360" y="240">
      <properties>
        <property name="slot" type="int" value="2"/>
        <property name="team" type="int" value="2"/>
      </properties>
    </object>
  </objectgroup>
  <objectgroup id="3" name="resources">
    <object id="3" name="res_1" x="80" y="200"><properties><property name="tier" value="natural"/></properties></object>
    <object id="4" name="res_2" x="80" y="280"><properties><property name="tier" value="natural"/></properties></object>
    <object id="5" name="res_3" x="400" y="200"><properties><property name="tier" value="natural"/></properties></object>
    <object id="6" name="res_4" x="400" y="280"><properties><property name="tier" value="natural"/></properties></object>
  </objectgroup>
</map>
"#
    );
    fs::write(dir.join("mcp_arena.tmx"), xml)?;
    Ok(dir)
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end stdio MCP integration test exercising all 8 tools including real .tmx + mods/core replay verification"
)]
fn end_to_end_stdio_mcp_drives_all_8_tools() -> TestResult {
    let mod_dir = create_temp_mod_dir("e2e")?;
    let map_dir = create_temp_tmx_dir("e2e")?;
    let map_path = map_dir.join("mcp_arena.tmx");
    let replay_ok_path =
        std::env::temp_dir().join(format!("rw_mcp_replay_ok_{}.rwr", std::process::id()));
    let replay_bad_path =
        std::env::temp_dir().join(format!("rw_mcp_replay_bad_{}.rwr", std::process::id()));
    let replay_tmx_core_path =
        std::env::temp_dir().join(format!("rw_mcp_replay_tmx_core_{}.rwr", std::process::id()));

    // Pre-generate valid + tampered builtin .rwr files.
    {
        let cfg = MatchConfig::default_skirmish(1337, "rwr_mcp_check");
        let mut w = SimWorld::new(cfg.clone()).unwrap();
        let mut rec =
            ReplayRecorder::with_defaults(cfg, w.map().content_hash(), w.registry().content_hash);
        for t in 0_u64..120 {
            let _ = w.step(&[]);
            let cp = if w.tick().0.is_multiple_of(60) {
                Some(w.checksums())
            } else {
                None
            };
            rec.record_tick(Tick(t), &[], cp);
        }
        let replay: ReplayFile = rec.finish(w.checksums());
        replay.save_to_path(&replay_ok_path)?;

        let mut tampered = replay;
        tampered.checkpoints[0].economy[0] ^= 0xFF;
        tampered.save_to_path(&replay_bad_path)?;
    }

    // Pre-generate a REAL `.tmx` (`maps/dual_ridge.tmx`) + REAL `mods/core` + Luau `.rwr` file!
    {
        let root = repo_root();
        let loaded_map = load_tmx_map(&root.join("maps/dual_ridge.tmx"))?;
        let pack = ModLoader::new().load_directory(&root.join("mods"))?;
        let seed = 0xC0DE_2077;
        let mut rt = LuauRuntime::new(LuauRuntimeConfig {
            seed,
            ..LuauRuntimeConfig::default()
        })?;
        rt.load_mod_pack(&pack)?;
        let mut sink = LuauModSink::new(rt, pack.unit_ids_by_name.clone());

        let reg = Arc::new(pack.registry.clone());
        let mut cfg = MatchConfig::default_skirmish(seed, "dual_ridge");
        cfg.biome = loaded_map.map.biome;
        let mut w = SimWorld::with_world(
            loaded_map.map.clone(),
            Arc::clone(&reg),
            seed,
            2,
            cfg.clone(),
        );
        let mod_hashes: Vec<(String, [u8; 32])> = reg
            .mods
            .iter()
            .map(|m| (m.mod_id.clone(), m.content_hash))
            .collect();
        let mut rec = ReplayRecorder::new(
            cfg,
            loaded_map.map.content_hash(),
            reg.content_hash,
            mod_hashes,
            60,
        );
        rec.record_checkpoint(w.checksums());
        let cc_id = *pack.unit_ids_by_name.get("core:command_center").unwrap();
        let tank_id = *pack.unit_ids_by_name.get("core:tank").unwrap();
        let sp0 = loaded_map
            .map
            .tile_to_world_center(loaded_map.map.spawns[0]);
        let sp1 = loaded_map
            .map
            .tile_to_world_center(loaded_map.map.spawns[1]);
        for t in 0_u64..120 {
            let cmds = if t == 0 {
                vec![
                    ReplayCommand::SandboxSpawnUnit {
                        team: TeamId(0),
                        unit_type: cc_id,
                        pos: sp0,
                        count: 1,
                    },
                    ReplayCommand::SandboxSpawnUnit {
                        team: TeamId(1),
                        unit_type: tank_id,
                        pos: sp1,
                        count: 1,
                    },
                ]
            } else {
                Vec::new()
            };
            let sim_cmds: Vec<_> = cmds.iter().map(ReplayCommand::to_sim_command).collect();
            let _ = w.step_with_hooks(&sim_cmds, Some(&mut sink));
            let cp = if w.tick().0.is_multiple_of(60) {
                Some(w.checksums())
            } else {
                None
            };
            rec.record_tick(Tick(t), &cmds, cp);
        }
        rec.finish(w.checksums())
            .save_to_path(&replay_tmx_core_path)?;
    }

    let mut mcp = McpHarness::spawn()?;
    mcp.initialize()?;

    // 1. create_match (real TMX map + real Luau mod pack!)
    let created = mcp.call_tool(
        "create_match",
        &json!({
            "seed": 4242,
            "map_path": map_path.to_str().unwrap(),
            "mods_dir": mod_dir.to_str().unwrap(),
            "team_count": 2,
            "starting_credits": 4000,
            "fog_of_war": true,
            "income_multiplier_pct": 100
        }),
    )?;
    let match_id = created["match_id"].as_str().unwrap().to_owned();
    assert_eq!(created["mod_count"], 1);
    assert_eq!(created["map_width"], 24);
    assert_eq!(created["tick_hz"], 60);
    assert_eq!(created["tick"], 1);

    // 2. issue_commands (float coords + omitted generation defaulting to 1 on mobile builder index 1!)
    let issued = mcp.call_tool(
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "sandbox_grant_credits", "tick": 1, "team": 0, "delta": 250 },
                { "type": "sandbox_grant_credits", "tick": 5, "team": 0, "delta": 500 },
                { "type": "sandbox_spawn_unit", "tick": 2, "team": 0, "unit_type": "builder", "x": 2.5, "y": 4.25, "count": 1 },
                { "type": "move", "tick": 6, "player": 0, "units": [{ "index": 1 }], "x": 11.5, "y": 6.5 }
            ]
        }),
    )?;
    assert_eq!(issued["queued_count"], 4);

    // 3. step_ticks (advance 119 ticks from tick 1 -> tick 120; triggers Luau on_tick hooks + economy + movement)
    // Command Center 10-tick timer (4.5 credits every 10 ticks starting from tick 0): 12 payouts across ticks 10..=120 -> +54 credits.
    let stepped = mcp.call_tool("step_ticks", &json!({ "match_id": match_id, "ticks": 119 }))?;
    assert_eq!(stepped["tick"], 120);
    assert_eq!(stepped["elapsed_ms"], 2000);
    assert_eq!(stepped["team_credits"]["0"].as_i64(), Some(4804));
    assert_eq!(
        stepped["checksums"]["overall"].as_str().map(str::len),
        Some(64)
    );

    // 4. inspect_state (verify float spawn coords, actual builder movement via default generation=1, profiler stats)
    let state = mcp.call_tool("inspect_state", &json!({ "match_id": match_id }))?;
    assert_eq!(state["match_id"], match_id);
    assert_eq!(state["tick"], 120);
    let units = state["units"].as_array().unwrap();
    assert!(units.len() >= 5);

    // The default starting ring places builder 1 at (9.5, 12.5).
    let builder = units
        .iter()
        .find(|u| u["id"]["index"] == 1 && u["id"]["generation"] == 1)
        .expect("builder unit index=1, generation=1 must exist");
    assert!(
        builder["x"].as_f64().unwrap() > 9.5 && builder["y"].as_f64().unwrap() < 10.5,
        "omitted generation must default to 1 and move builder, got ({}, {})",
        builder["x"],
        builder["y"]
    );

    // Float-spawned unit at (2.5, 4.25) must NOT have been zeroed to (0.0, 0.0)!
    let float_unit = units
        .iter()
        .find(|u| u["id"]["index"] == 4)
        .expect("float-spawned unit must exist");
    assert!(
        (float_unit["x"].as_f64().unwrap() - 2.5).abs() < 0.05
            && (float_unit["y"].as_f64().unwrap() - 4.25).abs() < 0.05,
        "float coordinates must be preserved accurately, got ({}, {})",
        float_unit["x"],
        float_unit["y"]
    );

    assert_ne!(state["squads"].as_array().unwrap().len(), 0);
    assert_eq!(state["economy"].as_array().unwrap().len(), 2);
    assert_eq!(state["fog_visibility_pct"].as_array().unwrap().len(), 2);
    assert!(
        state["fog_visibility_pct"][0]["visible_pct"]
            .as_f64()
            .unwrap()
            > 0.0
    );
    assert!(
        state["mod_profiler_stats"]["mods"]["test_cyber"]["hook_calls"]
            .as_u64()
            .unwrap()
            >= 4
    );

    // 5. verify_replay (match_id, builtin .rwr path, tampered .rwr path, AND real .tmx + mods/core .rwr path!)
    let rep_match = mcp.call_tool("verify_replay", &json!({ "match_id": match_id }))?;
    assert_eq!(
        rep_match["passed"], true,
        "verify_replay(match_id) failed: {rep_match}"
    );
    assert_eq!(rep_match["ticks_simulated"], 120);
    assert!(rep_match["desync"].is_null());

    let rep_ok = mcp.call_tool(
        "verify_replay",
        &json!({ "path": replay_ok_path.to_str().unwrap() }),
    )?;
    assert_eq!(rep_ok["passed"], true);
    assert_eq!(rep_ok["ticks_simulated"], 120);
    assert!(rep_ok["desync"].is_null());

    let rep_bad = mcp.call_tool(
        "verify_replay",
        &json!({ "path": replay_bad_path.to_str().unwrap() }),
    )?;
    assert_eq!(rep_bad["passed"], false);
    assert_eq!(rep_bad["desync"]["tick"], 60);
    assert!(
        rep_bad["desync"]["diverged_subsystems"]
            .as_array()
            .unwrap()
            .contains(&json!("economy"))
    );

    let root = repo_root();
    let rep_tmx_core = mcp.call_tool(
        "verify_replay",
        &json!({
            "path": replay_tmx_core_path.to_str().unwrap(),
            "maps_dir": root.join("maps").to_str().unwrap(),
            "mods_dir": root.join("mods").to_str().unwrap()
        }),
    )?;
    assert_eq!(
        rep_tmx_core["passed"], true,
        "verify_replay(path) on real .tmx + mods/core failed: {rep_tmx_core}"
    );
    assert_eq!(rep_tmx_core["ticks_simulated"], 120);
    assert!(rep_tmx_core["desync"].is_null());

    // 6. validate_assets (combined + individual mod/map slices + real repo assets!)
    let assets_both = mcp.call_tool(
        "validate_assets",
        &json!({
            "mods_dir": mod_dir.to_str().unwrap(),
            "maps_dir": map_dir.to_str().unwrap()
        }),
    )?;
    assert_eq!(assets_both["valid"], true);
    assert_eq!(assets_both["mods"]["mod_count"], 1);
    assert_eq!(assets_both["mods"]["unit_count"], 2);
    assert_eq!(assets_both["mods"]["weapon_count"], 1);
    assert_eq!(
        assets_both["mods"]["sandbox_checks"]["stripped_globals_verified"],
        true
    );
    assert_eq!(
        assets_both["mods"]["sandbox_checks"]["env_isolation_verified"],
        true
    );
    assert_eq!(
        assets_both["mods"]["sandbox_checks"]["instruction_kill_switch_verified"],
        true
    );
    assert!(
        assets_both["mods"]["sandbox_checks"]["stripped_globals_count"]
            .as_u64()
            .unwrap()
            >= 22
    );
    assert_eq!(assets_both["maps"]["map_count"], 1);
    assert_eq!(assets_both["maps"]["passed_count"], 1);
    assert_eq!(
        assets_both["maps"]["maps"][0]["report"]["land_connected"],
        true
    );

    let mods_only = mcp.call_tool(
        "validate_assets",
        &json!({
            "check_mods": true,
            "check_maps": false,
            "mods_dir": root.join("mods").to_str().unwrap()
        }),
    )?;
    assert_eq!(mods_only["valid"], true);
    assert!(mods_only["maps"].is_null());
    assert_eq!(mods_only["mods"]["unit_count"], 121);
    assert_eq!(mods_only["mods"]["weapon_count"], 104);
    assert_eq!(mods_only["mods"]["ability_count"], 32);
    assert_eq!(mods_only["mods"]["game_mode_count"], 8);

    mcp.shutdown()?;

    let _ = fs::remove_dir_all(&mod_dir);
    let _ = fs::remove_dir_all(&map_dir);
    let _ = fs::remove_file(&replay_ok_path);
    let _ = fs::remove_file(&replay_bad_path);
    let _ = fs::remove_file(&replay_tmx_core_path);
    Ok(())
}

#[test]
fn mcp_regression_schema_bounds_and_removed_tools() -> TestResult {
    let mut mcp = McpHarness::spawn()?;
    mcp.initialize()?;

    mcp.expect_error("create_match", &json!({"map_id": "missing_arena"}), -32602)?;
    let default_match = mcp.call_tool("create_match", &json!({}))?;
    assert_eq!(default_match["map_id"], "dual_ridge");
    let catalog = mcp.call_tool("inspect_catalog", &json!({}))?;
    let units = catalog["units"].as_array().unwrap();
    assert_eq!(units.len(), 121);
    assert!(
        units
            .iter()
            .all(|u| u["radius_tiles"].as_f64().is_some_and(|r| r > 0.0))
    );
    assert_eq!(catalog["maps"].as_array().unwrap().len(), 70);

    // Create a valid match first.
    let created = mcp.call_tool(
        "create_match",
        &json!({ "seed": 11, "test_flat_map": true, "map_id": "flat_test" }),
    )?;
    let match_id = created["match_id"].as_str().unwrap().to_owned();

    // issue_commands: missing or non-array `commands` MUST return -32602.
    mcp.expect_error("issue_commands", &json!({ "match_id": match_id }), -32602)?;
    mcp.expect_error(
        "issue_commands",
        &json!({ "match_id": match_id, "commands": "not_an_array" }),
        -32602,
    )?;

    // step_ticks: ticks < 1 MUST return -32602.
    mcp.expect_error(
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 0 }),
        -32602,
    )?;

    // create_match: schema bounds MUST be enforced (never silently clamped/fallback).
    mcp.expect_error(
        "create_match",
        &json!({ "income_multiplier_pct": 0 }),
        -32602,
    )?;
    mcp.expect_error(
        "create_match",
        &json!({ "income_multiplier_pct": 9 }),
        -32602,
    )?;
    mcp.expect_error("create_match", &json!({ "team_count": 1 }), -32602)?;
    mcp.expect_error("create_match", &json!({ "team_count": 99 }), -32602)?;
    mcp.expect_error("create_match", &json!({ "biome": "NotARealBiome" }), -32602)?;

    // verify_replay: dead seeded fallback removed; requires either `path` or `match_id`.
    mcp.expect_error("verify_replay", &json!({ "seed": 1, "ticks": 60 }), -32602)?;
    mcp.expect_error(
        "verify_replay",
        &json!({ "path": "foo.rwr", "match_id": match_id }),
        -32602,
    )?;

    // validate_assets: disabling both checks returns -32602.
    mcp.expect_error(
        "validate_assets",
        &json!({ "check_mods": false, "check_maps": false }),
        -32602,
    )?;

    // Removed tools MUST return -32602.
    for removed in [
        "run_soak",
        "validate_mods",
        "validate_maps",
        "export_telemetry",
    ] {
        mcp.expect_error(removed, &json!({}), -32602)?;
    }

    mcp.shutdown()
}

#[test]
fn mcp_regression_same_tick_spawn_plus_stamped_and_direct_replay_stamped() -> TestResult {
    let mut mcp = McpHarness::spawn()?;
    mcp.initialize()?;

    let created = mcp.call_tool(
        "create_match",
        &json!({ "seed": 9001, "test_flat_map": true, "map_id": "order_check", "spawn_starting_units": false }),
    )?;
    let match_id = created["match_id"].as_str().unwrap().to_owned();

    // 1. Same-tick `sandbox_spawn_unit` + `move` (targeting the unit spawned on THAT SAME tick!).
    let issued = mcp.call_tool(
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "sandbox_spawn_unit", "tick": 0, "team": 0, "unit_type": "tank", "x": 12.5, "y": 14.5, "count": 1 },
                { "type": "move", "tick": 0, "player": 0, "units": [{ "index": 0 }], "x": 30.5, "y": 14.5 }
            ]
        }),
    )?;
    assert_eq!(issued["queued_count"], 2);

    let stepped = mcp.call_tool("step_ticks", &json!({ "match_id": match_id, "ticks": 30 }))?;
    assert_eq!(stepped["tick"], 30);
    assert_eq!(stepped["executed_commands"], 2);

    // Live vs replay order MUST match bit-identically (no units desync!).
    let rep1 = mcp.call_tool("verify_replay", &json!({ "match_id": match_id }))?;
    assert_eq!(
        rep1["passed"], true,
        "same-tick spawn + move replay desynced: {rep1}"
    );
    assert!(rep1["desync"].is_null());

    // 2. Direct JSON `ReplayCommand::Stamped` MUST execute live AND match replay!
    let direct_stamped = ReplayCommand::Stamped(StampedCommand {
        tick: Tick(30),
        player: PlayerId(0),
        sequence: 500,
        command: PlayerCommand::Move {
            order_id: OrderId(500),
            units: vec![UnitId::new(0, 1)],
            // Force an immediate turn off the first order's horizontal path.
            // A long, shallow route starts with several straight grid hops.
            destination: Vec2Fx::new(Fixed::from_int(14), Fixed::from_int(40)),
            policy: RoutePolicy::Direct,
            queued: false,
        },
    });
    let issued_direct = mcp.call_tool(
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [serde_json::to_value(&direct_stamped)?]
        }),
    )?;
    assert_eq!(issued_direct["queued_count"], 1);

    let before = mcp.call_tool("inspect_state", &json!({ "match_id": match_id }))?;
    let y_before = before["units"][0]["y"].as_f64().unwrap();

    let stepped2 = mcp.call_tool("step_ticks", &json!({ "match_id": match_id, "ticks": 90 }))?;
    assert_eq!(stepped2["executed_commands"], 3);

    let after = mcp.call_tool("inspect_state", &json!({ "match_id": match_id }))?;
    let y_after = after["units"][0]["y"].as_f64().unwrap();
    assert!(
        y_after > y_before + 0.5,
        "direct ReplayCommand::Stamped failed to move unit live (y: {y_before} -> {y_after})"
    );

    let rep2 = mcp.call_tool("verify_replay", &json!({ "match_id": match_id }))?;
    assert_eq!(
        rep2["passed"], true,
        "direct ReplayCommand::Stamped replay verification failed: {rep2}"
    );
    assert!(rep2["desync"].is_null());

    mcp.shutdown()
}

#[test]
fn mcp_regression_lru_eviction_caps_active_matches_at_16() -> TestResult {
    let mut mcp = McpHarness::spawn()?;
    mcp.initialize()?;

    let mut ids = Vec::with_capacity(MAX_ACTIVE_MATCHES + 1);
    for idx in 0..MAX_ACTIVE_MATCHES {
        let created = mcp.call_tool(
            "create_match",
            &json!({
                "seed": idx + 1,
                "test_flat_map": true, "map_id": "lru_flat",
                "spawn_starting_units": false
            }),
        )?;
        ids.push(created["match_id"].as_str().unwrap().to_owned());
    }

    // Touch match-1 so match-2 becomes the least-recently-used match.
    let touched = mcp.call_tool("inspect_state", &json!({ "match_id": ids[0] }))?;
    assert_eq!(touched["match_id"], ids[0]);

    // Creating a 17th match MUST evict match-2 (LRU) while preserving match-1.
    let newest = mcp.call_tool(
        "create_match",
        &json!({
            "seed": 999,
            "test_flat_map": true, "map_id": "lru_flat",
            "spawn_starting_units": false
        }),
    )?;
    let newest_id = newest["match_id"].as_str().unwrap().to_owned();

    // match-1 and match-17 remain live; match-2 was evicted.
    let still_alive = mcp.call_tool("inspect_state", &json!({ "match_id": ids[0] }))?;
    assert_eq!(still_alive["match_id"], ids[0]);
    let newest_alive = mcp.call_tool("inspect_state", &json!({ "match_id": newest_id }))?;
    assert_eq!(newest_alive["match_id"], newest_id);
    mcp.expect_error("inspect_state", &json!({ "match_id": ids[1] }), -32602)?;

    mcp.shutdown()
}

#[test]
fn cli_soak_mode_passes_with_rwr_and_latency_report() -> TestResult {
    let bin = env!("CARGO_BIN_EXE_rw-headless");
    let output = Command::new(bin)
        .args(["--soak", "--ticks", "240", "--seed", "1234"])
        .output()?;
    assert!(
        output.status.success(),
        "soak CLI failed: stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("rw-headless soak PASS"), "stdout={stdout}");
    assert!(stdout.contains(".rwr BLAKE3 verified"), "stdout={stdout}");

    // Verify 6-match multi-biome coverage + sequential flag override (--matches 6 --ticks 3600 --ticks 180).
    // Use 180 ticks/match (1,080 samples) so the 6 cold tick-0 map-init steps (0.56%) stay below
    // the 1% p99 tail even on loaded 2-vCPU CI runners, keeping the strict 8 ms p99 budget intact.
    let multi = Command::new(bin)
        .args([
            "--soak",
            "--matches",
            "6",
            "--ticks",
            "3600",
            "--ticks",
            "180",
            "--seed",
            "77",
        ])
        .output()?;
    assert!(
        multi.status.success(),
        "multi-biome soak CLI failed: stderr={}",
        String::from_utf8_lossy(&multi.stderr)
    );
    let multi_stdout = String::from_utf8_lossy(&multi.stdout);
    assert!(
        multi_stdout.contains("6 match(es) x 180 ticks"),
        "sequential --ticks override failed: stdout={multi_stdout}"
    );
    for biome in [
        "NeonRidge",
        "DarkArchipelago",
        "AcidWetlands",
        "AshDesert",
        "SlagCaldera",
        "ToxicHighlands",
    ] {
        assert!(
            multi_stdout.contains(biome),
            "6-match soak missing biome {biome}: stdout={multi_stdout}"
        );
    }
    Ok(())
}

#[test]
fn luau_mod_bridge_exposes_unit_type_and_domain_filters() -> TestResult {
    let root = repo_root();
    let pack = ModLoader::new().load_directory(&root.join("mods"))?;
    let tank_id = *pack.unit_ids_by_name.get("core:tank").unwrap();
    let gunship_id = *pack.unit_ids_by_name.get("core:gunship").unwrap();

    let mut rt = LuauRuntime::new(LuauRuntimeConfig {
        seed: 777,
        ..LuauRuntimeConfig::default()
    })?;
    let script = format!(
        r#"
rw.on_tick(1, function(ctx, ev)
    if ev.tick ~= 2 then return end
    local all = ctx:units_in_radius(20, 20, 15)
    local air = ctx:units_in_radius(20, 20, 15, {{ domain = "air" }})
    local tanks = ctx:units_in_radius(20, 20, 15, {{ unit_type = {tank_raw} }})
    local bonus = 0
    if #all == 2 then bonus = bonus + 10 end
    if #air == 1 and ctx:unit_type(air[1]) == {gunship_raw} then bonus = bonus + 200 end
    if #tanks == 1 and ctx:unit_type(tanks[1]) == {tank_raw} then bonus = bonus + 400 end
    ctx:give_credits(0, bonus)
end)
"#,
        tank_raw = tank_id.0,
        gunship_raw = gunship_id.0,
    );
    rt.load_mod_script("bridge_filter_test", &script)?;

    let mut sink = LuauModSink::new(rt, pack.unit_ids_by_name.clone());
    let reg = Arc::new(pack.registry.clone());
    let mut cfg = MatchConfig::default_skirmish(777, "bridge_filter_arena");
    cfg.starting_credits = 1_000;
    let map = rw_sim::MapData::flat_industrial(48, 48).with_name("bridge_filter_arena");
    let mut world = SimWorld::with_world(map, reg, 777, 2, cfg);

    let _ = world.step_with_hooks(
        &[
            rw_sim::SimCommand::SandboxSpawnUnit {
                team: TeamId(0),
                owner: None,
                unit_type: tank_id,
                pos: Vec2Fx::new(Fixed::from_int(20), Fixed::from_int(20)),
                count: 1,
            },
            rw_sim::SimCommand::SandboxSpawnUnit {
                team: TeamId(0),
                owner: None,
                unit_type: gunship_id,
                pos: Vec2Fx::new(Fixed::from_int(22), Fixed::from_int(20)),
                count: 1,
            },
        ],
        Some(&mut sink),
    );
    let _ = world.step_with_hooks(&[], Some(&mut sink));
    let _ = world.step_with_hooks(&[], Some(&mut sink));

    assert_eq!(
        world.team_credits(TeamId(0)),
        1_610,
        "LuauModSink must expose ctx:unit_type(u) and filter by domain & unit_type"
    );
    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "full end-to-end AI-piloting match driving all 8 MCP tools with fair fog and live AiCommander opponent"
)]
fn mcp_e2e_ai_piloting_full_match_with_fog_and_ai_opponent() -> TestResult {
    let mut mcp = McpHarness::spawn()?;
    mcp.initialize()?;

    // 1. Discover maps & tech tree via `inspect_catalog`.
    let catalog = mcp.call_tool("inspect_catalog", &json!({}))?;
    assert_eq!(catalog["map_count"], 70);
    assert_eq!(catalog["unit_count"], 121);
    assert_eq!(catalog["ability_count"], 32);
    let maps = catalog["maps"].as_array().unwrap();
    assert!(maps.iter().any(|m| m["id"] == "dual_ridge"));
    let cat_units = catalog["units"].as_array().unwrap();
    let builder_meta = cat_units
        .iter()
        .find(|u| u["code_name"] == "core:builder")
        .expect("core:builder must be in catalog");
    assert!(
        builder_meta["can_build"]
            .as_array()
            .unwrap()
            .contains(&json!("core:extractor_t1"))
    );
    assert!(
        builder_meta["can_build"]
            .as_array()
            .unwrap()
            .contains(&json!("core:land_factory_t1"))
    );
    let lf_meta = cat_units
        .iter()
        .find(|u| u["code_name"] == "core:land_factory_t1")
        .expect("core:land_factory_t1 must be in catalog");
    assert!(
        lf_meta["can_produce"]
            .as_array()
            .unwrap()
            .contains(&json!("core:tank"))
    );

    // 2. Create match on `dual_ridge` with fog-of-war AND live offline AiCommander AI opponent!
    let created = mcp.call_tool(
        "create_match",
        &json!({
            "seed": 2077,
            "map_id": "dual_ridge",
            "fog_of_war": true,
            "starting_credits": 6000,
            "enable_ai_opponents": true,
            "human_teams": [0]
        }),
    )?;
    let match_id = created["match_id"].as_str().unwrap().to_owned();
    assert_eq!(created["enable_ai_opponents"], true);
    assert_eq!(created["human_teams"], json!([0]));

    // Step 2 ticks so tick-0 starting forces spawn and fog refreshes.
    let _ = mcp.call_tool("step_ticks", &json!({ "match_id": match_id, "ticks": 2 }))?;

    // Validate fog parameter error handling (-32602 when respect_fog: true omits team or out-of-range team).
    mcp.expect_error(
        "inspect_state",
        &json!({ "match_id": match_id, "respect_fog": true }),
        -32602,
    )?;
    mcp.expect_error(
        "inspect_state",
        &json!({ "match_id": match_id, "team": 5, "respect_fog": true }),
        -32602,
    )?;
    mcp.expect_error(
        "inspect_map",
        &json!({ "match_id": match_id, "respect_fog": true }),
        -32602,
    )?;

    // 3. `inspect_map` with `team: 0, respect_fog: true`.
    let map_info = mcp.call_tool(
        "inspect_map",
        &json!({ "match_id": match_id, "team": 0, "respect_fog": true }),
    )?;
    let rows = map_info["terrain_rows"].as_array().unwrap();
    assert_ne!(rows.len(), 0);
    assert!(
        rows.iter().any(|r| r.as_str().unwrap().contains('?')),
        "fog-filtered map must mask unexplored tiles with '?'"
    );
    let visible_nodes = map_info["resource_nodes"].as_array().unwrap();
    assert!(
        !visible_nodes.is_empty(),
        "Team 0 must see at least one natural resource node near spawn"
    );
    let res_node = &visible_nodes[0];
    let res_col = res_node["tile_x"].as_i64().unwrap();
    let res_row = res_node["tile_y"].as_i64().unwrap();
    assert!(res_node["occupied_by_team"].is_null());

    // 4. `inspect_state` with `team: 0, respect_fog: true`: enemy behind fog MUST NOT leak!
    let state0 = mcp.call_tool(
        "inspect_state",
        &json!({ "match_id": match_id, "team": 0, "respect_fog": true }),
    )?;
    assert!(state0["winner"].is_null());
    let units0 = state0["units"].as_array().unwrap();
    assert_ne!(units0.len(), 0);
    assert!(
        units0.iter().all(|u| u["team"] == 0),
        "fog-filtered inspect_state leaked enemy units behind fog: {units0:?}"
    );
    let builder0 = units0
        .iter()
        .find(|u| u["code_name"] == "core:builder")
        .expect("Team 0 builder must exist");
    assert_eq!(builder0["is_idle"], true);
    assert_eq!(builder0["active_order"], "Idle");
    assert!(builder0["production_queue"].is_array());
    assert!(builder0["ready_abilities"].is_array());
    let builder_id = builder0["id"].clone();

    // Locate an open ground tile near Team 0's spawn for `land_factory`.
    let spawn0 = &map_info["spawns"][0];
    let sp0_x = spawn0["tile_x"].as_i64().unwrap();
    let sp0_y = spawn0["tile_y"].as_i64().unwrap();
    let mut fac_tile = None;
    'search: for dy in -7_i64..=7 {
        for dx in -7_i64..=7 {
            if dx.abs() < 4 && dy.abs() < 4 {
                continue;
            }
            let cx = sp0_x + dx;
            let cy = sp0_y + dy;
            if cx == res_col && cy == res_row {
                continue;
            }
            if let Some(row_str) = rows
                .get(usize::try_from(cy).unwrap_or(usize::MAX))
                .and_then(Value::as_str)
                && let Some(ch) = row_str
                    .as_bytes()
                    .get(usize::try_from(cx).unwrap_or(usize::MAX))
                && (*ch == b'.' || *ch == b'=')
            {
                fac_tile = Some((cx, cy));
                break 'search;
            }
        }
    }
    let (fac_col, fac_row) = fac_tile.expect("passable build tile near spawn 0");

    // 5. Issue ergonomic `build_structure` (`extractor_t1` + queued `land_factory`) via `issue_commands`.
    let built = mcp.call_tool(
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                {
                    "type": "build_structure",
                    "player": 0,
                    "builders": [builder_id],
                    "structure": "extractor_t1",
                    "tile_x": res_col,
                    "tile_y": res_row,
                    "queued": false
                },
                {
                    "type": "build_structure",
                    "player": 0,
                    "builders": [builder_id],
                    "structure": "land_factory",
                    "tile_x": fac_col,
                    "tile_y": fac_row,
                    "queued": true
                }
            ]
        }),
    )?;
    assert_eq!(built["queued_count"], 2);

    // 6. Step 3,600 ticks (60s sim time) so Team 0 completes both structures AND Team 1 AiCommander builds & produces!
    let step1 = mcp.call_tool(
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 3600 }),
    )?;
    assert_eq!(step1["ticks_advanced"], 3600);
    assert_eq!(step1["stopped_early"], false);

    // Check Team 0 built extractor + land factory, and resource node shows occupied_by_team: 0!
    let map_after = mcp.call_tool(
        "inspect_map",
        &json!({ "match_id": match_id, "team": 0, "respect_fog": true }),
    )?;
    let claimed_node = map_after["resource_nodes"]
        .as_array()
        .unwrap()
        .iter()
        .find(|n| n["tile_x"] == res_col && n["tile_y"] == res_row)
        .expect("claimed resource node must appear");
    assert_eq!(claimed_node["occupied_by_team"], 0);

    let state1 = mcp.call_tool(
        "inspect_state",
        &json!({ "match_id": match_id, "team": 0, "respect_fog": true }),
    )?;
    let units1 = state1["units"].as_array().unwrap();
    assert!(
        units1
            .iter()
            .any(|u| u["code_name"] == "core:extractor_t1" && u["build_progress_pct"] == 100),
        "Team 0 must have completed core:extractor_t1"
    );
    let factory = units1
        .iter()
        .find(|u| u["code_name"] == "core:land_factory_t1" && u["build_progress_pct"] == 100)
        .expect("Team 0 must have completed core:land_factory_t1");
    let factory_id = factory["id"].clone();

    // 7. Issue `set_rally` + `queue_unit` (`tank`) on Team 0's factory!
    let center_x = f64::from(u32::try_from(map_info["width"].as_u64().unwrap())?) * 0.5;
    let center_y = f64::from(u32::try_from(map_info["height"].as_u64().unwrap())?) * 0.5;
    let queued = mcp.call_tool(
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "set_rally", "player": 0, "factory": factory_id, "x": center_x, "y": center_y },
                { "type": "queue_unit", "player": 0, "factory": factory_id, "unit_type": "tank", "count": 2 }
            ]
        }),
    )?;
    assert_eq!(queued["queued_count"], 2);

    // Step 1,000 ticks so Team 0 produces tanks (and Team 1 AiCommander expands further).
    let _ = mcp.call_tool(
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 1000 }),
    )?;

    let state2 = mcp.call_tool(
        "inspect_state",
        &json!({ "match_id": match_id, "team": 0, "respect_fog": true }),
    )?;
    let units2 = state2["units"].as_array().unwrap();
    let team0_tanks: Vec<Value> = units2
        .iter()
        .filter(|u| u["team"] == 0 && u["code_name"] == "core:tank")
        .map(|u| u["id"].clone())
        .collect();
    assert!(
        !team0_tanks.is_empty(),
        "Team 0 land factory must have produced at least 1 core:tank"
    );

    // 8. Issue `set_stance` + `attack_move` (with `policy: "SafeFlank"`) on Team 0's tanks.
    let ordered = mcp.call_tool(
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "set_stance", "player": 0, "units": team0_tanks, "stance": "Aggressive" },
                { "type": "attack_move", "player": 0, "units": team0_tanks, "x": center_x, "y": center_y, "policy": "SafeFlank" }
            ]
        }),
    )?;
    assert_eq!(ordered["queued_count"], 2);

    let _ = mcp.call_tool("step_ticks", &json!({ "match_id": match_id, "ticks": 120 }))?;

    // 9. Omniscient check: verify Team 1 live `AiCommander` opponent ALSO built structures & produced combat units!
    let full_state = mcp.call_tool("inspect_state", &json!({ "match_id": match_id }))?;
    let all_units = full_state["units"].as_array().unwrap();
    let team1_structures = all_units
        .iter()
        .filter(|u| u["team"] == 1 && u["is_structure"] == true)
        .count();
    let team1_mobile = all_units
        .iter()
        .filter(|u| u["team"] == 1 && u["is_structure"] == false)
        .count();
    assert!(
        team1_structures >= 2,
        "Team 1 AiCommander must build structures beyond starting CC (got {team1_structures})"
    );
    assert!(
        team1_mobile >= 2,
        "Team 1 AiCommander must produce mobile units beyond starting builder (got {team1_mobile})"
    );

    // 10. `verify_replay(match_id)` MUST pass 100% bit-identically including all AiCommander AI commands!
    let verified = mcp.call_tool("verify_replay", &json!({ "match_id": match_id }))?;
    assert_eq!(
        verified["passed"], true,
        "verify_replay(match_id) failed after live AiCommander AI match: {verified}"
    );
    assert!(verified["desync"].is_null());

    mcp.shutdown()
}

fn copy_mod_tree(source: &Path, dest: &Path) -> TestResult {
    fs::create_dir_all(dest)?;
    for entry in fs::read_dir(source)? {
        let entry = entry?;
        let target = dest.join(entry.file_name());
        if entry.file_type()?.is_dir() {
            copy_mod_tree(&entry.path(), &target)?;
        } else {
            fs::copy(entry.path(), target)?;
        }
    }
    Ok(())
}

fn scripted_core(tag: &str, script: &str) -> TestResult<PathBuf> {
    let dir = std::env::temp_dir().join(format!("rw_outcome_{tag}_{}", std::process::id()));
    let core = dir.join("core");
    copy_mod_tree(&repo_root().join("mods/core"), &core)?;
    let mut file = fs::OpenOptions::new()
        .append(true)
        .open(core.join("scripts/core_abilities.luau"))?;
    writeln!(file, "\nrw.on_tick(1, function(ctx, event)\n{script}\nend)")?;
    Ok(dir)
}

const REMOVE_TEAM: &str = r"
if event.tick == 10 then
    for _, u in ipairs(ctx:units_in_radius(60, 60, 260, {team=1})) do
        ctx:destroy_unit(u)
    end
end";

fn check_outcome(
    mcp: &mut McpHarness,
    step: &Value,
    tick: u64,
    winner: Option<u8>,
    draw: bool,
) -> TestResult<Value> {
    let state = mcp.call_tool("inspect_state", &json!({"match_id":step["match_id"]}))?;
    for result in [step, &state] {
        assert_eq!(result["tick"], tick);
        assert_eq!(result.get("winner"), Some(&json!(winner)));
        assert_eq!(result.get("winner_team"), Some(&json!(winner)));
        assert_eq!(result["is_draw"], draw);
    }
    assert_eq!(step["events"].get("winner_team"), Some(&json!(winner)));
    assert_eq!(step["events"]["is_draw"], draw);
    Ok(state)
}

#[test]
fn mcp_temporary_elimination_never_becomes_a_result() -> TestResult {
    let mods = scripted_core(
        "reinforce",
        &format!(
            r#"{REMOVE_TEAM}
        if event.tick == 15 then ctx:spawn_unit("core:builder", 1, 50, 50) end"#
        ),
    )?;
    let mut mcp = McpHarness::spawn()?;
    mcp.initialize()?;
    for rule in ["Annihilation", "AllFactoriesAndBuilders", "CustomScript"] {
        for stop in [true, false] {
            let created = mcp.call_tool(
                "create_match",
                &json!({
                    "mods_dir":mods, "map_id":"central_atoll", "seed":4741, "team_count":2,
                    "game_mode":"standard_skirmish", "starting_units":"default",
                    "enable_ai_opponents":false, "win_condition":rule
                }),
            )?;
            let id = &created["match_id"];
            let mut tick = created["tick"].as_u64().ok_or("missing tick")?;
            let targets: &[u64] = if stop {
                &[10, 90]
            } else {
                &[10, 11, 16, 64, 90]
            };
            for &target in targets {
                let step = mcp.call_tool(
                    "step_ticks",
                    &json!({
                        "match_id":id, "ticks":target-tick, "stop_on_winner":stop
                    }),
                )?;
                let state = check_outcome(&mut mcp, &step, target, None, false)?;
                assert_eq!(step["stopped_early"], false);
                assert_eq!(state["win_condition"], rule);
                let team: Vec<_> = state["units"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .filter(|u| u["team"] == 1)
                    .collect();
                match target {
                    10 => assert_eq!(team.len(), 2),
                    11 => assert_eq!(team.len(), 0),
                    _ => {
                        assert_eq!(team.len(), 1);
                        assert_eq!(team[0]["code_name"], "core:builder");
                    }
                }
                tick = target;
            }
        }
    }
    mcp.shutdown()?;
    fs::remove_dir_all(mods)?;
    Ok(())
}

#[test]
fn mcp_authoritative_outcomes_include_observers_and_draws() -> TestResult {
    let mut mcp = McpHarness::spawn()?;
    mcp.initialize()?;
    for (rule, script, tick, winner, draw) in [
        ("Annihilation", REMOVE_TEAM, 64, Some(0), false),
        ("AllFactoriesAndBuilders", REMOVE_TEAM, 64, Some(0), false),
        ("CustomScript", REMOVE_TEAM, 90, None, false),
        (
            "CustomScript",
            "if event.tick == 12 then ctx:set_winner(1) end",
            13,
            Some(1),
            false,
        ),
        (
            "CustomScript",
            "if event.tick == 12 then ctx:set_draw() end",
            13,
            None,
            true,
        ),
        (
            "Annihilation",
            r"if event.tick == 10 then
            for _, u in ipairs(ctx:units_in_radius(60, 60, 260)) do ctx:destroy_unit(u) end
        end",
            64,
            None,
            true,
        ),
    ] {
        let mods = scripted_core("terminal", script)?;
        let created = mcp.call_tool(
            "create_match",
            &json!({
                "mods_dir":mods, "map_id":"central_atoll", "seed":4741, "team_count":3,
                "spectators":[2], "enable_ai_opponents":false, "win_condition":rule
            }),
        )?;
        let id = &created["match_id"];
        let start = created["tick"].as_u64().ok_or("missing tick")?;
        let step = mcp.call_tool(
            "step_ticks",
            &json!({
                "match_id":id, "ticks":90-start, "stop_on_winner":true, "perspective_team":2
            }),
        )?;
        check_outcome(&mut mcp, &step, tick, winner, draw)?;
        assert_eq!(step["stopped_early"], tick < 90);
        let observer = mcp.call_tool(
            "inspect_state",
            &json!({
                "match_id":id, "perspective_team":2, "respect_fog":true
            }),
        )?;
        assert_eq!(observer["players"][0]["name"], "Spectator-2");
        assert_eq!(observer.get("winner_team"), Some(&json!(winner)));
        assert_eq!(observer["is_draw"], draw);
        if tick < 90 {
            let again = mcp.call_tool("step_ticks", &json!({"match_id":id, "ticks":5}))?;
            assert_eq!(again["ticks_advanced"], 0);
            check_outcome(&mut mcp, &again, tick, winner, draw)?;
        }
        fs::remove_dir_all(mods)?;
    }
    mcp.shutdown()
}

#[test]
fn mcp_regression_shorthands_and_stop_on_winner() -> TestResult {
    let mut mcp = McpHarness::spawn()?;
    mcp.initialize()?;

    let created = mcp.call_tool(
        "create_match",
        &json!({ "seed": 5150, "test_flat_map": true, "map_id": "shorthand_arena", "starting_credits": 20000 }),
    )?;
    let match_id = created["match_id"].as_str().unwrap().to_owned();
    let _ = mcp.call_tool("step_ticks", &json!({ "match_id": match_id, "ticks": 2 }))?;

    // Exercise movement/formation/patrol/guard/stance/surrender shorthands + stop_on_winner,
    // verifying actual simulation state effects rather than acceptance counts alone.
    let issued_move = mcp.call_tool(
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "move_squad", "player": 0, "units": [{ "index": 1 }], "x": 14.5, "y": 10.5, "formation": "SpreadAntiSplash", "policy": "HoldStay" },
                { "type": "patrol", "player": 0, "units": [{ "index": 1 }], "x": 16.5, "y": 12.5, "queued": true },
                { "type": "set_stance", "player": 0, "units": [{ "index": 1 }], "stance": "Defensive" }
            ]
        }),
    )?;
    assert_eq!(issued_move["queued_count"], 3);
    let _ = mcp.call_tool("step_ticks", &json!({ "match_id": match_id, "ticks": 1 }))?;
    let mid_state = mcp.call_tool(
        "inspect_state",
        &json!({ "match_id": match_id, "respect_fog": false }),
    )?;
    let unit1 = mid_state["units"]
        .as_array()
        .unwrap()
        .iter()
        .find(|u| u["id"]["index"] == 1)
        .expect("unit 1 present");
    assert_eq!(unit1["stance"], "Defensive");
    assert_eq!(unit1["active_order"], "Move");
    assert_eq!(unit1["order_queue_len"], 1);

    let issued_guard = mcp.call_tool(
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "guard", "player": 0, "units": [{ "index": 1 }], "target": { "index": 0 } },
                { "type": "surrender", "tick": 6, "player": 1 }
            ]
        }),
    )?;
    assert_eq!(issued_guard["queued_count"], 2);

    // Stepping 300 ticks with `stop_on_winner: true` MUST stop early right after tick 6 surrender!
    let stepped = mcp.call_tool(
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 300, "stop_on_winner": true }),
    )?;
    check_outcome(&mut mcp, &stepped, 7, Some(0), false)?;
    assert_eq!(stepped["stopped_early"], true);
    assert_eq!(stepped["ticks_advanced"], 3);
    let post_state = mcp.call_tool(
        "inspect_state",
        &json!({ "match_id": match_id, "respect_fog": false }),
    )?;
    let unit1_after = post_state["units"]
        .as_array()
        .unwrap()
        .iter()
        .find(|u| u["id"]["index"] == 1)
        .expect("unit 1 present after guard");
    assert_eq!(unit1_after["active_order"], "Guard");

    let rep = mcp.call_tool("verify_replay", &json!({ "match_id": match_id }))?;
    assert_eq!(rep["passed"], true);
    assert!(rep["desync"].is_null());

    mcp.shutdown()
}

#[test]
fn mcp_regression_queued_repair_and_reclaim_preserve_active_move_and_replay() -> TestResult {
    let mut mcp = McpHarness::spawn()?;
    mcp.initialize()?;

    let created = mcp.call_tool(
        "create_match",
        &json!({ "seed": 4848, "test_flat_map": true, "map_id": "queued_repair_reclaim_arena" }),
    )?;
    let match_id = created["match_id"].as_str().unwrap().to_owned();
    let _ = mcp.call_tool("step_ticks", &json!({ "match_id": match_id, "ticks": 2 }))?;

    // Issue Move followed by queued Repair AND queued Reclaim on builder (index 1, gen 1).
    let issued = mcp.call_tool(
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "move", "player": 0, "units": [{ "index": 1 }], "x": 30.5, "y": 30.5 },
                { "type": "repair", "player": 0, "units": [{ "index": 1 }], "target": { "index": 0 }, "queued": true },
                { "type": "reclaim", "player": 0, "units": [{ "index": 1 }], "tile_x": 14, "tile_y": 10, "queued": true }
            ]
        }),
    )?;
    assert_eq!(issued["queued_count"], 3);

    let _ = mcp.call_tool("step_ticks", &json!({ "match_id": match_id, "ticks": 5 }))?;

    let state = mcp.call_tool("inspect_state", &json!({ "match_id": match_id }))?;
    let builder = state["units"]
        .as_array()
        .unwrap()
        .iter()
        .find(|u| u["id"]["index"] == 1 && u["id"]["generation"] == 1)
        .expect("builder unit index=1, generation=1 must exist");
    assert_eq!(
        builder["active_order"], "Move",
        "queued repair/reclaim MUST NOT overwrite active Move order: {builder}"
    );
    assert_eq!(
        builder["order_queue_len"], 2,
        "queued repair and reclaim MUST both be appended to order_queue: {builder}"
    );

    let rep = mcp.call_tool("verify_replay", &json!({ "match_id": match_id }))?;
    assert_eq!(rep["passed"], true);
    assert!(rep["desync"].is_null());

    mcp.shutdown()
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies ai_difficulty validation, 370% vs 40% RW income scaling, exact is_due_at cadence firing, and 100% bit-identical replay"
)]
fn mcp_regression_ai_difficulty_income_cadence_and_replay() -> TestResult {
    let mut mcp = McpHarness::spawn()?;
    mcp.initialize()?;

    // 1. Invalid `ai_difficulty` values MUST return JSON-RPC -32602.
    mcp.expect_error(
        "create_match",
        &json!({ "seed": 1, "enable_ai_opponents": true, "ai_difficulty": "Nightmare" }),
        -32602,
    )?;
    mcp.expect_error(
        "create_match",
        &json!({ "seed": 1, "ai_difficulty": "" }),
        -32602,
    )?;
    mcp.expect_error(
        "create_match",
        &json!({ "seed": 1, "ai_difficulty": 99 }),
        -32602,
    )?;

    // 2. Default difficulty ("Medium") and snake_case / spaced aliases parse cleanly.
    let default_m = mcp.call_tool(
        "create_match",
        &json!({ "seed": 100, "test_flat_map": true, "map_id": "diff_alias_default", "spawn_starting_units": false }),
    )?;
    assert_eq!(default_m["ai_difficulty"], "Medium");

    let snake_ve = mcp.call_tool(
        "create_match",
        &json!({ "seed": 101, "test_flat_map": true, "map_id": "diff_alias_snake", "ai_difficulty": "very_easy", "spawn_starting_units": false }),
    )?;
    assert_eq!(snake_ve["ai_difficulty"], "Very Easy");

    let spaced_vh = mcp.call_tool(
        "create_match",
        &json!({ "seed": 102, "test_flat_map": true, "map_id": "diff_alias_spaced", "ai_difficulty": "Very Hard", "spawn_starting_units": false }),
    )?;
    assert_eq!(spaced_vh["ai_difficulty"], "Very Hard");

    // 3. Impossible (370%) vs VeryEasy (40%) on real `dual_ridge` with identical seed:
    //    40-tick cycle (1.5x/s): Human Team 0 stays at 100% (27/s from starting CC),
    //    while AI Team 1 scales to 99/s (18 * 370 * 3 / 200) vs 10/s (18 * 40 * 3 / 200).
    let created_imp = mcp.call_tool(
        "create_match",
        &json!({
            "seed": 4242,
            "map_id": "dual_ridge",
            "starting_credits": 4000,
            "enable_ai_opponents": true,
            "ai_difficulty": "Impossible",
            "human_teams": [0]
        }),
    )?;
    assert_eq!(created_imp["ai_difficulty"], "Impossible");
    let imp_id = created_imp["match_id"].as_str().unwrap().to_owned();

    let created_ve = mcp.call_tool(
        "create_match",
        &json!({
            "seed": 4242,
            "map_id": "dual_ridge",
            "starting_credits": 4000,
            "enable_ai_opponents": true,
            "ai_difficulty": "VeryEasy",
            "human_teams": [0]
        }),
    )?;
    assert_eq!(created_ve["ai_difficulty"], "Very Easy");
    let ve_id = created_ve["match_id"].as_str().unwrap().to_owned();

    // Advance 2 ticks so Tick 0 starting forces spawn and Tick 1 runs initial AI turn.
    let _ = mcp.call_tool("step_ticks", &json!({ "match_id": imp_id, "ticks": 2 }))?;
    let _ = mcp.call_tool("step_ticks", &json!({ "match_id": ve_id, "ticks": 2 }))?;

    let imp_state_early = mcp.call_tool("inspect_state", &json!({ "match_id": imp_id }))?;
    let ve_state_early = mcp.call_tool("inspect_state", &json!({ "match_id": ve_id }))?;

    // Human Team 0 stays at 100% parity (27/s = 18 * 1.5x/s) in both matches.
    assert_eq!(imp_state_early["economy"][0]["income_per_sec"], 27);
    assert_eq!(ve_state_early["economy"][0]["income_per_sec"], 27);
    // AI Team 1: 18 * 370 * 3 / 200 = 99/s on Impossible vs 18 * 40 * 3 / 200 = 10/s on VeryEasy!
    assert_eq!(imp_state_early["economy"][1]["income_per_sec"], 99);
    assert_eq!(ve_state_early["economy"][1]["income_per_sec"], 10);

    // Advance 1,800 ticks (30s sim time) and confirm Impossible massively outpaces VeryEasy
    // while both replays verify 100% bit-identically.
    let _ = mcp.call_tool("step_ticks", &json!({ "match_id": imp_id, "ticks": 1800 }))?;
    let _ = mcp.call_tool("step_ticks", &json!({ "match_id": ve_id, "ticks": 1800 }))?;

    let imp_state_late = mcp.call_tool("inspect_state", &json!({ "match_id": imp_id }))?;
    let ve_state_late = mcp.call_tool("inspect_state", &json!({ "match_id": ve_id }))?;
    let imp_income = imp_state_late["economy"][1]["income_per_sec"]
        .as_i64()
        .unwrap();
    let ve_income = ve_state_late["economy"][1]["income_per_sec"]
        .as_i64()
        .unwrap();
    assert!(
        imp_income >= ve_income * 5,
        "Impossible AI income ({imp_income}/s) must vastly exceed VeryEasy ({ve_income}/s)"
    );

    let imp_replay = mcp.call_tool("verify_replay", &json!({ "match_id": imp_id }))?;
    assert_eq!(
        imp_replay["passed"], true,
        "Impossible AI match verify_replay failed: {imp_replay}"
    );
    assert!(imp_replay["desync"].is_null());

    let ve_replay = mcp.call_tool("verify_replay", &json!({ "match_id": ve_id }))?;
    assert_eq!(
        ve_replay["passed"], true,
        "VeryEasy AI match verify_replay failed: {ve_replay}"
    );
    assert!(ve_replay["desync"].is_null());

    // 4. Exact `is_due_at` cadence verification (catches the old `% 15` bug that skipped
    //    Impossible's 24-tick tactics firing on Tick 25 and Medium's 72-tick firing on Tick 73!).
    for (diff_arg, expected_tactics_tick) in [("Impossible", 25_u64), ("Medium", 73_u64)] {
        let cadence_match = mcp.call_tool(
            "create_match",
            &json!({
                "seed": 7777,
                "test_flat_map": true, "map_id": "cadence_flat_arena",
                "starting_credits": 4000,
                "enable_ai_opponents": true,
                "ai_difficulty": diff_arg,
                "human_teams": [0]
            }),
        )?;
        let cid = cadence_match["match_id"].as_str().unwrap().to_owned();

        // Starting forces already materialized on Tick 0 during create_match (now at Tick 1);
        // step 1 tick so the initial AI turn runs on Tick 1 and advances to Tick 2.
        let _ = mcp.call_tool("step_ticks", &json!({ "match_id": cid, "ticks": 1 }))?;

        // Spawn an idle Team 1 tank near Team 1's CC (54.5, 54.5) and an unarmed Team 0 builder
        // 17 tiles away (inside CC 20-tile sight range & 24-tile home defense radius, outside 14-tile CC gun).
        let _ = mcp.call_tool(
            "issue_commands",
            &json!({
                "match_id": cid,
                "commands": [
                    { "type": "sandbox_spawn_unit", "tick": 2, "team": 1, "unit_type": "tank", "x": 52.5, "y": 54.5, "count": 1 },
                    { "type": "sandbox_spawn_unit", "tick": 2, "team": 0, "unit_type": "builder", "x": 37.5, "y": 54.5, "count": 1 }
                ]
            }),
        )?;

        // Advance right up to `expected_tactics_tick` (ticks `2..expected_tactics_tick`).
        // The commander MUST NOT have fired Loop 2 early, so the tank is still Idle.
        let pre_steps = expected_tactics_tick - 2;
        let _ = mcp.call_tool(
            "step_ticks",
            &json!({ "match_id": cid, "ticks": pre_steps }),
        )?;
        let before = mcp.call_tool("inspect_state", &json!({ "match_id": cid }))?;
        assert_eq!(before["tick"], expected_tactics_tick);
        let tank_before = before["units"]
            .as_array()
            .unwrap()
            .iter()
            .find(|u| u["team"] == 1 && u["code_name"] == "core:tank")
            .expect("spawned Team 1 tank must exist before cadence tick");
        assert_eq!(
            tank_before["active_order"], "Idle",
            "{diff_arg} tank should still be Idle before exact cadence tick {expected_tactics_tick}: {tank_before}"
        );

        // Advance 1 single tick (executing `expected_tactics_tick`): `is_due_at` MUST fire NOW!
        let _ = mcp.call_tool("step_ticks", &json!({ "match_id": cid, "ticks": 1 }))?;
        let after = mcp.call_tool("inspect_state", &json!({ "match_id": cid }))?;
        assert_eq!(after["tick"], expected_tactics_tick + 1);
        let tank_after = after["units"]
            .as_array()
            .unwrap()
            .iter()
            .find(|u| u["team"] == 1 && u["code_name"] == "core:tank")
            .expect("spawned Team 1 tank must exist after cadence tick");
        assert_ne!(
            tank_after["active_order"], "Idle",
            "{diff_arg} Loop 2 MUST fire on exact cadence tick {expected_tactics_tick} (not skipped by %15): {tank_after}"
        );

        let cadence_rep = mcp.call_tool("verify_replay", &json!({ "match_id": cid }))?;
        assert_eq!(
            cadence_rep["passed"], true,
            "{diff_arg} cadence test verify_replay failed: {cadence_rep}"
        );
        assert!(cadence_rep["desync"].is_null());
    }

    mcp.shutdown()
}

fn populate_temp_mod_dir(dir: &Path) -> TestResult {
    let mod_root = dir.join("test_cyber");
    fs::create_dir_all(mod_root.join("data/units"))?;
    fs::create_dir_all(mod_root.join("data/weapons"))?;
    fs::create_dir_all(mod_root.join("scripts"))?;

    fs::write(
        mod_root.join("mod.toml"),
        r#"
id = "test_cyber"
name = "Test Cyber Mod"
version = "0.1.0"
entry_luau = "scripts/init.luau"
"#,
    )?;
    fs::write(
        mod_root.join("data/weapons/pulse.toml"),
        r#"
[[weapons]]
code_name = "pulse_cannon"
kind = "Ballistic"
damage = 30
range = 14.0
reload_seconds = 1.0
projectile_speed = 28.0
can_target_domains = ["Land", "Hover"]
"#,
    )?;
    fs::write(
        mod_root.join("data/units/tank.toml"),
        r#"
[[units]]
code_name = "command_center"
display_name = "Command Center"
move_domain = "Land"
max_hp = 4000
cost_credits = 5000
build_time_seconds = 30.0
move_speed = 0.0
radius = 1.5
sight_range = 16.0
weapons = ["test_cyber:pulse_cannon"]

[[units]]
code_name = "builder"
display_name = "Builder"
move_domain = "Land"
max_hp = 200
cost_credits = 400
build_time_seconds = 6.0
move_speed = 3.5
radius = 0.5
sight_range = 12.0
"#,
    )?;
    fs::write(
        mod_root.join("scripts/init.luau"),
        r"
rw.state.ticks_seen = 0
rw.on_tick(30, function(ctx, ev)
    rw.state.ticks_seen = (rw.state.ticks_seen or 0) + 1
end)
",
    )?;
    Ok(())
}

fn populate_temp_tmx_dir(dir: &Path) -> TestResult {
    fs::create_dir_all(dir)?;
    let w = 24_usize;
    let h = 24_usize;
    let mut rows = Vec::with_capacity(h);
    for y in 0..h {
        let mut cols = Vec::with_capacity(w);
        for x in 0..w {
            let gid = if (x == 4 || x == 20) && (y == 10 || y == 14) {
                9
            } else {
                1
            };
            cols.push(gid.to_string());
        }
        rows.push(cols.join(","));
    }
    let csv = rows.join(",\n");
    let xml = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<map version="1.10" orientation="orthogonal" renderorder="right-down" width="{w}" height="{h}" tilewidth="20" tileheight="20">
  <properties>
    <property name="id" value="mcp_arena"/>
    <property name="name" value="MCP Arena"/>
    <property name="biome" value="NeonRidge"/>
    <property name="max_players" type="int" value="2"/>
    <property name="symmetry_check" value="mirror_x_pairs"/>
    <property name="team_layout" value="1v1"/>
    <property name="naval_capable" type="bool" value="false"/>
  </properties>
  <layer id="1" name="terrain" width="{w}" height="{h}">
    <data encoding="csv">
{csv}
    </data>
  </layer>
  <objectgroup id="2" name="spawns">
    <object id="1" name="spawn_1" x="120" y="240">
      <properties>
        <property name="slot" type="int" value="1"/>
        <property name="team" type="int" value="1"/>
      </properties>
    </object>
    <object id="2" name="spawn_2" x="360" y="240">
      <properties>
        <property name="slot" type="int" value="2"/>
        <property name="team" type="int" value="2"/>
      </properties>
    </object>
  </objectgroup>
  <objectgroup id="3" name="resources">
    <object id="3" name="res_1" x="80" y="200"><properties><property name="tier" value="natural"/></properties></object>
    <object id="4" name="res_2" x="80" y="280"><properties><property name="tier" value="natural"/></properties></object>
    <object id="5" name="res_3" x="400" y="200"><properties><property name="tier" value="natural"/></properties></object>
    <object id="6" name="res_4" x="400" y="280"><properties><property name="tier" value="natural"/></properties></object>
  </objectgroup>
</map>
"#
    );
    fs::write(dir.join("mcp_arena.tmx"), xml)?;
    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies fair fog redaction of visible enemy land_factory_t1, nuke_launcher, anti_nuke_defense, dropship, and moving tanks while preserving full friendly details"
)]
fn mcp_regression_respect_fog_redacts_visible_enemy_private_internals() -> TestResult {
    let root = repo_root();
    let mut mcp = McpHarness::spawn()?;
    mcp.initialize()?;

    let created = mcp.call_tool(
        "create_match",
        &json!({
            "seed": 8080,
            "test_flat_map": true, "map_id": "fog_redaction_arena",
            "mods_dir": root.join("mods").to_str().unwrap(),
            "fog_of_war": true,
            "nukes_enabled": true,
            "starting_credits": 100_000,
            "spawn_starting_units": false
        }),
    )?;
    let match_id = created["match_id"].as_str().unwrap().to_owned();

    // Spawn mirrored Team 0 (friendly) and Team 1 (visible enemy) forces well inside Team 0's
    // Command Center vision radius so every Team 1 unit is strictly Visible under fog-of-war.
    let _ = mcp.call_tool(
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "sandbox_spawn_unit", "tick": 0, "team": 0, "unit_type": "command_center", "x": 20.5, "y": 20.5, "count": 1 },
                { "type": "sandbox_spawn_unit", "tick": 0, "team": 0, "unit_type": "land_factory_t1", "x": 16.5, "y": 22.5, "count": 1 },
                { "type": "sandbox_spawn_unit", "tick": 0, "team": 0, "unit_type": "nuke_launcher", "x": 16.5, "y": 18.5, "count": 1 },
                { "type": "sandbox_spawn_unit", "tick": 0, "team": 0, "unit_type": "anti_nuke_defense", "x": 16.5, "y": 14.5, "count": 1 },
                { "type": "sandbox_spawn_unit", "tick": 0, "team": 0, "unit_type": "dropship", "x": 18.5, "y": 26.5, "count": 1 },
                { "type": "sandbox_spawn_unit", "tick": 0, "team": 0, "unit_type": "tank", "x": 18.5, "y": 27.5, "count": 1 },
                { "type": "sandbox_spawn_unit", "tick": 0, "team": 0, "unit_type": "tank", "x": 14.5, "y": 24.5, "count": 1 },

                { "type": "sandbox_spawn_unit", "tick": 0, "team": 1, "unit_type": "land_factory_t1", "x": 26.5, "y": 22.5, "count": 1 },
                { "type": "sandbox_spawn_unit", "tick": 0, "team": 1, "unit_type": "nuke_launcher", "x": 26.5, "y": 18.5, "count": 1 },
                { "type": "sandbox_spawn_unit", "tick": 0, "team": 1, "unit_type": "anti_nuke_defense", "x": 26.5, "y": 14.5, "count": 1 },
                { "type": "sandbox_spawn_unit", "tick": 0, "team": 1, "unit_type": "dropship", "x": 24.5, "y": 26.5, "count": 1 },
                { "type": "sandbox_spawn_unit", "tick": 0, "team": 1, "unit_type": "tank", "x": 24.5, "y": 27.5, "count": 1 },
                { "type": "sandbox_spawn_unit", "tick": 0, "team": 1, "unit_type": "tank", "x": 28.5, "y": 24.5, "count": 1 }
            ]
        }),
    )?;
    let _ = mcp.call_tool("step_ticks", &json!({ "match_id": match_id, "ticks": 2 }))?;

    let initial = mcp.call_tool("inspect_state", &json!({ "match_id": match_id }))?;
    let init_units = initial["units"].as_array().unwrap();
    let find_id = |team: i64, code: &str| -> Value {
        init_units
            .iter()
            .find(|u| u["team"] == team && u["code_name"] == code)
            .unwrap_or_else(|| panic!("missing team {team} {code}"))["id"]
            .clone()
    };
    let find_tanks = |team: i64| -> Vec<Value> {
        init_units
            .iter()
            .filter(|u| u["team"] == team && u["code_name"] == "core:tank")
            .map(|u| u["id"].clone())
            .collect()
    };

    let team0_all: Vec<Value> = init_units
        .iter()
        .filter(|u| u["team"] == 0)
        .map(|u| u["id"].clone())
        .collect();
    let team1_all: Vec<Value> = init_units
        .iter()
        .filter(|u| u["team"] == 1)
        .map(|u| u["id"].clone())
        .collect();

    let t0_fac = find_id(0, "core:land_factory_t1");
    let t0_nuke = find_id(0, "core:nuke_launcher");
    let t0_anti = find_id(0, "core:anti_nuke_defense");
    let t0_drop = find_id(0, "core:dropship");
    let t0_tanks = find_tanks(0);
    let (t0_cargo_tank, t0_mover_tank) = (t0_tanks[0].clone(), t0_tanks[1].clone());

    let t1_fac = find_id(1, "core:land_factory_t1");
    let t1_nuke = find_id(1, "core:nuke_launcher");
    let t1_anti = find_id(1, "core:anti_nuke_defense");
    let t1_drop = find_id(1, "core:dropship");
    let t1_tanks = find_tanks(1);
    let (t1_cargo_tank, t1_mover_tank) = (t1_tanks[0].clone(), t1_tanks[1].clone());

    // Put both teams on HoldFire, start building a nuke + anti-nuke, and load dropships.
    let _ = mcp.call_tool(
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "set_stance", "player": 0, "units": team0_all, "stance": "HoldFire" },
                { "type": "set_stance", "player": 1, "units": team1_all, "stance": "HoldFire" },
                { "type": "queue_nuke", "player": 0, "silo": t0_nuke, "count": 1 },
                { "type": "queue_anti_nuke", "player": 0, "launcher": t0_anti, "count": 1 },
                { "type": "load_transport", "player": 0, "transport": t0_drop, "units": [t0_cargo_tank] },
                { "type": "queue_nuke", "player": 1, "silo": t1_nuke, "count": 1 },
                { "type": "queue_anti_nuke", "player": 1, "launcher": t1_anti, "count": 1 },
                { "type": "load_transport", "player": 1, "transport": t1_drop, "units": [t1_cargo_tank] }
            ]
        }),
    )?;

    // Advance 3,350 ticks so nuke (3,330t), anti-nuke (900t), and dropship boarding complete.
    let _ = mcp.call_tool(
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 3350 }),
    )?;

    // Queue fresh factory production + rally points + chained tank move orders on BOTH teams.
    let _ = mcp.call_tool(
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "set_rally", "player": 0, "factory": t0_fac, "x": 14.5, "y": 26.5 },
                { "type": "queue_unit", "player": 0, "factory": t0_fac, "unit_type": "tank", "count": 2 },
                { "type": "move", "player": 0, "units": [t0_mover_tank], "x": 14.5, "y": 16.5 },
                { "type": "move", "player": 0, "units": [t0_mover_tank], "x": 14.5, "y": 24.5, "queued": true },

                { "type": "set_rally", "player": 1, "factory": t1_fac, "x": 28.5, "y": 26.5 },
                { "type": "queue_unit", "player": 1, "factory": t1_fac, "unit_type": "tank", "count": 2 },
                { "type": "move", "player": 1, "units": [t1_mover_tank], "x": 28.5, "y": 16.5 },
                { "type": "move", "player": 1, "units": [t1_mover_tank], "x": 28.5, "y": 24.5, "queued": true }
            ]
        }),
    )?;
    let _ = mcp.call_tool("step_ticks", &json!({ "match_id": match_id, "ticks": 10 }))?;

    let find_by_id = |units: &[Value], id: &Value| -> Value {
        units
            .iter()
            .find(|u| &u["id"] == id)
            .unwrap_or_else(|| panic!("unit {id} missing from inspect_state"))
            .clone()
    };

    // 1. Omniscient mode (`respect_fog: false`): enemy private internals ARE present.
    let omni = mcp.call_tool(
        "inspect_state",
        &json!({ "match_id": match_id, "respect_fog": false }),
    )?;
    let omni_units = omni["units"].as_array().unwrap();
    let omni_t1_fac = find_by_id(omni_units, &t1_fac);
    assert!(
        !omni_t1_fac["production_queue"]
            .as_array()
            .unwrap()
            .is_empty(),
        "omniscient enemy factory must show queued production: {omni_t1_fac}"
    );
    assert!(omni_t1_fac["rally_point"].is_object());
    assert_eq!(omni_t1_fac["is_idle"], false);
    let omni_t1_nuke = find_by_id(omni_units, &t1_nuke);
    assert_eq!(omni_t1_nuke["nuke_count"], 1);
    assert!(
        omni_t1_nuke["ready_abilities"]
            .as_array()
            .unwrap()
            .contains(&json!("core:launch_nuke"))
    );
    let omni_t1_anti = find_by_id(omni_units, &t1_anti);
    assert_eq!(omni_t1_anti["anti_nuke_count"], 1);
    let omni_t1_drop = find_by_id(omni_units, &t1_drop);
    assert_eq!(omni_t1_drop["cargo_count"], 1);
    let omni_t1_mover = find_by_id(omni_units, &t1_mover_tank);
    assert_eq!(omni_t1_mover["active_order"], "Move");
    assert_eq!(omni_t1_mover["order_queue_len"], 1);
    assert_eq!(omni_t1_mover["is_idle"], false);

    // 2. Fair fog mode (`respect_fog: true, team: 0`): visible enemies redact ALL private internals,
    //    while friendly Team 0 units keep full details!
    let fog_state = mcp.call_tool(
        "inspect_state",
        &json!({ "match_id": match_id, "team": 0, "respect_fog": true }),
    )?;
    let fog_units = fog_state["units"].as_array().unwrap();

    for enemy_id in [&t1_fac, &t1_nuke, &t1_anti, &t1_drop, &t1_mover_tank] {
        let eu = find_by_id(fog_units, enemy_id);
        assert_eq!(eu["team"], 1);
        assert!(eu["hp"].as_i64().unwrap() > 0);
        assert_eq!(
            eu["production_queue"],
            json!([]),
            "enemy production_queue leaked under respect_fog: {eu}"
        );
        assert!(
            eu["rally_point"].is_null(),
            "enemy rally_point leaked under respect_fog: {eu}"
        );
        assert_eq!(
            eu["nuke_count"], 0,
            "enemy nuke_count leaked under respect_fog: {eu}"
        );
        assert_eq!(
            eu["anti_nuke_count"], 0,
            "enemy anti_nuke_count leaked under respect_fog: {eu}"
        );
        assert_eq!(
            eu["cargo_count"], 0,
            "enemy cargo_count leaked under respect_fog: {eu}"
        );
        assert_eq!(
            eu["order_queue_len"], 0,
            "enemy order_queue_len leaked under respect_fog: {eu}"
        );
        assert!(
            eu["active_order"].is_null(),
            "enemy active_order leaked under respect_fog: {eu}"
        );
        assert!(
            eu["is_idle"].is_null(),
            "enemy is_idle leaked under respect_fog: {eu}"
        );
        assert!(eu["owner"].is_null());
        assert_eq!(eu["controllable_by"], json!([]));
        assert_eq!(eu["off_cooldown_abilities"], json!([]));
        assert_eq!(
            eu["ready_abilities"],
            json!([]),
            "enemy ready_abilities leaked under respect_fog: {eu}"
        );
    }
    assert!(
        find_by_id(fog_units, &t1_drop)["cargo_capacity"]
            .as_u64()
            .unwrap()
            > 0,
        "public static cargo_capacity should remain readable on visible enemy dropship"
    );

    // Enemy squads under respect_fog MUST NOT leak internal active_order_id.
    let omni_enemy_squads_with_order = omni["squads"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|sq| sq["team"] == 1 && sq["active_order_id"].is_number())
        .count();
    assert!(
        omni_enemy_squads_with_order >= 1,
        "omniscient state must have at least one team 1 squad with active_order_id: {}",
        omni["squads"]
    );
    let mut saw_enemy_squad = false;
    for sq in fog_state["squads"].as_array().unwrap() {
        if sq["team"] == 1 {
            saw_enemy_squad = true;
            assert!(
                sq["active_order_id"].is_null(),
                "enemy squad leaked active_order_id under respect_fog: {sq}"
            );
        }
    }
    assert!(
        saw_enemy_squad,
        "fog_state['squads'] must visit at least one visible team 1 squad (non-vacuous check): {}",
        fog_state["squads"]
    );

    // Friendly Team 0 units MUST still expose full unredacted internals under respect_fog: true!
    let fog_t0_fac = find_by_id(fog_units, &t0_fac);
    assert!(
        !fog_t0_fac["production_queue"]
            .as_array()
            .unwrap()
            .is_empty(),
        "friendly factory must expose production_queue: {fog_t0_fac}"
    );
    assert!(fog_t0_fac["rally_point"].is_object());
    assert_eq!(fog_t0_fac["is_idle"], false);
    let fog_t0_nuke = find_by_id(fog_units, &t0_nuke);
    assert_eq!(fog_t0_nuke["nuke_count"], 1);
    assert!(
        fog_t0_nuke["ready_abilities"]
            .as_array()
            .unwrap()
            .contains(&json!("core:launch_nuke"))
    );
    let fog_t0_anti = find_by_id(fog_units, &t0_anti);
    assert_eq!(fog_t0_anti["anti_nuke_count"], 1);
    let fog_t0_drop = find_by_id(fog_units, &t0_drop);
    assert_eq!(fog_t0_drop["cargo_count"], 1);
    let fog_t0_mover = find_by_id(fog_units, &t0_mover_tank);
    assert_eq!(fog_t0_mover["active_order"], "Move");
    assert_eq!(fog_t0_mover["order_queue_len"], 1);
    assert_eq!(fog_t0_mover["is_idle"], false);

    mcp.shutdown()
}

#[test]
fn standalone_rw_headless_discovers_exe_dir_assets_outside_bundle_cwd() -> TestResult {
    let pid = std::process::id();
    let bundle_dir = std::env::temp_dir().join(format!("rw_standalone_bundle_test_{pid}"));
    let unrelated_cwd = std::env::temp_dir().join(format!("rw_standalone_unrelated_cwd_{pid}"));
    let _ = fs::remove_dir_all(&bundle_dir);
    let _ = fs::remove_dir_all(&unrelated_cwd);
    fs::create_dir_all(&bundle_dir)?;
    fs::create_dir_all(&unrelated_cwd)?;

    populate_temp_mod_dir(&bundle_dir.join("mods"))?;
    populate_temp_tmx_dir(&bundle_dir.join("maps"))?;

    let src_bin = Path::new(env!("CARGO_BIN_EXE_rw-headless"));
    let dst_bin = bundle_dir.join(format!("rw-headless{}", std::env::consts::EXE_SUFFIX));
    if fs::hard_link(src_bin, &dst_bin).is_err() {
        fs::copy(src_bin, &dst_bin)?;
    }

    // 1. Standalone `--soak` run from an unrelated CWD with RW_MODS_DIR & RW_MAPS_DIR unset
    //    MUST discover `<exe_dir>/mods` and `<exe_dir>/maps`.
    let soak_out = Command::new(&dst_bin)
        .current_dir(&unrelated_cwd)
        .env_remove("RW_MODS_DIR")
        .env_remove("RW_MAPS_DIR")
        .args(["--soak", "--matches", "1", "--ticks", "20", "--seed", "99"])
        .output()?;
    assert!(
        soak_out.status.success(),
        "standalone soak failed: stderr={}",
        String::from_utf8_lossy(&soak_out.stderr)
    );
    let stdout = String::from_utf8_lossy(&soak_out.stdout);
    assert!(
        stdout.contains("mods=1") && stdout.contains("map=mcp_arena"),
        "standalone rw-headless soak failed to discover <exe_dir> assets outside bundle cwd: {stdout}"
    );

    // 2. Standalone stdio MCP run from an unrelated CWD with RW_MODS_DIR & RW_MAPS_DIR unset
    //    MUST discover `<exe_dir>/mods` and `<exe_dir>/maps` in inspect_catalog AND validate_assets.
    let mut mcp = McpHarness::spawn_with_bin(&dst_bin, Some(&unrelated_cwd), true)?;
    mcp.initialize()?;

    let catalog = mcp.call_tool("inspect_catalog", &json!({}))?;
    assert_eq!(catalog["map_count"], 1, "catalog={catalog}");
    assert_eq!(catalog["unit_count"], 2, "catalog={catalog}");
    assert_eq!(catalog["maps"][0]["id"], "mcp_arena");

    let validated = mcp.call_tool("validate_assets", &json!({}))?;
    assert_eq!(validated["valid"], true, "validated={validated}");
    assert_eq!(validated["mods"]["mod_count"], 1);
    assert_eq!(validated["maps"]["map_count"], 1);
    assert_eq!(validated["maps"]["passed_count"], 1);

    mcp.shutdown()?;

    let _ = fs::remove_dir_all(&bundle_dir);
    let _ = fs::remove_dir_all(&unrelated_cwd);
    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end dark-shroud wreck visibility regression test covering Unexplored -> Explored -> dark-shroud wreck creation -> Visible re-acquisition -> replay verification"
)]
fn mcp_regression_active_wrecks_does_not_leak_in_explored_dark_shroud() -> TestResult {
    let root = repo_root();
    let mut mcp = McpHarness::spawn()?;
    mcp.initialize()?;

    let created = mcp.call_tool(
        "create_match",
        &json!({
            "seed": 9120,
            "test_flat_map": true, "map_id": "wreck_dark_shroud_arena",
            "mods_dir": root.join("mods").to_str().unwrap(),
            "fog_of_war": true,
            "spawn_starting_units": false
        }),
    )?;
    let match_id = created["match_id"].as_str().unwrap().to_owned();

    // Spawn Team 0 Command Center at (10.5, 10.5) and a fast Team 0 Interceptor at (38.5, 10.5)
    // (28 tiles away, outside CC 20-tile sight) so tile (38, 10) becomes Explored + Visible.
    let _ = mcp.call_tool(
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "sandbox_spawn_unit", "tick": 0, "team": 0, "unit_type": "command_center", "x": 10.5, "y": 10.5, "count": 1 },
                { "type": "sandbox_spawn_unit", "tick": 0, "team": 0, "unit_type": "interceptor", "x": 38.5, "y": 10.5, "count": 1 }
            ]
        }),
    )?;
    let _ = mcp.call_tool("step_ticks", &json!({ "match_id": match_id, "ticks": 2 }))?;

    let init = mcp.call_tool("inspect_state", &json!({ "match_id": match_id }))?;
    let scout_id = init["units"]
        .as_array()
        .unwrap()
        .iter()
        .find(|u| u["team"] == 0 && u["code_name"] == "core:interceptor")
        .expect("Team 0 interceptor must exist")["id"]
        .clone();

    // Pull the Team 0 interceptor back to (10.5, 10.5) so tile (38, 10) drops into Explored dark shroud.
    let _ = mcp.call_tool(
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "move", "player": 0, "units": [scout_id], "x": 10.5, "y": 10.5 }
            ]
        }),
    )?;
    let _ = mcp.call_tool(
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 900, "stop_on_winner": false }),
    )?;

    // Confirm scout is back near (10.5, 10.5) and tile (38, 10) is Explored (NOT '?' unexplored).
    let map_dark = mcp.call_tool(
        "inspect_map",
        &json!({ "match_id": match_id, "team": 0, "respect_fog": true }),
    )?;
    let row_10 = map_dark["terrain_rows"][10]
        .as_str()
        .expect("row 10 terrain string");
    assert_ne!(
        row_10.as_bytes()[38],
        b'?',
        "tile (38, 10) must be Explored dark shroud (not Unexplored '?')"
    );

    let state_before_fog = mcp.call_tool(
        "inspect_state",
        &json!({ "match_id": match_id, "team": 0, "respect_fog": true }),
    )?;
    assert_eq!(state_before_fog["threat_stats"]["active_wrecks"], 0);

    // Spawn a Team 1 tank inside Team 0's Explored dark shroud at (38.5, 10.5), then destroy it
    // via canonical `ReplayCommand::SandboxDestroyUnit` to create a wreck in dark shroud!
    let _ = mcp.call_tool(
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "sandbox_spawn_unit", "team": 1, "unit_type": "tank", "x": 38.5, "y": 10.5, "count": 1 }
            ]
        }),
    )?;
    let _ = mcp.call_tool("step_ticks", &json!({ "match_id": match_id, "ticks": 2 }))?;

    let omni_pre_kill = mcp.call_tool("inspect_state", &json!({ "match_id": match_id }))?;
    let enemy_tank_raw = omni_pre_kill["units"]
        .as_array()
        .unwrap()
        .iter()
        .find(|u| u["team"] == 1 && u["code_name"] == "core:tank")
        .expect("Team 1 tank must exist in dark shroud");
    let enemy_tank_id = UnitId::new(
        u32::try_from(enemy_tank_raw["id"]["index"].as_u64().unwrap())?,
        u32::try_from(enemy_tank_raw["id"]["generation"].as_u64().unwrap())?,
    );
    let destroy_cmd = ReplayCommand::SandboxDestroyUnit {
        unit: enemy_tank_id,
    };
    let _ = mcp.call_tool(
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [serde_json::to_value(&destroy_cmd)?]
        }),
    )?;
    let _ = mcp.call_tool("step_ticks", &json!({ "match_id": match_id, "ticks": 2 }))?;

    // Omniscient view sees 1 active wreck; Team 0 under `respect_fog: true` MUST still see 0!
    let omni_after_kill = mcp.call_tool("inspect_state", &json!({ "match_id": match_id }))?;
    assert_eq!(
        omni_after_kill["threat_stats"]["active_wrecks"], 1,
        "omniscient inspect_state must see the newly created wreck"
    );
    let fog_after_kill = mcp.call_tool(
        "inspect_state",
        &json!({ "match_id": match_id, "team": 0, "respect_fog": true }),
    )?;
    assert_eq!(
        fog_after_kill["threat_stats"]["active_wrecks"], 0,
        "wreck created in Explored dark shroud MUST NOT increment active_wrecks under respect_fog: {fog_after_kill}"
    );

    // Fly Team 0's interceptor back to (38.5, 10.5) so tile (38, 10) becomes Visible again:
    // now `active_wrecks` under `respect_fog: true` MUST accurately report 1!
    let _ = mcp.call_tool(
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "move", "player": 0, "units": [scout_id], "x": 38.5, "y": 10.5 }
            ]
        }),
    )?;
    let _ = mcp.call_tool(
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 900, "stop_on_winner": false }),
    )?;

    let fog_rescouted = mcp.call_tool(
        "inspect_state",
        &json!({ "match_id": match_id, "team": 0, "respect_fog": true }),
    )?;
    assert_eq!(
        fog_rescouted["threat_stats"]["active_wrecks"], 1,
        "wreck on Visible tile must appear in active_wrecks under respect_fog"
    );

    let rep = mcp.call_tool("verify_replay", &json!({ "match_id": match_id }))?;
    assert_eq!(
        rep["passed"], true,
        "verify_replay failed after dark-shroud SandboxDestroyUnit: {rep}"
    );
    assert!(rep["desync"].is_null());

    mcp.shutdown()
}

#[test]
fn mcp_regression_all_five_sandbox_replay_commands_execute_and_verify() -> TestResult {
    let root = repo_root();
    let mut mcp = McpHarness::spawn()?;
    mcp.initialize()?;

    let created = mcp.call_tool(
        "create_match",
        &json!({
            "seed": 9121,
            "test_flat_map": true, "map_id": "sandbox_five_arena",
            "mods_dir": root.join("mods").to_str().unwrap(),
            "fog_of_war": true,
            "nukes_enabled": true,
            "spawn_starting_units": false
        }),
    )?;
    let match_id = created["match_id"].as_str().unwrap().to_owned();

    let _ = mcp.call_tool(
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "sandbox_spawn_unit", "tick": 0, "team": 0, "unit_type": "tank", "x": 12.5, "y": 12.5, "count": 1 },
                { "type": "sandbox_spawn_unit", "tick": 0, "team": 0, "unit_type": "tank", "x": 16.5, "y": 12.5, "count": 1 },
                { "type": "sandbox_spawn_unit", "tick": 0, "team": 0, "unit_type": "nuke_launcher", "x": 20.5, "y": 12.5, "count": 1 }
            ]
        }),
    )?;
    let _ = mcp.call_tool("step_ticks", &json!({ "match_id": match_id, "ticks": 2 }))?;

    let state0 = mcp.call_tool("inspect_state", &json!({ "match_id": match_id }))?;
    let units0 = state0["units"].as_array().unwrap();
    let unit_id_at = |idx: usize| -> TestResult<UnitId> {
        let u = &units0[idx];
        Ok(UnitId::new(
            u32::try_from(u["id"]["index"].as_u64().unwrap())?,
            u32::try_from(u["id"]["generation"].as_u64().unwrap())?,
        ))
    };
    let tank_a = unit_id_at(0)?;
    let tank_b = unit_id_at(1)?;
    let silo = unit_id_at(2)?;

    let cmds = vec![
        serde_json::to_value(ReplayCommand::SandboxSetHealth {
            unit: tank_a,
            hp: 77,
            shield: None,
        })?,
        serde_json::to_value(ReplayCommand::SandboxSetTeam {
            unit: tank_a,
            new_team: TeamId(1),
        })?,
        serde_json::to_value(ReplayCommand::SandboxDestroyUnit { unit: tank_b })?,
        serde_json::to_value(ReplayCommand::SandboxRevealFog {
            team: TeamId(0),
            enabled: true,
        })?,
        serde_json::to_value(ReplayCommand::SandboxStockpileOrdnance {
            unit: silo,
            count: 2,
        })?,
    ];
    let issued = mcp.call_tool(
        "issue_commands",
        &json!({ "match_id": match_id, "commands": cmds }),
    )?;
    assert_eq!(issued["queued_count"], 5);
    let _ = mcp.call_tool("step_ticks", &json!({ "match_id": match_id, "ticks": 2 }))?;

    let state1 = mcp.call_tool("inspect_state", &json!({ "match_id": match_id }))?;
    let units1 = state1["units"].as_array().unwrap();
    assert_eq!(units1.len(), 2, "tank_b must be destroyed");
    let moved_tank = units1
        .iter()
        .find(|u| u["id"]["index"] == tank_a.index)
        .expect("tank_a must still exist");
    assert_eq!(moved_tank["team"], 1);
    assert_eq!(moved_tank["hp"], 77);
    let stocked_silo = units1
        .iter()
        .find(|u| u["id"]["index"] == silo.index)
        .expect("nuke silo must exist");
    assert_eq!(stocked_silo["nuke_count"], 2);
    assert_eq!(state1["fog_visibility_pct"][0]["visible_pct"], 100.0);

    let revealed_map = mcp.call_tool(
        "inspect_map",
        &json!({ "match_id": match_id, "team": 0, "respect_fog": true }),
    )?;
    assert!(
        revealed_map["terrain_rows"]
            .as_array()
            .unwrap()
            .iter()
            .all(|r| !r.as_str().unwrap().contains('?')),
        "SandboxRevealFog(enabled=true) must reveal every map tile"
    );

    let rep = mcp.call_tool("verify_replay", &json!({ "match_id": match_id }))?;
    assert_eq!(
        rep["passed"], true,
        "verify_replay failed after all 5 ReplayCommand::Sandbox* variants: {rep}"
    );
    assert!(rep["desync"].is_null());

    mcp.shutdown()
}

#[test]
fn mcp_regression_nukes_disabled_prevents_ai_45k_hoarding_and_nuke_silo_spam() -> TestResult {
    let root = repo_root();
    let mut mcp = McpHarness::spawn()?;
    mcp.initialize()?;

    let created = mcp.call_tool(
        "create_match",
        &json!({
            "seed": 9122,
            "test_flat_map": true, "map_id": "nukes_disabled_arena",
            "mods_dir": root.join("mods").to_str().unwrap(),
            "nukes_enabled": false,
            "enable_ai_opponents": true,
            "ai_difficulty": "Impossible",
            "human_teams": [0],
            "starting_credits": 40_000,
            "spawn_starting_units": false
        }),
    )?;
    let match_id = created["match_id"].as_str().unwrap().to_owned();

    // Give Impossible AI (Team 1) all prerequisites that previously locked `TechMilestone::NukeSilo`
    // (`$45,000` tech reserve): T2 combat_engineer, experimental_factory, anti_nuke_defense, and an
    // existing experimental_tank (so subsequent experimentals subtract `tech_reserve`).
    let _ = mcp.call_tool(
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "sandbox_spawn_unit", "tick": 0, "team": 0, "unit_type": "command_center", "x": 10.5, "y": 10.5, "count": 1 },
                { "type": "sandbox_spawn_unit", "tick": 0, "team": 1, "unit_type": "command_center", "x": 52.5, "y": 52.5, "count": 1 },
                { "type": "sandbox_spawn_unit", "tick": 0, "team": 1, "unit_type": "combat_engineer", "x": 49.5, "y": 52.5, "count": 1 },
                { "type": "sandbox_spawn_unit", "tick": 0, "team": 1, "unit_type": "experimental_factory", "x": 46.5, "y": 52.5, "count": 1 },
                { "type": "sandbox_spawn_unit", "tick": 0, "team": 1, "unit_type": "anti_nuke_defense", "x": 52.5, "y": 46.5, "count": 1 },
                { "type": "sandbox_spawn_unit", "tick": 0, "team": 1, "unit_type": "experimental_tank", "x": 48.5, "y": 48.5, "count": 1 }
            ]
        }),
    )?;

    // Advance 300 ticks: with `with_nukes_enabled(false)` wired, Team 1 MUST NOT lock a $45,000
    // nuke reserve and MUST spend its $40,000 budget queueing a second Experimental immediately.
    let _ = mcp.call_tool("step_ticks", &json!({ "match_id": match_id, "ticks": 300 }))?;

    let state1 = mcp.call_tool("inspect_state", &json!({ "match_id": match_id }))?;
    let units1 = state1["units"].as_array().unwrap();
    assert!(
        !units1
            .iter()
            .any(|u| u["team"] == 1 && u["code_name"] == "core:nuke_launcher"),
        "Team 1 must never build nuke_launcher when nukes_enabled is false"
    );
    let exp_fac = units1
        .iter()
        .find(|u| u["team"] == 1 && u["code_name"] == "core:experimental_factory")
        .expect("Team 1 experimental_factory must exist");
    assert!(
        !exp_fac["production_queue"].as_array().unwrap().is_empty(),
        "with nukes_enabled=false, Impossible AI must NOT hoard $45,000 and must queue experimentals: {exp_fac}"
    );

    // Even when flooded with >$50,000 credits, Team 1 must never construct a nuke silo.
    let _ = mcp.call_tool(
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "sandbox_grant_credits", "team": 1, "delta": 50_000 }
            ]
        }),
    )?;
    let _ = mcp.call_tool("step_ticks", &json!({ "match_id": match_id, "ticks": 300 }))?;

    let state2 = mcp.call_tool("inspect_state", &json!({ "match_id": match_id }))?;
    let units2 = state2["units"].as_array().unwrap();
    assert!(
        !units2
            .iter()
            .any(|u| u["team"] == 1 && u["code_name"] == "core:nuke_launcher"),
        "Team 1 must not build nuke_launcher even with surplus credits when nukes_enabled=false"
    );

    let rep = mcp.call_tool("verify_replay", &json!({ "match_id": match_id }))?;
    assert_eq!(
        rep["passed"], true,
        "verify_replay failed for nukes_enabled=false Impossible AI match: {rep}"
    );
    assert!(rep["desync"].is_null());

    mcp.shutdown()
}

#[test]
fn mobile_start_keeps_ai_orders_after_save_and_load() -> TestResult {
    let mut mcp = McpHarness::spawn()?;
    mcp.initialize()?;
    let path = std::env::temp_dir().join(format!("rw_mobile_anchor_{}.rws", std::process::id()));
    let started = mcp.call_tool(
        "create_match",
        &json!({
            "map_id":"hercules_bastion", "seed":22067, "team_count":3, "alliances":"ffa",
            "game_mode":"standard_skirmish", "starting_units":"three_engineers_no_cc",
            "enable_ai_opponents":true, "ai_difficulty":"VeryHard", "starting_credits":15000,
            "unit_cap_per_team":100, "revealed_map":true, "fog_mode":"none"
        }),
    )?;
    let original = &started["match_id"];
    mcp.call_tool("step_ticks", &json!({"match_id":original, "ticks":120}))?;
    mcp.call_tool("save_match", &json!({"match_id":original, "path":path}))?;
    let resumed = mcp.call_tool(
        "load_match",
        &json!({"path":path,"enable_ai_opponents":true}),
    )?;
    fs::remove_file(&path)?;
    // The first plan with a moved base diverged at tick 151. Also check later orders.
    for ticks in [31, 209] {
        let a = mcp.call_tool("step_ticks", &json!({"match_id":original, "ticks":ticks}))?;
        let b = mcp.call_tool(
            "step_ticks",
            &json!({"match_id":resumed["match_id"], "ticks":ticks}),
        )?;
        assert!(a["overall_checksum_hex"].is_string());
        assert_eq!(a["overall_checksum_hex"], b["overall_checksum_hex"]);
    }
    mcp.shutdown()
}

#[test]
fn allied_ai_income_multiplier_is_order_independent() -> TestResult {
    let mut mcp = McpHarness::spawn()?;
    mcp.initialize()?;

    // Swapping allied AI slot difficulties must produce identical income (no slot-order overwrite).
    let m1 = mcp.call_tool(
        "create_match",
        &json!({
            "map_id": "four_atolls",
            "seed": 77,
            "team_count": 4,
            "alliances": [0, 0, 1, 1],
            "human_teams": [0],
            "enable_ai_opponents": true,
            "ai_difficulties": { "2": "Impossible", "3": "VeryEasy" },
            "starting_credits": 4000
        }),
    )?;
    let m2 = mcp.call_tool(
        "create_match",
        &json!({
            "map_id": "four_atolls",
            "seed": 77,
            "team_count": 4,
            "alliances": [0, 0, 1, 1],
            "human_teams": [0],
            "enable_ai_opponents": true,
            "ai_difficulties": { "2": "VeryEasy", "3": "Impossible" },
            "starting_credits": 4000
        }),
    )?;
    let id1 = m1["match_id"].as_str().unwrap().to_owned();
    let id2 = m2["match_id"].as_str().unwrap().to_owned();
    let _ = mcp.call_tool("step_ticks", &json!({ "match_id": id1, "ticks": 2 }))?;
    let _ = mcp.call_tool("step_ticks", &json!({ "match_id": id2, "ticks": 2 }))?;
    let s1 = mcp.call_tool("inspect_state", &json!({ "match_id": id1 }))?;
    let s2 = mcp.call_tool("inspect_state", &json!({ "match_id": id2 }))?;
    assert_eq!(
        s1["economy"][1]["income_per_sec"], s2["economy"][1]["income_per_sec"],
        "Allied AI income must not depend on AI slot ordering"
    );
    mcp.shutdown()
}

#[test]
fn overrange_blink_rejected_instead_of_clamped() -> TestResult {
    let mut mcp = McpHarness::spawn()?;
    mcp.initialize()?;

    // Modular Spider Blink rejects destinations strictly beyond 35 tiles instead of clamping.
    let mb = mcp.call_tool(
        "create_match",
        &json!({
            "seed": 88,
            "test_flat_map": true,
            "map_id": "blink_range_check",
            "game_mode": "sandbox",
            "enable_ai_opponents": false,
            "spawn_starting_units": false,
            "starting_credits": 50000
        }),
    )?;
    let bid = mb["match_id"].as_str().unwrap().to_owned();
    let _ = mcp.call_tool(
        "issue_commands",
        &json!({
            "match_id": bid,
            "commands": [{
                "type": "sandbox_spawn_unit",
                "team": 0,
                "unit_type": "modular_spider",
                "x": 10.5,
                "y": 20.5,
                "count": 1
            }]
        }),
    )?;
    let _ = mcp.call_tool("step_ticks", &json!({ "match_id": bid, "ticks": 2 }))?;
    let st = mcp.call_tool(
        "inspect_state",
        &json!({ "match_id": bid, "respect_fog": false }),
    )?;
    let spider_id = st["units"]
        .as_array()
        .unwrap()
        .iter()
        .find(|u| u["team"] == 0)
        .unwrap()["id"]
        .clone();
    let _ = mcp.call_tool(
        "issue_commands",
        &json!({
            "match_id": bid,
            "commands": [{
                "type": "modular_slot_action",
                "player": 0,
                "spider": spider_id,
                "slot_index": 0,
                "action": "install:blink"
            }]
        }),
    )?;
    // Wait for the 1,000-tick modular Blink installation to finish before testing Blink range.
    let _ = mcp.call_tool("step_ticks", &json!({ "match_id": bid, "ticks": 1005 }))?;

    // Measure both points from the installed module, the caster for this ability.
    let mount = rw_types::Vec2Fx::new(
        rw_types::Fixed::from_ratio(21, 2),
        rw_types::Fixed::from_ratio(41, 2),
    ) + rw_sim::specs::modular_spider_attachment_offset(0);
    // 36 tiles away (> 35 tile limit) MUST be rejected!
    let over = mcp.call_tool(
        "issue_commands",
        &json!({
            "match_id": bid,
            "commands": [{
                "type": "use_ability",
                "player": 0,
                "units": [spider_id],
                "ability": "modular_blink",
                "x": mount.x.to_f64() + 36.0,
                "y": mount.y.to_f64()
            }]
        }),
    )?;
    assert_eq!(
        over["accepted_count"], 0,
        "Over-range Blink (36 tiles > 35 limit) must be rejected: {over}"
    );

    // 35 tiles away (== 35 tile limit) MUST be accepted!
    let exact = mcp.call_tool(
        "issue_commands",
        &json!({
            "match_id": bid,
            "commands": [{
                "type": "use_ability",
                "player": 0,
                "units": [spider_id],
                "ability": "modular_blink",
                "x": mount.x.to_f64() + 35.0,
                "y": mount.y.to_f64()
            }]
        }),
    )?;
    assert_eq!(
        exact["accepted_count"], 1,
        "Exact-range Blink (35 tiles) must be accepted: {exact}"
    );

    mcp.shutdown()
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies F1 allied MCP budgets, F2 new presets, F3 authored starts, and F19 share opt-out"
)]
fn f1_f2_f3_f19_mcp_allied_budgets_new_presets_authored_starts_and_share_opt_out() -> TestResult {
    let mut mcp = McpHarness::spawn()?;
    mcp.initialize()?;

    // 1. F1 + F19: Allied 2v1 MCP match with independent per-player income multipliers & share_opt_out_players.
    let allied = mcp.call_tool(
        "create_match",
        &json!({
            "seed": 5001,
            "map_id": "sandstorm_basin",
            "team_count": 3,
            "alliances": [0, 0, 1],
            "human_teams": [0],
            "enable_ai_opponents": true,
            "ai_difficulties": { "1": "Impossible", "2": "VeryEasy" },
            "shared_control": true,
            "share_opt_out_players": [0],
            "spawn_starting_units": true
        }),
    )?;
    let mid = allied["match_id"].as_str().ok_or("match_id")?.to_owned();
    let _ = mcp.call_tool("step_ticks", &json!({ "match_id": mid, "ticks": 120 }))?;
    let st = mcp.call_tool("inspect_state", &json!({ "match_id": mid }))?;
    let players = st["players"].as_array().ok_or("players")?;
    assert_eq!(players[0]["income_multiplier_pct"], 100);
    assert_eq!(players[1]["income_multiplier_pct"], 370);
    assert_eq!(players[2]["income_multiplier_pct"], 40);
    assert_eq!(players[0]["share_opt_out"], true);
    assert_eq!(players[1]["share_opt_out"], false);
    let p0_cr = players[0]["credits"].as_i64().unwrap_or(0);
    let p1_cr = players[1]["credits"].as_i64().unwrap_or(0);
    let p0_inc = players[0]["income_per_sec"].as_i64().unwrap_or(0);
    let p1_inc = players[1]["income_per_sec"].as_i64().unwrap_or(0);
    assert!(
        p1_inc > p0_inc,
        "Allied Impossible AI P1 income_per_sec ({p1_inc}) must exceed allied Human P0 ({p0_inc})"
    );
    assert_eq!(
        p0_cr, 4054,
        "Allied Human P0's independent credits must remain untouched by allied AI P1 spending (p1={p1_cr})"
    );
    assert_ne!(
        p1_cr, p0_cr,
        "Allied players must maintain independent per-player credit balances"
    );

    // 2. F2: New StartingUnitsPreset strings + per-player starting unit overrides.
    let presets = mcp.call_tool(
        "create_match",
        &json!({
            "seed": 5002,
            "test_flat_map": true,
            "starting_units": "modular_spider",
            "player_starting_units": { "1": "flying_fortress" },
            "spawn_starting_units": true
        }),
    )?;
    let pmid = presets["match_id"].as_str().ok_or("pmid")?.to_owned();
    let pst = mcp.call_tool("inspect_state", &json!({ "match_id": pmid }))?;
    let punits = pst["units"].as_array().ok_or("units")?;
    assert!(punits.iter().any(|u| {
        u["team"] == 0
            && u["code_name"]
                .as_str()
                .is_some_and(|s| s.ends_with("modular_spider"))
    }));
    assert!(punits.iter().any(|u| {
        u["team"] == 1
            && u["code_name"]
                .as_str()
                .is_some_and(|s| s.ends_with("flying_fortress"))
    }));

    // 3. F3: MCP spawns exact authored starting units on official TMX map (`dune_arena`).
    let beach = mcp.call_tool(
        "create_match",
        &json!({
            "seed": 5003,
            "map_id": "dune_arena",
            "spawn_starting_units": true
        }),
    )?;
    let bmid = beach["match_id"].as_str().ok_or("bmid")?.to_owned();
    let bst = mcp.call_tool("inspect_state", &json!({ "match_id": bmid }))?;
    let bunits = bst["units"].as_array().ok_or("dune_arena units")?;
    let p0_builders = bunits
        .iter()
        .filter(|u| {
            u["team"] == 0
                && u["code_name"]
                    .as_str()
                    .is_some_and(|s| s.ends_with("builder"))
        })
        .count();
    let p0_sea_facs = bunits
        .iter()
        .filter(|u| {
            u["team"] == 0
                && u["code_name"]
                    .as_str()
                    .is_some_and(|s| s.ends_with("sea_factory_t1"))
        })
        .count();
    assert!(
        p0_builders >= 3 && p0_sea_facs >= 1,
        "dune_arena authored starting units must spawn 3 builders & sea_factory_t1 (builders={p0_builders}, sea_facs={p0_sea_facs})"
    );

    mcp.shutdown()
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies F1 allied Medium+Impossible+Human MCP income isolation and F61 per-player load_match difficulty override + replay verification"
)]
fn f1_f61_mcp_allied_difficulty_isolation_and_per_player_load_override() -> TestResult {
    let mut mcp = McpHarness::spawn()?;
    mcp.initialize()?;

    // 1. F1: Allied Impossible + Medium + Human with $0 starting credits in BOTH orders of
    //    allied Medium + Impossible on a pure-AI team!
    for (label, p2_diff, p3_diff, p2_exp_mult, p3_exp_mult, p2_exp_cr, p3_exp_cr) in [
        ("med_then_imp", "Medium", "Impossible", 100, 370, 54, 199),
        ("imp_then_med", "Impossible", "Medium", 370, 100, 199, 54),
    ] {
        let created = mcp.call_tool(
            "create_match",
            &json!({
                "seed": 6100,
                "map_id": "four_atolls",
                "team_count": 4,
                "alliances": [0, 0, 1, 1],
                "human_teams": [0],
                "enable_ai_opponents": true,
                "ai_difficulties": { "1": "Impossible", "2": p2_diff, "3": p3_diff },
                "starting_credits": 0,
                "spawn_starting_units": true
            }),
        )?;
        let mid = created["match_id"].as_str().ok_or("match_id")?.to_owned();
        let _ = mcp.call_tool("step_ticks", &json!({ "match_id": mid, "ticks": 120 }))?;
        let st = mcp.call_tool("inspect_state", &json!({ "match_id": mid }))?;
        let players = st["players"].as_array().ok_or("players")?;
        assert_eq!(players[0]["income_multiplier_pct"], 100, "{label} P0 mult");
        assert_eq!(players[1]["income_multiplier_pct"], 370, "{label} P1 mult");
        assert_eq!(
            players[2]["income_multiplier_pct"], p2_exp_mult,
            "{label} P2 mult"
        );
        assert_eq!(
            players[3]["income_multiplier_pct"], p3_exp_mult,
            "{label} P3 mult"
        );
        assert_eq!(players[0]["credits"], 54, "{label} P0 credits");
        assert_eq!(players[1]["credits"], 199, "{label} P1 credits");
        assert_eq!(players[2]["credits"], p2_exp_cr, "{label} P2 credits");
        assert_eq!(players[3]["credits"], p3_exp_cr, "{label} P3 credits");
    }

    // 2. F61: Save a Medium/Medium allied match, then load_match changing ONLY ONE ally's
    //    difficulty (plus a mixed-pair VeryEasy/Impossible override and an AI allied to a Human)
    //    without overwriting the untouched ally!
    let base = mcp.call_tool(
        "create_match",
        &json!({
            "seed": 6161,
            "map_id": "four_atolls",
            "team_count": 4,
            "alliances": [0, 0, 1, 1],
            "human_teams": [0],
            "enable_ai_opponents": true,
            "ai_difficulties": { "1": "Medium", "2": "Medium", "3": "Medium" },
            "starting_credits": 0,
            "spawn_starting_units": true
        }),
    )?;
    let base_id = base["match_id"].as_str().ok_or("base_id")?.to_owned();
    let _ = mcp.call_tool("step_ticks", &json!({ "match_id": base_id, "ticks": 10 }))?;

    let save_path =
        std::env::temp_dir().join(format!("rw_mcp_f61_base_{}.rws", std::process::id()));
    let _ = mcp.call_tool(
        "save_match",
        &json!({
            "match_id": base_id,
            "path": save_path.to_string_lossy(),
            "save_name": "f61_base"
        }),
    )?;

    // 2a. Change ONLY P3 -> Impossible, leaving allied P2 untouched at Medium (100%)!
    let single_load = mcp.call_tool(
        "load_match",
        &json!({
            "path": save_path.to_string_lossy(),
            "enable_ai_opponents": true,
            "ai_difficulties": { "3": "Impossible" }
        }),
    )?;
    let single_id = single_load["match_id"]
        .as_str()
        .ok_or("single_id")?
        .to_owned();
    let _ = mcp.call_tool(
        "step_ticks",
        &json!({ "match_id": single_id, "ticks": 120 }),
    )?;
    let single_st = mcp.call_tool("inspect_state", &json!({ "match_id": single_id }))?;
    let single_p = single_st["players"].as_array().ok_or("single_p")?;
    assert_eq!(single_p[0]["income_multiplier_pct"], 100);
    assert_eq!(single_p[1]["income_multiplier_pct"], 100);
    assert_eq!(
        single_p[2]["income_multiplier_pct"], 100,
        "Untouched ally P2 must remain at 100% when P3 is overridden to Impossible on load"
    );
    assert_eq!(single_p[3]["income_multiplier_pct"], 370);
    let p2_cr = single_p[2]["credits"].as_i64().unwrap_or(0);
    let p3_cr = single_p[3]["credits"].as_i64().unwrap_or(0);
    assert!(
        p3_cr > p2_cr + 100,
        "Overridden P3 ({p3_cr}) must out-earn untouched Medium ally P2 ({p2_cr})"
    );

    // 2b. Override P1 (allied to Human P0) -> Impossible, P2 -> VeryEasy, P3 -> Impossible,
    //     step, export replay, and verify_replay passes bit-identically!
    let mixed_load = mcp.call_tool(
        "load_match",
        &json!({
            "path": save_path.to_string_lossy(),
            "enable_ai_opponents": true,
            "ai_difficulties": { "1": "Impossible", "2": "VeryEasy", "3": "Impossible" }
        }),
    )?;
    let mixed_id = mixed_load["match_id"]
        .as_str()
        .ok_or("mixed_id")?
        .to_owned();
    let _ = mcp.call_tool("step_ticks", &json!({ "match_id": mixed_id, "ticks": 120 }))?;
    let mixed_st = mcp.call_tool("inspect_state", &json!({ "match_id": mixed_id }))?;
    let mixed_p = mixed_st["players"].as_array().ok_or("mixed_p")?;
    assert_eq!(
        mixed_p[0]["income_multiplier_pct"], 100,
        "Human P0 must remain 100%"
    );
    assert_eq!(
        mixed_p[1]["income_multiplier_pct"], 370,
        "AI P1 allied to Human P0 must update to 370% on load"
    );
    assert_eq!(
        mixed_p[2]["income_multiplier_pct"], 40,
        "AI P2 must update to 40%"
    );
    assert_eq!(
        mixed_p[3]["income_multiplier_pct"], 370,
        "AI P3 must update to 370%"
    );
    let mp0 = mixed_p[0]["credits"].as_i64().unwrap_or(0);
    let mp1 = mixed_p[1]["credits"].as_i64().unwrap_or(0);
    let mp2 = mixed_p[2]["credits"].as_i64().unwrap_or(0);
    let mp3 = mixed_p[3]["credits"].as_i64().unwrap_or(0);
    assert!(mp1 > mp0 + 100, "P1 ({mp1}) > Human P0 ({mp0})");
    assert!(mp3 > mp2 + 100, "P3 ({mp3}) > VeryEasy ally P2 ({mp2})");

    let verified = mcp.call_tool("verify_replay", &json!({ "match_id": mixed_id }))?;
    assert_eq!(
        verified["passed"], true,
        "verify_replay must pass for per-player load_match income transitions: {verified}"
    );

    let save2_path = std::env::temp_dir().join(format!(
        "rw_mcp_f61_mixed_resaved_{}.rws",
        std::process::id()
    ));
    let _ = mcp.call_tool(
        "save_match",
        &json!({
            "match_id": mixed_id,
            "path": save2_path.to_string_lossy(),
            "save_name": "f61_mixed_resaved"
        }),
    )?;
    let reloaded = mcp.call_tool(
        "load_match",
        &json!({
            "path": save2_path.to_string_lossy(),
            "enable_ai_opponents": true
        }),
    )?;
    let reloaded_id = reloaded["match_id"]
        .as_str()
        .ok_or("reloaded_id")?
        .to_owned();
    let reloaded_st = mcp.call_tool("inspect_state", &json!({ "match_id": reloaded_id }))?;
    let reloaded_p = reloaded_st["players"].as_array().ok_or("reloaded_p")?;
    assert_eq!(reloaded_p[0]["income_multiplier_pct"], 100);
    assert_eq!(reloaded_p[1]["income_multiplier_pct"], 370);
    assert_eq!(reloaded_p[2]["income_multiplier_pct"], 40);
    assert_eq!(reloaded_p[3]["income_multiplier_pct"], 370);
    let verified2 = mcp.call_tool("verify_replay", &json!({ "match_id": reloaded_id }))?;
    assert_eq!(
        verified2["passed"], true,
        "verify_replay must pass after re-saving and reloading per-player transitions: {verified2}"
    );

    let _ = std::fs::remove_file(&save_path);
    let _ = std::fs::remove_file(&save2_path);
    mcp.shutdown()
}

#[test]
fn bee_explode_is_discoverable_and_cannot_restart_while_armed() -> TestResult {
    let mut mcp = McpHarness::spawn()?;
    mcp.initialize()?;
    let game = mcp.call_tool(
        "create_match",
        &json!({
            "seed": 42, "test_flat_map": true, "map_id": "bee_fuse", "game_mode": "sandbox",
            "enable_ai_opponents": false, "spawn_starting_units": false
        }),
    )?;
    let id = &game["match_id"];
    let inspect = json!({"match_id": id, "respect_fog": false});
    mcp.call_tool(
        "issue_commands",
        &json!({"match_id": id, "commands": [{
            "type": "sandbox_spawn_unit", "team": 0, "unit_type": "bug_bee", "x": 20, "y": 20
        }]}),
    )?;
    mcp.call_tool("step_ticks", &json!({"match_id": id, "ticks": 1}))?;
    let state = mcp.call_tool("inspect_state", &inspect)?;
    let bee = &state["units"][0];
    assert_eq!(bee["ready_abilities"], json!(["core:bug_bee_explode"]));
    let cast = json!({"match_id": id, "commands": [{
        "type": "use_ability", "player": 0, "unit": bee["id"], "ability": bee["ready_abilities"][0]
    }]});
    assert_eq!(mcp.call_tool("issue_commands", &cast)?["accepted_count"], 1);
    mcp.call_tool("step_ticks", &json!({"match_id": id, "ticks": 60}))?;
    let armed = mcp.call_tool("inspect_state", &inspect)?;
    assert_eq!(armed["units"][0]["id"], bee["id"]);
    // BE004: Queuing `bug_bee_explode` again while armed is permitted without resetting the
    // running 60-tick fuse — the Bee still detonates on tick 61.
    assert_eq!(
        armed["units"][0]["ready_abilities"],
        json!(["core:bug_bee_explode"])
    );
    assert_eq!(mcp.call_tool("issue_commands", &cast)?["accepted_count"], 1);
    mcp.call_tool("step_ticks", &json!({"match_id": id, "ticks": 1}))?;
    assert_eq!(
        mcp.call_tool("inspect_state", &inspect)?["units"],
        json!([])
    );
    mcp.shutdown()
}

#[test]
fn p03_inspect_map_preserves_observer_and_shuffled_spawn_ownership_across_save_load() -> TestResult
{
    let mut mcp = McpHarness::spawn()?;
    mcp.initialize()?;
    let created = mcp.call_tool(
        "create_match",
        &json!({
            "seed": 5,
            "map_id": "dual_ridge",
            "random_starts": true,
            "fog_mode": "los",
            "team_count": 3,
            "alliances": [0, 2, 1],
            "spectators": [1],
            "human_teams": [0],
            "enable_ai_opponents": true
        }),
    )?;
    let match_id = created["match_id"].as_str().ok_or("match_id")?.to_owned();
    let raw_before = mcp.call_tool(
        "inspect_map",
        &json!({ "match_id": match_id, "respect_fog": false }),
    )?;
    let raw_spawns = raw_before["spawns"].as_array().ok_or("raw_spawns")?;
    assert!(
        !raw_spawns.iter().any(|s| s["team"] == 2),
        "observer slot must never be reported as a spawn owner: {raw_spawns:?}"
    );
    let owned_teams: Vec<u64> = raw_spawns
        .iter()
        .filter_map(|s| s["team"].as_u64())
        .collect();
    assert_eq!(
        owned_teams.len(),
        2,
        "exactly two active players must own map spawns: {raw_spawns:?}"
    );
    assert!(owned_teams.contains(&0) && owned_teams.contains(&1));

    let fog_t0_before = mcp.call_tool(
        "inspect_map",
        &json!({ "match_id": match_id, "team": 0, "respect_fog": true }),
    )?;
    let fog_t1_before = mcp.call_tool(
        "inspect_map",
        &json!({ "match_id": match_id, "team": 1, "respect_fog": true }),
    )?;
    for fog_view in [&fog_t0_before, &fog_t1_before] {
        let sp = fog_view["spawns"].as_array().ok_or("fog spawns")?;
        assert_eq!(sp.len(), 1, "fog must expose only explored spawn: {sp:?}");
        assert!(
            sp[0]["team"].is_null(),
            "randomized spawn team must stay redacted under fog: {sp:?}"
        );
    }

    let save_path = std::env::temp_dir().join(format!(
        "rw_mcp_p03_shuffled_observer_{}.rws",
        std::process::id()
    ));
    let _ = mcp.call_tool(
        "save_match",
        &json!({
            "match_id": match_id,
            "path": save_path.to_string_lossy(),
            "save_name": "p03_shuffled_observer"
        }),
    )?;
    let loaded = mcp.call_tool(
        "load_match",
        &json!({ "path": save_path.to_string_lossy() }),
    )?;
    let loaded_id = loaded["match_id"].as_str().ok_or("loaded_id")?.to_owned();

    let raw_after = mcp.call_tool(
        "inspect_map",
        &json!({ "match_id": loaded_id, "respect_fog": false }),
    )?;
    let fog_t0_after = mcp.call_tool(
        "inspect_map",
        &json!({ "match_id": loaded_id, "team": 0, "respect_fog": true }),
    )?;
    let fog_t1_after = mcp.call_tool(
        "inspect_map",
        &json!({ "match_id": loaded_id, "team": 1, "respect_fog": true }),
    )?;
    assert_eq!(
        raw_after["spawns"], raw_before["spawns"],
        "raw spawn ownership must be identical after save/load"
    );
    assert_eq!(
        fog_t0_after["spawns"], fog_t0_before["spawns"],
        "Team 0 fogged spawn disclosure must not change after save/load"
    );
    assert_eq!(
        fog_t1_after["spawns"], fog_t1_before["spawns"],
        "Team 1 fogged spawn disclosure must not change after save/load"
    );

    let _ = std::fs::remove_file(&save_path);
    mcp.shutdown()
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "builds two isolated custom-sprite mod trees and compares rendered PNG pixels across concurrent MCP matches"
)]
fn p24_render_frame_applies_and_switches_custom_hull_sprites_across_matches() -> TestResult {
    let base_tmp = std::env::temp_dir().join(format!("rw_mcp_p24_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base_tmp);
    let mods_cyan = base_tmp.join("mods_cyan");
    let mods_coral = base_tmp.join("mods_coral");

    let repo_core = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .ok_or("repo root")?
        .join("mods")
        .join("core");
    let copy_dir_recursive = |src: &Path, dst: &Path| -> std::io::Result<()> {
        let mut stack = vec![(src.to_path_buf(), dst.to_path_buf())];
        while let Some((from, to)) = stack.pop() {
            std::fs::create_dir_all(&to)?;
            for entry in std::fs::read_dir(&from)? {
                let entry = entry?;
                let ty = entry.file_type()?;
                let dst_child = to.join(entry.file_name());
                if ty.is_dir() {
                    stack.push((entry.path(), dst_child));
                } else {
                    std::fs::copy(entry.path(), dst_child)?;
                }
            }
        }
        Ok(())
    };
    let write_solid_mod = |root: &Path, mod_id: &str, rgba: [u8; 4]| -> TestResult {
        copy_dir_recursive(&repo_core, &root.join("core"))?;
        let ov_dir = root.join(mod_id);
        std::fs::create_dir_all(ov_dir.join("assets"))?;
        std::fs::create_dir_all(ov_dir.join("data").join("units"))?;
        std::fs::write(
            ov_dir.join("mod.toml"),
            format!(
                "id = \"{mod_id}\"\nname = \"{mod_id}\"\nversion = \"1.0.0\"\n\n[dependencies]\ncore = \"^1.0.0\"\n"
            ),
        )?;
        let mut raw = Vec::with_capacity(32 * 32 * 4);
        for _ in 0..(32 * 32) {
            raw.extend_from_slice(&rgba);
        }
        let file = std::fs::File::create(ov_dir.join("assets").join("hull.png"))?;
        let mut enc = png::Encoder::new(file, 32, 32);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        let mut writer = enc.write_header()?;
        writer.write_image_data(&raw)?;
        std::fs::write(
            ov_dir.join("data").join("units").join("p24_brick.toml"),
            "[[units]]\ncode_name = \"p24_brick\"\ndisplay_name = \"Brick\"\nmove_domain = \"land\"\nmax_hp = 200\ncost_credits = 100\nbuild_time_seconds = 2.0\nmove_speed = 1.0\nsight_range = 8.0\nradius = 0.8\n\n[units.visual]\nsprite = \"assets/hull.png\"\n",
        )?;
        Ok(())
    };
    write_solid_mod(&mods_cyan, "cyan_pack", [250, 250, 250, 255])?;
    write_solid_mod(&mods_coral, "coral_pack", [24, 24, 24, 255])?;

    let mut mcp = McpHarness::spawn()?;
    mcp.initialize()?;
    let m_cyan = mcp.call_tool(
        "create_match",
        &json!({
            "seed": 11,
            "test_flat_map": true,
            "game_mode": "sandbox",
            "enable_ai_opponents": false,
            "spawn_starting_units": false,
            "mods_dir": mods_cyan.to_string_lossy()
        }),
    )?;
    let m_coral = mcp.call_tool(
        "create_match",
        &json!({
            "seed": 11,
            "test_flat_map": true,
            "game_mode": "sandbox",
            "enable_ai_opponents": false,
            "spawn_starting_units": false,
            "mods_dir": mods_coral.to_string_lossy()
        }),
    )?;
    let id_cyan = m_cyan["match_id"].as_str().ok_or("id_cyan")?.to_owned();
    let id_coral = m_coral["match_id"].as_str().ok_or("id_coral")?.to_owned();

    for (mid, unit_code) in [
        (&id_cyan, "cyan_pack:p24_brick"),
        (&id_coral, "coral_pack:p24_brick"),
    ] {
        mcp.call_tool(
            "issue_commands",
            &json!({
                "match_id": mid,
                "commands": [{
                    "type": "sandbox_spawn_unit",
                    "team": 0,
                    "unit_type": unit_code,
                    "x": 20.0,
                    "y": 20.0
                }]
            }),
        )?;
        mcp.call_tool("step_ticks", &json!({ "match_id": mid, "ticks": 1 }))?;
    }

    let png_cyan = base_tmp.join("cyan.png");
    let png_coral = base_tmp.join("coral.png");
    let png_cyan_again = base_tmp.join("cyan_again.png");
    let render_args = |mid: &str, out: &Path| {
        json!({
            "match_id": mid,
            "output_path": out.to_string_lossy(),
            "respect_fog": false,
            "width": 160,
            "height": 160,
            "center_x": 20.0,
            "center_y": 20.0,
            "zoom": 40.0
        })
    };
    mcp.call_tool("render_frame", &render_args(&id_cyan, &png_cyan))?;
    mcp.call_tool("render_frame", &render_args(&id_coral, &png_coral))?;
    mcp.call_tool("render_frame", &render_args(&id_cyan, &png_cyan_again))?;

    let bytes_cyan = std::fs::read(&png_cyan)?;
    let bytes_coral = std::fs::read(&png_coral)?;
    let bytes_cyan_again = std::fs::read(&png_cyan_again)?;
    assert_ne!(
        bytes_cyan, bytes_coral,
        "distinct custom hull PNGs across concurrent matches must produce distinct rendered frames"
    );
    assert_eq!(
        bytes_cyan, bytes_cyan_again,
        "switching back to the first match must restore its exact custom hull rendering"
    );
    let (rgba_cyan, w_c, _h_c) =
        rw_render::decode_png_to_rgba(&bytes_cyan).map_err(|e| format!("decode cyan png: {e}"))?;
    let (rgba_coral, w_r, _h_r) = rw_render::decode_png_to_rgba(&bytes_coral)
        .map_err(|e| format!("decode coral png: {e}"))?;
    let center_idx_c = (80 * usize::try_from(w_c)? + 80) * 4;
    let center_idx_r = (80 * usize::try_from(w_r)? + 80) * 4;
    let bright_center = &rgba_cyan[center_idx_c..center_idx_c + 4];
    let dark_center = &rgba_coral[center_idx_r..center_idx_r + 4];
    let bright_sum =
        u16::from(bright_center[0]) + u16::from(bright_center[1]) + u16::from(bright_center[2]);
    let dark_sum =
        u16::from(dark_center[0]) + u16::from(dark_center[1]) + u16::from(dark_center[2]);
    assert!(
        bright_sum > dark_sum + 100,
        "bright custom hull pixel {bright_center:?} must be substantially brighter than dark custom hull pixel {dark_center:?}"
    );

    let _ = std::fs::remove_dir_all(&base_tmp);
    mcp.shutdown()
}

#[test]
fn r17_no_nukes_mode_persists_effective_nuke_lock_across_save_load() -> TestResult {
    let mut mcp = McpHarness::spawn()?;
    mcp.initialize()?;
    let created = mcp.call_tool(
        "create_match",
        &json!({
            "seed": 77,
            "test_flat_map": true,
            "game_mode": "no_nukes_tactical",
            "nukes_enabled": true,
            "enable_ai_opponents": false,
            "starting_credits": 50000
        }),
    )?;
    let match_id = created["match_id"].as_str().ok_or("match_id")?.to_owned();
    let st_before = mcp.call_tool(
        "inspect_state",
        &json!({ "match_id": match_id, "respect_fog": false }),
    )?;
    assert_eq!(
        st_before["nukes_enabled"], false,
        "no_nukes mode must force effective nukes_enabled=false even when requested true: {st_before}"
    );

    let save_path =
        std::env::temp_dir().join(format!("rw_mcp_r17_no_nukes_{}.rws", std::process::id()));
    let _ = mcp.call_tool(
        "save_match",
        &json!({
            "match_id": match_id,
            "path": save_path.to_string_lossy(),
            "save_name": "r17_no_nukes"
        }),
    )?;
    let loaded = mcp.call_tool(
        "load_match",
        &json!({ "path": save_path.to_string_lossy(), "enable_ai_opponents": true }),
    )?;
    let loaded_id = loaded["match_id"].as_str().ok_or("loaded_id")?.to_owned();
    let st_after = mcp.call_tool(
        "inspect_state",
        &json!({ "match_id": loaded_id, "respect_fog": false }),
    )?;
    assert_eq!(
        st_after["nukes_enabled"], false,
        "reloaded no_nukes match must continue advertising nukes_enabled=false: {st_after}"
    );

    // Attempting to build a nuclear missile launcher or anti-nuke launcher must be rejected as nukes_disabled.
    let builder_id = st_after["units"]
        .as_array()
        .and_then(|arr| {
            arr.iter()
                .find(|u| u["team"] == 0 && u["code_name"] == "core:builder")
                .map(|u| u["id"].clone())
        })
        .ok_or("team 0 builder")?;
    let res = mcp.call_tool(
        "issue_commands",
        &json!({
            "match_id": loaded_id,
            "commands": [{
                "type": "build_structure",
                "team": 0,
                "builder": builder_id,
                "structure": "core:nuke_launcher",
                "tile_x": 14,
                "tile_y": 14
            }]
        }),
    )?;
    assert_eq!(res["accepted_count"], 0, "{res}");
    assert_eq!(res["rejected"][0]["code"], "nukes_disabled", "{res}");

    let _ = std::fs::remove_file(&save_path);
    mcp.shutdown()
}

#[test]
fn mcp_scenarios_70_maps_category_filter_and_create_match() -> Result<(), Box<dyn std::error::Error>>
{
    let mut mcp = McpHarness::spawn()?;

    let list_id = mcp.next_id;
    mcp.next_id += 1;
    mcp.send(&json!({
        "jsonrpc": "2.0",
        "id": list_id,
        "method": "tools/list",
        "params": {}
    }))?;
    let list_resp = mcp.recv()?;
    assert_eq!(list_resp["id"], list_id);
    let inspect_catalog_tool = list_resp["result"]["tools"]
        .as_array()
        .ok_or("missing tools array")?
        .iter()
        .find(|t| t["name"] == "inspect_catalog")
        .ok_or("missing inspect_catalog tool definition")?;
    let category_schema = &inspect_catalog_tool["inputSchema"]["properties"]["category"];
    assert_eq!(category_schema["type"], "string", "{category_schema}");
    assert_eq!(
        category_schema["enum"],
        json!(["skirmish", "survival", "challenge", "campaign"]),
        "{category_schema}"
    );
    assert!(
        inspect_catalog_tool["inputSchema"]
            .get("required")
            .and_then(Value::as_array)
            .is_none_or(|req| !req.iter().any(|v| v == "category")),
        "category must remain optional in inspect_catalog inputSchema: {inspect_catalog_tool}"
    );

    let cat_all = mcp.call_tool(
        "inspect_catalog",
        &json!({ "include_maps": true, "include_units": false, "include_abilities": false, "include_weapons": false, "include_game_modes": false }),
    )?;
    assert_eq!(cat_all["map_count"], 70, "{cat_all}");

    for (category, expected) in [
        ("skirmish", 48),
        ("survival", 5),
        ("challenge", 7),
        ("campaign", 10),
    ] {
        let filtered = mcp.call_tool(
            "inspect_catalog",
            &json!({ "include_maps": true, "include_units": false, "include_abilities": false, "include_weapons": false, "include_game_modes": false, "category": category }),
        )?;
        assert_eq!(
            filtered["map_count"], expected,
            "category '{category}' count mismatch: {filtered}"
        );
    }

    // Default create_match works seamlessly on 1-player Survival and Campaign scenarios.
    let surv = mcp.call_tool(
        "create_match",
        &json!({ "map_id": "survival_surrounded", "seed": 404 }),
    )?;
    assert!(surv["match_id"].as_str().is_some(), "{surv}");

    let camp = mcp.call_tool(
        "create_match",
        &json!({ "map_id": "campaign_m01_dividing_river", "seed": 201 }),
    )?;
    let camp_id = camp["match_id"].as_str().ok_or("camp match_id")?.to_owned();

    let m1_info = mcp.call_tool("inspect_map", &json!({ "match_id": camp_id }))?;
    assert_eq!(m1_info["scenario"]["map_type"], "mission", "{m1_info}");
    assert_eq!(m1_info["scenario"]["reveal_tile_count"], 10, "{m1_info}");
    assert!(
        m1_info["scenario"]["trigger_count"].as_u64().unwrap_or(0) >= 1,
        "{m1_info}"
    );
    assert!(
        m1_info["scenario"]["objective_count"].as_u64().unwrap_or(0) >= 1,
        "{m1_info}"
    );

    // Beachhead Landing initial cargo boarding runs cleanly through MCP Tick(0) step!
    let bh = mcp.call_tool(
        "create_match",
        &json!({ "map_id": "challenge_beachhead_landing", "seed": 301 }),
    )?;
    assert!(bh["match_id"].as_str().is_some(), "{bh}");

    mcp.shutdown()
}

#[path = "../support/contract.rs"]
mod contract;
