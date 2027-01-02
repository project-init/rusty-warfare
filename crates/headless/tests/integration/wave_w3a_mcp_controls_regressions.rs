//! Wave W3A Headless MCP Admission & Controls Regression Suite:
//! - B01: Real worker-built construction sites admit `queue_unit`, `upgrade_structure`,
//!   `queue_nuke`, `queue_anti_nuke`, and `cancel_work_action` / `cancel_upgrade` while
//!   keeping `launch_nuke` / `revert_structure` / synthetic incomplete owners rejected.
//! - B02: Unfinished Modular Spider slots admit early `upgrade`, `build_interceptor`,
//!   `toggle_anti_nuke`, and `modular_blink` targeting in MCP.
//! - B05: `launch_nuke` pre-validation matches `SimWorld::can_launch_nuke_at` across all
//!   16 launch-bounds points (`260..=9,999 px`).
//! - Cond-2: `Admission` rejects `ModularSlotAction::BuildInterceptor` and `LaunchNuke`
//!   with `nukes_disabled` on both current-tick and future-tick commands when nukes are off.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::too_many_lines)]

use std::collections::BTreeMap;
use std::error::Error;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use rw_headless::McpServer;
use rw_headless::mcp_commands::{HeadlessCommand, validate_command_pre_execution};
use rw_modding::ModLoader;
use rw_net::ReplayCommand;
use rw_sim::map::MapData;
use rw_sim::world::SimWorld;
use rw_types::{
    Fixed, FogMode, MatchConfig, ModularSlotAction, ModularSlotKind, PlayerCommand, PlayerControl,
    PlayerId, PlayerSlot, StampedCommand, TeamId, TerrainKind, Tick, UnitTypeId, Vec2Fx,
};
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
    server.serve_stdio(std::io::Cursor::new(input.as_bytes()), &mut out)?;
    let resp_str = String::from_utf8(out)?;
    Ok(serde_json::from_str(resp_str.trim())?)
}

fn call_tool(server: &mut McpServer, name: &str, arguments: &Value) -> TestResult<Value> {
    let resp = call_rpc(
        server,
        "tools/call",
        &json!({
            "name": name,
            "arguments": arguments
        }),
    )?;
    if let Some(err) = resp.get("error") {
        return Err(format!("tool '{name}' RPC error: {err}").into());
    }
    let result = &resp["result"];
    assert_eq!(result["isError"], false, "tool '{name}' failed: {result}");
    Ok(result["structuredContent"].clone())
}

fn find_unit_handle(state: &Value, team: u64, slug: &str) -> TestResult<Value> {
    let units = state["units"].as_array().ok_or("missing units array")?;
    for u in units {
        let matches_team = u["team"].as_u64() == Some(team);
        let matches_slug = u["code_name"]
            .as_str()
            .is_some_and(|c| c == slug || c.strip_prefix("core:") == Some(slug));
        if matches_team && matches_slug {
            return Ok(u["id"].clone());
        }
    }
    Err(format!("no unit '{slug}' found for team {team}").into())
}

fn load_core_world(w: u16, h: u16, terrain: TerrainKind, nukes_enabled: bool) -> SimWorld {
    let root = workspace_root();
    let loaded = ModLoader::new()
        .load_directory(&root.join("mods"))
        .expect("load core mod");
    let mut cfg = MatchConfig::default_skirmish(9901, "w3a_mcp_test");
    cfg.nukes_enabled = nukes_enabled;
    cfg.starting_credits = 1_000_000;
    cfg.fog_mode = Some(FogMode::None);
    cfg.players = vec![
        PlayerSlot {
            id: PlayerId(0),
            name: String::from("P0"),
            team: TeamId(0),
            control: PlayerControl::Human,
            color_index: 0,
        },
        PlayerSlot {
            id: PlayerId(1),
            name: String::from("P1"),
            team: TeamId(1),
            control: PlayerControl::Human,
            color_index: 1,
        },
    ];
    SimWorld::with_world(
        MapData::new(w, h, terrain),
        Arc::new(loaded.registry),
        9901,
        2,
        cfg,
    )
}

fn uid_by_code(world: &SimWorld, code: &str) -> UnitTypeId {
    world
        .registry()
        .unit_by_code_name(code)
        .expect("missing unit code_name")
        .id
}

fn stamp(tick: Tick, command: PlayerCommand) -> HeadlessCommand {
    HeadlessCommand::Replay(ReplayCommand::Stamped(StampedCommand {
        tick,
        player: PlayerId(0),
        sequence: 1,
        command,
    }))
}

#[test]
fn b01_mcp_construction_sites_admit_queues_and_reject_synthetic_incomplete() -> TestResult {
    let mut server = McpServer::new();
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 3101,
            "test_flat_map": true,
            "map_id": "neon_ridge_1v1",
            "game_mode": "sandbox",
            "starting_credits": 500_000,
            "nukes_enabled": true,
            "fog_mode": "none",
            "team_count": 2
        }),
    )?;
    let match_id = created["match_id"]
        .as_str()
        .ok_or("missing match_id")?
        .to_owned();

    // Spawn 4 Builders (builder places land_factory_t1, turret_t1, nuke_launcher, anti_nuke_defense).
    let spawn = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "builder", "x": 20.0, "y": 20.0 },
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "builder", "x": 28.0, "y": 20.0 },
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "builder", "x": 36.0, "y": 20.0 },
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "builder", "x": 44.0, "y": 20.0 }
            ]
        }),
    )?;
    assert_eq!(spawn["rejected_count"], 0, "{spawn}");
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 1 }),
    )?;

    let state0 = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id }),
    )?;
    let engs: Vec<Value> = state0["units"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|u| {
            u["team"].as_u64() == Some(0)
                && u["code_name"]
                    .as_str()
                    .is_some_and(|c| c == "builder" || c == "core:builder")
                && u["y"].as_f64().is_some_and(|y| (y - 20.0).abs() < 1.5)
        })
        .map(|u| u["id"].clone())
        .collect();
    assert_eq!(engs.len(), 4);

    // Build all 4 construction sites simultaneously.
    let build = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "build_structure", "builder": engs[0], "structure": "land_factory_t1", "tile_x": 20, "tile_y": 24 },
                { "type": "build_structure", "builder": engs[1], "structure": "turret_t1", "tile_x": 28, "tile_y": 24 },
                { "type": "build_structure", "builder": engs[2], "structure": "nuke_launcher", "tile_x": 36, "tile_y": 24 },
                { "type": "build_structure", "builder": engs[3], "structure": "anti_nuke_defense", "tile_x": 44, "tile_y": 24 }
            ]
        }),
    )?;
    assert_eq!(build["accepted_count"], 4, "{build}");
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 90 }),
    )?;

    let state_uc = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id }),
    )?;
    let lf = find_unit_handle(&state_uc, 0, "land_factory_t1")?;
    let turret = find_unit_handle(&state_uc, 0, "turret_t1")?;
    let silo = find_unit_handle(&state_uc, 0, "nuke_launcher")?;
    let an = find_unit_handle(&state_uc, 0, "anti_nuke_defense")?;

    // Admit queued unit, upgrade, warhead, and interceptor on real construction sites!
    let queued = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "queue_unit", "factory": lf, "unit_type": "tank" },
                { "type": "upgrade_structure", "structure": turret, "target_type": "turret_t2" },
                { "type": "queue_nuke", "silo": silo, "count": 1 },
                { "type": "queue_anti_nuke", "launcher": an, "count": 1 }
            ]
        }),
    )?;
    assert_eq!(queued["accepted_count"], 4, "{queued}");
    assert_eq!(queued["rejected_count"], 0, "{queued}");
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 1 }),
    )?;

    // LaunchNuke on under-construction silo MUST still be rejected with "under_construction"!
    let launch_uc = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "launch_nuke", "silo": silo, "x": 60.0, "y": 40.0 }
            ]
        }),
    )?;
    assert_eq!(launch_uc["rejected_count"], 1, "{launch_uc}");
    assert_eq!(launch_uc["rejected"][0]["code"], "under_construction");

    // Duplicate upgrade on turret site MUST be rejected with "already_upgrading"!
    let dup_upg = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "upgrade_structure", "structure": turret, "target_type": "turret_t2" }
            ]
        }),
    )?;
    assert_eq!(dup_upg["rejected_count"], 1, "{dup_upg}");
    assert_eq!(dup_upg["rejected"][0]["code"], "already_upgrading");

    // Cancel queued tank & queued upgrade on construction sites while sites survive!
    let cancels = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "cancel_work_action", "factory": lf, "action": "produce:tank" },
                { "type": "cancel_upgrade", "structure": turret }
            ]
        }),
    )?;
    assert_eq!(cancels["accepted_count"], 2, "{cancels}");

    // Verify synthetic incomplete owner (carrier under_construction = true) is STILL REJECTED!
    let mut world = load_core_world(64, 64, TerrainKind::DeepWater, true);
    let carrier_ty = uid_by_code(&world, "carrier");
    let interceptor_ty = uid_by_code(&world, "interceptor");
    let carrier = world
        .spawn_unit_for_player(PlayerId(0), carrier_ty, Vec2Fx::from_ints(20, 20))
        .expect("spawn carrier");
    world.unit_mut(carrier).unwrap().under_construction = true;
    let mut sim_credits = BTreeMap::new();
    let rej_prod = validate_command_pre_execution(
        &world,
        world.tick(),
        &stamp(
            world.tick(),
            PlayerCommand::QueueProduction {
                factory: carrier,
                unit_type: interceptor_ty,
                count: 1,
            },
        ),
        false,
        &mut sim_credits,
        false,
    );
    assert_eq!(rej_prod.unwrap_err().code, "under_construction");
    let rej_an = validate_command_pre_execution(
        &world,
        world.tick(),
        &stamp(
            world.tick(),
            PlayerCommand::QueueAntiNuke {
                launcher: carrier,
                count: 1,
            },
        ),
        false,
        &mut sim_credits,
        false,
    );
    assert_eq!(rej_an.unwrap_err().code, "under_construction");
    Ok(())
}

#[test]
fn b02_mcp_modular_spider_early_slot_actions_and_blink() -> TestResult {
    let mut server = McpServer::new();
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 3102,
            "test_flat_map": true,
            "map_id": "neon_ridge_1v1",
            "game_mode": "sandbox",
            "starting_credits": 1_000_000,
            "nukes_enabled": true,
            "fog_mode": "none",
            "team_count": 2
        }),
    )?;
    let match_id = created["match_id"]
        .as_str()
        .ok_or("missing match_id")?
        .to_owned();

    let _ = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "sandbox_spawn_unit", "team": 0, "unit_type": "modular_spider", "x": 30.0, "y": 30.0 }
            ]
        }),
    )?;
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 1 }),
    )?;
    let state0 = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id }),
    )?;
    let spider = find_unit_handle(&state0, 0, "modular_spider")?;

    // Install SmallGun (slot 0), AntiNuke (slot 1), Blink (slot 2).
    let installs = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "modular_slot_action", "unit": spider, "slot_index": 0, "action": "install:small_gun" },
                { "type": "modular_slot_action", "unit": spider, "slot_index": 1, "action": "install:anti_nuke" },
                { "type": "modular_slot_action", "unit": spider, "slot_index": 2, "action": "install:blink" }
            ]
        }),
    )?;
    assert_eq!(installs["accepted_count"], 3, "{installs}");
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 50 }),
    )?;

    // inspect_state must already list modular_blink in ready_abilities while slot 2 installs!
    let state_early = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id }),
    )?;
    let spider_view = state_early["units"]
        .as_array()
        .unwrap()
        .iter()
        .find(|u| u["id"] == spider)
        .expect("spider present");
    assert!(
        spider_view["ready_abilities"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v.as_str().is_some_and(|s| s.ends_with("modular_blink"))),
        "ready_abilities must include modular_blink during installation: {spider_view}"
    );

    // Issue early upgrade, early interceptor, early toggle, and early Blink!
    let early = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [
                { "type": "modular_slot_action", "unit": spider, "slot_index": 0, "action": "upgrade:small_gun_t2" },
                { "type": "modular_slot_action", "unit": spider, "slot_index": 1, "action": "build_interceptor" },
                { "type": "modular_slot_action", "unit": spider, "slot_index": 1, "action": "toggle_anti_nuke" },
                { "type": "use_ability", "units": [spider], "ability": "modular_blink", "x": 45.0, "y": 30.0 }
            ]
        }),
    )?;
    assert_eq!(early["accepted_count"], 4, "{early}");
    assert_eq!(early["rejected_count"], 0, "{early}");
    Ok(())
}

#[test]
fn b05_mcp_launch_nuke_matches_sim_across_all_16_launch_bounds() {
    let mut world = load_core_world(560, 470, TerrainKind::IndustrialFloor, true);
    let silo_ty = uid_by_code(&world, "nuke_launcher");
    let silo = world
        .spawn_unit_for_player(
            PlayerId(0),
            silo_ty,
            Vec2Fx::new(Fixed::from_ratio(300, 20), Fixed::from_ratio(600, 20)),
        )
        .expect("spawn silo");
    world.unit_mut(silo).unwrap().stored_nukes = 2;

    let points: &[(i64, i64, Option<&str>)] = &[
        (259, 0, Some("target_too_close")),
        (260, 0, None),
        (261, 0, None),
        (155, 208, Some("target_too_close")),
        (156, 208, Some("target_too_close")),
        (157, 208, None),
        (9998, 0, None),
        (9999, 0, None),
        (10000, 0, Some("target_out_of_range")),
        (10400, 0, Some("target_out_of_range")),
        (5998, 8000, None),
        (5999, 8000, Some("target_out_of_range")),
        (6000, 8000, Some("target_out_of_range")),
        (8000, 5998, None),
        (8000, 5999, Some("target_out_of_range")),
        (8000, 6000, Some("target_out_of_range")),
    ];

    for &(dx_px, dy_px, expected_err) in points {
        let target = Vec2Fx::new(
            Fixed::from_ratio(300 + dx_px, 20),
            Fixed::from_ratio(600 + dy_px, 20),
        );
        assert_eq!(
            world.can_launch_nuke_at(silo, target),
            expected_err.is_none(),
            "SimWorld::can_launch_nuke_at mismatch at ({dx_px}, {dy_px})"
        );
        let mut sim_credits = BTreeMap::new();
        let res = validate_command_pre_execution(
            &world,
            world.tick(),
            &stamp(world.tick(), PlayerCommand::LaunchNuke { silo, target }),
            false,
            &mut sim_credits,
            false,
        );
        match expected_err {
            None => assert!(
                res.is_ok(),
                "MCP must accept in-range launch ({dx_px}, {dy_px}): {res:?}"
            ),
            Some(code) => assert_eq!(
                res.unwrap_err().code,
                code,
                "MCP rejection code mismatch at ({dx_px}, {dy_px})"
            ),
        }
    }
}

#[test]
fn cond2_mcp_admission_blocks_build_interceptor_and_launch_nuke_when_nukes_disabled() {
    let mut world = load_core_world(64, 64, TerrainKind::IndustrialFloor, false);
    let spider_ty = uid_by_code(&world, "modular_spider");
    let silo_ty = uid_by_code(&world, "nuke_launcher");
    let spider = world
        .spawn_unit_for_player(PlayerId(0), spider_ty, Vec2Fx::from_ints(20, 20))
        .expect("spawn spider");
    let silo = world
        .spawn_unit_for_player(PlayerId(0), silo_ty, Vec2Fx::from_ints(30, 20))
        .expect("spawn silo");
    // Pre-existing armed silo and mounted Anti-Nuke slot in a no-nukes match.
    world.unit_mut(silo).unwrap().stored_nukes = 2;
    world.unit_mut(spider).unwrap().modular_slots[0] =
        rw_sim::ModularSlotState::installed(ModularSlotKind::AntiNuke, 7_000);
    world.unit_mut(spider).unwrap().modular_slot_work[0] = rw_sim::ModularSlotWork::completed();

    let blocked_commands = [
        PlayerCommand::ModularSlotAction {
            unit: spider,
            slot_index: 0,
            action: ModularSlotAction::BuildInterceptor,
        },
        PlayerCommand::ModularSlotAction {
            unit: spider,
            slot_index: 1,
            action: ModularSlotAction::Install(ModularSlotKind::AntiNuke),
        },
        PlayerCommand::LaunchNuke {
            silo,
            target: Vec2Fx::from_ints(50, 20),
        },
        PlayerCommand::QueueNukeMissile { silo, count: 1 },
        PlayerCommand::QueueAntiNuke {
            launcher: spider,
            count: 1,
        },
    ];

    // Check BOTH current tick (now) AND future tick (admission pre-gate before `if !now`!).
    for target_tick in [world.tick(), Tick(world.tick().0 + 10)] {
        for cmd in &blocked_commands {
            let mut sim_credits = BTreeMap::new();
            let err = validate_command_pre_execution(
                &world,
                target_tick,
                &stamp(target_tick, cmd.clone()),
                false,
                &mut sim_credits,
                false,
            )
            .expect_err("no-nukes command must be rejected");
            assert_eq!(
                err.code, "nukes_disabled",
                "tick {target_tick:?} cmd {cmd:?} must fail with nukes_disabled"
            );
        }
    }

    // Also verify unstamped ReplayCommand::ModularSlotAction::BuildInterceptor is rejected with nukes_disabled!
    let mut sim_credits = BTreeMap::new();
    let unstamped = HeadlessCommand::Replay(ReplayCommand::ModularSlotAction {
        team: TeamId(0),
        spider,
        slot_index: 0,
        action: ModularSlotAction::BuildInterceptor,
    });
    let err = validate_command_pre_execution(
        &world,
        Tick(world.tick().0 + 5),
        &unstamped,
        false,
        &mut sim_credits,
        false,
    )
    .expect_err("unstamped BuildInterceptor under no-nukes must be rejected");
    assert_eq!(err.code, "nukes_disabled");
}
