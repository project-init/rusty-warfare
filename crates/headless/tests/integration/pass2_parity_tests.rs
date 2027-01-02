//! Pass 2 Parity Regression Tests for Headless/MCP Placement, Draws, Save/Load AI Equivalence,
//! and Fog-Fair Replay Playback (`Areas 44, 45, 46, 63, 64, 65, 69`).

use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use rw_headless::{McpServer, diagnose_build_placement};
use rw_net::{ReplayPlayer, ReplayRecorder, ReplaySpeed};
use rw_sim::{
    MapData, SimCommand, SimWorld, VisualEffectKind, default_cyberpunk_registry, unit_ids,
};
use rw_types::{FogMode, MatchConfig, PlayerCommand, PlayerId, TeamId, TilePos, Vec2Fx};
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

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies anti-nuke nukes_disabled, robot_crab builder check, fog-fair extractor snap, and queued blueprint overlap"
)]
fn pass2_mcp_placement_anti_nuke_robot_crab_blueprint_overlap_fog_and_snap() -> TestResult {
    let mut server = McpServer::new();
    let mods_dir = core_mods_dir();

    // 1. `nukes_enabled: false` must report `"nukes_disabled"` (NOT `"footprint_blocked"`) for
    //    `anti_nuke_defense`, and `robot_crab` (`can_build_structures == false`) must reject with
    //    `"builder_cannot_build"`.
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 4201,
            "test_flat_map": true,
            "mods_dir": mods_dir,
            "nukes_enabled": false,
            "fog_mode": "los",
            "starting_credits": 25_000,
            "spawn_starting_units": true
        }),
    )?;
    let match_id = created["match_id"].as_str().ok_or("missing match_id")?;

    let state = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id }),
    )?;
    let builder_unit = state["units"]
        .as_array()
        .ok_or("missing units")?
        .iter()
        .find(|u| u["team"].as_u64() == Some(0) && u["code_name"].as_str() == Some("core:builder"))
        .ok_or("missing team 0 builder")?;
    let builder_id = builder_unit["id"].clone();
    #[expect(
        clippy::cast_possible_truncation,
        reason = "tile coordinate fits in i64"
    )]
    let bx = builder_unit["x"].as_f64().unwrap_or(10.0).floor() as i64;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "tile coordinate fits in i64"
    )]
    let by = builder_unit["y"].as_f64().unwrap_or(10.0).floor() as i64;

    let anti_diag = call_tool(
        &mut server,
        "suggest_build_tile",
        &json!({
            "match_id": match_id,
            "team": 0,
            "structure": "anti_nuke_defense",
            "builder": builder_id,
            "tile_x": bx,
            "tile_y": by,
            "respect_fog": true
        }),
    )?;
    assert_eq!(anti_diag["candidate"]["valid"].as_bool(), Some(false));
    assert_eq!(
        anti_diag["candidate"]["code"].as_str(),
        Some("nukes_disabled"),
        "anti_nuke_defense under nukes_enabled=false must report nukes_disabled: {anti_diag}"
    );

    // Spawn a `robot_crab` (build_power=1, can_build_structures=false) and verify rejection.
    let spawn_res = call_tool(
        &mut server,
        "issue_commands",
        &json!({
            "match_id": match_id,
            "commands": [{
                "type": "sandbox_spawn_unit",
                "team": 0,
                "unit_type": "robot_crab",
                "x": builder_unit["x"],
                "y": builder_unit["y"],
                "count": 1
            }]
        }),
    )?;
    assert_eq!(spawn_res["accepted_count"].as_u64(), Some(1));
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 1 }),
    )?;
    let st2 = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id }),
    )?;
    let crab_id = st2["units"]
        .as_array()
        .ok_or("missing units")?
        .iter()
        .find(|u| u["code_name"].as_str() == Some("core:robot_crab"))
        .map(|u| u["id"].clone())
        .ok_or("missing spawned robot_crab")?;

    let crab_diag = call_tool(
        &mut server,
        "suggest_build_tile",
        &json!({
            "match_id": match_id,
            "team": 0,
            "structure": "turret_t1",
            "builder": crab_id,
            "tile_x": bx,
            "tile_y": by,
            "respect_fog": true
        }),
    )?;
    assert_eq!(crab_diag["candidate"]["valid"].as_bool(), Some(false));
    assert_eq!(
        crab_diag["candidate"]["code"].as_str(),
        Some("builder_cannot_build"),
        "robot_crab must be rejected by diagnose_build_placement: {crab_diag}"
    );

    // 2. Extractor 3-tile snap parity in `suggest_build_tile` (fog-fair!):
    //    Locate one visible resource node and one unexplored resource node on the map.
    let vis_map = call_tool(
        &mut server,
        "inspect_map",
        &json!({ "match_id": match_id, "team": 0, "respect_fog": true, "include_terrain": false }),
    )?;
    let full_map = call_tool(
        &mut server,
        "inspect_map",
        &json!({ "match_id": match_id, "respect_fog": false, "include_terrain": false }),
    )?;
    let vis_nodes = vis_map["resource_nodes"]
        .as_array()
        .ok_or("missing visible resource_nodes")?;
    let all_nodes = full_map["resource_nodes"]
        .as_array()
        .ok_or("missing full resource_nodes")?;
    let vis_node = vis_nodes.first().ok_or("missing visible resource node")?;
    let vx = vis_node["tile_x"].as_i64().ok_or("vx")?;
    let vy = vis_node["tile_y"].as_i64().ok_or("vy")?;
    let snap_visible = call_tool(
        &mut server,
        "suggest_build_tile",
        &json!({
            "match_id": match_id,
            "team": 0,
            "structure": "extractor_t1",
            "tile_x": vx + 1,
            "tile_y": vy + 1,
            "respect_fog": true
        }),
    )?;
    assert_eq!(
        snap_visible["candidate"]["snapped_tile"]["tile_x"].as_i64(),
        Some(vx),
        "extractor near explored deposit must expose RW 3-tile snapped_tile: {snap_visible}"
    );
    assert_eq!(
        snap_visible["candidate"]["snapped_tile"]["tile_y"].as_i64(),
        Some(vy)
    );

    let hidden_node = all_nodes
        .iter()
        .find(|n| !vis_nodes.contains(n))
        .ok_or("missing unexplored resource node")?;
    let hx = hidden_node["tile_x"].as_i64().ok_or("hx")?;
    let hy = hidden_node["tile_y"].as_i64().ok_or("hy")?;
    let snap_unexplored = call_tool(
        &mut server,
        "suggest_build_tile",
        &json!({
            "match_id": match_id,
            "team": 0,
            "structure": "extractor_t1",
            "tile_x": hx - 1,
            "tile_y": hy,
            "respect_fog": true
        }),
    )?;
    assert_eq!(
        snap_unexplored["candidate"]["code"].as_str(),
        Some("unexplored_territory")
    );
    assert!(
        snap_unexplored["candidate"].get("snapped_tile").is_none(),
        "unexplored resource node must NEVER leak via snapped_tile: {snap_unexplored}"
    );

    // 3. Direct SimWorld unit check for friendly queued `BuildBlueprint` overlap blocking:
    let mut cfg = MatchConfig::default_skirmish(99, "bp_overlap");
    cfg.set_fog_mode(rw_types::FogMode::None);
    cfg.set_fog_mode(FogMode::None);
    let map = MapData::flat_industrial(48, 48);
    let reg = Arc::new(default_cyberpunk_registry());
    let mut world = SimWorld::with_world(map, Arc::clone(&reg), 99, 2, cfg);
    let b = world
        .spawn_unit(TeamId(0), unit_ids::BUILDER, Vec2Fx::from_ints(10, 10))
        .ok_or("spawn builder")?;
    // Make builder busy moving so `queued: true` records a `UnitOrder::BuildBlueprint` at (20, 20).
    let _ = world.step(&[
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: rw_types::OrderId(1),
                units: vec![b],
                destination: Vec2Fx::from_ints(12, 10),
                policy: rw_types::RoutePolicy::Direct,
                queued: false,
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::BuildStructure {
                builders: vec![b],
                structure_type: unit_ids::LAND_FACTORY,
                tile: TilePos::new(20, 20),
                queued: true,
            },
        },
    ]);
    let overlap_err = diagnose_build_placement(
        &world,
        TeamId(0),
        unit_ids::LAND_FACTORY,
        TilePos::new(21, 21),
        Some(b),
        true,
    );
    assert!(
        matches!(overlap_err, Err(("footprint_blocked", _))),
        "overlapping friendly queued BuildBlueprint must be rejected as footprint_blocked: {overlap_err:?}"
    );
    Ok(())
}

#[test]
fn pass2_simultaneous_hq_draw_never_reports_winner_team() -> TestResult {
    let mut server = McpServer::new();
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 5150,
            "test_flat_map": true,
            "win_condition": "CommandCenterOnly",
            "starting_units": "default",
            "spawn_starting_units": true
        }),
    )?;
    let match_id = created["match_id"].as_str().ok_or("missing match_id")?;
    let state0 = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id }),
    )?;
    let units = state0["units"].as_array().ok_or("missing units")?;
    let cc0 = units
        .iter()
        .find(|u| {
            u["team"].as_u64() == Some(0)
                && u["code_name"]
                    .as_str()
                    .is_some_and(|s| s.ends_with("command_center"))
        })
        .map(|u| u["id"].clone())
        .ok_or("missing team 0 cc")?;
    let cc1 = units
        .iter()
        .find(|u| {
            u["team"].as_u64() == Some(1)
                && u["code_name"]
                    .as_str()
                    .is_some_and(|s| s.ends_with("command_center"))
        })
        .map(|u| u["id"].clone())
        .ok_or("missing team 1 cc")?;
    let t1_other: Vec<Value> = units
        .iter()
        .filter(|u| {
            u["team"].as_u64() == Some(1)
                && u["code_name"]
                    .as_str()
                    .is_none_or(|s| !s.ends_with("command_center"))
        })
        .map(|u| u["id"].clone())
        .collect();

    // Destroy BOTH Command Centers + Team 1's remaining units on the exact same tick while Team 0
    // still owns its starting builder -> SimWorld declares a simultaneous HQ draw (`is_draw = true`).
    let mut cmds = vec![
        json!({ "type": "sandbox_destroy_unit", "unit": cc0 }),
        json!({ "type": "sandbox_destroy_unit", "unit": cc1 }),
    ];
    for uid in t1_other {
        cmds.push(json!({ "type": "sandbox_destroy_unit", "unit": uid }));
    }
    let issue_res = call_tool(
        &mut server,
        "issue_commands",
        &json!({ "match_id": match_id, "commands": cmds }),
    )?;
    assert_eq!(issue_res["rejected_count"].as_u64(), Some(0));

    let stepped = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": match_id, "ticks": 2, "stop_on_winner": true }),
    )?;
    assert_eq!(stepped["is_draw"].as_bool(), Some(false));
    assert!(stepped["winner_team"].is_null());
    let stepped = call_tool(
        &mut server,
        "step_ticks",
        &json!({"match_id":match_id,"ticks":61,"stop_on_winner":true}),
    )?;
    assert_eq!(stepped["is_draw"].as_bool(), Some(true));
    assert!(
        stepped["winner_team"].is_null(),
        "simultaneous HQ draw must NEVER report a non-null winner_team in step_ticks: {stepped}"
    );

    let inspected = call_tool(
        &mut server,
        "inspect_state",
        &json!({ "match_id": match_id }),
    )?;
    assert_eq!(inspected["is_draw"].as_bool(), Some(true));
    assert!(
        inspected["winner_team"].is_null(),
        "simultaneous HQ draw must NEVER report a non-null winner_team in inspect_state: {inspected}"
    );
    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies mid-match AI save/load equivalence, replay speed/pause/seek, and fog-filtered VFX/OrderRipple perspective"
)]
fn pass2_save_load_mid_match_ai_equivalence_and_replay_fog_vfx_seeking() -> TestResult {
    // 1. Mid-match AI save/load bit-identical equivalence across uninterrupted vs resumed play.
    let mut server = McpServer::new();
    let mods_dir = core_mods_dir();
    let created = call_tool(
        &mut server,
        "create_match",
        &json!({
            "seed": 7788,
            "test_flat_map": true,
            "mods_dir": mods_dir,
            "enable_ai_opponents": true,
            "ai_difficulty": "Hard",
            "human_teams": [],
            "starting_credits": 8_000,
            "spawn_starting_units": true
        }),
    )?;
    let orig_id = created["match_id"]
        .as_str()
        .ok_or("missing match_id")?
        .to_owned();

    // Advance 300 ticks so AI has issued builds, production queues, and movement orders.
    let _ = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": orig_id, "ticks": 300, "stop_on_winner": false }),
    )?;

    let save_path = std::env::temp_dir().join(format!(
        "rw_pass2_save_eq_{}_{}.rws",
        std::process::id(),
        7788
    ));
    let save_path_str = save_path.display().to_string();
    let _saved = call_tool(
        &mut server,
        "save_match",
        &json!({ "match_id": orig_id, "path": save_path_str }),
    )?;
    let loaded = call_tool(
        &mut server,
        "load_match",
        &json!({
            "path": save_path_str,
            "mods_dir": mods_dir,
            "enable_ai_opponents": true
        }),
    )?;
    let _ = std::fs::remove_file(&save_path);
    let resumed_id = loaded["match_id"]
        .as_str()
        .ok_or("missing resumed match_id")?
        .to_owned();

    // Advance BOTH uninterrupted and resumed matches by 240 more ticks and assert bit-identical checksums!
    let orig_after = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": orig_id, "ticks": 240, "stop_on_winner": false }),
    )?;
    let resumed_after = call_tool(
        &mut server,
        "step_ticks",
        &json!({ "match_id": resumed_id, "ticks": 240, "stop_on_winner": false }),
    )?;
    assert_eq!(
        orig_after["overall_checksum_hex"], resumed_after["overall_checksum_hex"],
        "save/load resumed AI match must match uninterrupted match bit-for-bit"
    );
    let verify = call_tool(
        &mut server,
        "verify_replay",
        &json!({ "match_id": resumed_id }),
    )?;
    assert_eq!(verify["passed"].as_bool(), Some(true));

    // 2. ReplayPlayer fog-filtered VFX/projectile parity + speed/pause/seek determinism.
    let mut cfg = MatchConfig::default_skirmish(31415, "replay_fog_fx");
    cfg.set_fog_mode(rw_types::FogMode::Los);
    cfg.set_fog_mode(FogMode::Los);
    let map = MapData::flat_industrial(64, 64);
    let reg = Arc::new(default_cyberpunk_registry());
    let mut world = SimWorld::with_world(map.clone(), Arc::clone(&reg), 31415, 2, cfg.clone());
    let mut rec = ReplayRecorder::with_defaults(cfg, map.content_hash(), reg.content_hash);
    rec.record_checkpoint(world.checksums());

    let spawn_t0 = SimCommand::SandboxSpawnUnit {
        team: TeamId(0),
        owner: None,
        unit_type: unit_ids::TANK,
        pos: Vec2Fx::from_ints(10, 10),
        count: 1,
    };
    let spawn_t1 = SimCommand::SandboxSpawnUnit {
        team: TeamId(1),
        owner: None,
        unit_type: unit_ids::TANK,
        pos: Vec2Fx::from_ints(52, 52),
        count: 1,
    };
    let rcmds = vec![
        rw_net::ReplayCommand::from_sim_command(rw_types::Tick::ZERO, PlayerId(0), 1, &spawn_t0),
        rw_net::ReplayCommand::from_sim_command(rw_types::Tick::ZERO, PlayerId(1), 2, &spawn_t1),
    ];
    let _ = world.step(&[spawn_t0, spawn_t1]);
    rec.record_tick(rw_types::Tick::ZERO, &rcmds, Some(world.checksums()));
    let mut mid_cs = world.checksums();
    for t in 1..20_u64 {
        let _ = world.step(&[]);
        rec.record_tick(rw_types::Tick(t), &[], None);
        if t == 10 {
            mid_cs = world.checksums();
        }
    }
    let final_cs = world.checksums();
    let replay = rec.finish(final_cs);

    let mut player = ReplayPlayer::with_world_assets(replay, Some(map), Some(reg))?;
    player.set_paused(true);
    assert_eq!(player.step_at_speed().map_err(|e| format!("{e:?}"))?, 0);
    player.set_paused(false);
    player.set_speed(ReplaySpeed::X4);
    assert_eq!(player.step_at_speed().map_err(|e| format!("{e:?}"))?, 4);
    player.seek(rw_types::Tick(20))?;
    assert_eq!(player.world().checksums(), final_cs);
    player.seek(rw_types::Tick(11))?;
    assert_eq!(player.world().checksums(), mid_cs);

    // Inject fogged/stealth/order-ripple VFX directly into a perspective snapshot verification:
    // Team 0 tank at (10, 10) sees (10, 10) but NOT (52, 52), and has no stealth detector.
    player.set_perspective(Some(TeamId(0)));
    player.set_respect_fog(true);
    let fog_snap = player.perspective_snapshot();
    assert!(
        fog_snap.units.iter().all(|u| u.team == TeamId(0)),
        "fog-filtered replay perspective must hide distant enemy units"
    );
    assert_eq!(fog_snap.teams.len(), 1);
    assert_eq!(fog_snap.teams[0].team, TeamId(0));

    // Verify helper behavior on live effects by ensuring enemy OrderRipple / fogged effects never
    // appear in `perspective_snapshot` after issuing an enemy Move command in fog!
    let mut cfg2 = MatchConfig::default_skirmish(27182, "replay_ripple_fx");
    cfg2.set_fog_mode(rw_types::FogMode::Los);
    cfg2.set_fog_mode(FogMode::Los);
    let map2 = MapData::flat_industrial(64, 64);
    let reg2 = Arc::new(default_cyberpunk_registry());
    let mut world2 = SimWorld::with_world(map2.clone(), Arc::clone(&reg2), 27182, 2, cfg2.clone());
    let mut recorder2 = ReplayRecorder::with_defaults(cfg2, map2.content_hash(), reg2.content_hash);
    recorder2.record_checkpoint(world2.checksums());
    let c0 = SimCommand::SandboxSpawnUnit {
        team: TeamId(0),
        owner: None,
        unit_type: unit_ids::TANK,
        pos: Vec2Fx::from_ints(10, 10),
        count: 1,
    };
    let c1 = SimCommand::SandboxSpawnUnit {
        team: TeamId(1),
        owner: None,
        unit_type: unit_ids::TANK,
        pos: Vec2Fx::from_ints(52, 52),
        count: 1,
    };
    let _ = world2.step(&[c0.clone(), c1.clone()]);
    let r0 = vec![
        rw_net::ReplayCommand::from_sim_command(rw_types::Tick::ZERO, PlayerId(0), 1, &c0),
        rw_net::ReplayCommand::from_sim_command(rw_types::Tick::ZERO, PlayerId(1), 2, &c1),
    ];
    recorder2.record_tick(rw_types::Tick::ZERO, &r0, Some(world2.checksums()));
    let enemy_id = world2
        .units()
        .dense_slice()
        .iter()
        .find(|u| u.team == TeamId(1))
        .map(|u| u.id)
        .ok_or("missing enemy tank")?;
    let move_enemy = SimCommand::Player {
        player: PlayerId(1),
        command: PlayerCommand::Move {
            order_id: rw_types::OrderId(7),
            units: vec![enemy_id],
            destination: Vec2Fx::from_ints(10, 10),
            policy: rw_types::RoutePolicy::Direct,
            queued: false,
        },
    };
    let r1 = vec![rw_net::ReplayCommand::from_sim_command(
        rw_types::Tick(1),
        PlayerId(1),
        3,
        &move_enemy,
    )];
    let _ = world2.step(&[move_enemy]);
    recorder2.record_tick(rw_types::Tick(1), &r1, Some(world2.checksums()));
    let replay2 = recorder2.finish(world2.checksums());
    let mut p2 = ReplayPlayer::with_world_assets(replay2, Some(map2), Some(reg2))?;
    p2.seek(rw_types::Tick(2))?;
    p2.set_perspective(Some(TeamId(0)));
    p2.set_respect_fog(true);
    let snap2 = p2.perspective_snapshot();
    assert!(
        !snap2.active_effects.iter().any(
            |fx| matches!(fx.kind, VisualEffectKind::OrderRipple { team, .. } if team != TeamId(0))
        ),
        "enemy OrderRipple on visible tile must be hidden from Team 0 replay perspective: {:?}",
        snap2.active_effects
    );
    Ok(())
}
