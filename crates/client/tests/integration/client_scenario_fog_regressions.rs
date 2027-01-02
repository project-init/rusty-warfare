//! Desktop client scenario, authored AI, difficulty lock, fog picking, and defeat regressions.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use rw_ai::AiDifficulty;
use rw_client::adapters::{MapCatalogEntry, SmartPathBridge};
use rw_client::audio::SynthAudioEngine;
use rw_client::input::{
    RtsInputController, find_enemy_at_world_for_player, find_visible_unit_at_world_for_player,
};
use rw_client::match_runner::{MatchOutcome, MatchRunner, resolve_save_ai_difficulties};
use rw_client::state::{ClientScreen, GameModeKind, SkirmishSetupState, SlotKind};
use rw_render::RenderQuality;
use rw_sim::{
    MapCategory, MapData, MapScenario, SimCommand, UnitVisibility,
    map::{AuthoredStartingUnit, ScenarioTeamInfo},
};
use rw_types::{
    BiomeKind, Fixed, FogMode, MatchConfig, PlayerCommand, PlayerControl, PlayerId, PlayerSlot,
    TeamId, Tick, TilePos, Vec2Fx,
};

use super::common;

fn make_scenario_entry(
    id: &str,
    map: MapData,
    category: MapCategory,
    max_players: u8,
) -> MapCatalogEntry {
    let content_hash = map.content_hash();
    MapCatalogEntry {
        id: id.to_owned(),
        name: id.to_owned(),
        category,
        biome: map.biome,
        max_players,
        team_layout: if max_players == 1 {
            String::from("solo")
        } else {
            String::from("1v1")
        },
        naval_capable: false,
        source_path: None,
        map,
        content_hash,
    }
}

fn team_info(team: u8, credits: Option<i32>, lock_ai_difficulty: Option<i32>) -> ScenarioTeamInfo {
    ScenarioTeamInfo {
        team,
        credits,
        ally_group: None,
        ai_mode: None,
        lock_ai_difficulty,
        disabled_ai: false,
        basic_ai: false,
    }
}

// ============================================================================
// Fresh client setup launches ALL 22 scripted maps + M10 Nautilus
// ============================================================================

#[test]
#[allow(clippy::too_many_lines)]
fn all_22_scripted_maps_launch_and_m10_nautilus_forms() {
    let (mut app, _dir) = common::isolated_client_app("all_22_scripted_maps");

    let scripted_indices: Vec<(usize, String, MapCategory, u8)> = app
        .maps
        .entries
        .iter()
        .enumerate()
        .filter(|(_, e)| {
            matches!(
                e.category,
                MapCategory::Campaign | MapCategory::Challenge | MapCategory::Survival
            )
        })
        .map(|(i, e)| (i, e.id.clone(), e.category, e.max_players))
        .collect();

    let campaign_count = scripted_indices
        .iter()
        .filter(|(_, _, c, _)| *c == MapCategory::Campaign)
        .count();
    let challenge_count = scripted_indices
        .iter()
        .filter(|(_, _, c, _)| *c == MapCategory::Challenge)
        .count();
    let survival_count = scripted_indices
        .iter()
        .filter(|(_, _, c, _)| *c == MapCategory::Survival)
        .count();
    assert_eq!(campaign_count, 10, "expected 10 Campaign maps in catalog");
    assert_eq!(challenge_count, 7, "expected 7 Challenge maps in catalog");
    assert_eq!(survival_count, 5, "expected 5 Survival maps in catalog");
    assert_eq!(
        scripted_indices.len(),
        22,
        "expected exactly 22 scripted maps (10 Campaign + 7 Challenge + 5 Survival)"
    );

    let mut launched_ok = 0_usize;
    let mut verified_m10_nautilus = false;

    for (idx, map_id, _cat, max_players) in scripted_indices {
        // Exact fresh client setup reproduction: reset -> select -> resize_slots(max_players) -> launch_skirmish(false)
        app.skirmish = SkirmishSetupState::default();
        app.skirmish.selected_map_idx = idx;
        app.skirmish.resize_slots(usize::from(max_players));
        app.launch_skirmish(false);

        assert_eq!(
            app.launch_error, None,
            "map '{map_id}' (max_players={max_players}) failed launch: {:?}",
            app.launch_error
        );
        assert_eq!(
            app.screen,
            ClientScreen::InGame,
            "map '{map_id}' must enter InGame screen"
        );

        app.runner.step_single_tick(RenderQuality::High);
        assert_eq!(app.runner.world.tick(), Tick(1));
        assert!(
            !app.runner.world.units().is_empty(),
            "map '{map_id}' must have live units on tick 1"
        );
        launched_ok += 1;

        if map_id == "campaign_m10_carrier_group" {
            let nautilus_ty = common::require_unit_type(app.runner.world.registry(), &["nautilus"]);
            let nautili: Vec<_> = app
                .runner
                .world
                .units()
                .dense_slice()
                .iter()
                .filter(|u| u.unit_type == nautilus_ty)
                .collect();
            let submerged = nautili.iter().find(|u| {
                (u.pos.x.to_f32() - 204.5).abs() <= 0.75 && (u.pos.y.to_f32() - 21.5).abs() <= 0.75
            });
            let surfaced = nautili.iter().find(|u| {
                (u.pos.x.to_f32() - 224.5).abs() <= 0.75 && (u.pos.y.to_f32() - 30.5).abs() <= 0.75
            });
            let sub = submerged.expect(
                "campaign_m10_carrier_group must have Nautilus near (204.5, 21.5) on tick 1",
            );
            let surf = surfaced.expect(
                "campaign_m10_carrier_group must have Nautilus near (224.5, 30.5) on tick 1",
            );
            assert!(
                sub.is_submerged,
                "Nautilus at (204.5, 21.5) must start SUBMERGED on live tick 1"
            );
            assert!(
                !surf.is_submerged,
                "Nautilus at (224.5, 30.5) must start SURFACED on live tick 1"
            );
            verified_m10_nautilus = true;
        }
    }

    assert_eq!(
        launched_ok, 22,
        "ALL 22 / 22 scripted maps must launch cleanly"
    );
    assert!(
        verified_m10_nautilus,
        "must have verified campaign_m10_carrier_group Nautilus forms"
    );

    // Ordinary 2..10 player skirmish maps still default cleanly to 2+ seats (Human + AI).
    let skirmish_entry = app
        .maps
        .entries
        .iter()
        .find(|e| e.category == MapCategory::Skirmish && e.max_players >= 2)
        .expect("at least one standard skirmish map")
        .clone();
    let mut setup = SkirmishSetupState::default();
    setup.configure_slots_for_map(&skirmish_entry);
    assert!(setup.slots.len() >= 2);
    assert_eq!(setup.slots[0].kind, SlotKind::Human);
    assert_eq!(setup.slots[1].kind, SlotKind::Ai);
}

// ============================================================================
// Authored enemy & allied armies get live AI commanders (+ save/load)
// ============================================================================

#[test]
#[allow(clippy::too_many_lines)]
fn challenge_1v3_and_campaign_m10_attach_authored_ai_and_persist() {
    let (mut app, dir) = common::isolated_client_app("authored_ai_persist");

    // 1. challenge_1v3_island: sparse authored owners 1, 2, 4 on enemy team 1
    let c_idx = app
        .maps
        .entries
        .iter()
        .position(|e| e.id == "challenge_1v3_island")
        .expect("challenge_1v3_island in catalog");
    let c_entry = app.maps.entries[c_idx].clone();
    app.skirmish = SkirmishSetupState::default();
    app.skirmish.selected_map_idx = c_idx;
    app.skirmish.resize_slots(usize::from(c_entry.max_players));
    app.launch_skirmish(false);
    assert_eq!(app.launch_error, None);

    let attached_players: BTreeSet<PlayerId> =
        app.runner.ai_commander_players().iter().copied().collect();
    for expected in [PlayerId(1), PlayerId(2), PlayerId(4)] {
        assert!(
            attached_players.contains(&expected),
            "challenge_1v3_island must attach AI commander for sparse owner {expected:?}, got {attached_players:?}"
        );
    }

    // Step tick 1 so starting forces spawn, then record initial wallets and step 240 ticks
    app.runner.step_single_tick(RenderQuality::High);
    let mut prev_credits: BTreeMap<PlayerId, i32> = [PlayerId(1), PlayerId(2), PlayerId(4)]
        .into_iter()
        .map(|p| (p, app.runner.world.player_credits(p)))
        .collect();
    let mut ai_orders_issued = false;
    let mut credit_drop_seen: BTreeSet<PlayerId> = BTreeSet::new();
    for _ in 0..240 {
        app.runner.step_single_tick(RenderQuality::High);
        for &pid in &[PlayerId(1), PlayerId(2), PlayerId(4)] {
            let cur = app.runner.world.player_credits(pid);
            if cur < prev_credits[&pid] {
                credit_drop_seen.insert(pid);
            }
            prev_credits.insert(pid, cur);
        }
        if app.runner.world.units().dense_slice().iter().any(|u| {
            matches!(u.owner, PlayerId(1 | 2 | 4))
                && (!u.production_queue.is_empty() || !matches!(u.order, rw_sim::UnitOrder::Idle))
        }) {
            ai_orders_issued = true;
        }
    }
    assert!(
        ai_orders_issued,
        "authored AI commanders on challenge_1v3_island must issue live orders/production"
    );
    assert!(
        !credit_drop_seen.is_empty(),
        "at least one authored AI owner on challenge_1v3_island must spend credits"
    );

    // Save/load round-trip preserves all 3 authored AI commanders (`1, 2, 4`)!
    let save = app
        .runner
        .capture_match_save("scen_1v3")
        .expect("capture challenge_1v3_island save");
    let saved_ai_ids: BTreeSet<PlayerId> = save
        .ai_commander_states
        .iter()
        .map(|(pid, _)| *pid)
        .collect();
    for expected in [PlayerId(1), PlayerId(2), PlayerId(4)] {
        assert!(
            saved_ai_ids.contains(&expected),
            "MatchSave must persist AI state for authored owner {expected:?}"
        );
    }
    let decoded =
        rw_net::MatchSave::from_bytes(&save.to_bytes().expect("encode save")).expect("decode save");
    let restore_sink = app.mods.build_match_mod_sink_for_mode(
        decoded.replay.header.seed,
        &decoded.replay.header.config.game_mode,
    );
    let mut restored = MatchRunner::from_match_save_with_mode(
        &decoded,
        &c_entry,
        app.mods.active_registry(),
        restore_sink,
        &BTreeMap::new(),
        RenderQuality::High,
        None,
    )
    .expect("restore challenge_1v3_island save");
    let restored_diffs = resolve_save_ai_difficulties(&decoded);
    restored.attach_ai_with_difficulties(&restored_diffs);
    restored
        .restore_saved_ai_commander_states(&decoded.ai_commander_states)
        .expect("restore saved authored AI commander states");
    let restored_ai_ids: BTreeSet<PlayerId> =
        restored.ai_commander_players().iter().copied().collect();
    for expected in [PlayerId(1), PlayerId(2), PlayerId(4)] {
        assert!(
            restored_ai_ids.contains(&expected),
            "restored save must keep live AI commander for authored owner {expected:?}, got {restored_ai_ids:?}"
        );
    }
    let save_path = dir.path().join("scen_1v3.rws");
    save.save_to_path(&save_path).expect("write save to disk");
    app.launch_match_save_from_path(&save_path)
        .expect("ClientApp::launch_match_save_from_path must restore challenge_1v3_island");
    let app_restored_ai_ids: BTreeSet<PlayerId> =
        app.runner.ai_commander_players().iter().copied().collect();
    for expected in [PlayerId(1), PlayerId(2), PlayerId(4)] {
        assert!(
            app_restored_ai_ids.contains(&expected),
            "ClientApp save reload must restore authored AI commander {expected:?}, got {app_restored_ai_ids:?}"
        );
    }

    // 2. campaign_m10_carrier_group: authored enemy owner 1 (team 1) & allied owner 3 (team 0)
    let m10_idx = app
        .maps
        .entries
        .iter()
        .position(|e| e.id == "campaign_m10_carrier_group")
        .expect("campaign_m10_carrier_group in catalog");
    let m10_max = app.maps.entries[m10_idx].max_players;
    app.skirmish = SkirmishSetupState::default();
    app.skirmish.selected_map_idx = m10_idx;
    app.skirmish.resize_slots(usize::from(m10_max));
    app.launch_skirmish(false);
    assert_eq!(app.launch_error, None);

    let m10_pairs: BTreeMap<PlayerId, TeamId> = app
        .runner
        .ai_commander_players()
        .iter()
        .copied()
        .zip(app.runner.ai_commander_teams().iter().copied())
        .collect();
    assert_eq!(
        m10_pairs.get(&PlayerId(1)),
        Some(&TeamId(1)),
        "M10 enemy owner 1 must have active AI commander on TeamId(1), got {m10_pairs:?}"
    );
    assert_eq!(
        m10_pairs.get(&PlayerId(3)),
        Some(&TeamId(0)),
        "M10 allied owner 3 must have active AI commander on TeamId(0) (intact alliance), got {m10_pairs:?}"
    );

    // 3. Survival map: dedicated wave controller must NOT get a skirmish AiCommander
    let surv_idx = app
        .maps
        .entries
        .iter()
        .position(|e| e.id == "survival_surrounded")
        .expect("survival_surrounded in catalog");
    let surv_max = app.maps.entries[surv_idx].max_players;
    app.skirmish = SkirmishSetupState::default();
    app.skirmish.selected_map_idx = surv_idx;
    app.skirmish.resize_slots(usize::from(surv_max));
    app.launch_skirmish(false);
    assert_eq!(app.launch_error, None);
    let wave_player = app
        .runner
        .world
        .survival_state()
        .expect("survival_surrounded must have SurvivalState")
        .wave_player;
    assert!(
        !app.runner.ai_commander_players().contains(&wave_player),
        "dedicated Survival wave controller {wave_player:?} must not receive a skirmish AiCommander"
    );
}

// ============================================================================
// lockAiDifficulty=3 enforces 370% income & Impossible cadence
// ============================================================================

#[test]
#[allow(clippy::too_many_lines)]
fn lock_ai_difficulty_enforces_370_pct_income_and_impossible_tier() {
    let (app, _dir) = common::isolated_client_app("locked_ai_diff");
    let reg = app.mods.active_registry();

    let build_entry = |locked: Option<i32>| {
        let mut map = MapData::flat_industrial(48, 48).with_biome(BiomeKind::NeonRidge);
        map.spawns = vec![TilePos::new(10, 24), TilePos::new(38, 24)];
        map.scenario = Some(MapScenario {
            map_type: Some(String::from("mission")),
            team_info: vec![
                team_info(0, Some(4_000), None),
                team_info(1, Some(4_000), locked),
            ],
            ..Default::default()
        });
        make_scenario_entry(
            if locked.is_some() {
                "locked_ai_fixture"
            } else {
                "unlocked_ai_fixture"
            },
            map,
            MapCategory::Campaign,
            2,
        )
    };

    let locked_entry = build_entry(Some(3));
    let unlocked_entry = build_entry(None);

    // Measure unlocked Medium (100%) baseline gross earnings over 120 ticks
    let mut base_setup = SkirmishSetupState::default();
    base_setup.resize_slots(2);
    base_setup.slots[1].difficulty = AiDifficulty::Medium;
    base_setup.seed = 9010;
    let mut base_runner = MatchRunner::start_match(
        &unlocked_entry,
        Arc::clone(&reg),
        base_setup.to_match_config(&unlocked_entry.id, unlocked_entry.biome),
        GameModeKind::Skirmish,
        RenderQuality::High,
        true,
        false,
    );
    base_runner.attach_ai_with_difficulties(&base_setup.ai_difficulties_by_player());
    base_runner.step_single_tick(RenderQuality::High);
    let base_start = base_runner.team_stats[&TeamId(1)].total_credits_earned;
    for _ in 0..120 {
        base_runner.step_single_tick(RenderQuality::High);
    }
    let medium_100_earned = base_runner.team_stats[&TeamId(1)].total_credits_earned - base_start;
    assert!(
        medium_100_earned > 0,
        "unlocked Medium baseline must accrue positive gross income"
    );

    let mut accrued_by_requested = BTreeMap::new();
    for requested_diff in [
        AiDifficulty::VeryEasy,
        AiDifficulty::Medium,
        AiDifficulty::Impossible,
    ] {
        let mut setup = SkirmishSetupState::default();
        setup.resize_slots(2);
        setup.slots[0].kind = SlotKind::Human;
        setup.slots[0].team = 0;
        setup.slots[1].kind = SlotKind::Ai;
        setup.slots[1].team = 1;
        setup.slots[1].difficulty = requested_diff;
        setup.seed = 9010;
        let cfg = setup.to_match_config(&locked_entry.id, locked_entry.biome);

        let mut runner = MatchRunner::start_match(
            &locked_entry,
            Arc::clone(&reg),
            cfg,
            GameModeKind::Skirmish,
            RenderQuality::High,
            true,
            false,
        );
        runner.attach_ai_with_difficulties(&setup.ai_difficulties_by_player());

        // Verify resolved difficulty & economy multiplier BEFORE stepping tick 1!
        assert_eq!(
            runner.ai_difficulties().get(&PlayerId(1)),
            Some(&AiDifficulty::Impossible),
            "lockAiDifficulty=3 must resolve to Impossible even when {requested_diff:?} is requested"
        );
        assert_eq!(
            runner.world.config().player_income_multiplier_pct.get(&1),
            Some(&370),
            "lockAiDifficulty=3 must enforce 370% income even when {requested_diff:?} is requested"
        );
        let cmdr_idx = runner
            .ai_commander_players()
            .iter()
            .position(|&p| p == PlayerId(1))
            .expect("AI commander for player 1");
        assert_eq!(
            runner.ai_commanders[cmdr_idx].difficulty(),
            AiDifficulty::Impossible,
            "AiCommander cadence must be Impossible"
        );

        runner.step_single_tick(RenderQuality::High);
        let start_earned = runner.team_stats[&TeamId(1)].total_credits_earned;
        for _ in 0..120 {
            runner.step_single_tick(RenderQuality::High);
        }
        let earned = runner.team_stats[&TeamId(1)].total_credits_earned - start_earned;
        accrued_by_requested.insert(requested_diff, earned);

        // Verify save/load keeps the locked Impossible tier & 370% economy!
        let save = runner
            .capture_match_save("locked_ai_save")
            .expect("capture locked save");
        let mut restored = MatchRunner::from_match_save_with_mode(
            &save,
            &locked_entry,
            Arc::clone(&reg),
            None,
            &BTreeMap::new(),
            RenderQuality::High,
            None,
        )
        .expect("restore locked save");
        let restored_diffs = resolve_save_ai_difficulties(&save);
        restored.attach_ai_with_difficulties(&restored_diffs);
        restored
            .restore_saved_ai_commander_states(&save.ai_commander_states)
            .expect("restore locked AI state");
        assert_eq!(
            restored.ai_difficulties().get(&PlayerId(1)),
            Some(&AiDifficulty::Impossible)
        );
        assert_eq!(
            restored.world.config().player_income_multiplier_pct.get(&1),
            Some(&370)
        );
    }

    let impossible_earned = accrued_by_requested[&AiDifficulty::Impossible];
    assert!(
        impossible_earned >= medium_100_earned * 3,
        "370% locked income ({impossible_earned}) must substantially exceed 100% Medium ({medium_100_earned})"
    );
    assert_eq!(
        accrued_by_requested[&AiDifficulty::VeryEasy],
        impossible_earned,
        "VeryEasy request on lockAiDifficulty=3 must accrue identical 370% income to Impossible"
    );
    assert_eq!(
        accrued_by_requested[&AiDifficulty::Medium],
        impossible_earned,
        "Medium request on lockAiDifficulty=3 must accrue identical 370% income to Impossible"
    );
}

// ============================================================================
// Mouse cursor picking & context RMB match rendered visibility
// ============================================================================

#[test]
#[allow(clippy::too_many_lines)]
fn cursor_picker_blocks_ally_only_isolated_los_and_fog_none_stealth() {
    let (app, _dir) = common::isolated_client_app("fog_picking");
    let reg = app.mods.active_registry();
    let tank_ty = common::require_unit_type(&reg, &["tank"]);
    let mut audio = SynthAudioEngine::default();
    let mut path_bridge = SmartPathBridge::new(false, false);

    // Probe 1: Human at (5,5), ally at (40,40), enemy at (42,40) in isolated FogMode::Los
    let mut iso_map = MapData::flat_industrial(64, 64).with_biome(BiomeKind::NeonRidge);
    iso_map.spawns = Vec::new();
    iso_map.scenario = Some(MapScenario {
        map_type: Some(String::from("mission")),
        share_fog_with_allies: false,
        ..Default::default()
    });
    let mut iso_cfg = MatchConfig::default_skirmish(8001, "isolated_fog_iso");
    iso_cfg.set_fog_mode(FogMode::Los);
    iso_cfg.players = vec![
        PlayerSlot {
            id: PlayerId(0),
            team: TeamId(0),
            name: String::from("Human"),
            control: PlayerControl::Human,
            color_index: 0,
        },
        PlayerSlot {
            id: PlayerId(3),
            team: TeamId(0),
            name: String::from("Ally"),
            control: PlayerControl::Ai,
            color_index: 3,
        },
        PlayerSlot {
            id: PlayerId(1),
            team: TeamId(1),
            name: String::from("Enemy"),
            control: PlayerControl::Ai,
            color_index: 1,
        },
    ];
    let iso_entry = make_scenario_entry("isolated_fog_iso", iso_map, MapCategory::Campaign, 2);
    let mut iso_runner = MatchRunner::start_match(
        &iso_entry,
        Arc::clone(&reg),
        iso_cfg,
        GameModeKind::Skirmish,
        RenderQuality::High,
        true,
        false,
    );
    let human_tank = iso_runner
        .world
        .spawn_unit_for_player(
            PlayerId(0),
            tank_ty,
            Vec2Fx::new(
                Fixed::from_int(5) + Fixed::HALF,
                Fixed::from_int(5) + Fixed::HALF,
            ),
        )
        .expect("spawn human tank");
    let _ally_tank = iso_runner
        .world
        .spawn_unit_for_player(
            PlayerId(3),
            tank_ty,
            Vec2Fx::new(
                Fixed::from_int(40) + Fixed::HALF,
                Fixed::from_int(40) + Fixed::HALF,
            ),
        )
        .expect("spawn ally tank");
    let enemy_pos = [42.5_f32, 40.5_f32];
    let enemy_tank = iso_runner
        .world
        .spawn_unit_for_player(
            PlayerId(1),
            tank_ty,
            Vec2Fx::new(
                Fixed::from_int(42) + Fixed::HALF,
                Fixed::from_int(40) + Fixed::HALF,
            ),
        )
        .expect("spawn enemy tank");
    iso_runner.step_single_tick(RenderQuality::High);

    assert_eq!(
        iso_runner.world.unit_visibility(TeamId(0), enemy_tank),
        UnitVisibility::Visible,
        "team fog must see enemy via ally at (40,40)"
    );
    assert_eq!(
        iso_runner
            .world
            .unit_visibility_for_player(PlayerId(0), enemy_tank),
        UnitVisibility::Hidden,
        "isolated player fog must hide enemy from human at (5,5)"
    );
    assert_eq!(
        iso_runner.effective_unit_visibility(enemy_tank),
        UnitVisibility::Hidden,
        "MatchRunner::effective_unit_visibility must match isolated player fog"
    );
    assert_eq!(
        find_visible_unit_at_world_for_player(
            &iso_runner.world,
            enemy_pos,
            TeamId(0),
            Some(PlayerId(0)),
            false,
            false,
            None,
            1.0,
            None,
        ),
        None,
        "cursor visible-unit picker must return None for isolated-fog enemy seen only by ally"
    );
    assert_eq!(
        find_enemy_at_world_for_player(
            &iso_runner.world,
            enemy_pos,
            TeamId(0),
            Some(PlayerId(0)),
            false,
            false,
            1.0,
        ),
        None,
        "cursor enemy picker must return None for isolated-fog enemy seen only by ally"
    );

    // Context RMB on hidden enemy must NOT issue AttackTarget!
    let mut input = RtsInputController::new(PlayerId(0), TeamId(0), [20.0, 20.0]);
    input.selected.insert(human_tank);
    let report = input.right_click_order(
        &mut iso_runner.world,
        &mut path_bridge,
        enemy_pos,
        false,
        false,
        1.0,
        &mut audio,
    );
    assert!(
        !report.commands.iter().any(|c| matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::AttackTarget { target, .. },
                ..
            } if *target == enemy_tank
        )),
        "context RMB must NOT issue AttackTarget on isolated-fog hidden enemy, got {:?}",
        report.commands
    );

    // Probe 2: FogMode::None with enemy stealth unit (no detector) -> picker returns None!
    let mut open_map = MapData::flat_industrial(64, 64).with_biome(BiomeKind::NeonRidge);
    open_map.spawns = Vec::new();
    let mut open_cfg = MatchConfig::default_skirmish(8002, "fog_none_stealth");
    open_cfg.set_fog_mode(FogMode::None);
    let open_entry = make_scenario_entry("fog_none_stealth", open_map, MapCategory::Skirmish, 2);
    let mut open_runner = MatchRunner::start_match(
        &open_entry,
        Arc::clone(&reg),
        open_cfg,
        GameModeKind::Skirmish,
        RenderQuality::High,
        true,
        false,
    );
    let open_human = open_runner
        .world
        .spawn_unit_for_player(
            PlayerId(0),
            tank_ty,
            Vec2Fx::new(
                Fixed::from_int(10) + Fixed::HALF,
                Fixed::from_int(10) + Fixed::HALF,
            ),
        )
        .expect("spawn human tank");
    let stealth_pos = [20.5_f32, 20.5_f32];
    let stealth_enemy = open_runner
        .world
        .spawn_unit_for_player(
            PlayerId(1),
            tank_ty,
            Vec2Fx::new(
                Fixed::from_int(20) + Fixed::HALF,
                Fixed::from_int(20) + Fixed::HALF,
            ),
        )
        .expect("spawn enemy tank");
    open_runner
        .world
        .unit_mut(stealth_enemy)
        .expect("stealth unit")
        .is_stealth = true;
    open_runner.step_single_tick(RenderQuality::High);

    let mut open_input = RtsInputController::new(PlayerId(0), TeamId(0), [15.0, 15.0]);
    assert_eq!(
        open_input.effective_fog_flags(&open_runner.world),
        (false, false),
        "FogMode::None must NOT set is_omni = true in effective_fog_flags"
    );
    assert_eq!(
        open_runner.world.unit_visibility(TeamId(0), stealth_enemy),
        UnitVisibility::Hidden,
        "stealth enemy without detector must be Hidden even under FogMode::None"
    );
    assert_eq!(
        find_visible_unit_at_world_for_player(
            &open_runner.world,
            stealth_pos,
            TeamId(0),
            Some(PlayerId(0)),
            false,
            false,
            None,
            1.0,
            None,
        ),
        None,
        "cursor visible-unit picker must return None for undetected stealth enemy under FogMode::None"
    );
    assert_eq!(
        find_enemy_at_world_for_player(
            &open_runner.world,
            stealth_pos,
            TeamId(0),
            Some(PlayerId(0)),
            false,
            false,
            1.0,
        ),
        None,
        "cursor enemy picker must return None for undetected stealth enemy under FogMode::None"
    );

    open_input.selected.insert(open_human);
    let open_report = open_input.right_click_order(
        &mut open_runner.world,
        &mut path_bridge,
        stealth_pos,
        false,
        false,
        1.0,
        &mut audio,
    );
    assert!(
        !open_report.commands.iter().any(|c| matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::AttackTarget { target, .. },
                ..
            } if *target == stealth_enemy
        )),
        "context RMB under FogMode::None must NOT target undetected stealth enemy"
    );
}

// ============================================================================
// Solo 1-seat mission defeat transitions ONCE without repeating
// ============================================================================

#[test]
#[allow(clippy::too_many_lines)]
fn solo_defeat_transitions_once_in_match_runner_and_persists() {
    let (app, _dir) = common::isolated_client_app("solo_defeat_latch");
    let reg = app.mods.active_registry();

    let mut map = MapData::flat_industrial(32, 32).with_biome(BiomeKind::NeonRidge);
    map.spawns = vec![TilePos::new(10, 10)];
    map.authored_starting_units = vec![AuthoredStartingUnit {
        slot: 0,
        unit_type: String::from("tank"),
        tile: TilePos::new(10, 10),
        is_command_center_marker: false,
        is_builder_marker: false,
    }];
    map.scenario = Some(MapScenario {
        map_type: Some(String::from("mission")),
        win_condition: Some(String::from("none")),
        ..Default::default()
    });
    let entry = make_scenario_entry("solo_mission_defeat", map, MapCategory::Campaign, 1);

    let mut cfg = MatchConfig::default_skirmish(11_011, &entry.id);
    cfg.players = vec![PlayerSlot {
        id: PlayerId(0),
        team: TeamId(0),
        name: String::from("Commander"),
        control: PlayerControl::Human,
        color_index: 0,
    }];
    let mut runner = MatchRunner::start_match(
        &entry,
        Arc::clone(&reg),
        cfg,
        GameModeKind::Skirmish,
        RenderQuality::High,
        true,
        false,
    );

    // Queue tick-0 surrender matching the solo mission defeat probe
    runner.pending_commands.push(SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Surrender,
    });

    let mut outcome_transitions = 0_usize;
    let mut defeat_toast_count = 0_usize;
    let mut prev_outcome = runner.match_outcome;
    for _ in 0..250 {
        runner.input.toast = None;
        runner.step_single_tick(RenderQuality::High);
        if runner.match_outcome != prev_outcome {
            outcome_transitions += 1;
            prev_outcome = runner.match_outcome;
        }
        if let Some(toast) = &runner.input.toast
            && toast.text.to_ascii_uppercase().contains("DEFEAT")
        {
            defeat_toast_count += 1;
        }
    }

    assert!(
        runner.world.is_defeat(),
        "SimWorld::is_defeat() must be true after solo mission defeat"
    );
    assert!(
        runner.world.is_match_over(),
        "SimWorld::is_match_over() must be true after solo mission defeat"
    );
    assert!(
        matches!(runner.match_outcome, Some(MatchOutcome::Defeat { .. })),
        "MatchRunner must record Defeat, got {:?}",
        runner.match_outcome
    );
    assert_eq!(
        outcome_transitions, 1,
        "match_outcome must transition ONCE to Defeat"
    );
    assert!(
        defeat_toast_count <= 1,
        "DEFEAT notification must NOT repeat (saw {defeat_toast_count} across 250 ticks)"
    );
    assert!(
        !runner.should_redact_outcome_enemies(),
        "concluded solo defeat must NOT redact post-match outcome overlay"
    );

    // Save/load preserves concluded solo defeat cleanly!
    let save = runner
        .capture_match_save("solo_defeat_save")
        .expect("capture solo defeat save");
    let restored = MatchRunner::from_match_save_with_mode(
        &save,
        &entry,
        Arc::clone(&reg),
        None,
        &BTreeMap::new(),
        RenderQuality::High,
        None,
    )
    .expect("restore solo defeat save");
    assert!(restored.world.is_defeat());
    assert!(matches!(
        restored.match_outcome,
        Some(MatchOutcome::Defeat { .. })
    ));

    // Also verify the exact 1-team zero-opponent `winner_team == None && is_defeat() == true`
    // case inside `MatchRunner`!
    let mut solo_cfg = MatchConfig::default_skirmish(11_012, &entry.id);
    solo_cfg.players = vec![PlayerSlot {
        id: PlayerId(0),
        team: TeamId(0),
        name: String::from("Commander"),
        control: PlayerControl::Human,
        color_index: 0,
    }];
    let mut solo_runner = MatchRunner::start_match(
        &entry,
        Arc::clone(&reg),
        solo_cfg.clone(),
        GameModeKind::Skirmish,
        RenderQuality::High,
        true,
        false,
    );
    solo_runner.world =
        rw_sim::SimWorld::with_world(entry.map.clone(), Arc::clone(&reg), 11_012, 1, solo_cfg);
    solo_runner.pending_commands.push(SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Surrender,
    });
    let mut solo_transitions = 0_usize;
    let mut solo_toasts = 0_usize;
    let mut solo_prev = solo_runner.match_outcome;
    for _ in 0..250 {
        solo_runner.input.toast = None;
        solo_runner.step_single_tick(RenderQuality::High);
        if solo_runner.match_outcome != solo_prev {
            solo_transitions += 1;
            solo_prev = solo_runner.match_outcome;
        }
        if let Some(toast) = &solo_runner.input.toast
            && toast.text.to_ascii_uppercase().contains("DEFEAT")
        {
            solo_toasts += 1;
        }
    }
    assert_eq!(solo_runner.world.winner_team(), None);
    assert!(solo_runner.world.is_defeat());
    assert!(solo_runner.world.is_match_over());
    assert_eq!(
        solo_runner.match_outcome,
        Some(MatchOutcome::Defeat { winner_team: None }),
        "1-team solo mission defeat must set Defeat {{ winner_team: None }}"
    );
    assert_eq!(solo_transitions, 1);
    assert!(solo_toasts <= 1);
    assert!(!solo_runner.should_redact_outcome_enemies());
}
