//! Comprehensive parity and regression tests for Survival Wave Mode (`P1-31` / `A0141`).

#![expect(
    clippy::expect_used,
    reason = "test assertions unwrap setup fixtures and expected results"
)]

use std::path::Path;
use std::sync::{Arc, OnceLock};

use rw_modding::ModLoader;
use rw_sim::tmx::{load_tmx_map, parse_tmx_str};
use rw_sim::{
    MapData, MapScenario, SURVIVAL_WAVE_ALLY_GROUP, SimWorld, TickEvents, UnitOrder, WaveGroup,
    not_rand_int, parse_custom_survival_waves, parse_roster_spec,
};
use rw_types::{
    BakedRegistry, MatchConfig, ModeRules, PlayerControl, PlayerId, PlayerSlot, TeamId, Tick,
    TilePos, Vec2Fx, WinCondition,
};

fn core_registry() -> &'static Arc<BakedRegistry> {
    static REG: OnceLock<Arc<BakedRegistry>> = OnceLock::new();
    REG.get_or_init(|| {
        let pack = ModLoader::new()
            .load_directory(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods"))
            .expect("load core mod pack");
        Arc::new(pack.registry)
    })
}

fn core_uid(code_name: &str) -> rw_types::UnitTypeId {
    core_registry()
        .unit_by_code_name(code_name)
        .expect("core unit present in registry")
        .id
}

fn survival_config(seed: u64, classic: bool, difficulty: i8) -> MatchConfig {
    let mut cfg = MatchConfig::default_skirmish(seed, "survival_test");
    cfg.game_mode = String::from("survival");
    cfg.starting_credits = 2_100;
    cfg.win_condition = WinCondition::CommandCenterOnly;
    cfg.players = vec![PlayerSlot {
        id: PlayerId(0),
        team: TeamId(0),
        name: String::from("Defender"),
        control: PlayerControl::Human,
        color_index: 0,
    }];
    cfg.mode_rules = Some(ModeRules {
        is_survival: true,
        survival_classic_waves: classic,
        survival_difficulty: difficulty,
        ..ModeRules::default()
    });
    cfg
}

#[test]
fn survival_spawn_vector_matches_p1_31_exact_coordinates_headings_and_markers() {
    // P1-31 vector: seed=127, tick=0, groups of 2 then 1 at (0, 0) on a map >= 100 px wide/high:
    // expect (42, 0, -19 deg), (0, 0, -136 deg), (0, 59, -173 deg), markers on units 1 and 3.
    let map = MapData::flat_industrial(16, 16); // 320x320 px
    let cfg = survival_config(127, false, 0);
    let mut world = SimWorld::with_world(map, Arc::clone(core_registry()), 127, 2, cfg);

    assert_eq!(world.tick(), Tick::ZERO);
    let tank = core_uid("core:tank");
    let hover = core_uid("core:hovertank");
    let mut events = TickEvents::new(Tick::ZERO);
    let records = world.survival_spawn_wave_at(
        &[
            WaveGroup {
                unit_type: tank,
                count: 2,
            },
            WaveGroup {
                unit_type: hover,
                count: 1,
            },
        ],
        [0.0, 0.0],
        &mut events,
    );

    assert_eq!(records.len(), 3);
    assert_eq!(records[0].x_px, 42.0);
    assert_eq!(records[0].y_px, 0.0);
    assert_eq!(records[0].heading_deg, -19.0);
    assert!(records[0].has_minimap_marker);

    assert_eq!(records[1].x_px, 0.0);
    assert_eq!(records[1].y_px, 0.0);
    assert_eq!(records[1].heading_deg, -136.0);
    assert!(!records[1].has_minimap_marker);

    assert_eq!(records[2].x_px, 0.0);
    assert_eq!(records[2].y_px, 59.0);
    assert_eq!(records[2].heading_deg, -173.0);
    assert!(records[2].has_minimap_marker);

    let state = world.survival_state().expect("survival state active");
    assert_eq!(state.active_markers.len(), 2);
    assert_eq!(state.active_markers[0].unit, records[0].unit);
    assert_eq!(state.active_markers[1].unit, records[2].unit);

    // Pings emitted only for group leaders (units 1 and 3).
    assert_eq!(events.pings.len(), 2);
}

#[test]
fn survival_far_corner_clamping_and_empty_group_handling() {
    let map = MapData::flat_industrial(16, 12); // 320x240 px
    let cfg = survival_config(127, false, 0);
    let mut world = SimWorld::with_world(map, Arc::clone(core_registry()), 127, 2, cfg);

    let tank = core_uid("core:tank");
    let mut events = TickEvents::new(Tick::ZERO);
    // Empty group before a populated group must emit no units/markers and must not advance salt.
    let records = world.survival_spawn_wave_at(
        &[
            WaveGroup {
                unit_type: tank,
                count: 0,
            },
            WaveGroup {
                unit_type: tank,
                count: 2,
            },
        ],
        [320.0, 240.0],
        &mut events,
    );

    assert_eq!(records.len(), 2);
    // Unit 1: dx = +42 -> 362 clamped to 320.0; dy = -45 -> 195.0; heading = -19.0
    assert_eq!(records[0].x_px, 320.0);
    assert_eq!(records[0].y_px, 195.0);
    assert_eq!(records[0].heading_deg, -19.0);
    assert!(records[0].has_minimap_marker);

    // Unit 2: dx = -35 -> 285.0; dy = 33 - 85 = -52 -> 188.0; heading = -136.0
    assert_eq!(records[1].x_px, 285.0);
    assert_eq!(records[1].y_px, 188.0);
    assert_eq!(records[1].heading_deg, -136.0);
    assert!(!records[1].has_minimap_marker);

    assert_eq!(world.survival_state().unwrap().active_markers.len(), 1);
    assert_eq!(not_rand_int(127, 0, 5, 5, 0), 5);
    assert_eq!(not_rand_int(127, 0, 10, 5, 0), 10);
}

#[test]
fn survival_initial_clocks_and_inter_wave_difficulty_scaling() {
    let map = MapData::flat_industrial(32, 32);
    let reg = Arc::clone(core_registry());

    // Modern difficulty 0 -> 1200 ticks initial, 1800 ticks inter-wave.
    let mut w_med = SimWorld::with_world(
        map.clone(),
        Arc::clone(&reg),
        7,
        2,
        survival_config(7, false, 0),
    );
    assert_eq!(w_med.survival_state().unwrap().timer_ticks, 1_200.0);
    for _ in 0..1_200 {
        w_med.step_tick();
    }
    assert_eq!(w_med.survival_state().unwrap().wave_number, 1);
    assert_eq!(w_med.survival_state().unwrap().timer_ticks, 1_800.0);
    assert_eq!(w_med.survival_state().unwrap().banner_ticks, 180.0);

    // Modern negative difficulty (-1, -2) -> 3000 ticks initial, +540/+1080 inter-wave.
    let mut w_easy = SimWorld::with_world(
        map.clone(),
        Arc::clone(&reg),
        7,
        2,
        survival_config(7, false, -1),
    );
    assert_eq!(w_easy.survival_state().unwrap().timer_ticks, 3_000.0);
    for _ in 0..3_000 {
        w_easy.step_tick();
    }
    assert_eq!(w_easy.survival_state().unwrap().wave_number, 1);
    assert_eq!(w_easy.survival_state().unwrap().timer_ticks, 2_340.0);

    let mut w_very_easy = SimWorld::with_world(
        map.clone(),
        Arc::clone(&reg),
        7,
        2,
        survival_config(7, false, -2),
    );
    assert_eq!(w_very_easy.survival_state().unwrap().timer_ticks, 3_000.0);
    for _ in 0..3_000 {
        w_very_easy.step_tick();
    }
    assert_eq!(w_very_easy.survival_state().unwrap().timer_ticks, 2_880.0);

    // Modern positive difficulty (+3) -> 1200 ticks initial, 1800 - 540 = 1260 inter-wave.
    let mut w_imp = SimWorld::with_world(
        map.clone(),
        Arc::clone(&reg),
        7,
        2,
        survival_config(7, false, 3),
    );
    assert_eq!(w_imp.survival_state().unwrap().timer_ticks, 1_200.0);
    for _ in 0..1_200 {
        w_imp.step_tick();
    }
    assert_eq!(w_imp.survival_state().unwrap().timer_ticks, 1_260.0);

    // Classic waves -> 3000 ticks initial, 1800 ticks inter-wave even with positive difficulty.
    let mut w_classic = SimWorld::with_world(map, reg, 7, 2, survival_config(7, true, 2));
    assert_eq!(w_classic.survival_state().unwrap().timer_ticks, 3_000.0);
    for _ in 0..3_000 {
        w_classic.step_tick();
    }
    assert_eq!(w_classic.survival_state().unwrap().wave_number, 1);
    assert_eq!(w_classic.survival_state().unwrap().timer_ticks, 1_800.0);
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies full modern and classic wave progression state machines end-to-end"
)]
fn survival_modern_and_classic_progression_rosters_and_boss_waves() {
    let map = MapData::flat_industrial(32, 32);
    let reg = Arc::clone(core_registry());

    // 1. Modern progression: verify 11-entry normal roster, secondary at u > 15, boss at u = 99, 199, 299.
    let w_mod = SimWorld::with_world(
        map.clone(),
        Arc::clone(&reg),
        99,
        2,
        survival_config(99, false, 0),
    );
    let mut state = w_mod.survival_state().unwrap().clone();
    assert_eq!(state.normal_roster.len(), 11);
    assert_eq!(state.boss_roster.len(), 2);

    let expected_normal_order = [
        "core:scout",
        "core:tank",
        "core:basic_mech",
        "core:light_gunship",
        "core:hovertank",
        "core:helicopter",
        "core:heavy_tank",
        "core:heavy_hovertank",
        "core:gunship",
        "core:plasma_tank",
        "core:missile_airship",
    ];
    for (idx, code_name) in expected_normal_order.iter().enumerate() {
        assert_eq!(state.normal_roster[idx].unit_type, core_uid(code_name));
    }

    // u = 0..=15 has exactly 1 group; u = 16 introduces secondary group.
    for u in 0..=15 {
        let wave = state.compose_modern_wave(true);
        assert!(!wave.is_boss);
        assert_eq!(wave.groups.len(), 1, "u={u} should have 1 group");
        assert_eq!(
            wave.groups[0].unit_type,
            core_uid(expected_normal_order[u % 11])
        );
    }
    let wave_16 = state.compose_modern_wave(true);
    assert!(!wave_16.is_boss);
    // Primary u=16 -> idx 5 (helicopter), secondary (16 * 1.1) as i32 - 11 = 6 (heavy_tank).
    assert_eq!(wave_16.groups.len(), 2);
    assert_eq!(wave_16.groups[0].unit_type, core_uid("core:helicopter"));
    assert_eq!(wave_16.groups[1].unit_type, core_uid("core:heavy_tank"));

    // Fast-forward to u = 99 (boss wave 1: experimental_tank) and u = 199 (boss wave 2: shielded_hovertank).
    state.wave_stage = 99;
    let first_boss = state.compose_modern_wave(false);
    assert!(first_boss.is_boss);
    assert_eq!(
        first_boss.groups[0].unit_type,
        core_uid("core:experimental_tank")
    );
    assert_eq!(first_boss.groups[0].count, 1);

    state.wave_stage = 199;
    let second_boss = state.compose_modern_wave(false);
    assert!(second_boss.is_boss);
    assert_eq!(
        second_boss.groups[0].unit_type,
        core_uid("core:shielded_hovertank")
    );
    assert_eq!(second_boss.groups[0].count, 1);

    state.wave_stage = 299;
    let third_boss = state.compose_modern_wave(false);
    assert!(third_boss.is_boss);
    assert_eq!(
        third_boss.groups[0].unit_type,
        core_uid("core:experimental_tank")
    );
    assert_eq!(third_boss.groups[0].count, 2);

    // 2. Classic progression state machine (u, v, w) + bug-wave override.
    let mut w_classic =
        SimWorld::with_world(map, Arc::clone(&reg), 99, 2, survival_config(99, true, 0));
    let mut cs = w_classic.survival_state().unwrap().clone();
    // w=1: 3x tank, 2x hovertank, 2x helicopter -> wraps to v=4, w=2.
    let c1 = cs.compose_classic_wave(&reg, true);
    assert_eq!(
        c1.groups,
        vec![WaveGroup {
            unit_type: core_uid("core:tank"),
            count: 3
        }]
    );
    let c2 = cs.compose_classic_wave(&reg, true);
    assert_eq!(
        c2.groups,
        vec![WaveGroup {
            unit_type: core_uid("core:hovertank"),
            count: 2
        }]
    );
    let c3 = cs.compose_classic_wave(&reg, true);
    assert_eq!(
        c3.groups,
        vec![WaveGroup {
            unit_type: core_uid("core:helicopter"),
            count: 2
        }]
    );
    assert_eq!((cs.wave_stage, cs.wave_base_count, cs.wave_tier), (0, 4, 2));

    // w=2: 5x tank, 4x hovertank, 4x helicopter, 2x heavy_tank, 2x gunship (even w).
    let _ = cs.compose_classic_wave(&reg, true); // u=0
    let _ = cs.compose_classic_wave(&reg, true); // u=1
    let _ = cs.compose_classic_wave(&reg, true); // u=2
    let c_w2_u3 = cs.compose_classic_wave(&reg, true);
    assert_eq!(
        c_w2_u3.groups,
        vec![WaveGroup {
            unit_type: core_uid("core:heavy_tank"),
            count: 2
        }]
    );
    let c_w2_u4 = cs.compose_classic_wave(&reg, true);
    assert_eq!(
        c_w2_u4.groups,
        vec![WaveGroup {
            unit_type: core_uid("core:gunship"),
            count: 2
        }]
    );
    assert_eq!((cs.wave_stage, cs.wave_base_count, cs.wave_tier), (0, 6, 3));

    // w=3, u=4 -> heavy_hovertank (odd w).
    cs.wave_stage = 4;
    let c_w3_u4 = cs.compose_classic_wave(&reg, true);
    assert_eq!(
        c_w3_u4.groups,
        vec![WaveGroup {
            unit_type: core_uid("core:heavy_hovertank"),
            count: 3
        }]
    );

    // w=5, u=5 -> boss experimental_tank!
    cs.wave_tier = 5;
    cs.wave_stage = 5;
    let c_boss = cs.compose_classic_wave(&reg, true);
    assert!(c_boss.is_boss);
    assert_eq!(
        c_boss.groups,
        vec![WaveGroup {
            unit_type: core_uid("core:experimental_tank"),
            count: 1
        }]
    );
    assert_eq!((cs.wave_stage, cs.wave_tier), (0, 6));

    // Bug wave override produces core:ladybug.
    w_classic.set_survival_bug_waves(true);
    let preview = w_classic.survival_next_wave_preview().unwrap();
    assert!(
        preview.to_ascii_lowercase().contains("ladybug"),
        "expected ladybug preview, got {preview}"
    );

    // Declarative roster parser resolves custom specs cleanly.
    let parsed = parse_roster_spec("core:tank:1.5, core:gunship:0.5", &reg);
    assert_eq!(parsed.len(), 2);
    assert_eq!(parsed[0].unit_type, core_uid("core:tank"));
    assert_eq!(parsed[1].unit_type, core_uid("core:gunship"));
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end TMX survival map fixture covering triggers, lockSpawn/unlockSpawn, and victory"
)]
fn survival_tmx_trigger_parsing_custom_waves_lock_unlock_and_victory() {
    let survival_tmx = r#"<?xml version="1.0" encoding="UTF-8"?>
<map version="1.10" orientation="orthogonal" renderorder="right-down" width="16" height="16" tilewidth="20" tileheight="20">
  <properties>
    <property name="id" value="tmx_survival_test"/>
    <property name="name" value="Survival Test Arena"/>
    <property name="biome" value="NeonRidge"/>
  </properties>
  <layer id="1" name="terrain" width="16" height="16">
    <data encoding="csv">
1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1
    </data>
  </layer>
  <objectgroup id="2" name="spawns">
    <object id="1" name="spawn_1" x="60" y="160">
      <properties><property name="slot" value="1"/><property name="team" value="1"/></properties>
    </object>
  </objectgroup>
  <objectgroup id="3" name="triggers">
    <object id="10" name="map_info" x="0" y="0">
      <properties>
        <property name="type" value="survival"/>
        <property name="survivalWavesClassic" value="false"/>
        <property name="winCondition" value="none"/>
        <property name="loseCondition" value="commandCenter"/>
        <property name="introText" value="Hold the line!\nSurvive all waves."/>
        <property name="shareFogWithAllies" value="true"/>
        <property name="survivalWaves">+0:01 Opening Raid [lockSpawn] - 2 tank, 1 lightGunship
+2 Followup [unlockSpawn] - 1 mechGun, 1 heavyTank
+1 Final Stand [win,noTimer]</property>
      </properties>
    </object>
    <object id="11" name="attack_point" x="280" y="40"/>
    <object id="12" name="attack_point" x="280" y="280"/>
    <object id="13" name="attack_point" x="160" y="40"/>
    <object id="14" name="team_0" type="team_info" x="0" y="0">
      <properties>
        <property name="team" value="0"/>
        <property name="credits" value="3500"/>
        <property name="allyGroup" value="0"/>
      </properties>
    </object>
    <object id="15" name="team_1" type="team_info" x="0" y="0">
      <properties>
        <property name="team" value="1"/>
        <property name="ai" value="survival"/>
        <property name="allyGroup" value="100"/>
        <property name="lockAiDifficulty" value="1"/>
      </properties>
    </object>
    <object id="16" name="camera_start" x="100" y="160"/>
  </objectgroup>
</map>"#;

    let loaded = parse_tmx_str(survival_tmx, "tmx_survival_test").expect("parse survival TMX");
    let scenario = loaded.map.scenario.as_ref().expect("scenario parsed");
    assert!(scenario.is_survival());
    assert!(!scenario.survival_waves_classic);
    assert!(scenario.share_fog_with_allies);
    assert_eq!(scenario.win_condition.as_deref(), Some("none"));
    assert_eq!(scenario.lose_condition.as_deref(), Some("commandCenter"));
    assert_eq!(
        scenario.intro_text.as_deref(),
        Some("Hold the line!\nSurvive all waves.")
    );
    assert_eq!(
        scenario.attack_points,
        vec![[280.0, 40.0], [280.0, 280.0], [160.0, 40.0]]
    );
    assert_eq!(scenario.camera_start, Some([100.0, 160.0]));
    assert_eq!(scenario.team_info.len(), 2);
    assert_eq!(scenario.team_info[0].credits, Some(3_500));
    assert_eq!(scenario.team_info[1].ai_mode.as_deref(), Some("survival"));
    assert_eq!(scenario.team_info[1].lock_ai_difficulty, Some(1));

    let parsed =
        parse_custom_survival_waves(scenario.survival_waves.as_deref().unwrap(), core_registry());
    assert_eq!(parsed.len(), 3);
    assert_eq!(parsed[0].activate_sec, 1);
    assert!(parsed[0].lock_spawn);
    assert_eq!(parsed[0].groups[0].unit_type, core_uid("core:tank"));
    assert_eq!(
        parsed[0].groups[1].unit_type,
        core_uid("core:light_gunship")
    );
    assert_eq!(parsed[1].activate_sec, 3);
    assert!(parsed[1].unlock_spawn);
    assert_eq!(parsed[1].groups[0].unit_type, core_uid("core:basic_mech"));
    assert_eq!(parsed[1].groups[1].unit_type, core_uid("core:heavy_tank"));
    assert_eq!(parsed[2].activate_sec, 4);
    assert!(parsed[2].no_timer);

    // Run live match from parsed TMX survival map (even with standard_skirmish MatchConfig, map_info activates survival).
    let mut cfg = MatchConfig::default_skirmish(55, "tmx_survival_test");
    cfg.players = vec![PlayerSlot {
        id: PlayerId(0),
        team: TeamId(0),
        name: String::from("Defender"),
        control: PlayerControl::Human,
        color_index: 0,
    }];
    let mut world = SimWorld::with_world(loaded.map, Arc::clone(core_registry()), 55, 2, cfg);
    assert_eq!(world.team_credits(TeamId(0)), 3_500);
    world
        .spawn_unit(
            TeamId(0),
            core_uid("core:command_center"),
            Vec2Fx::from_ints(3, 8),
        )
        .expect("spawn defender CC");

    // Step past 1s -> Wave 1 activates (2 tanks + 1 light gunship) and locks spawn!
    for _ in 0..65 {
        world.step_tick();
    }
    let s1 = world.survival_state().unwrap();
    assert_eq!(s1.wave_number, 1);
    assert!(s1.spawn_locked);
    let locked_pt = s1.active_spawn_point;

    // Step past 3s -> Wave 2 activates at locked_pt and unlocks spawn!
    for _ in 0..125 {
        world.step_tick();
    }
    let s2 = world.survival_state().unwrap();
    assert_eq!(s2.wave_number, 2);
    assert!(!s2.spawn_locked);
    assert_eq!(s2.active_spawn_point, locked_pt);

    // Step past 4s -> Wave 3 activates, then custom script victory triggers!
    for _ in 0..70 {
        world.step_tick();
    }
    assert_eq!(world.survival_state().unwrap().wave_number, 3);
    assert_eq!(world.winner_team(), Some(TeamId(0)));
}

#[test]
fn survival_dedicated_wave_seat_preserves_existing_seats_and_coop_allies() {
    let map = MapData::flat_industrial(32, 32);
    let reg = Arc::clone(core_registry());

    // 1. Missing player 1 -> creates PlayerId(1) on TeamId(1) in alliance 100.
    let w_missing = SimWorld::with_world(
        map.clone(),
        Arc::clone(&reg),
        10,
        1,
        survival_config(10, false, 0),
    );
    let st_missing = w_missing.survival_state().unwrap();
    assert_eq!(st_missing.wave_player, PlayerId(1));
    assert_eq!(st_missing.wave_team, TeamId(1));
    assert_eq!(st_missing.wave_ally_group, SURVIVAL_WAVE_ALLY_GROUP);
    assert!(st_missing.created_wave_side);

    // 2. Existing hostile AI seat on player 1 -> reused without overwriting.
    let mut cfg_existing_ai = survival_config(10, false, 0);
    cfg_existing_ai.players.push(PlayerSlot {
        id: PlayerId(1),
        team: TeamId(1),
        name: String::from("ExistingAI"),
        control: PlayerControl::Ai,
        color_index: 1,
    });
    let w_existing = SimWorld::with_world(map.clone(), Arc::clone(&reg), 10, 2, cfg_existing_ai);
    let st_existing = w_existing.survival_state().unwrap();
    assert_eq!(st_existing.wave_player, PlayerId(1));
    assert_eq!(st_existing.wave_team, TeamId(1));
    assert!(!st_existing.created_wave_side);
    assert_eq!(w_existing.config().players[1].name, "ExistingAI");

    // 3. Co-op: Player 0 & Player 1 both Humans on Team 0 -> MUST NOT clobber Player 1!
    let mut cfg_coop = survival_config(10, false, 0);
    cfg_coop.players.push(PlayerSlot {
        id: PlayerId(1),
        team: TeamId(0),
        name: String::from("CoopAlly"),
        control: PlayerControl::Human,
        color_index: 2,
    });
    let w_coop = SimWorld::with_world(map.clone(), Arc::clone(&reg), 10, 2, cfg_coop);
    let st_coop = w_coop.survival_state().unwrap();
    assert_eq!(st_coop.wave_player, PlayerId(2));
    assert_eq!(st_coop.wave_team, TeamId(1));
    assert_eq!(st_coop.wave_ally_group, SURVIVAL_WAVE_ALLY_GROUP);
    assert!(st_coop.created_wave_side);
    assert_eq!(w_coop.config().players[1].name, "CoopAlly");
    assert_eq!(w_coop.config().players[1].team, TeamId(0));

    // 4. Existing Human on Player 1 Team 1 -> allocates fresh hostile Player 2 Team 2!
    let mut cfg_two_humans = survival_config(10, false, 0);
    cfg_two_humans.players.push(PlayerSlot {
        id: PlayerId(1),
        team: TeamId(1),
        name: String::from("HumanTwo"),
        control: PlayerControl::Human,
        color_index: 1,
    });
    let w_two = SimWorld::with_world(map, reg, 10, 2, cfg_two_humans);
    let st_two = w_two.survival_state().unwrap();
    assert_eq!(st_two.wave_player, PlayerId(2));
    assert_eq!(st_two.wave_team, TeamId(2));
    assert!(st_two.created_wave_side);
    assert_eq!(w_two.config().players[1].name, "HumanTwo");
}

#[test]
fn survival_wave_units_actively_attack_defender_and_cc_loss_triggers_defeat() {
    let mut map = MapData::flat_industrial(32, 32);
    map.scenario = Some(MapScenario {
        map_type: Some(String::from("survival")),
        attack_points: vec![[560.0, 320.0]],
        ..MapScenario::default()
    });
    let cfg = survival_config(42, false, 0);
    let mut world = SimWorld::with_world(map, Arc::clone(core_registry()), 42, 2, cfg);

    let cc = world
        .spawn_unit(
            TeamId(0),
            core_uid("core:command_center"),
            Vec2Fx::from_ints(4, 16),
        )
        .expect("spawn defender CC");

    // Advance to Wave 1 spawn + 90 ticks for autonomous wave AI attack cadence.
    for _ in 0..1_290 {
        world.step_tick();
    }
    let st = world.survival_state().unwrap();
    assert_eq!(st.wave_number, 1);
    assert!(!st.defeated);
    assert!(
        !world.is_match_over(),
        "spawning waves must never falsely declare defender victory"
    );

    let wave_team = st.wave_team;
    let wave_units: Vec<_> = world
        .units()
        .iter()
        .filter(|(_, u)| u.team == wave_team)
        .collect();
    assert!(!wave_units.is_empty(), "Wave 1 must spawn hostile units");
    assert!(
        wave_units
            .iter()
            .any(|(_, u)| matches!(u.order, UnitOrder::AttackMove { .. })),
        "wave units must receive autonomous AttackMove orders toward defender"
    );

    // Destroy defender CC -> defeat triggers on scheduled check and halts further waves!
    let _ = world.step(&[rw_sim::SimCommand::SandboxDestroyUnit { unit: cc }]);
    for _ in 0..65 {
        world.step_tick();
    }
    let st_after = world.survival_state().unwrap();
    assert!(st_after.defeated);
    assert_eq!(world.winner_team(), Some(wave_team));
    let frozen_wave = st_after.wave_number;

    for _ in 0..2_000 {
        world.step_tick();
    }
    assert_eq!(
        world.survival_state().unwrap().wave_number,
        frozen_wave,
        "waves must not spawn after defeat"
    );
}

#[test]
fn plain_skirmish_and_sandbox_never_spawn_waves_and_shipped_maps_work() {
    // 1. Plain skirmish and sandbox have survival_state == None and emit zero waves.
    let map = MapData::flat_industrial(32, 32);
    let reg = Arc::clone(core_registry());

    let mut skirmish = SimWorld::with_world(
        map.clone(),
        Arc::clone(&reg),
        123,
        2,
        MatchConfig::default_skirmish(123, "plain_skirmish"),
    );
    assert!(skirmish.survival_state().is_none());
    assert!(skirmish.survival_next_wave_preview().is_none());
    let _ = skirmish.step_ticks(3_100);
    assert_eq!(skirmish.units().len(), 0);

    let mut sb_cfg = MatchConfig::default_skirmish(123, "plain_sandbox");
    sb_cfg.game_mode = String::from("sandbox");
    sb_cfg.mode_rules = Some(ModeRules {
        is_sandbox: true,
        ..ModeRules::default()
    });
    let mut sandbox = SimWorld::with_world(map, Arc::clone(&reg), 123, 2, sb_cfg);
    assert!(sandbox.survival_state().is_none());
    let _ = sandbox.step_ticks(1_300);
    assert_eq!(sandbox.units().len(), 0);

    // 2. Load a real shipped skirmish TMX map: scenario must stay None, and launching Survival
    //    on it derives deterministic arrival points from non-defender spawns and spawns Wave 1!
    let maps_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../maps");
    let first_tmx = std::fs::read_dir(&maps_dir)
        .expect("read maps dir")
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e == "tmx"))
        .min()
        .expect("at least one shipped TMX map");
    let loaded = load_tmx_map(&first_tmx).expect("load shipped TMX");
    assert!(
        loaded.map.scenario.is_none(),
        "shipped skirmish map {} must have scenario == None",
        first_tmx.display()
    );
    let mut surv_world =
        SimWorld::with_world(loaded.map, reg, 500, 2, survival_config(500, false, 0));
    let surv = surv_world
        .survival_state()
        .expect("survival active on shipped map");
    assert_ne!(surv.spawn_points.len(), 0);
    let _ = surv_world.step_ticks(1_205);
    assert_eq!(surv_world.survival_state().unwrap().wave_number, 1);
    assert!(!surv_world.units().is_empty());

    // 3. Survival map with spawns + no attack_points uses fallback perimeter when all spawns occupied.
    let mut single_spawn_map = MapData::flat_industrial(24, 24);
    single_spawn_map.spawns = vec![TilePos::new(12, 12)];
    let perimeter_world = SimWorld::with_world(
        single_spawn_map,
        Arc::clone(core_registry()),
        1,
        2,
        survival_config(1, false, 0),
    );
    assert_eq!(
        perimeter_world.survival_state().unwrap().spawn_points.len(),
        4
    );
}

#[test]
fn modular_spider_sandbox_stockpile_ordnance_persists_across_ticks() {
    use rw_sim::SimCommand;
    use rw_types::{ModularSlotKind, Vec2Fx};

    let reg = Arc::clone(core_registry());
    let spider_type = core_uid("core:modular_spider");
    let mut world = SimWorld::with_world(
        MapData::flat_industrial(24, 24),
        reg,
        99,
        2,
        MatchConfig::default_skirmish(99, "modular_ordnance_test"),
    );
    let spider = world
        .spawn_unit(TeamId(0), spider_type, Vec2Fx::from_ints(10, 10))
        .expect("spawn modular spider");
    // Complete an AntiNuke slot on the Modular Spider.
    if let Some(u) = world.unit_mut(spider) {
        u.modular_slots[0].kind = ModularSlotKind::AntiNuke;
        u.modular_slot_work[0].completed = true;
        u.sync_modular_slot_summary();
    }
    assert_eq!(world.unit(spider).unwrap().stored_anti_nukes, 0);

    let _ = world.step(&[SimCommand::SandboxStockpileOrdnance {
        unit: spider,
        count: 3,
    }]);
    assert_eq!(world.unit(spider).unwrap().stored_anti_nukes, 3);
    assert_eq!(
        world.unit(spider).unwrap().modular_slot_children[0].stored_interceptors,
        3
    );

    // Must persist across ticks (sync_modular_slot_summary must not overwrite it back to 0).
    let _ = world.step_ticks(30);
    assert_eq!(world.unit(spider).unwrap().stored_anti_nukes, 3);
    assert_eq!(
        world.unit(spider).unwrap().modular_slot_children[0].stored_interceptors,
        3
    );
}
