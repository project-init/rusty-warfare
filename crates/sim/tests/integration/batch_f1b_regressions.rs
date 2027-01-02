//! Batch F1b parity regressions: Nautilus scout pods (`T09`, `T10`, `T11`, `T12`, `T13`, `T18`).

#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    clippy::panic,
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::similar_names
)]

use std::collections::BTreeSet;
use std::path::Path;
use std::sync::{Arc, LazyLock};

use rw_modding::ModLoader;
use rw_sim::{MapData, SimCommand, SimWorld};
use rw_types::{
    AbilityId, BakedRegistry, Fixed, FogMode, MatchConfig, PlayerCommand, PlayerId, TeamId,
    TerrainKind, TilePos, UnitId, UnitTypeId, Vec2Fx,
};

static CORE_REG: LazyLock<Arc<BakedRegistry>> = LazyLock::new(|| {
    Arc::new(
        ModLoader::new()
            .load_directory(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods"))
            .expect("core registry")
            .registry,
    )
});

fn uid(slug: &str) -> UnitTypeId {
    CORE_REG
        .unit_by_code_name(slug)
        .unwrap_or_else(|| panic!("missing unit {slug}"))
        .id
}

fn aid(slug: &str) -> AbilityId {
    CORE_REG
        .ability_by_code_name(slug)
        .unwrap_or_else(|| panic!("missing ability {slug}"))
        .id
}

fn px(x: i64, y: i64) -> Vec2Fx {
    Vec2Fx::new(Fixed::from_ratio(x, 20), Fixed::from_ratio(y, 20))
}

fn pod_scenario(seed: u64) -> (SimWorld, UnitId) {
    let mut map = MapData::flat_industrial(180, 180);
    for x in 0..180 {
        for y in 90..160 {
            let _ = map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater);
        }
    }
    let _ = map.set_tile(TilePos::new(98, 87), TerrainKind::ResourceNode);
    let mut cfg = MatchConfig::default_skirmish(seed, "f1b_pod");
    cfg.set_fog_mode(FogMode::None);
    cfg.starting_credits = 1_000_000;
    let mut w = SimWorld::with_world(map, Arc::clone(&CORE_REG), seed, 2, cfg);
    w.spawn_unit(TeamId(0), uid("command_center"), px(910, 50))
        .unwrap();
    w.spawn_unit(TeamId(1), uid("command_center"), px(3310, 650))
        .unwrap();
    let naut = w
        .spawn_unit(TeamId(0), uid("nautilus"), px(1510, 2210))
        .unwrap();
    w.step_ticks(240);
    (w, naut)
}

fn run_pod_case(seed: u64, dx_px: i64, dy_px: i64, max_ticks: u32) -> Vec<u32> {
    let (mut w, naut) = pod_scenario(seed);
    let target = w.unit(naut).unwrap().pos + px(dx_px, dy_px);
    let cmd = SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![naut],
            ability: aid("launch_scout_bot"),
            target_point: Some(target),
            target_unit: None,
        },
    };
    let crab_ty = uid("robot_crab");
    let mut seen = BTreeSet::new();
    let mut births = Vec::new();
    for t in 1..=max_ticks {
        if t == 1 {
            w.step(std::slice::from_ref(&cmd));
        } else {
            w.step_tick();
        }
        for u in w.units().dense_slice() {
            if u.unit_type == crab_ty && seen.insert(u.id) {
                births.push(t);
            }
        }
    }
    births
}

#[test]
fn t09_explicit_ground_point_range_bounds_and_building_blocking() {
    let ab = CORE_REG.ability_by_code_name("launch_scout_bot").unwrap();
    assert!(
        ab.requires_target(),
        "launch_scout_bot must announce requires_target=true"
    );

    let (mut w, naut) = pod_scenario(881);
    let origin = w.unit(naut).unwrap().pos;

    // Missing target_point -> rejected, zero debit, zero queue.
    assert!(!w.can_activate_ability(naut, ab, None, false));
    // Out-of-bounds point -> rejected (no clamping).
    assert!(!w.can_activate_ability(naut, ab, Some(px(-20, 2210)), false));
    assert!(!w.can_activate_ability(naut, ab, Some(px(4000, 2210)), false));
    // Exact 500 px inclusive allowed; 501 px rejected.
    assert!(w.can_activate_ability(naut, ab, Some(origin + px(500, 0)), false));
    assert!(!w.can_activate_ability(naut, ab, Some(origin + px(501, 0)), false));
    // Blocked by a live building -> rejected even on HOVER-passable land.
    let building_pos = px(1510, 1750); // 460 px north, on IndustrialFloor
    assert!(w.can_activate_ability(naut, ab, Some(building_pos), false));
    w.spawn_unit(TeamId(0), uid("land_factory_t1"), building_pos)
        .unwrap();
    assert!(
        !w.can_activate_ability(naut, ab, Some(building_pos), false),
        "building-occupied target must be rejected"
    );

    // Rejected cast leaves credits and work queue completely unchanged relative to idle control.
    let (mut ctrl, _) = pod_scenario(881);
    w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![naut],
            ability: ab.id,
            target_point: None,
            target_unit: None,
        },
    }]);
    ctrl.step_tick();
    assert_eq!(
        w.player_credits(PlayerId(0)),
        ctrl.player_credits(PlayerId(0))
    );
    assert_eq!(w.unit(naut).unwrap().work_queue.len(), 0);

    // Explicit (0, 0) offset -> pod 1 lands at exact 164 inside Nautilus's hull, pod 2 transitions
    // and lands around 245-246; (+300, 0) -> exact 227 / 230.
    let zero_births = run_pod_case(881, 0, 0, 320);
    assert_eq!(zero_births.len(), 2);
    assert_eq!(zero_births[0], 164);
    assert!((244..=247).contains(&zero_births[1]), "got {zero_births:?}");
    assert_eq!(run_pod_case(881, 300, 0, 320), vec![227, 230]);
}

#[test]
fn t10_t11_t12_carrier_short_step_fresh_successor_and_deterministic_scatter() {
    // T10 Case 38 (+22, +12): carrier short-steps to ~(1532.001, 2222.000), both split pods birth on tick 106.
    assert_eq!(run_pod_case(881, 22, 12, 130), vec![106, 106]);

    // T11 Case 114 (0, +195): at tick 195 Stage-1 expires -> fresh Stage-2 gets same-frame update
    // (speed = 2.05 px/t = 6.15 t/s, life = 149, age = 1, apex_reached = false), births 220 / 228.
    {
        let (mut w, naut) = pod_scenario(881);
        let target = w.unit(naut).unwrap().pos + px(0, 195);
        w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![naut],
                ability: aid("launch_scout_bot"),
                target_point: Some(target),
                target_unit: None,
            },
        }]);
        w.step_ticks(194); // tick 195
        let stage2 = w.projectiles().dense_slice();
        assert_eq!(
            stage2.len(),
            2,
            "both Stage-1 pods expire into Stage-2 on tick 195"
        );
        for p in stage2 {
            assert_eq!(
                p.remaining_ticks, 149,
                "fresh Stage-2 has life 149 after same-frame update"
            );
            assert_eq!(
                p.elapsed_ticks, 1,
                "fresh Stage-2 has age 1 after same-frame update"
            );
            assert!(!p.apex_reached, "fresh Stage-2 resets apex_reached=false");
            let spd_px = p.speed.to_f64() / 3.0;
            assert!(
                (spd_px - 2.05).abs() < 0.005,
                "fresh Stage-2 speed should be 2.05 px/t, got {spd_px}"
            );
        }
        assert_eq!(run_pod_case(881, 0, 195, 260), vec![220, 228]);
    }

    // T12 Case 10 (+190, -267): signed az preserves +180° turn sign -> births 241 / 241.
    assert_eq!(run_pod_case(881, 190, -267, 280), vec![241, 241]);

    // T12 Case 179 (+261, -70): exact descent threshold -> births 221 / 229.
    assert_eq!(run_pod_case(881, 261, -70, 280), vec![221, 229]);
}

#[test]
fn t13_simultaneous_contact_and_expiry_runs_both_blocks() {
    // Seed 881 Case 108 (+195, 0): pod 1 lands at 194, pod 2 impacts AND expires on 195,
    // spawning its impact crab AND a fresh Stage-2 successor that also lands on 195 -> 3 crabs!
    assert_eq!(run_pod_case(881, 195, 0, 260), vec![194, 195, 195]);
}

#[test]
fn t18_spawn_owner_and_per_entry_excess_caps_independent_of_allies() {
    let run_cap = |existing_owner_mobile: u32, existing_ally_mobile: u32| -> usize {
        let mut map = MapData::flat_industrial(180, 180);
        for x in 0..180 {
            for y in 90..160 {
                let _ = map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater);
            }
        }
        let mut cfg = MatchConfig::default_skirmish(881, "t18_caps");
        cfg.set_fog_mode(FogMode::None);
        cfg.starting_credits = 1_000_000;
        cfg.unit_cap_per_team = 100;
        // Player 0 and Player 2 are on Team 0 (allies); Player 1 is Team 1.
        cfg.players = vec![
            rw_types::PlayerSlot {
                id: PlayerId(0),
                team: TeamId(0),
                control: rw_types::PlayerControl::Human,
                name: "P0".into(),
                color_index: 0,
            },
            rw_types::PlayerSlot {
                id: PlayerId(1),
                team: TeamId(1),
                control: rw_types::PlayerControl::Human,
                name: "P1".into(),
                color_index: 1,
            },
            rw_types::PlayerSlot {
                id: PlayerId(2),
                team: TeamId(0),
                control: rw_types::PlayerControl::Human,
                name: "P2".into(),
                color_index: 2,
            },
        ];
        let mut w = SimWorld::with_world(map, Arc::clone(&CORE_REG), 881, 2, cfg);
        w.spawn_unit_for_player(PlayerId(0), uid("command_center"), px(910, 50))
            .unwrap();
        w.spawn_unit_for_player(PlayerId(1), uid("command_center"), px(3310, 650))
            .unwrap();
        let naut = w
            .spawn_unit_for_player(PlayerId(0), uid("nautilus"), px(1510, 2210))
            .unwrap();
        // Nautilus itself counts as 1 non-structure unit for Player 0!
        let extra_owner = existing_owner_mobile.saturating_sub(1);
        for i in 0..extra_owner {
            let col = i64::from(i % 40);
            let row = i64::from(i / 40);
            w.spawn_unit_for_player(
                PlayerId(0),
                uid("tank"),
                Vec2Fx::from_ints(10 + col as i16, 10 + row as i16),
            )
            .unwrap();
        }
        for i in 0..existing_ally_mobile {
            let col = i64::from(i % 40);
            let row = i64::from(i / 40);
            w.spawn_unit_for_player(
                PlayerId(2),
                uid("tank"),
                Vec2Fx::from_ints(70 + col as i16, 10 + row as i16),
            )
            .unwrap();
        }
        let target = w.unit(naut).unwrap().pos + px(22, 12);
        w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![naut],
                ability: aid("launch_scout_bot"),
                target_point: Some(target),
                target_unit: None,
            },
        }]);
        w.step_ticks(130);
        let crab_ty = uid("robot_crab");
        w.units()
            .dense_slice()
            .iter()
            .filter(|u| u.unit_type == crab_ty && u.owner == PlayerId(0))
            .count()
    };

    // cap = 100 -> w limit = 400 (cap + 300).
    // w = 100 with 200 allied units -> both spawn (allies do not consume Player 0's cap).
    assert_eq!(run_cap(100, 200), 2);
    // w = 399 -> 1st spawns (w=400), 2nd spawns (w=401) -> both allowed!
    assert_eq!(run_cap(399, 200), 2);
    // w = 400 -> 1st spawns (w=401), 2nd rejected (401 > 400) -> 1 only!
    assert_eq!(run_cap(400, 200), 1);
    // w = 401 -> neither allowed!
    assert_eq!(run_cap(401, 200), 0);
}
