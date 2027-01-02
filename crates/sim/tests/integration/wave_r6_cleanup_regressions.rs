//! Wave R6 simulation regressions: `DF006` (`AbilityProto.transform_target`), `DF008`
//! (`work.rs::bind` no numeric-ID bleed on modded registries), and `ST012` (`nuke_spec.splash_damage`).

use std::sync::Arc;

use rw_sim::{MapData, SimCommand, SimWorld};
use rw_types::{
    AbilityId, BakedRegistry, FogMode, MatchConfig, ModManifestMeta, MoveDomain, PlayerCommand,
    PlayerId, TeamId, Vec2Fx,
};

fn core_registry() -> Arc<BakedRegistry> {
    Arc::clone(crate::common::core_registry())
}

#[test]
fn s4_01_df008_modded_registry_does_not_leak_deleted_core_work_rules_by_numeric_id() {
    let mut reg = (*core_registry()).clone();
    let tank_id = reg.unit_by_code_name("tank").expect("tank").id;

    // Simulate a community mod deleting `core:tank` and another unit occupying the same numeric ID.
    let tank_proto = reg
        .units
        .iter_mut()
        .find(|u| u.id == tank_id)
        .expect("tank proto");
    tank_proto.code_name = String::from("my_mod:custom_rover");
    tank_proto.display_name = String::from("Custom Rover");
    reg.mods.push(ModManifestMeta {
        mod_id: String::from("my_mod"),
        version: String::from("1.0.0"),
        content_hash: [0xAB; 32],
    });

    let cfg = MatchConfig::default_skirmish(60_001, "df008");
    let w = SimWorld::with_world(
        MapData::flat_industrial(32, 32),
        Arc::new(reg),
        60_001,
        2,
        cfg,
    );
    assert!(
        w.work_rules(tank_id).motion.is_none(),
        "DF008: modded unit occupying a deleted core unit's numeric ID must NOT inherit core work rules"
    );
}

#[test]
fn s4_02_df006_ability_transform_target_drives_air_form_attributes() {
    let mut reg = (*core_registry()).clone();
    let mech_id = reg
        .unit_by_code_name("flying_mech")
        .expect("flying_mech")
        .id;
    let bomber_proto = reg.unit_by_code_name("bomber").expect("bomber").clone();
    let expected_turn = bomber_proto.turn_rate_per_tick;

    // Point `flying_mech_transform` explicitly at `core:bomber` to prove `AbilityProto.transform_target`
    // drives transformed air-form movement parameters instead of hardcoded Flying Mech constants.
    let transform_aid: AbilityId = reg
        .abilities
        .iter_mut()
        .find(|a| a.code_name.ends_with("flying_mech_transform"))
        .map(|a| {
            a.transform_target = Some(bomber_proto.code_name.clone());
            a.id
        })
        .expect("flying_mech_transform");

    let mut cfg = MatchConfig::default_skirmish(60_002, "df006");
    cfg.set_fog_mode(FogMode::None);
    let mut w = SimWorld::with_world(
        MapData::flat_industrial(48, 48),
        Arc::new(reg),
        60_002,
        2,
        cfg,
    );
    let mech = w
        .spawn_unit(TeamId(0), mech_id, Vec2Fx::from_ints(20, 20))
        .expect("spawn flying_mech");

    let _ = w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![mech],
            ability: transform_aid,
            target_point: None,
            target_unit: None,
        },
    }]);
    w.step_ticks(130);

    let expected_speed = w.unit_profile(bomber_proto.id).effective_move_speed;
    let u = w.unit(mech).expect("mech alive");
    assert_eq!(u.move_domain, MoveDomain::Air);
    assert_eq!(
        u.base_move_speed, expected_speed,
        "DF006: transformed speed must come from AbilityProto.transform_target"
    );
    assert_eq!(
        u.turn_rate_per_tick, expected_turn,
        "DF006: transformed turn rate must come from AbilityProto.transform_target"
    );
}

#[test]
fn s4_03_st012_nuke_spec_splash_damage_drives_shockwave_blast() {
    let mut reg = (*core_registry()).clone();
    let silo_id = reg
        .unit_by_code_name("nuke_launcher")
        .expect("nuke_launcher")
        .id;
    let cc_id = reg
        .unit_by_code_name("command_center")
        .expect("command_center")
        .id;

    // Give nuke_silo a distinct `splash_damage = 1234` (different from `core_damage = 5400`).
    let silo_proto = reg
        .units
        .iter_mut()
        .find(|u| u.id == silo_id)
        .expect("silo proto");
    let ns = silo_proto
        .traits
        .nuke_spec
        .as_mut()
        .expect("silo nuke_spec");
    ns.splash_damage = 1_234;

    let mut cfg = MatchConfig::default_skirmish(60_003, "st012");
    cfg.set_fog_mode(FogMode::None);
    cfg.nukes_enabled = true;
    let mut w = SimWorld::with_world(
        MapData::flat_industrial(80, 80),
        Arc::new(reg),
        60_003,
        2,
        cfg,
    );
    let silo = w
        .spawn_unit(TeamId(0), silo_id, Vec2Fx::from_ints(10, 10))
        .expect("silo");
    let target = w
        .spawn_unit(TeamId(1), cc_id, Vec2Fx::from_ints(40, 10))
        .expect("target cc");
    let initial_hp = w.unit(target).expect("cc").hp;
    let _ = w.step(&[
        SimCommand::SandboxStockpileOrdnance {
            unit: silo,
            count: 1,
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::LaunchNuke {
                silo,
                target: Vec2Fx::from_ints(40, 10),
            },
        },
    ]);
    w.step_ticks(700);

    let final_hp = w.unit(target).expect("cc should survive 1234 dmg").hp;
    assert_eq!(
        initial_hp - final_hp,
        1_234,
        "ST012: nuke_spec.splash_damage must control nuclear shockwave damage"
    );
    assert!(final_hp > 0);
}
