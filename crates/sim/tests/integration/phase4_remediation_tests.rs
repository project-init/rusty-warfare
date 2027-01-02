//! Regression tests for Phase 4 engine acceptance findings (H2, H4, M1, M2).

#![expect(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "regression tests panic directly on unexpected fixture or invariant failure"
)]

use std::path::Path;
use std::sync::{Arc, OnceLock};

use rw_modding::ModLoader;
use rw_sim::{CombatLayerModel, MapData, SimCommand, SimWorld};
use rw_types::{
    BakedRegistry, Fixed, FogMode, MatchConfig, MoveDomain, OrderId, PlayerCommand, PlayerId,
    RoutePolicy, TeamId, UnitId, Vec2Fx,
};

fn core_registry() -> &'static Arc<BakedRegistry> {
    static REG: OnceLock<Arc<BakedRegistry>> = OnceLock::new();
    REG.get_or_init(|| {
        Arc::new(
            ModLoader::new()
                .load_directory(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods"))
                .expect("load core mod pack")
                .registry,
        )
    })
}

fn flat_world(reg: &Arc<BakedRegistry>, seed: u64) -> SimWorld {
    let mut cfg = MatchConfig::default_skirmish(seed, "phase4_remediation");
    cfg.set_fog_mode(FogMode::None);
    SimWorld::with_world(
        MapData::flat_industrial(60, 60),
        Arc::clone(reg),
        seed,
        2,
        cfg,
    )
}

fn spawn(w: &mut SimWorld, name: &str, team: u8, x: i16, y: i16) -> UnitId {
    let ty = w.registry().unit_by_code_name(name).unwrap().id;
    w.spawn_unit(TeamId(team), ty, Vec2Fx::from_ints(x, y))
        .unwrap()
}

fn player_cmd(command: PlayerCommand) -> SimCommand {
    SimCommand::Player {
        player: PlayerId(0),
        command,
    }
}

#[test]
fn h2_beam_cache_and_sweep_inputs_trigger_immediate_checksum_inequality() {
    let reg = core_registry();
    let setup = || {
        let mut w = flat_world(reg, 35081);
        let a = spawn(&mut w, "aa_beam_gunship", 0, 12, 19);
        let b = spawn(&mut w, "light_gunship", 1, 17, 21);
        w.unit_mut(b).unwrap().set_live_height_px(18.25);
        let attack = player_cmd(PlayerCommand::AttackTarget {
            units: vec![a],
            target: b,
            queued: false,
        });
        for i in 0..140 {
            w.step(if i == 0 {
                std::slice::from_ref(&attack)
            } else {
                &[]
            });
            if let Some(pid) = w.unit(a).unwrap().turrets[0].last_beam_proj {
                return (w, a, pid);
            }
        }
        panic!("aa_beam_gunship did not establish a reusable beam projectile");
    };

    for mutation in 0..4_u8 {
        let (base, a, pid) = setup();
        let (mut edited, _, _) = setup();
        assert_eq!(base.checksums(), edited.checksums());

        match mutation {
            0 => edited.unit_mut(a).unwrap().turrets[0].last_beam_proj = None,
            1 => {
                edited
                    .projectile_mut(pid)
                    .unwrap()
                    .beam
                    .as_mut()
                    .unwrap()
                    .sweep_speed_bits = 0.125_f32.to_bits();
            }
            2 => {
                edited
                    .projectile_mut(pid)
                    .unwrap()
                    .beam
                    .as_mut()
                    .unwrap()
                    .sweep_offset_px_bits = 7.0_f32.to_bits();
            }
            _ => {
                edited
                    .projectile_mut(pid)
                    .unwrap()
                    .beam
                    .as_mut()
                    .unwrap()
                    .sweep_offset_from_target_radius_bits = 0.15_f32.to_bits();
            }
        }

        let base_cs = base.checksums();
        let edited_cs = edited.checksums();
        assert_ne!(
            base_cs, edited_cs,
            "beam mutation {mutation} must cause immediate checksum inequality"
        );
        if mutation == 0 {
            assert_ne!(base_cs.units, edited_cs.units);
        } else {
            assert_ne!(base_cs.projectiles, edited_cs.projectiles);
        }
    }
}

#[test]
fn h2_pending_release_flags_trigger_immediate_checksum_inequality() {
    let mut reg = (**core_registry()).clone();
    let flight = reg
        .weapon_by_code_name("command_center_cannon")
        .unwrap()
        .traits
        .flight
        .unwrap();
    let ty = reg.unit_by_code_name("heavy_tank").unwrap().id;
    let wp = reg.weapon_by_code_name("heavy_tank_cannon").unwrap().id;
    let traits = &mut reg.weapons.iter_mut().find(|w| w.id == wp).unwrap().traits;
    traits.flight = Some(flight);
    traits.flight.as_mut().unwrap().launch_delay_ticks = Some(5);
    traits.energy_per_shot_f32 = Some(1.25);
    traits.energy_per_shot = Some(Fixed::from_ratio(5, 4));
    let reg = Arc::new(reg);

    let setup = || {
        let mut w = flat_world(&reg, 35081);
        let mut p = w.unit_profile(ty).clone();
        p.max_energy = Fixed::from_int(10);
        p.turrets[0].barrel_odd_dx_px_bits = 6.0_f32.to_bits();
        p.turrets[0].aim_offset_spread_bits = Some(0.0_f32.to_bits());
        w.set_unit_profile(ty, p);
        let a = spawn(&mut w, "heavy_tank", 0, 8, 8);
        let b = spawn(&mut w, "land_factory_t1", 1, 13, 8);
        w.unit_mut(a).unwrap().set_energy_balance(7.0);
        w.step(&[player_cmd(PlayerCommand::AttackTarget {
            units: vec![a],
            target: b,
            queued: false,
        })]);
        (w, a)
    };

    for field in ["energy_already_debited", "latched_barrel_odd"] {
        let (base, a) = setup();
        let (mut edited, _) = setup();
        assert_eq!(base.checksums(), edited.checksums());

        let item = edited.unit_mut(a).unwrap().turrets[0]
            .pending_releases
            .first_mut()
            .expect("delayed shot must queue a pending release on tick 1");
        let mut val = toml::Value::try_from(*item).unwrap();
        let table = val.as_table_mut().unwrap();
        let prev = table.get(field).and_then(toml::Value::as_bool).unwrap();
        table.insert(field.into(), toml::Value::Boolean(!prev));
        *item = val.try_into().unwrap();

        let base_cs = base.checksums();
        let edited_cs = edited.checksums();
        assert_ne!(
            base_cs.units, edited_cs.units,
            "PendingRelease.{field} must cause immediate units checksum inequality"
        );
        assert_ne!(base_cs.overall, edited_cs.overall);
    }
}

#[test]
fn h4_artillery_mech_moving_death_matches_authored_gait_and_id_sequence() {
    let reg = core_registry();
    let mut w = flat_world(reg, 35081);

    for px in [260_i64, 248] {
        let t = spawn(&mut w, "tank", 0, 5, 5);
        w.unit_mut(t).unwrap().pos =
            Vec2Fx::new(Fixed::from_ratio(px, 20), Fixed::from_ratio(385, 20));
        w.step(&[SimCommand::SandboxDestroyUnit { unit: t }]);
    }

    let mech = spawn(&mut w, "artillery_mech", 0, 13, 20);
    let drive = player_cmd(PlayerCommand::Move {
        order_id: OrderId(9),
        units: vec![mech],
        destination: Vec2Fx::from_ints(48, 20),
        policy: RoutePolicy::Direct,
        queued: false,
    });
    w.step(&[drive]);
    w.step_ticks(15);

    w.step(&[SimCommand::SandboxDestroyUnit { unit: mech }]);
    assert_eq!(
        w.ground_mark_count(),
        3,
        "authored medium-mech gait should overlap first prior mark, leaving 3 total marks"
    );

    // The first foot at death overlaps the prior mark at (260, 385); verify the third mark
    // is the second foot and the first foot itself landed near X = 260.006 px.
    let next_tank = spawn(&mut w, "tank", 0, 5, 5);
    assert_eq!(
        w.unit(next_tank).unwrap().creation_seq,
        13,
        "next spawned Tank must receive creation_seq 13"
    );

    // Independently check the live first-foot X right before destruction at update 16.
    let mut w2 = flat_world(reg, 35081);
    let mech2 = spawn(&mut w2, "artillery_mech", 0, 13, 20);
    w2.step(&[player_cmd(PlayerCommand::Move {
        order_id: OrderId(9),
        units: vec![mech2],
        destination: Vec2Fx::from_ints(48, 20),
        policy: RoutePolicy::Direct,
        queued: false,
    })]);
    w2.step_ticks(15);
    let u = w2.unit(mech2).unwrap();
    let center_x_px = f64::from(u.pos.x.to_raw()) / 65_536.0 * 20.0;
    let first_foot_x = center_x_px + f64::from(u.limbs.as_ref().unwrap().feet[0].pos[0]);
    assert!(
        (first_foot_x - 260.006_f64).abs() < 0.05,
        "expected authored Artillery Mech first-foot X near 260.006 px, got {first_foot_x}"
    );
}

#[test]
fn h4_mech_engineer_moving_death_uses_authored_quad_gait() {
    use rw_sim::limbs::{LimbDefinition, RigDefinition};

    let reg = core_registry();
    let run = |override_rig: Option<rw_sim::limbs::Rig>| {
        let mut w = flat_world(reg, 35081);
        let eng = spawn(&mut w, "mech_engineer", 0, 13, 20);
        let ty = w.unit(eng).unwrap().unit_type;
        if let Some(rig) = override_rig {
            w.set_limb_rig(ty, rig);
        }
        w.step(&[player_cmd(PlayerCommand::Move {
            order_id: OrderId(12),
            units: vec![eng],
            destination: Vec2Fx::from_ints(48, 20),
            policy: RoutePolicy::Direct,
            queued: false,
        })]);
        w.step_ticks(24);
        w.step(&[SimCommand::SandboxDestroyUnit { unit: eng }]);
        w.ground_marks()
            .iter()
            .map(|m| (m.x_bits, m.y_bits))
            .collect::<Vec<_>>()
    };

    let mut authored = RigDefinition::default();
    for (name, x, y, neigh) in [
        ("leg1", -15.0, 15.0, "leg2"),
        ("leg2", 15.0, 15.0, "leg1"),
        ("leg3", -15.0, -15.0, "leg4"),
        ("leg4", 15.0, -15.0, "leg3"),
    ] {
        authored.limbs.insert(
            name.into(),
            LimbDefinition {
                x: Some(x),
                y: Some(y),
                speed: Some(2.9),
                warmup: Some(0.5),
                turn_rate: Some(9.0),
                height_speed: Some(0.8),
                reset_angle: Some(25.0),
                hold: Some(17.0),
                neighbor_hold: Some(50.0),
                hard_limit: Some(65.0),
                max_moving: Some(2),
                prediction: Some(0.8),
                landing_effect: Some(false),
                neighbors: Some(vec![neigh.into()]),
                ..Default::default()
            },
        );
    }

    let stock_marks = run(None);
    let authored_marks = run(Some(authored.bake().unwrap()));
    assert!(
        !stock_marks.is_empty(),
        "P2CM-054: moving-death quad-gait comparison must not be vacuously empty"
    );
    assert_eq!(
        stock_marks, authored_marks,
        "stock Mech Engineer moving-death marks must match authored quad-leg gait bit-for-bit"
    );
}

#[test]
fn m1_combat_layer_matrix_agrees_across_all_zero_representations() {
    let reg = core_registry();
    let mut w = flat_world(reg, 35081);
    let a = spawn(&mut w, "tank", 0, 30, 30);
    let ty = w.unit(a).unwrap().unit_type;

    for model in [
        CombatLayerModel::Custom,
        CombatLayerModel::NativeSubmarine,
        CombatLayerModel::NativeAmphibiousJet,
        CombatLayerModel::AlwaysAirborne,
    ] {
        let mut p = w.unit_profile(ty).clone();
        p.combat_layer_model = model;
        w.set_unit_profile(ty, p);
        for domain in [
            MoveDomain::Air,
            MoveDomain::Land,
            MoveDomain::Naval,
            MoveDomain::Hover,
            MoveDomain::Amphibious,
        ] {
            for dive in [true, false] {
                let u = w.unit_mut(a).unwrap();
                u.move_domain = domain;
                u.is_submerged = false;
                u.submerge_target = dive;
                u.altitude = Fixed::ZERO;
                u.submerge_depth = Fixed::ZERO;
                u.set_live_height_px(0.0);
                u.exact_height_px_bits = None;
                let unset = w.live_combat_layer(w.unit(a).unwrap());

                w.unit_mut(a).unwrap().set_live_height_px(-0.0);
                let neg_zero = w.live_combat_layer(w.unit(a).unwrap());

                w.unit_mut(a).unwrap().set_live_height_px(0.0);
                let pos_zero = w.live_combat_layer(w.unit(a).unwrap());

                assert_eq!(
                    unset, pos_zero,
                    "unset zero disagreed with +0.0 for {model:?} {domain:?} dive={dive}"
                );
                assert_eq!(
                    pos_zero, neg_zero,
                    "+0.0 disagreed with -0.0 for {model:?} {domain:?} dive={dive}"
                );
            }
        }
    }
}

#[test]
fn m2_seventeen_multi_target_mounts_all_acquire_and_fire() {
    let mut reg = (**core_registry()).clone();
    let tank_proto = reg
        .units
        .iter_mut()
        .find(|u| u.code_name == "core:tank")
        .unwrap();
    let template = tank_proto.traits.turrets[0].clone();
    tank_proto.traits.turret_multi_targeting = Some(true);
    tank_proto.traits.turrets = (0..17)
        .map(|i| {
            let mut m = template.clone();
            m.name = format!("mount{i}");
            m
        })
        .collect();
    let reg = Arc::new(reg);

    let mut w = flat_world(&reg, 35081);
    let a = spawn(&mut w, "tank", 0, 10, 10);
    let b = spawn(&mut w, "land_factory_t1", 1, 14, 10);
    w.unit_mut(b)
        .unwrap()
        .set_hp_f32_bits(100_000.0_f32.to_bits());

    let mut shots = 0_usize;
    for _ in 0..60 {
        shots += w.step(&[]).shots.iter().filter(|s| s.shooter == a).count();
    }
    let u = w.unit(a).unwrap();
    assert_eq!(u.turrets.len(), 17);
    assert_eq!(
        u.turrets.iter().filter(|t| t.target.is_some()).count(),
        17,
        "all 17 multi-target mounts must acquire automatically"
    );
    assert!(
        u.turrets[16].target == Some(b),
        "17th mount must target the enemy factory"
    );
    assert!(
        shots >= 17,
        "all 17 mounts must fire within 60 ticks (got {shots} shots)"
    );
}

#[test]
fn m2_eighteen_mount_hierarchy_with_slave_above_sixteen_copies_master_target() {
    let mut reg = (**core_registry()).clone();
    let tank_proto = reg
        .units
        .iter_mut()
        .find(|u| u.code_name == "core:tank")
        .unwrap();
    let template = tank_proto.traits.turrets[0].clone();
    tank_proto.traits.turret_multi_targeting = Some(true);
    tank_proto.traits.turrets = (0..18)
        .map(|i| {
            let mut m = template.clone();
            m.name = format!("mount{i}");
            if i == 17 {
                m.parent = Some("mount16".into());
                m.slave = Some(true);
            }
            m
        })
        .collect();
    let reg = Arc::new(reg);

    let mut w = flat_world(&reg, 35081);
    let a = spawn(&mut w, "tank", 0, 10, 10);
    let b = spawn(&mut w, "land_factory_t1", 1, 14, 10);
    w.unit_mut(b)
        .unwrap()
        .set_hp_f32_bits(100_000.0_f32.to_bits());

    for _ in 0..60 {
        w.step(&[]);
    }
    let u = w.unit(a).unwrap();
    assert_eq!(u.turrets.len(), 18);
    assert_eq!(u.turrets[16].target, Some(b));
    assert_eq!(
        u.turrets[17].target,
        Some(b),
        "slave mount at index 17 must copy master target from index 16"
    );
}
