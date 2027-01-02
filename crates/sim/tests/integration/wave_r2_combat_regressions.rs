//! Regression tests for Wave R2 (Round 3 Batch S1 Combat, Sockets, Strategic, Bees,
//! Retargeting, `InstantHit` Splash, Deploy Building Classification, Energy & Death Parity).

#![expect(clippy::expect_used, reason = "test fixture setup must succeed")]

use std::{
    path::Path,
    sync::{Arc, OnceLock},
};

use rw_modding::ModLoader;
use rw_sim::{MapData, SimCommand, SimWorld};
use rw_types::{
    BakedRegistry, FogMode, MatchConfig, PlayerCommand, PlayerId, TeamId, UnitId, Vec2Fx,
};

fn core() -> &'static Arc<BakedRegistry> {
    static CORE: OnceLock<Arc<BakedRegistry>> = OnceLock::new();
    CORE.get_or_init(|| {
        Arc::new(
            ModLoader::new()
                .load_directory(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods"))
                .expect("load core mod registry")
                .registry,
        )
    })
}

fn flat_world(seed: u64) -> SimWorld {
    let mut cfg = MatchConfig::default_skirmish(seed, "wave_r2");
    cfg.set_fog_mode(FogMode::None);
    cfg.starting_credits = 100_000;
    SimWorld::with_world(
        MapData::flat_industrial(64, 64),
        Arc::clone(core()),
        seed,
        2,
        cfg,
    )
}

fn spawn(w: &mut SimWorld, team: u8, name: &str, x: i16, y: i16) -> UnitId {
    let ty = core().unit_by_code_name(name).expect("core unit").id;
    w.spawn_unit(TeamId(team), ty, Vec2Fx::from_ints(x, y))
        .expect("spawn unit")
}

#[test]
fn tg003_primary_scan_prefers_armed_threat_over_closer_unarmed_target() {
    let mut w = flat_world(201);
    let shooter = spawn(&mut w, 0, "tank", 20, 32);
    // Closer unarmed extractor (2 tiles away) vs slightly farther armed tank (4 tiles away).
    let unarmed = spawn(&mut w, 1, "extractor_t1", 22, 32);
    let threat = spawn(&mut w, 1, "tank", 24, 32);
    w.step_ticks(30);
    assert_eq!(
        w.unit(shooter).expect("shooter").primary_target,
        Some(threat),
        "TG003: shooter must prefer armed threat over closer unarmed extractor"
    );
    assert_eq!(
        w.unit(unarmed).expect("unarmed").hp,
        w.unit(unarmed).expect("unarmed").max_hp,
        "unarmed extractor must remain untouched while armed threat is alive"
    );
}

#[test]
fn bm008_empty_modular_spider_sockets_redirect_area_splash_to_parent_shield() {
    let mut w = flat_world(202);
    let spider = spawn(&mut w, 0, "modular_spider", 32, 32);
    let _fab = spawn(&mut w, 1, "fabricator_t3", 30, 32);
    let pre_shield = w.unit(spider).expect("spider").shield;
    assert!(pre_shield >= 4_000, "modular spider must start with shield");
    // Kill a T3 Fabricator (850 dmg, 4.5-tile expanding wave) 2 tiles away from an unequipped spider:
    // a single hull hit drains <= 850 shield, whereas hull + 6 empty persistent sockets
    // drain > 2,500 shield from the parent!
    let _ = w.step(&[SimCommand::SandboxKillAt {
        pos: Vec2Fx::from_ints(30, 32),
        radius: rw_types::Fixed::from_int(1),
    }]);
    w.step_ticks(45);
    let shield_after = w.unit(spider).expect("spider").shield;
    let drained = pre_shield - shield_after;
    assert!(
        drained > 2_000,
        "BM008: 850-dmg wave hitting hull + 6 empty sockets must drain far more than 850 shield (before={pre_shield}, after={shield_after}, drained={drained})"
    );
}

#[test]
fn hp006_deployed_mobile_turret_takes_building_damage_multiplier() {
    let mut w = flat_world(203);
    let mt = spawn(&mut w, 0, "mobile_turret", 24, 32);
    assert!(!w.unit(mt).expect("mobile").is_structure);
    let deploy_ab = w
        .unit_abilities(w.unit(mt).expect("mobile").unit_type)
        .next()
        .expect("deploy ability")
        .id;
    let _ = w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![mt],
            ability: deploy_ab,
            target_point: None,
            target_unit: None,
        },
    }]);
    w.step_ticks(200);
    let deployed = w.unit(mt).expect("deployed mobile turret");
    assert!(deployed.is_deployed);
    assert!(
        deployed.is_structure,
        "HP006: deployed Mobile Turret must be classified as a structure for building_damage_mult_pct"
    );
    // Undeploy restores is_structure = false.
    let _ = w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![mt],
            ability: deploy_ab,
            target_point: None,
            target_unit: None,
        },
    }]);
    w.step_ticks(200);
    let undeployed = w.unit(mt).expect("undeployed mobile turret");
    assert!(!undeployed.is_deployed);
    assert!(!undeployed.is_structure);
}

#[test]
fn be006_two_committing_bees_both_die_even_when_first_kills_victim() {
    let mut w = flat_world(204);
    let bee1 = spawn(&mut w, 0, "bug_bee", 20, 20);
    let bee2 = spawn(&mut w, 0, "bug_bee", 20, 20);
    let fragile = spawn(&mut w, 1, "tank", 20, 20);
    let _ = w.step(&[
        SimCommand::SandboxSetHealth {
            unit: fragile,
            hp: 10,
            shield: Some(0),
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::AttackTarget {
                units: vec![bee1, bee2],
                target: fragile,
                queued: false,
            },
        },
    ]);
    w.step_ticks(3);
    assert!(w.unit(fragile).is_none(), "fragile target must die");
    assert!(
        w.unit(bee1).is_none() && w.unit(bee2).is_none(),
        "BE006: both committing Bees must be consumed even though the first killed the victim"
    );
}

#[test]
fn pr009_bug_alpha_bite_instant_hit_applies_splash_damage() {
    let mut w = flat_world(205);
    let alpha = spawn(&mut w, 0, "bug_melee_t31", 20, 20);
    let primary = spawn(&mut w, 1, "land_factory_t1", 21, 20);
    let bystander = spawn(&mut w, 1, "tank", 22, 20);
    let far_control = spawn(&mut w, 1, "tank", 28, 20);
    let primary_max = w.unit(primary).expect("primary").max_hp;
    let bystander_max = w.unit(bystander).expect("bystander").max_hp;
    let far_max = w.unit(far_control).expect("far control").max_hp;
    let _ = w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::AttackTarget {
            units: vec![alpha],
            target: primary,
            queued: false,
        },
    }]);
    let mut hit_same_tick = false;
    for _ in 0..60 {
        let ev = w.step(&[]);
        if !ev.shots.is_empty() {
            let p_damaged = w.unit(primary).is_none_or(|u| u.hp < primary_max);
            let b_damaged = w.unit(bystander).is_none_or(|u| u.hp < bystander_max);
            if p_damaged && b_damaged {
                hit_same_tick = true;
                break;
            }
        }
    }
    assert!(
        hit_same_tick,
        "P2CM-054/PR009: bug_alpha_bite InstantHit must damage primary and in-radius bystander on the same tick"
    );
    assert_eq!(
        w.unit(far_control).expect("far control alive").hp,
        far_max,
        "P2CM-054/PR009: out-of-radius bystander must take zero splash damage"
    );
}

#[test]
fn rt002_anti_air_mech_cannon_has_auto_retarget_on_dead_enabled() {
    let w_proto = core()
        .weapon_by_code_name("anti_air_mech_cannon")
        .expect("anti_air_mech_cannon");
    assert!(
        w_proto.traits.auto_retarget_on_dead == Some(true),
        "RT002: anti_air_mech_cannon must declare auto_retarget_on_dead = true"
    );
    // P2CM-054: Verify live mid-flight dead-target retargeting onto a nearby second air target.
    let mut w = flat_world(206);
    let mech = spawn(&mut w, 0, "anti_air_mech", 20, 20);
    let drone_a = spawn(&mut w, 1, "spy_drone", 25, 20);
    let drone_b = spawn(&mut w, 1, "spy_drone", 25, 21);
    let b_max = w.unit(drone_b).expect("drone_b").max_hp;
    let _ = w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::AttackTarget {
            units: vec![mech],
            target: drone_a,
            queued: false,
        },
    }]);
    let mut launched_proj = None;
    for _ in 0..80 {
        let ev = w.step(&[]);
        if let Some(shot) = ev.shots.first()
            && let Some(pid) = shot.projectile
        {
            launched_proj = Some(pid);
            // Destroy original target while projectile is in flight; mech has a 130-tick reload
            // so only the retargeted in-flight projectile can hit drone_b.
            let _ = w.step(&[SimCommand::SandboxDestroyUnit { unit: drone_a }]);
            break;
        }
    }
    let proj_id = launched_proj.expect("P2CM-054/RT002: anti_air_mech must launch projectile");
    let mut retargeted = false;
    for _ in 0..40 {
        let ev = w.step(&[]);
        assert!(
            ev.shots.is_empty(),
            "P2CM-054/RT002: mech must not fire a second shot during retarget window"
        );
        if w.projectiles()
            .get(proj_id)
            .is_some_and(|p| p.target_unit == Some(drone_b))
        {
            retargeted = true;
        }
    }
    assert!(
        retargeted,
        "P2CM-054/RT002: in-flight anti_air_mech_cannon projectile must retarget onto drone_b"
    );
    assert!(
        w.unit(drone_b).is_none_or(|u| u.hp < b_max),
        "P2CM-054/RT002: retargeted anti_air_mech_cannon projectile must damage drone_b"
    );
}
