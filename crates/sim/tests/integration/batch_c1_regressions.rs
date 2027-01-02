//! Regression tests for Batch C1 (`P06, P12, P13, P15, P23, P26, P35, P36, P37, P38`).

#![allow(clippy::unwrap_used)]

use std::sync::Arc;

use rw_sim::{MapData, ModularSlotAction, ModularSlotKind, SimCommand, SimWorld};
use rw_types::{
    AbilityId, Fixed, MatchConfig, PlayerCommand, PlayerId, TerrainKind, TilePos, UnitTypeId,
    Vec2Fx,
};

fn core_pack_and_registry() -> ((), Arc<rw_types::BakedRegistry>) {
    ((), Arc::clone(crate::common::core_registry()))
}

#[test]
fn p06_tech_level_cap_blocks_higher_tech_production_placement_and_upgrade() {
    let (_pack, reg) = core_pack_and_registry();
    let mut cfg = MatchConfig::default_skirmish(201, "p06_tech_cap");
    cfg.starting_credits = 50_000;
    cfg.set_fog_mode(rw_types::FogMode::None);
    let mut world =
        SimWorld::with_world(MapData::flat_industrial(32, 32), reg.clone(), 201, 2, cfg);
    world.set_max_tech_level(1);

    let lf1 = reg.unit_by_code_name("land_factory_t1").unwrap().id;
    let lf2 = reg.unit_by_code_name("land_factory_t2").unwrap().id;
    let tank = reg.unit_by_code_name("tank").unwrap().id;
    let laser_tank = reg.unit_by_code_name("laser_tank").unwrap().id;
    let heavy_aa_mech = reg.unit_by_code_name("heavy_anti_air_mech").unwrap().id;
    let mf2 = reg.unit_by_code_name("mech_factory_t2").unwrap().id;

    // T2 units & upgrades are capped at tech_level_cap = 1, while T1 Tank passes.
    assert!(world.build_action(lf1, tank).is_some());
    assert!(world.build_action(lf2, laser_tank).is_none());
    assert!(world.build_action(mf2, heavy_aa_mech).is_none());

    let fac = world
        .spawn_unit_for_player(PlayerId(0), lf2, Vec2Fx::from_ints(12, 12))
        .unwrap();
    let credits_before = world.player_credits(PlayerId(0));
    world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::QueueProduction {
            factory: fac,
            unit_type: laser_tank,
            count: 1,
        },
    }]);
    assert_eq!(world.unit(fac).unwrap().production_queue.len(), 0);
    assert_eq!(world.player_credits(PlayerId(0)), credits_before);

    // Raising cap to 2 admits T2 Laser Tank.
    world.set_max_tech_level(2);
    assert!(world.build_action(lf2, laser_tank).is_some());
    world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::QueueProduction {
            factory: fac,
            unit_type: laser_tank,
            count: 1,
        },
    }]);
    assert_eq!(world.unit(fac).unwrap().production_queue.len(), 1);
}

#[test]
fn p12_modular_install_cancel_and_reclaim_never_exceed_custom_paid_price() {
    let (_pack, base_reg) = core_pack_and_registry();
    let mut reg = (*base_reg).clone();
    // Override modular Blink install ability cost to 121 credits.
    let blink_ab_id = reg
        .abilities
        .iter_mut()
        .find(|a| a.effect.as_deref() == Some("modular_install_blink"))
        .map(|a| {
            a.energy_cost = 121;
            a.id
        })
        .unwrap();
    let reg = Arc::new(reg);
    let mut cfg = MatchConfig::default_skirmish(202, "p12_refund");
    cfg.starting_credits = 10_000;
    cfg.set_fog_mode(rw_types::FogMode::None);
    let mut world =
        SimWorld::with_world(MapData::flat_industrial(32, 32), reg.clone(), 202, 2, cfg);
    let spider_ty = reg.unit_by_code_name("modular_spider").unwrap().id;
    let spider = world
        .spawn_unit_for_player(PlayerId(0), spider_ty, Vec2Fx::from_ints(12, 12))
        .unwrap();

    // Install via UseAbility -> must debit 121 and record paid_cost = 121.
    world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![spider],
            ability: blink_ab_id,
            target_point: None,
            target_unit: None,
        },
    }]);
    assert_eq!(world.player_credits(PlayerId(0)), 10_000 - 121);
    assert_eq!(world.unit(spider).unwrap().modular_slots[0].paid_cost, 121);

    // Cancel unfinished install -> must refund exact 121 (net 0, NOT 15,000!).
    world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::ModularSlotAction {
            unit: spider,
            slot_index: 0,
            action: ModularSlotAction::Reclaim,
        },
    }]);
    assert_eq!(world.player_credits(PlayerId(0)), 10_000);

    // Explicit ModularSlotAction::Install(Blink) on sibling slot 1 (slot 0 is on S03 2s cancel cooldown)
    // must also debit and refund 121.
    world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::ModularSlotAction {
            unit: spider,
            slot_index: 1,
            action: ModularSlotAction::Install(ModularSlotKind::Blink),
        },
    }]);
    assert_eq!(world.player_credits(PlayerId(0)), 10_000 - 121);
    world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::ModularSlotAction {
            unit: spider,
            slot_index: 1,
            action: ModularSlotAction::Reclaim,
        },
    }]);
    assert_eq!(world.player_credits(PlayerId(0)), 10_000);
}

#[test]
fn p13_area_heal_uses_authored_amount_including_zero_for_caster_and_allies() {
    let (_pack, base_reg) = core_pack_and_registry();
    let mut reg = (*base_reg).clone();
    let heal_ab_id = AbilityId(u16::try_from(reg.abilities.len()).unwrap());
    let zero_ab_id = AbilityId(u16::try_from(reg.abilities.len() + 1).unwrap());
    reg.abilities.push(rw_types::AbilityProto {
        id: heal_ab_id,
        code_name: String::from("test:area_heal_33"),
        effect: Some(String::from("area_heal")),
        cooldown_ticks: 0,
        energy_cost: 0,
        range: Fixed::from_int(10),
        effect_radius: Some(Fixed::from_int(5)),
        effect_amount: Some(33),
        ..rw_types::AbilityProto::default()
    });
    reg.abilities.push(rw_types::AbilityProto {
        id: zero_ab_id,
        code_name: String::from("test:area_heal_0"),
        effect: Some(String::from("area_heal")),
        cooldown_ticks: 0,
        energy_cost: 0,
        range: Fixed::from_int(10),
        effect_radius: Some(Fixed::from_int(10)),
        effect_amount: Some(0),
        ..rw_types::AbilityProto::default()
    });
    let tank_ty = reg.unit_by_code_name("tank").unwrap().id;
    let lf_ty = reg.unit_by_code_name("land_factory_t1").unwrap().id;
    if let Some(u) = reg.units.iter_mut().find(|u| u.id == tank_ty) {
        u.abilities.extend([heal_ab_id, zero_ab_id]);
    }
    let reg = Arc::new(reg);
    let mut cfg = MatchConfig::default_skirmish(203, "p13_heal");
    cfg.set_fog_mode(rw_types::FogMode::None);
    let mut world = SimWorld::with_world(MapData::flat_industrial(40, 40), reg, 203, 2, cfg);

    let caster = world
        .spawn_unit_for_player(PlayerId(0), tank_ty, Vec2Fx::from_ints(10, 10))
        .unwrap();
    let near_ally = world
        .spawn_unit_for_player(PlayerId(0), lf_ty, Vec2Fx::from_ints(14, 10))
        .unwrap();
    let far_ally = world
        .spawn_unit_for_player(PlayerId(0), lf_ty, Vec2Fx::from_ints(22, 10))
        .unwrap();

    world.step(&[
        SimCommand::SandboxSetHealth {
            unit: caster,
            hp: 100,
            shield: None,
        },
        SimCommand::SandboxSetHealth {
            unit: near_ally,
            hp: 120,
            shield: None,
        },
        SimCommand::SandboxSetHealth {
            unit: far_ally,
            hp: 120,
            shield: None,
        },
    ]);

    // Zero-strength AreaHeal must heal neither caster nor allies.
    world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![caster],
            ability: zero_ab_id,
            target_point: None,
            target_unit: None,
        },
    }]);
    assert_eq!(world.unit(caster).unwrap().hp, 100);
    assert_eq!(world.unit(near_ally).unwrap().hp, 120);

    // 33-HP radius-5 AreaHeal heals caster + near_ally by exact 33 (NOT 350!) and leaves far_ally untouched.
    world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![caster],
            ability: heal_ab_id,
            target_point: None,
            target_unit: None,
        },
    }]);
    assert_eq!(world.unit(caster).unwrap().hp, 133);
    assert_eq!(world.unit(near_ally).unwrap().hp, 153);
    assert_eq!(world.unit(far_ally).unwrap().hp, 120);
}

#[test]
fn p26_and_p37_nested_tile_properties_do_not_mutate_map_globals_and_non_tie_resources_do_not_merge()
{
    let tmx = r#"<?xml version="1.0" encoding="UTF-8"?>
<map version="1.10" orientation="orthogonal" renderorder="right-down" width="16" height="16" tilewidth="20" tileheight="20">
 <properties>
  <property name="name" value="Real Map"/>
  <property name="max_players" value="2"/>
 </properties>
 <tileset firstgid="1" name="ground" tilewidth="20" tileheight="20" tilecount="2" columns="2">
  <tile id="0">
   <properties>
    <property name="name" value="Tile Spoof"/>
    <property name="max_players" value="7"/>
    <property name="extra_starting_units" value="tank:5"/>
   </properties>
  </tile>
 </tileset>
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
 <objectgroup id="2" name="resources">
  <object id="1" name="existing" x="200" y="160"/>
  <object id="2" name="off_tie" x="210.8" y="160"/>
 </objectgroup>
</map>"#;
    let loaded = rw_sim::tmx::parse_tmx_str(tmx, "p26_p37").unwrap();
    // P26: nested tile properties must NOT overwrite map name, max_players, or extra_starting_units.
    assert_eq!(loaded.map.name, "Real Map");
    assert_eq!(loaded.metadata.max_players, 2);
    assert_eq!(loaded.map.extra_starting_units.len(), 0);
    // P37: x=210.8 / 20 = 10.54 (NOT a .5 tie!) must stamp tile (11, 8), NOT merge into (10, 8)!
    assert_eq!(
        loaded.map.tile_at(TilePos::new(10, 8)),
        Some(TerrainKind::ResourceNode)
    );
    assert_eq!(
        loaded.map.tile_at(TilePos::new(11, 8)),
        Some(TerrainKind::ResourceNode)
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn p35_p36_and_p38_shield_deflection_over_100_depleted_shield_and_zero_deflection_power() {
    let (_pack, base_reg) = core_pack_and_registry();
    let mut reg = (*base_reg).clone();

    // P38: deflection_cost = Some(0) with omitted deflectable must resolve to deflectable=false, cost=0.
    let w_zero = reg.weapons[0].clone();
    let mut w_zero_mod = w_zero;
    w_zero_mod.traits.deflectable = None;
    w_zero_mod.traits.deflection_cost = Some(0);
    let wp = rw_sim::WeaponSimProfile::derive_from_proto(&w_zero_mod);
    assert!(!wp.deflectable);
    assert_eq!(wp.deflection_cost, 0);

    // P35: shield_defection_mult_pct = 200% must NOT be clamped to 100%.
    let mut w_deflect = reg.weapons[0].clone();
    w_deflect.id = rw_types::WeaponId(u16::try_from(reg.weapons.len()).unwrap());
    w_deflect.code_name = String::from("test:deflect200");
    w_deflect.kind = rw_types::ProjectileKind::InstantHit;
    w_deflect.damage = 25;
    w_deflect.splash_radius = Fixed::ZERO;
    w_deflect.range = Fixed::from_int(20);
    w_deflect.reload_ticks = 60;
    w_deflect.can_target_domains = vec![rw_types::MoveDomain::Land];
    w_deflect.traits = rw_types::WeaponTraitsProto {
        shield_damage_mult_pct: Some(100),
        shield_defection_mult_pct: Some(200),
        ..rw_types::WeaponTraitsProto::default()
    };
    let w_deflect_id = w_deflect.id;
    reg.weapons.push(w_deflect);

    // P36: zero-cost shield hit (shield_damage_mult_pct = 0%, deflection = 100%)
    // must NOT deflect when shield is depleted (0), and MUST deflect when shield > 0.
    let mut w_zero_cost = reg.weapons[0].clone();
    w_zero_cost.id = rw_types::WeaponId(u16::try_from(reg.weapons.len()).unwrap());
    w_zero_cost.code_name = String::from("test:zero_shield_cost");
    w_zero_cost.kind = rw_types::ProjectileKind::InstantHit;
    w_zero_cost.damage = 10;
    w_zero_cost.splash_radius = Fixed::ZERO;
    w_zero_cost.range = Fixed::from_int(20);
    w_zero_cost.reload_ticks = 60;
    w_zero_cost.can_target_domains = vec![rw_types::MoveDomain::Land];
    w_zero_cost.traits = rw_types::WeaponTraitsProto {
        shield_damage_mult_pct: Some(0),
        shield_defection_mult_pct: Some(100),
        ..rw_types::WeaponTraitsProto::default()
    };
    let w_zero_cost_id = w_zero_cost.id;
    reg.weapons.push(w_zero_cost);

    let shooter_deflect_id = UnitTypeId(u16::try_from(reg.units.len()).unwrap());
    let mut sa = reg.unit_by_code_name("tank").unwrap().clone();
    sa.id = shooter_deflect_id;
    sa.code_name = String::from("test:shooter_deflect200");
    sa.weapons = vec![w_deflect_id];
    sa.traits.turrets.clear();
    reg.units.push(sa);

    let shooter_zero_id = UnitTypeId(u16::try_from(reg.units.len()).unwrap());
    let mut sb = reg.unit_by_code_name("tank").unwrap().clone();
    sb.id = shooter_zero_id;
    sb.code_name = String::from("test:shooter_zero_cost");
    sb.weapons = vec![w_zero_cost_id];
    sb.traits.turrets.clear();
    reg.units.push(sb);

    let target_id = UnitTypeId(u16::try_from(reg.units.len()).unwrap());
    let mut tg = reg.unit_by_code_name("laser_tank").unwrap().clone();
    tg.id = target_id;
    tg.code_name = String::from("test:shielded_target");
    tg.max_hp = 650;
    tg.max_shield = 100;
    tg.weapons.clear();
    tg.traits.turrets.clear();
    tg.traits.shield_regen_per_sec = Some(Fixed::ZERO);
    reg.units.push(tg);

    let reg = Arc::new(reg);
    let mut cfg = MatchConfig::default_skirmish(204, "p35_p36");
    cfg.set_fog_mode(rw_types::FogMode::None);
    let mut world = SimWorld::with_world(MapData::flat_industrial(32, 32), reg, 204, 2, cfg);

    // P35: D=25, shield=8, cost=100%, deflection=200% -> shield becomes 0, residual = 25 - 8*2 = 9 -> HP 641!
    let a = world
        .spawn_unit_for_player(PlayerId(0), shooter_deflect_id, Vec2Fx::from_ints(10, 10))
        .unwrap();
    let t1 = world
        .spawn_unit_for_player(PlayerId(1), target_id, Vec2Fx::from_ints(14, 10))
        .unwrap();
    world.step(&[
        SimCommand::SandboxSetHealth {
            unit: t1,
            hp: 650,
            shield: Some(8),
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::AttackTarget {
                units: vec![a],
                target: t1,
                queued: false,
            },
        },
    ]);
    for _ in 0..10 {
        world.step_tick();
        if world.unit(t1).unwrap().hp < 650 {
            break;
        }
    }
    assert_eq!(world.unit(t1).unwrap().shield, 0);
    assert_eq!(world.unit(t1).unwrap().hp, 641);

    // P36: D=10, cost=0%, deflection=100% against shield=0 -> must deal full 10 damage (HP 640)!
    let b = world
        .spawn_unit_for_player(PlayerId(0), shooter_zero_id, Vec2Fx::from_ints(10, 20))
        .unwrap();
    let t2 = world
        .spawn_unit_for_player(PlayerId(1), target_id, Vec2Fx::from_ints(14, 20))
        .unwrap();
    world.step(&[
        SimCommand::SandboxSetHealth {
            unit: t2,
            hp: 650,
            shield: Some(0),
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::AttackTarget {
                units: vec![b],
                target: t2,
                queued: false,
            },
        },
    ]);
    for _ in 0..10 {
        world.step_tick();
        if world.unit(t2).unwrap().hp < 650 {
            break;
        }
    }
    assert_eq!(world.unit(t2).unwrap().hp, 640);
}
