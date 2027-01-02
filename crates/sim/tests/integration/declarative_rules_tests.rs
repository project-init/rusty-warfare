//! Authored values must survive baking, profile derivation and live validation.
use std::{
    path::Path,
    sync::{Arc, OnceLock},
};

use rw_modding::{
    ModLoader,
    schema::{UnitDraft, bake_ability, bake_game_mode, bake_unit, bake_weapon},
};
use rw_sim::{MapData, SimCommand, SimWorld, UnitSimProfile, WeaponSimProfile};
use rw_types::{
    AbilityId, BakedRegistry, Fixed, MatchConfig, ModeRules, TeamId, UnitTypeId, Vec2Fx, WeaponId,
};

#[cfg(test)]
fn core() -> &'static BakedRegistry {
    static CORE: OnceLock<BakedRegistry> = OnceLock::new();
    CORE.get_or_init(|| {
        ModLoader::new()
            .load_directory(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods"))
            .unwrap()
            .registry
    })
}

fn world(reg: BakedRegistry) -> SimWorld {
    SimWorld::with_world(
        MapData::flat_industrial(96, 96),
        Arc::new(reg),
        45,
        2,
        MatchConfig::default_skirmish(45, "rules"),
    )
}

#[test]
fn declared_price_is_independent_of_upgrade_and_wreck_costs() {
    let mut unit = core()
        .unit_by_code_name("extractor_reinforced")
        .unwrap()
        .clone();
    let profile = UnitSimProfile::derive_from_proto_in_registry(&unit, core());
    assert_eq!(profile.declared_price(), 10_100);
    assert_eq!(profile.cumulative_cost, 9_100);
    assert_eq!(profile.wreck_credit_value, 3_185);
    unit.code_name = "z:citadel".into();
    for cost in [9_099, 9_100, 9_101] {
        unit.traits.cumulative_cost = Some(cost);
        for price in [None, Some(3141)] {
            unit.traits.declared_price = price;
            let p = UnitSimProfile::derive_from_proto_in_registry(&unit, core());
            assert_eq!(p.declared_price(), price.unwrap_or(cost));
            assert_eq!(p.cumulative_cost, cost);
        }
    }
}

#[test]
fn reclaim_refunds_the_declared_price_of_a_completed_extractor() {
    let mut sim = world(core().clone());
    let player = rw_types::PlayerId(0);
    sim.set_player_income_multiplier(player, 0);
    let pos = Vec2Fx::from_ints(20, 20);
    let extractor = sim
        .spawn_unit(
            TeamId(0),
            core().unit_by_code_name("extractor_reinforced").unwrap().id,
            pos,
        )
        .unwrap();
    let builder = sim
        .spawn_unit(
            TeamId(0),
            core().unit_by_code_name("builder").unwrap().id,
            Vec2Fx::from_ints(17, 20),
        )
        .unwrap();
    let before = sim.player_credits(player);
    sim.step(&[
        SimCommand::SandboxSetHealth {
            unit: extractor,
            hp: 1,
            shield: Some(0),
        },
        SimCommand::Player {
            player,
            command: rw_types::PlayerCommand::Reclaim {
                builders: vec![builder],
                point: pos,
            },
        },
    ]);
    sim.step_ticks(120);
    assert!(sim.unit(extractor).is_none());
    assert_eq!(sim.player_credits(player) - before, 8_080);
}

#[test]
fn pixel_flags_govern_both_bounds_and_cast_validation() {
    let mut sim = world(core().clone());
    let origin = Vec2Fx::from_ints(10, 10);
    let caster = sim
        .spawn_unit(
            TeamId(0),
            core().unit_by_code_name("tank").unwrap().id,
            origin,
        )
        .unwrap();
    for pixels in [false, true] {
        for value in [39, 40, 41] {
            let scale = if pixels { 20 } else { 1 };
            let draft = toml::from_str(&format!("code_name='z:gun'\ndamage=1\nrange={value}\nmin_range={value}\nrange_in_pixels={pixels}")).unwrap();
            let gun = bake_weapon(WeaponId(1), &draft).unwrap();
            let p = WeaponSimProfile::derive_from_proto(&gun);
            let expected = Fixed::from_ratio(value, scale);
            assert_eq!(gun.range, expected);
            assert_eq!(gun.traits.min_range, Some(expected));
            assert_eq!(p.effective_range, expected);
            assert_eq!(p.min_range, expected);
            let draft = toml::from_str(&format!(
                "code_name='z:drain'\neffect='emp'\nrange={value}\nrange_in_pixels={pixels}"
            ))
            .unwrap();
            let ability = bake_ability(AbilityId(1), &draft).unwrap();
            assert_eq!(ability.parameters().range, expected);
            let valid = |x| {
                sim.can_activate_ability(
                    caster,
                    &ability,
                    Some(origin + Vec2Fx::new(x, Fixed::ZERO)),
                    false,
                )
            };
            assert!(valid(expected));
            assert!(!valid(expected + Fixed::from_ratio(1, 100)));
            assert_eq!(valid(Fixed::from_int(10)), !pixels);
        }
    }
    let sting = core().weapon_by_code_name("bug_sting").unwrap();
    assert_eq!(sting.range, Fixed::from_ratio(9, 20));
    assert_eq!(
        WeaponSimProfile::derive_from_proto(sting).effective_range,
        Fixed::from_ratio(9, 20)
    );
}

#[test]
fn untagged_weapon_and_mode_defaults_ignore_names() {
    let mut gun = core().weapons[0].clone();
    gun.traits = rw_types::WeaponTraitsProto::default();
    gun.code_name = "user:lightning_arc".into();
    let first = WeaponSimProfile::derive_from_proto(&gun);
    assert!(!first.is_lightning);
    gun.code_name = "user:mild".into();
    assert_eq!(first, WeaponSimProfile::derive_from_proto(&gun));
    for name in [
        "sandbox",
        "no_nukes_tactical",
        "experimental_wars",
        "addon:arena",
    ] {
        let draft = toml::from_str(&format!("code_name='{name}'")).unwrap();
        assert_eq!(
            bake_game_mode(&draft).unwrap().rules(),
            ModeRules::default()
        );
    }
}

#[test]
fn validated_loadouts_keep_renamed_objective_and_reject_unresolved_references() {
    let mut reg = core().clone();
    let hq = reg
        .units
        .iter_mut()
        .find(|u| u.code_name == "core:command_center")
        .unwrap();
    hq.code_name = "z:capitol".into();
    let id = hq.id;
    let plan = world(reg.clone())
        .plan_match_starting_unit_commands(None)
        .unwrap();
    assert_eq!(plan.len(), 4);
    assert_eq!(
        plan.iter()
            .filter(
                |cmd| matches!(cmd,SimCommand::SandboxSpawnUnit {unit_type,..} if *unit_type==id)
            )
            .count(),
        2
    );
    reg.units.retain(|u| u.code_name != "core:builder");
    let mut w = world(reg);
    assert!(
        w.spawn_match_starting_units()
            .unwrap_err()
            .to_string()
            .contains("builder")
    );
    assert_eq!(w.snapshot().units.len(), 0);

    for rename in [true, false] {
        let mut r = core().clone();
        let name = "core:modular_small_gun";
        if rename {
            r.weapons
                .iter_mut()
                .find(|w| w.code_name == name)
                .unwrap()
                .code_name = "z:cannon".into();
        } else {
            r.weapons.retain(|w| w.code_name != name);
        }
        let err = BakedRegistry::bake(r.mods, r.units, r.weapons, r.abilities).unwrap_err();
        assert!(err.to_string().contains(name), "{err}");
    }
}

#[test]
fn small_positive_radii_and_missile_speeds_survive_spawn_and_reload() {
    let draft: UnitDraft = toml::from_str(
        r"
        code_name = 'z:outpost'
        max_hp = 10
        radius = 0.1
        [anti_nuke_spec]
        max_stored = 2
        build_ticks = 5
        intercept_radius = 6.25
        interceptor_speed = 3.5
        launch_speed = 0.25
        acceleration = 0.125
        min_height = 0.5
        [nuke_spec]
        max_stored = 2
        build_ticks = 1
        core_damage = 0
        launch_speed = 0.125
        max_speed = 3.25
        acceleration = 0.25
        splash_radius = 0.5
    ",
    )
    .unwrap();
    let bake = |d: &UnitDraft| {
        bake_unit(
            UnitTypeId(1),
            d,
            &std::collections::BTreeMap::new(),
            &std::collections::BTreeMap::new(),
        )
    };
    let (p, _) = bake(&draft).unwrap();
    let radius = p.radius;
    assert!((radius.to_f64() - 0.1).abs() < 0.00001);
    let reg = BakedRegistry::bake(vec![], vec![p], vec![], vec![]).unwrap();
    let mut sim = world(reg.clone());
    let u = sim
        .spawn_unit(TeamId(0), UnitTypeId(1), Vec2Fx::from_ints(8, 8))
        .unwrap();
    assert_eq!(sim.unit(u).unwrap().radius, radius);
    sim.swap_registry(Arc::new(reg));
    assert_eq!(sim.unit(u).unwrap().radius, radius);
    let profile = sim.unit_profile(UnitTypeId(1));
    let anti = profile.anti_nuke_spec.unwrap();
    assert_eq!(anti.intercept_radius, Fixed::from_ratio(25, 4));
    assert_eq!(anti.interceptor_speed, Fixed::from_ratio(7, 2));
    assert_eq!(anti.launch_speed, Fixed::from_ratio(1, 4));
    assert_eq!(anti.min_height, Fixed::HALF);
    let silo = profile.nuke_spec.unwrap();
    assert_eq!(silo.core_damage, 0);
    assert_eq!(silo.blast_radius, Fixed::HALF);
    assert_eq!(silo.travel_speed, Fixed::from_ratio(13, 4));
    assert_eq!(silo.launch_speed, Fixed::from_ratio(1, 8));
    for invalid in [-1.0, 0.0, 1e-10] {
        let mut bad = draft.clone();
        bad.radius = invalid;
        assert!(bake(&bad).is_err());
        let mut bad = draft.clone();
        bad.anti_nuke_spec.as_mut().unwrap().interceptor_speed = invalid;
        assert!(bake(&bad).is_err());
    }
}

#[test]
fn mod015_set_winner_rejects_neutral_and_unrepresented_teams() {
    use rw_sim::world::NEUTRAL_TEAM;
    use rw_sim::{ModEventSink, ModMutation, SimWorldView};
    use rw_types::{Tick, WinCondition};

    struct ScriptedWinnerSink {
        by_tick: std::collections::BTreeMap<u64, Vec<ModMutation>>,
    }

    impl ModEventSink for ScriptedWinnerSink {
        fn on_tick(&mut self, _view: &SimWorldView<'_>, tick: Tick, out: &mut Vec<ModMutation>) {
            if let Some(muts) = self.by_tick.remove(&tick.0) {
                out.extend(muts);
            }
        }
    }

    let mut cfg = MatchConfig::default_skirmish(15, "mod015_winner");
    cfg.win_condition = WinCondition::CustomScript;
    let mut sim = SimWorld::with_world(
        MapData::flat_industrial(64, 64),
        Arc::new(core().clone()),
        15,
        2,
        cfg.clone(),
    );

    let mut sink = ScriptedWinnerSink {
        by_tick: std::collections::BTreeMap::from([
            (0, vec![ModMutation::SetWinner { team: TeamId(255) }]),
            (1, vec![ModMutation::SetWinner { team: NEUTRAL_TEAM }]),
            (
                2,
                vec![
                    ModMutation::SetWinner { team: TeamId(0) },
                    ModMutation::SetWinner { team: TeamId(255) },
                    ModMutation::SetWinner { team: NEUTRAL_TEAM },
                ],
            ),
        ]),
    };

    // Tick 0: unrepresented team 255 must be ignored.
    let _ = sim.step_with_hooks(&[], Some(&mut sink));
    assert!(!sim.is_match_over());
    assert_eq!(sim.winner_team(), None);
    assert!(!sim.is_draw());

    // Tick 1: NEUTRAL_TEAM must be ignored.
    let _ = sim.step_with_hooks(&[], Some(&mut sink));
    assert!(!sim.is_match_over());
    assert_eq!(sim.winner_team(), None);
    assert!(!sim.is_draw());

    // Tick 2: valid TeamId(0) wins cleanly; invalid/neutral winners in the same tick cannot force a draw.
    let _ = sim.step_with_hooks(&[], Some(&mut sink));
    assert!(sink.by_tick.is_empty());
    assert!(sim.is_match_over());
    assert_eq!(sim.winner_team(), Some(TeamId(0)));
    assert!(!sim.is_draw());

    // Simultaneous valid teams still produce a draw.
    let mut sim_draw = SimWorld::with_world(
        MapData::flat_industrial(64, 64),
        Arc::new(core().clone()),
        16,
        2,
        cfg,
    );
    let mut draw_sink = ScriptedWinnerSink {
        by_tick: std::collections::BTreeMap::from([(
            0,
            vec![
                ModMutation::SetWinner { team: TeamId(0) },
                ModMutation::SetWinner { team: TeamId(1) },
            ],
        )]),
    };
    let _ = sim_draw.step_with_hooks(&[], Some(&mut draw_sink));
    assert!(draw_sink.by_tick.is_empty());
    assert!(sim_draw.is_match_over());
    assert_eq!(sim_draw.winner_team(), None);
    assert!(sim_draw.is_draw());
}
