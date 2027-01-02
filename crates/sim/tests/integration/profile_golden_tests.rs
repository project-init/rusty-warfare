//! Core profile regression tests using the same loader as a running game.

#![expect(
    clippy::expect_used,
    reason = "missing core fixtures must fail these regression tests"
)]

use std::{fmt::Debug, path::Path, sync::OnceLock};

use rw_modding::ModLoader;
use rw_sim::{UnitRole, UnitSimProfile, WeaponSimProfile};
use rw_types::{BakedRegistry, Fixed};

fn core() -> &'static BakedRegistry {
    static REGISTRY: OnceLock<BakedRegistry> = OnceLock::new();
    REGISTRY.get_or_init(|| {
        ModLoader::new()
            .load_directory(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods"))
            .expect("load core content")
            .registry
    })
}

fn unit(name: &str) -> UnitSimProfile {
    UnitSimProfile::derive_from_proto_in_registry(
        core().unit_by_code_name(name).expect("missing core unit"),
        core(),
    )
}

fn weapon(name: &str) -> WeaponSimProfile {
    WeaponSimProfile::derive_from_proto(
        core()
            .weapon_by_code_name(name)
            .expect("missing core weapon"),
    )
}

// Debug includes the raw Q16.16 integers, so even a one-bit change is observable.
// Pin each profile individually to keep failures local to the affected unit or weapon.
fn check_profile(name: &str, profile: &impl Debug, expected: &str) {
    let actual = blake3::hash(format!("{profile:?}").as_bytes()).to_hex();
    assert_eq!(&actual[..32], expected, "{name} changed\n{profile:#?}");
}

#[test]
fn core_profiles_match_golden_values() {
    assert_eq!(core().units.len(), UNIT_GOLDEN.len());
    for &(name, expected) in UNIT_GOLDEN {
        check_profile(name, &unit(name), expected);
    }
    assert_eq!(core().weapons.len(), WEAPON_GOLDEN.len());
    for &(name, expected) in WEAPON_GOLDEN {
        check_profile(name, &weapon(name), expected);
    }
}

#[test]
fn nautilus_uses_the_original_profile_without_a_finish_override() {
    let mut proto = core().unit_by_code_name("nautilus").unwrap().clone();
    assert_eq!(proto.traits.production_time_ticks.take(), None);
    let without_duration = UnitSimProfile::derive_from_proto_in_registry(&proto, core());
    check_profile(
        &proto.code_name,
        &without_duration,
        "fa74fd7b89b21fd9475852bac5479a3c",
    );
}

#[test]
fn every_renamed_unit_retains_its_complete_profile() {
    for proto in &core().units {
        let expected = UnitSimProfile::derive_from_proto_in_registry(proto, core());
        let standalone = UnitSimProfile::derive_from_proto(proto);
        let slug = proto.code_name.strip_prefix("core:").unwrap();
        let mut clone = proto.clone();
        for alias in [
            format!("test:renamed_{slug}"),
            format!("test:unit_{}", proto.id.0),
        ] {
            clone.code_name = alias;
            assert_eq!(
                UnitSimProfile::derive_from_proto_in_registry(&clone, core()),
                expected,
                "{slug}"
            );
            assert_eq!(
                UnitSimProfile::derive_from_proto(&clone),
                standalone,
                "{slug}"
            );
        }
    }
}

#[test]
fn every_renamed_weapon_retains_its_complete_profile() {
    for proto in &core().weapons {
        let expected = WeaponSimProfile::derive_from_proto(proto);
        let mut clone = proto.clone();
        for alias in [
            "test:plain",
            "core:flame_emp_torpedo",
            "core:artillery_artillery",
        ] {
            clone.code_name = alias.into();
            assert_eq!(
                WeaponSimProfile::derive_from_proto(&clone),
                expected,
                "{}",
                proto.code_name
            );
        }
    }
}

#[test]
fn explicit_traits_take_precedence_over_identity() {
    assert_eq!(unit("command_center").role, UnitRole::CommandCenter);
    assert_eq!(unit("robot_crab").wreck_credit_value, 0);
    assert_eq!(unit("tank").speed_scale_pct, 300);
    let mut crab = core().unit_by_code_name("robot_crab").unwrap().clone();
    crab.traits.reclaim_price = Some(127);
    crab.traits.speed_scale_pct = Some(100);
    let profile = UnitSimProfile::derive_from_proto_in_registry(&crab, core());
    assert_eq!(profile.wreck_credit_value, 127);
    assert_eq!(profile.effective_move_speed, crab.move_speed);
    crab.code_name = "core:command_center".into();
    assert_eq!(
        UnitSimProfile::derive_from_proto_in_registry(&crab, core()),
        profile
    );
}

#[test]
fn turret_mounts_retain_geometry_links_and_charge_timing() {
    assert_eq!(unit("mega_tank").turrets[1].parent_turret, None);
    assert_eq!(unit("mega_tank").turrets[1].linked_reload_turret, Some(0));
    assert_eq!(
        unit("heavy_sub").turrets[0].firing_arc_deg(),
        Fixed::from_int(360)
    );
    let ship = unit("heavy_missile_ship");
    let missile = core()
        .weapon_by_code_name("heavy_missile_ship_cannon")
        .unwrap();
    assert_eq!(ship.turrets.len(), 4);
    for (mount, (warmup, forward, lateral, master)) in ship.turrets.iter().zip([
        (0, 90, -50, None),
        (20, 90, 50, Some(0)),
        (40, 35, -50, Some(0)),
        (60, 35, 50, Some(0)),
    ]) {
        assert_eq!(mount.weapon_id, missile.id);
        assert_eq!(mount.parent_turret, None);
        assert_eq!(mount.link_delay_master, master);
        assert_eq!(mount.warmup_ticks, warmup);
        assert_eq!(mount.offset_fwd_tiles(), Fixed::from_ratio(forward, 100));
        assert_eq!(mount.offset_lat_tiles(), Fixed::from_ratio(lateral, 100));
    }
    let launcher = WeaponSimProfile::derive_from_proto(missile);
    assert_eq!(launcher.energy_per_shot, Fixed::ONE);
    assert_eq!(launcher.salvo_count, 1);
    assert_eq!(launcher.salvo_stagger(), []);
    let flight = launcher.flight_spec.unwrap();
    assert_eq!(flight.delaymove_height, Fixed::from_int(2));
    assert_eq!(flight.target_speed, Fixed::from_int(18));
    assert_eq!(flight.life_ticks, 240);
}

#[test]
fn scatter_and_stagger_are_specific_to_the_projectile() {
    assert_eq!(
        weapon("exp_tank_quad_cannon")
            .flight_spec
            .unwrap()
            .life_ticks,
        190
    );
    let quad = weapon("exp_tank_quad_cannon").flight_spec.unwrap();
    assert_eq!(quad.vertical_speed_px, Fixed::from_ratio(12, 10));
    assert_eq!(quad.gravity_px, Fixed::from_ratio(18, 100));
    let mortar = weapon("artillery_artillery");
    assert_eq!(mortar.target_ground_spread_px, Fixed::from_int(30));
    let flight = mortar.flight_spec.unwrap();
    assert_eq!(flight.muzzle_offset, Fixed::ONE);
    assert_eq!(flight.life_ticks, 150);
    assert_eq!(flight.vertical_speed_px, Fixed::from_ratio(12, 10));
    assert_eq!(flight.gravity_px, Fixed::from_ratio(18, 100));
    for name in ["flame_mech_flamer", "flame_turret_flamer"] {
        assert_eq!(weapon(name).target_ground_spread_px, Fixed::from_int(25));
        assert_eq!(weapon(name).speed_spread, Fixed::ONE);
    }
    let salvo = weapon("nautilus_surfaced_salvo");
    assert_eq!(salvo.target_ground_spread_px, Fixed::ZERO);
    assert_eq!(salvo.split_target_ground_spread_px, Fixed::from_int(5));
    assert_eq!(salvo.energy_per_shot, Fixed::ONE);
    let naut = unit("nautilus");
    let warmups: Vec<u16> = naut.turrets[1..7].iter().map(|t| t.warmup_ticks).collect();
    assert_eq!(warmups, vec![0, 20, 40, 60, 80, 100]);
    for t in &naut.turrets[2..7] {
        assert_eq!(t.link_delay_master, Some(1));
    }
}

#[test]
fn reinforced_price_is_independent_of_upgrade_payments_and_wreck_value() {
    let reinforced = unit("extractor_reinforced");
    assert_eq!(reinforced.cumulative_cost, 9_100);
    assert_eq!(reinforced.declared_price(), 10_100);
    assert_eq!(reinforced.wreck_credit_value, 3_185);
    assert_eq!(unit("extractor_t3").declared_price(), 6_100);
    assert_eq!(unit("extractor_overclocked").declared_price(), 14_100);
}

#[test]
fn core_type_levels_match_all_core_units() {
    assert_eq!(core().units.len(), 121);
    for level in 1..=3 {
        let mut names: Vec<_> = core()
            .units
            .iter()
            .filter(|u| u.traits.tech_level == Some(level))
            .map(|u| u.code_name.strip_prefix("core:").unwrap())
            .collect();
        names.sort_unstable();
        let expected = match level {
            1 => {
                "aa_turret_t1 aa_turret_t2 aa_turret_t3 air_factory_t1 air_factory_t2 \
                  anti_air_mech anti_nuke_defense artillery artillery_mech attack_submarine \
                  basic_mech battleship bug_bee bug_extractor bug_fly bug_generator \
                  bug_generator_n bug_melee bug_melee_large bug_melee_small bug_melee_t31 \
                  bug_nest bug_pickup bug_ranged bug_ranged_t2 bug_spore bug_turret bug_wasp \
                  builder builder_ship command_center credits_crates crystal_mid \
                  experimental_factory experimental_spider extractor_t1 fabricator_t1 fire_bee \
                  flak_turret flying_fortress gunboat helicopter hovertank interceptor ladybug \
                  land_factory_t1 land_factory_t2 landing_craft laser_defense_t1 \
                  laser_defense_t2 light_gunship mech_factory_t1 mega_tank missile_ship \
                  mobile_turret modular_spider nuke_launcher repair_bay robot_crab scout \
                  sea_factory_t1 sea_factory_t2 supply_depot supply_depot_t2 support_hovertank \
                  tank tank_destroyer turret_t1 underwater_probe wall_v watch_tower_t1"
            }
            2 => {
                "aa_beam_gunship aa_missile_tank amphibious_jet artillery_turret_t1 \
                  artillery_turret_t2 bomber bug_extractor_t2 bug_generator_n_t2 \
                  bug_generator_t2 carrier combat_engineer dropship experimental_tank \
                  extractor_t2 fabricator_t2 fabricator_t3 flame_mech flame_turret flying_mech \
                  gunship heavy_aa_ship heavy_anti_air_mech heavy_artillery heavy_battleship \
                  heavy_hovertank heavy_interceptor heavy_missile_ship heavy_sub heavy_tank \
                  laboratory laser_tank lightning_turret_t1 lightning_turret_t2 mammoth_tank \
                  mech_engineer mech_factory_t2 minigun_mech missile_airship nautilus \
                  plasma_mech plasma_tank spy_drone tesla_mech turret_t2 turret_t3 \
                  watch_tower_t2"
            }
            3 => "extractor_overclocked extractor_reinforced extractor_t3 shielded_hovertank",
            _ => unreachable!(),
        };
        assert_eq!(
            names,
            expected.split_whitespace().collect::<Vec<_>>(),
            "type level {level}"
        );
    }
}

#[test]
fn editor_visibility_and_tech_levels_are_independent_of_progression() {
    let mut hidden = Vec::new();
    let mut different_levels = Vec::new();
    for proto in &core().units {
        let name = proto.code_name.strip_prefix("core:").unwrap();
        let profile = unit(name);
        assert_eq!(proto.traits.tech_level, Some(profile.tech_level));
        assert!((1..=3).contains(&profile.tech_level));
        if !profile.show_in_editor {
            hidden.push(name);
        }
        if profile.tech_tier != profile.tech_level {
            different_levels.push((name, profile.tech_level));
        }
    }
    hidden.sort_unstable();
    different_levels.sort_unstable();
    assert_eq!(
        hidden,
        [
            "air_factory_t2",
            "bug_extractor_t2",
            "bug_generator_t2",
            "land_factory_t2",
            "laser_defense_t2",
            "mech_factory_t2",
            "mega_tank",
            "robot_crab",
            "sea_factory_t2",
            "supply_depot",
            "supply_depot_t2",
            "tank_destroyer",
            "wall_v",
        ]
    );
    assert_eq!(
        different_levels,
        [
            ("aa_turret_t2", 1),
            ("aa_turret_t3", 1),
            ("air_factory_t2", 1),
            ("anti_nuke_defense", 1),
            ("artillery_turret_t2", 2),
            ("bug_melee_t31", 1),
            ("bug_ranged_t2", 1),
            ("carrier", 2),
            ("experimental_factory", 1),
            ("experimental_spider", 1),
            ("experimental_tank", 2),
            ("fabricator_t3", 2),
            ("fire_bee", 1),
            ("flak_turret", 1),
            ("flying_fortress", 1),
            ("flying_mech", 2),
            ("land_factory_t2", 1),
            ("laser_defense_t2", 1),
            ("lightning_turret_t2", 2),
            ("mega_tank", 1),
            ("modular_spider", 1),
            ("nautilus", 2),
            ("nuke_launcher", 1),
            ("sea_factory_t2", 1),
            ("supply_depot_t2", 1),
            ("support_hovertank", 1),
            ("tank_destroyer", 1),
            ("turret_t3", 2),
        ]
    );
}

#[test]
fn abilities_declare_effects_and_cast_parameters() {
    assert_eq!(core().abilities.len(), 32);
    for ability in &core().abilities {
        assert!(
            ability
                .effect
                .as_deref()
                .is_some_and(|effect| !effect.is_empty()),
            "{}",
            ability.code_name
        );
    }
    let pods = core().ability_by_code_name("launch_scout_bot").unwrap();
    assert_eq!(pods.effect.as_deref(), Some("spawn_pods"));
    assert_eq!(pods.spawn_unit.as_deref(), Some("core:robot_crab"));
    assert_eq!(pods.spawn_count, Some(2));
    assert_eq!(pods.cast_ticks, Some(105));
    let blink = core().ability_by_code_name("gunship_blink").unwrap();
    assert_eq!(blink.blink_cast_ticks, Some(210));
    assert_eq!(blink.blink_range_tiles, Some(35.0));
}

// The migration comparison preserved every existing field except the Heavy Missile
// Ship's four independent launchers and the corresponding per-launch charge and count.
// These fingerprints also cover the newly exposed profile fields.
const UNIT_GOLDEN: &[(&str, &str)] = &[
    ("core:aa_beam_gunship", "19434f0499bbe11d3c7a316690809334"),
    ("core:aa_missile_tank", "667a0ceccb34c559d734ad87f2463db0"),
    ("core:aa_turret_t1", "b98f4ff9ca112c6ea2ed13d7a8998863"),
    // Linked 3-turret pivot+slave AA hierarchies (replacing legacy salvo stagger).
    ("core:aa_turret_t2", "8445ea3877f3ab82a91a5c924cb1a22f"),
    ("core:aa_turret_t3", "e1e4cf9d57d1561e9dae3d952ea98171"),
    ("core:air_factory_t1", "123cb6c2ec6419504149b8184daad42d"),
    ("core:air_factory_t2", "a8b5811f794b9fdafbbee75b67784da9"),
    ("core:amphibious_jet", "1ad8fcc2bb0440080b3d16c409e5c27b"),
    ("core:anti_air_mech", "e903df6c626c9d3b8ecd7b4cac7a4d8c"),
    ("core:anti_nuke_defense", "c0b2575c8073b08d7b1d37e07a637364"),
    ("core:artillery", "8106a7e1a1e36b9455af98146df09bb9"),
    ("core:artillery_mech", "07fb33356fba44342a46465d2de7e899"),
    (
        "core:artillery_turret_t1",
        "9df458ef88171a32857afd14a38923ec",
    ),
    (
        "core:artillery_turret_t2",
        "3dfc9c05675bfd1362775f624c12b597",
    ),
    // Built-in RNG stream parity (`advance_rng_on_discharge = false`).
    ("core:attack_submarine", "c41f91d6c5f9fb510f11c2e9d65f8a2c"),
    ("core:basic_mech", "eb38e20752fc46c0359e6eb96182fdc5"),
    ("core:battleship", "76b95fffd0250556fcdc914a9768e1fc"),
    ("core:bomber", "2f484e6e690d42f554edf08541b77ce3"),
    // DA-007: fixed-firing armed bug units (`is_fixed_firing = true`).
    ("core:bug_bee", "d6ad78fcfd969b2da3bb35b393febaf8"),
    ("core:bug_extractor", "b2ccb40875d23eaf33fdb8c7a1600b5e"),
    ("core:bug_extractor_t2", "275ce5061fd9213d65e0d01a7e19145d"),
    // P4DM-006: `is_fixed_firing = true`.
    ("core:bug_fly", "7dcefbcaa8442f3ceb247c5740843f5a"),
    ("core:bug_generator", "015a2c32d76ba33396b4e19f510df0ac"),
    // P4DM-006: `is_fixed_firing = true`.
    ("core:bug_generator_n", "500ef143f4a6bb244df53fb194805884"),
    (
        "core:bug_generator_n_t2",
        "575c4a61f93f5d2f3e9c28cda43e601e",
    ),
    ("core:bug_generator_t2", "aed9883d772517dc79eabcc57f4390ae"),
    // DA-007: fixed-firing armed bug units (`is_fixed_firing = true`).
    ("core:bug_melee", "5e805515addd08e78f4b71d168d5971b"),
    ("core:bug_melee_large", "e0fc0fb52797ec3aa21436aaec1be453"),
    ("core:bug_melee_small", "67d4e4505dfc7ffadcda67dcffaef2ba"),
    ("core:bug_melee_t31", "659d0c91b185e93faee049ca5d475c12"),
    ("core:bug_nest", "1f2bcbbfa2c38a417a01fc40e29134a6"),
    // DA-015: authentic transport slot cost (`1`); P4DM-006: `is_fixed_firing = true`.
    ("core:bug_pickup", "a71772fa8e4fe757498831575a87146e"),
    ("core:bug_ranged", "ce28ede09b7810bc9df91eb61f3b8f12"),
    ("core:bug_ranged_t2", "d02b1cb97292f277f8cd430594bbb7a7"),
    // P4DM-006: `is_fixed_firing = true`.
    ("core:bug_spore", "7f4e31d9867605cc9961a42c9fa9093c"),
    ("core:bug_turret", "49553b694cde713f57faaa0f499e2546"),
    ("core:bug_wasp", "9324256e09655a8c5b92bbb1576e14f9"),
    ("core:builder", "6d5a04484d59a45b77f72cdc741d371f"),
    ("core:builder_ship", "753eca215313edbdf11d9e8454524639"),
    // DA-001 / DA-015: `can_reclaim = false`, `transport_slot_cost = 5`.
    ("core:carrier", "a37b8679db4a58fb9d4dcff78cbd7a87"),
    ("core:combat_engineer", "7649c6c26f694608623bd1074e0a9bfb"),
    // Built-in RNG stream parity (`advance_rng_on_discharge = false`, `advance_rng_on_projectile = false`).
    ("core:command_center", "af584833b3da49c6b0e76d080d5b5e1c"),
    ("core:credits_crates", "dba5b4f6c1b78600b8f2ce440f814b61"),
    ("core:crystal_mid", "1c6aef4b0e3078981e029680973860e0"),
    // DA-015: authentic transport slot cost (`1`).
    ("core:dropship", "b79b71d49e7fe53d0be7621a77bfc5d1"),
    (
        "core:experimental_factory",
        "5f72dcde9db68029670e4a46f19dafeb",
    ),
    (
        "core:experimental_spider",
        "953b805354ec11c201e2623fcb904cc3",
    ),
    ("core:experimental_tank", "3691ea9666c61878376b5dd040e2cdcf"),
    (
        "core:extractor_overclocked",
        "d148709da401aeb610e431e83eb9b888",
    ),
    (
        "core:extractor_reinforced",
        "702ea99c8f9e5f17f6b0558b1afedb69",
    ),
    ("core:extractor_t1", "af8ef364f463db655399e6f58206db91"),
    ("core:extractor_t2", "523c658c8703311df53edf62d90d61ae"),
    ("core:extractor_t3", "4157e232ffaab7382d05e24e61a0d957"),
    ("core:fabricator_t1", "b214d9e517d0fe0cf0cbf84b86cca4cb"),
    ("core:fabricator_t2", "a969afa5a969899311e291c01375365a"),
    ("core:fabricator_t3", "b19adecb80566eddfa7ca7d1a9cc6824"),
    ("core:fire_bee", "634b0b42b9905231346b09db72939909"),
    ("core:flak_turret", "af810919a9d5960a2c4621c30604633b"),
    ("core:flame_mech", "8005fae4dd3e84e7335b95b9617b4635"),
    ("core:flame_turret", "37f59f9ca113d8b2e00049433a7295c4"),
    // DA-015: authentic transport slot cost (`1`).
    ("core:flying_fortress", "799ee0076b70cf0c54a61a6f392f7472"),
    ("core:flying_mech", "2cde631ac93556b5fe23a92525cbd04b"),
    // Built-in RNG stream parity (`advance_rng_on_discharge = false`, gunboat also `advance_rng_on_projectile = false`).
    ("core:gunboat", "24c656d42ef61ee8e9585a6ae3c75da8"),
    // DA-013: `tech_tier = 2`.
    ("core:gunship", "048bec2f8705eababbe9278ed91d8a9c"),
    ("core:heavy_aa_ship", "087fe6e7d7958ffd8b3c3f7a8dbb83b6"),
    (
        "core:heavy_anti_air_mech",
        "bdb5a54fe47d47b7ae4aadc236843355",
    ),
    ("core:heavy_artillery", "56d4af9d474e0fecc0eb5d2411e97a14"),
    ("core:heavy_battleship", "9ac4805fa6defa5edc95906c02de4ea2"),
    // Built-in RNG stream parity (`advance_rng_on_discharge = false`) + DA-013 (`tech_tier = 2`).
    ("core:heavy_hovertank", "da8edae3323d01867504bd0907cf088e"),
    // Unrestricted 360-degree pivot+slave turret arc (removed spurious 120-degree hull arc).
    ("core:heavy_interceptor", "04cba358ef946d5137fcccae8eb6f33d"),
    (
        "core:heavy_missile_ship",
        "a35867c0c9bdf48f59e2f8a1b7558b16",
    ),
    ("core:heavy_sub", "d9ed2e53dec9f1cdb6b7e9af57e77cb8"),
    ("core:heavy_tank", "20ad81119c6199a83211a36b1bcfd9fb"),
    ("core:helicopter", "6632cf1197222649a61ab1f8537a6d7b"),
    // Built-in RNG stream parity (`advance_rng_on_discharge = false`).
    ("core:hovertank", "d27702d3e3336f4f32499a4bb43cd70a"),
    // Authentic 2-turret pivot+slave nose mount with unrestricted 360-degree arc.
    ("core:interceptor", "c9624be43d16335b32b6d345c6faa6f5"),
    ("core:laboratory", "78b2afc0dd5380e2c2510bca8a12ac5b"),
    ("core:ladybug", "820ed4c1a8d72a36f9cc4db27bff9c3d"),
    ("core:land_factory_t1", "f081333251eb6692c739529a23d0243b"),
    ("core:land_factory_t2", "9803b71c896c9bd28d841d90e19eb05a"),
    // DA-015: authentic transport slot cost (`1`).
    ("core:landing_craft", "e0dd8683e3321266587875a134c992b8"),
    ("core:laser_defense_t1", "8e60b5506b16fd873d32133555afe56b"),
    ("core:laser_defense_t2", "3858c53446ef5f7507d7890a85ea9c08"),
    ("core:laser_tank", "1ba91bfeaeaf9a0517202c48dc62dd52"),
    ("core:light_gunship", "3d25f8af46bbcd3eab1a93059b6eb4ca"),
    // Forward pivot offset (`offset_fwd_tiles = 0.30`).
    (
        "core:lightning_turret_t1",
        "87ed341cc457f65847042b593bc9da92",
    ),
    (
        "core:lightning_turret_t2",
        "99fdfccf7b48c138bcf8c42b2cb7a38f",
    ),
    ("core:mammoth_tank", "571e1b807057ed1df07f7c427bf2817f"),
    // Lateral barrel origin offset (`barrel_x_px = -14.0`).
    ("core:mech_engineer", "3d92130c4fd65702fef1d92777ce2ba1"),
    ("core:mech_factory_t1", "027ba65a5f9f6e1ae0a98817bb2cbb7e"),
    ("core:mech_factory_t2", "838032f8034c9b562daa0594180559b3"),
    // Single physical turret (`aa_launcher` unparented at (0,0)) + built-in RNG stream parity.
    ("core:mega_tank", "20a173a9be8f7a33c467b042c11cb125"),
    ("core:minigun_mech", "2fb109f6a187d6f2298b389d30b69562"),
    ("core:missile_airship", "e8ebf7011f9ec7d57fc94d9a2e81e87d"),
    // Built-in RNG stream parity (`advance_rng_on_discharge = false`).
    ("core:missile_ship", "0bef900bcb5f761d95df3fe52712d022"),
    ("core:mobile_turret", "e64c7979726182f8a10354a8934f305a"),
    // P4DM-005: authored `max_attack_range_px = 290.0` and `turret_multi_targeting = true`.
    ("core:modular_spider", "dd5ad387e7b9dd6b0537ee92ce30cf5d"),
    // DA-015: authentic transport slot cost (`1`).
    ("core:nautilus", "fa74fd7b89b21fd9475852bac5479a3c"),
    // P4DM-006: `main` turret `can_shoot = false`.
    ("core:nuke_launcher", "d0ec3332d0d33d8a7c98c75507ad0133"),
    ("core:plasma_mech", "142f24c5e509fc167e288324caa8d2af"),
    ("core:plasma_tank", "6357363a104a69fc7d76ee25009dd83f"),
    ("core:repair_bay", "9d5cf52e729aaf3dad5cabb69dfe527a"),
    ("core:robot_crab", "0d225f7f55d7dbe974986e247ffe5a1c"),
    ("core:scout", "81d79cea62f7dbc365bdab3fcbc188eb"),
    ("core:sea_factory_t1", "08f1d3e11abc53bff36e2d38e6f59f6b"),
    ("core:sea_factory_t2", "fbbc38c4959b6c62cbf28cfa2fc279b5"),
    (
        "core:shielded_hovertank",
        "95d1fa84705d5c55521528d249421039",
    ),
    ("core:spy_drone", "92ce0f29742e01b25b9effc045ee83be"),
    ("core:supply_depot", "7529483f5ed88744d4d2477715390382"),
    ("core:supply_depot_t2", "2bf9e89498742063a693da7ca9e2ea57"),
    // DA-001 / DA-015: `can_reclaim = false`, `transport_slot_cost = 1`.
    ("core:support_hovertank", "0eed3cab4c1cbce07c8d586b32a1c071"),
    ("core:tank", "3c6703cdaa75c1bb1c474be99387101f"),
    ("core:tank_destroyer", "d0cfac62069d578b438e311746aa45bc"),
    ("core:tesla_mech", "6312ac2eca25073d34ca3489c14f6d32"),
    ("core:turret_t1", "c16cea76f887acd3a353d1d038fe666f"),
    ("core:turret_t2", "6b3fc60656ddaa4851d8161e11fcc3bd"),
    ("core:turret_t3", "95c127f242c0183e5449c22dee9406de"),
    ("core:underwater_probe", "f7202d577987644af6864d4a6bdd0c15"),
    ("core:wall_v", "0c7db04ae04cb736c39ed9027ee6557c"),
    ("core:watch_tower_t1", "8f954111b5c7dba67278b45f40bac058"),
    ("core:watch_tower_t2", "01aad97fa1a948bd23fd9dc100136593"),
];

const WEAPON_GOLDEN: &[(&str, &str)] = &[
    (
        "core:aa_beam_gunship_beam",
        "0efafc303478f57e62d48d5d4fafb656",
    ),
    (
        "core:aa_missile_tank_sam",
        "b142baeff519a454f44771ccb8e5f2a2",
    ),
    // Exact binary32 reload + aim-offset copy (and removal of legacy salvo stagger on T2/T3).
    ("core:aa_turret_t1_sam", "60d46898d6b43cd8b17ac60918d894e4"),
    ("core:aa_turret_t2_sam", "b1133e4c2bde4b8af1467106e48cbb4c"),
    ("core:aa_turret_t3_sam", "ef95019b5c671fe02554b9ea80ad3e43"),
    (
        "core:amphibious_jet_lightning",
        "c7cb90b1c79a1ee45b542fad97432c04",
    ),
    // Aim-offset copy parity.
    (
        "core:anti_air_mech_cannon",
        "9bce7ad9258b758d675ad2c002db2d8d",
    ),
    (
        "core:anti_nuke_interceptor",
        "0918d3f5920e54680e1cdd73f16cfb46",
    ),
    (
        "core:artillery_artillery",
        "851eff7843abb691e859a085ec0798dd",
    ),
    (
        "core:artillery_mech_artillery",
        "3724282c26160e8b761fc34894d2cda3",
    ),
    (
        "core:artillery_turret_t1_artillery",
        "3cefc5e6f88f466a73d015f5633b2971",
    ),
    (
        "core:artillery_turret_t2_artillery",
        "f574748635520896f4766402029d114b",
    ),
    (
        "core:attack_submarine_torpedo",
        "f066ddcd7f08ec2a142f26b107f9d4ab",
    ),
    ("core:basic_mech_cannon", "9a9771c79e3d027c00f7299f76edd439"),
    (
        "core:battleship_cannon_aft",
        "fc4e4d6ea44795cc512d33ca7a04a861",
    ),
    (
        "core:battleship_cannon_fore",
        "3f5f8145aa0d03920cadecab9ef64ce5",
    ),
    ("core:bomber_payload", "073ec7aa80d1237de9c378ae5ae435d6"),
    ("core:bomber_torpedo", "a49bf40fcad3fc8a88cf152f65f55554"),
    ("core:bug_alpha_bite", "7a41ab4b668e7a76d7214bad26b76c1a"),
    ("core:bug_bite", "045de79a75b7dca3813e8850ad0033f0"),
    ("core:bug_bite_large", "045de79a75b7dca3813e8850ad0033f0"),
    ("core:bug_bite_small", "045de79a75b7dca3813e8850ad0033f0"),
    ("core:bug_spit", "8ce98e09953b58a6fc32afc2e7287751"),
    ("core:bug_spit_t2", "74a9aa1f28862098af98284cbc28352c"),
    ("core:bug_sting", "045de79a75b7dca3813e8850ad0033f0"),
    // Aim-offset copy parity.
    ("core:bug_turret_spit", "e6d74e46c163d71ce4db523f15db64b2"),
    ("core:bug_wasp_spit", "8ce98e09953b58a6fc32afc2e7287751"),
    // Aim-offset copy parity.
    ("core:carrier_aa", "a3584daab1f040401d98033c51d79595"),
    ("core:carrier_cannon", "c52cb0545806356ef058123eb7ad7f64"),
    // Aim-offset copy parity.
    ("core:carrier_torpedo", "fd1b1ae9560b53b0293bb1f249e3e7a1"),
    (
        "core:combat_engineer_blaster",
        "ea40aff523032de97214f4d5d0a2e2da",
    ),
    // Aim-offset copy parity.
    (
        "core:combat_engineer_torpedo",
        "8f2ce0cdc57ef51bd838b39d47d6b6d1",
    ),
    (
        "core:command_center_cannon",
        "ea51fc00ad9502eaba3e15a6cf2cd51d",
    ),
    (
        "core:exp_spider_artillery",
        "43a716688b3eb3a3c061647c98bbbbc9",
    ),
    ("core:exp_spider_plasma", "8a2bdb248af4134b422719bc068c17bb"),
    ("core:exp_tank_aa_sam", "779f996847ade417ba10c2732c1a5d8e"),
    (
        "core:exp_tank_quad_cannon",
        "8673a897934a1e87f0dc4882b7460dd8",
    ),
    ("core:fire_bee_laser", "269c021a861ee5eb194690f0c5e286f8"),
    ("core:fire_bee_missile", "470644e55c5e754108baf579b569c1d7"),
    ("core:flak_turret_sam", "daf93d851982d328e5beed0fca8dd43a"),
    ("core:flame_mech_flamer", "d873a21389150109a41cb803d6bb27ed"),
    (
        "core:flame_turret_flamer",
        "e709aa37c4f3deb3471077c52e7a5998",
    ),
    // Aim-offset copy parity.
    (
        "core:flying_fortress_cannon",
        "7dba45aaf6d7d86cdc799556c44d6819",
    ),
    ("core:flying_mech_rifle", "9e37be4813a1ebe31f0287fcff457d8e"),
    ("core:gunboat_cannon", "3b7773e152691eca39349b0a83792da5"),
    ("core:gunship_cannon", "23ce1f3f63c8611d572a499966d70a01"),
    (
        "core:heavy_aa_mech_flak",
        "a13083912ab330374b3cc60b3f9753c8",
    ),
    ("core:heavy_aa_mech_gun", "198bb5a5422d114170d22ed4250e1906"),
    ("core:heavy_aa_ship_sam", "f20bcb716c3ebeb89385d1faa5582bc6"),
    (
        "core:heavy_artillery_artillery",
        "c21da4804330c4f592d49b0a65a3064e",
    ),
    (
        "core:heavy_battleship_main",
        "560abf420314b740ddf4b9c777370424",
    ),
    (
        "core:heavy_battleship_secondary",
        "21f31ebb92e7d9442c6d19d66c363054",
    ),
    // Aim-offset copy parity.
    (
        "core:heavy_battleship_torpedo",
        "3e83874477ac660870752fe77c8091a7",
    ),
    (
        "core:heavy_hovertank_cannon",
        "113edb94551acdf81fef64246b5793ba",
    ),
    (
        "core:heavy_interceptor_cannon",
        "b379397f86b8aabe678052d83a2a41ee",
    ),
    (
        "core:heavy_missile_ship_cannon",
        "db44d217656d7428e6a946cdd1a0e880",
    ),
    ("core:heavy_sub_torpedo", "05eda9129cb661a052952358a2c1edb4"),
    // Aim-offset copy parity.
    (
        "core:heavy_sub_torpedo_stage2",
        "cac7c12d76a871d2269df45d763b04ef",
    ),
    ("core:heavy_tank_aa", "fdb9b4d50121ebb27534e2c22397ca52"),
    ("core:heavy_tank_cannon", "0070d52cb8da6772b44be72af11f14b1"),
    ("core:helicopter_cannon", "c4bbe09765e1a4e8228b75113764a7f2"),
    ("core:hovertank_cannon", "87f959a825d3be94507b5917311edea6"),
    (
        "core:interceptor_cannon",
        "d7b036a9e5f5a4211f6e6398a13ea34c",
    ),
    ("core:ladybug_bite", "d982e81e3fb19c0489c583248710da1a"),
    ("core:laser_tank_laser", "c462881db1c9b2ecf35a517ebc90e581"),
    (
        "core:light_gunship_cannon",
        "5ac7f7faa838e847702c611b3adc0fc9",
    ),
    (
        "core:lightning_turret_t1_lightning",
        "f5eb435306974673f37608cb54711f50",
    ),
    (
        "core:lightning_turret_t2_lightning",
        "90439ba7918b037ea54d23dbf9f6a5f8",
    ),
    (
        "core:mammoth_tank_lightning",
        "34b86e5c305facff014d13bbb49bc5a2",
    ),
    // Aim-offset copy parity.
    (
        "core:mech_engineer_cannon",
        "352590c22b162179eb5c4124bb4e028e",
    ),
    ("core:mega_tank_aa", "52b1cfd6ab66c3d49dd733c51f8aef39"),
    ("core:mega_tank_cannon", "e52c536cf964cf103a8843f9a6b8cf08"),
    (
        "core:minigun_mech_cannon",
        "60f5e478cbafc25350b98397daf26505",
    ),
    // Aim-offset copy + missile flight wobble (`0.4 px / 48t`).
    (
        "core:missile_airship_cannon",
        "2c381da96f90bfea7541fc3873d355de",
    ),
    (
        "core:missile_ship_cannon",
        "010b53b1c5f3c1ae2b994ecc09382deb",
    ),
    (
        "core:missile_ship_torpedo",
        "893c40977863662cc4d812e484ddde50",
    ),
    (
        "core:mobile_turret_cannon",
        "4261377389704c166e04f8ca515e1a3a",
    ),
    ("core:modular_aa_flak", "e7ff5424775bc046ff6b554ef457a41a"),
    ("core:modular_aa_turret", "81a3dd0d7ec8b82794bf0bc12bda4d48"),
    (
        "core:modular_aa_turret_t2",
        "ec874c7d650bc713b17b448e06f83ff5",
    ),
    ("core:modular_artillery", "be5bc02201cb1fee14504b9d31fa65b2"),
    (
        "core:modular_gun_turret",
        "5101e9be187025e51589adca9b72d1a9",
    ),
    (
        "core:modular_gun_turret_t2",
        "95fb49e0442e1d4cd8ad460b2340c860",
    ),
    ("core:modular_lightning", "92842b275ab7cbd67cb8fcc9c331e62c"),
    ("core:modular_small_gun", "74d83f3a2c332a3e8b6576453e3a0d4c"),
    (
        "core:modular_small_gun_t2",
        "74d83f3a2c332a3e8b6576453e3a0d4c",
    ),
    (
        "core:modular_spider_cannon",
        "f34749429b1c6c69f8d856a2684c9b8f",
    ),
    (
        "core:nautilus_surfaced_salvo",
        "7a1b80c5f6308bd3629e32bd0eea786f",
    ),
    (
        "core:nautilus_torpedo_salvo",
        "2535a392fbcdeaaaa9aea005d755b3fa",
    ),
    ("core:nuke_warhead", "f758c9c32bbda81c37d9637865ab2189"),
    (
        "core:plasma_mech_cannon",
        "6de03b49b7e819d0556d5eabd5a231ee",
    ),
    // Aim-offset copy parity.
    (
        "core:plasma_tank_cannon",
        "8748d7680d0bebf38f5822d654ccef38",
    ),
    ("core:robot_crab_cannon", "19f1f189d3a644b842f8cbbbc3486865"),
    ("core:scout_cannon", "c76c037bf879fa2258b399ec3fe33ec2"),
    (
        "core:shielded_hovertank_beam",
        "5cd3e9d4fc111425e231bc0fdc0514a3",
    ),
    (
        "core:support_hovertank_main",
        "128c8e1dcc9d4b7c4bb6e06044a0f37d",
    ),
    (
        "core:support_hovertank_plasma",
        "e2f9e065f99c86420a54f0eef976bdb6",
    ),
    ("core:tank_cannon", "54bf04355896fbc12e25dd3ed5dcd422"),
    (
        "core:tank_destroyer_cannon",
        "e28d37bd9746ce03719e19f0f60132b8",
    ),
    (
        "core:tesla_mech_lightning",
        "d6d93ca3ae8451dbf2042f55ead995b9",
    ),
    ("core:turret_t1_cannon", "ac0e604deeca7643a5adc504997d9e0f"),
    ("core:turret_t2_cannon", "ec0d1cc6a1ef7eb7a79425b013ee52ec"),
    ("core:turret_t3_cannon", "224e6c3f4e898f04271214f309abebdc"),
    // Exact binary32 100-tick reload + aim-offset copy parity.
    (
        "core:underwater_probe_torpedo",
        "bc5149d0e3d0d26dd13eded3b442d46e",
    ),
];
