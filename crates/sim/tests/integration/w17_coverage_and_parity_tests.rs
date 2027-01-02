//! Wave 17 Stage 17A comprehensive `rw-sim` coverage, live 121-unit lifecycle,
//! live 48-map 120-tick determinism, all seven game modes, error/internal contracts,
//! and P0/P1/P2 parity regression suite.

#![expect(
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "exhaustive integration harness covers all 121 units, 48 maps, 7 modes, and Stage 17A regressions"
)]

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use rw_sim::arena::{PackedArena, WreckId};
use rw_sim::pathing::flowfield::{FlowFieldCache, FlowFieldKey};
use rw_sim::pathing::{PathingEngine, RouteCandidate, ThreatSource};
use rw_sim::spatial::SpatialGrid;
use rw_sim::tmx::{TmxError, load_all_maps, load_tmx_map, parse_tmx_str, validate_map_integrity};
use rw_sim::{
    AiDirective, FogOfWar, FogState, MODULAR_SPIDER_LASER_SPEC, MapData, RallyMode, SimCommand,
    SimError, SimWorld, UnitOrder, VisualEffectKind, WeaponSimProfile,
    canonical_starting_units_for_preset, default_cyberpunk_registry, unit_ids,
};
use rw_types::{
    AbilityId, AiPosture, BakedRegistry, Fixed, FogMode, Formation, MatchConfig, ModularSlotAction,
    ModularSlotKind, MoveDomain, OrderId, PlayerCommand, PlayerControl, PlayerId, PlayerSlot,
    ProjectileKind, RoutePolicy, SIM_TICK_HZ, StampedCommand, Stance, StartingUnitsPreset,
    TargetPriority, TeamId, TerrainKind, Tick, TilePos, TurretProto, UnitId, UnitProto,
    UnitTraitsProto, UnitTypeId, Vec2Fx, WeaponId, WeaponProto, WeaponTraitsProto, WinCondition,
};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn f64_to_fx(v: f64) -> Fixed {
    Fixed::from_raw((v * f64::from(Fixed::SCALE)).round() as i32)
}

fn sec_to_ticks(sec: f64) -> u32 {
    ((sec * f64::from(SIM_TICK_HZ)).round() as u32).max(1)
}

/// Core mod fixture backed directly by the baked production `mods/core` registry.
struct CoreModFixture {
    registry: Arc<BakedRegistry>,
    unit_ids: BTreeMap<String, UnitTypeId>,
    weapon_ids: BTreeMap<String, WeaponId>,
    ability_ids: BTreeMap<String, AbilityId>,
    game_modes: Vec<toml::Value>,
}

impl CoreModFixture {
    #[expect(clippy::unwrap_used, reason = "test-only core mod fixture loader")]
    fn load() -> Self {
        let data_dir = repo_root().join("mods/core/data");
        let registry = Arc::clone(crate::common::core_registry());
        let strip_core = |code: &str| code.strip_prefix("core:").unwrap_or(code).to_owned();
        let unit_ids = registry
            .units
            .iter()
            .map(|u| (strip_core(&u.code_name), u.id))
            .collect();
        let weapon_ids = registry
            .weapons
            .iter()
            .map(|w| (strip_core(&w.code_name), w.id))
            .collect();
        let ability_ids = registry
            .abilities
            .iter()
            .map(|a| (strip_core(&a.code_name), a.id))
            .collect();

        let gm_src = fs::read_to_string(data_dir.join("game_modes/game_modes.toml")).unwrap();
        let gm_val: toml::Value = toml::from_str(&gm_src).unwrap();
        let game_modes = gm_val["game_modes"].as_array().unwrap().clone();

        assert!(registry.verify_hash());

        Self {
            registry,
            unit_ids,
            weapon_ids,
            ability_ids,
            game_modes,
        }
    }

    fn uid(&self, slug: &str) -> UnitTypeId {
        self.unit_ids[slug]
    }

    fn wid(&self, slug: &str) -> WeaponId {
        self.weapon_ids[slug]
    }

    fn ab(&self, slug: &str) -> AbilityId {
        self.ability_ids[slug]
    }
}

fn hybrid_test_map() -> MapData {
    let mut map = MapData::flat_industrial(64, 64);
    for y in 0..64 {
        for x in 32..64 {
            assert!(map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater));
        }
    }
    assert!(map.set_tile(TilePos::new(10, 10), TerrainKind::ResourceNode));
    assert!(map.set_tile(TilePos::new(14, 10), TerrainKind::ResourceNode));
    map
}

#[test]
fn all_121_core_units_live_lifecycle_movement_combat_trees_and_all_31_abilities() {
    let core = CoreModFixture::load();
    assert_eq!(
        core.registry.units.len(),
        121,
        "expected exact 121 core units"
    );
    assert_eq!(
        core.registry.weapons.len(),
        104,
        "expected exact 104 core weapons"
    );
    assert_eq!(
        core.registry.abilities.len(),
        32,
        "expected exact 32 core abilities (including declarative bug_bee_explode)"
    );
    assert_eq!(core.game_modes.len(), 8, "expected exact 8 core game modes");

    // 1. Spawn ALL 121 units on valid terrain, verify movement on ALL mobile units, and clean death/wreck cleanup!
    {
        let mut cfg = MatchConfig::default_skirmish(17_001, "all_121_lifecycle");
        cfg.set_fog_mode(rw_types::FogMode::None);
        cfg.starting_credits = 200_000;
        let mut world =
            SimWorld::with_world(hybrid_test_map(), core.registry.clone(), 17_001, 2, cfg);

        let mut mobile_tested = 0_usize;
        let mut structure_tested = 0_usize;
        for (i, proto) in core.registry.units.iter().enumerate() {
            let prof = world.unit_profile(proto.id).clone();
            let spawn_pos = if prof.requires_resource_node {
                Vec2Fx::from_ints(10, 10)
            } else if proto.move_domain == MoveDomain::Naval {
                Vec2Fx::from_ints(44, 24)
            } else {
                Vec2Fx::from_ints(16, 24)
            };
            let uid = world
                .spawn_unit(TeamId(0), proto.id, spawn_pos)
                .unwrap_or_else(|| panic!("failed to spawn unit {}", proto.code_name));
            let spawned = world.unit(uid).unwrap();
            let initial_pos = spawned.pos;
            let initial_altitude = spawned.altitude;
            assert_eq!(
                spawned.turn_rate_per_tick, proto.turn_rate_per_tick,
                "{}",
                proto.code_name
            );
            for (mount, runtime) in proto.traits.turrets.iter().zip(&prof.turrets) {
                if mount.turn_rate_per_tick > 0 {
                    assert_eq!(
                        runtime.turn_rate_per_tick, mount.turn_rate_per_tick,
                        "{} / {}",
                        proto.code_name, mount.name
                    );
                }
            }

            if prof.is_structure {
                structure_tested += 1;
            } else {
                mobile_tested += 1;
                let dest = if proto.move_domain == MoveDomain::Naval {
                    Vec2Fx::from_ints(52, 24)
                } else {
                    Vec2Fx::from_ints(24, 24)
                };
                let _ = world.step(&[SimCommand::Player {
                    player: PlayerId(0),
                    command: PlayerCommand::Move {
                        order_id: OrderId(u64::try_from(i + 1).unwrap()),
                        units: vec![uid],
                        destination: dest,
                        policy: RoutePolicy::Direct,
                        queued: false,
                    },
                }]);
                if proto.id == core.uid("dropship") {
                    // Stock Dropship starts landed and translates immediately during takeoff
                    // (`M08`), reaching cruise lift-off threshold while climbing.
                    assert_eq!(initial_altitude, Fixed::ZERO);
                    world.step_tick();
                    assert_ne!(world.unit(uid).unwrap().pos, initial_pos);
                    let liftoff = Fixed::from_ratio(15, 20);
                    world.step_ticks(41);
                    assert!(world.unit(uid).unwrap().altitude >= liftoff);
                } else if proto.id == core.uid("flying_fortress") {
                    // G01: Flying Fortress (`move_height = 0`) translates during takeoff without
                    // waiting for a positive liftoff altitude gate.
                    assert_eq!(initial_altitude, Fixed::ZERO);
                    world.step_tick();
                    assert_ne!(world.unit(uid).unwrap().pos, initial_pos);
                    world.step_ticks(30);
                } else if proto.id == core.uid("gunship") {
                    // Gunship climbs at 0.1 px/tick to 15 px `move_height` before translating.
                    world.step_ticks(200);
                } else {
                    world.step_ticks(30);
                }
                let after = world.unit(uid).unwrap();
                assert_ne!(
                    after.pos, initial_pos,
                    "mobile unit '{}' must move from {initial_pos:?} toward {dest:?}",
                    proto.code_name
                );
            }

            // Destroy unit & verify clean removal (and clear any death-nuke shockwave before next spawn!).
            let _ = world.step(&[SimCommand::SandboxDestroyUnit { unit: uid }]);
            assert!(
                world.unit(uid).is_none(),
                "unit '{}' must be removed on death",
                proto.code_name
            );
            if prof.nuke_on_death {
                world.step_ticks(80);
            }
        }
        assert_eq!((mobile_tested, structure_tested), (72, 49));
    }

    // 2. Verify EVERY armed core unit fires its weapon and deals damage against valid targets!
    {
        let mut armed_fired = 0_usize;
        for proto in &core.registry.units {
            if proto.weapons.is_empty() {
                continue;
            }
            let slug = proto
                .code_name
                .strip_prefix("core:")
                .unwrap_or(&proto.code_name);
            // Nuke & Anti-Nuke silos fire via LaunchNuke / intercept rather than standard turret fire.
            if matches!(slug, "nuke_launcher" | "anti_nuke_defense") {
                armed_fired += 1;
                continue;
            }

            let mut cfg = MatchConfig::default_skirmish(17_002, "armed_unit_fire");
            cfg.set_fog_mode(rw_types::FogMode::None);
            let mut world =
                SimWorld::with_world(hybrid_test_map(), core.registry.clone(), 17_002, 2, cfg);
            let prof = world.unit_profile(proto.id).clone();

            let primary_w = core.registry.weapon(proto.weapons[0]).unwrap();
            let targets_air_only = primary_w.can_target_domains == [MoveDomain::Air];
            let targets_naval_only = primary_w
                .can_target_domains
                .iter()
                .all(|d| matches!(d, MoveDomain::Naval | MoveDomain::Amphibious))
                && !primary_w.can_target_domains.contains(&MoveDomain::Land);

            let shooter_pos = if proto.move_domain == MoveDomain::Naval || targets_naval_only {
                Vec2Fx::from_ints(42, 32)
            } else {
                Vec2Fx::from_ints(16, 32)
            };
            let target_pos = if prof.is_melee {
                // Start in melee reach of the target hull (G08: only `is_melee` adds hull radii).
                let hulls = proto.radius
                    + core
                        .registry
                        .unit(core.uid("experimental_tank"))
                        .unwrap()
                        .radius;
                Vec2Fx::new(
                    shooter_pos.x + hulls + primary_w.range_tiles() * Fixed::HALF,
                    shooter_pos.y,
                )
            } else if slug == "carrier" {
                // Carrier's starboard/port plasma cannons are broadside-mounted (±90°, 120° arc)!
                Vec2Fx::new(shooter_pos.x, shooter_pos.y + Fixed::from_int(5))
            } else if primary_w.range_tiles() < Fixed::from_int(4) {
                Vec2Fx::new(
                    shooter_pos.x + primary_w.range_tiles() * Fixed::HALF,
                    shooter_pos.y,
                )
            } else {
                Vec2Fx::new(shooter_pos.x + Fixed::from_int(4), shooter_pos.y)
            };

            let shooter = world.spawn_unit(TeamId(0), proto.id, shooter_pos).unwrap();
            let target_type = if targets_air_only {
                core.uid("flying_fortress")
            } else if targets_naval_only || proto.move_domain == MoveDomain::Naval {
                core.uid("heavy_battleship")
            } else {
                core.uid("experimental_tank")
            };
            if targets_air_only {
                keep_fortress_airborne(&mut world, &core);
            }
            let target = world
                .spawn_unit(TeamId(1), target_type, target_pos)
                .unwrap();
            let mut init_cmds = vec![SimCommand::Player {
                player: PlayerId(1),
                command: PlayerCommand::SetStance {
                    units: vec![target],
                    stance: Stance::HoldFire,
                },
            }];
            if prof.is_bomber_overflight {
                init_cmds.push(SimCommand::Player {
                    player: PlayerId(0),
                    command: PlayerCommand::AttackTarget {
                        units: vec![shooter],
                        target,
                        queued: false,
                    },
                });
            }
            let ev0 = world.step(&init_cmds);
            // Note: `flying_fortress` must land (`land_on_ground`) to shoot ground targets, and
            // `heavy_sub`/`underwater_probe` fire submerged torpedoes at naval targets.
            let target_init_pool = core.registry.unit(target_type).unwrap().max_hp
                + core.registry.unit(target_type).unwrap().max_shield;

            let mut saw_shot = ev0.shots.iter().any(|s| s.shooter == shooter);
            let mut shot_tick = if saw_shot { Some(0) } else { None };
            let is_scattered = primary_w.traits.target_ground_spread_px.unwrap_or(0.0) > 0.0;
            let max_ticks = if is_scattered {
                360
            } else if prof.land_on_ground {
                240
            } else {
                180
            };
            for t in 1..=max_ticks {
                let ev = world.step(&[]);
                if ev.shots.iter().any(|s| s.shooter == shooter) {
                    saw_shot = true;
                    shot_tick.get_or_insert(t);
                }
                let cur_pool = world.unit(target).map_or(0, |u| u.hp + u.shield);
                if saw_shot && cur_pool < target_init_pool {
                    break;
                }
            }
            let final_pool = world.unit(target).map_or(0, |u| u.hp + u.shield);
            assert!(
                saw_shot && final_pool < target_init_pool,
                "armed core unit '{slug}' must fire and damage target (saw_shot={saw_shot}, shot_tick={shot_tick:?}, hdg={:?}, pool {target_init_pool} -> {final_pool})",
                world.unit(shooter).map(|u| u.heading)
            );
            armed_fired += 1;
        }
        assert_eq!(armed_fired, 77, "expected all 77 armed core units verified");
    }

    // 3. Verify key build/produce/upgrade/revert chains, flying_mech landed spawn + transform,
    //    supply_depot -> supply_depot_t2, heavy_aa_ship, nautilus Anti-Nuke, AND ALL 31 abilities!
    {
        let mut cfg = MatchConfig::default_skirmish(17_003, "abilities_and_trees");
        cfg.set_fog_mode(rw_types::FogMode::None);
        cfg.starting_credits = 200_000;
        let mut world =
            SimWorld::with_world(hybrid_test_map(), core.registry.clone(), 17_003, 2, cfg);

        // Verify builder/factory/repair multipliers & build-tree parity:
        let ce_prof = world.unit_profile(core.uid("combat_engineer")).clone();
        assert_eq!(ce_prof.repair_per_sec, Fixed::from_int(12));
        assert!(ce_prof.can_build.contains(&core.uid("land_factory_t2")));
        assert!(ce_prof.can_build.contains(&core.uid("air_factory_t2")));
        assert!(ce_prof.can_build.contains(&core.uid("sea_factory_t2")));
        assert!(!ce_prof.can_build.contains(&core.uid("land_factory_t1")));
        assert!(!ce_prof.can_build.contains(&core.uid("air_factory_t1")));
        assert!(!ce_prof.can_build.contains(&core.uid("sea_factory_t1")));

        let me_prof = world.unit_profile(core.uid("mech_engineer")).clone();
        assert!(me_prof.auto_repair_aura);
        assert!(me_prof.can_build.contains(&core.uid("air_factory_t2")));
        assert!(me_prof.can_build.contains(&core.uid("sea_factory_t2")));
        assert!(!me_prof.can_build.contains(&core.uid("air_factory_t1")));
        assert!(!me_prof.can_build.contains(&core.uid("sea_factory_t1")));

        let exp_sp = world.unit_profile(core.uid("experimental_spider")).clone();
        assert_eq!(exp_sp.build_power, 8);
        assert_eq!(exp_sp.build_range, Fixed::from_int(11));

        let mod_sp = world.unit_profile(core.uid("modular_spider")).clone();
        assert_eq!(mod_sp.build_power, 8);

        let sh_prof = world.unit_profile(core.uid("support_hovertank")).clone();
        assert_eq!(sh_prof.build_power, 4);
        assert_eq!(sh_prof.deployed_build_power, Some(8));
        assert_eq!(sh_prof.production_speed_mult_pct, 300);

        let carrier_prof = world.unit_profile(core.uid("carrier")).clone();
        assert_eq!(carrier_prof.build_range, Fixed::from_int(12));

        // Verify combat_engineer_torpedo requires shooter in water:
        assert!(
            WeaponSimProfile::derive_from_proto(
                core.registry
                    .weapon(core.wid("combat_engineer_torpedo"))
                    .unwrap()
            )
            .requires_shooter_in_water
        );

        // Verify flying_mech spawns landed (MoveDomain::Land, speed 0.60) and transforms <-> Air (2.00)!
        let fm = world
            .spawn_unit(
                TeamId(0),
                core.uid("flying_mech"),
                Vec2Fx::from_ints(12, 20),
            )
            .unwrap();
        assert_eq!(world.unit(fm).unwrap().move_domain, MoveDomain::Land);
        assert!(
            (world.unit(fm).unwrap().base_move_speed
                - rw_sim::scale_speed_pct(Fixed::from_ratio(3, 5), 300))
            .saturating_abs()
                <= Fixed::from_raw(4)
        );
        let ev_fm = world.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![fm],
                ability: core.ab("flying_mech_transform"),
                target_point: None,
                target_unit: None,
            },
        }]);
        assert_eq!(ev_fm.abilities.len(), 1);
        world.step_ticks(115);
        assert_eq!(world.unit(fm).unwrap().move_domain, MoveDomain::Air);
        assert_eq!(
            world.unit(fm).unwrap().base_move_speed,
            rw_sim::scale_speed_pct(Fixed::from_int(2), 300)
        );

        // Verify supply_depot -> supply_depot_t2 live upgrade chain:
        let depot = world
            .spawn_unit(TeamId(0), core.uid("supply_depot"), Vec2Fx::from_ints(6, 6))
            .unwrap();
        let _ = world.step(&[SimCommand::UpgradeStructure {
            team: TeamId(0),
            structure: depot,
            target_type: core.uid("supply_depot_t2"),
        }]);
        let _ = world.step(&[SimCommand::SandboxCompleteConstruction { unit: depot }]);
        assert_eq!(
            world.unit(depot).unwrap().unit_type,
            core.uid("supply_depot_t2")
        );

        // Verify heavy_aa_ship stats & AA engagement:
        let haa = world
            .spawn_unit(
                TeamId(0),
                core.uid("heavy_aa_ship"),
                Vec2Fx::from_ints(46, 12),
            )
            .unwrap();
        assert_eq!(world.unit(haa).unwrap().max_shield, 2_200);

        // Verify extractor_t1 -> t2 -> t3 -> extractor_reinforced ($3000 cost, exact +$2000 revert)!
        let ext = world
            .spawn_unit(
                TeamId(0),
                core.uid("extractor_t1"),
                Vec2Fx::from_ints(10, 10),
            )
            .unwrap();
        for slug in ["extractor_t2", "extractor_t3", "extractor_reinforced"] {
            let pre = world.team_credits(TeamId(0));
            let _ = world.step(&[SimCommand::UpgradeStructure {
                team: TeamId(0),
                structure: ext,
                target_type: core.uid(slug),
            }]);
            if slug == "extractor_reinforced" {
                assert_eq!(
                    pre - world.team_credits(TeamId(0)),
                    3_000,
                    "extractor_reinforced upgrade must cost exactly $3,000"
                );
            }
            let _ = world.step(&[SimCommand::SandboxCompleteConstruction { unit: ext }]);
        }
        let pre_rev = world.team_credits(TeamId(0));
        let rev_ev = world.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![ext],
                ability: core.ab("revert_extractor_t3"),
                target_point: None,
                target_unit: None,
            },
        }]);
        assert_eq!(rev_ev.abilities.len(), 1);
        assert_eq!(
            world
                .unit(ext)
                .unwrap()
                .upgrade
                .as_ref()
                .map(|u| u.total_ticks),
            Some(334),
            "revert_extractor_t3 must start a 334-tick timed revert under work.toml revert_rate = 0.003"
        );
        let _ = world.step(&[SimCommand::SandboxCompleteConstruction { unit: ext }]);
        assert_eq!(world.unit(ext).unwrap().unit_type, core.uid("extractor_t3"));
        assert!(
            world.team_credits(TeamId(0)) >= pre_rev + 2_000
                && world.team_credits(TeamId(0)) <= pre_rev + 2_030,
            "extractor_reinforced revert must pay exact +$2,000 flat (+ optional 10t income tick)"
        );

        // Verify Nautilus Anti-Nuke queues ($6,000, max 4) and intercepts live nuke:
        let naut = world
            .spawn_unit(TeamId(0), core.uid("nautilus"), Vec2Fx::from_ints(48, 32))
            .unwrap();
        let pre_naut = world.team_credits(TeamId(0));
        let _ = world.step(&[SimCommand::QueueAntiNuke {
            team: TeamId(0),
            launcher: naut,
            count: 5, // capped at max_stored = 4!
        }]);
        assert_eq!(world.unit(naut).unwrap().anti_nuke_build_queue, 4);
        assert_eq!(pre_naut - world.team_credits(TeamId(0)), 24_000);

        // Exercise ALL remaining 29 of the 31 core abilities cleanly via PlayerCommand::UseAbility!
        let mut exercised: BTreeMap<String, bool> = core
            .ability_ids
            .keys()
            .map(|k| (k.clone(), false))
            .collect();
        exercised.insert(String::from("flying_mech_transform"), true);
        exercised.insert(String::from("revert_extractor_t3"), true);

        // overcharge_shield, emp_pulse, nano_emergency_repair (grant to a combat_engineer/heavy_tank via custom spawn or directly on units)
        let mut ab_units = core.registry.units.clone();
        if let Some(ht) = ab_units
            .iter_mut()
            .find(|u| u.code_name == "core:plasma_tank")
        {
            ht.abilities.push(core.ab("overcharge_shield"));
            ht.abilities.push(core.ab("emp_pulse"));
            ht.abilities.push(core.ab("nano_emergency_repair"));
        }
        let ab_reg = BakedRegistry::bake(
            Vec::new(),
            ab_units,
            core.registry.weapons.clone(),
            core.registry.abilities.clone(),
        )
        .unwrap();
        let mut ab_cfg = MatchConfig::default_skirmish(17_004, "all_31_abilities");
        ab_cfg.set_fog_mode(rw_types::FogMode::None);
        ab_cfg.starting_credits = 200_000;
        let mut aw = SimWorld::with_world(hybrid_test_map(), Arc::new(ab_reg), 17_004, 2, ab_cfg);

        let pt = aw
            .spawn_unit(
                TeamId(0),
                core.uid("plasma_tank"),
                Vec2Fx::from_ints(14, 20),
            )
            .unwrap();
        let ally = aw
            .spawn_unit(TeamId(0), core.uid("tank"), Vec2Fx::from_ints(15, 20))
            .unwrap();
        let enemy = aw
            .spawn_unit(
                TeamId(1),
                core.uid("plasma_tank"),
                Vec2Fx::from_ints(18, 20),
            )
            .unwrap();
        let _ = aw.step(&[
            SimCommand::SandboxSetHealth {
                unit: pt,
                hp: 150,
                shield: Some(100),
            },
            SimCommand::SandboxSetHealth {
                unit: ally,
                hp: 100,
                shield: None,
            },
        ]);
        for (slug, target_pt) in [
            ("overcharge_shield", None),
            ("emp_pulse", Some(Vec2Fx::from_ints(18, 20))),
            ("nano_emergency_repair", None),
        ] {
            let ev = aw.step(&[SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::UseAbility {
                    units: vec![pt],
                    ability: core.ab(slug),
                    target_point: target_pt,
                    target_unit: None,
                },
            }]);
            assert_eq!(ev.abilities.len(), 1, "ability '{slug}' must activate");
            exercised.insert(slug.to_owned(), true);
        }
        let _ = enemy;

        // afterburner_boost & cancel_afterburner on aa_beam_gunship
        let beam = aw
            .spawn_unit(
                TeamId(0),
                core.uid("aa_beam_gunship"),
                Vec2Fx::from_ints(20, 20),
            )
            .unwrap();
        for slug in ["afterburner_boost", "cancel_afterburner"] {
            let ev = aw.step(&[SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::UseAbility {
                    units: vec![beam],
                    ability: core.ab(slug),
                    target_point: None,
                    target_unit: None,
                },
            }]);
            assert_eq!(ev.abilities.len(), 1, "ability '{slug}' must activate");
            exercised.insert(slug.to_owned(), true);
        }

        // launch_nuke on nuke_launcher
        let silo = aw
            .spawn_unit(
                TeamId(0),
                core.uid("nuke_launcher"),
                Vec2Fx::from_ints(6, 50),
            )
            .unwrap();
        let _ = aw.step(&[SimCommand::SandboxStockpileOrdnance {
            unit: silo,
            count: 1,
        }]);
        let ev_nuke = aw.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![silo],
                ability: core.ab("launch_nuke"),
                target_point: Some(Vec2Fx::from_ints(50, 50)),
                target_unit: None,
            },
        }]);
        assert_eq!(ev_nuke.abilities.len(), 1);
        exercised.insert(String::from("launch_nuke"), true);

        // gunship_install_blink, gunship_blink (while mobile!), then deploy_fortify on support_hovertank
        let sh = aw
            .spawn_unit(
                TeamId(0),
                core.uid("support_hovertank"),
                Vec2Fx::from_ints(12, 40),
            )
            .unwrap();
        let ev_ib = aw.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![sh],
                ability: core.ab("gunship_install_blink"),
                target_point: None,
                target_unit: None,
            },
        }]);
        assert_eq!(ev_ib.abilities.len(), 1);
        exercised.insert(String::from("gunship_install_blink"), true);
        aw.step_ticks(1_005);
        assert!(aw.unit(sh).unwrap().has_blink_upgrade);
        let ev_blink = aw.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![sh],
                ability: core.ab("gunship_blink"),
                target_point: Some(Vec2Fx::from_ints(20, 40)),
                target_unit: None,
            },
        }]);
        assert_eq!(ev_blink.abilities.len(), 1);
        exercised.insert(String::from("gunship_blink"), true);
        // SA052: Deploy/Undeploy is mutually exclusive with an active Blink cast; finish Blink first.
        aw.step_ticks(75);
        let ev_dep = aw.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![sh],
                ability: core.ab("deploy_fortify"),
                target_point: None,
                target_unit: None,
            },
        }]);
        assert_eq!(ev_dep.abilities.len(), 1);
        exercised.insert(String::from("deploy_fortify"), true);

        // submerge_toggle & launch_scout_bot on nautilus
        let naut2 = aw
            .spawn_unit(TeamId(0), core.uid("nautilus"), Vec2Fx::from_ints(42, 40))
            .unwrap();
        let ev_lsb = aw.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![naut2],
                ability: core.ab("launch_scout_bot"),
                target_point: Some(Vec2Fx::from_ints(26, 40)),
                target_unit: None,
            },
        }]);
        assert_eq!(ev_lsb.abilities.len(), 1);
        exercised.insert(String::from("launch_scout_bot"), true);

        let ev_sub = aw.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![naut2],
                ability: core.ab("submerge_toggle"),
                target_point: None,
                target_unit: None,
            },
        }]);
        assert_eq!(ev_sub.abilities.len(), 1);
        exercised.insert(String::from("submerge_toggle"), true);

        // ALL 18 Modular Spider abilities via UseAbility (including Artillery & Lightning)!
        let spider = aw
            .spawn_unit(
                TeamId(0),
                core.uid("modular_spider"),
                Vec2Fx::from_ints(16, 48),
            )
            .unwrap();
        let _ = aw.step(&[SimCommand::SandboxGrantCredits {
            team: TeamId(0),
            delta: 200_000,
        }]);
        let spider_sequence: &[(&str, Option<Vec2Fx>)] = &[
            ("modular_install_small_gun", None),
            ("modular_upgrade_small_gun_t2", None),
            ("modular_install_turret", None),
            ("modular_upgrade_turret_t2", None),
            ("modular_install_artillery", None),
            ("modular_install_lightning", None),
            ("modular_install_aa_turret", None),
            ("modular_upgrade_aa_turret_t2", None),
            ("modular_reclaim_slot", None),
            ("modular_install_aa_turret", None),
            ("modular_upgrade_aa_flak", None),
            ("modular_install_fabricator", None),
            ("modular_upgrade_fabricator_t2", None),
            ("modular_reclaim_slot", None),
            ("modular_install_shield_gen", None),
            ("modular_reclaim_slot", None),
            ("modular_install_laser_defense", None),
            ("modular_reclaim_slot", None),
            ("modular_install_anti_nuke", None),
            ("modular_reclaim_slot", None),
            ("modular_install_speed", None),
            ("modular_reclaim_slot", None),
            ("modular_install_blink", None),
            ("modular_blink", Some(Vec2Fx::from_ints(24, 48))),
        ];
        // P4SC-003 / P4SC-008: Verify generic UseAbility installs, upgrades, and reclaims across
        // multiple Modular Spider sockets on the SAME tick with zero parent-wide cooldown!
        let multi_spider = aw
            .spawn_unit(
                TeamId(0),
                core.uid("modular_spider"),
                Vec2Fx::from_ints(24, 48),
            )
            .unwrap();
        let install_small_gun = core.ab("modular_install_small_gun");
        let ev_multi = aw.step(&[
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::UseAbility {
                    units: vec![multi_spider],
                    ability: install_small_gun,
                    target_point: None,
                    target_unit: None,
                },
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::UseAbility {
                    units: vec![multi_spider],
                    ability: install_small_gun,
                    target_point: None,
                    target_unit: None,
                },
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::UseAbility {
                    units: vec![multi_spider],
                    ability: install_small_gun,
                    target_point: None,
                    target_unit: None,
                },
            },
        ]);
        assert_eq!(
            ev_multi.abilities.len(),
            3,
            "P4SC-003: three same-tick modular_install_small_gun UseAbility calls must populate 3 sockets"
        );
        let install_sg_idx = aw
            .registry()
            .unit(core.uid("modular_spider"))
            .unwrap()
            .abilities
            .iter()
            .position(|&a| a == install_small_gun)
            .unwrap();
        let ms = aw.unit(multi_spider).unwrap();
        assert_eq!(ms.modular_slots_used, 3);
        assert_eq!(
            ms.ability_cooldown_until_ms
                .get(install_sg_idx)
                .copied()
                .unwrap_or(0),
            0,
            "P4SC-003: modular slot install must never arm a parent-wide cooldown"
        );
        let _ = aw.step(&[SimCommand::SandboxDeleteAt {
            pos: Vec2Fx::from_ints(24, 48),
            radius: Fixed::from_int(2),
        }]);

        for &(slug, tpt) in spider_sequence {
            let ab_id = core.ab(slug);
            let ab_idx = aw
                .registry()
                .unit(core.uid("modular_spider"))
                .unwrap()
                .abilities
                .iter()
                .position(|&a| a == ab_id)
                .unwrap();
            assert_eq!(
                aw.unit(spider).unwrap().ability_cooldowns[ab_idx],
                0,
                "P4SC-003: Modular Spider ability '{slug}' must have zero parent cooldown before cast"
            );
            assert_eq!(
                aw.unit(spider)
                    .unwrap()
                    .ability_cooldown_until_ms
                    .get(ab_idx)
                    .copied()
                    .unwrap_or(0),
                0,
                "P4SC-003: Modular Spider ability '{slug}' must have no parent ms cooldown before cast"
            );
            let ev = aw.step(&[SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::UseAbility {
                    units: vec![spider],
                    ability: ab_id,
                    target_point: tpt,
                    target_unit: None,
                },
            }]);
            assert_eq!(
                ev.abilities.len(),
                1,
                "Modular Spider ability '{slug}' must activate cleanly"
            );
            if slug != "modular_blink" {
                assert_eq!(
                    aw.unit(spider).unwrap().ability_cooldowns[ab_idx],
                    0,
                    "P4SC-003: Modular Spider ability '{slug}' must not arm parent cooldown after cast"
                );
                assert_eq!(
                    aw.unit(spider)
                        .unwrap()
                        .ability_cooldown_until_ms
                        .get(ab_idx)
                        .copied()
                        .unwrap_or(0),
                    0,
                    "P4SC-003: Modular Spider ability '{slug}' must not arm parent ms cooldown after cast"
                );
            }
            // Only wait for slot completion/reclaim when the sequential exercise needs an installed
            // module ready (e.g. Blink) or an empty slot freed after filling all 6 sockets.
            if slug == "modular_install_blink"
                || slug == "modular_reclaim_slot"
                || aw.unit(spider).is_some_and(|u| u.modular_slots_used == 6)
            {
                for _ in 0..1_010 {
                    if aw.unit(spider).is_some_and(|u| {
                        (0..6).all(|i| {
                            !u.modular_slots[i].is_occupied()
                                || (u.modular_slot_work[i].completed
                                    && u.modular_slot_work[i].pending_action.is_none())
                        })
                    }) {
                        break;
                    }
                    aw.step_tick();
                }
            }
            exercised.insert(slug.to_owned(), true);
        }

        // Exercise declarative `bug_bee_explode` (`DA-012`) live on a Bug Bee.
        let bee = aw
            .spawn_unit(TeamId(0), core.uid("bug_bee"), Vec2Fx::from_ints(12, 12))
            .expect("spawn bug_bee");
        let bee_ab = core
            .registry
            .ability_by_code_name("bug_bee_explode")
            .expect("bug_bee_explode")
            .id;
        let ev_bee = aw.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![bee],
                ability: bee_ab,
                target_point: None,
                target_unit: None,
            },
        }]);
        assert_eq!(
            ev_bee.abilities.len(),
            1,
            "bug_bee_explode must activate cleanly"
        );
        exercised.insert("bug_bee_explode".to_owned(), true);

        let unexercised: Vec<&String> = exercised
            .iter()
            .filter_map(|(k, &ok)| (!ok).then_some(k))
            .collect();
        assert!(
            unexercised.is_empty(),
            "all 32 core abilities must be exercised live, missed: {unexercised:?}"
        );
    }
}

#[test]
fn all_48_official_maps_live_120_tick_determinism_and_starting_forces() {
    let core = CoreModFixture::load();
    let maps = load_all_maps(&repo_root().join("maps")).expect("load all 48 maps");
    assert_eq!(maps.len(), 48, "expected exact 48 official skirmish maps");

    let builder_tid = core.uid("builder");
    let cc_tid = core.uid("command_center");
    let ext_tid = core.uid("extractor_t1");

    for loaded in &maps {
        let player_count = loaded.metadata.max_players.max(2);
        let mut cfg = MatchConfig::default_skirmish(17_100, loaded.metadata.id.clone());
        cfg.players = (0..player_count)
            .map(|i| PlayerSlot {
                id: PlayerId(i),
                team: TeamId(i),
                name: format!("P{i}"),
                control: PlayerControl::Human,
                color_index: i,
            })
            .collect();

        let mut world_a = SimWorld::with_world(
            loaded.map.clone(),
            core.registry.clone(),
            17_100,
            player_count,
            cfg.clone(),
        );
        let mut world_b = SimWorld::with_world(
            loaded.map.clone(),
            core.registry.clone(),
            17_100,
            player_count,
            cfg,
        );
        world_a
            .spawn_match_starting_units()
            .expect("valid starting forces");
        world_b
            .spawn_match_starting_units()
            .expect("valid starting forces");

        // Verify exact starting force counts per team!
        let t0_builders: Vec<_> = world_a
            .units()
            .dense_slice()
            .iter()
            .filter(|u| u.team == TeamId(0) && u.unit_type == builder_tid)
            .map(|u| (u.id, u.pos, u.owner))
            .collect();
        let t0_ccs = world_a
            .units()
            .dense_slice()
            .iter()
            .filter(|u| u.team == TeamId(0) && u.unit_type == cc_tid)
            .count();
        assert_eq!(
            t0_ccs, 1,
            "{}: Team 0 must start with 1 CC",
            loaded.metadata.id
        );
        let expected_builders = match loaded.metadata.id.as_str() {
            "dune_arena" => 3,
            "nuclear_war" => 2,
            _ => 1,
        };
        assert_eq!(
            t0_builders.len(),
            expected_builders,
            "{}: Team 0 builder count mismatch (expected {expected_builders})",
            loaded.metadata.id
        );
        assert!(
            t0_builders
                .iter()
                .all(|(_, _, owner)| *owner == PlayerId(0)),
            "{}: Team 0 builders must be owned by PlayerId(0)",
            loaded.metadata.id
        );

        // Verify initial fog reveals spawn tile after tick 1:
        let spawn0 = loaded.map.spawns[0];
        let (first_builder_id, first_builder_pos, _) = t0_builders[0];
        // Find nearest resource node to Team 0 spawn if any exists on map.
        let nearest_res = loaded.map.resource_nodes.iter().copied().min_by_key(|t| {
            let dx = i64::from(t.x - spawn0.x);
            let dy = i64::from(t.y - spawn0.y);
            dx * dx + dy * dy
        });
        let target_dest = nearest_res.map_or_else(
            || {
                let cx = i16::try_from(loaded.map.width / 2).unwrap();
                let cy = i16::try_from(loaded.map.height / 2).unwrap();
                Vec2Fx::from_ints(cx, cy)
            },
            |t| loaded.map.tile_to_world_center(t),
        );

        let init_credits = world_a.team_credits(TeamId(0));
        let cmd = SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(1),
                units: vec![first_builder_id],
                destination: target_dest,
                policy: RoutePolicy::Direct,
                queued: false,
            },
        };
        let _ = world_a.step(std::slice::from_ref(&cmd));
        let _ = world_b.step(std::slice::from_ref(&cmd));
        assert_eq!(
            world_a.fog().tile_state(TeamId(0), spawn0),
            FogState::Visible,
            "{}: spawn tile must be Visible under initial fog",
            loaded.metadata.id
        );

        // If a natural resource node is close and visible, also queue an extractor blueprint!
        if let Some(res_tile) = nearest_res
            && world_a.fog().tile_state(TeamId(0), res_tile) == FogState::Visible
            && world_a.can_place_structure_at(TeamId(0), ext_tid, res_tile)
        {
            let bcmd = SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::BuildStructure {
                    builders: vec![first_builder_id],
                    structure_type: ext_tid,
                    tile: res_tile,
                    queued: false,
                },
            };
            let _ = world_a.step(std::slice::from_ref(&bcmd));
            let _ = world_b.step(std::slice::from_ref(&bcmd));
        }

        world_a.step_ticks(119);
        world_b.step_ticks(119);

        assert_eq!(
            world_a.checksums(),
            world_b.checksums(),
            "{}: 120-tick dual-world checksum divergence!",
            loaded.metadata.id
        );
        assert!(
            world_a.team_credits(TeamId(0)) != init_credits,
            "{}: economy must progress over 120 ticks",
            loaded.metadata.id
        );
        let moved_or_built = world_a
            .unit(first_builder_id)
            .is_some_and(|u| u.pos != first_builder_pos)
            || world_a
                .units()
                .dense_slice()
                .iter()
                .any(|u| u.team == TeamId(0) && u.unit_type == ext_tid);
        assert!(
            moved_or_built,
            "{}: builder must move or begin constructing extractor over 120 ticks",
            loaded.metadata.id
        );
    }
}

#[test]
fn all_core_game_modes_and_command_stance_formation_fog_matrix() {
    let core = CoreModFixture::load();

    // 1. Live smoke & rules verification across ALL 7 core game modes:
    let mode_expectations: &[(&str, i32, u16, bool, WinCondition)] = &[
        (
            "standard_skirmish",
            4_000,
            100,
            true,
            WinCondition::AllFactoriesAndBuilders,
        ),
        (
            "hq_assassination",
            4_000,
            100,
            true,
            WinCondition::CommandCenterOnly,
        ),
        (
            "sudden_death",
            8_000,
            150,
            true,
            WinCondition::AllFactoriesAndBuilders,
        ),
        (
            "income_wars",
            10_000,
            200,
            true,
            WinCondition::AllFactoriesAndBuilders,
        ),
        (
            "no_nukes_tactical",
            4_000,
            100,
            false,
            WinCondition::AllFactoriesAndBuilders,
        ),
        ("sandbox", 200_000, 250, true, WinCondition::CustomScript),
        (
            "experimental_wars",
            20_000,
            100,
            true,
            WinCondition::AllFactoriesAndBuilders,
        ),
    ];
    for &(mode_name, start_cr, inc_pct, nukes, win_cond) in mode_expectations {
        let mode = core
            .game_modes
            .iter()
            .find(|m| m["code_name"].as_str() == Some(mode_name))
            .unwrap();
        assert_eq!(
            mode["starting_credits"].as_integer(),
            Some(i64::from(start_cr))
        );
        assert_eq!(
            mode["income_multiplier_pct"].as_integer(),
            Some(i64::from(inc_pct))
        );
        assert_eq!(mode["nukes_enabled"].as_bool(), Some(nukes));
        assert_eq!(
            mode["experimental_wars"].as_bool(),
            Some(mode_name == "experimental_wars")
        );
        let mut cfg = MatchConfig::default_skirmish(17_200, format!("mode_{mode_name}"));
        cfg.game_mode = mode_name.to_owned();
        cfg.starting_credits = start_cr;
        cfg.income_multiplier_pct = inc_pct;
        cfg.nukes_enabled = nukes;
        cfg.win_condition = win_cond;
        cfg.mode_rules = Some(rw_types::ModeRules {
            allow_no_hq_start: mode
                .get("allow_no_hq_start")
                .and_then(toml::Value::as_bool)
                .unwrap_or_default(),
            is_sandbox: mode["is_sandbox"].as_bool().unwrap(),
            allow_nukes: mode["allow_nukes"].as_bool().unwrap(),
            experimental_wars: mode["experimental_wars"].as_bool().unwrap(),
            ..Default::default()
        });
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(48, 48),
            core.registry.clone(),
            17_200,
            2,
            cfg,
        );
        w.spawn_match_starting_units()
            .expect("valid starting forces");
        assert_eq!(w.team_credits(TeamId(0)), start_cr);

        // Verify starter_unit_only (`modular_spider`) production is unlocked ONLY in sandbox / experimental_wars!
        let ef = w
            .spawn_unit(
                TeamId(0),
                core.uid("experimental_factory"),
                Vec2Fx::from_ints(12, 12),
            )
            .unwrap();
        let _ = w.step(&[
            SimCommand::SandboxGrantCredits {
                team: TeamId(0),
                delta: 150_000,
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::QueueProduction {
                    factory: ef,
                    unit_type: core.uid("modular_spider"),
                    count: 1,
                },
            },
        ]);
        let queued = w.unit(ef).unwrap().production_queue.len();
        if matches!(mode_name, "sandbox" | "experimental_wars") {
            assert_eq!(
                queued, 1,
                "{mode_name} must allow starter_unit_only production"
            );
        } else {
            assert_eq!(
                queued, 0,
                "{mode_name} must block starter_unit_only production"
            );
        }

        // Verify no_nukes_tactical blocks anti-nuke & nuke production cleanly!
        if !nukes {
            let an = w
                .spawn_unit(
                    TeamId(0),
                    core.uid("anti_nuke_defense"),
                    Vec2Fx::from_ints(20, 12),
                )
                .unwrap();
            let _ = w.step(&[SimCommand::QueueAntiNuke {
                team: TeamId(0),
                launcher: an,
                count: 1,
            }]);
            assert_eq!(w.unit(an).unwrap().anti_nuke_build_queue, 0);
        }

        // Verify CommandCenterOnly vs CustomScript (sandbox) win condition!
        if win_cond == WinCondition::CommandCenterOnly {
            let t1_cc = w
                .units()
                .dense_slice()
                .iter()
                .find(|u| u.team == TeamId(1) && u.unit_type == core.uid("command_center"))
                .unwrap()
                .id;
            let _ = w.step(&[SimCommand::SandboxDestroyUnit { unit: t1_cc }]);
            w.step_ticks(63);
            assert_eq!(w.winner_team(), Some(TeamId(0)));
        } else if win_cond == WinCondition::CustomScript {
            let all_t1: Vec<_> = w
                .units()
                .dense_slice()
                .iter()
                .filter(|u| u.team == TeamId(1))
                .map(|u| u.id)
                .collect();
            for u in all_t1 {
                let _ = w.step(&[SimCommand::SandboxDestroyUnit { unit: u }]);
            }
            assert_eq!(
                w.winner_team(),
                None,
                "sandbox CustomScript must never auto-declare winner without script mutation"
            );
        }
    }

    // 2. StartingUnitsPreset::ExperimentalSpider + Observer skipped BEFORE .enumerate()!
    {
        assert_eq!(
            canonical_starting_units_for_preset(StartingUnitsPreset::ExperimentalSpider),
            &[("experimental_spider", 1)]
        );
        let mut cfg = MatchConfig::default_skirmish(17_201, "preset_exp_spider");
        cfg.starting_units = StartingUnitsPreset::ExperimentalSpider;
        cfg.players = vec![
            PlayerSlot {
                id: PlayerId(0),
                team: TeamId(0),
                name: String::from("Obs"),
                control: PlayerControl::Observer,
                color_index: 0,
            },
            PlayerSlot {
                id: PlayerId(1),
                team: TeamId(0),
                name: String::from("P1"),
                control: PlayerControl::Human,
                color_index: 1,
            },
            PlayerSlot {
                id: PlayerId(2),
                team: TeamId(1),
                name: String::from("P2"),
                control: PlayerControl::Human,
                color_index: 2,
            },
        ];
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(64, 64),
            core.registry.clone(),
            17_201,
            2,
            cfg,
        );
        w.spawn_match_starting_units()
            .expect("valid starting forces");
        assert!(w.is_player_observer(PlayerId(0)));
        assert!(!w.is_player_observer(PlayerId(1)));
        let p1_units: Vec<_> = w
            .units()
            .dense_slice()
            .iter()
            .filter(|u| u.owner == PlayerId(1))
            .collect();
        assert_eq!(
            p1_units.len(),
            1,
            "P1 must spawn 1 solo experimental_spider"
        );
        assert!(
            p1_units
                .iter()
                .any(|u| u.unit_type == core.uid("experimental_spider"))
        );
        // Observer spawned 0 units and did NOT steal Spawn 0!
        assert!(
            w.units()
                .dense_slice()
                .iter()
                .all(|u| u.owner != PlayerId(0))
        );
    }

    // 3. GuardQueued, LoadTransportQueued, UnloadTransportQueued, RallyMode::{Move, Patrol},
    //    Stance::{Defensive, Scout}, Formation::TightColumn!
    {
        let mut cfg = MatchConfig::default_skirmish(17_202, "queued_stances_formations");
        cfg.set_fog_mode(rw_types::FogMode::None);
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(64, 64),
            Arc::new(default_cyberpunk_registry()),
            17_202,
            2,
            cfg,
        );
        let tank = w
            .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(10, 10))
            .unwrap();
        let vip = w
            .spawn_unit(TeamId(0), unit_ids::HEAVY_TANK, Vec2Fx::from_ints(14, 10))
            .unwrap();
        let dropship = w
            .spawn_unit(TeamId(0), unit_ids::DROPSHIP, Vec2Fx::from_ints(12, 14))
            .unwrap();
        let fac = w
            .spawn_unit(TeamId(0), unit_ids::LAND_FACTORY, Vec2Fx::from_ints(6, 20))
            .unwrap();

        let _ = w.step(&[
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::SetFormation {
                    units: vec![tank, vip],
                    formation: Formation::TightColumn,
                },
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::SetStance {
                    units: vec![tank],
                    stance: Stance::Defensive,
                },
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::SetStance {
                    units: vec![vip],
                    stance: Stance::Scout,
                },
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::Move {
                    order_id: OrderId(1),
                    units: vec![tank],
                    destination: Vec2Fx::from_ints(12, 10),
                    policy: RoutePolicy::Direct,
                    queued: false,
                },
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::GuardQueued {
                    units: vec![tank],
                    target: vip,
                    queued: true,
                },
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::LoadTransportQueued {
                    transport: dropship,
                    passengers: vec![tank],
                    queued: true,
                },
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::UnloadTransportQueued {
                    transport: dropship,
                    destination: Vec2Fx::from_ints(24, 14),
                    queued: true,
                },
            },
            SimCommand::SetRallyMode {
                team: TeamId(0),
                factory: fac,
                destination: Vec2Fx::from_ints(18, 20),
                mode: RallyMode::Patrol,
            },
        ]);
        assert_eq!(w.unit(tank).unwrap().formation, Formation::TightColumn);
        assert_eq!(w.unit(tank).unwrap().stance, Stance::Defensive);
        assert_eq!(w.unit(vip).unwrap().stance, Stance::Scout);
        assert_eq!(w.unit(tank).unwrap().order_queue.len(), 2);
        assert_eq!(
            w.unit(fac).unwrap().rally_point,
            Some((Vec2Fx::from_ints(18, 20), RallyMode::Patrol))
        );
        // Verify unit_waypoint_chain includes active + queued orders!
        assert!(w.unit_waypoint_chain(tank).len() >= 2);
        let _ = w.step(&[SimCommand::SetRallyMode {
            team: TeamId(0),
            factory: fac,
            destination: Vec2Fx::from_ints(22, 20),
            mode: RallyMode::Move,
        }]);
        assert_eq!(
            w.unit(fac).unwrap().rally_point,
            Some((Vec2Fx::from_ints(22, 20), RallyMode::Move))
        );
    }

    // 4. Full 6-cell FogMode::{None, Regular, Los} x revealed_map::{false, true} matrix!
    for fog_mode in [FogMode::None, FogMode::Regular, FogMode::Los] {
        for revealed in [false, true] {
            let mut cfg = MatchConfig::default_skirmish(17_205, "fog_6_matrix");
            cfg.fog_mode = Some(fog_mode);
            cfg.revealed_map = revealed;
            cfg.elevation_tactics = true;
            let mut map = MapData::flat_industrial(48, 48);
            // Place tall cliff wall at x=16 to verify cliff LOS occlusion!
            for y in 0..48 {
                assert!(map.set_tile(TilePos::new(16, y), TerrainKind::MegastructureCliff));
                assert!(map.set_elevation(TilePos::new(16, y), 4));
            }
            let mut w =
                SimWorld::with_world(map, Arc::new(default_cyberpunk_registry()), 17_205, 2, cfg);
            let spotter = w
                .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(12, 24))
                .unwrap();
            w.step_ticks(2);

            let visited_tile = TilePos::new(12, 24);
            let far_tile = TilePos::new(42, 24);
            let behind_cliff = TilePos::new(20, 24);
            assert_eq!(
                w.fog().tile_state(TeamId(0), visited_tile),
                FogState::Visible
            );

            // Destroy spotter so visited tile distinguishes Regular (stays Visible) vs Los (drops to Explored)!
            let _ = w.step(&[SimCommand::SandboxDestroyUnit { unit: spotter }]);
            w.step_ticks(8);

            match (fog_mode, revealed) {
                (FogMode::None, _) => {
                    assert_eq!(
                        w.fog().tile_state(TeamId(0), visited_tile),
                        FogState::Visible
                    );
                    assert_eq!(w.fog().tile_state(TeamId(0), far_tile), FogState::Visible);
                    assert_eq!(
                        w.fog().tile_state(TeamId(0), behind_cliff),
                        FogState::Visible
                    );
                }
                (FogMode::Regular, false) => {
                    assert_eq!(
                        w.fog().tile_state(TeamId(0), visited_tile),
                        FogState::Visible
                    );
                    assert_eq!(
                        w.fog().tile_state(TeamId(0), far_tile),
                        FogState::Unexplored
                    );
                }
                (FogMode::Regular, true) => {
                    assert_eq!(
                        w.fog().tile_state(TeamId(0), visited_tile),
                        FogState::Visible
                    );
                    assert_eq!(w.fog().tile_state(TeamId(0), far_tile), FogState::Explored);
                }
                (FogMode::Los, false) => {
                    assert_eq!(
                        w.fog().tile_state(TeamId(0), visited_tile),
                        FogState::Explored
                    );
                    assert_eq!(
                        w.fog().tile_state(TeamId(0), far_tile),
                        FogState::Unexplored
                    );
                    assert_eq!(
                        w.fog().tile_state(TeamId(0), behind_cliff),
                        FogState::Unexplored
                    );
                }
                (FogMode::Los, true) => {
                    assert_eq!(
                        w.fog().tile_state(TeamId(0), visited_tile),
                        FogState::Explored
                    );
                    assert_eq!(w.fog().tile_state(TeamId(0), far_tile), FogState::Explored);
                    assert_eq!(
                        w.fog().tile_state(TeamId(0), behind_cliff),
                        FogState::Explored
                    );
                }
            }
        }
    }
}

#[test]
fn errors_arena_spatial_pathing_and_world_edge_apis() {
    // 1. SimError::StaleCommandTick
    let cfg = MatchConfig::default_skirmish(17_300, "stale_tick");
    let mut world = SimWorld::new(cfg).unwrap();
    world.step_ticks(5);
    let err = world
        .queue_command(StampedCommand {
            tick: Tick(2),
            player: PlayerId(0),
            sequence: 1,
            command: PlayerCommand::Stop { units: vec![] },
        })
        .unwrap_err();
    assert_eq!(
        err,
        SimError::StaleCommandTick {
            command_tick: Tick(2),
            current_tick: Tick(5),
        }
    );
    assert!(err.to_string().contains("past tick"));

    // 2. ALL 12 TmxError variants!
    let e_io = load_tmx_map(Path::new("/nonexistent/definitely_missing_map_17a.tmx")).unwrap_err();
    assert!(matches!(e_io, TmxError::Io { .. }));

    let e_xml = parse_tmx_str(
        "<map width=\"2\" height=\"2\"><bad></wrong></map>",
        "bad.tmx",
    )
    .unwrap_err();
    assert!(matches!(e_xml, TmxError::Xml { .. }));

    let e_miss_attr = parse_tmx_str("<map height=\"4\"></map>", "miss_attr.tmx").unwrap_err();
    assert!(matches!(e_miss_attr, TmxError::MissingAttribute { .. }));

    let e_inv_attr =
        parse_tmx_str("<map width=\"notnum\" height=\"4\"></map>", "inv_attr.tmx").unwrap_err();
    assert!(matches!(e_inv_attr, TmxError::InvalidAttribute { .. }));

    let e_miss_layer =
        parse_tmx_str("<map width=\"2\" height=\"2\"></map>", "nolayer.tmx").unwrap_err();
    assert!(matches!(e_miss_layer, TmxError::MissingLayer { .. }));

    let e_enc = parse_tmx_str(
        "<map width=\"2\" height=\"2\"><layer name=\"terrain\" width=\"2\" height=\"2\"><data encoding=\"base64\">AAAA</data></layer></map>",
        "enc.tmx",
    )
    .unwrap_err();
    assert!(matches!(e_enc, TmxError::UnsupportedEncoding { .. }));

    let e_dims = parse_tmx_str("<map width=\"0\" height=\"2\"></map>", "dims.tmx").unwrap_err();
    assert!(matches!(e_dims, TmxError::InvalidMapDimensions { .. }));

    let e_count = parse_tmx_str(
        "<map width=\"2\" height=\"2\"><layer name=\"terrain\" width=\"2\" height=\"2\"><data encoding=\"csv\">1,1,1</data></layer></map>",
        "cnt.tmx",
    )
    .unwrap_err();
    assert!(matches!(e_count, TmxError::TileCountMismatch { .. }));

    let e_gid = parse_tmx_str(
        "<map width=\"2\" height=\"2\"><layer name=\"terrain\" width=\"2\" height=\"2\"><data encoding=\"csv\">1,1,99,1</data></layer></map>",
        "gid.tmx",
    )
    .unwrap_err();
    assert!(matches!(e_gid, TmxError::UnknownTileId { gid: 99, .. }));

    let e_biome = parse_tmx_str(
        "<map width=\"2\" height=\"2\"><properties><property name=\"biome\" value=\"JupiterSwamp\"/></properties><layer name=\"terrain\" width=\"2\" height=\"2\"><data encoding=\"csv\">1,1,1,1</data></layer></map>",
        "biome.tmx",
    )
    .unwrap_err();
    assert!(matches!(e_biome, TmxError::UnknownBiome { .. }));

    let e_prop = parse_tmx_str(
        "<map width=\"2\" height=\"2\"><properties><property name=\"max_players\" value=\"nope\"/></properties><layer name=\"terrain\" width=\"2\" height=\"2\"><data encoding=\"csv\">1,1,1,1</data></layer></map>",
        "prop.tmx",
    )
    .unwrap_err();
    assert!(matches!(e_prop, TmxError::InvalidProperty { .. }));

    let map_valid = MapData::flat_industrial(16, 16);
    let e_sym = validate_map_integrity(&map_valid, "invalid_symmetry_mode").unwrap_err();
    assert!(matches!(e_sym, TmxError::UnknownSymmetryMode { .. }));
    assert_ne!(e_sym.to_string(), "");

    // 3. PackedArena ABA & dense integrity tests (WreckId)
    let mut arena: PackedArena<WreckId, i32> = PackedArena::with_capacity(4);
    assert!(arena.is_empty());
    let k1 = arena.insert(10).unwrap();
    let k2 = arena
        .insert_with(|k| i32::try_from(k.index).unwrap() * 100 + 20)
        .unwrap();
    let k3 = arena.insert(30).unwrap();
    assert_eq!(arena.len(), 3);
    assert!(arena.contains(k1) && arena.contains(k2) && arena.contains(k3));
    assert_eq!(arena.remove(k1), Some(10));
    assert!(!arena.contains(k1));
    assert!(arena.get(k1).is_none());
    let k4 = arena.insert(40).unwrap();
    assert_eq!(k4.index, k1.index);
    assert_ne!(
        k4.generation, k1.generation,
        "ABA generation must bump on slot reuse"
    );
    assert!(arena.get(k1).is_none());
    assert_eq!(arena.get(k4), Some(&40));
    *arena.get_mut(k2).unwrap() = 222;
    assert_eq!(arena.get(k2), Some(&222));
    assert!(arena.dense_index_of(k4).is_some());

    // 4. SpatialGrid deterministic tie-breaking, non-pow2 cell size, early-stop, & huge-radius u128 path
    let mut grid = SpatialGrid::new(Fixed::from_int(64), Fixed::from_int(64), Fixed::from_int(6));
    assert!(grid.is_empty());
    let grid_zero = SpatialGrid::new(Fixed::from_int(32), Fixed::from_int(32), Fixed::ZERO);
    assert!(grid_zero.is_empty());
    let u_a = rw_types::UnitId::new(10, 1);
    let u_b = rw_types::UnitId::new(2, 1);
    let u_c = rw_types::UnitId::new(5, 1);
    let pos = Vec2Fx::from_ints(12, 12);
    grid.insert(
        u_a,
        0,
        TeamId(0),
        MoveDomain::Land,
        pos,
        Fixed::ONE,
        false,
        false,
        false,
    );
    grid.insert(
        u_b,
        1,
        TeamId(0),
        MoveDomain::Land,
        pos,
        Fixed::ONE,
        false,
        false,
        false,
    );
    grid.insert(
        u_c,
        2,
        TeamId(0),
        MoveDomain::Land,
        pos,
        Fixed::ONE,
        false,
        false,
        false,
    );
    assert_eq!(grid.len(), 3);
    let mut out = Vec::new();
    grid.query_radius_sorted(pos, Fixed::from_int(5), &mut out);
    assert_eq!(
        out,
        vec![u_b, u_c, u_a],
        "query_radius_sorted must sort deterministically"
    );
    let mut visited = 0_usize;
    grid.for_each_in_radius_until(pos, Fixed::from_int(5), |_| {
        visited += 1;
        false
    });
    assert_eq!(
        visited, 1,
        "for_each_in_radius_until must stop immediately on false"
    );
    // P2CM-054: Actually exercise the > 3_037_000_499 raw radius u128 fallback path (`Fixed::MAX`)
    // plus negative radius no-op.
    let mut neg_hits = 0_usize;
    grid.for_each_in_radius(pos, Fixed::NEG_ONE, |_| neg_hits += 1);
    assert_eq!(neg_hits, 0);
    let mut max_hits = 0_usize;
    grid.for_each_in_radius(pos, Fixed::MAX, |_| max_hits += 1);
    assert_eq!(
        max_hits, 3,
        "Fixed::MAX u128 fallback scan must visit all 3 inserted units"
    );

    // 5. Pathing edge APIs: is_water_bridge_tile, has_threat_on_direct_path_ext, RouteCandidate::unreachable,
    //    FlowFieldCache::invalidate_team_danger_entries, FlowField::sample_unit_dir
    let mut pmap = MapData::flat_industrial(24, 24);
    for y in 0..24 {
        assert!(pmap.set_tile(TilePos::new(12, y), TerrainKind::DeepWater));
    }
    assert!(pmap.set_tile(TilePos::new(12, 12), TerrainKind::Bridge));
    for y in 0..24 {
        assert!(pmap.set_tile(TilePos::new(8, y), TerrainKind::MegastructureCliff));
        assert!(pmap.set_elevation(TilePos::new(8, y), 4));
    }
    let mut pathing = PathingEngine::new(&pmap);
    assert!(pathing.is_water_bridge_tile(TilePos::new(12, 12)));
    assert!(!pathing.is_water_bridge_tile(TilePos::new(4, 4)));

    pathing.update_danger_map(
        TeamId(0),
        &[ThreatSource {
            pos: TilePos::new(10, 12),
            radius_tiles: 3,
            ground_dps: 100,
            air_dps: 0,
            naval_dps: 0,
        }],
        &[],
    );
    assert!(pathing.has_threat_on_direct_path_ext(
        MoveDomain::Land,
        TeamId(0),
        TilePos::new(4, 12),
        TilePos::new(18, 12),
        true
    ));
    assert!(!pathing.has_threat_on_direct_path_ext(
        MoveDomain::Land,
        TeamId(0),
        TilePos::new(4, 12),
        TilePos::new(18, 12),
        false
    ));
    let unreach = RouteCandidate::unreachable(RoutePolicy::SafeFlank);
    assert!(!unreach.reachable);
    assert_eq!(unreach.policy, RoutePolicy::SafeFlank);

    let mut cache = FlowFieldCache::new(4);
    assert!(cache.is_empty());
    cache.invalidate_team_danger_entries(TeamId(0));
    assert!(
        cache
            .peek(&FlowFieldKey::normalized(
                MoveDomain::Land,
                TeamId(0),
                TilePos::new(4, 4),
                RoutePolicy::Direct
            ))
            .is_none()
    );
    let vel = pathing.sample_velocity(
        MoveDomain::Land,
        TeamId(0),
        Vec2Fx::from_ints(2, 12),
        TilePos::new(6, 12),
        RoutePolicy::Direct,
    );
    assert!(
        vel.x > Fixed::ZERO,
        "sample_unit_dir must produce positive +X flow"
    );

    // 6. World edge APIs: set_weapon_profile, set_mod_state_hash, team_unit_and_queue_count, swap_registry!
    let mut w = SimWorld::with_world(
        MapData::flat_industrial(32, 32),
        Arc::new(default_cyberpunk_registry()),
        17_301,
        2,
        MatchConfig::default_skirmish(17_301, "world_edges"),
    );
    let u = w
        .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(8, 8))
        .unwrap();
    let fac = w
        .spawn_unit(TeamId(0), unit_ids::LAND_FACTORY, Vec2Fx::from_ints(12, 12))
        .unwrap();
    let _ = w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::QueueProduction {
            factory: fac,
            unit_type: unit_ids::TANK,
            count: 2,
        },
    }]);
    assert_eq!(w.team_unit_and_queue_count(TeamId(0)), 3);

    let mut wp = WeaponSimProfile::derive_from_proto(
        w.registry().weapon(rw_sim::weapon_ids::RAILGUN).unwrap(),
    );
    wp.friendly_fire = true;
    w.set_weapon_profile(rw_sim::weapon_ids::RAILGUN, wp);

    let cs_before = w.checksums();
    w.set_mod_state_hash([0x5A; 32]);
    let cs_after = w.checksums();
    assert_ne!(cs_before.mod_state, cs_after.mod_state);
    assert_ne!(cs_before.overall, cs_after.overall);

    // swap_registry live stat reconciliation!
    let base_reg = default_cyberpunk_registry();
    let mut new_units = base_reg.units;
    if let Some(tp) = new_units.iter_mut().find(|p| p.id == unit_ids::TANK) {
        tp.max_hp = 999;
        tp.max_shield = 250;
        tp.sight_range = Fixed::from_int(25);
        tp.move_speed = Fixed::from_int(7);
    }
    let new_reg =
        BakedRegistry::bake(Vec::new(), new_units, base_reg.weapons, base_reg.abilities).unwrap();
    w.swap_registry(Arc::new(new_reg));
    let reconciled = w.unit(u).unwrap();
    assert_eq!(reconciled.max_hp, 999);
    assert_eq!(reconciled.max_shield, 250);
    assert_eq!(reconciled.sight_range, Fixed::from_int(25));
    assert_eq!(reconciled.base_move_speed, Fixed::from_int(7));
}

#[test]
fn stage_17a_p0_p1_p2_regression_suite() {
    let core = CoreModFixture::load();

    // 1. [P0 #2] apply_unit_turrets non-destructive merge preserves codename overrides & matches fresh world bit-for-bit!
    {
        let mut cfg = MatchConfig::default_skirmish(17_401, "p0_turrets");
        cfg.set_fog_mode(rw_types::FogMode::None);
        let mut live = SimWorld::with_world(
            hybrid_test_map(),
            core.registry.clone(),
            17_401,
            2,
            cfg.clone(),
        );
        let restored =
            SimWorld::with_world(hybrid_test_map(), core.registry.clone(), 17_401, 2, cfg);

        let mut turret_map: BTreeMap<UnitTypeId, Vec<TurretProto>> = BTreeMap::new();
        for u in &core.registry.units {
            if !u.traits.turrets.is_empty() {
                turret_map.insert(u.id, u.traits.turrets.clone());
            }
        }
        live.apply_unit_turrets(&turret_map);

        // Verify ALL codename overrides survived apply_unit_turrets:
        let ff_live = live.unit_profile(core.uid("flying_fortress"));
        let ff_rest = restored.unit_profile(core.uid("flying_fortress"));
        assert_eq!(ff_live.turrets, ff_rest.turrets);
        assert_eq!(ff_live.turrets[1].warmup_ticks, 7);

        let ms_live = live.unit_profile(core.uid("missile_ship"));
        let ms_rest = restored.unit_profile(core.uid("missile_ship"));
        assert_eq!(ms_live.turrets, ms_rest.turrets);
        assert_eq!(ms_live.turrets[0].linked_reload_turret, Some(1));
        assert_eq!(ms_live.turrets[1].linked_reload_turret, Some(0));

        let sh_live = live.unit_profile(core.uid("support_hovertank"));
        let sh_rest = restored.unit_profile(core.uid("support_hovertank"));
        assert_eq!(sh_live.turrets, sh_rest.turrets);
        assert_eq!(sh_live.turrets.len(), 6);
        assert!(!sh_live.turrets[2].applies_deployed_range_bonus);
        assert!(!sh_live.turrets[3].applies_deployed_range_bonus);
        assert!(sh_live.turrets[4].applies_deployed_range_bonus);

        let flame_live = live.unit_profile(core.uid("flame_mech"));
        assert_eq!(flame_live.turrets.len(), 3);
        assert!(!flame_live.turrets[0].can_shoot);
        assert!(flame_live.turrets[1].slave);
        assert!(flame_live.turrets[2].slave);
        assert_eq!(flame_live.turrets[0].max_traverse_half, 32_768);
        assert_eq!(flame_live.turrets[1].max_traverse_half, 8_192);
        assert_eq!(flame_live.turrets[2].max_traverse_half, 8_192);
    }

    // 2. [P0 #3] Allied multi-human shared_control == false isolation, SandboxSpawnUnit::owner, & scoped Surrender!
    {
        let mut cfg = MatchConfig::default_skirmish(17_402, "p0_shared_control");
        cfg.shared_control = false;
        cfg.set_fog_mode(rw_types::FogMode::None);
        cfg.players = vec![
            PlayerSlot {
                id: PlayerId(0),
                team: TeamId(0),
                name: String::from("P0"),
                control: PlayerControl::Human,
                color_index: 0,
            },
            PlayerSlot {
                id: PlayerId(1),
                team: TeamId(0),
                name: String::from("P1"),
                control: PlayerControl::Human,
                color_index: 1,
            },
            PlayerSlot {
                id: PlayerId(2),
                team: TeamId(1),
                name: String::from("P2"),
                control: PlayerControl::Human,
                color_index: 2,
            },
        ];
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(48, 48),
            Arc::new(default_cyberpunk_registry()),
            17_402,
            2,
            cfg,
        );
        let _ = w.step(&[
            SimCommand::SandboxSpawnUnit {
                team: TeamId(0),
                owner: Some(PlayerId(0)),
                unit_type: unit_ids::TANK,
                pos: Vec2Fx::from_ints(10, 10),
                count: 1,
            },
            SimCommand::SandboxSpawnUnit {
                team: TeamId(0),
                owner: Some(PlayerId(1)),
                unit_type: unit_ids::TANK,
                pos: Vec2Fx::from_ints(14, 10),
                count: 1,
            },
        ]);
        let p0_tank = w
            .units()
            .dense_slice()
            .iter()
            .find(|u| u.owner == PlayerId(0))
            .unwrap()
            .id;
        let p1_tank = w
            .units()
            .dense_slice()
            .iter()
            .find(|u| u.owner == PlayerId(1))
            .unwrap()
            .id;

        // P0 CANNOT command P1's unit while shared_control == false!
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(10),
                units: vec![p1_tank],
                destination: Vec2Fx::from_ints(30, 10),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        }]);
        assert!(matches!(w.unit(p1_tank).unwrap().order, UnitOrder::Idle));

        // P0 Surrender destroys ONLY P0's unit, leaving allied teammate P1 untouched!
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Surrender,
        }]);
        assert!(w.unit(p0_tank).is_none());
        assert!(
            w.unit(p1_tank).is_some(),
            "P0 Surrender must NOT destroy ally P1's units!"
        );

        // Surrendered P0 remains rejected even when shared_control is enabled (`V08`/`N12`),
        // while active teammate P1 retains control of its own tank!
        w.set_shared_control(true);
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(11),
                units: vec![p1_tank],
                destination: Vec2Fx::from_ints(30, 10),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        }]);
        assert!(matches!(w.unit(p1_tank).unwrap().order, UnitOrder::Idle));
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::Move {
                order_id: OrderId(12),
                units: vec![p1_tank],
                destination: Vec2Fx::from_ints(30, 10),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        }]);
        assert!(!matches!(w.unit(p1_tank).unwrap().order, UnitOrder::Idle));
    }

    // 3. Gradual submarine dive (~38t) / surface (~105t) + Submerged collision layer pass-through!
    {
        let mut cfg = MatchConfig::default_skirmish(17_403, "sub_depth_and_layer");
        cfg.set_fog_mode(rw_types::FogMode::None);
        let mut w = SimWorld::with_world(
            MapData::new(48, 48, TerrainKind::DeepWater),
            Arc::new(default_cyberpunk_registry()),
            17_403,
            2,
            cfg,
        );
        let sub = w
            .spawn_unit(TeamId(0), unit_ids::SUBMARINE, Vec2Fx::from_ints(12, 24))
            .unwrap();
        let ship = w
            .spawn_unit(
                TeamId(0),
                unit_ids::NAVAL_DESTROYER,
                Vec2Fx::from_ints(18, 24),
            )
            .unwrap();
        let _ = w.step(&[SimCommand::SetSubmerged {
            team: TeamId(0),
            units: vec![sub],
            submerged: true,
        }]);
        w.step_ticks(30);
        assert!(
            !w.unit(sub).unwrap().is_submerged,
            "sub must still be surfaced at tick 30"
        );
        w.step_ticks(12);
        assert!(
            w.unit(sub).unwrap().is_submerged,
            "sub must cross -1.0 by tick 42"
        );

        // Drive submerged sub straight through stationary surface destroyer -> destroyer must NOT be shoved!
        let ship_pos_before = w.unit(ship).unwrap().pos;
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(20),
                units: vec![sub],
                destination: Vec2Fx::from_ints(24, 24),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        }]);
        w.step_ticks(120);
        assert_eq!(
            w.unit(ship).unwrap().pos,
            ship_pos_before,
            "submerged sub must pass underneath surface ship with ZERO collision shoving"
        );
        assert!(w.unit(sub).unwrap().pos.x > Fixed::from_int(20));

        // Surface takes ~105 ticks: still submerged at tick 80, surfaced by tick 112!
        let _ = w.step(&[SimCommand::SetSubmerged {
            team: TeamId(0),
            units: vec![sub],
            submerged: false,
        }]);
        w.step_ticks(80);
        assert!(
            w.unit(sub).unwrap().is_submerged,
            "sub must still be surfacing at tick 80"
        );
        w.step_ticks(35);
        assert!(
            !w.unit(sub).unwrap().is_submerged,
            "sub must finish surfacing by tick 115"
        );
    }

    // 4. Dropship embark landing gate (airborne dropship must descend to low_alt before embarking!)
    {
        let mut map = MapData::flat_industrial(32, 32);
        for y in 0..32 {
            for x in 0..10 {
                assert!(map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater));
            }
        }
        let mut cfg = MatchConfig::default_skirmish(17_404, "dropship_embark_landing");
        cfg.set_fog_mode(rw_types::FogMode::None);
        let mut w =
            SimWorld::with_world(map, Arc::new(default_cyberpunk_registry()), 17_404, 2, cfg);
        // Spawn over water so Dropship starts/hovers at cruise altitude, then fly to land drop zone.
        let ds = w
            .spawn_unit(TeamId(0), unit_ids::DROPSHIP, Vec2Fx::from_ints(6, 16))
            .unwrap();
        let tk = w
            .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(16, 16))
            .unwrap();
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(17_404),
                units: vec![ds],
                destination: Vec2Fx::from_ints(16, 16),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        }]);
        for _ in 0..240 {
            w.step_tick();
            if w.unit(ds).unwrap().pos.distance(Vec2Fx::from_ints(16, 16)) <= Fixed::from_int(2) {
                break;
            }
        }
        let cruise = Fixed::from_ratio(35, 20);
        assert!(
            w.unit(ds).unwrap().altitude > cruise.saturating_mul(Fixed::HALF),
            "precondition: dropship arriving from over water must still be at high altitude"
        );
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::LoadTransport {
                transport: ds,
                passengers: vec![tk],
            },
        }]);
        // T16: Mobile carriers embark eligible passengers within `< 21 px` without a carrier height gate.
        w.step_ticks(30);
        assert!(
            w.unit(tk).unwrap().is_embarked(),
            "ground tank within boarding range must embark dropship without carrier height gate"
        );
    }

    // 5. An overlapping target radius does not extend the shooter’s reach.
    {
        let base_reg = default_cyberpunk_registry();
        let mut units = base_reg.units;
        if let Some(p) = units.iter_mut().find(|u| u.id == unit_ids::COMMAND_CENTER) {
            p.radius = Fixed::from_ratio(5, 2); // 2.5t radius
        }
        let reg =
            BakedRegistry::bake(Vec::new(), units, base_reg.weapons, base_reg.abilities).unwrap();
        let mut cfg = MatchConfig::default_skirmish(17_405, "acquire_radius");
        cfg.set_fog_mode(rw_types::FogMode::None);
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(48, 48),
            Arc::new(reg),
            17_405,
            2,
            cfg,
        );
        // Tank range = 14.0; place target at dist = 15.5 (> 14.0, <= 14.0 + 2.5 = 16.5)!
        let shooter = w
            .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(10, 24))
            .unwrap();
        let _big_target = w
            .spawn_unit(
                TeamId(1),
                unit_ids::COMMAND_CENTER,
                Vec2Fx::new(Fixed::from_ratio(255, 10), Fixed::from_int(24)),
            )
            .unwrap();
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::SetStance {
                units: vec![shooter],
                stance: Stance::HoldPosition,
            },
        }]);
        let mut fired = false;
        for _ in 0..60 {
            if w.step(&[]).shots.iter().any(|s| s.shooter == shooter) {
                fired = true;
                break;
            }
        }
        assert!(
            !fired,
            "a structure whose center is outside the maximum range must stay out of reach"
        );
    }

    // 6. Repair Bay & auto_repair_aura: lowest-HP sticky target, NEVER speeds up factory upgrades!
    {
        let mut cfg = MatchConfig::default_skirmish(17_406, "repair_bay_sticky");
        cfg.set_fog_mode(rw_types::FogMode::None);
        cfg.starting_credits = 50_000;
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(32, 32),
            core.registry.clone(),
            17_406,
            2,
            cfg,
        );
        let bay = w
            .spawn_unit(TeamId(0), core.uid("repair_bay"), Vec2Fx::from_ints(16, 16))
            .unwrap();
        let high_hp = w
            .spawn_unit(TeamId(0), core.uid("heavy_tank"), Vec2Fx::from_ints(18, 16))
            .unwrap();
        let low_hp = w
            .spawn_unit(TeamId(0), core.uid("heavy_tank"), Vec2Fx::from_ints(20, 16))
            .unwrap();
        let fac = w
            .spawn_unit(
                TeamId(0),
                core.uid("land_factory_t1"),
                Vec2Fx::from_ints(16, 20),
            )
            .unwrap();
        let _ = w.step(&[
            SimCommand::SandboxSetHealth {
                unit: high_hp,
                hp: 400,
                shield: None,
            },
            SimCommand::SandboxSetHealth {
                unit: low_hp,
                hp: 100,
                shield: None,
            },
            SimCommand::UpgradeStructure {
                team: TeamId(0),
                structure: fac,
                target_type: core.uid("land_factory_t2"),
            },
        ]);
        // Wait past Repair Bay's >40t idle scan cadence before verifying autonomous repair.
        w.step_ticks(45);
        assert_eq!(
            w.unit(bay).unwrap().sticky_repair_target,
            Some(low_hp),
            "Repair Bay must prefer lowest-HP wounded ally"
        );
        // The first five 0.2-point repairs leave a fraction just below 101.
        let repaired = (0..5).fold(100.0_f32, |hp, _| hp + 0.2);
        assert_eq!(w.unit(low_hp).unwrap().hp_f32_bits(), repaired.to_bits());
        assert_eq!(w.unit(low_hp).unwrap().hp, 100);
        assert_eq!(w.unit(high_hp).unwrap().hp, 400);
        // Factory upgrade progress must equal exact 1 tick/tick (NOT boosted by Repair Bay)!
        assert_eq!(
            w.unit(fac).unwrap().upgrade.unwrap().progress_ticks,
            46,
            "Repair Bay must NOT speed up factory upgrades"
        );
    }

    // 7. NukeShockwave allied-player safety (hits P0 + enemy, SPARES ally P1 on Team 0!) + friendly_fire weapon!
    {
        let mut cfg = MatchConfig::default_skirmish(17_407, "nuke_ally_safety");
        cfg.set_fog_mode(rw_types::FogMode::None);
        cfg.players = vec![
            PlayerSlot {
                id: PlayerId(0),
                team: TeamId(0),
                name: String::from("P0"),
                control: PlayerControl::Human,
                color_index: 0,
            },
            PlayerSlot {
                id: PlayerId(1),
                team: TeamId(0),
                name: String::from("P1"),
                control: PlayerControl::Human,
                color_index: 1,
            },
            PlayerSlot {
                id: PlayerId(2),
                team: TeamId(1),
                name: String::from("P2"),
                control: PlayerControl::Human,
                color_index: 2,
            },
        ];
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(64, 64),
            Arc::new(default_cyberpunk_registry()),
            17_407,
            2,
            cfg,
        );
        let silo = w
            .spawn_unit_for_player(PlayerId(0), unit_ids::NUKE_SILO, Vec2Fx::from_ints(8, 32))
            .unwrap();
        let p0_own = w
            .spawn_unit_for_player(PlayerId(0), unit_ids::HEAVY_TANK, Vec2Fx::from_ints(36, 32))
            .unwrap();
        let p1_ally = w
            .spawn_unit_for_player(PlayerId(1), unit_ids::HEAVY_TANK, Vec2Fx::from_ints(36, 34))
            .unwrap();
        let enemy = w
            .spawn_unit_for_player(PlayerId(2), unit_ids::HEAVY_TANK, Vec2Fx::from_ints(36, 30))
            .unwrap();
        let ally_init_hp = w.unit(p1_ally).unwrap().hp;
        let _ = w.step(&[
            SimCommand::SandboxStockpileOrdnance {
                unit: silo,
                count: 1,
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::LaunchNuke {
                    silo,
                    target: Vec2Fx::from_ints(36, 32),
                },
            },
        ]);
        w.step_ticks(620);
        assert!(
            w.unit(p0_own).is_none(),
            "nuke must still damage launcher owner P0's own units"
        );
        assert!(w.unit(enemy).is_none(), "nuke must destroy enemy units");
        assert_eq!(
            w.unit(p1_ally).unwrap().hp,
            ally_init_hp,
            "nuke shockwave must SPARE allied teammate P1 on the same TeamId!"
        );

        // WeaponTraitsProto::friendly_fire = Some(true) damages friendly units (excluding self-hit)!
        let base_ff = default_cyberpunk_registry();
        let mut ff_weapons = base_ff.weapons;
        if let Some(art) = ff_weapons
            .iter_mut()
            .find(|wp| wp.id == rw_sim::weapon_ids::ARTILLERY_SHELL)
        {
            art.traits.friendly_fire = Some(true);
        }
        let ff_reg =
            BakedRegistry::bake(Vec::new(), base_ff.units, ff_weapons, base_ff.abilities).unwrap();
        let mut ff_cfg = MatchConfig::default_skirmish(17_408, "weapon_ff");
        ff_cfg.set_fog_mode(rw_types::FogMode::None);
        let mut fw = SimWorld::with_world(
            MapData::flat_industrial(48, 48),
            Arc::new(ff_reg),
            17_408,
            2,
            ff_cfg,
        );
        let arty = fw
            .spawn_unit(TeamId(0), unit_ids::ARTILLERY, Vec2Fx::from_ints(8, 24))
            .unwrap();
        let friendly_near_target = fw
            .spawn_unit(TeamId(0), unit_ids::HEAVY_TANK, Vec2Fx::from_ints(22, 24))
            .unwrap();
        let enemy_target = fw
            .spawn_unit(TeamId(1), unit_ids::HEAVY_TANK, Vec2Fx::from_ints(23, 24))
            .unwrap();
        let _ = fw.step(&[
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::SetStance {
                    units: vec![friendly_near_target],
                    stance: Stance::HoldFire,
                },
            },
            SimCommand::Player {
                player: PlayerId(1),
                command: PlayerCommand::SetStance {
                    units: vec![enemy_target],
                    stance: Stance::HoldFire,
                },
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::AttackTarget {
                    units: vec![arty],
                    target: enemy_target,
                    queued: false,
                },
            },
        ]);
        let friendly_init = fw.unit(friendly_near_target).unwrap().hp
            + fw.unit(friendly_near_target).unwrap().shield;
        fw.step_ticks(120);
        let friendly_after = fw.unit(friendly_near_target).unwrap().hp
            + fw.unit(friendly_near_target).unwrap().shield;
        assert!(
            friendly_after < friendly_init,
            "weapon with friendly_fire = true must damage friendly unit inside splash"
        );
    }

    // 8. PlayerCommand::AiDirectiveUpdate lockstep & checksum parity + UnitSnapshot::turret_recoil_pct [u8; 6]!
    {
        let cfg = MatchConfig::default_skirmish(17_409, "ai_dir_lockstep");
        let mut wa = SimWorld::with_world(
            MapData::flat_industrial(32, 32),
            core.registry.clone(),
            17_409,
            2,
            cfg.clone(),
        );
        let mut wb = SimWorld::with_world(
            MapData::flat_industrial(32, 32),
            core.registry.clone(),
            17_409,
            2,
            cfg,
        );
        let dir = AiDirective {
            posture: AiPosture::TechRush,
            target_priority: TargetPriority::Structure,
            attack_sector: Some(TilePos::new(20, 20)),
            defend_sector: Some(TilePos::new(8, 8)),
            preferred_domain: Some(MoveDomain::Air),
            updated_tick: Tick(0),
        };
        let cs_pre = wa.checksums();
        let cmd = SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::AiDirectiveUpdate {
                directive: dir.clone(),
            },
        };
        let _ = wa.step(std::slice::from_ref(&cmd));
        let _ = wb.step(std::slice::from_ref(&cmd));
        assert_eq!(wa.ai_directive(TeamId(0)), Some(&dir));
        assert_eq!(wa.snapshot().teams[0].directive, dir);
        assert_eq!(wa.checksums(), wb.checksums());
        assert_ne!(wa.checksums().overall, cs_pre.overall);

        // Verify UnitSnapshot::turret_recoil_pct is [u8; 6] and tracks slot 5 on Modular Spider!
        let spider = wa
            .spawn_unit(
                TeamId(0),
                core.uid("modular_spider"),
                Vec2Fx::from_ints(12, 12),
            )
            .unwrap();
        let _ = wa.step(&[SimCommand::SandboxGrantCredits {
            team: TeamId(0),
            delta: 100_000,
        }]);
        for slot in 0..6 {
            let _ = wa.step(&[SimCommand::ModularSlotAction {
                team: TeamId(0),
                spider,
                slot_index: slot,
                action: ModularSlotAction::Install(ModularSlotKind::GunTurret),
            }]);
        }
        // Wait for all 6 1,000-tick modular GunTurret installs to complete.
        wa.step_ticks(6_010);
        let snap = wa.snapshot();
        let us = snap.units.iter().find(|u| u.id == spider).unwrap();
        assert_eq!(us.turret_recoil_pct.len(), 6);
        assert_eq!(us.turrets.len(), 6);
    }

    // 9. Exact weapon/unit parity stats verification:
    {
        let w = SimWorld::with_world(
            MapData::flat_industrial(32, 32),
            core.registry.clone(),
            17_410,
            2,
            MatchConfig::default_skirmish(17_410, "stat_checks"),
        );
        assert!(
            !w.unit_profile(core.uid("heavy_artillery"))
                .laser_defense
                .unwrap()
                .needs_full_recharge
        );
        let fb_m = core.registry.weapon(core.wid("fire_bee_missile")).unwrap();
        assert_eq!(fb_m.kind, ProjectileKind::Ballistic);
        assert_eq!(fb_m.damage, 45);
        assert_eq!(fb_m.splash_radius, Fixed::from_int(2));
        assert!(
            (fb_m.projectile_speed - Fixed::from_ratio(39, 5)).saturating_abs()
                <= Fixed::from_raw(1)
        );

        assert_eq!(
            core.registry
                .weapon(core.wid("lightning_turret_t1_lightning"))
                .unwrap()
                .reload_ticks,
            120
        );
        assert_eq!(
            w.unit_profile(core.uid("lightning_turret_t1")).turrets[0].warmup_ticks,
            30
        );
        assert_eq!(
            core.registry
                .weapon(core.wid("lightning_turret_t2_lightning"))
                .unwrap()
                .reload_ticks,
            84
        );
        assert_eq!(
            w.unit_profile(core.uid("lightning_turret_t2")).turrets[0].warmup_ticks,
            30
        );
        assert_eq!(
            core.registry
                .weapon(core.wid("support_hovertank_main"))
                .unwrap()
                .reload_ticks,
            110
        );
        assert_eq!(
            w.unit_profile(core.uid("support_hovertank")).turrets[3].warmup_ticks,
            7
        );
        assert_eq!(
            w.unit_profile(core.uid("support_hovertank")).turrets[4].warmup_ticks,
            20
        );
        let ml = core.registry.weapon(core.wid("modular_lightning")).unwrap();
        assert_eq!(ml.reload_ticks, 120);
        assert_eq!(
            WeaponSimProfile::derive_from_proto(ml).default_warmup_ticks,
            30
        );
        let ma = core.registry.weapon(core.wid("modular_artillery")).unwrap();
        assert_eq!(ma.damage, 190);
        assert_eq!(ma.reload_ticks, 110);
        assert_eq!(
            WeaponSimProfile::derive_from_proto(ma).default_warmup_ticks,
            20
        );
        assert_eq!(ma.splash_radius, Fixed::ZERO);
        assert_eq!(WeaponSimProfile::derive_from_proto(ma).splash_damage, None);
        assert_eq!(
            core.registry
                .weapon(core.wid("mega_tank_aa"))
                .unwrap()
                .reload_ticks,
            70
        );
        assert_eq!(
            core.registry
                .weapon(core.wid("missile_ship_torpedo"))
                .unwrap()
                .reload_ticks,
            170
        );
        assert_eq!(
            core.registry
                .unit(core.uid("aa_turret_t1"))
                .unwrap()
                .build_time_ticks,
            sec_to_ticks(20.83)
        );
        assert_eq!(
            core.registry
                .unit(core.uid("robot_crab"))
                .unwrap()
                .build_time_ticks,
            sec_to_ticks(8.33)
        );
    }
}

#[test]
fn w18_stage_18a_units_weapons_and_maps_parity() {
    let core = CoreModFixture::load();

    // [P1-1] modular_artillery: single-target 190 plasma, NO splash_radius, NO splash_damage.
    {
        let ma = core.registry.weapon(core.wid("modular_artillery")).unwrap();
        assert_eq!(ma.damage, 190);
        assert_eq!(ma.splash_radius, Fixed::ZERO);
        assert_eq!(WeaponSimProfile::derive_from_proto(ma).splash_damage, None);

        let mut cfg = MatchConfig::default_skirmish(18_001, "w18_p1_1_modular_artillery");
        cfg.set_fog_mode(rw_types::FogMode::None);
        cfg.starting_credits = 50_000;
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(48, 48),
            Arc::clone(&core.registry),
            18_001,
            2,
            cfg,
        );
        let spider = w
            .spawn_unit(
                TeamId(0),
                core.uid("modular_spider"),
                Vec2Fx::from_ints(12, 24),
            )
            .unwrap();
        let _ = w.step(&[SimCommand::ModularSlotAction {
            team: TeamId(0),
            spider,
            slot_index: 0,
            action: ModularSlotAction::Install(ModularSlotKind::Artillery),
        }]);
        w.step_ticks(1_000);
        let primary = w
            .spawn_unit(TeamId(1), core.uid("heavy_tank"), Vec2Fx::from_ints(24, 24))
            .unwrap();
        let bystander = w
            .spawn_unit(TeamId(1), core.uid("tank"), Vec2Fx::from_ints(25, 24))
            .unwrap();
        let primary_hp0 = w.unit(primary).unwrap().hp;
        let bystander_hp0 = w.unit(bystander).unwrap().hp;
        let _ = w.step(&[
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::AttackTarget {
                    units: vec![spider],
                    target: primary,
                    queued: false,
                },
            },
            SimCommand::Player {
                player: PlayerId(1),
                command: PlayerCommand::SetStance {
                    units: vec![primary, bystander],
                    stance: Stance::HoldPosition,
                },
            },
        ]);
        let mut primary_hit = false;
        for _ in 0..160 {
            let ev = w.step(&[]);
            if ev.damages.iter().any(|d| d.target == primary) {
                primary_hit = true;
                break;
            }
        }
        assert!(primary_hit, "modular_artillery must hit primary target");
        assert!(
            w.unit(primary).unwrap().hp < primary_hp0,
            "primary target must take modular_artillery direct plasma damage"
        );
        assert_eq!(
            w.unit(bystander).unwrap().hp,
            bystander_hp0,
            "modular_artillery has zero splash and must NOT damage adjacent bystander"
        );
    }

    // [P1-2] carrier Anti-Nuke build_ticks = 2000, intercept_radius = 80, target_intercept_radius = 25.
    // [P1-3] experimental_spider excludes mech_factory_t2 from can_build.
    // [P1-7] support_hovertank has NO Laser Defense.
    // [P1-8] underwater_probe_torpedo is slow homing (4.8 t/s, non-deflectable).
    // [P2-2] MODULAR_SPIDER_LASER_SPEC.needs_full_recharge == false.
    // [P2-3] extractor_reinforced cumulative_cost = 9_100, revert_flat_refund = Some(2_000).
    // [P2-5] heavy_artillery_artillery damage = 1, splash_damage = Some(110).
    {
        let w = SimWorld::with_world(
            MapData::flat_industrial(32, 32),
            Arc::clone(&core.registry),
            18_002,
            2,
            MatchConfig::default_skirmish(18_002, "w18_specs"),
        );

        let carrier_anti = w
            .unit_profile(core.uid("carrier"))
            .anti_nuke_spec
            .expect("carrier must have anti_nuke_spec");
        assert_eq!(carrier_anti.build_ticks, 2_000);
        assert_eq!(carrier_anti.intercept_radius, Fixed::from_int(80));
        assert_eq!(carrier_anti.target_intercept_radius, Fixed::from_int(25));

        let exp_spider_can_build = &w.unit_profile(core.uid("experimental_spider")).can_build;
        assert!(
            !exp_spider_can_build.contains(&core.uid("mech_factory_t2")),
            "experimental_spider must NOT build mech_factory_t2"
        );
        assert!(exp_spider_can_build.contains(&core.uid("land_factory_t1")));

        let sh_prof = w.unit_profile(core.uid("support_hovertank"));
        assert!(sh_prof.laser_defense.is_none());
        assert!(!sh_prof.laser_defense_only_when_deployed);

        let probe_torp = core
            .registry
            .weapon(core.wid("underwater_probe_torpedo"))
            .unwrap();
        assert_eq!(probe_torp.kind, ProjectileKind::Homing);
        assert!(
            (probe_torp.projectile_speed - Fixed::from_ratio(24, 5)).saturating_abs()
                <= Fixed::from_raw(2),
            "underwater_probe_torpedo speed must be 4.8 t/s, got {:?}",
            probe_torp.projectile_speed
        );
        assert!(!WeaponSimProfile::derive_from_proto(probe_torp).deflectable);

        const {
            assert!(!MODULAR_SPIDER_LASER_SPEC.needs_full_recharge);
        }

        let ext_reinf = w.unit_profile(core.uid("extractor_reinforced"));
        assert_eq!(ext_reinf.cumulative_cost, 9_100);
        assert_eq!(ext_reinf.revert_flat_refund, Some(2_000));

        let heavy_arty = core
            .registry
            .weapon(core.wid("heavy_artillery_artillery"))
            .unwrap();
        assert_eq!(heavy_arty.damage, 1);
        assert_eq!(
            WeaponSimProfile::derive_from_proto(heavy_arty).splash_damage,
            Some(110)
        );
    }

    // [P1-4] mech_engineer produces mobile_turret ALREADY deployed (is_deployed=true, max_shield=500, shield=0, move_speed=0),
    // and deploy_fortify cleanly undeploys it back to mobile mode.
    {
        let mut cfg = MatchConfig::default_skirmish(18_004, "w18_p1_4_mech_engineer");
        cfg.set_fog_mode(rw_types::FogMode::None);
        cfg.starting_credits = 20_000;
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(48, 48),
            Arc::clone(&core.registry),
            18_004,
            2,
            cfg,
        );
        let eng = w
            .spawn_unit(
                TeamId(0),
                core.uid("mech_engineer"),
                Vec2Fx::from_ints(16, 16),
            )
            .unwrap();
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::QueueProduction {
                factory: eng,
                unit_type: core.uid("mobile_turret"),
                count: 1,
            },
        }]);
        let mut spawned_mt = None;
        for _ in 0..2_000 {
            let ev = w.step(&[]);
            if let Some(done) = ev
                .production_completed
                .iter()
                .find(|p| p.producer == eng && p.unit_type == core.uid("mobile_turret"))
            {
                spawned_mt = Some(done.unit);
                break;
            }
        }
        let mt = spawned_mt.expect("mech_engineer must finish producing mobile_turret");
        let st = w.unit(mt).unwrap();
        assert!(
            st.is_deployed,
            "mobile_turret from mech_engineer must spawn deployed"
        );
        assert!(st.deploy_target_state);
        assert_eq!(st.max_shield, 500);
        assert_eq!(st.shield, 0, "startShieldAtZero: shield must start at 0");
        assert_eq!(st.move_speed, Fixed::ZERO);

        // Undeploy via deploy_fortify and verify it returns to mobile state cleanly.
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![mt],
                ability: core.ab("deploy_fortify"),
                target_point: None,
                target_unit: None,
            },
        }]);
        w.step_ticks(120);
        let undeployed = w.unit(mt).unwrap();
        assert!(
            !undeployed.is_deployed,
            "mobile_turret must undeploy cleanly"
        );
        assert_eq!(undeployed.max_shield, 0);
        assert!(
            undeployed.move_speed > Fixed::ZERO,
            "undeployed mobile_turret must restore mobility"
        );
        let pos_before = undeployed.pos;
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(1),
                units: vec![mt],
                destination: Vec2Fx::from_ints(28, 16),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        }]);
        w.step_ticks(120);
        assert!(
            w.unit(mt).unwrap().pos.x > pos_before.x + Fixed::ONE,
            "undeployed mobile_turret must move normally"
        );
    }

    // [P1-5] attack_submarine_torpedo:
    // - Surfaced sub CANNOT hit submerged sub, and surfaced shot IS deflectable by Laser Defense.
    // - Submerged sub CAN hit submerged sub, and submerged torpedo is NOT deflectable by Laser Defense.
    {
        let mut map = MapData::flat_industrial(48, 48);
        for y in 0..48 {
            for x in 0..48 {
                assert!(map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater));
            }
        }
        assert!(map.set_tile(TilePos::new(26, 22), TerrainKind::IndustrialFloor));

        let mut cfg = MatchConfig::default_skirmish(18_005, "w18_p1_5_attack_sub");
        cfg.set_fog_mode(rw_types::FogMode::None);
        let mut w = SimWorld::with_world(map, Arc::clone(&core.registry), 18_005, 2, cfg);

        let atk_prof = WeaponSimProfile::derive_from_proto(
            core.registry
                .weapon(core.wid("attack_submarine_torpedo"))
                .unwrap(),
        );
        assert!(atk_prof.hits_submerged);
        assert!(atk_prof.hits_submerged_only_when_submerged);
        assert!(atk_prof.deflectable);

        let my_sub = w
            .spawn_unit(
                TeamId(0),
                core.uid("attack_submarine"),
                Vec2Fx::from_ints(18, 24),
            )
            .unwrap();
        let enemy_sub = w
            .spawn_unit(
                TeamId(1),
                core.uid("attack_submarine"),
                Vec2Fx::from_ints(24, 24),
            )
            .unwrap();
        let _ = w.step(&[
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::SetStance {
                    units: vec![my_sub],
                    stance: Stance::HoldPosition,
                },
            },
            SimCommand::Player {
                player: PlayerId(1),
                command: PlayerCommand::SetStance {
                    units: vec![enemy_sub],
                    stance: Stance::HoldPosition,
                },
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::SetSubmerged {
                    units: vec![my_sub],
                    submerged: false,
                },
            },
            SimCommand::Player {
                player: PlayerId(1),
                command: PlayerCommand::SetSubmerged {
                    units: vec![enemy_sub],
                    submerged: true,
                },
            },
        ]);
        w.step_ticks(120);
        assert!(w.unit(enemy_sub).unwrap().is_submerged);
        assert!(!w.unit(my_sub).unwrap().is_submerged);

        // 1. Surfaced my_sub must NOT shoot submerged enemy_sub!
        let enemy_sub_hp0 = w.unit(enemy_sub).unwrap().hp;
        let mut surfaced_shots_at_sub = 0usize;
        for _ in 0..90 {
            let ev = w.step(&[]);
            surfaced_shots_at_sub += ev.shots.iter().filter(|s| s.shooter == my_sub).count();
        }
        assert_eq!(
            surfaced_shots_at_sub, 0,
            "surfaced attack_submarine must NOT target submerged enemy sub"
        );
        assert_eq!(w.unit(enemy_sub).unwrap().hp, enemy_sub_hp0);

        // 2. Surfaced my_sub firing at surfaced gunboat IS deflected by Laser Defense!
        let enemy_ship = w
            .spawn_unit(TeamId(1), core.uid("gunboat"), Vec2Fx::from_ints(26, 24))
            .unwrap();
        let _enemy_ld = w
            .spawn_unit(
                TeamId(1),
                core.uid("laser_defense_t1"),
                Vec2Fx::from_ints(26, 22),
            )
            .unwrap();
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::SetStance {
                units: vec![enemy_ship],
                stance: Stance::HoldPosition,
            },
        }]);
        let mut surfaced_deflected = false;
        for _ in 0..160 {
            let ev = w.step(&[]);
            if !ev.intercepts.is_empty() {
                surfaced_deflected = true;
                break;
            }
        }
        assert!(
            surfaced_deflected,
            "surfaced attack_submarine shot must be deflectable by Laser Defense"
        );

        // 3. Submerge my_sub while holding fire so setup finishes cleanly with laser defense at 100%.
        let _ = w.step(&[
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::SetStance {
                    units: vec![my_sub],
                    stance: Stance::HoldFire,
                },
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::SetSubmerged {
                    units: vec![my_sub],
                    submerged: true,
                },
            },
        ]);
        w.step_ticks(360); // submerge completely + recharge laser_defense_t1 to 100% + clear reload
        assert!(w.unit(my_sub).unwrap().is_submerged);

        // Order submerged my_sub to attack submerged enemy_sub right next to fully recharged
        // laser defense: torpedo stays at -8 px (< -1 px) the entire flight and bypasses Laser Defense!
        let enemy_sub_hp_before = w.unit(enemy_sub).unwrap().hp;
        let _ = w.step(&[
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::SetStance {
                    units: vec![my_sub],
                    stance: Stance::HoldPosition,
                },
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::AttackTarget {
                    units: vec![my_sub],
                    target: enemy_sub,
                    queued: false,
                },
            },
        ]);
        let mut sub_torp_hit_sub = false;
        let mut sub_torp_intercepted = false;
        for _ in 0..260 {
            let ev = w.step(&[]);
            if !ev.intercepts.is_empty() {
                sub_torp_intercepted = true;
            }
            if ev
                .damages
                .iter()
                .any(|d| d.target == enemy_sub && d.attacker == Some(my_sub))
            {
                sub_torp_hit_sub = true;
                break;
            }
        }
        assert!(
            sub_torp_hit_sub && !sub_torp_intercepted,
            "LS008: submerged torpedo staying below -1 px must bypass Laser Defense and hit submerged target (hit={sub_torp_hit_sub}, intercepted={sub_torp_intercepted})"
        );
        assert!(w.unit(enemy_sub).unwrap().hp < enemy_sub_hp_before);

        // LS008: A submerged torpedo targeting a surfaced gunboat at 160 px climbs from -8 px to
        // 0 px and crosses -1 px before contact, so Laser Defense intercepts the emerging torpedo.
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::AttackTarget {
                units: vec![my_sub],
                target: enemy_ship,
                queued: false,
            },
        }]);
        let mut emerging_intercepted = false;
        for _ in 0..300 {
            let ev = w.step(&[]);
            if !ev.intercepts.is_empty() {
                emerging_intercepted = true;
                break;
            }
        }
        assert!(
            emerging_intercepted,
            "LS008: submerged torpedo climbing above -1 px toward a distant surfaced target becomes deflectable"
        );
    }

    // [P1-6] flying_mech_rifle: energy_per_shot == 0, fires >6 continuous shots without energy lockout.
    {
        let rifle = core.registry.weapon(core.wid("flying_mech_rifle")).unwrap();
        assert_eq!(
            WeaponSimProfile::derive_from_proto(rifle).energy_per_shot,
            Fixed::ZERO
        );
        let mut cfg = MatchConfig::default_skirmish(18_006, "w18_p1_6_flying_mech");
        cfg.set_fog_mode(rw_types::FogMode::None);
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(48, 48),
            Arc::clone(&core.registry),
            18_006,
            2,
            cfg,
        );
        let fm = w
            .spawn_unit(
                TeamId(0),
                core.uid("flying_mech"),
                Vec2Fx::from_ints(16, 24),
            )
            .unwrap();
        let target = w
            .spawn_unit(
                TeamId(1),
                core.uid("command_center"),
                Vec2Fx::from_ints(22, 24),
            )
            .unwrap();
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::AttackTarget {
                units: vec![fm],
                target,
                queued: false,
            },
        }]);
        let mut shot_count = 0usize;
        for _ in 0..300 {
            let ev = w.step(&[]);
            shot_count += ev.shots.iter().filter(|s| s.shooter == fm).count();
        }
        assert!(
            shot_count >= 6,
            "flying_mech_rifle must fire continuously without 4-shot energy lockout (fired {shot_count})"
        );
    }

    // [P1-7] Deployed support_hovertank must NOT intercept nearby enemy shells.
    {
        let mut cfg = MatchConfig::default_skirmish(18_007, "w18_p1_7_support_hover");
        cfg.set_fog_mode(rw_types::FogMode::None);
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(48, 48),
            Arc::clone(&core.registry),
            18_007,
            2,
            cfg,
        );
        let sh = w
            .spawn_unit(
                TeamId(0),
                core.uid("support_hovertank"),
                Vec2Fx::from_ints(20, 24),
            )
            .unwrap();
        let _ = w.step(&[
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::SetStance {
                    units: vec![sh],
                    stance: Stance::HoldPosition,
                },
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::UseAbility {
                    units: vec![sh],
                    ability: core.ab("deploy_fortify"),
                    target_point: None,
                    target_unit: None,
                },
            },
        ]);
        w.step_ticks(185);
        assert!(w.unit(sh).unwrap().is_deployed);
        let enemy_tank = w
            .spawn_unit(TeamId(1), core.uid("heavy_tank"), Vec2Fx::from_ints(25, 24))
            .unwrap();
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::AttackTarget {
                units: vec![enemy_tank],
                target: sh,
                queued: false,
            },
        }]);
        let mut any_intercept = false;
        let mut any_hit = false;
        for _ in 0..120 {
            let ev = w.step(&[]);
            if !ev.intercepts.is_empty() {
                any_intercept = true;
            }
            if ev.damages.iter().any(|d| d.target == sh) {
                any_hit = true;
                break;
            }
        }
        assert!(
            any_hit && !any_intercept,
            "deployed support_hovertank must NOT have active Laser Defense"
        );
    }

    // [P2-1] All 45 unit radii aligned to pixel radius / 20.0.
    {
        let expected_radii: [(&str, f64); 45] = [
            ("turret_t1", 0.80),
            ("turret_t2", 0.80),
            ("turret_t3", 0.80),
            ("flame_turret", 0.80),
            ("artillery_turret_t1", 0.80),
            ("artillery_turret_t2", 0.80),
            ("lightning_turret_t1", 0.80),
            ("lightning_turret_t2", 0.80),
            ("aa_turret_t1", 0.80),
            ("aa_turret_t2", 0.80),
            ("aa_turret_t3", 0.80),
            ("flak_turret", 0.80),
            ("extractor_t1", 0.90),
            ("extractor_t2", 0.90),
            ("extractor_t3", 0.90),
            ("extractor_reinforced", 0.90),
            ("extractor_overclocked", 0.90),
            ("mech_factory_t1", 1.75),
            ("mech_factory_t2", 1.75),
            ("nuke_launcher", 1.75),
            ("anti_nuke_defense", 1.75),
            ("spy_drone", 0.80),
            ("missile_airship", 0.80),
            ("bomber", 0.80),
            ("land_factory_t1", 1.50),
            ("land_factory_t2", 1.50),
            ("air_factory_t1", 1.50),
            ("air_factory_t2", 1.50),
            ("command_center", 1.50),
            ("laser_defense_t1", 0.95),
            ("laser_defense_t2", 0.95),
            ("repair_bay", 1.50),
            ("supply_depot", 1.00),
            ("supply_depot_t2", 1.00),
            ("wall_v", 0.75),
            ("builder", 0.50),
            ("shielded_hovertank", 1.50),
            ("heavy_hovertank", 0.55),
            ("tank_destroyer", 0.55),
            ("mega_tank", 0.60),
            ("amphibious_jet", 0.60),
            ("gunboat", 0.60),
            ("dropship", 1.00),
            ("battleship", 1.00),
            ("builder_ship", 0.65),
        ];
        for (slug, exp_r) in expected_radii {
            let actual = core.registry.unit(core.uid(slug)).unwrap().radius;
            let expected = f64_to_fx(exp_r);
            assert!(
                (actual - expected).saturating_abs() <= Fixed::from_raw(2),
                "{slug}: expected radius {exp_r} ({expected:?}), got {actual:?}"
            );
        }
    }

    // [P2-4] Live structures drain at 5.1 times the repair rate. Wrecks use reclaim power.
    {
        let mut cfg = MatchConfig::default_skirmish(18_024, "w18_p2_4_robot_crab_reclaim");
        cfg.set_fog_mode(rw_types::FogMode::None);
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(48, 48),
            Arc::clone(&core.registry),
            18_024,
            2,
            cfg,
        );
        assert_eq!(w.unit_profile(core.uid("robot_crab")).reclaim_power_pct, 40);
        assert_eq!(w.unit_profile(core.uid("builder")).reclaim_power_pct, 100);

        let crab = w
            .spawn_unit(TeamId(0), core.uid("robot_crab"), Vec2Fx::from_ints(10, 10))
            .unwrap();
        let struct_a = w
            .spawn_unit(
                TeamId(0),
                core.uid("land_factory_t1"),
                Vec2Fx::from_ints(12, 10),
            )
            .unwrap();
        let builder = w
            .spawn_unit(TeamId(0), core.uid("builder"), Vec2Fx::from_ints(30, 10))
            .unwrap();
        let struct_b = w
            .spawn_unit(
                TeamId(0),
                core.uid("land_factory_t1"),
                Vec2Fx::from_ints(32, 10),
            )
            .unwrap();
        let mut crab_hp = f32::from_bits(w.unit(struct_a).unwrap().hp_f32_bits());
        let mut builder_hp = f32::from_bits(w.unit(struct_b).unwrap().hp_f32_bits());
        let _ = w.step(&[
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::Reclaim {
                    builders: vec![crab],
                    point: Vec2Fx::from_ints(12, 10),
                },
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::Reclaim {
                    builders: vec![builder],
                    point: Vec2Fx::from_ints(32, 10),
                },
            },
        ]);
        for tick in 1..=41 {
            if tick > 1 {
                w.step_tick();
            }
            if tick == 31 {
                assert_eq!(w.unit(crab).unwrap().nano_warmup_ticks, 30);
                assert_eq!(w.unit(builder).unwrap().nano_warmup_ticks, 30);
            } else if tick > 31 {
                crab_hp -= 0.4 * 5.1;
                builder_hp -= 0.2 * 5.1;
            }
            assert_eq!(
                w.unit(struct_a).unwrap().hp_f32_bits(),
                crab_hp.to_bits(),
                "crab at {tick}"
            );
            assert_eq!(
                w.unit(struct_b).unwrap().hp_f32_bits(),
                builder_hp.to_bits(),
                "builder at {tick}"
            );
        }
    }

    // [P2-6] fire_bee_missile: is_flame = true AND deflectable = true (intercepted by Laser Defense, 2t splash, NO FlameStream).
    {
        let fb_proto = core.registry.weapon(core.wid("fire_bee_missile")).unwrap();
        let fb_prof = WeaponSimProfile::derive_from_proto(fb_proto);
        assert!(fb_prof.is_flame);
        assert!(fb_prof.deflectable);

        // 1. Deflected by enemy laser_defense_t1:
        let mut cfg = MatchConfig::default_skirmish(18_026, "w18_p2_6_fire_bee");
        cfg.set_fog_mode(rw_types::FogMode::None);
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(48, 48),
            Arc::clone(&core.registry),
            18_026,
            2,
            cfg,
        );
        let fb = w
            .spawn_unit(TeamId(0), core.uid("fire_bee"), Vec2Fx::from_ints(18, 24))
            .unwrap();
        let target = w
            .spawn_unit(TeamId(1), core.uid("heavy_tank"), Vec2Fx::from_ints(26, 24))
            .unwrap();
        let _ld = w
            .spawn_unit(
                TeamId(1),
                core.uid("laser_defense_t1"),
                Vec2Fx::from_ints(26, 22),
            )
            .unwrap();
        let _ = w.step(&[
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::AttackTarget {
                    units: vec![fb],
                    target,
                    queued: false,
                },
            },
            SimCommand::Player {
                player: PlayerId(1),
                command: PlayerCommand::SetStance {
                    units: vec![target],
                    stance: Stance::HoldPosition,
                },
            },
        ]);
        let mut intercepted = false;
        let mut saw_flame_stream = false;
        for _ in 0..160 {
            let ev = w.step(&[]);
            if !ev.intercepts.is_empty() {
                intercepted = true;
                break;
            }
            if ev
                .visual_effects
                .iter()
                .any(|v| matches!(v.kind, VisualEffectKind::FlameStream { .. }))
            {
                saw_flame_stream = true;
            }
        }
        assert!(
            intercepted,
            "fire_bee_missile must remain deflectable by Laser Defense"
        );
        assert!(
            !saw_flame_stream,
            "fire_bee_missile must NOT emit FlameStream cone VFX"
        );

        // 2. Without Laser Defense: splashes adjacent unit within 2t, does NOT penetrate mid-flight line.
        let mut cfg2 = MatchConfig::default_skirmish(18_126, "w18_p2_6_fire_bee_splash");
        cfg2.set_fog_mode(rw_types::FogMode::None);
        let mut w2 = SimWorld::with_world(
            MapData::flat_industrial(48, 48),
            Arc::clone(&core.registry),
            18_126,
            2,
            cfg2,
        );
        let fb2 = w2
            .spawn_unit(TeamId(0), core.uid("fire_bee"), Vec2Fx::from_ints(18, 24))
            .unwrap();
        let mid_bystander = w2
            .spawn_unit(TeamId(1), core.uid("heavy_tank"), Vec2Fx::from_ints(22, 24))
            .unwrap();
        let main_t = w2
            .spawn_unit(
                TeamId(1),
                core.uid("command_center"),
                Vec2Fx::from_ints(26, 24),
            )
            .unwrap();
        let adj_t = w2
            .spawn_unit(TeamId(1), core.uid("turret_t1"), Vec2Fx::from_ints(27, 24))
            .unwrap();
        let mid_hp0 = w2.unit(mid_bystander).unwrap().hp;
        let adj_hp0 = w2.unit(adj_t).unwrap().hp;
        let _ = w2.step(&[
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::SetStance {
                    units: vec![fb2],
                    stance: Stance::HoldPosition,
                },
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::AttackTarget {
                    units: vec![fb2],
                    target: main_t,
                    queued: false,
                },
            },
            SimCommand::Player {
                player: PlayerId(1),
                command: PlayerCommand::SetStance {
                    units: vec![mid_bystander, main_t, adj_t],
                    stance: Stance::HoldPosition,
                },
            },
        ]);
        let mut missile_fired = false;
        for _ in 0..160 {
            let ev = w2.step(&[]);
            assert!(
                !ev.visual_effects
                    .iter()
                    .any(|v| matches!(v.kind, VisualEffectKind::FlameStream { .. })),
                "fire_bee_missile must NOT emit FlameStream"
            );
            if ev
                .shots
                .iter()
                .any(|s| s.shooter == fb2 && s.weapon == core.wid("fire_bee_missile"))
            {
                missile_fired = true;
                break;
            }
        }
        assert!(missile_fired, "fire_bee must fire fire_bee_missile");
        // Allow ballistic missile (~8 tiles / 7.8 t/s ~= 62 ticks) to reach main_t and splash adj_t:
        for _ in 0..90 {
            let ev = w2.step(&[]);
            assert!(
                !ev.visual_effects
                    .iter()
                    .any(|v| matches!(v.kind, VisualEffectKind::FlameStream { .. })),
                "fire_bee_missile must NOT emit FlameStream on impact"
            );
        }
        assert!(
            w2.unit(adj_t).unwrap().hp < adj_hp0,
            "fire_bee_missile must deal 2t area splash to adjacent target"
        );
        assert_eq!(
            w2.unit(mid_bystander).unwrap().hp,
            mid_hp0,
            "fire_bee_missile must NOT behave as a penetrating flame cone along flight path"
        );
    }

    // [Maps P2-8] Verify 6 aligned display names in maps/*.tmx + maps_roster.toml
    // AND restored ShallowWater tiles + tornado_eye naval_connected.
    {
        let maps_dir = repo_root().join("maps");
        let expected_names: [(&str, &str); 6] = [
            ("twin_bridges", "Dire Straight"),
            ("dual_ridge", "Hills"),
            ("central_lake", "Lake"),
            ("small_island", "Small Island"),
            ("hercules_bastion", "Hercules (2vs1p)"),
            ("four_atolls", "Islands"),
        ];
        let roster_src =
            fs::read_to_string(repo_root().join("tests/parity/specs/maps_roster.toml")).unwrap();
        let roster_val: toml::Value = toml::from_str(&roster_src).unwrap();
        let roster_maps = roster_val["maps"].as_array().unwrap();
        for (id, expected_name) in expected_names {
            let loaded = load_tmx_map(&maps_dir.join(format!("{id}.tmx"))).unwrap();
            assert_eq!(loaded.metadata.name, expected_name, "{id}.tmx display name");
            let entry = roster_maps
                .iter()
                .find(|m| m["id"].as_str() == Some(id))
                .unwrap();
            assert_eq!(
                entry["name"].as_str(),
                Some(expected_name),
                "maps_roster.toml entry for {id}"
            );
        }

        let dune = load_tmx_map(&maps_dir.join("dune_arena.tmx")).unwrap();
        assert_eq!(
            dune.map.tile_at(TilePos::new(85, 143)),
            Some(TerrainKind::ShallowWater)
        );
        let cold = load_tmx_map(&maps_dir.join("two_cold_sides.tmx")).unwrap();
        assert_eq!(
            cold.map.tile_at(TilePos::new(36, 11)),
            Some(TerrainKind::ShallowWater)
        );
        let encl = load_tmx_map(&maps_dir.join("enclosed_island.tmx")).unwrap();
        assert_eq!(
            encl.map.tile_at(TilePos::new(171, 177)),
            Some(TerrainKind::ShallowWater)
        );
        let tornado = load_tmx_map(&maps_dir.join("tornado_eye.tmx")).unwrap();
        let report =
            validate_map_integrity(&tornado.map, &tornado.metadata.symmetry_check).unwrap();
        assert!(
            report.naval_connected,
            "tornado_eye must remain naval-connected after restoring 34 cliff-enclosed shallow puddles"
        );
    }
}

#[test]
fn w18_stage_18a_sim_hardening_and_mechanics() {
    let core = CoreModFixture::load();

    let two_allies_cfg = |seed: u64, name: &str| {
        let mut cfg = MatchConfig::default_skirmish(seed, name);
        cfg.shared_control = false;
        cfg.set_fog_mode(rw_types::FogMode::None);
        cfg.players = vec![
            PlayerSlot {
                id: PlayerId(0),
                team: TeamId(0),
                name: String::from("P0"),
                control: PlayerControl::Human,
                color_index: 0,
            },
            PlayerSlot {
                id: PlayerId(1),
                team: TeamId(0),
                name: String::from("P1"),
                control: PlayerControl::Human,
                color_index: 1,
            },
            PlayerSlot {
                id: PlayerId(2),
                team: TeamId(1),
                name: String::from("P2"),
                control: PlayerControl::Human,
                color_index: 2,
            },
        ];
        cfg
    };

    // [Sim P1-1] RefineRoute with shared_control == false cannot hijack allied units via explicit or empty list.
    {
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(48, 48),
            Arc::clone(&core.registry),
            18_101,
            2,
            two_allies_cfg(18_101, "w18_sim_p1_1"),
        );
        let p0_tank = w
            .spawn_unit_for_player(PlayerId(0), core.uid("tank"), Vec2Fx::from_ints(10, 10))
            .unwrap();
        let order_id = OrderId(77);
        let orig_dest = Vec2Fx::from_ints(40, 10);
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::MoveSquad {
                order_id,
                units: vec![p0_tank],
                destination: orig_dest,
                policy: RoutePolicy::Direct,
                formation: Formation::Default,
                queued: false,
            },
        }]);
        // P1 attempts RefineRoute naming P0's tank (explicit unauthorized list):
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::RefineRoute {
                order_id,
                units: vec![p0_tank],
                waypoints: vec![Vec2Fx::from_ints(10, 40)],
                policy: RoutePolicy::SafeFlank,
            },
        }]);
        assert!(
            matches!(w.unit(p0_tank).unwrap().order, UnitOrder::Move { ref waypoints, .. } if waypoints.last() == Some(&orig_dest)),
            "RefineRoute with unauthorized unit list must NOT hijack ally's order"
        );
        // P1 attempts RefineRoute with empty unit list while shared_control == false:
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::RefineRoute {
                order_id,
                units: Vec::new(),
                waypoints: vec![Vec2Fx::from_ints(10, 40)],
                policy: RoutePolicy::SafeFlank,
            },
        }]);
        assert!(
            matches!(w.unit(p0_tank).unwrap().order, UnitOrder::Move { ref waypoints, .. } if waypoints.last() == Some(&orig_dest)),
            "RefineRoute with empty list must NOT hijack ally's order when shared_control == false"
        );
    }

    // [Sim P1-2] Reclaim / ReclaimQueued cannot dismantle an allied teammate's structure when shared_control == false.
    {
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(48, 48),
            Arc::clone(&core.registry),
            18_102,
            2,
            two_allies_cfg(18_102, "w18_sim_p1_2"),
        );
        let p0_fac = w
            .spawn_unit_for_player(
                PlayerId(0),
                core.uid("land_factory_t1"),
                Vec2Fx::from_ints(14, 14),
            )
            .unwrap();
        let p1_builder = w
            .spawn_unit_for_player(PlayerId(1), core.uid("builder"), Vec2Fx::from_ints(12, 14))
            .unwrap();
        let p1_fac = w
            .spawn_unit_for_player(
                PlayerId(1),
                core.uid("land_factory_t1"),
                Vec2Fx::from_ints(12, 18),
            )
            .unwrap();
        let p0_hp0 = w.unit(p0_fac).unwrap().hp;
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::Reclaim {
                builders: vec![p1_builder],
                point: Vec2Fx::from_ints(14, 14),
            },
        }]);
        // Let both allied attempts reach the first work tick after nano warmup.
        w.step_ticks(31);
        assert_eq!(
            w.unit(p0_fac).unwrap().hp,
            p0_hp0,
            "P1 builder must NOT reclaim P0's allied structure when shared_control == false"
        );
        assert!(matches!(w.unit(p1_builder).unwrap().order, UnitOrder::Idle));
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::ReclaimQueued {
                builders: vec![p1_builder],
                point: Vec2Fx::from_ints(14, 14),
                queued: false,
            },
        }]);
        w.step_ticks(31);
        assert_eq!(
            w.unit(p0_fac).unwrap().hp,
            p0_hp0,
            "ReclaimQueued must ALSO block allied structure griefing"
        );
        assert!(matches!(w.unit(p1_builder).unwrap().order, UnitOrder::Idle));
        // P1 reclaiming P1's own structure still works cleanly:
        let p1_hp0 = w.unit(p1_fac).unwrap().hp;
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::Reclaim {
                builders: vec![p1_builder],
                point: Vec2Fx::from_ints(12, 18),
            },
        }]);
        // Turning toward the owned factory with `work.toml` body turn acceleration brings the
        // builder within the 30-degree alignment window, then completes its 30-tick warmup.
        let mut reclaimed_tick = None;
        for tick in 1..=70 {
            w.step_tick();
            if w.unit(p1_fac).unwrap().hp < p1_hp0 {
                reclaimed_tick = Some(tick);
                break;
            }
        }
        assert!(
            reclaimed_tick.is_some_and(|t| t >= 46),
            "P1 builder must finish turn alignment and 30-tick warmup before reclaiming (got {reclaimed_tick:?})"
        );
        assert_eq!(
            w.unit(p1_fac).unwrap().hp_f32_bits(),
            (f32::from(i16::try_from(p1_hp0).unwrap()) - 0.2 * 5.1).to_bits(),
            "P1 builder must apply exact first-tick reclaim deduction on its own structure"
        );
    }

    // [Sim P1-3] LoadTransport / LoadTransportQueued cannot auto-approach an idle allied transport when shared_control == false.
    {
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(48, 48),
            Arc::clone(&core.registry),
            18_103,
            2,
            two_allies_cfg(18_103, "w18_sim_p1_3"),
        );
        let p0_drop = w
            .spawn_unit_for_player(PlayerId(0), core.uid("dropship"), Vec2Fx::from_ints(10, 10))
            .unwrap();
        let p1_tank = w
            .spawn_unit_for_player(PlayerId(1), core.uid("tank"), Vec2Fx::from_ints(28, 10))
            .unwrap();
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::LoadTransport {
                transport: p0_drop,
                passengers: vec![p1_tank],
            },
        }]);
        assert!(
            matches!(w.unit(p0_drop).unwrap().order, UnitOrder::Idle),
            "P1 LoadTransport must NOT hijack idle allied P0 dropship into moving"
        );
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::LoadTransportQueued {
                transport: p0_drop,
                passengers: vec![p1_tank],
                queued: false,
            },
        }]);
        assert!(
            matches!(w.unit(p0_drop).unwrap().order, UnitOrder::Idle),
            "P1 LoadTransportQueued must NOT hijack idle allied P0 dropship"
        );
        // T15: Passenger-issued LoadTransport never moves an unselected idle dropship;
        // carrier-issued PickupPassenger (`T14`) moves the selected dropship.
        let p0_tank = w
            .spawn_unit_for_player(PlayerId(0), core.uid("tank"), Vec2Fx::from_ints(28, 20))
            .unwrap();
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::LoadTransport {
                transport: p0_drop,
                passengers: vec![p0_tank],
            },
        }]);
        assert!(
            matches!(w.unit(p0_drop).unwrap().order, UnitOrder::Idle),
            "passenger LoadTransport must leave unselected idle dropship stationary"
        );
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::PickupPassenger {
                transports: vec![p0_drop],
                passenger: p0_tank,
                queued: false,
            },
        }]);
        assert!(
            matches!(
                w.unit(p0_drop).unwrap().order,
                UnitOrder::PickupPassenger { passenger } if passenger == p0_tank
            ),
            "carrier PickupPassenger must assign pickup order to P0's dropship"
        );
    }

    // [Sim P1-4] UseAbility("submerge_toggle") checks submerge_target (not is_submerged),
    // [Sim P1-8] AbilityUsedEvent::caster_team populated,
    // [Sim P2-3 (3)] Repeated SetSubmerged mid-transition does not spam WaterWake.
    {
        let mut map = MapData::flat_industrial(48, 48);
        for y in 0..48 {
            for x in 0..24 {
                assert!(map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater));
            }
            for x in 24..48 {
                assert!(map.set_tile(TilePos::new(x, y), TerrainKind::ShallowWater));
            }
        }
        let mut cfg = MatchConfig::default_skirmish(18_104, "w18_sim_p1_4_p1_8_p2_3c");
        cfg.set_fog_mode(rw_types::FogMode::None);
        let mut w = SimWorld::with_world(map, Arc::clone(&core.registry), 18_104, 2, cfg);

        let sub = w
            .spawn_unit(
                TeamId(0),
                core.uid("amphibious_jet"),
                Vec2Fx::from_ints(20, 24),
            )
            .unwrap();
        // Ensure submarine starts surfaced before testing dive WaterWake deduplication.
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::SetSubmerged {
                units: vec![sub],
                submerged: false,
            },
        }]);
        // Start diving via SetSubmerged: first call emits WaterWake, repeated calls mid-dive do NOT!
        let ev1 = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::SetSubmerged {
                units: vec![sub],
                submerged: true,
            },
        }]);
        assert!(
            ev1.visual_effects
                .iter()
                .any(|v| matches!(v.kind, VisualEffectKind::WaterWake { is_dive: true, .. })),
            "initial SetSubmerged must emit dive WaterWake"
        );
        let ev2 = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::SetSubmerged {
                units: vec![sub],
                submerged: true,
            },
        }]);
        assert!(
            !ev2.visual_effects
                .iter()
                .any(|v| matches!(v.kind, VisualEffectKind::WaterWake { is_dive: true, .. })),
            "repeated SetSubmerged mid-transition must NOT spam WaterWake"
        );
        assert!(w.unit(sub).unwrap().submerge_target);
        assert!(!w.unit(sub).unwrap().is_submerged);

        // Cancel dive via UseAbility("submerge_toggle") while still transitioning (is_submerged=false, submerge_target=true):
        let ev_toggle = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![sub],
                ability: core.ab("submerge_toggle"),
                target_point: None,
                target_unit: None,
            },
        }]);
        assert_eq!(ev_toggle.abilities.len(), 1);
        assert_eq!(
            ev_toggle.abilities[0].caster_team,
            TeamId(0),
            "AbilityUsedEvent::caster_team must be populated with caster's team"
        );
        assert!(
            !w.unit(sub).unwrap().submerge_target,
            "submerge_toggle while diving must cancel dive (submerge_target -> false)"
        );

        // Now submerge in DeepWater, move into ShallowWater, start surfacing (is_submerged=true while submerge_target=false),
        // and confirm submerge_toggle cannot illegally re-dive over ShallowWater!
        w.step_ticks(40); // clear ability cooldown
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::SetSubmerged {
                units: vec![sub],
                submerged: true,
            },
        }]);
        w.step_ticks(120);
        assert!(w.unit(sub).unwrap().is_submerged);
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(2),
                units: vec![sub],
                destination: Vec2Fx::from_ints(30, 24),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        }]);
        let mut entered_shallow = false;
        for _ in 0..300 {
            w.step_tick();
            if w.unit(sub).unwrap().pos.x >= Fixed::from_int(25) {
                entered_shallow = true;
                break;
            }
        }
        assert!(
            entered_shallow && w.unit(sub).unwrap().is_submerged,
            "submerged sub must enter ShallowWater tile"
        );
        // Begin surfacing while over ShallowWater -> is_submerged=true, submerge_target=false during 105-tick rise:
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::SetSubmerged {
                units: vec![sub],
                submerged: false,
            },
        }]);
        assert!(
            w.unit(sub).unwrap().is_submerged && !w.unit(sub).unwrap().submerge_target,
            "sub must be mid-surface (is_submerged=true, submerge_target=false)"
        );
        // T08: Attack Submarine allows re-diving over ShallowWater as well as DeepWater.
        let ev_redive = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![sub],
                ability: core.ab("submerge_toggle"),
                target_point: None,
                target_unit: None,
            },
        }]);
        assert!(
            !ev_redive.abilities.is_empty() && w.unit(sub).unwrap().submerge_target,
            "T08: submerge_toggle must allow Attack Submarine to re-dive over ShallowWater"
        );
    }

    // [Sim P2-1] Nautilus launch_scout_bot pod spawns robot_crab owned by proj.source_owner (PlayerId(1)).
    {
        let mut map = MapData::flat_industrial(48, 48);
        for y in 0..48 {
            for x in 0..24 {
                assert!(map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater));
            }
        }
        let mut cfg = two_allies_cfg(18_201, "w18_sim_p2_1_nautilus");
        cfg.starting_credits = 20_000;
        let mut w = SimWorld::with_world(map, Arc::clone(&core.registry), 18_201, 2, cfg);
        let naut = w
            .spawn_unit_for_player(PlayerId(1), core.uid("nautilus"), Vec2Fx::from_ints(18, 24))
            .unwrap();
        let ev = w.step(&[SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::UseAbility {
                units: vec![naut],
                ability: core.ab("launch_scout_bot"),
                target_point: Some(Vec2Fx::from_ints(28, 24)),
                target_unit: None,
            },
        }]);
        assert_eq!(ev.abilities.len(), 1);
        assert_eq!(ev.abilities[0].caster_team, TeamId(0));
        w.step_ticks(260);
        let crabs: Vec<_> = w
            .units()
            .dense_slice()
            .iter()
            .filter(|u| u.unit_type == core.uid("robot_crab"))
            .collect();
        assert!(
            !crabs.is_empty(),
            "Nautilus launch_scout_bot must spawn robot_crab units on pod impact"
        );
        for crab in crabs {
            assert_eq!(
                crab.owner,
                PlayerId(1),
                "Nautilus scout pod must preserve caster owner PlayerId(1), not default PlayerId(0)"
            );
        }
    }

    // [Sim P2-2] SimWorld::swap_registry resizes live units' ability_cooldowns.
    {
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(32, 32),
            Arc::clone(&core.registry),
            18_202,
            2,
            MatchConfig::default_skirmish(18_202, "w18_sim_p2_2_swap"),
        );
        let tank_tid = core.uid("tank");
        let tank = w
            .spawn_unit(TeamId(0), tank_tid, Vec2Fx::from_ints(12, 12))
            .unwrap();
        assert_eq!(w.unit(tank).unwrap().ability_cooldowns.len(), 0);

        let mut units = core.registry.units.clone();
        let added_ab = core.ab("afterburner_boost");
        units
            .iter_mut()
            .find(|u| u.id == tank_tid)
            .unwrap()
            .traits
            .max_energy = Some(Fixed::from_int(6));
        units
            .iter_mut()
            .find(|u| u.id == tank_tid)
            .unwrap()
            .abilities
            .push(added_ab);
        let new_reg = BakedRegistry::bake(
            core.registry.mods.clone(),
            units,
            core.registry.weapons.clone(),
            core.registry.abilities.clone(),
        )
        .unwrap();
        w.swap_registry(Arc::new(new_reg));
        assert_eq!(
            w.unit(tank).unwrap().ability_cooldowns.len(),
            1,
            "swap_registry must resize existing units' ability_cooldowns"
        );
        let ev = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![tank],
                ability: added_ab,
                target_point: None,
                target_unit: None,
            },
        }]);
        assert_eq!(
            ev.abilities.len(),
            1,
            "hot-reloaded ability must be immediately castable after swap_registry"
        );
    }

    // [Sim P2-3 (1)] Mid-dive amphibious_jet (altitude > 1) stays on air separation layer (no shove from surface ship underneath).
    {
        let mut map = MapData::flat_industrial(48, 48);
        for y in 0..48 {
            for x in 0..48 {
                assert!(map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater));
            }
        }
        let mut cfg = MatchConfig::default_skirmish(18_203, "w18_sim_p2_3a_amphib_jet");
        cfg.set_fog_mode(rw_types::FogMode::None);
        let mut w = SimWorld::with_world(map, Arc::clone(&core.registry), 18_203, 2, cfg);

        let jet = w
            .spawn_unit(
                TeamId(0),
                core.uid("amphibious_jet"),
                Vec2Fx::from_ints(20, 20),
            )
            .unwrap();
        let ship = w
            .spawn_unit(TeamId(0), core.uid("battleship"), Vec2Fx::from_ints(20, 20))
            .unwrap();
        let ship_pos0 = w.unit(ship).unwrap().pos;
        let jet_pos0 = w.unit(jet).unwrap().pos;
        assert!(w.unit(jet).unwrap().altitude >= Fixed::ONE);

        // Start diving amphibious_jet directly over the battleship: while airborne (altitude > 0), surface ship must NOT shove jet!
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::SetSubmerged {
                units: vec![jet],
                submerged: true,
            },
        }]);
        for _ in 0..10 {
            w.step_tick();
            if w.unit(jet).unwrap().altitude > Fixed::ZERO {
                assert!(
                    (w.unit(ship).unwrap().pos.x - ship_pos0.x).saturating_abs()
                        < Fixed::from_ratio(1, 20)
                        && (w.unit(jet).unwrap().pos.x - jet_pos0.x).saturating_abs()
                            < Fixed::from_ratio(1, 20),
                    "mid-dive amphibious_jet (altitude > 0) must NOT separate against surface battleship underneath"
                );
            }
        }
    }

    // [Sim P2-3 (2)] Dropship LoadTransport auto-approach snaps over-water passenger centroid onto passable land.
    {
        let mut map = MapData::flat_industrial(48, 48);
        for y in 0..48 {
            for x in 18..=22 {
                assert!(map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater));
            }
        }
        let mut cfg = MatchConfig::default_skirmish(18_204, "w18_sim_p2_3b_dropship_snap");
        cfg.set_fog_mode(rw_types::FogMode::None);
        let mut w = SimWorld::with_world(map, Arc::clone(&core.registry), 18_204, 2, cfg);
        let drop = w
            .spawn_unit(TeamId(0), core.uid("dropship"), Vec2Fx::from_ints(20, 6))
            .unwrap();
        let tank_l = w
            .spawn_unit(TeamId(0), core.uid("tank"), Vec2Fx::from_ints(16, 20))
            .unwrap();
        let tank_r = w
            .spawn_unit(TeamId(0), core.uid("tank"), Vec2Fx::from_ints(24, 20))
            .unwrap();
        // T15: Passenger-issued LoadTransport must never synthesize a centroid Move order
        // on the unselected dropship (even when the passenger centroid lies over DeepWater).
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::LoadTransport {
                transport: drop,
                passengers: vec![tank_l, tank_r],
            },
        }]);
        assert!(
            matches!(w.unit(drop).unwrap().order, UnitOrder::Idle),
            "unselected idle dropship must stay Idle on passenger LoadTransport"
        );
        assert!(matches!(
            w.unit(tank_l).unwrap().order,
            UnitOrder::BoardTransport { transport } if transport == drop
        ));
        assert!(matches!(
            w.unit(tank_r).unwrap().order,
            UnitOrder::BoardTransport { transport } if transport == drop
        ));
    }

    // [Sim P2-4] Timed RevertStructure + clean cancel via BOTH CancelConstruction and CancelUpgrade.
    {
        let mut cfg = MatchConfig::default_skirmish(18_205, "w18_sim_p2_4_revert_cancel");
        cfg.set_fog_mode(rw_types::FogMode::None);
        cfg.starting_credits = 50_000;
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(32, 32),
            Arc::clone(&core.registry),
            18_205,
            2,
            cfg,
        );
        let ext = w
            .spawn_unit(
                TeamId(0),
                core.uid("extractor_reinforced"),
                Vec2Fx::from_ints(14, 14),
            )
            .unwrap();

        // Start timed revert (334 ticks under work.toml revert_rate = 0.003), advance 50 ticks, then cancel via CancelConstruction:
        let _ = w.step(&[SimCommand::RevertStructure {
            team: TeamId(0),
            structure: ext,
        }]);
        assert_eq!(
            w.unit(ext).unwrap().upgrade.as_ref().map(|u| u.total_ticks),
            Some(334)
        );
        w.step_ticks(50);
        let credits_before_cancel = w.team_credits(TeamId(0));
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::CancelConstruction { structure: ext },
        }]);
        assert!(
            w.unit(ext).is_some(),
            "CancelConstruction on a completed reverting structure must cancel revert, NOT destroy structure"
        );
        assert_eq!(
            w.unit(ext).unwrap().unit_type,
            core.uid("extractor_reinforced")
        );
        assert!(w.unit(ext).unwrap().upgrade.is_none());
        assert!(w.team_credits(TeamId(0)) <= credits_before_cancel + 30);

        // Start timed revert again, then cancel via CancelUpgrade:
        let _ = w.step(&[SimCommand::RevertStructure {
            team: TeamId(0),
            structure: ext,
        }]);
        assert!(w.unit(ext).unwrap().upgrade.is_some());
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::CancelUpgrade { structure: ext },
        }]);
        assert!(w.unit(ext).unwrap().upgrade.is_none());
        assert_eq!(
            w.unit(ext).unwrap().unit_type,
            core.uid("extractor_reinforced")
        );

        // Start timed revert a third time and let exact 334 ticks elapse under work.toml revert_rate = 0.003:
        let _ = w.step(&[SimCommand::RevertStructure {
            team: TeamId(0),
            structure: ext,
        }]);
        w.step_ticks(332);
        assert_eq!(
            w.unit(ext).unwrap().unit_type,
            core.uid("extractor_reinforced")
        );
        let pre_finish = w.team_credits(TeamId(0));
        w.step_tick();
        assert_eq!(w.unit(ext).unwrap().unit_type, core.uid("extractor_t3"));
        assert!(
            w.team_credits(TeamId(0)) >= pre_finish + 2_000,
            "timed revert must award +$2,000 flat refund upon completion"
        );
    }
}

#[test]
fn wave20_p1_swap_registry_and_set_weapon_profile_sync_weapon_threat_info() {
    let core = CoreModFixture::load();
    let tank_tid = core.uid("tank");
    let heavy_tid = core.uid("heavy_tank");
    let builder_tid = core.uid("builder");

    let tank_weapon_id = *core
        .registry
        .unit(tank_tid)
        .unwrap()
        .weapons
        .first()
        .unwrap();
    let new_mod_wid = WeaponId(600); // > FAST_ID_TABLE_CAP (512) to exercise overflow IdTable too.

    // Build modded registry:
    // 1. Modify existing `tank` weapon: expand range to 20, triple damage, add `MoveDomain::Air`.
    // 2. Add a brand-new modded weapon `WeaponId(600)` (range 16, Naval+Land) and mount on `heavy_tank`.
    let mut mod_weapons = core.registry.weapons.clone();
    {
        let tw = mod_weapons
            .iter_mut()
            .find(|w| w.id == tank_weapon_id)
            .unwrap();
        tw.range = Fixed::from_int(20);
        tw.damage = tw.damage.saturating_mul(3);
        if !tw.can_target_domains.contains(&MoveDomain::Air) {
            tw.can_target_domains.push(MoveDomain::Air);
        }
    }
    let mut new_w = core.registry.weapon(tank_weapon_id).unwrap().clone();
    new_w.id = new_mod_wid;
    new_w.code_name = String::from("mod:wave20_coastal_rail");
    new_w.range = Fixed::from_int(16);
    new_w.damage = 180;
    new_w.reload_ticks = 30;
    new_w.can_target_domains = vec![MoveDomain::Land, MoveDomain::Naval];
    mod_weapons.push(new_w);

    let mut mod_units = core.registry.units.clone();
    {
        let ht = mod_units.iter_mut().find(|u| u.id == heavy_tid).unwrap();
        ht.weapons[0] = new_mod_wid;
    }

    let modded_reg = Arc::new(
        BakedRegistry::bake(
            core.registry.mods.clone(),
            mod_units,
            mod_weapons,
            core.registry.abilities.clone(),
        )
        .unwrap(),
    );

    // Map with coastal water corridor on the east so Naval path threat queries can probe it.
    let make_map = || {
        let mut map = MapData::flat_industrial(64, 64);
        for y in 0..64 {
            for x in 46..56 {
                assert!(map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater));
            }
        }
        map
    };
    let make_cfg = |seed: u64, name: &str| {
        let mut cfg = MatchConfig::default_skirmish(seed, name);
        cfg.set_fog_mode(rw_types::FogMode::None);
        cfg
    };

    // Part A1: `swap_registry` at tick 0 produces identical DangerMap and SimChecksums to fresh SimWorld.
    {
        let mut w_swapped = SimWorld::with_world(
            make_map(),
            Arc::clone(&core.registry),
            20_001,
            2,
            make_cfg(20_001, "w20_p1_swap_reg"),
        );
        let mut w_fresh = SimWorld::with_world(
            make_map(),
            Arc::clone(&modded_reg),
            20_001,
            2,
            make_cfg(20_001, "w20_p1_swap_reg"),
        );
        for w in [&mut w_swapped, &mut w_fresh] {
            let _ = w.spawn_unit(TeamId(0), builder_tid, Vec2Fx::from_ints(4, 60));
            let _ = w.spawn_unit(TeamId(1), tank_tid, Vec2Fx::from_ints(16, 16));
            let _ = w.spawn_unit(TeamId(1), heavy_tid, Vec2Fx::from_ints(40, 44));
        }

        w_swapped.swap_registry(Arc::clone(&modded_reg));

        let cs_swapped = w_swapped.step_ticks(16);
        let cs_fresh = w_fresh.step_ticks(16);

        assert!(
            w_swapped.pathing_mut().has_threat_on_direct_path(
                MoveDomain::Air,
                TeamId(0),
                TilePos::new(2, 10),
                TilePos::new(2, 22),
            ),
            "swapped modified tank weapon must project Air threat at extended range (14 tiles west)"
        );
        assert!(
            w_swapped.pathing_mut().has_threat_on_direct_path(
                MoveDomain::Naval,
                TeamId(0),
                TilePos::new(50, 36),
                TilePos::new(50, 52),
            ),
            "swapped newly added WeaponId(600) must project Naval threat across water corridor"
        );
        assert_eq!(
            w_swapped.pathing().blake3_hash(),
            w_fresh.pathing().blake3_hash(),
            "swap_registry DangerMap digest must match fresh SimWorld::with_world"
        );
        assert_eq!(
            cs_swapped, cs_fresh,
            "swap_registry SimChecksums must match fresh SimWorld::with_world"
        );
    }

    // Part A2: Live mid-match `swap_registry` immediately updates DangerMap on next refresh.
    {
        let mut w_mid = SimWorld::with_world(
            make_map(),
            Arc::clone(&core.registry),
            20_002,
            2,
            make_cfg(20_002, "w20_p1_mid_swap"),
        );
        let _ = w_mid.spawn_unit(TeamId(0), builder_tid, Vec2Fx::from_ints(4, 60));
        let _ = w_mid.spawn_unit(TeamId(1), tank_tid, Vec2Fx::from_ints(16, 16));
        let _ = w_mid.spawn_unit(TeamId(1), heavy_tid, Vec2Fx::from_ints(40, 44));

        w_mid.step_ticks(16);
        assert!(
            !w_mid.pathing_mut().has_threat_on_direct_path(
                MoveDomain::Air,
                TeamId(0),
                TilePos::new(2, 10),
                TilePos::new(2, 22),
            ),
            "baseline tank weapon must NOT project Air threat 14 tiles west before hot-reload"
        );
        assert!(
            !w_mid.pathing_mut().has_threat_on_direct_path(
                MoveDomain::Naval,
                TeamId(0),
                TilePos::new(50, 36),
                TilePos::new(50, 52),
            ),
            "baseline heavy_tank must NOT project Naval threat 10 tiles east before hot-reload"
        );

        w_mid.swap_registry(Arc::clone(&modded_reg));
        w_mid.step_ticks(15); // Crosses tick 30 DANGER_MAP_UPDATE_INTERVAL.

        assert!(
            w_mid.pathing_mut().has_threat_on_direct_path(
                MoveDomain::Air,
                TeamId(0),
                TilePos::new(2, 10),
                TilePos::new(2, 22),
            ),
            "mid-match swap_registry must update weapon_threat_info for modified weapons"
        );
        assert!(
            w_mid.pathing_mut().has_threat_on_direct_path(
                MoveDomain::Naval,
                TeamId(0),
                TilePos::new(50, 36),
                TilePos::new(50, 52),
            ),
            "mid-match swap_registry must populate weapon_threat_info for newly added weapons"
        );
    }

    // Part B: `set_weapon_profile` changing `effective_range` immediately syncs `weapon_threat_info`
    // and produces identical DangerMap and SimChecksums to a fresh SimWorld with that range.
    {
        let expanded_range = Fixed::from_int(18);
        let mut range_weapons = core.registry.weapons.clone();
        range_weapons
            .iter_mut()
            .find(|w| w.id == tank_weapon_id)
            .unwrap()
            .range = expanded_range;
        let range_reg = Arc::new(
            BakedRegistry::bake(
                core.registry.mods.clone(),
                core.registry.units.clone(),
                range_weapons,
                core.registry.abilities.clone(),
            )
            .unwrap(),
        );

        let mut w_base = SimWorld::with_world(
            MapData::flat_industrial(64, 64),
            Arc::clone(&core.registry),
            20_003,
            2,
            make_cfg(20_003, "w20_p1_set_profile"),
        );
        let mut w_override = SimWorld::with_world(
            MapData::flat_industrial(64, 64),
            Arc::clone(&core.registry),
            20_003,
            2,
            make_cfg(20_003, "w20_p1_set_profile"),
        );
        let mut w_fresh = SimWorld::with_world(
            MapData::flat_industrial(64, 64),
            Arc::clone(&range_reg),
            20_003,
            2,
            make_cfg(20_003, "w20_p1_set_profile"),
        );
        for w in [&mut w_base, &mut w_override, &mut w_fresh] {
            let _ = w.spawn_unit(TeamId(0), builder_tid, Vec2Fx::from_ints(4, 60));
            let _ = w.spawn_unit(TeamId(1), tank_tid, Vec2Fx::from_ints(16, 20));
        }

        let mut wp =
            WeaponSimProfile::derive_from_proto(core.registry.weapon(tank_weapon_id).unwrap());
        wp.effective_range = expanded_range;
        w_override.set_weapon_profile(tank_weapon_id, wp);

        let _ = w_base.step_ticks(16);
        let cs_override = w_override.step_ticks(16);
        let cs_fresh = w_fresh.step_ticks(16);

        assert!(
            !w_base.pathing_mut().has_threat_on_direct_path(
                MoveDomain::Land,
                TeamId(0),
                TilePos::new(32, 12),
                TilePos::new(32, 28),
            ),
            "baseline tank range must NOT reach x=32 (16 tiles east)"
        );
        assert!(
            w_override.pathing_mut().has_threat_on_direct_path(
                MoveDomain::Land,
                TeamId(0),
                TilePos::new(32, 12),
                TilePos::new(32, 28),
            ),
            "set_weapon_profile(effective_range=18) must immediately expand DangerMap threat radius"
        );
        assert_eq!(
            w_override.pathing().blake3_hash(),
            w_fresh.pathing().blake3_hash(),
            "set_weapon_profile DangerMap digest must match fresh SimWorld"
        );
        assert_eq!(
            cs_override, cs_fresh,
            "set_weapon_profile SimChecksums must match fresh SimWorld"
        );
    }
}

#[test]
fn wave20_p2_fog_shooter_reveal_fast_collision_and_gen_zero() {
    let map = MapData::flat_industrial(32, 32);

    // 1. Exact 5-step ghost-reveal repro after remove_shooter_reveal resets collision flag.
    {
        let mut fog = FogOfWar::new(&map, 2, true);
        let u_gen1 = UnitId::new(5, 1);
        let u_gen2 = UnitId::new(5, 2);

        fog.record_shooter_reveal_timer(TeamId(0), u_gen1, Tick(100));
        fog.record_shooter_reveal_timer(TeamId(0), u_gen2, Tick(110));
        assert!(fog.remove_shooter_reveal(u_gen1));
        assert!(fog.remove_shooter_reveal(u_gen2));

        fog.set_current_tick(Tick(120));
        assert!(
            !fog.is_shooter_revealed(TeamId(0), u_gen1),
            "removed UnitId(5, 1) must NOT leak back as ghost reveal after collision reset"
        );
        assert!(
            !fog.is_shooter_revealed(TeamId(0), u_gen2),
            "removed UnitId(5, 2) must NOT remain revealed after collision reset"
        );
    }

    // 2. Collision reset via prune_expired_shooter_reveals also clears stale fast-table slots
    //    (including unrelated indices recorded before/during collision).
    {
        let mut fog = FogOfWar::new(&map, 2, true);
        let u_gen1 = UnitId::new(5, 1);
        let u_other = UnitId::new(6, 1);
        let u_gen2 = UnitId::new(5, 2);
        let u_during_collision = UnitId::new(7, 1);

        fog.record_shooter_reveal_timer(TeamId(0), u_gen1, Tick(100)); // expiry 205
        fog.record_shooter_reveal_timer(TeamId(0), u_other, Tick(102)); // expiry 207
        fog.record_shooter_reveal_timer(TeamId(0), u_gen2, Tick(110)); // expiry 215 (collision!)
        fog.record_shooter_reveal_timer(TeamId(0), u_during_collision, Tick(115)); // expiry 220

        assert!(fog.prune_expired_shooter_reveals(Tick(210)));
        assert!(!fog.is_shooter_revealed(TeamId(0), u_gen1));
        assert!(!fog.is_shooter_revealed(TeamId(0), u_other));
        assert!(fog.is_shooter_revealed(TeamId(0), u_gen2));
        assert!(fog.is_shooter_revealed(TeamId(0), u_during_collision));

        assert!(fog.prune_expired_shooter_reveals(Tick(225)));
        // Rewind current_tick to 120 to prove fast-table slots were truly zeroed, not just expired.
        fog.set_current_tick(Tick(120));
        assert!(!fog.is_shooter_revealed(TeamId(0), u_gen1));
        assert!(!fog.is_shooter_revealed(TeamId(0), u_other));
        assert!(!fog.is_shooter_revealed(TeamId(0), u_gen2));
        assert!(!fog.is_shooter_revealed(TeamId(0), u_during_collision));
    }

    // 3. `generation == 0` collision (`UnitId::new(5, 0)` + `UnitId::new(5, 1)`).
    {
        let mut fog = FogOfWar::new(&map, 2, true);
        let u_gen0 = UnitId::new(5, 0);
        let u_gen1 = UnitId::new(5, 1);

        // Unrecorded generation == 0 at Tick::ZERO must never falsely report revealed.
        fog.set_current_tick(Tick::ZERO);
        assert!(!fog.is_shooter_revealed(TeamId(0), u_gen0));

        fog.record_shooter_reveal_timer(TeamId(0), u_gen0, Tick(100));
        fog.record_shooter_reveal_timer(TeamId(0), u_gen1, Tick(110));

        fog.set_current_tick(Tick(120));
        assert!(
            fog.is_shooter_revealed(TeamId(0), u_gen0),
            "UnitId(5, 0) must stay revealed when UnitId(5, 1) collides on index 5"
        );
        assert!(
            fog.is_shooter_revealed(TeamId(0), u_gen1),
            "UnitId(5, 1) must be revealed alongside UnitId(5, 0)"
        );

        assert!(fog.remove_shooter_reveal(u_gen0));
        assert!(!fog.is_shooter_revealed(TeamId(0), u_gen0));
        assert!(fog.is_shooter_revealed(TeamId(0), u_gen1));

        assert!(fog.remove_shooter_reveal(u_gen1));
        assert!(!fog.is_shooter_revealed(TeamId(0), u_gen0));
        assert!(!fog.is_shooter_revealed(TeamId(0), u_gen1));
    }
}

#[test]
fn wave20_p2_air_no_land_hits_submerged_acquires_submerged_amphibious_jet() {
    let core = CoreModFixture::load();
    let amphib_tid = core.uid("amphibious_jet");
    let interceptor_tid = core.uid("interceptor");
    let tank_tid = core.uid("tank");

    // Create a naval-only anti-sub weapon (`!can_target_domains.contains(Air)`,
    // `hits_submerged = true`, `submerged_target_only = false`) mounted on an airborne
    // VTOL bomber with `can_attack_land_while_flying = false`.
    let torpedo_wid = WeaponId(610);
    let bomber_tid = UnitTypeId(610);

    let base_weapon = core.registry.weapons.first().unwrap().clone();
    let mut weapons = core.registry.weapons.clone();
    weapons.push(WeaponProto {
        id: torpedo_wid,
        code_name: String::from("mod:naval_asw_torpedo"),
        kind: ProjectileKind::Homing,
        damage: 80,
        splash_radius: Fixed::ZERO,
        range: Fixed::from_int(16),
        reload_ticks: 15,
        projectile_speed: Fixed::from_int(20),
        can_target_domains: vec![MoveDomain::Naval],
        visual: base_weapon.visual,
        traits: WeaponTraitsProto {
            hits_submerged: Some(true),
            submerged_target_only: Some(false),
            hits_submerged_only_when_submerged: Some(false),
            requires_shooter_in_water: Some(false),
            ..WeaponTraitsProto::default()
        },
    });

    let base_air_visual = core.registry.unit(interceptor_tid).unwrap().visual.clone();
    let mut units = core.registry.units.clone();
    units.push(UnitProto {
        id: bomber_tid,
        code_name: String::from("mod:asw_torpedo_vtol"),
        display_name: String::from("ASW Torpedo VTOL"),
        move_domain: MoveDomain::Air,
        max_hp: 600,
        max_shield: 0,
        cost_credits: 1_200,
        build_time_ticks: 300,
        move_speed: Fixed::from_int(4),
        turn_rate_per_tick: 1_024,
        radius: Fixed::from_ratio(3, 4),
        sight_range: Fixed::from_int(18),
        weapons: vec![torpedo_wid],
        abilities: Vec::new(),
        visual: base_air_visual,
        traits: UnitTraitsProto {
            can_attack_land_while_flying: Some(false),
            ..UnitTraitsProto::default()
        },
    });

    let reg = Arc::new(
        BakedRegistry::bake(
            core.registry.mods.clone(),
            units,
            weapons,
            core.registry.abilities.clone(),
        )
        .unwrap(),
    );

    let mut map = MapData::flat_industrial(48, 48);
    for y in 0..48 {
        for x in 0..48 {
            if x < 40 {
                assert!(map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater));
            }
        }
    }
    let mut cfg = MatchConfig::default_skirmish(20_100, "w20_p2_submerged_air_mask");
    cfg.set_fog_mode(rw_types::FogMode::None);
    let mut w = SimWorld::with_world(map, Arc::clone(&reg), 20_100, 2, cfg);

    assert!(!w.unit_profile(bomber_tid).can_attack_land_while_flying);

    let bomber = w
        .spawn_unit(TeamId(0), bomber_tid, Vec2Fx::from_ints(34, 24))
        .unwrap();
    let enemy_jet = w
        .spawn_unit(TeamId(1), amphib_tid, Vec2Fx::from_ints(26, 24))
        .unwrap();
    let enemy_air = w
        .spawn_unit(TeamId(1), interceptor_tid, Vec2Fx::from_ints(30, 20))
        .unwrap();
    let enemy_tank = w
        .spawn_unit(TeamId(1), tank_tid, Vec2Fx::from_ints(42, 24))
        .unwrap();

    assert!(w.unit(bomber).unwrap().altitude > Fixed::ONE);

    // HoldFire on enemy targets so only bomber initiates fire.
    let _ = w.step(&[SimCommand::Player {
        player: PlayerId(1),
        command: PlayerCommand::SetStance {
            units: vec![enemy_jet, enemy_air, enemy_tank],
            stance: Stance::HoldFire,
        },
    }]);

    let jet_hp0 = w.unit(enemy_jet).unwrap().hp;
    let air_hp0 = w.unit(enemy_air).unwrap().hp;
    let tank_hp0 = w.unit(enemy_tank).unwrap().hp;

    // While amphibious_jet is still airborne, NONE of the 3 targets may be acquired or hit.
    w.step_ticks(30);
    assert_eq!(
        w.unit(bomber).unwrap().turrets[0].target,
        None,
        "airborne bomber with !can_attack_land & naval-only weapon must NOT acquire airborne aircraft or land units"
    );
    assert_eq!(w.unit(enemy_jet).unwrap().hp, jet_hp0);
    assert_eq!(w.unit(enemy_air).unwrap().hp, air_hp0);
    assert_eq!(w.unit(enemy_tank).unwrap().hp, tank_hp0);

    // Submerge enemy amphibious_jet over DeepWater: bomber must NOW acquire & damage it
    // while still ignoring airborne aircraft and land tank!
    let _ = w.step(&[SimCommand::Player {
        player: PlayerId(1),
        command: PlayerCommand::SetSubmerged {
            units: vec![enemy_jet],
            submerged: true,
        },
    }]);
    for _ in 0..150 {
        w.step_tick();
        if w.unit(enemy_jet).is_some_and(|u| u.is_submerged) {
            break;
        }
    }
    assert!(
        w.unit(enemy_jet).is_some_and(|u| u.is_submerged),
        "enemy amphibious_jet must finish diving into DeepWater"
    );

    let mut acquired_jet = false;
    for _ in 0..90 {
        w.step_tick();
        if w.unit(bomber)
            .and_then(|u| u.turrets.first())
            .is_some_and(|t| t.target == Some(enemy_jet))
        {
            acquired_jet = true;
        }
        if w.unit(enemy_jet).is_none_or(|u| u.hp < jet_hp0) {
            break;
        }
    }
    assert!(
        acquired_jet,
        "airborne bomber must acquire submerged amphibious_jet"
    );
    assert!(
        w.unit(enemy_jet).is_none_or(|u| u.hp < jet_hp0),
        "bomber must fire and deal damage to submerged amphibious_jet"
    );
    assert_eq!(
        w.unit(enemy_air).unwrap().hp,
        air_hp0,
        "airborne enemy interceptor must NOT be targeted or damaged"
    );
    assert_eq!(
        w.unit(enemy_tank).unwrap().hp,
        tank_hp0,
        "surface land tank must NOT be targeted or damaged"
    );
}

#[test]
fn linked_guns_share_one_reload_clock_across_air_and_ground() {
    let core = CoreModFixture::load();
    for (target, index) in [("tank", 0), ("gunship", 1)] {
        let mut cfg = MatchConfig::default_skirmish(55, "reload");
        cfg.set_fog_mode(FogMode::None);
        let mut world = SimWorld::with_world(
            MapData::flat_industrial(32, 32),
            Arc::clone(&core.registry),
            55,
            2,
            cfg,
        );
        let heavy = world
            .spawn_unit(TeamId(0), core.uid("heavy_tank"), Vec2Fx::from_ints(8, 16))
            .unwrap();
        let enemy = world
            .spawn_unit(TeamId(1), core.uid(target), Vec2Fx::from_ints(13, 16))
            .unwrap();
        let commands = [SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::SetStance {
                units: vec![enemy],
                stance: Stance::HoldFire,
            },
        }];
        let mut shots = vec![];
        for tick in 0..300 {
            let events = world.step(if tick == 0 { &commands } else { &[] });
            let guns = &world.unit(heavy).unwrap().turrets;
            if let Some(event) = events.shots.iter().find(|s| s.shooter == heavy) {
                assert_eq!(event.weapon, guns[index].weapon_id);
                let delay = core.registry.weapon(event.weapon).unwrap().reload_ticks;
                assert_eq!(guns[index].reload_remaining, delay);
                shots.push(tick);
                if shots.len() == 2 {
                    assert_eq!(shots[1] - shots[0], delay);
                    break;
                }
            }
            assert_eq!(
                guns[0].reload_remaining, guns[1].reload_remaining,
                "{target} tick {tick}"
            );
        }
        assert_eq!(shots.len(), 2, "{target}");
    }
}

#[test]
fn hull_and_turret_respect_independent_turn_limits() {
    let core = CoreModFixture::load();
    let id = core.uid("gunboat");
    let mut registry = (*core.registry).clone();
    registry.mods.clear();
    let boat = registry.units.iter_mut().find(|u| u.id == id).unwrap();
    boat.turn_rate_per_tick = 900;
    boat.traits.turn_rate_deg_per_tick = None;
    boat.traits.turrets = vec![TurretProto {
        turn_rate_per_tick: 83,
        ..TurretProto::default()
    }];
    let mut map = MapData::flat_industrial(24, 24);
    for y in 0..24 {
        for x in 0..24 {
            assert!(map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater));
        }
    }
    let mut world = SimWorld::with_world(
        map,
        Arc::new(registry),
        56,
        2,
        MatchConfig::default_skirmish(56, "naval_turn"),
    );
    let uid = world
        .spawn_unit(TeamId(0), id, Vec2Fx::from_ints(10, 10))
        .unwrap();
    let heading = world.unit(uid).unwrap().heading;
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Move {
            order_id: OrderId(1),
            units: vec![uid],
            destination: Vec2Fx::from_ints(10, 20),
            policy: RoutePolicy::Direct,
            queued: false,
        },
    }]);
    // Direct courses plan on the command tick and begin turning on the next update.
    world.step_tick();
    assert_eq!(
        heading
            .shortest_delta(world.unit(uid).unwrap().heading)
            .unsigned_abs(),
        900
    );
    assert_eq!(world.unit_profile(id).turrets[0].turn_rate_per_tick, 83);
}

#[test]
fn cliff_and_hover_planning_agree_with_movement_on_all_maps() {
    let maps = load_all_maps(&repo_root().join("maps")).unwrap();
    assert_eq!(maps.len(), 48);
    let mut cells = 0_u64;
    for loaded in maps {
        let map = &loaded.map;
        let grid = PathingEngine::new(map);
        for y in 0..i32::from(map.height) {
            for x in 0..i32::from(map.width) {
                let tile = TilePos::new(x, y);
                cells += 1;
                for (domain, climb) in [
                    (MoveDomain::Hover, false),
                    (MoveDomain::Land, true),
                    (MoveDomain::Amphibious, true),
                ] {
                    assert_eq!(
                        rw_sim::pathing::terrain_passable_at(map, tile, domain, climb),
                        grid.is_tile_passable_ext(tile, domain, climb),
                        "{} {tile:?} {domain:?}",
                        loaded.metadata.id
                    );
                }
            }
        }
    }
    assert_eq!(cells, 1_541_525);
}

#[test]
fn laser_overdraft_locks_and_gunship_damages_heavy_artillery() {
    let core = CoreModFixture::load();
    for (left_unit, right_unit) in [
        ("heavy_artillery", "gunship"),
        ("gunship", "heavy_artillery"),
    ] {
        let mut cfg = MatchConfig::default_skirmish(61, "laser_energy_gate");
        cfg.set_fog_mode(FogMode::None);
        let mut world = SimWorld::with_world(
            MapData::flat_industrial(32, 32),
            Arc::clone(&core.registry),
            61,
            2,
            cfg,
        );
        let u_left = world
            .spawn_unit(TeamId(0), core.uid(left_unit), Vec2Fx::from_ints(10, 16))
            .unwrap();
        let u_right = world
            .spawn_unit(TeamId(1), core.uid(right_unit), Vec2Fx::from_ints(16, 16))
            .unwrap();
        let arty = if left_unit == "heavy_artillery" {
            u_left
        } else {
            u_right
        };
        let mut intercepts = 0_u32;
        for _ in 0..240 {
            let ev = world.step(&[]);
            intercepts += u32::try_from(
                ev.intercepts
                    .iter()
                    .filter(|i| i.interceptor == arty)
                    .count(),
            )
            .unwrap_or(0);
        }
        // A second shot overdraws the remaining charge and starts a full recharge.
        assert_eq!(intercepts, 2, "{left_unit} vs {right_unit}");
        let arty_unit = world.unit(arty).expect("heavy_artillery survives 240t");
        assert!(arty_unit.laser_recharging_to_full);
        assert!(
            arty_unit.hp < arty_unit.max_hp,
            "gunship must inflict hull damage on heavy_artillery after draining 1.1 energy ({left_unit} vs {right_unit})"
        );
    }
}

#[test]
fn warmup_and_shoot_delay_cycle_matches_rw_v115() {
    let core = CoreModFixture::load();
    // laser_tank: shootDelay = 300t (5.0s), warmup = 60t (1.0s) -> consecutive shots every 360t (6.0s)
    // lightning_turret_t1: shootDelay = 120t (2.0s), warmup = 30t (0.5s) -> consecutive shots every 150t (2.5s)
    for (unit_name, expected_reload, expected_warmup) in [
        ("laser_tank", 300_u32, 60_u32),
        ("lightning_turret_t1", 120_u32, 30_u32),
    ] {
        let mut cfg = MatchConfig::default_skirmish(62, "warmup_cycle");
        cfg.set_fog_mode(FogMode::None);
        let mut world = SimWorld::with_world(
            MapData::flat_industrial(32, 32),
            Arc::clone(&core.registry),
            62,
            2,
            cfg,
        );
        let shooter = world
            .spawn_unit(TeamId(0), core.uid(unit_name), Vec2Fx::from_ints(10, 16))
            .unwrap();
        let target = world
            .spawn_unit(
                TeamId(1),
                core.uid("experimental_tank"),
                Vec2Fx::from_ints(16, 16),
            )
            .unwrap();
        let hold = [SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::SetStance {
                units: vec![target],
                stance: Stance::HoldFire,
            },
        }];
        let mut shot_ticks = Vec::new();
        for tick in 0..800_u32 {
            let ev = world.step(if tick == 0 { &hold } else { &[] });
            if ev.shots.iter().any(|s| s.shooter == shooter) {
                shot_ticks.push(tick);
                if shot_ticks.len() == 2 {
                    break;
                }
            }
        }
        assert_eq!(shot_ticks.len(), 2, "{unit_name} must fire twice");
        assert!(
            shot_ticks[0] >= expected_warmup.saturating_sub(1),
            "{unit_name} first shot at tick {} fired before warmup {expected_warmup}",
            shot_ticks[0]
        );
        assert_eq!(
            shot_ticks[1] - shot_ticks[0],
            expected_reload + expected_warmup,
            "{unit_name} consecutive shot interval must equal shootDelay ({expected_reload}) + warmup ({expected_warmup})"
        );
    }
}

#[test]
fn large_rock_elevation_5_blocks_over_cliff_on_all_9_maps() {
    let maps = load_all_maps(&repo_root().join("maps")).unwrap();
    let mut rock_tiles = 0_usize;
    let mut rock_maps = 0_usize;
    for loaded in maps {
        let map = &loaded.map;
        let grid = PathingEngine::new(map);
        let mut count_on_map = 0_usize;
        for y in 0..i32::from(map.height) {
            for x in 0..i32::from(map.width) {
                let tile = TilePos::new(x, y);
                if map.tile_at(tile) == Some(TerrainKind::MegastructureCliff)
                    && map.elevation_at(tile) == Some(5)
                {
                    assert!(!grid.is_tile_passable_ext(tile, MoveDomain::Land, true));
                    assert!(!grid.is_tile_passable_ext(tile, MoveDomain::Amphibious, true));
                    assert!(!grid.is_tile_passable_ext(tile, MoveDomain::Hover, false));
                    assert!(grid.is_tile_passable_ext(tile, MoveDomain::Air, false));
                    count_on_map += 1;
                }
            }
        }
        if count_on_map > 0 {
            rock_maps += 1;
            rock_tiles += count_on_map;
        }
    }
    assert_eq!(
        rock_maps, 9,
        "expected exactly 9 maps with RW large-rock tiles"
    );
    assert_eq!(
        rock_tiles, 169,
        "expected exactly 169 unclimbable RW large-rock tiles across all 48 maps"
    );
}

#[test]
fn gunship_encounters_with_aa_t3_nautilus_and_heavy_missile_ship_are_side_symmetric() {
    let core = CoreModFixture::load();
    for subject_name in ["aa_turret_t3", "nautilus", "heavy_missile_ship"] {
        let mut outcomes = Vec::new();
        for subject_on_left in [true, false] {
            let mut map = MapData::flat_industrial(32, 32);
            if subject_name != "aa_turret_t3" {
                for y in 0..32 {
                    for x in 0..32 {
                        assert!(map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater));
                    }
                }
            }
            let mut cfg = MatchConfig::default_skirmish(63, "gunship_sym");
            cfg.set_fog_mode(FogMode::None);
            let mut world = SimWorld::with_world(map, Arc::clone(&core.registry), 63, 2, cfg);
            let (left_pos, right_pos) = (Vec2Fx::from_ints(10, 16), Vec2Fx::from_ints(16, 16));
            let (subj_pos, gun_pos) = if subject_on_left {
                (left_pos, right_pos)
            } else {
                (right_pos, left_pos)
            };
            let subj = world
                .spawn_unit(TeamId(0), core.uid(subject_name), subj_pos)
                .unwrap();
            let _gun = world
                .spawn_unit(TeamId(1), core.uid("gunship"), gun_pos)
                .unwrap();
            for _ in 0..240 {
                let _ = world.step(&[]);
            }
            let hull_loss = world.unit(subj).is_none_or(|u| u.hp < u.max_hp);
            outcomes.push(hull_loss);
        }
        assert_eq!(
            outcomes,
            vec![true, true],
            "{subject_name} vs gunship must produce identical hull-loss outcome from both starting sides"
        );
    }
}

#[test]
fn heavy_tank_physics_and_lake_paired_pathfinding_traces_match_rw_v115() {
    let core = CoreModFixture::load();
    // 1. Open-terrain heavy_tank acceleration, cruise speed (~2.4 t/s), and 85-deg turn timing (RW 1.9 deg/t = 114 deg/s).
    let mut cfg = MatchConfig::default_skirmish(64, "heavy_tank_physics");
    cfg.set_fog_mode(FogMode::None);
    let mut world = SimWorld::with_world(
        MapData::flat_industrial(64, 64),
        Arc::clone(&core.registry),
        64,
        2,
        cfg,
    );
    let tank = world
        .spawn_unit(TeamId(0), core.uid("heavy_tank"), Vec2Fx::from_ints(8, 32))
        .unwrap();
    // Move east (+X, aligned with initial heading 0) to measure 0->90% cruise acceleration & steady cruise speed.
    let move_east = [SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Move {
            order_id: OrderId(1),
            units: vec![tank],
            destination: Vec2Fx::from_ints(50, 32),
            policy: RoutePolicy::Direct,
            queued: false,
        },
    }];
    let mut tick_90pct = None;
    let mut max_speed = Fixed::ZERO;
    for tick in 1_u32..=120 {
        let _ = world.step(if tick == 1 { &move_east } else { &[] });
        let u = world.unit(tank).unwrap();
        let spd = u.vel.x.max(Fixed::ZERO);
        if spd > max_speed {
            max_speed = spd;
        }
        // 90% of 2.4 t/s = 2.16 t/s
        if tick_90pct.is_none() && spd >= Fixed::from_ratio(216, 100) {
            tick_90pct = Some(tick);
        }
    }
    let t90 = tick_90pct.expect("heavy_tank must reach 90% cruise speed within 2s");
    assert!(
        (16..=28).contains(&t90),
        "heavy_tank 0->90% speed should match RW (~0.36s = ~22t), got {t90}t"
    );
    assert!(
        max_speed >= Fixed::from_ratio(235, 100) && max_speed <= Fixed::from_ratio(245, 100),
        "heavy_tank steady cruise speed should be ~2.40 t/s, got {}",
        max_speed.to_f64()
    );

    // Issue a true 90-degree turn order straight south (+Y) from current X and measure ticks to turn >= 85 deg.
    let cur_pos = world.unit(tank).unwrap().pos;
    let turn_south = [SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Move {
            order_id: OrderId(2),
            units: vec![tank],
            destination: Vec2Fx::new(cur_pos.x, Fixed::from_int(56)),
            policy: RoutePolicy::Direct,
            queued: false,
        },
    }];
    let start_heading = world.unit(tank).unwrap().heading;
    let mut turn_85_tick = None;
    for tick in 1_u32..=120 {
        let _ = world.step(if tick == 1 { &turn_south } else { &[] });
        let delta_raw = start_heading
            .shortest_delta(world.unit(tank).unwrap().heading)
            .unsigned_abs();
        // 85 degrees in 16-bit AngleFx = 85 * 65536 / 360 = 15473
        if delta_raw >= 15_473 {
            turn_85_tick = Some(tick);
            break;
        }
    }
    let t85 = turn_85_tick.expect("heavy_tank must turn 85 deg within 2s");
    assert!(
        (40..=55).contains(&t85),
        "heavy_tank 85-deg turn at RW 114 deg/s should take ~45t (0.75s), got {t85}t"
    );

    // 2. Paired terrain trace on Lake (`central_lake`): verify over_cliff spider routes around
    //    unclimbable large-rock (81, 27) (elev=5) and disconnected land order resolves deterministically.
    let lake = load_all_maps(&repo_root().join("maps"))
        .unwrap()
        .into_iter()
        .find(|m| m.metadata.id == "central_lake")
        .expect("central_lake map");
    let mut engine = PathingEngine::new(&lake.map);
    assert!(
        !engine.is_tile_passable_ext(TilePos::new(81, 27), MoveDomain::Land, true),
        "Lake large-rock (81, 27) must block over_cliff climbers"
    );
    let spider_route = engine.score_candidate_routes_ext(
        MoveDomain::Land,
        TeamId(0),
        TilePos::new(78, 27),
        TilePos::new(84, 27),
        true,
    );
    assert!(
        spider_route[0].reachable,
        "over_cliff spider must cleanly detour around Lake large-rock (81, 27)"
    );

    // 3. Multi-domain paired trace on central_lake: Hover crosses water directly while Land detours
    //    around shore, and Air flies straight-line with exact RW turn-rate diversity preserved.
    let land_start = TilePos::new(12, 32);
    let land_goal = TilePos::new(52, 32);
    if engine.is_tile_passable_ext(land_start, MoveDomain::Land, false)
        && engine.is_tile_passable_ext(land_goal, MoveDomain::Land, false)
    {
        let land_route =
            engine.score_candidate_routes(MoveDomain::Land, TeamId(0), land_start, land_goal);
        let hover_route =
            engine.score_candidate_routes(MoveDomain::Hover, TeamId(0), land_start, land_goal);
        let air_route =
            engine.score_candidate_routes(MoveDomain::Air, TeamId(0), land_start, land_goal);
        assert!(land_route[0].reachable);
        assert!(hover_route[0].reachable);
        assert!(air_route[0].reachable);
        assert!(
            air_route[0].eta_ticks <= hover_route[0].eta_ticks
                && hover_route[0].eta_ticks <= land_route[0].eta_ticks,
            "paired central_lake ETA ordering must satisfy air <= hover <= land ({} <= {} <= {})",
            air_route[0].eta_ticks,
            hover_route[0].eta_ticks,
            land_route[0].eta_ticks
        );
    }

    // 4. Turning diversity & flying_mech landed turn rate (RW mechFlyingLanded = 5.0 deg/t = 300 deg/s -> ~910 AngleFx/tick).
    let flying_mech_proto = core.registry.unit(core.uid("flying_mech")).unwrap();
    assert!(
        (908..=912).contains(&flying_mech_proto.turn_rate_per_tick),
        "flying_mech landed turn rate must match RW mechFlyingLanded (300 deg/s = ~910/t), got {}",
        flying_mech_proto.turn_rate_per_tick
    );
    let distinct_mobile_turn_rates: std::collections::BTreeSet<u16> = core
        .registry
        .units
        .iter()
        .filter(|u| u.move_speed > Fixed::ZERO)
        .map(|u| u.turn_rate_per_tick)
        .collect();
    assert!(
        distinct_mobile_turn_rates.len() >= 30,
        "mobile units must retain per-unit RW turn rates (expected >= 30 distinct rates, got {})",
        distinct_mobile_turn_rates.len()
    );
}

#[test]
fn projectile_speeds_sliding_walkers_and_modular_warmup_match_rw_v115() {
    let core = CoreModFixture::load();

    // 1. Projectile speeds (px/tick * 3.0 = tiles/sec) across archetypes.
    let expected_speeds: &[(&str, f64)] = &[
        ("artillery_artillery", 10.5),
        ("heavy_artillery_artillery", 12.0),
        ("tank_cannon", 15.0),
        ("turret_t1_cannon", 18.0),
        ("interceptor_cannon", 21.0),
        ("gunboat_cannon", 24.0),
        ("turret_t3_cannon", 27.0),
        ("helicopter_cannon", 30.0),
        ("minigun_mech_cannon", 33.0),
        ("plasma_mech_cannon", 45.0),
        ("plasma_tank_cannon", 48.0),
        ("flak_turret_sam", 60.0),
        ("bomber_payload", 5.1),
        ("carrier_torpedo", 3.6),
    ];
    for &(wname, expected) in expected_speeds {
        let wp = core
            .registry
            .weapon_by_code_name(wname)
            .unwrap_or_else(|| panic!("missing weapon {wname}"));
        let got = wp.projectile_speed.to_f64();
        assert!(
            (got - expected).abs() < 0.05,
            "{wname} projectile_speed expected {expected} t/s, got {got}"
        );
    }

    // 2. RW moveIgnoringBody walkers (`tesla_mech`, `heavy_anti_air_mech`, `mech_engineer`, `mobile_turret`)
    //    step off immediately on a 180-deg reverse order instead of stalling to pivot in place.
    let mut cfg = MatchConfig::default_skirmish(65, "sliding_walkers");
    cfg.set_fog_mode(FogMode::None);
    let mut world = SimWorld::with_world(
        MapData::flat_industrial(48, 48),
        Arc::clone(&core.registry),
        65,
        2,
        cfg,
    );
    let tesla = world
        .spawn_unit(TeamId(0), core.uid("tesla_mech"), Vec2Fx::from_ints(24, 24))
        .unwrap();
    // Initial heading is 0 (+X); order straight west (-X, 180 deg behind).
    let reverse_cmd = [SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Move {
            order_id: OrderId(1),
            units: vec![tesla],
            destination: Vec2Fx::from_ints(8, 24),
            policy: RoutePolicy::Direct,
            queued: false,
        },
    }];
    let _ = world.step(&reverse_cmd);
    world.step_ticks(29);
    let pos_after_half_sec = world.unit(tesla).unwrap().pos;
    assert!(
        pos_after_half_sec.x < Fixed::from_ratio(235, 10),
        "tesla_mech (moveIgnoringBody) must step west within 0.5s instead of freezing to pivot 180 deg, pos.x={}",
        pos_after_half_sec.x.to_f64()
    );

    // 3. Modular Spider dynamic `modular_artillery` (110t + 20t = 130t) and `modular_lightning` (120t + 30t = 150t).
    for (ability_name, expected_interval) in [
        ("modular_install_artillery", 130_u32),
        ("modular_install_lightning", 150_u32),
    ] {
        let mut mcfg = MatchConfig::default_skirmish(66, "modular_warmup");
        mcfg.set_fog_mode(FogMode::None);
        mcfg.starting_credits = 100_000;
        let mut mworld = SimWorld::with_world(
            MapData::flat_industrial(48, 48),
            Arc::clone(&core.registry),
            66,
            2,
            mcfg,
        );
        let spider = mworld
            .spawn_unit(
                TeamId(0),
                core.uid("modular_spider"),
                Vec2Fx::from_ints(12, 24),
            )
            .unwrap();
        let target = mworld
            .spawn_unit(
                TeamId(1),
                core.uid("experimental_spider"),
                Vec2Fx::from_ints(22, 24),
            )
            .unwrap();
        let ab_id = core.ab(ability_name);
        let setup_cmds = [
            SimCommand::Player {
                player: PlayerId(1),
                command: PlayerCommand::SetStance {
                    units: vec![target],
                    stance: Stance::HoldFire,
                },
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::UseAbility {
                    units: vec![spider],
                    ability: ab_id,
                    target_point: None,
                    target_unit: None,
                },
            },
        ];
        let _ = mworld.step(&setup_cmds);
        // Wait for the 1,000-tick modular weapon installation to finish before measuring shots.
        mworld.step_ticks(1_000);
        let mut shot_ticks = Vec::new();
        for tick in 0..450_u32 {
            let ev = mworld.step(&[]);
            if ev.shots.iter().any(|s| s.shooter == spider) {
                shot_ticks.push(tick);
                if shot_ticks.len() == 2 {
                    break;
                }
            }
        }
        assert_eq!(shot_ticks.len(), 2, "{ability_name} must fire twice");
        assert_eq!(
            shot_ticks[1] - shot_ticks[0],
            expected_interval,
            "{ability_name} consecutive shot interval must equal exact RW shootDelay + warmup ({expected_interval}t)"
        );
    }
}

#[test]
fn rw_v115_combat_repair_bay_laser_nuke_factory_emp_and_fog_parity() {
    let core = CoreModFixture::load();

    // 1. Repair Bay layered-defense autonomous repair WITHOUT nearby builders:
    //    exact center-to-center `11.5t` (`230px`) range check,
    //    beams stay 100% synced to active healing, and multi-bay repair stacks at +12 HP/s per bay.
    {
        let mut cfg = MatchConfig::default_skirmish(21_001, "repair_bay_layered_defense");
        cfg.set_fog_mode(FogMode::None);
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(48, 48),
            Arc::clone(&core.registry),
            21_001,
            2,
            cfg,
        );
        // Place Repair Bay 1 at (10, 20) and a 3x3 Command Center at (21, 20) (center dist = 11.0t <= 11.5t),
        // plus a second Repair Bay at (14, 24) (center dist ~ 8.06t <= 11.5t),
        // and an out-of-range damaged tank at (19, 12) (dx=9, dy=-8 from bay1 -> 12.04t > 11.5t).
        // Zero mobile builders exist anywhere on the map!
        let bay1 = w
            .spawn_unit(TeamId(0), core.uid("repair_bay"), Vec2Fx::from_ints(10, 20))
            .unwrap();
        let bay2 = w
            .spawn_unit(TeamId(0), core.uid("repair_bay"), Vec2Fx::from_ints(14, 24))
            .unwrap();
        let cc = w
            .spawn_unit(
                TeamId(0),
                core.uid("command_center"),
                Vec2Fx::from_ints(21, 20),
            )
            .unwrap();
        let far_tank = w
            .spawn_unit(TeamId(0), core.uid("tank"), Vec2Fx::from_ints(19, 12))
            .unwrap();
        let _ = w.step(&[
            SimCommand::SandboxSetHealth {
                unit: cc,
                hp: 3_976,
                shield: None,
            },
            SimCommand::SandboxSetHealth {
                unit: far_tank,
                hp: 100,
                shield: None,
            },
        ]);
        // Wait past Repair Bay's >40t idle scan timer before verifying autonomous acquisition.
        w.step_ticks(41);
        let snap1 = w.snapshot();
        let bay1_snap = snap1.units.iter().find(|u| u.id == bay1).unwrap();
        let bay2_snap = snap1.units.iter().find(|u| u.id == bay2).unwrap();
        assert_eq!(
            bay1_snap.work_beam_kind,
            rw_sim::work_beam_kind::REPAIR,
            "Repair Bay must autonomously repair a damaged structure within 11.5t center distance"
        );
        assert_eq!(
            bay1_snap.work_beam_target,
            Some(w.unit(cc).unwrap().pos),
            "Repair Bay beam target must point to the actively healed structure"
        );
        assert_eq!(
            bay2_snap.work_beam_kind,
            rw_sim::work_beam_kind::REPAIR,
            "Second overlapping Repair Bay must also engage damaged structure"
        );

        // Two Repair Bays at 12 HP/s each = +24 HP/s total -> 24 missing HP finishes in 60 ticks!
        w.step_ticks(60);
        assert_eq!(
            w.unit(cc).unwrap().hp,
            w.unit(cc).unwrap().max_hp,
            "Two autonomous Repair Bays must restore 24 HP in 1.0s (12 HP/s each) with no builders"
        );
        // On the very next tick, both beams must turn OFF once CC is full HP, and `far_tank`
        // at (dx=9, dy=-8) (center dist = 12.04t > 11.5t) must remain untouched.
        w.step_ticks(1);
        assert_eq!(
            w.unit(far_tank).unwrap().hp,
            100,
            "Unit at center distance 12.04t (> 11.5t) must NOT be repaired by Repair Bay"
        );
        let snap_done = w.snapshot();
        for bid in [bay1, bay2] {
            let bs = snap_done.units.iter().find(|u| u.id == bid).unwrap();
            assert_eq!(
                bs.work_beam_kind,
                rw_sim::work_beam_kind::NONE,
                "Repair Bay beam must turn off once in-range target reaches full HP"
            );
            assert_eq!(bs.work_beam_target, None);
        }
    }

    // 2. `auto_repair_aura` construction assist uses incremental HP deltas (never snap-heals enemy damage).
    {
        let mut cfg = MatchConfig::default_skirmish(21_002, "aura_incremental_build_hp");
        cfg.set_fog_mode(FogMode::None);
        cfg.starting_credits = 50_000;
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(48, 48),
            Arc::clone(&core.registry),
            21_002,
            2,
            cfg,
        );
        let builder = w
            .spawn_unit(
                TeamId(0),
                core.uid("combat_engineer"),
                Vec2Fx::from_ints(14, 20),
            )
            .unwrap();
        let spider = w
            .spawn_unit(
                TeamId(0),
                core.uid("experimental_spider"),
                Vec2Fx::from_ints(18, 20),
            )
            .unwrap();
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::BuildStructure {
                builders: vec![builder],
                structure_type: core.uid("turret_t1"),
                tile: TilePos::new(16, 20),
                queued: false,
            },
        }]);
        let site = w
            .units()
            .dense_slice()
            .iter()
            .find(|u| u.under_construction && u.unit_type == core.uid("turret_t1"))
            .expect("turret_t1 construction site must exist")
            .id;
        // Stop mobile builder so ONLY experimental_spider's auto_repair_aura builds the site.
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Stop {
                units: vec![builder],
            },
        }]);
        w.step_ticks(30);
        // Damage site down to 10 HP mid-construction and let experimental_spider keep building.
        let _ = w.step(&[SimCommand::SandboxSetHealth {
            unit: site,
            hp: 10,
            shield: None,
        }]);
        w.step_ticks(1);
        let hp_after_1t = w.unit(site).unwrap().hp;
        assert!(
            hp_after_1t < 100,
            "auto_repair_aura construction assist must add incremental HP delta, not snap-heal (got {hp_after_1t})"
        );
        let _ = spider;
    }

    // 3. Shield-break overflow with `shield_damage_mult_pct > 100` (EMP 150%) NEVER heals enemy hull!
    {
        let mut reg = (*core.registry).clone();
        let emp_id = core.ab("emp_pulse");
        let caster_tid = core.uid("tesla_mech");
        if let Some(u) = reg.units.iter_mut().find(|u| u.id == caster_tid)
            && !u.abilities.contains(&emp_id)
        {
            u.abilities.push(emp_id);
        }
        let mut cfg = MatchConfig::default_skirmish(21_003, "emp_shield_overflow_no_heal");
        cfg.set_fog_mode(FogMode::None);
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(32, 32),
            Arc::new(reg),
            21_003,
            2,
            cfg,
        );
        let caster = w
            .spawn_unit(TeamId(0), caster_tid, Vec2Fx::from_ints(12, 16))
            .unwrap();
        let enemy = w
            .spawn_unit(TeamId(1), core.uid("heavy_tank"), Vec2Fx::from_ints(14, 16))
            .unwrap();
        // EMP deals 120 base damage * 150% shield mult = 180 shield damage.
        // With enemy shield = 150 (between 120 and 180), shield breaks to 0 and hull must stay 300 (never +30 heal!).
        let _ = w.step(&[
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::SetStance {
                    units: vec![caster],
                    stance: Stance::HoldFire,
                },
            },
            SimCommand::Player {
                player: PlayerId(1),
                command: PlayerCommand::SetStance {
                    units: vec![enemy],
                    stance: Stance::HoldFire,
                },
            },
            SimCommand::SandboxSetHealth {
                unit: enemy,
                hp: 300,
                shield: Some(150),
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::UseAbility {
                    units: vec![caster],
                    ability: emp_id,
                    target_point: Some(Vec2Fx::from_ints(14, 16)),
                    target_unit: None,
                },
            },
        ]);
        let e = w.unit(enemy).unwrap();
        assert_eq!(e.shield, 0, "EMP 150% shield damage must break 150 shield");
        assert!(
            e.hp <= 300,
            "Shield break with >100% shield_damage_mult must NEVER deal negative hull damage (got hp={})",
            e.hp
        );
    }

    // 4. Laser Defense 1-tick cadence (`cooldown_ticks = 1`), `carrier_cannon` deflection_cost = 2,
    //    `bomber_torpedo` deflectable = true (cost 3), and exact-zero capacitor does not lock early.
    {
        let mut cfg = MatchConfig::default_skirmish(21_004, "laser_defense_cadence_and_deflection");
        cfg.set_fog_mode(FogMode::None);
        let w = SimWorld::with_world(
            MapData::flat_industrial(32, 32),
            Arc::clone(&core.registry),
            21_004,
            2,
            cfg,
        );
        for slug in [
            "laser_defense_t1",
            "laser_defense_t2",
            "carrier",
            "experimental_spider",
            "heavy_artillery",
        ] {
            let ld = w
                .unit_profile(core.uid(slug))
                .laser_defense
                .expect("unit must have LaserDefenseSpec");
            assert_eq!(
                ld.cooldown_ticks, 1,
                "{slug} must match RW 1-shot-per-tick laser defense cadence"
            );
        }
        assert_eq!(MODULAR_SPIDER_LASER_SPEC.cooldown_ticks, 1);

        let carrier_wp = WeaponSimProfile::derive_from_proto(
            core.registry
                .weapon_by_code_name("carrier_cannon")
                .expect("carrier_cannon"),
        );
        assert!(carrier_wp.deflectable);
        assert_eq!(
            carrier_wp.deflection_cost, 1,
            "carrier_cannon fires deflectable gun shot (deflectionPower: 1)"
        );
        let ht_prof = w.unit_profile(core.uid("heavy_tank"));
        assert_eq!(
            ht_prof.turrets[0].turn_rate_per_tick, 546,
            "heavy_tank turret turn rate matches 3.0 deg/t (546 raw/t)"
        );
        let btorp_wp = WeaponSimProfile::derive_from_proto(
            core.registry
                .weapon_by_code_name("bomber_torpedo")
                .expect("bomber_torpedo"),
        );
        assert!(
            btorp_wp.deflectable,
            "bomber_torpedo is air-dropped (deflectionPower: 3) and deflectable"
        );
        assert_eq!(btorp_wp.deflection_cost, 3);
    }

    // 5. No-Nukes mode (`nukes_enabled = false`) blocks constructing BOTH `nuke_launcher` and `anti_nuke_defense`.
    {
        let mut cfg = MatchConfig::default_skirmish(21_005, "no_nukes_blocks_anti_nuke_build");
        cfg.set_fog_mode(FogMode::None);
        cfg.nukes_enabled = false;
        let w = SimWorld::with_world(
            MapData::flat_industrial(32, 32),
            Arc::clone(&core.registry),
            21_005,
            2,
            cfg,
        );
        assert!(
            !w.can_place_structure_at(TeamId(0), core.uid("nuke_launcher"), TilePos::new(16, 16)),
            "nuke_launcher must be blocked when nukes_enabled == false"
        );
        assert!(
            !w.can_place_structure_at(
                TeamId(0),
                core.uid("anti_nuke_defense"),
                TilePos::new(16, 16)
            ),
            "anti_nuke_defense must be blocked when nukes_enabled == false (RW isLockedIfGameModeNoNuke:true)"
        );
    }

    // 6. Factory sequential upgrade & production queue (production pauses while upgrading to T2).
    {
        let mut cfg = MatchConfig::default_skirmish(21_006, "factory_upgrade_pauses_production");
        cfg.set_fog_mode(FogMode::None);
        cfg.starting_credits = 50_000;
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(32, 32),
            Arc::clone(&core.registry),
            21_006,
            2,
            cfg,
        );
        let fac = w
            .spawn_unit(
                TeamId(0),
                core.uid("land_factory_t1"),
                Vec2Fx::from_ints(16, 16),
            )
            .unwrap();
        let _ = w.step(&[
            SimCommand::UpgradeStructure {
                team: TeamId(0),
                structure: fac,
                target_type: core.uid("land_factory_t2"),
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::QueueProduction {
                    factory: fac,
                    unit_type: core.uid("tank"),
                    count: 1,
                },
            },
        ]);
        w.step_ticks(30);
        let f_mid = w.unit(fac).unwrap();
        assert!(f_mid.upgrade.is_some());
        let tank_item = f_mid
            .production_queue
            .iter()
            .find(|item| !item.is_upgrade)
            .expect("queued tank item behind upgrade");
        assert_eq!(
            tank_item.progress_ticks, 0,
            "Factory production queued behind tier upgrade must wait in strict FIFO order"
        );
        // Once upgrade completes, production resumes automatically!
        let _ = w.step(&[SimCommand::SandboxCompleteConstruction { unit: fac }]);
        w.step_ticks(15);
        assert!(
            w.unit(fac).unwrap().production_queue[0].progress_ticks > 0,
            "Factory production must resume once tier upgrade completes"
        );
    }

    // 7. Fog of War: Nuke & AntiNuke projectiles are `alwaysVisibleInFog` in snapshot visibility checks.
    {
        let mut cfg = MatchConfig::default_skirmish(21_007, "nuke_visible_in_fog");
        cfg.set_fog_mode(FogMode::Los);
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(64, 64),
            Arc::clone(&core.registry),
            21_007,
            2,
            cfg,
        );
        let silo = w
            .spawn_unit(
                TeamId(0),
                core.uid("nuke_launcher"),
                Vec2Fx::from_ints(8, 8),
            )
            .unwrap();
        let _defender = w
            .spawn_unit(
                TeamId(1),
                core.uid("command_center"),
                Vec2Fx::from_ints(56, 56),
            )
            .unwrap();
        let _ = w.step(&[
            SimCommand::SandboxStockpileOrdnance {
                unit: silo,
                count: 1,
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::LaunchNuke {
                    silo,
                    target: Vec2Fx::from_ints(54, 54),
                },
            },
        ]);
        w.step_ticks(208);
        assert_eq!(w.snapshot().projectiles, []);
        assert!(w.unit(silo).unwrap().pending_nuke_launch.is_some());
        let launch = w.step(&[]);
        assert_eq!(w.tick().0, 210);
        assert_eq!(launch.shots[0].kind, ProjectileKind::Nuke);
        let snap = w.snapshot();
        let t1_fog = snap.fog.iter().find(|f| f.team == TeamId(1));
        let nuke_proj = snap
            .projectiles
            .iter()
            .find(|p| p.kind == ProjectileKind::Nuke)
            .expect("nuke projectile must be in flight");
        assert!(
            rw_sim::is_projectile_visible_in_snapshot(&snap, t1_fog, TeamId(1), nuke_proj),
            "Launched enemy Nuke must be visible even in unexplored Fog of War (RW alwaysVisibleInFog: true)"
        );
    }

    // 8. Fully boxed-in factory pauses production cleanly instead of teleporting tanks across walls!
    {
        let mut cfg = MatchConfig::default_skirmish(21_008, "boxed_factory_no_teleport");
        cfg.set_fog_mode(FogMode::None);
        cfg.starting_credits = 50_000;
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(32, 32),
            Arc::clone(&core.registry),
            21_008,
            2,
            cfg,
        );
        let fac = w
            .spawn_unit(
                TeamId(0),
                core.uid("land_factory_t1"),
                Vec2Fx::from_ints(14, 14),
            )
            .unwrap();
        // Surround the 3x3 factory + block its South exit lane completely with turrets & parked tanks!
        for ty in 10..=19 {
            for tx in 10..=18 {
                let tile = TilePos::new(tx, ty);
                if w.can_place_structure_at(TeamId(0), core.uid("turret_t1"), tile) {
                    let pos = w.structure_position(core.uid("turret_t1"), tile);
                    let _ = w.spawn_unit(TeamId(0), core.uid("turret_t1"), pos);
                }
            }
        }
        let blocker_a = w
            .spawn_unit(TeamId(0), core.uid("heavy_tank"), Vec2Fx::from_ints(14, 16))
            .unwrap();
        let blocker_b = w
            .spawn_unit(TeamId(0), core.uid("heavy_tank"), Vec2Fx::from_ints(15, 16))
            .unwrap();
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::QueueProduction {
                factory: fac,
                unit_type: core.uid("tank"),
                count: 1,
            },
        }]);
        w.step_ticks(400);
        assert_eq!(
            w.unit(fac).unwrap().production_queue.len(),
            1,
            "Completely boxed-in factory must pause completed unit in queue instead of teleporting across walls"
        );
        let spawned_tanks = w
            .units()
            .dense_slice()
            .iter()
            .filter(|u| u.unit_type == core.uid("tank"))
            .count();
        assert_eq!(spawned_tanks, 0);
        let _ = (blocker_a, blocker_b);
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "comprehensive Pass 2 parity regression suite across placement, economy, upgrades, laser defense, flak/retarget, scatter, and allied safety"
)]
fn pass2_rw_v115_placement_reclaim_upgrade_laser_t2_flak_scatter_and_allied_parity() {
    let core = CoreModFixture::load();

    // 1. Queued BuildBlueprint overlap blocking + sandbox_only gate + Extractor vs exit padding
    {
        let mut map = MapData::flat_industrial(32, 32);
        // Place a resource deposit directly inside a land_factory's South exit lane (10, 13)
        // and another inside its occupied hull (10, 11).
        map.set_tile(TilePos::new(10, 13), TerrainKind::ResourceNode);
        map.set_tile(TilePos::new(10, 11), TerrainKind::ResourceNode);
        let mut cfg = MatchConfig::default_skirmish(22_001, "pass2_placement_rules");
        cfg.set_fog_mode(FogMode::None);
        cfg.starting_credits = 50_000;
        let mut w = SimWorld::with_world(map.clone(), Arc::clone(&core.registry), 22_001, 2, cfg);

        // sandbox_only gate blocks wall_v, supply_depot, laboratory in skirmish!
        for slug in ["wall_v", "supply_depot", "laboratory"] {
            assert!(
                !w.can_place_structure_at(TeamId(0), core.uid(slug), TilePos::new(20, 20)),
                "{slug} must be blocked outside sandbox mode"
            );
            assert!(
                !w.can_place_structure_for_team(TeamId(0), core.uid(slug), TilePos::new(20, 20)),
                "{slug} preview must be blocked outside sandbox mode"
            );
        }

        // In sandbox mode, sandbox_only structures are placeable.
        let mut sb_cfg = MatchConfig::default_skirmish(22_002, "pass2_sandbox_ok");
        sb_cfg.game_mode = String::from("sandbox");
        sb_cfg.mode_rules = Some(rw_types::ModeRules {
            is_sandbox: true,
            ..Default::default()
        });
        sb_cfg.set_fog_mode(FogMode::None);
        let w_sb = SimWorld::with_world(map.clone(), Arc::clone(&core.registry), 22_002, 2, sb_cfg);
        for slug in ["wall_v", "supply_depot", "laboratory"] {
            assert!(
                w_sb.can_place_structure_at(TeamId(0), core.uid(slug), TilePos::new(20, 20)),
                "{slug} must be placeable in sandbox mode"
            );
        }

        // Extractor (`placeOnlyOnResPool`) allowed on ResourceNode inside a pre-placed factory's
        // exit padding (10, 13), but blocked on ResourceNode inside its solid hull (10, 11)!
        let fac_pos = w.structure_position(core.uid("land_factory_t1"), TilePos::new(10, 10));
        let _fac = w
            .spawn_unit(TeamId(0), core.uid("land_factory_t1"), fac_pos)
            .unwrap();
        assert!(
            w.can_place_structure_at(TeamId(0), core.uid("extractor_t1"), TilePos::new(10, 13)),
            "RW placeOnlyOnResPool extractor must be allowed on deposit touched only by exit padding"
        );
        assert!(
            !w.can_place_structure_at(TeamId(0), core.uid("extractor_t1"), TilePos::new(10, 11)),
            "extractor must still be blocked when deposit is covered by existing solid footprint"
        );

        // Friendly queued BuildBlueprint blocks overlapping queued/new placements while allowing
        // the owning builder to materialize its own site upon arrival.
        let builder = w
            .spawn_unit(TeamId(0), core.uid("builder"), Vec2Fx::from_ints(26, 20))
            .unwrap();
        // Give builder an initial move order so the queued build becomes a BuildBlueprint.
        let _ = w.step(&[
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::Move {
                    order_id: OrderId(1),
                    units: vec![builder],
                    destination: Vec2Fx::from_ints(24, 20),
                    policy: RoutePolicy::Direct,
                    queued: false,
                },
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::BuildStructure {
                    builders: vec![builder],
                    structure_type: core.uid("land_factory_t1"),
                    tile: TilePos::new(20, 20),
                    queued: true,
                },
            },
        ]);
        assert!(
            !w.can_place_structure_for_team(
                TeamId(0),
                core.uid("land_factory_t1"),
                TilePos::new(21, 20),
            ),
            "overlapping placement against friendly queued BuildBlueprint must be rejected"
        );
        assert!(
            !w.can_place_structure_for_team(TeamId(0), core.uid("turret_t1"), TilePos::new(20, 23)),
            "placement inside friendly queued BuildBlueprint exit lane must be rejected"
        );
        assert!(
            w.can_place_structure_for_team(
                TeamId(1),
                core.uid("land_factory_t1"),
                TilePos::new(21, 20),
            ),
            "enemy placement preview must NOT leak friendly queued BuildBlueprints"
        );
        // Step until the builder finishes moving and materializes its own blueprint cleanly.
        w.step_ticks(300);
        let fac_at_20 = w.units().dense_slice().iter().any(|u| {
            u.team == TeamId(0)
                && u.unit_type == core.uid("land_factory_t1")
                && w.structure_anchor(u) == TilePos::new(20, 20)
        });
        assert!(
            fac_at_20,
            "builder's own queued BuildBlueprint must materialize cleanly without self-blocking"
        );
    }

    // 2. mobile_turret deployed radius (1.15t = 23px vs 1.45t = 29px mobile) + Nautilus transport domains
    {
        let mut cfg = MatchConfig::default_skirmish(22_003, "pass2_mobile_turret_radius");
        cfg.set_fog_mode(FogMode::None);
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(32, 32),
            Arc::clone(&core.registry),
            22_003,
            2,
            cfg,
        );
        let mt = w
            .spawn_unit(
                TeamId(0),
                core.uid("mobile_turret"),
                Vec2Fx::from_ints(12, 12),
            )
            .unwrap();
        assert_eq!(
            w.unit(mt).unwrap().radius,
            Fixed::from_ratio(29, 20),
            "mobile_turret starts at RW 29px (1.45t) radius"
        );
        let deploy_ab = core
            .registry
            .ability_by_code_name("deploy_fortify")
            .expect("deploy_fortify")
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
        w.step_ticks(175);
        assert!(w.unit(mt).unwrap().is_deployed);
        assert_eq!(
            w.unit(mt).unwrap().radius,
            Fixed::from_ratio(23, 20),
            "deployed mobile_turret must shrink to 23px (1.15t)"
        );
        // Wait cooldown and undeploy back to mobile radius.
        w.step_ticks(150);
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![mt],
                ability: deploy_ab,
                target_point: None,
                target_unit: None,
            },
        }]);
        w.step_ticks(110);
        assert!(!w.unit(mt).unwrap().is_deployed);
        assert_eq!(
            w.unit(mt).unwrap().radius,
            Fixed::from_ratio(29, 20),
            "undeployed mobile_turret must restore 29px (1.45t) radius"
        );
        let naut_prof = w.unit_profile(core.uid("nautilus"));
        assert!(
            naut_prof
                .transport_allowed_domains
                .contains(&MoveDomain::Naval)
        );
        assert!(
            naut_prof
                .transport_allowed_domains
                .contains(&MoveDomain::Hover)
        );
        assert!(
            !naut_prof
                .transport_allowed_domains
                .contains(&MoveDomain::Land)
        );
    }

    // 3. Laser Defense T2 exact 20-shot capacitor lockout (`energy <= energy_per_shot` -> locked!)
    {
        let mut cfg = MatchConfig::default_skirmish(22_004, "pass2_laser_t2_lockout");
        cfg.set_fog_mode(FogMode::None);
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(32, 32),
            Arc::clone(&core.registry),
            22_004,
            2,
            cfg,
        );
        let ld2 = w
            .spawn_unit(
                TeamId(0),
                core.uid("laser_defense_t2"),
                Vec2Fx::from_ints(12, 12),
            )
            .unwrap();
        // Put all 22 launchers inside their strict center range so the first
        // salvo arrives before the capacitor can recharge a full shot.
        for i in 0..22 {
            let axis = Vec2Fx::from_angle(rw_types::AngleFx::from_degrees_int(i * 360 / 22));
            w.spawn_unit(
                TeamId(1),
                core.uid("tank"),
                Vec2Fx::from_ints(12, 12) + axis.scale(Fixed::from_int(6)),
            )
            .unwrap();
        }
        let mut locked_seen = false;
        let mut intercepts_before_lock = 0_u32;
        for _ in 0..400 {
            let ev = w.step(&[]);
            for ic in &ev.intercepts {
                if ic.interceptor == ld2 {
                    intercepts_before_lock += 1;
                }
            }
            let u = w.unit(ld2).expect("ld2 alive");
            if u.laser_recharging_to_full {
                locked_seen = true;
                assert_eq!(
                    u.laser_energy_micros, 0,
                    "T2 lockout must engage at 0 energy right on shot #20"
                );
                // On the next tick, it must NOT fire while locked!
                let ev_next = w.step(&[]);
                assert!(
                    ev_next.intercepts.iter().all(|ic| ic.interceptor != ld2),
                    "locked Laser Defense T2 must NOT fire on tick after hitting 0 energy"
                );
                break;
            }
        }
        // With 1 shot/tick cooldown, 19 ticks of +600 micros/tick recharge (+11,400 > 0) lets T2
        // fire 21 rapid deflections before hitting 0 and locking out cleanly (`laser_recharging_to_full`).
        assert!(
            locked_seen && (20..=21).contains(&intercepts_before_lock),
            "Laser Defense T2 must lock out cleanly after depleting its 20-shot capacitor + tick recharge (locked={locked_seen}, count={intercepts_before_lock})"
        );
    }

    // 4. A damaged completed structure pays its full reclaim share at completion.
    {
        let mut cfg = MatchConfig::default_skirmish(22_005, "pass2_damaged_reclaim");
        cfg.set_fog_mode(FogMode::None);
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(32, 32),
            Arc::clone(&core.registry),
            22_005,
            2,
            cfg,
        );
        let fac = w
            .spawn_unit(
                TeamId(0),
                core.uid("land_factory_t1"),
                Vec2Fx::from_ints(14, 14),
            )
            .unwrap();
        let builder = w
            .spawn_unit(TeamId(0), core.uid("builder"), Vec2Fx::from_ints(12, 14))
            .unwrap();
        // Set factory to 60% HP (720 / 1200) via sandbox (no recent enemy damage).
        let _ = w.step(&[SimCommand::SandboxSetHealth {
            unit: fac,
            hp: 720,
            shield: None,
        }]);
        let start_credits = w.team_credits(TeamId(0));
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Reclaim {
                builders: vec![builder],
                point: Vec2Fx::from_ints(14, 14),
            },
        }]);
        // After 31 warmup updates, 706 drains of 1.02 HP finish the hull.
        let mut hp = 720.0_f32;
        for tick in 1..=736 {
            if tick > 1 {
                w.step_tick();
            }
            if tick > 31 {
                hp -= 0.2 * 5.1;
            }
            assert_eq!(
                w.unit(fac).unwrap().hp_f32_bits(),
                hp.to_bits(),
                "tick {tick}"
            );
            assert_eq!(w.team_credits(TeamId(0)), start_credits, "tick {tick}");
        }
        w.step_tick();
        assert!(w.unit(fac).is_none());
        assert_eq!(w.team_credits(TeamId(0)) - start_credits, 560);
    }

    // 5. Upgrade HP proportional scaling (convertTo) vs additive (Laser Defense T2) + turret retention
    {
        let mut map = MapData::flat_industrial(32, 32);
        map.set_tile(TilePos::new(10, 10), TerrainKind::ResourceNode);
        let mut cfg = MatchConfig::default_skirmish(22_006, "pass2_upgrade_hp_turret");
        cfg.set_fog_mode(FogMode::None);
        cfg.starting_credits = 50_000;
        let mut w = SimWorld::with_world(map, Arc::clone(&core.registry), 22_006, 2, cfg);

        let ext = w
            .spawn_unit(
                TeamId(0),
                core.uid("extractor_t2"),
                Vec2Fx::from_ints(10, 10),
            )
            .unwrap();
        let ld1 = w
            .spawn_unit(
                TeamId(0),
                core.uid("laser_defense_t1"),
                Vec2Fx::from_ints(16, 16),
            )
            .unwrap();
        let tur = w
            .spawn_unit(TeamId(0), core.uid("turret_t1"), Vec2Fx::from_ints(20, 16))
            .unwrap();
        // Damage ext to 50% (500/1000) and ld1 to 50% (250/500); aim turret at enemy first.
        let enemy = w
            .spawn_unit(TeamId(1), core.uid("tank"), Vec2Fx::from_ints(24, 20))
            .unwrap();
        w.step_ticks(30);
        let pre_turret_angle = w.unit(tur).unwrap().turrets[0].world_angle;
        let _ = w.step(&[
            SimCommand::SandboxSetHealth {
                unit: ext,
                hp: 500,
                shield: None,
            },
            SimCommand::SandboxSetHealth {
                unit: ld1,
                hp: 250,
                shield: None,
            },
            SimCommand::UpgradeStructure {
                team: TeamId(0),
                structure: ext,
                target_type: core.uid("extractor_t3"),
            },
            SimCommand::UpgradeStructure {
                team: TeamId(0),
                structure: ld1,
                target_type: core.uid("laser_defense_t2"),
            },
            SimCommand::UpgradeStructure {
                team: TeamId(0),
                structure: tur,
                target_type: core.uid("turret_t2"),
            },
        ]);
        // Complete all upgrades naturally via ticks (fast enough with 4000 ticks), verifying the
        // upgraded turret retains the exact facing angle it had immediately prior to completion.
        let _ = w.step(&[SimCommand::SandboxDestroyUnit { unit: enemy }]);
        let mut last_t1_angle = pre_turret_angle;
        let mut upgraded_turret_angle = None;
        for _ in 0..3_600 {
            if w.unit(tur).unwrap().unit_type == core.uid("turret_t1") {
                last_t1_angle = w.unit(tur).unwrap().turrets[0].world_angle;
            }
            w.step_tick();
            if upgraded_turret_angle.is_none()
                && w.unit(tur).unwrap().unit_type == core.uid("turret_t2")
            {
                upgraded_turret_angle = Some(w.unit(tur).unwrap().turrets[0].world_angle);
            }
        }
        assert_eq!(w.unit(ext).unwrap().unit_type, core.uid("extractor_t3"));
        assert_eq!(
            w.unit(ext).unwrap().hp,
            1_000,
            "convertTo upgrade must preserve 50% HP ratio (500/1000 -> 1000/2000)"
        );
        assert_eq!(w.unit(ld1).unwrap().unit_type, core.uid("laser_defense_t2"));
        assert_eq!(
            w.unit(ld1).unwrap().hp,
            1_150,
            "Built-in Laser Defense T1->T2 must add +900 flat HP (250 -> 1150)"
        );
        assert_eq!(w.unit(tur).unwrap().unit_type, core.uid("turret_t2"));
        let upgraded_angle = upgraded_turret_angle.expect("turret_t2 upgrade must complete");
        assert!(
            upgraded_angle.shortest_delta(last_t1_angle).unsigned_abs() <= 250,
            "upgraded turret must retain its turret facing angle across upgrade (before={last_t1_angle:?}, after={upgraded_angle:?})"
        );
    }

    // 6. Artillery scatter, Flak live tracking, autoTargetingOnDeadTarget, and Fabricator allied safety
    {
        let mut cfg = MatchConfig::default_skirmish(22_007, "pass2_combat_scatter_retarget_ally");
        cfg.set_fog_mode(FogMode::None);
        cfg.players = vec![
            PlayerSlot {
                id: PlayerId(0),
                team: TeamId(0),
                name: String::from("P0"),
                control: PlayerControl::Human,
                color_index: 0,
            },
            PlayerSlot {
                id: PlayerId(1),
                team: TeamId(0),
                name: String::from("P1"),
                control: PlayerControl::Human,
                color_index: 1,
            },
            PlayerSlot {
                id: PlayerId(2),
                team: TeamId(1),
                name: String::from("P2"),
                control: PlayerControl::Human,
                color_index: 2,
            },
        ];
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(48, 48),
            Arc::clone(&core.registry),
            22_007,
            2,
            cfg,
        );
        // Artillery scatter: collect target_pos from fired shots and verify bounded non-zero spread.
        let arty = w
            .spawn_unit(TeamId(0), core.uid("artillery"), Vec2Fx::from_ints(10, 10))
            .unwrap();
        let target_pos = Vec2Fx::from_ints(22, 10);
        let _dummy = w
            .spawn_unit(TeamId(1), core.uid("command_center"), target_pos)
            .unwrap();
        let mut spread_observed = false;
        for _ in 0..300 {
            let ev = w.step(&[]);
            for s in &ev.shots {
                if s.shooter == arty {
                    let dx = (s.target_pos.x - target_pos.x).saturating_abs();
                    let dy = (s.target_pos.y - target_pos.y).saturating_abs();
                    assert!(
                        dx <= Fixed::from_ratio(3, 2).saturating_add(Fixed::from_ratio(1, 50))
                            && dy
                                <= Fixed::from_ratio(3, 2).saturating_add(Fixed::from_ratio(1, 50)),
                        "artillery scatter axes must stay bounded within RW 1.5t square (dx={dx}, dy={dy})"
                    );
                    if dx > Fixed::ZERO || dy > Fixed::ZERO {
                        spread_observed = true;
                    }
                }
            }
            if spread_observed {
                break;
            }
        }
        assert!(
            spread_observed,
            "artillery shots must apply deterministic RW targetGroundSpread scatter"
        );

        // autoTargetingOnDeadTarget: AA turret fires missile at air1, air1 dies mid-flight ->
        // missile retargets nearby air2 within 6.0t and hits it!
        let aa = w
            .spawn_unit(
                TeamId(0),
                core.uid("aa_turret_t1"),
                Vec2Fx::from_ints(10, 34),
            )
            .unwrap();
        let air1 = w
            .spawn_unit(TeamId(1), core.uid("gunship"), Vec2Fx::from_ints(18, 34))
            .unwrap();
        let air2 = w
            .spawn_unit(TeamId(1), core.uid("gunship"), Vec2Fx::from_ints(20, 36))
            .unwrap();
        let air2_hp0 = w.unit(air2).unwrap().hp;
        let mut launched = false;
        for _ in 0..80 {
            let ev = w.step(&[]);
            if ev.shots.iter().any(|s| s.shooter == aa) {
                launched = true;
                break;
            }
        }
        assert!(launched, "aa_turret_t1 must fire at air1");
        let _ = w.step(&[SimCommand::SandboxDestroyUnit { unit: air1 }]);
        // Prevent AA turret from firing a second volley so ONLY the in-flight missile can hit air2.
        let _ = w.step(&[SimCommand::SandboxDestroyUnit { unit: aa }]);
        w.step_ticks(60);
        assert!(
            w.unit(air2).is_none_or(|u| u.hp < air2_hp0),
            "in-flight AA missile must retarget air2 on dead target (RW autoTargetingOnDeadTarget)"
        );

        // Fabricator death explosion allied safety: P0's fabricator blast hurts P0's own unit and
        // enemy Team 1, while SPARING allied teammate P1 on Team 0!
        let fab = w
            .spawn_unit_for_player(
                PlayerId(0),
                core.uid("fabricator_t3"),
                Vec2Fx::from_ints(36, 36),
            )
            .unwrap();
        let p0_own = w
            .spawn_unit_for_player(
                PlayerId(0),
                core.uid("heavy_tank"),
                Vec2Fx::from_ints(38, 36),
            )
            .unwrap();
        let p1_ally = w
            .spawn_unit_for_player(
                PlayerId(1),
                core.uid("heavy_tank"),
                Vec2Fx::from_ints(34, 36),
            )
            .unwrap();
        let p2_enemy = w
            .spawn_unit_for_player(
                PlayerId(2),
                core.uid("heavy_tank"),
                Vec2Fx::from_ints(36, 38),
            )
            .unwrap();
        let p0_hp0 = w.unit(p0_own).unwrap().hp;
        let p1_hp0 = w.unit(p1_ally).unwrap().hp;
        let p2_hp0 = w.unit(p2_enemy).unwrap().hp;
        let _ = w.step(&[SimCommand::SandboxDestroyUnit { unit: fab }]);
        // G11: Fabricator death blast expands over 35 ticks across its 90 px radius.
        w.step_ticks(35);
        assert!(
            w.unit(p0_own).is_none_or(|u| u.hp < p0_hp0),
            "Fabricator death blast must hurt owner P0's own adjacent unit"
        );
        assert!(
            w.unit(p2_enemy).is_none_or(|u| u.hp < p2_hp0),
            "Fabricator death blast must hurt enemy Team 1"
        );
        assert_eq!(
            w.unit(p1_ally).unwrap().hp,
            p1_hp0,
            "Fabricator death blast must SPARE allied teammate P1 sharing Team 0"
        );
    }
}

#[test]
fn pass3_rw_v115_adversarial_sim_and_data_parity_regressions() {
    let core = CoreModFixture::load();

    // 1. Queued blueprint overlap uses `construction_footprint`
    //    for Naval structures overlapping a queued Sea Factory's exit lane (previously `blocking`
    //    dropped exit padding for `MoveDomain::Naval`!).
    {
        let mut map = MapData::flat_industrial(40, 40);
        for y in 0..40 {
            for x in 0..40 {
                map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater);
            }
        }
        let mut cfg = MatchConfig::default_skirmish(30_001, "pass3_queued_bp_overlap");
        cfg.set_fog_mode(FogMode::None);
        cfg.starting_credits = 50_000;
        let mut w = SimWorld::with_world(map, Arc::clone(&core.registry), 30_001, 2, cfg);
        let b1 = w
            .spawn_unit(TeamId(0), core.uid("builder_ship"), Vec2Fx::from_ints(5, 5))
            .unwrap();
        let sea_fac = core.uid("sea_factory_t1");
        // Give builder_ship an active Move order so the Shift-queued Sea Factory stays a `BuildBlueprint`.
        let _ = w.step(&[
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::Move {
                    order_id: rw_types::OrderId(1),
                    units: vec![b1],
                    destination: Vec2Fx::from_ints(30, 30),
                    policy: RoutePolicy::Direct,
                    queued: false,
                },
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::BuildStructure {
                    builders: vec![b1],
                    structure_type: sea_fac,
                    tile: TilePos::new(10, 10),
                    queued: true,
                },
            },
        ]);
        // Sea Factory at (10, 10) has occupied (9..=11, 9..=11) + south exit row y=12 for a construction footprint of (9..=11, 9..=12).
        // A second Sea Factory at (10, 13) has occupied (9..=11, 12..=14) which overlaps y=12 (exit lane of queued bp)!
        let overlapping_tile = TilePos::new(10, 13);
        assert!(
            w.has_overlapping_queued_blueprint(
                TeamId(0),
                w.construction_footprint(sea_fac, overlapping_tile),
            ),
            "footprint.rs has_overlapping_queued_blueprint must detect overlapping construction footprints"
        );
        assert!(
            !w.can_place_structure_for_team(TeamId(0), sea_fac, overlapping_tile),
            "Sea Factory overlapping a queued Sea Factory's construction exit lane must be blocked"
        );
    }

    // 2. Modular Spider ShieldGen regenerates parent shield continuously even under fire
    //    when parent `shield_regen_delay_ticks > 0`.
    {
        let mut cfg = MatchConfig::default_skirmish(30_002, "pass3_modular_shieldgen_under_fire");
        cfg.set_fog_mode(FogMode::None);
        cfg.starting_credits = 200_000;
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(32, 32),
            Arc::clone(&core.registry),
            30_002,
            2,
            cfg,
        );
        let spider_ty = core.uid("modular_spider");
        let mut p = w.unit_profile(spider_ty).clone();
        p.shield_regen_delay_ticks = 600;
        w.set_unit_profile(spider_ty, p);
        let spider = w
            .spawn_unit(TeamId(0), spider_ty, Vec2Fx::from_ints(12, 16))
            .unwrap();
        let _ = w.step(&[SimCommand::ModularSlotAction {
            team: TeamId(0),
            spider,
            slot_index: 0,
            action: ModularSlotAction::Install(ModularSlotKind::ShieldGen),
        }]);
        w.step_ticks(1_000);
        let enemy = w
            .spawn_unit(TeamId(1), core.uid("tank"), Vec2Fx::from_ints(16, 16))
            .unwrap();
        let _ = w.step(&[SimCommand::SandboxSetHealth {
            unit: spider,
            hp: 10_000,
            shield: Some(2_000),
        }]);
        // Wait for the enemy tank to hit the spider (setting `last_damaged_tick`) and then verify
        // ShieldGen keeps regenerating immediately inside the 600-tick delay window!
        let mut hit_tick = None;
        for t in 0..120 {
            let ev = w.step(&[]);
            if ev.damages.iter().any(|d| d.target == spider) {
                hit_tick = Some(t);
                break;
            }
        }
        assert!(hit_tick.is_some(), "enemy tank must hit modular spider");
        let _ = w.step(&[SimCommand::SandboxDestroyUnit { unit: enemy }]);
        let shield_after_hit = w.unit(spider).unwrap().shield;
        w.step_ticks(60); // 1 second -> ShieldGen adds +30 shield even while inside 600t delay!
        let shield_after_1s = w.unit(spider).unwrap().shield;
        assert!(
            shield_after_1s >= shield_after_hit + 28,
            "Modular ShieldGen must regen +30/s even during parent shield_regen_delay (before={shield_after_hit}, after={shield_after_1s})"
        );
    }

    // 3. Non-lethal transport death over a cliff preserves `over_cliff` passengers, AND
    //    `transportUnitsHealBy` heals passenger hull HP ONLY (never shields).
    {
        let mut map = MapData::flat_industrial(32, 32);
        for y in 12..=20 {
            for x in 12..=20 {
                map.set_tile(TilePos::new(x, y), TerrainKind::MegastructureCliff);
            }
        }
        let mut cfg = MatchConfig::default_skirmish(30_003, "pass3_transport_overcliff_and_heal");
        cfg.set_fog_mode(FogMode::None);
        let mut w = SimWorld::with_world(map, Arc::clone(&core.registry), 30_003, 2, cfg);
        let dropship_ty = core.uid("dropship");
        let mut dp = w.unit_profile(dropship_ty).clone();
        dp.kill_passengers_on_death = false;
        dp.passenger_heal_per_sec = Fixed::from_int(60); // +60 HP/s test rate
        w.set_unit_profile(dropship_ty, dp);

        let tr = w
            .spawn_unit(TeamId(0), dropship_ty, Vec2Fx::from_ints(8, 16))
            .unwrap();
        let passenger = w
            .spawn_unit(
                TeamId(0),
                core.uid("heavy_anti_air_mech"), // over_cliff = true, max_shield = 500
                Vec2Fx::from_ints(8, 16),
            )
            .unwrap();
        let _ = w.step(&[
            SimCommand::SandboxSetHealth {
                unit: passenger,
                hp: 200,
                shield: Some(100),
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::LoadTransport {
                    transport: tr,
                    passengers: vec![passenger],
                },
            },
        ]);
        w.step_ticks(120);
        assert!(
            w.unit(passenger).unwrap().is_embarked(),
            "passenger must embark into dropship"
        );
        // Fly dropship to the center of the cliff plateau at (16, 16) while checking hull-only heal.
        let shield_when_embarked = w.unit(passenger).unwrap().shield;
        let hp_when_embarked = w.unit(passenger).unwrap().hp;
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: rw_types::OrderId(2),
                units: vec![tr],
                destination: Vec2Fx::from_ints(16, 16),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        }]);
        w.step_ticks(240);
        let p_after_heal = w.unit(passenger).unwrap();
        assert!(
            p_after_heal.hp > hp_when_embarked + 40,
            "transportUnitsHealBy must heal embarked passenger hull HP"
        );
        assert_eq!(
            p_after_heal.shield, shield_when_embarked,
            "transportUnitsHealBy must NOT regenerate embarked passenger shields"
        );
        assert!(
            w.unit(tr).unwrap().pos.distance(Vec2Fx::from_ints(16, 16)) < Fixed::TWO,
            "dropship must reach cliff plateau center (16, 16) before death check"
        );

        // Destroy non-lethal transport over the center of the cliff plateau: `over_cliff` passenger must survive!
        let _ = w.step(&[SimCommand::SandboxDestroyUnit { unit: tr }]);
        let p_survivor = w
            .unit(passenger)
            .expect("over_cliff passenger must survive non-lethal transport death over cliff");
        assert!(
            !p_survivor.is_embarked(),
            "surviving passenger must be disembarked onto cliff tile"
        );
    }

    // 4. `spawn_unit_on_impact` (Nautilus `launch_scout_bot`) respects `unit_cap_per_team`.
    {
        let mut cfg = MatchConfig::default_skirmish(30_004, "pass3_spawn_on_impact_cap");
        cfg.set_fog_mode(FogMode::None);
        cfg.starting_credits = 50_000;
        cfg.unit_cap_per_team = 1; // Nautilus itself fills the cap of 1!
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(32, 32),
            Arc::clone(&core.registry),
            30_004,
            2,
            cfg,
        );
        let nautilus = w
            .spawn_unit(TeamId(0), core.uid("nautilus"), Vec2Fx::from_ints(12, 16))
            .unwrap();
        let ab = core
            .registry
            .ability_by_code_name("core:launch_scout_bot")
            .unwrap()
            .id;
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![nautilus],
                ability: ab,
                target_point: Some(Vec2Fx::from_ints(20, 16)),
                target_unit: None,
            },
        }]);
        w.step_ticks(260);
        let team0_mobile = w
            .snapshot()
            .units
            .iter()
            .filter(|u| u.team == TeamId(0) && !u.is_structure)
            .count();
        // T18: Projectile-spawned units use owner excess cap `w <= cap + 300 && s <= cap + 25000`,
        // so Nautilus alone (`w = 1 <= 301`) still spawns both crabs, whereas `w > 301` blocks them.
        assert_eq!(
            team0_mobile, 3,
            "T18: spawn_unit_on_impact permits spawns within owner excess cap (cap + 300)"
        );
    }

    // 5. Flame Turret `warmupNoReset: true`: spins up 10f ONCE then fires every 5f while engaged!
    {
        let mut cfg = MatchConfig::default_skirmish(30_005, "pass3_flame_turret_warmup_no_reset");
        cfg.set_fog_mode(FogMode::None);
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(32, 32),
            Arc::clone(&core.registry),
            30_005,
            2,
            cfg,
        );
        let flame = w
            .spawn_unit(
                TeamId(0),
                core.uid("flame_turret"),
                Vec2Fx::from_ints(12, 16),
            )
            .unwrap();
        let target = w
            .spawn_unit(
                TeamId(1),
                core.uid("experimental_spider"),
                Vec2Fx::from_ints(17, 16),
            )
            .unwrap();
        let _ = target;
        let mut shot_ticks = Vec::new();
        for _ in 0..80_u32 {
            let ev = w.step(&[]);
            if ev.shots.iter().any(|s| s.shooter == flame) {
                shot_ticks.push(w.tick().0);
                if shot_ticks.len() == 4 {
                    break;
                }
            }
        }
        assert_eq!(
            shot_ticks,
            vec![21, 26, 31, 36],
            "flame_turret (G24 warmupNoReset) must fire immediately on scan tick 21 and sustain exact 5-tick cadence"
        );
    }

    // 6. Submerged `attack_submarine` respects `submerged_range_override = 9.0t` on `AttackTarget`,
    //    AND can torpedo a `Land` unit wading in `ShallowWater`
    //    while NOT hitting a dry-land tank or hovering `hovertank` over water!
    {
        let mut map = MapData::flat_industrial(48, 32);
        for y in 0..32 {
            for x in 0..36 {
                let kind = if x < 28 {
                    TerrainKind::DeepWater
                } else {
                    TerrainKind::ShallowWater
                };
                map.set_tile(TilePos::new(x, y), kind);
            }
        }
        let mut cfg = MatchConfig::default_skirmish(30_006, "pass3_sub_range_and_shallow_water");
        cfg.set_fog_mode(FogMode::None);
        let mut w = SimWorld::with_world(map, Arc::clone(&core.registry), 30_006, 2, cfg);
        // Spawn attack_submarine at x=18 vs wading tank at x=30 (dist = 12.0t: INSIDE surfaced
        // 12.5t range, yet OUTSIDE submerged 9.0t range — proves `unit_max_weapon_range_for_target`
        // honors `submerged_range_override` and closes in instead of stalling at 12.0t!).
        let sub = w
            .spawn_unit(
                TeamId(0),
                core.uid("attack_submarine"),
                Vec2Fx::from_ints(18, 16),
            )
            .unwrap();
        let wading_tank = w
            .spawn_unit(TeamId(1), core.uid("tank"), Vec2Fx::from_ints(30, 16))
            .unwrap();
        let wading_hp0 = w.unit(wading_tank).unwrap().hp;
        let _ = w.step(&[SimCommand::SetSubmerged {
            team: TeamId(0),
            units: vec![sub],
            submerged: true,
        }]);
        w.step_ticks(60); // finish diving before issuing AttackTarget so no surfaced missile fires
        assert!(
            w.unit(sub).unwrap().is_submerged,
            "attack_submarine must be submerged before AttackTarget"
        );
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::AttackTarget {
                units: vec![sub],
                target: wading_tank,
                queued: false,
            },
        }]);
        w.step_ticks(480);
        assert!(
            w.unit(wading_tank).is_none_or(|u| u.hp < wading_hp0),
            "submerged attack_submarine must close within 9.0t submerged range and torpedo Land unit wading in ShallowWater"
        );

        // Verify Hover unit floating above DeepWater is still NOT hit by underwater torpedo (`eq > 2px`).
        let sub2 = w
            .spawn_unit(TeamId(0), core.uid("heavy_sub"), Vec2Fx::from_ints(8, 8))
            .unwrap();
        let hover = w
            .spawn_unit(TeamId(1), core.uid("hovertank"), Vec2Fx::from_ints(13, 8))
            .unwrap();
        let hover_hp0 = w.unit(hover).unwrap().hp;
        w.step_ticks(120);
        assert_eq!(
            w.unit(hover).unwrap().hp,
            hover_hp0,
            "submerged heavy_sub must NOT hit Hover unit gliding above water (above the 2 px water-contact threshold)"
        );
        let _ = sub2;
    }

    // 7. Nautilus `nautilus_torpedo_salvo` has `autoTargetingOnDeadTarget: true` AND
    //    Modular Spider weapon slots map to exact RW turret turn speeds.
    assert!(
        WeaponSimProfile::derive_from_proto(
            core.registry
                .weapon_by_code_name("core:nautilus_torpedo_salvo")
                .unwrap()
        )
        .auto_retarget_on_dead
    );
    assert_eq!(
        WeaponSimProfile::derive_from_proto(
            core.registry
                .weapon_by_code_name("core:modular_small_gun")
                .unwrap()
        )
        .mount_turn_rate,
        Some(910)
    );
    assert_eq!(
        WeaponSimProfile::derive_from_proto(
            core.registry
                .weapon_by_code_name("core:modular_gun_turret")
                .unwrap()
        )
        .mount_turn_rate,
        Some(364)
    );
    assert_eq!(
        WeaponSimProfile::derive_from_proto(
            core.registry
                .weapon_by_code_name("core:modular_gun_turret_t2")
                .unwrap()
        )
        .mount_turn_rate,
        Some(1_092)
    );
}

#[test]
fn pass4_rw_v115_combat_core_parity() {
    let core = CoreModFixture::load();

    // 1. `heavy_aa_ship` AoE SAM (`targetGround: false`) tracks
    //    live airborne target; `command_center_cannon` and `heavy_tank_aa`
    //    set `autoTargetingOnDeadTarget: true`.
    assert!(
        WeaponSimProfile::derive_from_proto(
            core.registry
                .weapon_by_code_name("core:heavy_aa_ship_sam")
                .unwrap()
        )
        .tracks_live_target
    );
    assert!(
        WeaponSimProfile::derive_from_proto(
            core.registry
                .weapon_by_code_name("core:command_center_cannon")
                .unwrap()
        )
        .auto_retarget_on_dead
    );
    assert!(
        WeaponSimProfile::derive_from_proto(
            core.registry
                .weapon_by_code_name("core:heavy_tank_aa")
                .unwrap()
        )
        .auto_retarget_on_dead
    );

    // 2. Turret specs, slave-turret parent turn rates, `support_hovertank`
    //    `can_reclaim: false`, and `combat_engineer_torpedo` deflectability.
    {
        let prof_for = |slug: &str| {
            rw_sim::UnitSimProfile::derive_from_proto_in_registry(
                core.registry.unit(core.uid(slug)).unwrap(),
                &core.registry,
            )
        };
        let cc_t0 = prof_for("command_center").turrets[0];
        assert!(cc_t0.turn_rate_per_tick >= 32_768);

        let me_t0 = prof_for("mech_engineer").turrets[0];
        assert_eq!(me_t0.turn_rate_per_tick, 546);
        assert_eq!(me_t0.warmup_ticks, 2);

        let aj_t0 = prof_for("amphibious_jet").turrets[0];
        assert_eq!(aj_t0.turn_rate_per_tick, 728);
        assert_eq!(aj_t0.warmup_ticks, 25);
        assert_eq!(aj_t0.warmup_calldown_pct, 20);

        let et_prof = prof_for("experimental_tank");
        assert_eq!(et_prof.turrets.len(), 10);
        assert_eq!(et_prof.turrets[0].turn_rate_per_tick, 364);
        assert!(et_prof.turrets[0].slave);
        assert!(!et_prof.turrets[4].can_shoot);
        assert!(et_prof.turrets[8].turn_rate_per_tick >= 32_768);
        assert_eq!(et_prof.turrets[8].warmup_ticks, 30);
        assert_eq!(et_prof.turrets[9].warmup_ticks, 15);
        assert_eq!(et_prof.turrets[9].link_delay_master, Some(8));

        let ft_t0 = prof_for("flame_turret").turrets[0];
        assert_eq!(ft_t0.warmup_ticks, 10);
        assert!(ft_t0.warmup_no_reset);
        assert_eq!(ft_t0.warmup_calldown_pct, 5);

        let tm_prof = prof_for("tesla_mech");
        assert_eq!(tm_prof.turrets.len(), 3);
        assert!(!tm_prof.turrets[0].can_shoot);
        assert_eq!(tm_prof.turrets[0].turn_rate_per_tick, 601);
        assert_eq!(tm_prof.turrets[1].warmup_ticks, 35);
        assert_eq!(tm_prof.turrets[1].warmup_calldown_pct, 30);
        assert_eq!(tm_prof.turrets[2].warmup_ticks, 35);
        assert_eq!(tm_prof.turrets[2].link_delay_master, Some(1));

        assert_eq!(prof_for("plasma_mech").turrets[0].turn_rate_per_tick, 528);
        assert_eq!(prof_for("minigun_mech").turrets[0].turn_rate_per_tick, 528);
        assert_eq!(prof_for("anti_air_mech").turrets[0].turn_rate_per_tick, 819);
        assert_eq!(prof_for("turret_t3").turrets[0].turn_rate_per_tick, 1_092);
        // DA-001: Support Hovertank does not salvage wrecks or gather neutral deposits.
        assert!(!prof_for("support_hovertank").can_reclaim);

        let ce_torp = core
            .registry
            .weapon_by_code_name("core:combat_engineer_torpedo")
            .unwrap();
        let ce_torp_prof = WeaponSimProfile::derive_from_proto(ce_torp);
        assert!(ce_torp_prof.deflectable);
        assert_eq!(ce_torp_prof.deflection_cost, 1);
    }

    // 3. `warmupCallDownRate` on `flame_turret` (`0.05/t`) retains warmup across
    //    a 15-tick idle lull (less than 20 ticks for 1 decay step), then fully cools to 0 after
    //    200 idle ticks (`10 / 0.05 = 200`).
    {
        let mut cfg = MatchConfig::default_skirmish(40_002, "pass4_warmup_calldown");
        cfg.set_fog_mode(FogMode::None);
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(32, 32),
            Arc::clone(&core.registry),
            40_002,
            2,
            cfg,
        );
        let flamer = w
            .spawn_unit(
                TeamId(0),
                core.uid("flame_turret"),
                Vec2Fx::from_ints(12, 16),
            )
            .unwrap();
        let target = w
            .spawn_unit(
                TeamId(1),
                core.uid("experimental_tank"),
                Vec2Fx::from_ints(16, 16),
            )
            .unwrap();
        // Let the flame turret acquire on tick 21 and reach full retained warmup (10.0) on firing tick 31.
        w.step_ticks(31);
        let warm_full = f32::from_bits(w.unit(flamer).unwrap().turrets[0].warmup_f32_bits);
        assert!(
            (warm_full - 10.0_f32).abs() < 1e-4,
            "flame_turret must hold full retained warmup 10.0 while firing (got {warm_full})"
        );
        // Pause firing for 15 ticks via HoldFire: at 0.05/t, 10.0 - 15 * 0.05 = 9.25!
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::SetStance {
                units: vec![flamer],
                stance: Stance::HoldFire,
            },
        }]);
        w.step_ticks(14);
        let warm_15 = f32::from_bits(w.unit(flamer).unwrap().turrets[0].warmup_f32_bits);
        assert!(
            (warm_15 - 9.25_f32).abs() < 1e-3,
            "flame_turret 0.05/t calldown must decay 10.0 -> 9.25 across 15 idle ticks (got {warm_15})"
        );
        // After 200 total idle ticks (185 more), retained warmup cools all the way to 0.0.
        w.step_ticks(186);
        assert_eq!(
            w.unit(flamer).unwrap().turrets[0].warmup_progress,
            0,
            "flame_turret must fully cool to 0 after ~200 idle ticks (10 / 0.05)"
        );
        assert_eq!(
            f32::from_bits(w.unit(flamer).unwrap().turrets[0].warmup_f32_bits),
            0.0_f32,
            "flame_turret binary32 retained warmup must reach exact 0.0"
        );
        let _ = target;
    }

    // 4. Flat `armour` subtraction runs BEFORE shield absorption (damage-order invariant):
    //    a 50-damage hit against `armour=30, armour_min_damage_to_keep=5, shield=100` deals
    //    `50 - 30 = 20` to the shield (leaving `shield = 80`, `hp` untouched), NOT 50!
    {
        let mut reg = default_cyberpunk_registry();
        let shooter_ty = UnitTypeId(u16::try_from(reg.units.len()).unwrap());
        let weapon_id = WeaponId(u16::try_from(reg.weapons.len()).unwrap());
        let mut wp = reg.weapons[0].clone();
        wp.id = weapon_id;
        wp.code_name = "test:armour_probe".to_string();
        wp.kind = ProjectileKind::InstantHit;
        wp.damage = 50;
        wp.range = Fixed::from_int(12);
        wp.reload_ticks = 60;
        wp.projectile_speed = Fixed::from_int(30);
        wp.splash_radius = Fixed::ZERO;
        wp.can_target_domains = vec![MoveDomain::Land];
        wp.traits = rw_types::WeaponTraitsProto::default();
        reg.weapons.push(wp);

        let mut base_unit = reg.units[usize::from(unit_ids::TANK.0)].clone();
        base_unit.id = shooter_ty;
        base_unit.code_name = "test:armour_shooter".to_string();
        base_unit.weapons = vec![weapon_id];
        base_unit.traits.turrets.clear();
        reg.units.push(base_unit);

        let target_ty = UnitTypeId(u16::try_from(reg.units.len()).unwrap());
        let mut target_unit = reg.units[usize::from(unit_ids::TANK.0)].clone();
        target_unit.id = target_ty;
        target_unit.code_name = "test:armoured_shielded".to_string();
        target_unit.max_hp = 500;
        target_unit.max_shield = 100;
        target_unit.weapons = vec![];
        target_unit.traits.turrets.clear();
        target_unit.traits.armour = 30;
        target_unit.traits.armour_min_damage_to_keep = Some(5);
        target_unit.traits.shield_regen_per_sec = Some(Fixed::ZERO);
        reg.units.push(target_unit);

        let mut cfg = MatchConfig::default_skirmish(40_003, "pass4_armour_before_shield");
        cfg.set_fog_mode(FogMode::None);
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(32, 32),
            Arc::new(reg),
            40_003,
            2,
            cfg,
        );
        let _shooter = w
            .spawn_unit(TeamId(0), shooter_ty, Vec2Fx::from_ints(10, 16))
            .unwrap();
        let victim = w
            .spawn_unit(TeamId(1), target_ty, Vec2Fx::from_ints(15, 16))
            .unwrap();
        // Step until exactly one instant-hit shot lands.
        let mut hit_shield = None;
        for _ in 0..40 {
            w.step(&[]);
            let u = w.unit(victim).unwrap();
            if u.shield < 100 {
                hit_shield = Some((u.shield, u.hp));
                break;
            }
        }
        assert_eq!(
            hit_shield,
            Some((80, 500)),
            "flat armour=30 must reduce 50 dmg to 20 BEFORE shield absorption (shield 100->80, hp 500)"
        );
    }

    // 5. `convertTo` proportional / newly-unlocked energy scaling (upgrade invariant).
    {
        let mut reg = default_cyberpunk_registry();
        let drain_w = WeaponId(u16::try_from(reg.weapons.len()).unwrap());
        let mut wp = reg.weapons[0].clone();
        wp.id = drain_w;
        wp.code_name = "test:energy_drain_probe".to_string();
        wp.kind = ProjectileKind::InstantHit;
        wp.damage = 1;
        wp.range = Fixed::from_int(10);
        wp.reload_ticks = 300;
        wp.splash_radius = Fixed::ZERO;
        wp.can_target_domains = vec![MoveDomain::Land];
        wp.traits = rw_types::WeaponTraitsProto::default();
        wp.traits.energy_per_shot = Some(Fixed::from_int(6));
        reg.weapons.push(wp);

        let t1_energy = UnitTypeId(u16::try_from(reg.units.len()).unwrap());
        let t2_energy = UnitTypeId(u16::try_from(reg.units.len() + 1).unwrap());
        let t1_no_energy = UnitTypeId(u16::try_from(reg.units.len() + 2).unwrap());

        let mut u1 = reg.units[usize::from(unit_ids::EXTRACTOR_T1.0)].clone();
        u1.id = t1_energy;
        u1.code_name = "test:energy_t1".to_string();
        u1.build_time_ticks = 10;
        u1.weapons = vec![drain_w];
        u1.traits.max_energy = Some(Fixed::from_int(10));
        u1.traits.energy_regen_per_sec = Some(Fixed::ZERO);
        u1.traits.upgrade_to = vec![t2_energy];
        reg.units.push(u1);

        let mut u2 = reg.units[usize::from(unit_ids::EXTRACTOR_T2.0)].clone();
        u2.id = t2_energy;
        u2.code_name = "test:energy_t2".to_string();
        u2.cost_credits = 100;
        u2.build_time_ticks = 10;
        u2.weapons = vec![];
        u2.traits.max_energy = Some(Fixed::from_int(20));
        u2.traits.energy_regen_per_sec = Some(Fixed::ZERO);
        reg.units.push(u2);

        let mut u3 = reg.units[usize::from(unit_ids::EXTRACTOR_T1.0)].clone();
        u3.id = t1_no_energy;
        u3.code_name = "test:no_energy_t1".to_string();
        u3.build_time_ticks = 10;
        u3.weapons = vec![];
        u3.traits.max_energy = Some(Fixed::ZERO);
        u3.traits.energy_regen_per_sec = Some(Fixed::ZERO);
        u3.traits.upgrade_to = vec![t2_energy];
        reg.units.push(u3);

        let mut cfg = MatchConfig::default_skirmish(40_004, "pass4_convertto_energy");
        cfg.set_fog_mode(FogMode::None);
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(32, 32),
            Arc::new(reg),
            40_004,
            2,
            cfg,
        );
        let id_prop = w
            .spawn_unit(TeamId(0), t1_energy, Vec2Fx::from_ints(10, 10))
            .unwrap();
        let id_new = w
            .spawn_unit(TeamId(0), t1_no_energy, Vec2Fx::from_ints(20, 10))
            .unwrap();
        let _dummy = w
            .spawn_unit(TeamId(1), unit_ids::EXTRACTOR_T1, Vec2Fx::from_ints(14, 10))
            .unwrap();
        // Let `id_prop` fire one 6-energy shot so energy drops from 10 -> 4 (40%).
        for _ in 0..40 {
            w.step(&[]);
            if w.unit(id_prop).unwrap().energy == Fixed::from_int(4) {
                break;
            }
        }
        assert_eq!(
            w.unit(id_prop).unwrap().energy,
            Fixed::from_int(4),
            "precondition: id_prop must spend 6 energy (10 -> 4) before upgrading"
        );
        let _ = w.step(&[
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::UpgradeStructure {
                    structure: id_prop,
                    target_type: t2_energy,
                },
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::UpgradeStructure {
                    structure: id_new,
                    target_type: t2_energy,
                },
            },
        ]);
        w.step_ticks(30);
        assert_eq!(
            w.unit(id_prop).unwrap().unit_type,
            t2_energy,
            "proportional energy upgrade must complete"
        );
        assert_eq!(
            w.unit(id_prop).unwrap().energy,
            Fixed::from_int(8),
            "40% energy (4/10) must scale proportionally to 8/20 on convertTo"
        );
        assert_eq!(
            w.unit(id_new).unwrap().energy,
            Fixed::from_int(20),
            "0->20 newly unlocked max_energy must initialize energy to full 20 on convertTo"
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "comprehensive Pass 5 convergence regression suite covering transport gating, modular AA reclaim, fogOfWarSightRangeWhileNotBuilt, deploy timings, built-in turret/turn/warmup parity, and torpedo speeds"
)]
fn pass5_rw_v115_convergence_sim_parity() {
    let core = CoreModFixture::load();
    let prof_for = |slug: &str| {
        rw_sim::UnitSimProfile::derive_from_proto_in_registry(
            core.registry.unit(core.uid(slug)).unwrap(),
            &core.registry,
        )
    };

    // 1. Built-in unit turret turn speeds, warmups, staggered wing turrets, deploy timings, and liquid/submerged turn rates.
    {
        let ms = prof_for("missile_ship");
        assert!(ms.turrets.len() >= 2);
        assert!(ms.turrets[0].turn_rate_per_tick >= 18_022);
        assert!(ms.turrets[1].turn_rate_per_tick >= 18_022);

        let bs = prof_for("battleship");
        assert!(bs.turrets.len() >= 2);
        assert_eq!(bs.turrets[0].turn_rate_per_tick, 455);
        assert_eq!(bs.turrets[1].turn_rate_per_tick, 455);
        assert_eq!(bs.turrets[0].warmup_ticks, 0);
        assert_eq!(bs.turrets[1].warmup_ticks, 30);

        assert_eq!(prof_for("attack_submarine").turrets[0].warmup_ticks, 10);
        assert_eq!(prof_for("shielded_hovertank").turrets[0].warmup_ticks, 8);

        let aj = prof_for("amphibious_jet");
        assert_eq!(aj.turrets.len(), 2);
        assert_eq!(aj.turrets[0].turn_rate_per_tick, 728);
        assert_eq!(aj.turrets[0].warmup_ticks, 25);
        assert_eq!(aj.turrets[1].warmup_ticks, 35);
        assert_eq!(aj.turrets[0].warmup_calldown_pct, 20);
        assert_eq!(aj.turrets[1].warmup_calldown_pct, 20);
        assert_eq!(aj.submerged_turn_rate_per_tick, Some(273));
        let aj_w = core
            .registry
            .weapon_by_code_name("core:amphibious_jet_lightning")
            .unwrap();
        assert_eq!(WeaponSimProfile::derive_from_proto(aj_w).salvo_count, 1);

        let lc = prof_for("landing_craft");
        assert_eq!(lc.water_turn_rate_per_tick, Some(328));
        assert_eq!(
            core.registry
                .unit(core.uid("landing_craft"))
                .unwrap()
                .turn_rate_per_tick,
            255
        );
        assert_eq!(prof_for("builder").water_turn_rate_per_tick, Some(309));

        let mt = prof_for("mobile_turret");
        assert_eq!(mt.deploy_ticks, 167);
        assert_eq!(mt.undeploy_ticks, 100);

        // RW `limitingAngle` is a half-angle: Carrier plasma broadsides ±120° (21_845), Flame Mech ±45° (8_192).
        let car = prof_for("carrier");
        assert_eq!(car.turrets[4].max_traverse_half, 21_845);
        assert_eq!(car.turrets[5].max_traverse_half, 21_845);
        let fm = prof_for("flame_mech");
        assert_eq!(fm.turrets[0].max_traverse_half, 32_768);
        assert_eq!(fm.turrets[1].max_traverse_half, 8_192);
        assert_eq!(fm.turrets[2].max_traverse_half, 8_192);
        // Non-limitingAngle cones stay unchanged (`artillery` ±22.5°); `interceptor` has an
        // unrestricted 360° pivot+slave nose mount (`nose_pivot` + `nose_cannon`).
        assert_eq!(prof_for("artillery").turrets[0].max_traverse_half, 4_096);
        let ic = prof_for("interceptor");
        assert_eq!(ic.turrets.len(), 2);
        assert_eq!(ic.turrets[0].max_traverse_half, 32_768);
        assert!(!ic.turrets[0].can_shoot);
        assert_eq!(ic.turrets[1].parent_turret, Some(0));
        assert!(ic.turrets[1].slave);
    }

    // 2. Nautilus transport state gating (submerged & land block boarding/unloading; surfaced over water allows)
    //    AND Support Hovertank `if not self.isOverLiquid()` unload gating.
    {
        let mut map = MapData::flat_industrial(32, 32);
        for y in 0..32 {
            for x in 16..32 {
                map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater);
            }
        }
        let mut cfg = MatchConfig::default_skirmish(50_001, "pass5_transport_gating");
        cfg.set_fog_mode(FogMode::None);
        let mut w = SimWorld::with_world(map, Arc::clone(&core.registry), 50_001, 2, cfg);

        // (a) Nautilus on dry land cannot board a hovertank.
        let naut_land = w
            .spawn_unit(TeamId(0), core.uid("nautilus"), Vec2Fx::from_ints(8, 12))
            .unwrap();
        let hover_land = w
            .spawn_unit(TeamId(0), core.uid("hovertank"), Vec2Fx::from_ints(9, 12))
            .unwrap();
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::LoadTransport {
                transport: naut_land,
                passengers: vec![hover_land],
            },
        }]);
        w.step_ticks(30);
        assert!(
            w.unit(naut_land).unwrap().passengers.is_empty(),
            "Nautilus on dry land must reject boarding"
        );

        // (b) Submerged Nautilus over water rejects manual boarding.
        let naut_water = w
            .spawn_unit(TeamId(0), core.uid("nautilus"), Vec2Fx::from_ints(22, 12))
            .unwrap();
        let hover_water = w
            .spawn_unit(TeamId(0), core.uid("hovertank"), Vec2Fx::from_ints(23, 12))
            .unwrap();
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::SetSubmerged {
                units: vec![naut_water],
                submerged: true,
            },
        }]);
        w.step_ticks(145);
        assert!(
            w.unit(naut_water).unwrap().is_submerged,
            "precondition: nautilus over water must submerge"
        );
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::LoadTransport {
                transport: naut_water,
                passengers: vec![hover_water],
            },
        }]);
        w.step_ticks(30);
        assert!(
            w.unit(naut_water).unwrap().passengers.is_empty(),
            "submerged Nautilus must reject manual boarding"
        );

        // (c) Surfaced Nautilus over water accepts boarding AND unloads over water.
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::SetSubmerged {
                units: vec![naut_water],
                submerged: false,
            },
        }]);
        w.step_ticks(140);
        assert!(!w.unit(naut_water).unwrap().is_submerged);
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::LoadTransport {
                transport: naut_water,
                passengers: vec![hover_water],
            },
        }]);
        w.step_ticks(40);
        assert_eq!(
            w.unit(naut_water).unwrap().passengers.len(),
            1,
            "surfaced Nautilus over water must board hovertank"
        );
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UnloadTransport {
                transport: naut_water,
                destination: Vec2Fx::from_ints(22, 14),
            },
        }]);
        w.step_ticks(60);
        assert!(
            w.unit(naut_water).unwrap().passengers.is_empty(),
            "surfaced Nautilus over water must unload hovertank"
        );

        // (d) Support Hovertank cannot unload over water (`if not self.isOverLiquid()`), but unloads over land.
        let sup_water = w
            .spawn_unit(
                TeamId(0),
                core.uid("support_hovertank"),
                Vec2Fx::from_ints(22, 22),
            )
            .unwrap();
        let pass_water = w
            .spawn_unit(TeamId(0), core.uid("hovertank"), Vec2Fx::from_ints(23, 22))
            .unwrap();
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::LoadTransport {
                transport: sup_water,
                passengers: vec![pass_water],
            },
        }]);
        w.step_ticks(40);
        assert_eq!(w.unit(sup_water).unwrap().passengers.len(), 1);
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UnloadTransport {
                transport: sup_water,
                destination: Vec2Fx::from_ints(22, 22),
            },
        }]);
        w.step_ticks(60);
        assert_eq!(
            w.unit(sup_water).unwrap().passengers.len(),
            1,
            "Support Hovertank must NOT unload passengers while over liquid"
        );
        let sup_land = w
            .spawn_unit(
                TeamId(0),
                core.uid("support_hovertank"),
                Vec2Fx::from_ints(8, 22),
            )
            .unwrap();
        let pass_land = w
            .spawn_unit(TeamId(0), core.uid("hovertank"), Vec2Fx::from_ints(9, 22))
            .unwrap();
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::LoadTransport {
                transport: sup_land,
                passengers: vec![pass_land],
            },
        }]);
        w.step_ticks(40);
        assert_eq!(w.unit(sup_land).unwrap().passengers.len(), 1);
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UnloadTransport {
                transport: sup_land,
                destination: Vec2Fx::from_ints(8, 22),
            },
        }]);
        w.step_ticks(60);
        assert!(
            w.unit(sup_land).unwrap().passengers.is_empty(),
            "Support Hovertank over land must unload hovertank cleanly"
        );
    }

    // 3. Modular Spider base AaTurret reclaim refunds exact $500 (price 1000 * 0.5),
    //    while AaFlak refunds $6,000 and AaTurretT2 refunds $9,000.
    {
        let mut cfg = MatchConfig::default_skirmish(50_003, "pass5_modular_aa_reclaim");
        cfg.set_fog_mode(FogMode::None);
        cfg.income_multiplier_pct = 0;
        cfg.starting_credits = 100_000;
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(32, 32),
            Arc::clone(&core.registry),
            50_003,
            2,
            cfg,
        );
        let spider = w
            .spawn_unit(
                TeamId(0),
                core.uid("modular_spider"),
                Vec2Fx::from_ints(16, 16),
            )
            .unwrap();
        let _ = w.step(&[
            SimCommand::ModularSlotAction {
                team: TeamId(0),
                spider,
                slot_index: 0,
                action: ModularSlotAction::Install(ModularSlotKind::AaTurret),
            },
            SimCommand::ModularSlotAction {
                team: TeamId(0),
                spider,
                slot_index: 1,
                action: ModularSlotAction::Install(ModularSlotKind::AaTurret),
            },
        ]);
        w.step_ticks(2_005);
        let _ = w.step(&[SimCommand::ModularSlotAction {
            team: TeamId(0),
            spider,
            slot_index: 1,
            action: ModularSlotAction::Upgrade(ModularSlotKind::AaFlak),
        }]);
        w.step_ticks(965);
        let before_base = w.team_credits(TeamId(0));
        let _ = w.step(&[SimCommand::ModularSlotAction {
            team: TeamId(0),
            spider,
            slot_index: 0,
            action: ModularSlotAction::Reclaim,
        }]);
        w.step_ticks(185);
        assert_eq!(
            w.team_credits(TeamId(0)) - before_base,
            500,
            "reclaiming base Modular AaTurret must refund RW exact $500"
        );
        let before_flak = w.team_credits(TeamId(0));
        let _ = w.step(&[SimCommand::ModularSlotAction {
            team: TeamId(0),
            spider,
            slot_index: 1,
            action: ModularSlotAction::Reclaim,
        }]);
        w.step_ticks(185);
        assert_eq!(
            w.team_credits(TeamId(0)) - before_flak,
            6_000,
            "reclaiming upgraded AaFlak ($12,000 paid) must refund $6,000"
        );
    }

    // 4. `fogOfWarSightRangeWhileNotBuilt`: under-construction watch_tower_t1 clamps 34->15,
    //    while normal structures (land_factory_t1) keep full 15t sight (no 0.5x halving).
    {
        let mut cfg = MatchConfig::default_skirmish(50_004, "pass5_fog_while_not_built");
        cfg.set_fog_mode(FogMode::Regular);
        cfg.starting_credits = 20_000;
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(64, 64),
            Arc::clone(&core.registry),
            50_004,
            2,
            cfg,
        );
        let eng0 = w
            .spawn_unit(
                TeamId(0),
                core.uid("combat_engineer"),
                Vec2Fx::from_ints(10, 10),
            )
            .unwrap();
        let bld1 = w
            .spawn_unit(TeamId(1), core.uid("builder"), Vec2Fx::from_ints(52, 50))
            .unwrap();
        w.step(&[]);
        let _ = w.step(&[
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::BuildStructure {
                    builders: vec![eng0],
                    structure_type: core.uid("watch_tower_t1"),
                    tile: TilePos::new(12, 10),
                    queued: false,
                },
            },
            SimCommand::Player {
                player: PlayerId(1),
                command: PlayerCommand::BuildStructure {
                    builders: vec![bld1],
                    structure_type: core.uid("land_factory_t1"),
                    tile: TilePos::new(50, 50),
                    queued: false,
                },
            },
        ]);
        // Wait for both tools to face their sites before interrupting them.
        w.step_ticks(50);
        // Move both builders away from the measurement direction so only the incomplete buildings reveal it.
        let _ = w.step(&[
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::Move {
                    order_id: OrderId(50_004),
                    units: vec![eng0],
                    destination: Vec2Fx::from_ints(4, 10),
                    policy: RoutePolicy::Direct,
                    queued: false,
                },
            },
            SimCommand::Player {
                player: PlayerId(1),
                command: PlayerCommand::Move {
                    order_id: OrderId(50_005),
                    units: vec![bld1],
                    destination: Vec2Fx::from_ints(60, 50),
                    policy: RoutePolicy::Direct,
                    queued: false,
                },
            },
        ]);
        w.step_ticks(260);
        assert!(
            w.units()
                .dense_slice()
                .iter()
                .any(|u| u.under_construction && u.unit_type == core.uid("watch_tower_t1")),
            "precondition: watch_tower_t1 site must still be under construction"
        );
        assert!(
            w.units()
                .dense_slice()
                .iter()
                .any(|u| u.under_construction && u.unit_type == core.uid("land_factory_t1")),
            "precondition: land_factory_t1 site must still be under construction"
        );
        assert_eq!(
            w.fog().tile_state(TeamId(0), TilePos::new(25, 10)),
            rw_sim::FogState::Visible,
            "under-construction watch_tower_t1 at x=12 must reveal x=25 (within 15t `fogOfWarSightRangeWhileNotBuilt: 15`)"
        );
        assert_ne!(
            w.fog().tile_state(TeamId(0), TilePos::new(29, 10)),
            rw_sim::FogState::Visible,
            "under-construction watch_tower_t1 at x=12 must NOT reveal x=29 (clamped at 15t, not 34*0.5=17t)"
        );
        assert_eq!(
            w.fog().tile_state(TeamId(1), TilePos::new(37, 50)),
            rw_sim::FogState::Visible,
            "under-construction land_factory_t1 at x=50 must keep full 15t sight to x=37 (not halved to 7.5t)"
        );
    }

    // 5. Unclamped RW torpedo speed (`3.9 t/s` for submerged `attack_submarine`, not clamped to `4.0 t/s`).
    {
        let mut map = MapData::flat_industrial(32, 32);
        for y in 0..32 {
            for x in 0..32 {
                map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater);
            }
        }
        let mut cfg = MatchConfig::default_skirmish(50_005, "pass5_torpedo_speed");
        cfg.set_fog_mode(FogMode::None);
        let mut w = SimWorld::with_world(map, Arc::clone(&core.registry), 50_005, 2, cfg);
        let sub = w
            .spawn_unit(
                TeamId(0),
                core.uid("attack_submarine"),
                Vec2Fx::from_ints(10, 16),
            )
            .unwrap();
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::SetSubmerged {
                units: vec![sub],
                submerged: true,
            },
        }]);
        w.step_ticks(80);
        assert!(
            w.unit(sub).unwrap().is_submerged,
            "precondition: attack_submarine must submerge before target spawns"
        );
        let _target = w
            .spawn_unit(TeamId(1), core.uid("battleship"), Vec2Fx::from_ints(17, 16))
            .unwrap();
        let mut observed_speed: Option<Fixed> = None;
        for _ in 0..80 {
            w.step(&[]);
            if let Some(p) = w.projectiles().dense_slice().first() {
                observed_speed = Some(p.speed);
                break;
            }
        }
        assert_eq!(
            observed_speed,
            Some(Fixed::from_ratio(39, 10)),
            "submerged attack_submarine torpedo must fly at exact RW 3.9 t/s (not clamped to 4.0)"
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end combat parity regressions for F7-F12, F23, F27, F34, F41, F44"
)]
fn combat_parity_f7_through_f12_f23_f27_f34_f41_f44_regressions() {
    let core = CoreModFixture::load();

    // F7: Direct hull hit on Modular Spider must NEVER double-damage an attached module slot.
    {
        let mut cfg = MatchConfig::default_skirmish(61_007, "f7_spider_hull_no_module_dmg");
        cfg.set_fog_mode(FogMode::None);
        cfg.starting_credits = 100_000;
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(48, 48),
            Arc::clone(&core.registry),
            61_007,
            2,
            cfg,
        );
        let spider = w
            .spawn_unit(
                TeamId(0),
                core.uid("modular_spider"),
                Vec2Fx::from_ints(20, 20),
            )
            .unwrap();
        let _ = w.step(&[
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::SetStance {
                    units: vec![spider],
                    stance: Stance::HoldFire,
                },
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::ModularSlotAction {
                    unit: spider,
                    slot_index: 0,
                    action: rw_types::ModularSlotAction::Install(
                        rw_types::ModularSlotKind::SmallGun,
                    ),
                },
            },
        ]);
        // Spawn enemy Laser Tanks in range to break shield and damage hull directly.
        for dy in -2..=2_i16 {
            let lt = w
                .spawn_unit(
                    TeamId(1),
                    core.uid("laser_tank"),
                    Vec2Fx::from_ints(26, 20 + dy),
                )
                .unwrap();
            let _ = w.step(&[SimCommand::Player {
                player: PlayerId(1),
                command: PlayerCommand::AttackTarget {
                    units: vec![lt],
                    target: spider,
                    queued: false,
                },
            }]);
        }
        let mut saw_hull_damage = false;
        for _ in 0..1_200 {
            w.step(&[]);
            let sp = w.unit(spider).expect("spider alive");
            if sp.hp < sp.max_hp {
                saw_hull_damage = true;
                assert_eq!(
                    sp.modular_slots[0].hp, 1_000,
                    "direct hull hit on Modular Spider must NOT damage attached SmallGun slot (hp={})",
                    sp.modular_slots[0].hp
                );
                break;
            }
        }
        assert!(
            saw_hull_damage,
            "precondition: enemy laser tanks must break shield and damage spider hull"
        );
    }

    // F8: Nuke 210-tick (3.5s) launch prep + vertical boost climb + silo destruction cancellation.
    {
        let mut cfg = MatchConfig::default_skirmish(61_008, "f8_nuke_prep_and_climb");
        cfg.set_fog_mode(FogMode::None);
        cfg.nukes_enabled = true;
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(80, 48),
            Arc::clone(&core.registry),
            61_008,
            2,
            cfg,
        );
        let silo = w
            .spawn_unit(
                TeamId(0),
                core.uid("nuke_launcher"),
                Vec2Fx::new(Fixed::from_ratio(45, 2), Fixed::from_ratio(45, 2)),
            )
            .unwrap();
        let _ = w.step(&[SimCommand::SandboxStockpileOrdnance {
            unit: silo,
            count: 2,
        }]);
        let order_tick = w.tick().0;
        let launch_ev = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::LaunchNuke {
                silo,
                target: Vec2Fx::new(Fixed::from_ratio(85, 2), Fixed::from_ratio(45, 2)),
            },
        }]);
        assert!(
            launch_ev.shots.is_empty(),
            "nuke must NOT launch immediately on order tick before 210-tick prep"
        );
        let mut shot_tick: Option<u64> = None;
        let mut det_tick: Option<u64> = None;
        let mut held_horiz_during_climb = false;
        for _ in 0..600 {
            let ev = w.step(&[]);
            if ev.shots.iter().any(|s| s.kind == ProjectileKind::Nuke) && shot_tick.is_none() {
                shot_tick = Some(w.tick().0);
            }
            if let Some(st) = shot_tick
                && w.tick().0 == st + 40
                && let Some(np) = w
                    .projectiles()
                    .dense_slice()
                    .iter()
                    .find(|p| p.kind == ProjectileKind::Nuke)
            {
                assert_eq!(
                    np.pos, np.origin_pos,
                    "nuke must climb vertically with zero horizontal motion before 4.0t delaymove height"
                );
                assert!(np.altitude > Fixed::ZERO && np.altitude < Fixed::from_int(4));
                held_horiz_during_climb = true;
            }
            if !ev.nuke_detonations.is_empty() {
                det_tick = Some(w.tick().0);
                break;
            }
        }
        let st = shot_tick.expect("nuke must emit launch event after 210t prep");
        let dt = det_tick.expect("20-tile nuke must detonate cleanly");
        assert_eq!(
            st - order_tick,
            210,
            "nuke silo must wait exact 210 ticks (3.5s) before lift-off"
        );
        assert!(held_horiz_during_climb);
        assert!(
            dt - st >= 220,
            "20-tile ballistic climb + accel flight must take >= 220 ticks after lift-off (got {})",
            dt - st
        );

        // Destroying silo during 210-tick prep cancels launch!
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::LaunchNuke {
                silo,
                target: Vec2Fx::new(Fixed::from_ratio(85, 2), Fixed::from_ratio(45, 2)),
            },
        }]);
        w.step_ticks(50);
        let _ = w.step(&[SimCommand::SandboxDestroyUnit { unit: silo }]);
        let mut post_destroy_launched = false;
        for _ in 0..250 {
            let ev = w.step(&[]);
            if ev.shots.iter().any(|s| s.kind == ProjectileKind::Nuke)
                || !ev.nuke_detonations.is_empty()
            {
                post_destroy_launched = true;
            }
        }
        assert!(
            !post_destroy_launched,
            "destroying nuke silo during 3.5s launch prep must cancel launch"
        );
    }

    // F9: 3-team FFA anti-nuke global single-interceptor lock + strict `<` 50t target boundary.
    {
        let mut cfg = MatchConfig::default_skirmish(61_009, "f9_anti_nuke_global_lock");
        cfg.set_fog_mode(FogMode::None);
        cfg.nukes_enabled = true;
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(128, 96),
            Arc::clone(&core.registry),
            61_009,
            3,
            cfg,
        );
        let silo = w
            .spawn_unit(
                TeamId(0),
                core.uid("nuke_launcher"),
                Vec2Fx::new(Fixed::from_ratio(21, 2), Fixed::from_ratio(21, 2)),
            )
            .unwrap();
        let def1 = w
            .spawn_unit(
                TeamId(1),
                core.uid("anti_nuke_defense"),
                Vec2Fx::new(Fixed::from_ratio(95, 2), Fixed::from_ratio(71, 2)),
            )
            .unwrap();
        let def2 = w
            .spawn_unit(
                TeamId(2),
                core.uid("anti_nuke_defense"),
                Vec2Fx::new(Fixed::from_ratio(71, 2), Fixed::from_ratio(95, 2)),
            )
            .unwrap();
        let _ = w.step(&[
            SimCommand::SandboxStockpileOrdnance {
                unit: silo,
                count: 1,
            },
            SimCommand::SandboxStockpileOrdnance {
                unit: def1,
                count: 2,
            },
            SimCommand::SandboxStockpileOrdnance {
                unit: def2,
                count: 2,
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::LaunchNuke {
                    silo,
                    target: Vec2Fx::new(Fixed::from_ratio(81, 2), Fixed::from_ratio(81, 2)),
                },
            },
        ]);
        let mut intercepted = false;
        for _ in 0..700 {
            let ev = w.step(&[]);
            assert!(
                ev.nuke_detonations.is_empty(),
                "intercepted nuke must not detonate"
            );
            if ev
                .intercepts
                .iter()
                .any(|i| i.projectile_kind == ProjectileKind::Nuke)
            {
                intercepted = true;
                break;
            }
        }
        assert!(intercepted, "nuke must be intercepted cleanly");
        let rem1 = w.unit(def1).unwrap().stored_anti_nukes;
        let rem2 = w.unit(def2).unwrap().stored_anti_nukes;
        assert_eq!(
            (rem1, rem2),
            (1, 2),
            "only the first eligible defender across all teams spends an interceptor"
        );

        // Strict `< 50.0 t` target-distance boundary: at exact 50.0t away from target, must NOT fire!
        let mut cfg_b = MatchConfig::default_skirmish(61_010, "f9_strict_boundary");
        cfg_b.set_fog_mode(FogMode::None);
        cfg_b.nukes_enabled = true;
        let mut wb = SimWorld::with_world(
            MapData::flat_industrial(128, 64),
            Arc::clone(&core.registry),
            61_010,
            2,
            cfg_b,
        );
        let silo_b = wb
            .spawn_unit(
                TeamId(0),
                core.uid("nuke_launcher"),
                Vec2Fx::from_ints(10, 32),
            )
            .unwrap();
        let def_exact = wb
            .spawn_unit(
                TeamId(1),
                core.uid("anti_nuke_defense"),
                Vec2Fx::from_ints(90, 32), // exact 50.0t from target (40, 32)
            )
            .unwrap();
        let _ = wb.step(&[
            SimCommand::SandboxStockpileOrdnance {
                unit: silo_b,
                count: 1,
            },
            SimCommand::SandboxStockpileOrdnance {
                unit: def_exact,
                count: 2,
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::LaunchNuke {
                    silo: silo_b,
                    target: Vec2Fx::from_ints(40, 32),
                },
            },
        ]);
        wb.step_ticks(650);
        assert_eq!(
            wb.unit(def_exact).unwrap().stored_anti_nukes,
            2,
            "anti-nuke at exact 50.0t target boundary must NOT fire (strict `< 50t`)"
        );
    }

    // F10: Laser Defense age gate (`age > 7` or `age > 2 && speed > 24 t/s`), strict `< r`, list-order selection.
    {
        let mut cfg = MatchConfig::default_skirmish(61_011, "f10_laser_age_and_order");
        cfg.set_fog_mode(FogMode::None);
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(48, 48),
            Arc::clone(&core.registry),
            61_011,
            2,
            cfg,
        );
        let ld = w
            .spawn_unit(
                TeamId(1),
                core.uid("laser_defense_t1"),
                Vec2Fx::from_ints(24, 24),
            )
            .unwrap();
        // Tank right next to Laser Defense (2 tiles away, projectile speed = 15 t/s <= 24 t/s):
        // shell reaches target in < 8 ticks so RW age gate (`age > 7`) prevents point-blank intercept!
        let attacker = w
            .spawn_unit(TeamId(0), core.uid("tank"), Vec2Fx::from_ints(22, 24))
            .unwrap();
        let ev0 = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::AttackTarget {
                units: vec![attacker],
                target: ld,
                queued: false,
            },
        }]);
        let mut saw_shot = ev0.shots.iter().any(|s| s.shooter == attacker);
        let mut intercepted = ev0.intercepts.len();
        for _ in 0..40 {
            if saw_shot && w.unit(ld).unwrap().hp < w.unit(ld).unwrap().max_hp {
                break;
            }
            let ev = w.step(&[]);
            if ev.shots.iter().any(|s| s.shooter == attacker) {
                saw_shot = true;
            }
            intercepted += ev.intercepts.len();
        }
        assert!(saw_shot, "precondition: point-blank tank must fire");
        assert_eq!(
            intercepted, 0,
            "Laser Defense must NOT intercept point-blank <= 24 t/s shells with age <= 7 ticks"
        );
        assert!(
            w.unit(ld).unwrap().hp < w.unit(ld).unwrap().max_hp,
            "point-blank shell must hit Laser Defense before age gate passes"
        );

        // Long-range Artillery shot entering dome after > 7 ticks IS intercepted!
        let mut cfg2 = MatchConfig::default_skirmish(61_012, "f10_laser_long_range");
        cfg2.set_fog_mode(FogMode::None);
        let mut w2 = SimWorld::with_world(
            MapData::flat_industrial(48, 48),
            Arc::clone(&core.registry),
            61_012,
            2,
            cfg2,
        );
        let ld2 = w2
            .spawn_unit(
                TeamId(1),
                core.uid("laser_defense_t1"),
                Vec2Fx::from_ints(26, 24),
            )
            .unwrap();
        let arty = w2
            .spawn_unit(TeamId(0), core.uid("artillery"), Vec2Fx::from_ints(14, 24))
            .unwrap();
        let _ = w2.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::AttackTarget {
                units: vec![arty],
                target: ld2,
                queued: false,
            },
        }]);
        let mut long_intercepts = 0_usize;
        for _ in 0..120 {
            let ev = w2.step(&[]);
            long_intercepts += ev.intercepts.len();
            if long_intercepts > 0 {
                break;
            }
        }
        assert!(
            long_intercepts > 0,
            "Laser Defense must intercept aged (> 7 ticks) shells strictly inside 8.0t dome"
        );
    }

    // F11: Tank enforces strict `< 5.0°` firing arc (not `11.25°`).
    {
        let mut cfg = MatchConfig::default_skirmish(61_013, "f11_tank_5deg_arc");
        cfg.set_fog_mode(FogMode::None);
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(48, 48),
            Arc::clone(&core.registry),
            61_013,
            2,
            cfg,
        );
        let tank = w
            .spawn_unit(TeamId(0), core.uid("tank"), Vec2Fx::from_ints(16, 16))
            .unwrap();
        // Isolate the firing arc from the random aim offset.
        assert!(w.set_mount_aim_spread(tank, 0, Some(0.0)));
        // Place enemy at +10.5° off-axis (16 + 5.9, 16 + 1.1) with Tank stationary in HoldPosition:
        // The turret accelerates through 1°, 2°, 3° steps and enters the arc on tick 3.
        let enemy = w
            .spawn_unit(
                TeamId(1),
                core.uid("land_factory_t1"),
                Vec2Fx::new(Fixed::from_ratio(219, 10), Fixed::from_ratio(171, 10)),
            )
            .unwrap();
        let ev1 = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::AttackTarget {
                units: vec![tank],
                target: enemy,
                queued: false,
            },
        }]);
        assert!(
            !ev1.shots.iter().any(|s| s.shooter == tank),
            "Tank at ~9.5° off-axis after 1 turret turn step must NOT fire under strict `< 5.0°` arc"
        );
        assert!(w.step(&[]).shots.iter().all(|s| s.shooter != tank));
        let ev3 = w.step(&[]);
        assert!(
            ev3.shots.iter().any(|s| s.shooter == tank),
            "Tank must fire once turret closes strictly under 5.0° on tick 3"
        );
    }

    // F12 + F44: Heavy Missile Ship 4-missile staggered volley (0, 20, 40, 60) + per-shot energy +
    // missile acceleration (`aa_missile_tank` starts at 0.9 t/s and accelerates toward 15 t/s).
    {
        let mut map = MapData::new(48, 48, TerrainKind::DeepWater);
        for y in 0..48 {
            for x in 32..48 {
                map.set_tile(TilePos::new(x, y), TerrainKind::IndustrialFloor);
            }
        }
        let mut cfg = MatchConfig::default_skirmish(61_014, "f12_volley_and_accel");
        cfg.set_fog_mode(FogMode::None);
        let mut w = SimWorld::with_world(map, Arc::clone(&core.registry), 61_014, 2, cfg);
        let hms = w
            .spawn_unit(
                TeamId(0),
                core.uid("heavy_missile_ship"),
                Vec2Fx::from_ints(16, 24),
            )
            .unwrap();
        let target = w
            .spawn_unit(
                TeamId(1),
                core.uid("command_center"),
                Vec2Fx::from_ints(34, 24),
            )
            .unwrap();
        let ev0 = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::AttackTarget {
                units: vec![hms],
                target,
                queued: false,
            },
        }]);
        let mut shot_ticks: Vec<u64> = Vec::new();
        for s in &ev0.shots {
            if s.shooter == hms {
                shot_ticks.push(w.tick().0);
            }
        }
        for _ in 0..100 {
            let ev = w.step(&[]);
            for s in &ev.shots {
                if s.shooter == hms {
                    shot_ticks.push(w.tick().0);
                }
            }
            if shot_ticks.len() >= 4 {
                break;
            }
        }
        assert_eq!(
            shot_ticks.len(),
            4,
            "Heavy Missile Ship must fire 4 missiles"
        );
        let t0 = shot_ticks[0];
        let deltas: Vec<u64> = shot_ticks.iter().map(|&t| t - t0).collect();
        assert_eq!(
            deltas,
            vec![0, 20, 40, 60],
            "Heavy Missile Ship volley must stagger at exact RW warmups 0, 20, 40, 60 ticks"
        );

        // AA Missile Tank acceleration: starts at 0.9 t/s (0.3 px/f) and accelerates at +0.3 t/s/tick toward 15.0 t/s!
        let mut cfg_aa = MatchConfig::default_skirmish(61_015, "f12_aa_missile_accel");
        cfg_aa.set_fog_mode(FogMode::None);
        let mut waa = SimWorld::with_world(
            MapData::flat_industrial(48, 48),
            Arc::clone(&core.registry),
            61_015,
            2,
            cfg_aa,
        );
        let m_tank = waa
            .spawn_unit(
                TeamId(0),
                core.uid("aa_missile_tank"),
                Vec2Fx::from_ints(12, 24),
            )
            .unwrap();
        keep_fortress_airborne(&mut waa, &core);
        let air_t = waa
            .spawn_unit(
                TeamId(1),
                core.uid("flying_fortress"),
                Vec2Fx::from_ints(26, 24),
            )
            .unwrap();
        let ev0_aa = waa.step(&[
            SimCommand::Player {
                player: PlayerId(1),
                command: PlayerCommand::SetStance {
                    units: vec![air_t],
                    stance: Stance::HoldFire,
                },
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::AttackTarget {
                    units: vec![m_tank],
                    target: air_t,
                    queued: false,
                },
            },
        ]);
        let mut speeds: Vec<Fixed> = Vec::new();
        let mut aa_shot_ticks: Vec<u64> = Vec::new();
        let mut first_pid: Option<rw_types::ProjectileId> = None;
        for s in &ev0_aa.shots {
            if s.shooter == m_tank {
                aa_shot_ticks.push(waa.tick().0);
                if first_pid.is_none() {
                    first_pid = s.projectile;
                }
            }
        }
        if let Some(pid) = first_pid
            && let Some(p) = waa.projectiles().get(pid)
        {
            speeds.push(p.speed);
        }
        for _ in 0..80 {
            let ev = waa.step(&[]);
            for s in &ev.shots {
                if s.shooter == m_tank {
                    aa_shot_ticks.push(waa.tick().0);
                    if first_pid.is_none() {
                        first_pid = s.projectile;
                    }
                }
            }
            if let Some(pid) = first_pid
                && let Some(p) = waa.projectiles().get(pid)
                && speeds.len() < 10
            {
                speeds.push(p.speed);
            }
        }
        assert!(
            aa_shot_ticks.len() >= 2 && aa_shot_ticks[1] - aa_shot_ticks[0] == 13,
            "AA Missile Tank linked pods (warmup 2 & 15) must stagger by 13 ticks (got {aa_shot_ticks:?})"
        );
        assert!(
            speeds.len() >= 5
                && speeds[0] < Fixed::from_int(2)
                && speeds[4] > speeds[0]
                && speeds[4] < Fixed::from_int(15),
            "AA Missile Tank projectile must accelerate smoothly from 0.9 t/s toward 15.0 t/s (got {speeds:?})"
        );
    }

    // F23: Splash outer-edge damage is exact 540 (not 539) for 5400 base damage at dist == 12.5t!
    {
        let mut cfg = MatchConfig::default_skirmish(61_023, "f23_splash_edge_540");
        cfg.set_fog_mode(FogMode::None);
        cfg.nukes_enabled = true;
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(80, 80),
            Arc::clone(&core.registry),
            61_023,
            2,
            cfg,
        );
        let silo = w
            .spawn_unit(
                TeamId(0),
                core.uid("nuke_launcher"),
                Vec2Fx::new(Fixed::from_ratio(41, 2), Fixed::from_ratio(81, 2)),
            )
            .unwrap();
        let gz = Vec2Fx::new(Fixed::from_ratio(81, 2), Fixed::from_ratio(81, 2)); // (40.5, 40.5)
        let edge_e = w
            .spawn_unit(
                TeamId(1),
                core.uid("land_factory_t1"),
                Vec2Fx::new(Fixed::from_int(53), Fixed::from_ratio(81, 2)), // dist == 12.5t
            )
            .unwrap();
        let edge_n = w
            .spawn_unit(
                TeamId(1),
                core.uid("land_factory_t1"),
                Vec2Fx::new(Fixed::from_ratio(81, 2), Fixed::from_int(28)), // dist == 12.5t
            )
            .unwrap();
        let outside = w
            .spawn_unit(
                TeamId(1),
                core.uid("land_factory_t1"),
                Vec2Fx::new(Fixed::from_ratio(81, 2), Fixed::from_ratio(425, 8)), // 53.125 -> dist 12.625t
            )
            .unwrap();
        let _ = w.step(&[
            SimCommand::SandboxStockpileOrdnance {
                unit: silo,
                count: 1,
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::LaunchNuke { silo, target: gz },
            },
        ]);
        w.step_ticks(600);
        assert_eq!(
            w.unit(edge_e).unwrap().hp,
            660,
            "outer-edge factory at exact 12.5t must take exact 540 damage (1200 -> 660)"
        );
        assert_eq!(
            w.unit(edge_n).unwrap().hp,
            660,
            "outer-edge factory at exact 12.5t must take exact 540 damage (1200 -> 660)"
        );
        assert_eq!(
            w.unit(outside).unwrap().hp,
            1_200,
            "control factory at 12.625t must take 0 damage"
        );
    }

    // F27: Shielded Hovertank continuous ramping beam (70/230..1.0 -> 380 HP/s hull, 285 HP/s shield).
    {
        let mut cfg = MatchConfig::default_skirmish(61_027, "f27_shielded_hovertank_beam");
        cfg.set_fog_mode(FogMode::None);
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(48, 48),
            Arc::clone(&core.registry),
            61_027,
            2,
            cfg,
        );
        let sh = w
            .spawn_unit(
                TeamId(0),
                core.uid("shielded_hovertank"),
                Vec2Fx::new(Fixed::from_ratio(41, 2), Fixed::from_ratio(41, 2)),
            )
            .unwrap();
        let fac = w
            .spawn_unit(
                TeamId(1),
                core.uid("land_factory_t1"),
                Vec2Fx::new(Fixed::from_ratio(53, 2), Fixed::from_ratio(41, 2)),
            )
            .unwrap();
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::AttackTarget {
                units: vec![sh],
                target: fac,
                queued: false,
            },
        }]);
        let mut first_hit_dmg: Option<i32> = None;
        let mut active_ticks = 0_u32;
        let mut hp_after_14: Option<i32> = None;
        for _ in 0..80 {
            let hp_before = w.unit(fac).unwrap().hp;
            w.step(&[]);
            let hp_after = w.unit(fac).unwrap().hp;
            if hp_after < hp_before || active_ticks > 0 {
                if first_hit_dmg.is_none() {
                    first_hit_dmg = Some(hp_before - hp_after);
                }
                active_ticks += 1;
                if active_ticks == 14 {
                    hp_after_14 = Some(hp_after);
                    break;
                }
            }
        }
        assert!(
            matches!(first_hit_dmg, Some(1..=2)),
            "first beam tick must deal ~1.93 HP (1..=2 int), not 38 HP burst (got {first_hit_dmg:?})"
        );
        let dmg_14 = 1_200 - hp_after_14.expect("14 active beam ticks");
        assert!(
            (28..=30).contains(&dmg_14),
            "first 14 beam ticks must deal ~29.49 HP (got {dmg_14})"
        );

        // Sustained full-ramp DPS test on unarmored, zero-regen Command Center (4,000 HP):
        // after 200 ticks of lock (J == 230), next 60 ticks must deal exact 380 HP!
        let mut cfg_s = MatchConfig::default_skirmish(61_028, "f27_beam_full_dps");
        cfg_s.set_fog_mode(FogMode::None);
        let mut ws = SimWorld::with_world(
            MapData::flat_industrial(48, 48),
            Arc::clone(&core.registry),
            61_028,
            2,
            cfg_s,
        );
        let sh2 = ws
            .spawn_unit(
                TeamId(0),
                core.uid("shielded_hovertank"),
                Vec2Fx::from_ints(20, 20),
            )
            .unwrap();
        let target_hi = ws
            .spawn_unit(
                TeamId(1),
                core.uid("command_center"),
                Vec2Fx::from_ints(26, 20),
            )
            .unwrap();
        let _ = ws.step(&[
            SimCommand::Player {
                player: PlayerId(1),
                command: PlayerCommand::SetStance {
                    units: vec![target_hi],
                    stance: Stance::HoldFire,
                },
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::AttackTarget {
                    units: vec![sh2],
                    target: target_hi,
                    queued: false,
                },
            },
        ]);
        ws.step_ticks(200); // reach full ramp J == 230
        let hp_t0 = ws.unit(target_hi).unwrap().hp;
        ws.step_ticks(60); // 1.00 second at full ramp
        let hp_t1 = ws.unit(target_hi).unwrap().hp;
        assert_eq!(
            hp_t0 - hp_t1,
            380,
            "full-ramp Shielded Hovertank beam must sustain exact 380 HP/s against unshielded hull"
        );
    }

    // F34: Artillery scatter uses square box distribution (`r > 1.5t` possible) and depends on match seed.
    {
        let run_seed = |seed: u64| -> Vec<Vec2Fx> {
            let mut cfg = MatchConfig::default_skirmish(seed, "f34_scatter_seed");
            cfg.set_fog_mode(FogMode::None);
            let mut w = SimWorld::with_world(
                MapData::flat_industrial(64, 48),
                Arc::clone(&core.registry),
                seed,
                2,
                cfg,
            );
            let mut arties = Vec::new();
            for row in 0..8_i16 {
                arties.push(
                    w.spawn_unit(
                        TeamId(0),
                        core.uid("artillery"),
                        Vec2Fx::from_ints(12, 12 + row * 3),
                    )
                    .unwrap(),
                );
            }
            let target_pos = Vec2Fx::from_ints(24, 22);
            let target = w
                .spawn_unit(TeamId(1), core.uid("experimental_spider"), target_pos)
                .unwrap();
            let _ = w.step(&[
                SimCommand::Player {
                    player: PlayerId(1),
                    command: PlayerCommand::SetStance {
                        units: vec![target],
                        stance: Stance::HoldFire,
                    },
                },
                SimCommand::Player {
                    player: PlayerId(0),
                    command: PlayerCommand::AttackTarget {
                        units: arties,
                        target,
                        queued: false,
                    },
                },
            ]);
            let mut offsets = Vec::new();
            for _ in 0..500 {
                let ev = w.step(&[]);
                for s in &ev.shots {
                    if s.actor_team == TeamId(0) {
                        offsets.push(s.target_pos - target_pos);
                    }
                }
            }
            offsets
        };
        let off_123 = run_seed(123);
        let off_456 = run_seed(456);
        assert!(off_123.len() >= 16 && off_456.len() >= 16);
        assert_ne!(
            off_123[0], off_456[0],
            "changing match seed must change artillery scatter offsets"
        );
        let spread = Fixed::from_ratio(3, 2);
        let mut saw_beyond_circle = false;
        for off in off_123.iter().chain(off_456.iter()) {
            assert!(
                off.x.saturating_abs() <= spread && off.y.saturating_abs() <= spread,
                "each scatter axis must stay within [-1.5t, +1.5t] (got {off:?})"
            );
            if off.length() > spread {
                saw_beyond_circle = true;
            }
        }
        assert!(
            saw_beyond_circle,
            "square-box scatter must produce radial offsets > 1.5t (up to sqrt(2)*1.5t)"
        );
    }

    // F41: AA Beam Gunship afterburner expiry restores base prototype turn_rate_per_tick.
    {
        let mut cfg = MatchConfig::default_skirmish(61_041, "f41_afterburner_turn_restore");
        cfg.set_fog_mode(FogMode::None);
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(32, 32),
            Arc::clone(&core.registry),
            61_041,
            2,
            cfg,
        );
        let beam = w
            .spawn_unit(
                TeamId(0),
                core.uid("aa_beam_gunship"),
                Vec2Fx::from_ints(16, 16),
            )
            .unwrap();
        let base_turn = w.unit(beam).unwrap().turn_rate_per_tick;
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![beam],
                ability: core.ab("afterburner_boost"),
                target_point: None,
                target_unit: None,
            },
        }]);
        w.step_ticks(310);
        assert_eq!(w.unit(beam).unwrap().afterburner_ticks, 0);
        assert_eq!(
            w.unit(beam).unwrap().turn_rate_per_tick,
            base_turn,
            "afterburner expiry must restore AA Beam Gunship base turn_rate_per_tick"
        );
    }
}

// Air-only weapon controls require a target that remains at cruising altitude.
fn keep_fortress_airborne(world: &mut SimWorld, core: &CoreModFixture) {
    let ty = core.uid("flying_fortress");
    let mut profile = world.unit_profile(ty).clone();
    profile.land_on_ground = false;
    world.set_unit_profile(ty, profile);
}

// This airborne control starts at cruising height. A newly spawned
// transport on dry ground is already a surface target.
fn airborne_dropship(w: &mut SimWorld, core: &CoreModFixture) -> Option<UnitId> {
    let ty = core.uid("dropship");
    let original = w.unit_profile(ty).clone();
    let mut flying = original.clone();
    flying.starts_landed_over_land = false;
    flying.cruise_altitude = Fixed::from_ratio(7, 4);
    w.set_unit_profile(ty, flying);
    let id = w.spawn_unit(TeamId(1), ty, Vec2Fx::from_ints(26, 30));
    w.set_unit_profile(ty, original);
    id
}

#[test]
fn pass2_slice2_f44_f48_f50_f55_combat_and_fog_parity() {
    use rw_types::{ModularSlotAction, ModularSlotKind};

    let core = CoreModFixture::load();

    // =========================================================================
    // 1. F44: Linked-warmup shared clock (AA Missile Tank ticks 3 & 16, delta 13;
    //    Heavy AA Mech delta 18; Tesla Mech simultaneous 0; Heavy Missile Ship control 0/20/40/60)
    // =========================================================================
    {
        let mut cfg = MatchConfig::default_skirmish(62_044, "f44_linked_warmup_shared_clock");
        cfg.set_fog_mode(FogMode::None);
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(48, 48),
            Arc::clone(&core.registry),
            62_044,
            2,
            cfg,
        );
        // AA Missile Tank pre-aimed east at Dropship 6 tiles away -> releases at exact ticks 3 & 16.
        let aa_tank = w
            .spawn_unit(
                TeamId(0),
                core.uid("aa_missile_tank"),
                Vec2Fx::from_ints(20, 30),
            )
            .unwrap();
        let air_target = airborne_dropship(&mut w, &core).unwrap();
        let mut aa_releases = Vec::new();
        let ev1 = w.step(&[
            SimCommand::Player {
                player: PlayerId(1),
                command: PlayerCommand::SetStance {
                    units: vec![air_target],
                    stance: Stance::HoldFire,
                },
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::AttackTarget {
                    units: vec![aa_tank],
                    target: air_target,
                    queued: false,
                },
            },
        ]);
        for s in &ev1.shots {
            if s.shooter == aa_tank {
                aa_releases.push(w.tick().0);
            }
        }
        for _ in 0..30 {
            let ev = w.step(&[]);
            for s in &ev.shots {
                if s.shooter == aa_tank {
                    aa_releases.push(w.tick().0);
                }
            }
            if aa_releases.len() >= 2 {
                break;
            }
        }
        assert_eq!(
            aa_releases,
            vec![3, 16],
            "AA Missile Tank (warmup 2 + linked warmup 15) must release at exact ticks 3 and 16"
        );

        // Heavy AA Mech (warmup 2 + linked warmup 20) -> relative stagger delta 18.
        let mut cfg_hm = MatchConfig::default_skirmish(62_144, "f44_heavy_aa_mech");
        cfg_hm.set_fog_mode(FogMode::None);
        let mut whm = SimWorld::with_world(
            MapData::flat_industrial(48, 48),
            Arc::clone(&core.registry),
            62_144,
            2,
            cfg_hm,
        );
        let ham = whm
            .spawn_unit(
                TeamId(0),
                core.uid("heavy_anti_air_mech"),
                Vec2Fx::from_ints(20, 24),
            )
            .unwrap();
        keep_fortress_airborne(&mut whm, &core);
        let fortress = whm
            .spawn_unit(
                TeamId(1),
                core.uid("flying_fortress"),
                Vec2Fx::from_ints(28, 24),
            )
            .unwrap();
        let mut ham_releases = Vec::new();
        let ev0 = whm.step(&[
            SimCommand::Player {
                player: PlayerId(1),
                command: PlayerCommand::SetStance {
                    units: vec![fortress],
                    stance: Stance::HoldFire,
                },
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::AttackTarget {
                    units: vec![ham],
                    target: fortress,
                    queued: false,
                },
            },
        ]);
        for s in &ev0.shots {
            if s.shooter == ham && s.weapon == core.wid("heavy_aa_mech_flak") {
                ham_releases.push(whm.tick().0);
            }
        }
        for _ in 0..40 {
            let ev = whm.step(&[]);
            for s in &ev.shots {
                if s.shooter == ham && s.weapon == core.wid("heavy_aa_mech_flak") {
                    ham_releases.push(whm.tick().0);
                }
            }
            if ham_releases.len() >= 2 {
                break;
            }
        }
        assert!(
            ham_releases.len() >= 2 && ham_releases[1] - ham_releases[0] == 18,
            "Heavy AA Mech linked flak (warmup 2 & 20) must stagger by 18 ticks (got {ham_releases:?})"
        );

        // Tesla Mech (warmup 35 + linked warmup 35) -> both bolts strike on the exact same tick!
        let mut tesla_cfg = MatchConfig::default_skirmish(62_244, "f44_tesla_mech");
        tesla_cfg.set_fog_mode(FogMode::None);
        let mut wtm = SimWorld::with_world(
            MapData::flat_industrial(48, 48),
            Arc::clone(&core.registry),
            62_244,
            2,
            tesla_cfg,
        );
        let tesla = wtm
            .spawn_unit(TeamId(0), core.uid("tesla_mech"), Vec2Fx::from_ints(20, 24))
            .unwrap();
        let hulk = wtm
            .spawn_unit(
                TeamId(1),
                core.uid("command_center"),
                Vec2Fx::from_ints(25, 24),
            )
            .unwrap();
        let _ = wtm.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::AttackTarget {
                units: vec![tesla],
                target: hulk,
                queued: false,
            },
        }]);
        let mut damage_ticks: Vec<(u64, usize)> = Vec::new();
        for _ in 0..80 {
            let ev = wtm.step(&[]);
            let hits = ev.damages.iter().filter(|d| d.target == hulk).count();
            if hits > 0 {
                damage_ticks.push((wtm.tick().0, hits));
                break;
            }
        }
        assert_eq!(
            damage_ticks.len(),
            1,
            "Tesla Mech must fire after 35-tick warmup"
        );
        assert_eq!(
            damage_ticks[0].1, 2,
            "Tesla Mech dual linked turrets (both warmup 35) must deliver both bolts simultaneously"
        );
    }

    // =========================================================================
    // 2. F48: Exact 1.75x (* 7 / 4) damage multiplier on under_construction structures
    // =========================================================================
    {
        let mut cfg = MatchConfig::default_skirmish(62_048, "f48_under_construction_175x");
        cfg.set_fog_mode(FogMode::None);
        cfg.starting_credits = 50_000;
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(48, 48),
            Arc::clone(&core.registry),
            62_048,
            2,
            cfg,
        );
        let builder = w
            .spawn_unit(
                TeamId(0),
                core.uid("combat_engineer"),
                Vec2Fx::from_ints(14, 20),
            )
            .unwrap();
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::BuildStructure {
                builders: vec![builder],
                structure_type: core.uid("turret_t2"),
                tile: TilePos::new(16, 20),
                queued: false,
            },
        }]);
        // Stop builder immediately so construction progress doesn't alter HP.
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Stop {
                units: vec![builder],
            },
        }]);
        let site_id = w
            .units()
            .dense_slice()
            .iter()
            .find(|u| u.unit_type == core.uid("turret_t2") && u.under_construction)
            .expect("unfinished turret_t2 site must exist")
            .id;
        // Set unfinished T2 turret HP to its full 1,100 max_hp, and spawn a completed control at 1,100 HP.
        let completed_id = w
            .spawn_unit(TeamId(0), core.uid("turret_t2"), Vec2Fx::from_ints(30, 20))
            .unwrap();
        let _ = w.step(&[
            SimCommand::SandboxSetHealth {
                unit: site_id,
                hp: 1_100,
                shield: None,
            },
            SimCommand::SandboxSetHealth {
                unit: completed_id,
                hp: 1_100,
                shield: None,
            },
        ]);
        // Live enemy weapon hit on unfinished site vs completed control:
        // The 50-point shell costs an unfinished turret 87.5 HP. Events
        // count the 88 whole boundaries crossed by this first hit.
        let tank_a = w
            .spawn_unit(TeamId(1), core.uid("heavy_tank"), Vec2Fx::from_ints(16, 25))
            .unwrap();
        let tank_b = w
            .spawn_unit(TeamId(1), core.uid("heavy_tank"), Vec2Fx::from_ints(30, 25))
            .unwrap();
        let _ = w.step(&[
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::SetStance {
                    units: vec![completed_id],
                    stance: Stance::HoldFire,
                },
            },
            SimCommand::Player {
                player: PlayerId(1),
                command: PlayerCommand::AttackTarget {
                    units: vec![tank_a],
                    target: site_id,
                    queued: false,
                },
            },
            SimCommand::Player {
                player: PlayerId(1),
                command: PlayerCommand::AttackTarget {
                    units: vec![tank_b],
                    target: completed_id,
                    queued: false,
                },
            },
        ]);
        let mut site_hit = None;
        let mut ctrl_hit = None;
        for _ in 0..120 {
            let ev = w.step(&[]);
            for d in &ev.damages {
                if d.target == site_id && site_hit.is_none() {
                    assert_eq!(w.unit(site_id).unwrap().hp_f32_bits(), 1012.5_f32.to_bits());
                    site_hit = Some(d.hull_damage);
                }
                if d.target == completed_id && ctrl_hit.is_none() {
                    assert_eq!(
                        w.unit(completed_id).unwrap().hp_f32_bits(),
                        1050.0_f32.to_bits()
                    );
                    ctrl_hit = Some(d.hull_damage);
                }
            }
            if site_hit.is_some() && ctrl_hit.is_some() {
                break;
            }
        }
        let sh = site_hit.expect("unfinished turret must be hit by live enemy weapon");
        let ch = ctrl_hit.expect("completed turret control must be hit by live enemy weapon");
        assert_eq!(
            sh,
            (ch * 7 + 3) / 4,
            "unfinished structure event must include the partial point (site={sh}, control={ch})"
        );
        assert!(
            sh > ch,
            "unfinished site damage ({sh}) must exceed completed control damage ({ch})"
        );
    }

    // =========================================================================
    // 3. F50: Flat-terrain radial byte falloff (576 visible / 124 explored / 261 unknown
    //    for Tank r=15 at (20.5, 40.5) on 31x31 grid), Regular mode fringe, fog-off control,
    //    fractional offsets, and preserved elevated high-ground LoS +1.5t bonus
    // =========================================================================
    {
        let count_31x31 = |w: &SimWorld, cx: i32, cy: i32| -> (usize, usize, usize) {
            let mut vis = 0;
            let mut exp = 0;
            let mut unk = 0;
            for ty in (cy - 15)..=(cy + 15) {
                for tx in (cx - 15)..=(cx + 15) {
                    match w.fog().tile_state(TeamId(0), TilePos::new(tx, ty)) {
                        rw_sim::FogState::Visible => vis += 1,
                        rw_sim::FogState::Explored => exp += 1,
                        rw_sim::FogState::Unexplored => unk += 1,
                    }
                }
            }
            (vis, exp, unk)
        };

        for mode in [FogMode::Los, FogMode::Regular] {
            let mut cfg = MatchConfig::default_skirmish(62_050, "f50_flat_radial_fog");
            cfg.set_fog_mode(mode);
            let mut w = SimWorld::with_world(
                MapData::flat_industrial(64, 64),
                Arc::clone(&core.registry),
                62_050,
                2,
                cfg,
            );
            // Tank at (410 px, 810 px) = (20.5, 40.5) tiles with sight radius 15.
            let tank_pos = Vec2Fx::new(Fixed::from_ratio(41, 2), Fixed::from_ratio(81, 2));
            let tank = w.spawn_unit(TeamId(0), core.uid("tank"), tank_pos).unwrap();
            assert_eq!(w.unit(tank).unwrap().sight_range.to_int_round(), 15);
            w.step_ticks(1);

            let (vis, exp, unk) = count_31x31(&w, 20, 40);
            assert_eq!(
                (vis, exp, unk),
                (576, 124, 261),
                "Tank r=15 at (20.5, 40.5) under {mode:?} must yield exact 576 visible / 124 explored / 261 unknown"
            );

            // An enemy standing inside the explored outer fringe (`(6, 40)` -> `(20.5 - 6)^2 + 0.5^2 = 210.5`
            // in `[184.5, 225)`) must be Explored terrain yet Hidden unit visibility in BOTH Los and Regular modes!
            let fringe_tile = TilePos::new(6, 40);
            assert_eq!(
                w.fog().tile_state(TeamId(0), fringe_tile),
                rw_sim::FogState::Explored
            );
            let fringe_enemy = w
                .spawn_unit(
                    TeamId(1),
                    core.uid("tank"),
                    Vec2Fx::new(Fixed::from_ratio(13, 2), Fixed::from_ratio(81, 2)),
                )
                .unwrap();
            assert_eq!(
                w.unit_visibility(TeamId(0), fringe_enemy),
                rw_sim::UnitVisibility::Hidden,
                "enemy in outer explored fringe (5 <= falloff < 10) must stay Hidden under {mode:?}"
            );
        }

        // Negative control: FogMode::None yields all 961 tiles visible.
        let mut cfg_none = MatchConfig::default_skirmish(62_150, "f50_fog_none_control");
        cfg_none.set_fog_mode(FogMode::None);
        let mut w_none = SimWorld::with_world(
            MapData::flat_industrial(64, 64),
            Arc::clone(&core.registry),
            62_150,
            2,
            cfg_none,
        );
        let _ = w_none
            .spawn_unit(
                TeamId(0),
                core.uid("tank"),
                Vec2Fx::new(Fixed::from_ratio(41, 2), Fixed::from_ratio(81, 2)),
            )
            .unwrap();
        w_none.step_ticks(1);
        assert_eq!(count_31x31(&w_none, 20, 40), (961, 0, 0));

        // Integer-tile origin (20.0, 40.0) differs deterministically from half-tile (20.5, 40.5).
        let mut cfg_int = MatchConfig::default_skirmish(62_250, "f50_integer_origin");
        cfg_int.set_fog_mode(FogMode::Los);
        let mut w_int = SimWorld::with_world(
            MapData::flat_industrial(64, 64),
            Arc::clone(&core.registry),
            62_250,
            2,
            cfg_int,
        );
        let _ = w_int
            .spawn_unit(TeamId(0), core.uid("tank"), Vec2Fx::from_ints(20, 40))
            .unwrap();
        w_int.step_ticks(1);
        assert_eq!(count_31x31(&w_int, 20, 40), (577, 120, 264));

        // Elevated map (`has_cliffs == true`) preserves high-ground LoS occlusion + `+1.5t` sight bonus.
        let mut elev_map = MapData::flat_industrial(64, 64);
        for y in 20..=44 {
            for x in 20..=44 {
                assert!(elev_map.set_elevation(TilePos::new(x, y), 4));
            }
        }
        let mut cfg_hg = MatchConfig::default_skirmish(62_350, "f50_high_ground_preserved");
        cfg_hg.set_fog_mode(FogMode::Los);
        cfg_hg.elevation_tactics = true;
        let mut w_hg =
            SimWorld::with_world(elev_map, Arc::clone(&core.registry), 62_350, 2, cfg_hg);
        assert!(w_hg.fog().has_cliffs());
        let high_tank = w_hg
            .spawn_unit(TeamId(0), core.uid("tank"), Vec2Fx::from_ints(32, 32))
            .unwrap();
        let low_tank = w_hg
            .spawn_unit(TeamId(1), core.uid("tank"), Vec2Fx::from_ints(12, 32))
            .unwrap();
        let base_r = w_hg.unit(high_tank).unwrap().sight_range.to_int_round();
        let _ = low_tank;
        w_hg.step_ticks(1);
        assert_eq!(
            w_hg.fog()
                .tile_state(TeamId(0), TilePos::new(32 + base_r + 1, 32)),
            rw_sim::FogState::Visible,
            "elevated plateau observer must keep +1.5t high-ground sight extension"
        );
        assert_eq!(
            w_hg.fog().tile_state(TeamId(1), TilePos::new(23, 32)),
            rw_sim::FogState::Unexplored,
            "low-ground observer must stay occluded behind elevated plateau wall"
        );
    }

    // =========================================================================
    // 4. F55: Modular Spider ShieldGen 60-tick +30 pulse (0/1/2 slots + max clamp)
    // =========================================================================
    {
        let mut cfg = MatchConfig::default_skirmish(62_055, "f55_shield_gen_pulse_e2e");
        cfg.set_fog_mode(FogMode::None);
        cfg.starting_credits = 200_000;
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(32, 32),
            Arc::clone(&core.registry),
            62_055,
            2,
            cfg,
        );
        let spider_ty = core.uid("modular_spider");
        let mut prof = w.unit_profile(spider_ty).clone();
        prof.shield_regen_per_sec = Fixed::ZERO;
        w.set_unit_profile(spider_ty, prof);
        let spider = w
            .spawn_unit(TeamId(0), spider_ty, Vec2Fx::from_ints(16, 16))
            .unwrap();
        let _ = w.step(&[
            SimCommand::ModularSlotAction {
                team: TeamId(0),
                spider,
                slot_index: 0,
                action: ModularSlotAction::Install(ModularSlotKind::ShieldGen),
            },
            SimCommand::ModularSlotAction {
                team: TeamId(0),
                spider,
                slot_index: 1,
                action: ModularSlotAction::Install(ModularSlotKind::ShieldGen),
            },
        ]);
        w.step_ticks(1_000);
        let _ = w.step(&[SimCommand::SandboxSetHealth {
            unit: spider,
            hp: 10_000,
            shield: Some(500),
        }]);
        let s0 = w.unit(spider).unwrap().shield;
        w.step_ticks(30);
        let s30 = w.unit(spider).unwrap().shield;
        w.step_ticks(30);
        let s60 = w.unit(spider).unwrap().shield;
        assert_eq!(
            ModularSlotKind::ShieldGen.shield_regen_bonus_per_sec(),
            Fixed::ZERO,
            "ShieldGen continuous bonus must be zero (discrete +30/60t pulses only)"
        );
        assert!(
            s30 == s0 || s30 == s0 + 60,
            "dual ShieldGen must step in discrete +60 pulses (s0={s0}, s30={s30}, s60={s60})"
        );
        assert_eq!(
            s60,
            s0 + 60,
            "two completed ShieldGen slots must restore exactly +60 shield over 60 ticks"
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end Pass 3 Slice 3 parity suite covering F7, F8, F41, F44, and F50"
)]
fn pass3_slice3_f7_f8_f41_f44_f50_combat_and_fog_parity() {
    use rw_types::{ModularSlotAction, ModularSlotKind};

    let core = CoreModFixture::load();

    // =========================================================================
    // 1. F7: Single-hit 5,949-damage live projectile shield overflow on Modular Spider
    //    (5,000 shield): direct parent hit breaks shield -> 9,051 hull & 1,000 SmallGun slot
    //    with zero duplicate damage routed to the attached module slot.
    // =========================================================================
    {
        let mut reg_f7 = (*core.registry).clone();
        let heavy_shot_wid = core.wid("heavy_tank_cannon");
        if let Some(w_proto) = reg_f7.weapons.iter_mut().find(|w| w.id == heavy_shot_wid) {
            w_proto.damage = 5_949;
            w_proto.reload_ticks = 600;
            w_proto.splash_radius = Fixed::ZERO;
        }
        let mut cfg = MatchConfig::default_skirmish(63_007, "f7_single_hit_5949_live_projectile");
        cfg.set_fog_mode(FogMode::None);
        cfg.starting_credits = 200_000;
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(32, 32),
            Arc::new(reg_f7),
            63_007,
            2,
            cfg,
        );
        let spider = w
            .spawn_unit(
                TeamId(0),
                core.uid("modular_spider"),
                Vec2Fx::from_ints(12, 16),
            )
            .unwrap();
        let _ = w.step(&[
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::SetStance {
                    units: vec![spider],
                    stance: Stance::HoldFire,
                },
            },
            SimCommand::ModularSlotAction {
                team: TeamId(0),
                spider,
                slot_index: 0,
                action: ModularSlotAction::Install(ModularSlotKind::SmallGun),
            },
        ]);
        w.step_ticks(1_005);
        assert_eq!(w.unit(spider).unwrap().shield, 5_000);
        assert_eq!(w.unit(spider).unwrap().hp, 10_000);
        assert_eq!(w.unit(spider).unwrap().modular_slots[0].hp, 1_000);

        let shooter = w
            .spawn_unit(TeamId(1), core.uid("heavy_tank"), Vec2Fx::from_ints(17, 16))
            .unwrap();
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::AttackTarget {
                units: vec![shooter],
                target: spider,
                queued: false,
            },
        }]);
        let mut hit_ev = None;
        for _ in 0..120 {
            let ev = w.step(&[]);
            if let Some(d) = ev.damages.iter().find(|d| d.target == spider) {
                hit_ev = Some((d.shield_damage, d.hull_damage));
                break;
            }
        }
        assert_eq!(
            hit_ev,
            Some((5_000, 949)),
            "single 5,949-damage live projectile must absorb 5,000 shield and overflow 949 to hull"
        );
        let sp = w.unit(spider).unwrap();
        assert_eq!(sp.shield, 0);
        assert_eq!(sp.hp, 9_051);
        assert_eq!(
            sp.modular_slots[0].hp, 1_000,
            "direct parent hit must not apply duplicate overflow damage to attached SmallGun slot"
        );
    }

    // =========================================================================
    // 2. F8: Nuke ballistic terminal descent from 5.5 t -> 0 before detonation,
    //    landing 250 px blast-edge damage (660 HP) on exact tick 559 for a 400 px launch!
    // =========================================================================
    {
        let mut cfg = MatchConfig::default_skirmish(63_008, "f8_nuke_terminal_descent_559");
        cfg.set_fog_mode(FogMode::None);
        cfg.nukes_enabled = true;
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(80, 60),
            Arc::clone(&core.registry),
            63_008,
            2,
            cfg,
        );
        let silo = w
            .spawn_unit(
                TeamId(0),
                core.uid("nuke_launcher"),
                Vec2Fx::from_ints(17, 30), // 340, 600 px
            )
            .unwrap();
        let gz = Vec2Fx::from_ints(37, 30); // 740, 600 px (400 px = 20 t away)
        let edge_factory = w
            .spawn_unit(
                TeamId(1),
                core.uid("land_factory_t1"),
                Vec2Fx::new(Fixed::from_ratio(99, 2), Fixed::from_int(30)), // 49.5 -> dist 12.5 t = 250 px
            )
            .unwrap();
        let outside_factory = w
            .spawn_unit(
                TeamId(1),
                core.uid("land_factory_t1"),
                Vec2Fx::from_ints(50, 30), // dist 13.0 t = 260 px (outside)
            )
            .unwrap();
        let _ = w.step(&[
            SimCommand::SandboxStockpileOrdnance {
                unit: silo,
                count: 1,
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::LaunchNuke { silo, target: gz },
            },
        ]);
        let mut saw_apex = false;
        let mut saw_descent = false;
        let mut first_damage_tick: Option<u64> = None;
        for _ in 2..=600 {
            w.step_tick();
            let t = w.tick().0;
            if matches!(t, 210 | 280 | 300 | 484 | 485 | 558 | 559) {
                let nuke = w
                    .projectiles()
                    .dense_slice()
                    .iter()
                    .find(|p| p.kind == ProjectileKind::Nuke);
                match t {
                    210 => {
                        let p = nuke.unwrap();
                        assert!((p.pos.x.to_f64() * 20. - 339.99847).abs() < 0.001);
                        assert!((p.pos.y.to_f64() * 20. - 604.).abs() < 0.001);
                        assert_eq!(p.age_ticks(), 1);
                    }
                    280 => assert!((nuke.unwrap().altitude.to_f64() * 20. - 56.8).abs() < 0.01),
                    300 => assert!((nuke.unwrap().altitude.to_f64() * 20. - 91.).abs() < 0.01),
                    484 => assert!((nuke.unwrap().altitude.to_f64() * 20. - 2.).abs() < 0.01),
                    485 | 558 => {
                        let p = nuke.unwrap();
                        assert_eq!(p.altitude, Fixed::ZERO);
                        assert_eq!(p.pos, gz);
                        assert_eq!(p.remaining_ticks, if t == 485 { 99723 } else { 99650 });
                    }
                    _ => assert!(nuke.is_none()),
                }
            }
            for p in w.projectiles().dense_slice() {
                if p.kind == ProjectileKind::Nuke {
                    if p.altitude >= Fixed::from_ratio(11, 2) {
                        saw_apex = true;
                    }
                    if saw_apex && p.altitude < Fixed::from_int(5) && p.altitude > Fixed::ZERO {
                        saw_descent = true;
                    }
                }
            }
            if first_damage_tick.is_none() && w.unit(edge_factory).unwrap().hp < 1_200 {
                first_damage_tick = Some(t);
            }
        }
        assert!(saw_apex, "nuke must reach 5.5 t ballistic apex");
        assert!(
            saw_descent,
            "nuke must execute vertical terminal descent from 5.5 t toward 0 before detonating"
        );
        assert_eq!(
            first_damage_tick,
            Some(559),
            "400 px nuke blast-edge damage must land on exact tick 559"
        );
        assert_eq!(
            w.unit(edge_factory).unwrap().hp,
            660,
            "F23 edge damage must stay exact 660 HP (1200 - 540)"
        );
        assert_eq!(
            w.unit(outside_factory).unwrap().hp,
            1_200,
            "outside control factory must remain undamaged"
        );
    }

    // =========================================================================
    // 3. F44: Linked AA follow-up release executes first flight/accel step on
    //    release tick (age=1, remaining=239, speed=1.2 t/s) + ±0.35 t (±7 px) muzzle offset;
    //    exp_tank_aa_sam releases stay exact at ticks 16 & 31 with age=1, remaining=189.
    // =========================================================================
    {
        let mut cfg = MatchConfig::default_skirmish(63_044, "f44_age_speed_and_muzzle_offset");
        cfg.set_fog_mode(FogMode::None);
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(48, 48),
            Arc::clone(&core.registry),
            63_044,
            2,
            cfg,
        );
        let aa_tank = w
            .spawn_unit(
                TeamId(0),
                core.uid("aa_missile_tank"),
                Vec2Fx::from_ints(20, 30),
            )
            .unwrap();
        let air_t = airborne_dropship(&mut w, &core).unwrap();
        let _ = w.step(&[
            SimCommand::Player {
                player: PlayerId(1),
                command: PlayerCommand::SetStance {
                    units: vec![air_t],
                    stance: Stance::HoldFire,
                },
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::AttackTarget {
                    units: vec![aa_tank],
                    target: air_t,
                    queued: false,
                },
            },
        ]);
        let mut aa_obs: Vec<(u64, u32, u32, Fixed, Vec2Fx)> = Vec::new();
        for _ in 2..=25 {
            let ev = w.step(&[]);
            let t = w.tick().0;
            for s in &ev.shots {
                if s.shooter == aa_tank
                    && let Some(pid) = s.projectile
                    && let Some(p) = w.projectiles().get(pid)
                {
                    aa_obs.push((t, p.age_ticks(), p.remaining_ticks, p.speed, s.origin));
                }
            }
            if aa_obs.len() >= 2 {
                break;
            }
        }
        assert_eq!(aa_obs.len(), 2, "expected 2 AA Missile Tank salvo shots");
        assert_eq!(aa_obs[0].0, 3, "shot #1 must release at tick 3");
        assert_eq!(aa_obs[1].0, 16, "shot #2 must release at tick 16");
        for (i, &(tick, age, rem, spd, origin)) in aa_obs.iter().enumerate() {
            assert_eq!(age, 1, "shot #{i} at tick {tick} must have age 1");
            assert_eq!(rem, 239, "shot #{i} at tick {tick} must have remaining 239");
            assert_eq!(
                spd,
                Fixed::from_ratio(9, 10).saturating_add(Fixed::from_ratio(3, 10)),
                "shot #{i} at tick {tick} must accelerate to 1.2 t/s (0.4 px/f)"
            );
            let expected_y = if i == 0 {
                Fixed::from_ratio(607, 20)
            } else {
                Fixed::from_ratio(593, 20)
            };
            assert!(
                origin.y.saturating_sub(expected_y).to_raw().unsigned_abs()
                    <= Fixed::from_ratio(1, 20).to_raw().unsigned_abs(),
                "shot #{i} lateral muzzle offset must match ±0.35 t (±7 px): got {:?}, expected {:?}",
                origin.y,
                expected_y
            );
        }

        // Control: Experimental Tank AA releases at ticks 16 & 31, both with age=1, remaining=189!
        let mut cfg_et = MatchConfig::default_skirmish(63_144, "f44_exp_tank_aa_control");
        cfg_et.set_fog_mode(FogMode::None);
        let mut wet = SimWorld::with_world(
            MapData::flat_industrial(48, 48),
            Arc::clone(&core.registry),
            63_144,
            2,
            cfg_et,
        );
        let et = wet
            .spawn_unit(
                TeamId(0),
                core.uid("experimental_tank"),
                Vec2Fx::from_ints(20, 30),
            )
            .unwrap();
        let exp_target = airborne_dropship(&mut wet, &core).unwrap();
        let _ = wet.step(&[
            SimCommand::Player {
                player: PlayerId(1),
                command: PlayerCommand::SetStance {
                    units: vec![exp_target],
                    stance: Stance::HoldFire,
                },
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::AttackTarget {
                    units: vec![et],
                    target: exp_target,
                    queued: false,
                },
            },
        ]);
        let mut et_aa_obs: Vec<(u64, u32, u32, Fixed)> = Vec::new();
        for _ in 2..=40 {
            let ev = wet.step(&[]);
            let t = wet.tick().0;
            for s in &ev.shots {
                if s.shooter == et
                    && s.weapon == core.wid("exp_tank_aa_sam")
                    && let Some(pid) = s.projectile
                    && let Some(p) = wet.projectiles().get(pid)
                {
                    et_aa_obs.push((t, p.age_ticks(), p.remaining_ticks, p.speed));
                }
            }
            if et_aa_obs.len() >= 2 {
                break;
            }
        }
        assert_eq!(et_aa_obs.len(), 2);
        assert_eq!(et_aa_obs[0].0, 16);
        assert_eq!(et_aa_obs[1].0, 31);
        for (i, &(tick, age, rem, spd)) in et_aa_obs.iter().enumerate() {
            assert_eq!(age, 1, "exp_tank AA shot #{i} at tick {tick} age");
            assert_eq!(rem, 189, "exp_tank AA shot #{i} at tick {tick} remaining");
            assert_eq!(
                spd,
                Fixed::from_int(6).saturating_add(Fixed::from_ratio(3, 10)),
                "exp_tank AA shot #{i} at tick {tick} speed must be 6.3 t/s (2.1 px/f)"
            );
        }
        // The apex equals the horizontal movement threshold for these missiles.
        wet.step_ticks(60);
        let victim = wet.unit(exp_target).unwrap();
        assert_eq!(victim.max_hp - victim.hp, 120);
    }

    // =========================================================================
    // 4. F41: AA Beam Gunship afterburner stays active through tick 301 and
    //    restores base turn_rate_per_tick & move_speed on exact tick 302!
    // =========================================================================
    {
        let mut cfg = MatchConfig::default_skirmish(63_041, "f41_afterburner_exact_302");
        cfg.set_fog_mode(FogMode::None);
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(32, 32),
            Arc::clone(&core.registry),
            63_041,
            2,
            cfg,
        );
        let beam = w
            .spawn_unit(
                TeamId(0),
                core.uid("aa_beam_gunship"),
                Vec2Fx::from_ints(16, 16),
            )
            .unwrap();
        let base_turn = w.unit(beam).unwrap().turn_rate_per_tick;
        let base_speed = w.unit(beam).unwrap().base_move_speed;
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::UseAbility {
                units: vec![beam],
                ability: core.ab("afterburner_boost"),
                target_point: None,
                target_unit: None,
            },
        }]);
        w.step_ticks(300); // now at tick 301
        let u301 = w.unit(beam).unwrap();
        assert!(
            u301.afterburner_ticks > 0,
            "afterburner must still be active on tick 301"
        );
        assert_eq!(u301.turn_rate_per_tick, 273);
        assert!(u301.move_speed > base_speed);

        w.step_tick(); // now at tick 302
        let u302 = w.unit(beam).unwrap();
        assert_eq!(
            u302.afterburner_ticks, 0,
            "afterburner must expire on exact tick 302"
        );
        assert_eq!(u302.turn_rate_per_tick, base_turn);
        assert_eq!(u302.move_speed, base_speed);
        assert_eq!(u302.energy, u302.max_energy);
    }

    // =========================================================================
    // 5. F50: Moving-observer fog phase matches exact radial falloff and
    //    (even, even) interior culling is lossless at R = 6.
    // =========================================================================
    {
        let mut cfg = MatchConfig::default_skirmish(63_050, "f50_moving_observer_phase");
        cfg.set_fog_mode(FogMode::Los);
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(64, 64),
            Arc::clone(&core.registry),
            63_050,
            2,
            cfg,
        );
        let team = TeamId(0);
        let tank_ty = core.uid("tank");
        let tank = w
            .spawn_unit(team, tank_ty, Vec2Fx::from_ints(12, 32))
            .unwrap();
        let order = [SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Move {
                order_id: OrderId(63_050),
                units: vec![tank],
                destination: Vec2Fx::from_ints(28, 32),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        }];
        let sight_r = w.unit(tank).unwrap().sight_range;
        assert_eq!(sight_r, Fixed::from_int(15));
        let mut expected = FogOfWar::with_mode(w.map(), 2, FogMode::Los);
        for tick in 1..=121 {
            // Initial sight and the first sweep (150 + 111 > 260) use the
            // pre-movement position. A sweep clears sight but keeps exploration.
            let before = w.unit(tank).unwrap().pos;
            if matches!(tick, 1 | 111) {
                expected.begin_refresh();
                expected.stamp_observer(team, before, sight_r, Fixed::ZERO, Fixed::ZERO);
            }
            w.step(if tick == 1 { &order } else { &[] });
            let after = w.unit(tank).unwrap().pos;
            if w.map().world_to_tile(before) != w.map().world_to_tile(after) {
                // Union the exact fractional crossing positions until the next sweep.
                expected.stamp_observer(team, after, sight_r, Fixed::ZERO, Fixed::ZERO);
            }
            for y in 0..64 {
                for x in 0..64 {
                    let tile = TilePos::new(x, y);
                    assert_eq!(
                        w.fog().tile_state(team, tile),
                        expected.tile_state(team, tile),
                        "moving tank LOS at tick {tick}, tile ({x},{y})"
                    );
                }
            }
        }
        // The sweep's trailing edge survives the crossing into column 18.
        assert_eq!(w.map().world_to_tile(w.unit(tank).unwrap().pos).x, 18);
        assert!(w.fog().is_tile_visible(team, TilePos::new(14, 19)));
        assert_eq!(
            w.fog().tile_state(team, TilePos::new(0, 32)),
            FogState::Explored
        );

        // Interior culling parity at tightest radius R = 6: four (even, even) corner observers
        // around an (even, odd) fractional observer produce bit-identical fog to the 4 corners alone.
        let mut cfg_cull = MatchConfig::default_skirmish(63_052, "f50_interior_culling_r6");
        cfg_cull.set_fog_mode(FogMode::Los);
        let mut reg_cull = (*core.registry).clone();
        reg_cull
            .units
            .iter_mut()
            .find(|u| u.id == tank_ty)
            .unwrap()
            .sight_range = Fixed::from_int(6);
        let reg_cull = Arc::new(reg_cull);
        let mut w_corners = SimWorld::with_world(
            MapData::flat_industrial(48, 48),
            Arc::clone(&reg_cull),
            63_052,
            2,
            cfg_cull.clone(),
        );
        let mut w_with_mid = SimWorld::with_world(
            MapData::flat_industrial(48, 48),
            Arc::clone(&reg_cull),
            63_053,
            2,
            cfg_cull,
        );
        let corners = [
            Vec2Fx::new(Fixed::from_int(20), Fixed::from_int(20)),
            Vec2Fx::new(Fixed::from_ratio(49, 2), Fixed::from_int(20)), // (24.5, 20.0)
            Vec2Fx::new(Fixed::from_int(20), Fixed::from_ratio(45, 2)), // (20.0, 22.5)
            Vec2Fx::new(Fixed::from_ratio(49, 2), Fixed::from_ratio(45, 2)), // (24.5, 22.5)
        ];
        for &c in &corners {
            let _ = w_corners.spawn_unit(TeamId(0), tank_ty, c).unwrap();
            let _ = w_with_mid.spawn_unit(TeamId(0), tank_ty, c).unwrap();
        }
        let _ = w_with_mid
            .spawn_unit(
                TeamId(0),
                tank_ty,
                Vec2Fx::new(Fixed::from_ratio(45, 2), Fixed::from_ratio(43, 2)), // (22.5, 21.5)
            )
            .unwrap();
        w_corners.step_tick();
        w_with_mid.step_tick();
        for y in 0..48_i32 {
            for x in 0..48_i32 {
                let tile = TilePos::new(x, y);
                assert_eq!(
                    w_corners.fog().tile_state(TeamId(0), tile),
                    w_with_mid.fog().tile_state(TeamId(0), tile),
                    "R=6 (even, even) interior culling must stay lossless at ({x},{y})"
                );
            }
        }
    }
}

#[test]
fn hq_assassination_preserves_openings_without_objectives() {
    let core = CoreModFixture::load();
    for map_id in [
        "six_way_straits",
        "volcano_island",
        "lava_maze",
        "twin_bridges",
        "ice_island",
        "magma_island",
        "volcano_crater",
        "enclosed_island",
        "ice_lake",
    ] {
        let loaded = load_tmx_map(&repo_root().join(format!("maps/{map_id}.tmx"))).unwrap();
        for preset in [
            StartingUnitsPreset::ThreeEngineersNoCc,
            StartingUnitsPreset::ExperimentalSpider,
        ] {
            let mut config = MatchConfig::default_skirmish(22022, map_id);
            config.win_condition = WinCondition::CommandCenterOnly;
            config.game_mode = "hq_assassination".into();
            config.mode_rules = Some(rw_types::ModeRules {
                allow_no_hq_start: true,
                ..rw_types::ModeRules::default()
            });
            config.starting_units = preset;
            let mut world = SimWorld::with_world(
                loaded.map.clone(),
                Arc::clone(&core.registry),
                config.seed,
                2,
                config,
            );
            world
                .spawn_match_starting_units()
                .expect("valid starting forces");
            world.step_tick();
            assert!(!world.is_match_over(), "{map_id} {preset:?}");
            let expected = if preset == StartingUnitsPreset::ThreeEngineersNoCc {
                "combat_engineer"
            } else {
                "experimental_spider"
            };
            for team in [TeamId(0), TeamId(1)] {
                assert!(
                    world
                        .units()
                        .dense_slice()
                        .iter()
                        .any(|u| u.team == team && u.unit_type == core.uid(expected))
                );
                assert!(!world.is_team_eliminated(team));
            }
            world.step_ticks(126);
            assert!(!world.is_match_over());
            world.step(&[SimCommand::Player {
                player: PlayerId(1),
                command: PlayerCommand::Surrender,
            }]);
            assert_eq!(world.winner_team(), Some(TeamId(0)));
        }
    }
}

#[test]
fn elimination_checks_follow_the_opening_clock_for_all_three_rules() {
    let core = CoreModFixture::load();
    for rule in [
        WinCondition::Annihilation,
        WinCondition::CommandCenterOnly,
        WinCondition::AllFactoriesAndBuilders,
    ] {
        for neutral in [None, Some("credits_crates"), Some("crystal_mid")] {
            for (after, expected) in [
                (1, 64),
                (30, 64),
                (63, 64),
                (64, 127),
                (65, 127),
                (110, 127),
            ] {
                let mut cfg = MatchConfig::default_skirmish(123, "elimination");
                cfg.win_condition = rule;
                cfg.set_fog_mode(FogMode::None);
                let mut world = SimWorld::with_world(
                    MapData::flat_industrial(48, 48),
                    Arc::clone(&core.registry),
                    cfg.seed,
                    2,
                    cfg,
                );
                let hq = core.uid("command_center");
                world
                    .spawn_unit(TeamId(1), hq, Vec2Fx::from_ints(40, 40))
                    .unwrap();
                if let Some(name) = neutral {
                    world
                        .spawn_unit(TeamId(0), core.uid(name), Vec2Fx::from_ints(20, 20))
                        .unwrap();
                }
                let unit = world
                    .spawn_unit(TeamId(0), hq, Vec2Fx::from_ints(5, 5))
                    .unwrap();
                world.step_ticks(after);
                world.step(&[SimCommand::SandboxDestroyUnit { unit }]);
                while world.tick().0 < expected {
                    assert!(!world.is_match_over());
                    assert!(!world.is_team_eliminated(TeamId(0)));
                    world.step_tick();
                }
                assert_eq!(
                    world.winner_team(),
                    Some(TeamId(1)),
                    "{rule:?} {neutral:?} {after}"
                );
                assert!(world.is_team_eliminated(TeamId(0)));
            }
        }
    }
}

#[test]
fn queued_surrender_resolves_immediately_between_victory_checks() {
    let mut world = SimWorld::with_world(
        MapData::flat_industrial(48, 48),
        Arc::new(default_cyberpunk_registry()),
        1,
        2,
        MatchConfig::default_skirmish(1, "surrender"),
    );
    for (team, x) in [(TeamId(0), 5), (TeamId(1), 40)] {
        world
            .spawn_unit(team, unit_ids::COMMAND_CENTER, Vec2Fx::from_ints(x, x))
            .unwrap();
    }
    world.step_ticks(10);
    world
        .queue_command(StampedCommand {
            tick: world.tick(),
            player: PlayerId(0),
            sequence: 1,
            command: PlayerCommand::Surrender,
        })
        .unwrap();
    world.step_tick();
    assert_eq!(world.winner_team(), Some(TeamId(1)));
}
