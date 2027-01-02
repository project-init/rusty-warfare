//! Wave 2 regression coverage:
//! 1. `snapshot_replaces_all_extended_state` — strict full-state replacement on `import_combat_state`
//!    and rejection of truncated snapshots.
//! 2. `built_in_profiles_are_explicit` — explicit `UnitTraitsProto` on all 31 built-in units,
//!    strict non-inference on loaded mods with familiar slugs, and 400 default / authored warmups.
//! 3. `classic_map_current_recording` — classic TMX with unit aliases, absent optional HD layers,
//!    bounded external TSX, save/reload verification under the sole current `MapData::content_hash`,
//!    and hash mismatch on authored data mutation.

#![expect(
    clippy::too_many_lines,
    clippy::unwrap_used,
    reason = "integration tests verify complete Wave 2 snapshot, profile, and classic TMX contracts"
)]

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use rw_sim::tmx::{TmxError, load_tmx_map};
use rw_sim::{
    AiDirective, CombatStateSnapshot, ExtractorBranch, FogState, MapData, MapScenario, SimCommand,
    SimWorld, UnitRole, UnitSimProfile, default_cyberpunk_registry, unit_ids,
};
use rw_types::{
    AiPosture, BakedRegistry, Fixed, FogMode, MatchConfig, ModManifestMeta, MoveDomain, OrderId,
    PlayerCommand, PlayerControl, PlayerId, PlayerSlot, RoutePolicy, StampedCommand, SteeringModel,
    TargetPriority, TeamId, TerrainKind, Tick, TilePos, UnitTraitsProto, Vec2Fx, WeaponTraitsProto,
};

use crate::common::core_registry;

struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn make_dirty_world(reg: &Arc<BakedRegistry>, seed: u64, with_scenario: bool) -> SimWorld {
    let mut map = MapData::flat_industrial(48, 48);
    if with_scenario {
        map.scenario = Some(MapScenario {
            map_type: Some(String::from("mission")),
            win_condition: Some(String::from("none")),
            lose_condition: Some(String::from("none")),
            share_fog_with_allies: false,
            reveal_tiles: vec![TilePos::new(20, 20)],
            ..MapScenario::default()
        });
    }
    let mut cfg = MatchConfig::default_skirmish(seed, "dirty_dest");
    cfg.set_fog_mode(FogMode::Los);
    cfg.players = vec![
        PlayerSlot {
            id: PlayerId(0),
            name: String::from("Dirty0"),
            team: TeamId(1),
            control: PlayerControl::Human,
            color_index: 0,
        },
        PlayerSlot {
            id: PlayerId(1),
            name: String::from("Dirty1"),
            team: TeamId(0),
            control: PlayerControl::Human,
            color_index: 1,
        },
    ];
    let mut dirty = SimWorld::with_world(map, Arc::clone(reg), seed, 2, cfg);
    let u0 = dirty
        .spawn_unit_for_player(PlayerId(0), unit_ids::TANK, Vec2Fx::from_ints(10, 10))
        .unwrap();
    let _u1 = dirty
        .spawn_unit_for_player(PlayerId(1), unit_ids::HEAVY_TANK, Vec2Fx::from_ints(36, 36))
        .unwrap();
    let _ = dirty.spawn_destructible_tree(Vec2Fx::from_ints(18, 18), 1, Some(2));
    assert!(dirty.damage_destructible_tree(0, 150, Vec2Fx::from_ints(1, 0)));
    dirty.set_mod_state_hash([0xAA; 32]);
    dirty.set_shared_control(true);
    dirty.set_team_income_multiplier(TeamId(0), 250);
    dirty.set_player_income_multiplier(PlayerId(0), 175);
    let _ = dirty.step(&[
        SimCommand::AiDirectiveUpdate {
            team: TeamId(0),
            directive: AiDirective {
                posture: AiPosture::AllIn,
                target_priority: TargetPriority::HighestThreat,
                attack_sector: Some(TilePos::new(12, 12)),
                defend_sector: Some(TilePos::new(36, 36)),
                preferred_domain: Some(MoveDomain::Land),
                updated_tick: Tick(1),
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::Surrender,
        },
    ]);
    dirty
        .queue_command(StampedCommand {
            tick: Tick(dirty.tick().0 + 4),
            player: PlayerId(1),
            sequence: 1,
            command: PlayerCommand::Move {
                units: vec![u0],
                order_id: OrderId(99),
                destination: Vec2Fx::from_ints(16, 16),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        })
        .unwrap();
    dirty.step_ticks(2);
    assert_ne!(dirty.tree_edits(), []);
    assert!(!dirty.pending_commands().is_empty());
    assert_ne!(dirty.queued_command_log(), []);
    assert!(dirty.has_surrendered(PlayerId(0)));
    assert_eq!(dirty.checksums().mod_state, [0xAA; 32]);
    dirty
}

#[test]
fn snapshot_replaces_all_extended_state() {
    let reg = Arc::new(default_cyberpunk_registry());

    // 1. Source with distinct non-empty extended state: alliances, isolated sensors,
    //    surrendered player, scenario runtime, tree edit log, queued commands, AI directive,
    //    and mod state hash.
    let mut src_map = MapData::flat_industrial(48, 48);
    src_map.scenario = Some(MapScenario {
        map_type: Some(String::from("mission")),
        win_condition: Some(String::from("none")),
        lose_condition: Some(String::from("none")),
        share_fog_with_allies: false,
        reveal_tiles: vec![TilePos::new(6, 6)],
        ..MapScenario::default()
    });
    let mut src_cfg = MatchConfig::default_skirmish(7_002, "nonempty_src");
    src_cfg.set_fog_mode(FogMode::Los);
    src_cfg.players = vec![
        PlayerSlot {
            id: PlayerId(0),
            name: String::from("Src0"),
            team: TeamId(0),
            control: PlayerControl::Human,
            color_index: 0,
        },
        PlayerSlot {
            id: PlayerId(1),
            name: String::from("Src1"),
            team: TeamId(1),
            control: PlayerControl::Human,
            color_index: 1,
        },
    ];
    let mut src_nonempty = SimWorld::with_world(src_map, Arc::clone(&reg), 7_002, 2, src_cfg);
    let src_tank = src_nonempty
        .spawn_unit_for_player(PlayerId(0), unit_ids::TANK, Vec2Fx::from_ints(24, 24))
        .unwrap();
    let _ = src_nonempty.spawn_destructible_tree(Vec2Fx::from_ints(30, 30), 2, None);
    src_nonempty.set_mod_state_hash([0x55; 32]);
    let _ = src_nonempty.step(&[
        SimCommand::AiDirectiveUpdate {
            team: TeamId(1),
            directive: AiDirective {
                posture: AiPosture::Turtle,
                target_priority: TargetPriority::Structure,
                attack_sector: None,
                defend_sector: Some(TilePos::new(40, 40)),
                preferred_domain: Some(MoveDomain::Air),
                updated_tick: Tick(2),
            },
        },
        SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::Surrender,
        },
    ]);
    src_nonempty
        .queue_command(StampedCommand {
            tick: Tick(src_nonempty.tick().0 + 3),
            player: PlayerId(0),
            sequence: 7,
            command: PlayerCommand::Move {
                units: vec![src_tank],
                order_id: OrderId(7),
                destination: Vec2Fx::from_ints(28, 24),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        })
        .unwrap();
    src_nonempty.step_ticks(2);

    let nonempty_bytes = postcard::to_stdvec(&src_nonempty.export_combat_state()).unwrap();
    let nonempty_snap: CombatStateSnapshot = postcard::from_bytes(&nonempty_bytes).unwrap();

    let mut dst_nonempty = make_dirty_world(&reg, 7_002, true);
    dst_nonempty.import_combat_state(nonempty_snap);

    assert_eq!(dst_nonempty.checksums(), src_nonempty.checksums());
    assert!(!dst_nonempty.has_surrendered(PlayerId(0)));
    assert!(dst_nonempty.has_surrendered(PlayerId(1)));
    assert_eq!(dst_nonempty.tree_edits(), src_nonempty.tree_edits());
    assert_eq!(
        dst_nonempty.pending_commands(),
        src_nonempty.pending_commands()
    );
    assert_eq!(
        dst_nonempty.queued_command_log(),
        src_nonempty.queued_command_log()
    );
    assert_eq!(
        dst_nonempty.ai_directive(TeamId(0)),
        src_nonempty.ai_directive(TeamId(0))
    );
    assert_eq!(
        dst_nonempty.ai_directive(TeamId(1)),
        src_nonempty.ai_directive(TeamId(1))
    );
    assert_eq!(
        dst_nonempty.player_fog_tile_state(PlayerId(0), TilePos::new(24, 24)),
        FogState::Visible
    );
    assert_eq!(
        dst_nonempty.player_fog_tile_state(PlayerId(1), TilePos::new(24, 24)),
        src_nonempty.player_fog_tile_state(PlayerId(1), TilePos::new(24, 24))
    );
    assert_eq!(dst_nonempty.checksums().mod_state, [0x55; 32]);
    assert!(!dst_nonempty.config().shared_control);

    for tick_offset in 0..8 {
        let ev_src = src_nonempty.step(&[]);
        let ev_dst = dst_nonempty.step(&[]);
        assert_eq!(
            ev_src.deaths.len(),
            ev_dst.deaths.len(),
            "step offset {tick_offset} deaths diverged"
        );
        assert_eq!(
            dst_nonempty.checksums(),
            src_nonempty.checksums(),
            "step offset {tick_offset} checksum diverged after non-empty snapshot import"
        );
    }

    // 2. Source with empty extended state imported into a fresh dirty destination world must wipe
    //    every stale extended field cleanly.
    let mut empty_cfg = MatchConfig::default_skirmish(7_003, "empty_src");
    empty_cfg.set_fog_mode(FogMode::Los);
    let mut src_empty = SimWorld::with_world(
        MapData::flat_industrial(48, 48),
        Arc::clone(&reg),
        7_003,
        2,
        empty_cfg,
    );
    src_empty.step_ticks(2);
    let empty_bytes = postcard::to_stdvec(&src_empty.export_combat_state()).unwrap();
    let empty_snap: CombatStateSnapshot = postcard::from_bytes(&empty_bytes).unwrap();

    let mut dst_empty = make_dirty_world(&reg, 7_003, true);
    dst_empty.import_combat_state(empty_snap.clone());

    assert_eq!(dst_empty.checksums(), src_empty.checksums());
    assert_eq!(dst_empty.fog().blake3_hash(), src_empty.fog().blake3_hash());
    assert_eq!(
        dst_empty.player_fog_tile_state(PlayerId(0), TilePos::new(10, 10)),
        FogState::Unexplored
    );
    assert_eq!(
        dst_empty.player_fog_tile_state(PlayerId(1), TilePos::new(36, 36)),
        FogState::Unexplored
    );
    assert!(dst_empty.surrendered_players().is_empty());
    assert_eq!(dst_empty.tree_edits(), []);
    assert!(dst_empty.pending_commands().is_empty());
    assert_eq!(dst_empty.queued_command_log(), []);
    assert_eq!(
        dst_empty.checksums().mod_state,
        src_empty.checksums().mod_state
    );
    assert_ne!(dst_empty.checksums().mod_state, [0xAA; 32]);
    assert!(!dst_empty.config().shared_control);
    assert_eq!(
        dst_empty.ai_directive(TeamId(0)),
        Some(&AiDirective::default())
    );

    let mut dst_empty_step = make_dirty_world(&reg, 7_003, false);
    dst_empty_step.import_combat_state(empty_snap);
    for tick_offset in 0..8 {
        let _ = src_empty.step(&[]);
        let _ = dst_empty_step.step(&[]);
        assert_eq!(
            dst_empty_step.checksums(),
            src_empty.checksums(),
            "step offset {tick_offset} checksum diverged after empty snapshot import"
        );
    }

    // 3. Truncated runtime snapshots must fail deserialization cleanly.
    for cut in [
        0,
        nonempty_bytes.len() / 2,
        nonempty_bytes.len().saturating_sub(8),
        nonempty_bytes.len().saturating_sub(1),
    ] {
        assert!(
            postcard::from_bytes::<CombatStateSnapshot>(&nonempty_bytes[..cut]).is_err(),
            "truncated snapshot of len {cut}/{} must be rejected",
            nonempty_bytes.len()
        );
    }
}

#[test]
fn built_in_profiles_are_explicit() {
    // 1. All 31 built-in units carry explicit `UnitTraitsProto` roles and produce identical
    //    profiles standalone and in-registry.
    let builtin = default_cyberpunk_registry();
    assert_eq!(builtin.units.len(), 31);
    for u in &builtin.units {
        assert!(
            u.traits.role.is_some(),
            "built-in unit `{}` must declare an explicit traits.role",
            u.code_name
        );
        let in_reg = UnitSimProfile::derive_from_proto_in_registry(u, &builtin);
        let standalone = UnitSimProfile::derive_from_proto(u);
        assert_eq!(
            in_reg, standalone,
            "built-in unit `{}` must derive identically with or without registry",
            u.code_name
        );
    }

    let profile = |id| {
        let u = builtin.unit(id).expect("built-in unit");
        UnitSimProfile::derive_from_proto_in_registry(u, &builtin)
    };

    // Spot-check all key built-in roles, specs, turrets, and movement parameters.
    let cc = profile(unit_ids::COMMAND_CENTER);
    assert_eq!(cc.role, UnitRole::CommandCenter);
    assert_eq!(cc.income_per_sec, 18);
    assert_eq!(cc.detects_stealth_range, Fixed::from_int(12));
    assert_eq!(cc.max_damage_per_hit, Some(2_500));
    assert_eq!(cc.turrets[0].turn_rate_per_tick, 32_768);
    assert_eq!(
        cc.can_produce,
        vec![unit_ids::BUILDER, unit_ids::COMBAT_ENGINEER]
    );

    let ext_reinf = profile(unit_ids::EXTRACTOR_REINFORCED);
    assert_eq!(
        ext_reinf.role,
        UnitRole::Extractor {
            tier: 3,
            branch: ExtractorBranch::Reinforced,
        }
    );
    assert_eq!(ext_reinf.cumulative_cost, 9_100);
    assert_eq!(ext_reinf.declared_price(), 10_100);
    assert_eq!(ext_reinf.revert_flat_refund, Some(2_000));
    assert_eq!(ext_reinf.revert_ticks, 333);

    let ext_oc = profile(unit_ids::EXTRACTOR_OVERCLOCKED);
    assert_eq!(ext_oc.income_per_sec, 30);
    assert_eq!(ext_oc.revert_flat_refund, Some(4_000));
    assert_eq!(ext_oc.revert_ticks, 3_000);

    let fab3 = profile(unit_ids::FABRICATOR_T3);
    assert_eq!(fab3.role, UnitRole::Fabricator { tier: 3 });
    assert_eq!(fab3.direct_build_time_ticks, Some(6_667));
    assert_eq!(fab3.death_explosion_damage, 850);

    let builder = profile(unit_ids::BUILDER);
    assert_eq!(builder.role, UnitRole::Builder);
    assert_eq!(builder.steering_model, SteeringModel::Boarding);
    assert_eq!(builder.build_range, Fixed::from_ratio(17, 4));
    assert_eq!(builder.nano_warmup_ticks, 30);
    assert!(builder.nano_requires_body_alignment);

    let ceng = profile(unit_ids::COMBAT_ENGINEER);
    assert_eq!(ceng.build_power, 2);
    assert_eq!(
        ceng.can_produce,
        vec![unit_ids::HEAVY_TANK, unit_ids::BUILDER]
    );
    assert_eq!(ceng.can_force_nano_build, ceng.can_produce);
    assert_eq!(ceng.turrets[0].turn_rate_per_tick, 640);

    let htank = profile(unit_ids::HEAVY_TANK);
    assert_eq!(htank.steering_model, SteeringModel::HeavyTracked);
    assert_eq!(htank.turrets.len(), 2);
    assert_eq!(htank.turrets[0].turn_rate_per_tick, 546);

    let arty = profile(unit_ids::ARTILLERY);
    assert!(arty.is_fixed_firing);
    assert_eq!(arty.turrets[0].max_traverse_half, 4_096);

    let ld = profile(unit_ids::LASER_DEFENSE);
    assert_eq!(ld.role, UnitRole::LaserDefense);
    assert_eq!(ld.laser_defense.unwrap().max_charges, 10);

    let radar = profile(unit_ids::RADAR_TOWER);
    assert_eq!(radar.role, UnitRole::Radar);
    assert_eq!(radar.radar_range, Fixed::from_int(36));

    assert!(profile(unit_ids::STEALTH_STRIKER).is_stealth);
    assert!(profile(unit_ids::SUBMARINE).can_submerge);

    let destroyer = profile(unit_ids::NAVAL_DESTROYER);
    assert_eq!(destroyer.lateral_drag_q8, 100);
    assert_eq!(destroyer.accel_per_sec.to_raw(), 262_140);
    assert_eq!(destroyer.decel_per_sec.to_raw(), 393_215);
    assert_eq!(destroyer.turrets.len(), 2);
    assert!(destroyer.turret_multi_targeting);

    for mech_id in [unit_ids::AMPHIBIOUS_MECH, unit_ids::LIGHTNING_MECH] {
        let m = profile(mech_id);
        assert_eq!(m.accel_per_sec.to_raw(), 655_360);
        assert_eq!(m.decel_per_sec.to_raw(), 838_860);
    }

    let gunship = profile(unit_ids::GUNSHIP);
    assert!(gunship.has_rotor);
    assert!(gunship.requires_liftoff_before_move);
    assert_eq!(gunship.cruise_altitude, Fixed::from_ratio(9, 2));

    let dropship = profile(unit_ids::DROPSHIP);
    assert_eq!(dropship.role, UnitRole::Transport);
    assert_eq!(dropship.transport_capacity, 4);
    assert!(dropship.starts_landed_over_land);
    assert_eq!(dropship.cruise_altitude, Fixed::from_ratio(35, 20));

    let silo = profile(unit_ids::NUKE_SILO);
    assert_eq!(silo.nuke_spec.unwrap().build_ticks, 3_334);
    let anti = profile(unit_ids::ANTI_NUKE);
    assert_eq!(anti.anti_nuke_spec.unwrap().build_ticks, 1_429);
    let rbay = profile(unit_ids::REPAIR_BAY);
    assert_eq!(rbay.role, UnitRole::RepairBay);
    assert_eq!(rbay.build_power, 2);

    // 2. A loaded mod with familiar unit/weapon slugs and omitted traits gets ONLY normal
    //    defaults — never name-inferred roles, specs, motion models, or behaviors.
    let template_unit = builtin.unit(unit_ids::TANK).unwrap().clone();
    let template_struct = builtin.unit(unit_ids::COMMAND_CENTER).unwrap().clone();
    let template_air = builtin.unit(unit_ids::DROPSHIP).unwrap().clone();
    let template_weapon = builtin.weapons[0].clone();

    let mut mod_units = Vec::new();
    for (idx, (slug, base)) in [
        ("core:command_center", &template_struct),
        ("core:nuke_silo", &template_struct),
        ("core:builder", &template_unit),
        ("core:stealth_striker", &template_unit),
        ("core:submarine", &template_unit),
        ("core:dropship", &template_air),
        ("core:bug_generator", &template_struct),
        ("core:crystal_mid", &template_struct),
    ]
    .into_iter()
    .enumerate()
    {
        let mut u = base.clone();
        u.id = rw_types::UnitTypeId(u16::try_from(idx + 1).unwrap());
        u.code_name = String::from(slug);
        u.traits = UnitTraitsProto::default();
        mod_units.push(u);
    }
    let mut mod_weapon = template_weapon;
    mod_weapon.id = rw_types::WeaponId(1);
    mod_weapon.code_name = String::from("core:nautilus_torpedo_salvo");
    mod_weapon.traits = WeaponTraitsProto::default();
    for u in &mut mod_units {
        u.weapons = vec![mod_weapon.id];
        u.abilities.clear();
    }

    let mod_reg = Arc::new(
        BakedRegistry::bake(
            vec![ModManifestMeta {
                mod_id: String::from("familiar_slug_mod"),
                version: String::from("1.0.0"),
                content_hash: [0x11; 32],
            }],
            mod_units,
            vec![mod_weapon],
            Vec::new(),
        )
        .unwrap(),
    );

    let mod_cc = UnitSimProfile::derive_from_proto_in_registry(&mod_reg.units[0], &mod_reg);
    assert_eq!(mod_cc.role, UnitRole::Turret);
    assert_eq!(mod_cc.income_per_sec, 0);
    assert_eq!(mod_cc.max_damage_per_hit, None);
    assert_eq!(mod_cc.speed_scale_pct, 100);

    let mod_silo = UnitSimProfile::derive_from_proto_in_registry(&mod_reg.units[1], &mod_reg);
    assert_eq!(mod_silo.role, UnitRole::Turret);
    assert_eq!(mod_silo.nuke_spec, None);

    let mod_builder = UnitSimProfile::derive_from_proto_in_registry(&mod_reg.units[2], &mod_reg);
    assert_eq!(mod_builder.role, UnitRole::Combat);
    assert_eq!(mod_builder.build_power, 0);
    assert_eq!(mod_builder.steering_model, SteeringModel::Standard);

    let mod_stealth = UnitSimProfile::derive_from_proto_in_registry(&mod_reg.units[3], &mod_reg);
    assert!(!mod_stealth.is_stealth);

    let mod_sub = UnitSimProfile::derive_from_proto_in_registry(&mod_reg.units[4], &mod_reg);
    assert!(!mod_sub.can_submerge);

    let mod_drop = UnitSimProfile::derive_from_proto_in_registry(&mod_reg.units[5], &mod_reg);
    assert_eq!(mod_drop.role, UnitRole::Combat);
    assert_eq!(mod_drop.transport_capacity, 0);
    assert!(!mod_drop.starts_landed_over_land);
    assert!(!mod_drop.requires_liftoff_before_move);
    assert_eq!(mod_drop.speed_scale_pct, 100);

    // 3. Production `mods/core` preserves default warmup_calldown_pct == 400 and explicit authored
    //    overrides (20, 5, 30).
    let core = core_registry();
    let core_profile = |slug: &str| {
        let u = core.unit_by_code_name(slug).expect(slug);
        UnitSimProfile::derive_from_proto_in_registry(u, core)
    };
    for slug in [
        "mammoth_tank",
        "heavy_artillery",
        "laser_tank",
        "aa_missile_tank",
    ] {
        assert_eq!(core_profile(slug).turrets[0].warmup_calldown_pct, 400);
    }
    assert_eq!(
        core_profile("amphibious_jet").turrets[0].warmup_calldown_pct,
        20
    );
    assert_eq!(
        core_profile("flame_turret").turrets[0].warmup_calldown_pct,
        5
    );
    assert_eq!(
        core_profile("tesla_mech").turrets[1].warmup_calldown_pct,
        30
    );
}

#[test]
fn classic_map_current_recording() {
    let tmp = TempDirGuard(
        std::env::temp_dir().join(format!("rw_wave2_classic_tmx_{}", std::process::id())),
    );
    let _ = fs::remove_dir_all(&tmp.0);
    fs::create_dir_all(&tmp.0).unwrap();

    // External TSX defining classic terrain flags and camelCase unit aliases.
    let tsx = r#"<?xml version="1.0" encoding="UTF-8"?>
<tileset name="classic_ext" tilewidth="20" tileheight="20" tilecount="8" columns="8">
  <image source="longgrass.png" width="160" height="20"/>
  <tile id="1"><properties><property name="water" value=""/></properties></tile>
  <tile id="2"><properties><property name="cliff-soft" value=""/></properties></tile>
  <tile id="3"><properties><property name="res_pool" value=""/></properties></tile>
  <tile id="4"><properties><property name="unit" value="commandCenter"/><property name="team" value="0"/></properties></tile>
  <tile id="5"><properties><property name="unit" value="landFactory"/><property name="team" value="0"/></properties></tile>
  <tile id="6"><properties><property name="unit" value="tree"/><property name="type" value="1.3"/></properties></tile>
  <tile id="7"><properties><property name="unit" value="commandCenter"/><property name="team" value="1"/></properties></tile>
</tileset>"#;
    fs::write(tmp.0.join("classic_ext.tsx"), tsx).unwrap();

    // Classic TMX with ONLY classic Ground / Items / Units / UnitObjects layers (optional HD
    // layers absent), an editor `set` layer (must be skipped), and an external bounded `.tsx`.
    let tmx = r#"<?xml version="1.0" encoding="UTF-8"?>
<map version="1.0" orientation="orthogonal" width="8" height="8" tilewidth="20" tileheight="20">
  <tileset firstgid="1" source="classic_ext.tsx"/>
  <layer name="Ground" width="8" height="8"><data encoding="csv">
1,2,3,1,1,1,1,1,
1,1,1,1,1,1,1,1,
1,1,1,1,1,1,1,1,
1,1,1,1,1,1,1,1,
1,1,1,1,1,1,1,1,
1,1,1,1,1,1,1,1,
1,1,1,1,1,1,1,1,
1,1,1,1,1,1,1,1
  </data></layer>
  <layer name="Items" width="8" height="8"><data encoding="csv">
0,0,0,4,0,0,0,0,
0,0,0,0,0,0,0,0,
0,0,0,0,0,0,0,0,
0,0,0,0,0,0,0,0,
0,0,0,0,0,0,0,0,
0,0,0,0,0,0,0,0,
0,0,0,0,0,0,0,0,
0,0,0,0,0,0,0,0
  </data></layer>
  <layer name="Units" width="8" height="8"><data encoding="csv">
0,0,0,0,0,0,0,0,
0,5,0,0,0,0,0,0,
0,0,6,0,0,7,0,0,
0,0,0,0,0,0,0,0,
0,0,0,0,0,0,0,0,
0,0,0,0,0,0,8,0,
0,0,0,0,0,0,0,0,
0,0,0,0,0,0,0,0
  </data></layer>
  <layer name="set" width="8" height="8"><data encoding="csv">
4,4,4,4,4,4,4,4,
4,4,4,4,4,4,4,4,
4,4,4,4,4,4,4,4,
4,4,4,4,4,4,4,4,
4,4,4,4,4,4,4,4,
4,4,4,4,4,4,4,4,
4,4,4,4,4,4,4,4,
4,4,4,4,4,4,4,4
  </data></layer>
  <objectgroup name="UnitObjects">
    <object id="11" name="obj_tank" x="60" y="100" width="20" height="20" rotation="90">
      <properties>
        <property name="unit" value="heavyTank"/>
        <property name="team" value="1"/>
      </properties>
    </object>
  </objectgroup>
</map>"#;
    let tmx_path = tmp.0.join("classic_recording.tmx");
    fs::write(&tmx_path, tmx).unwrap();

    // Verify bounded external TSX enforcement (> 4 MiB rejected).
    let oversized_path = tmp.0.join("oversized.tsx");
    fs::write(&oversized_path, vec![b' '; 4 * 1024 * 1024 + 1]).unwrap();
    let oversized_tmx_path = tmp.0.join("oversized.tmx");
    fs::write(
        &oversized_tmx_path,
        tmx.replace("classic_ext.tsx", "oversized.tsx"),
    )
    .unwrap();
    assert!(matches!(
        load_tmx_map(&oversized_tmx_path),
        Err(TmxError::Io { ref message, .. }) if message.contains("exceeds")
    ));

    // Load classic TMX and verify derived terrain, ignored editor layer, and unit aliases.
    let loaded = load_tmx_map(&tmx_path).unwrap();
    assert_eq!(
        loaded.map.tile_at(TilePos::new(1, 0)),
        Some(TerrainKind::ShallowWater)
    );
    assert_eq!(
        loaded.map.tile_at(TilePos::new(2, 0)),
        Some(TerrainKind::MegastructureCliff)
    );
    assert_eq!(loaded.map.elevation_at(TilePos::new(2, 0)), Some(2));
    assert_eq!(loaded.map.resource_nodes, vec![TilePos::new(3, 0)]);
    assert_eq!(loaded.map.trees.len(), 1);
    assert_eq!(loaded.map.trees[0].tree_type, 1);
    assert_eq!(loaded.map.trees[0].sub_type, Some(3));

    let slugs: Vec<&str> = loaded
        .map
        .authored_starting_units
        .iter()
        .map(|u| u.unit_type.as_str())
        .collect();
    assert_eq!(
        slugs,
        vec![
            "command_center",
            "land_factory_t1",
            "command_center",
            "heavy_tank"
        ]
    );

    // Verify placement and live simulation on the loaded classic map, then save/reload and
    // verify under the sole current `MapData::content_hash()`.
    let expected_hash = loaded.map.content_hash();
    let saved_map_bytes = postcard::to_stdvec(&loaded.map).unwrap();
    let reloaded_map: MapData = postcard::from_bytes(&saved_map_bytes).unwrap();
    assert_eq!(reloaded_map.content_hash(), expected_hash);

    let cfg = MatchConfig::default_skirmish(7_004, "classic_recording");
    let mut w_orig = SimWorld::with_world(
        loaded.map.clone(),
        Arc::clone(core_registry()),
        7_004,
        2,
        cfg.clone(),
    );
    let mut w_reloaded =
        SimWorld::with_world(reloaded_map, Arc::clone(core_registry()), 7_004, 2, cfg);
    w_orig.spawn_match_starting_units().unwrap();
    w_reloaded.spawn_match_starting_units().unwrap();
    assert!(
        w_orig
            .units()
            .dense_slice()
            .iter()
            .any(|u| u.team == TeamId(1)
                && w_orig.registry().unit(u.unit_type).unwrap().code_name == "core:heavy_tank")
    );
    w_orig.step_ticks(30);
    w_reloaded.step_ticks(30);
    assert_eq!(w_orig.checksums(), w_reloaded.checksums());

    // Mutate authored map data and require `content_hash()` mismatch for every category.
    let mut mut_tile = loaded.map.clone();
    assert!(mut_tile.set_tile(TilePos::new(4, 4), TerrainKind::DeepWater));
    assert_ne!(mut_tile.content_hash(), expected_hash);

    let mut mut_elev = loaded.map.clone();
    mut_elev.elevation[0] = 4;
    assert_ne!(mut_elev.content_hash(), expected_hash);

    let mut mut_meta = loaded.map.clone();
    mut_meta.authored_unit_meta[3].rotation_deg = Some(180);
    assert_ne!(mut_meta.content_hash(), expected_hash);

    let mut mut_unit = loaded.map.clone();
    mut_unit.authored_starting_units[3].unit_type = String::from("tank");
    assert_ne!(mut_unit.content_hash(), expected_hash);

    let mut mut_tree_order = loaded.map.clone();
    if let Some(order) = mut_tree_order.tree_source_order.first_mut() {
        *order = order.wrapping_add(1);
    }
    assert_ne!(mut_tree_order.content_hash(), expected_hash);

    // Confirm non-land domain check on derived terrain remains intact.
    let water_tile = loaded.map.tile_at(TilePos::new(1, 0)).unwrap();
    assert!(!rw_sim::pathing::is_passable(water_tile, MoveDomain::Land));
    assert!(rw_sim::pathing::is_passable(water_tile, MoveDomain::Naval));
}
