//! End-to-end integration tests for `rw-ai` (native skirmish AI,
//! fog-fair perception & `IntelMemory`, 0 ms deterministic `SmartPathAdvisor` flank routing,
//! stale-order coalescing, `force_direct` override, dynamic modded `BakedRegistry` selection,
//! Fog-of-War ambush re-check, and optional `MicroAssist` self-preservation).

use std::path::Path;
use std::sync::Arc;

use rw_ai::{
    AiCommander, AiDifficulty, MAX_MICRO_ASSIST_BATCH_CANDIDATES, MicroAssist, MoveOrderRequest,
    RegistryCatalog, SmartPathAdvisor, SquadComposition, SquadTacticalContext, TeamPerception,
    TransitAmbushCheck, fog_tile_bit, squad_supports_over_cliff,
};
use rw_modding::ModLoader;
use rw_sim::pathing::is_passable;
use rw_sim::tmx::load_tmx_map;
use rw_sim::{
    AiDirective, MapData, ModularSlotState, PathingEngine, ProjectileSnapshot, SimCommand,
    SimWorld, TeamFogSnapshot, TeamSnapshot, ThreatSource, UnitSnapshot, WorldRenderSnapshot,
    WreckId, WreckSnapshot, default_cyberpunk_registry, unit_ids, weapon_ids,
};
use rw_types::{
    AI_INCOME_PCT_EASY, AI_INCOME_PCT_HARD, AI_INCOME_PCT_IMPOSSIBLE, AI_INCOME_PCT_MEDIUM,
    AI_INCOME_PCT_VERY_EASY, AI_INCOME_PCT_VERY_HARD, AbilityId, AngleFx, BakedRegistry, BiomeKind,
    CYBERPUNK_HUD, ChassisSilhouette, Fixed, Formation, MatchConfig, MoveDomain, OrderId,
    PlayerCommand, PlayerId, ProjectileId, ProjectileKind, RectFx, Rgba8, RoutePolicy,
    SimChecksums, SquadId, Stance, StrategicIcon, TeamId, TerrainKind, Tick, TilePos, TrailStyle,
    UnitId, UnitProto, UnitTypeId, UnitVisualProto, Vec2Fx,
};

fn build_aa_corridor_pathing() -> PathingEngine {
    let map = MapData::flat_industrial(32, 32);
    let mut pathing = PathingEngine::new(&map);
    // Place a heavy enemy AA battery dead center along the direct corridor (2, 16) -> (28, 16).
    pathing.update_danger_map(
        TeamId(0),
        &[ThreatSource {
            pos: TilePos::new(15, 16),
            radius_tiles: 5,
            ground_dps: 60,
            air_dps: 140,
            naval_dps: 0,
        }],
        &[],
    );
    pathing
}

#[expect(
    clippy::too_many_lines,
    reason = "builds a complete deterministic synthetic WorldRenderSnapshot with dynamic player/team/fog rows"
)]
fn make_minimal_snapshot(
    tick: Tick,
    credits: i32,
    units: Vec<UnitSnapshot>,
) -> WorldRenderSnapshot {
    // P2AH-064: Derive player, team, and fog rows dynamically from all `(owner, team)` pairs
    // present in `units` (preserving default 2-player `[0, 1]` rows as baseline).
    let mut team_ids: std::collections::BTreeSet<TeamId> =
        [TeamId(0), TeamId(1)].into_iter().collect();
    let mut player_teams: std::collections::BTreeMap<PlayerId, TeamId> =
        [(PlayerId(0), TeamId(0)), (PlayerId(1), TeamId(1))]
            .into_iter()
            .collect();
    for u in &units {
        team_ids.insert(u.team);
        player_teams.entry(u.owner).or_insert(u.team);
    }
    let teams: Vec<TeamSnapshot> = team_ids
        .iter()
        .map(|&t| {
            let unit_count = u32::try_from(
                units
                    .iter()
                    .filter(|u| u.team == t && !u.is_structure)
                    .count(),
            )
            .unwrap_or(0);
            let structure_count = u32::try_from(
                units
                    .iter()
                    .filter(|u| u.team == t && u.is_structure)
                    .count(),
            )
            .unwrap_or(0);
            TeamSnapshot {
                team: t,
                credits: if t == TeamId(0) { credits } else { 2_000 },
                income_per_sec: 18,
                unit_count: unit_count.max(if t == TeamId(0) { 4 } else { 3 }),
                structure_count: structure_count.max(if t == TeamId(0) { 2 } else { 1 }),
                directive: AiDirective::default(),
            }
        })
        .collect();
    let players: Vec<rw_sim::PlayerSnapshot> = player_teams
        .iter()
        .map(|(&p, &t)| {
            let owned_units = u32::try_from(
                units
                    .iter()
                    .filter(|u| u.owner == p && !u.is_structure)
                    .count(),
            )
            .unwrap_or(0);
            let owned_structs = u32::try_from(
                units
                    .iter()
                    .filter(|u| u.owner == p && u.is_structure)
                    .count(),
            )
            .unwrap_or(0);
            rw_sim::PlayerSnapshot {
                player: p,
                team: t,
                credits: if p == PlayerId(0) { credits } else { 2_000 },
                income_per_sec: 18,
                unit_count: owned_units.max(4),
                structure_count: owned_structs.max(2),
                unit_and_queue_count: owned_units.max(4),
            }
        })
        .collect();
    let fog: Vec<TeamFogSnapshot> = team_ids
        .iter()
        .map(|&t| TeamFogSnapshot {
            team: t,
            reveal_all: true,
            explicit_reveal_all: false,
            fog_mode: rw_types::FogMode::None,
            explored: Vec::new(),
            visible: Vec::new(),
            radar: Vec::new(),
            stealth_detect: Vec::new(),
            remembered_structures: Vec::new(),
        })
        .collect();

    WorldRenderSnapshot {
        tick,
        sim_clock_ms: 0,
        last_victory_check_ms: -1_000,
        map_width: 64,
        map_height: 64,
        tile_size: Fixed::ONE,
        biome: BiomeKind::NeonRidge,
        elevation_tactics: false,
        elevation: Vec::new(),
        road_mask: Vec::new(),
        visual_material: Vec::new(),
        props: Vec::new(),
        trees: Vec::new(),
        units,
        projectiles: Vec::new(),
        wrecks: Vec::new(),
        active_effects: Vec::new(),
        teams,
        players,
        fog,
        unit_cap_per_team: 10_000,
        max_tech_level: 4,
        active_spawns: Vec::new(),
        checksums: SimChecksums::compute(tick, [0; 32], [0; 32], [0; 32], [0; 32], [0; 32]),
    }
}

#[expect(clippy::too_many_arguments, reason = "compact test fixture builder")]
fn make_unit_snapshot(
    id: UnitId,
    unit_type: UnitTypeId,
    team: TeamId,
    pos: Vec2Fx,
    hp: i32,
    max_hp: i32,
    is_structure: bool,
    move_domain: MoveDomain,
) -> UnitSnapshot {
    UnitSnapshot {
        creation_seq: 1,
        laser_active_ticks: 0,
        id,
        unit_type,
        team,
        owner: PlayerId(team.0),
        pos,
        prev_pos: pos,
        vel: Vec2Fx::ZERO,
        heading: AngleFx::ZERO,
        altitude: if move_domain == MoveDomain::Air {
            Fixed::from_int(3)
        } else {
            Fixed::ZERO
        },
        hp,
        max_hp,
        shield: 0,
        max_shield: 0,
        build_progress_pct: 100,
        is_structure,
        is_stealth: false,
        is_submerged: false,
        is_deployed: false,
        afterburner_active: false,
        is_moving: false,
        move_domain,
        stance: Stance::Aggressive,
        active_order_id: None,
        has_active_order: false,
        turrets: Vec::new(),
        turret_recoil_pct: [0; 6],
        walk_phase_deg: 0,
        rotor_angle_deg: 0,
        shield_hit_flash_pct: 0,
        shield_hit_angle: AngleFx::ZERO,
        work_beam_target: None,
        work_beam_kind: 0,
        nuke_charge_pct: 0,
        extractor_pulse_deg: 0,
        stored_nukes: 0,
        stored_anti_nukes: 0,
        passenger_count: 0,
        bank_angle_q8: 0,
        altitude_q8: if move_domain == MoveDomain::Air {
            192
        } else {
            0
        },
        queued_waypoints: Vec::new(),
        kills: 0,
        armour: 0,
        energy: Fixed::ZERO,
        energy_max: Fixed::ZERO,
        modular_slots: [ModularSlotState::empty(); 6],
    }
}

#[test]
fn optimistic_zero_ms_dispatch_and_anti_suicide_aa_killzone_handback() {
    let advisor = SmartPathAdvisor::new(true);
    let mut pathing = build_aa_corridor_pathing();

    // 1. Safe-corridor fast-path skip: moving inside safe corner (2, 2) -> (6, 2) skips refinement!
    let safe_dispatch = advisor.submit_move_order(
        MoveOrderRequest {
            tick: Tick(10),
            team: TeamId(0),
            player: PlayerId(0),
            squad_id: SquadId(1),
            order_id: OrderId(1),
            units: vec![UnitId::new(1, 0)],
            origin: Vec2Fx::from_ints(2, 2),
            destination: Vec2Fx::from_ints(6, 2),
            tile_size: Fixed::ONE,
            composition: SquadComposition {
                domain: MoveDomain::Air,
                unit_count: 4,
                avg_health_pct: 100,
                total_cost_value: 2_600,
                is_fragile: true,
                has_anti_air: false,
            },
            double_click: false,
            force_direct: false,
            queued: false,
        },
        &mut pathing,
    );
    assert!(!safe_dispatch.refinement_dispatched);
    assert_eq!(safe_dispatch.initial_threat, 0);
    assert_eq!(
        safe_dispatch.skipped_reason,
        Some("safe_corridor_fast_path")
    );

    // 2. Air squad ordered right across an AA killzone (2, 16) -> (28, 16):
    //    must dispatch optimistically in < 15 ms and hand back SafeFlank RefineRoute synchronously!
    let dispatch = advisor.submit_move_order(
        MoveOrderRequest {
            tick: Tick(20),
            team: TeamId(0),
            player: PlayerId(0),
            squad_id: SquadId(2),
            order_id: OrderId(42),
            units: vec![UnitId::new(10, 0), UnitId::new(11, 0)],
            origin: Vec2Fx::from_ints(2, 16),
            destination: Vec2Fx::from_ints(28, 16),
            tile_size: Fixed::ONE,
            composition: SquadComposition {
                domain: MoveDomain::Air,
                unit_count: 2,
                avg_health_pct: 90,
                total_cost_value: 1_300,
                is_fragile: true,
                has_anti_air: false,
            },
            double_click: false,
            force_direct: false,
            queued: false,
        },
        &mut pathing,
    );
    assert!(dispatch.refinement_dispatched);
    assert!(dispatch.initial_threat > 0);
    assert!(matches!(
        dispatch.move_cmd,
        SimCommand::MoveSquad {
            order_id: OrderId(42),
            policy: RoutePolicy::SafeFlank,
            ..
        }
    ));

    let refinements = advisor.poll_refinements();
    assert_eq!(refinements.len(), 1);
    let r = &refinements[0];
    assert_eq!(r.order_id, OrderId(42));
    assert_eq!(r.route_policy, RoutePolicy::SafeFlank);
    assert_eq!(r.formation, Formation::Default);
    assert!(r.avoid_killzones);
    assert!(r.confidence >= 0.65);
    assert_eq!(r.latency_ms, 0);
    assert!(r.ghost_reason.starts_with("FLANK:"));
    assert!(r.ghost_reason.contains("AA killzone"));
    assert!(r.ghost_waypoints.len() >= 2);
    assert!(matches!(
        r.cmd,
        SimCommand::RefineRoute {
            order_id: OrderId(42),
            policy: RoutePolicy::SafeFlank,
            ..
        }
    ));
}

#[test]
fn stale_order_id_coalescing_drops_outdated_spam_clicks() {
    let advisor = SmartPathAdvisor::new(true);
    let mut pathing = build_aa_corridor_pathing();

    // Spam 6 rapid right-clicks for the SAME SquadId(7) with OrderId(1..=6).
    for click_idx in 1_u64..=6 {
        let _ = advisor.submit_move_order(
            MoveOrderRequest {
                tick: Tick(100 + click_idx),
                team: TeamId(0),
                player: PlayerId(0),
                squad_id: SquadId(7),
                order_id: OrderId(click_idx),
                units: vec![UnitId::new(30, 0)],
                origin: Vec2Fx::from_ints(2, 16),
                destination: Vec2Fx::from_ints(28, 16),
                tile_size: Fixed::ONE,
                composition: SquadComposition {
                    domain: MoveDomain::Air,
                    unit_count: 3,
                    avg_health_pct: 100,
                    total_cost_value: 1_950,
                    is_fragile: true,
                    has_anti_air: false,
                },
                double_click: false,
                force_direct: false,
                queued: false,
            },
            &mut pathing,
        );
    }

    let refinements = advisor.poll_refinements();
    let stats = advisor.stats();

    // Every outdated click must be coalesced or dropped as stale — ONLY the latest OrderId(6) may survive!
    assert_eq!(
        refinements.len(),
        1,
        "expected only latest click refinement"
    );
    assert_eq!(refinements[0].order_id, OrderId(6));
    assert!(
        stats.coalesced_drops + stats.stale_order_drops >= 5,
        "expected >= 5 dropped spam clicks, got coalesced={} stale={}",
        stats.coalesced_drops,
        stats.stale_order_drops
    );
}

#[test]
fn force_direct_hard_override_bypasses_smart_pathing_completely() {
    let advisor = SmartPathAdvisor::new(true);
    let mut pathing = build_aa_corridor_pathing();

    let dispatch = advisor.submit_move_order(
        MoveOrderRequest {
            tick: Tick(50),
            team: TeamId(0),
            player: PlayerId(0),
            squad_id: SquadId(9),
            order_id: OrderId(500),
            units: vec![UnitId::new(40, 0)],
            origin: Vec2Fx::from_ints(2, 16),
            destination: Vec2Fx::from_ints(28, 16),
            tile_size: Fixed::ONE,
            composition: SquadComposition {
                domain: MoveDomain::Air,
                unit_count: 5,
                avg_health_pct: 100,
                total_cost_value: 3_250,
                is_fragile: true,
                has_anti_air: false,
            },
            double_click: true,
            force_direct: true,
            queued: false,
        },
        &mut pathing,
    );

    assert!(!dispatch.refinement_dispatched);
    assert_eq!(dispatch.skipped_reason, Some("force_direct"));
    assert!(matches!(
        dispatch.move_cmd,
        SimCommand::MoveSquad {
            order_id: OrderId(500),
            policy: RoutePolicy::ForcedDirect,
            ..
        }
    ));

    // Transit ambush re-check must also honor force_direct!
    let ambush_triggered = advisor.check_transit_ambush(
        TransitAmbushCheck {
            tick: Tick(80),
            team: TeamId(0),
            player: PlayerId(0),
            squad_id: SquadId(9),
            order_id: OrderId(500),
            units: vec![UnitId::new(40, 0)],
            current_pos: Vec2Fx::from_ints(8, 16),
            destination: Vec2Fx::from_ints(28, 16),
            tile_size: Fixed::ONE,
            composition: SquadComposition {
                domain: MoveDomain::Air,
                ..SquadComposition::default()
            },
            threat_delta: 85,
        },
        &mut pathing,
    );
    assert!(!ambush_triggered);
    assert_eq!(advisor.poll_refinements().len(), 0);
    assert_eq!(advisor.stats().force_direct_bypasses, 1);
}

#[test]
fn fog_of_war_transit_ambush_recheck_reroutes_and_rate_limits() {
    let advisor = SmartPathAdvisor::new(true);
    let mut pathing = build_aa_corridor_pathing();

    // First ambush re-check when newly revealed AA spikes threat_delta = 75 -> dispatches!
    let dispatched_1 = advisor.check_transit_ambush(
        TransitAmbushCheck {
            tick: Tick(200),
            team: TeamId(0),
            player: PlayerId(0),
            squad_id: SquadId(12),
            order_id: OrderId(777),
            units: vec![UnitId::new(50, 0)],
            current_pos: Vec2Fx::from_ints(6, 16),
            destination: Vec2Fx::from_ints(28, 16),
            tile_size: Fixed::ONE,
            composition: SquadComposition {
                domain: MoveDomain::Air,
                unit_count: 2,
                avg_health_pct: 80,
                total_cost_value: 1_300,
                is_fragile: true,
                has_anti_air: false,
            },
            threat_delta: 75,
        },
        &mut pathing,
    );
    assert!(dispatched_1);

    // Immediate second check 30 ticks (0.5 s) later is rate-limited by 2 s cooldown!
    let dispatched_too_soon = advisor.check_transit_ambush(
        TransitAmbushCheck {
            tick: Tick(230),
            team: TeamId(0),
            player: PlayerId(0),
            squad_id: SquadId(12),
            order_id: OrderId(777),
            units: vec![UnitId::new(50, 0)],
            current_pos: Vec2Fx::from_ints(8, 16),
            destination: Vec2Fx::from_ints(28, 16),
            tile_size: Fixed::ONE,
            composition: SquadComposition {
                domain: MoveDomain::Air,
                ..SquadComposition::default()
            },
            threat_delta: 90,
        },
        &mut pathing,
    );
    assert!(!dispatched_too_soon);

    let refinements = advisor.poll_refinements();
    assert_eq!(refinements.len(), 1);
    assert!(refinements[0].is_ambush_reroute);
    assert_eq!(refinements[0].route_policy, RoutePolicy::SafeFlank);
    assert!(refinements[0].ghost_reason.starts_with("AMBUSH EVADE:"));
}

#[test]
fn dynamic_modded_unit_selection_from_baked_registry_without_hardcoded_ids() {
    // Start from base registry and inject a brand-new community modded unit (UnitTypeId(999))
    // with high anti-air + ground efficiency so the AI discovers and selects it dynamically!
    let base = default_cyberpunk_registry();
    let mut units = base.units;
    let modded_id = UnitTypeId(999);
    units.push(UnitProto {
        id: modded_id,
        code_name: String::from("cyber_plasma_spider_mod"),
        display_name: String::from("Cyber Plasma Spider"),
        move_domain: MoveDomain::Amphibious,
        max_hp: 950,
        max_shield: 300,
        cost_credits: 450,
        build_time_ticks: 240,
        move_speed: Fixed::from_int(5),
        turn_rate_per_tick: 1_024,
        radius: Fixed::from_ratio(3, 4),
        sight_range: Fixed::from_int(18),
        weapons: vec![weapon_ids::SAM_MISSILE, weapon_ids::RAILGUN],
        abilities: vec![AbilityId(1)],
        visual: UnitVisualProto {
            silhouette: ChassisSilhouette::TrackedHull,
            primary_gunmetal: Rgba8::from_rgb(0x1E, 0x24, 0x30),
            secondary_plate: Rgba8::from_rgb(0x2F, 0x38, 0x4A),
            neon_accent: CYBERPUNK_HUD.accent_magenta,
            emissive_intensity: Fixed::TWO,
            trail_style: TrailStyle::SlagSpark,
            strategic_icon: StrategicIcon::Tank,
            scale: Fixed::ONE,
            sprite: None,
        },
        traits: rw_types::UnitTraitsProto::default(),
    });
    if let Some(fac) = units.iter_mut().find(|u| u.id == unit_ids::LAND_FACTORY) {
        fac.traits.can_produce.push(UnitTypeId(999));
    }
    let modded_registry =
        BakedRegistry::bake(base.mods, units, base.weapons, base.abilities).unwrap();

    // Snapshot with a friendly factory + builder + scouted enemy air gunships.
    let snapshot = make_minimal_snapshot(
        Tick(120),
        1_800,
        vec![
            make_unit_snapshot(
                UnitId::new(1, 0),
                unit_ids::LAND_FACTORY,
                TeamId(0),
                Vec2Fx::from_ints(10, 10),
                1_500,
                1_500,
                true,
                MoveDomain::Land,
            ),
            make_unit_snapshot(
                UnitId::new(2, 0),
                unit_ids::COMBAT_ENGINEER,
                TeamId(0),
                Vec2Fx::from_ints(12, 10),
                300,
                300,
                false,
                MoveDomain::Land,
            ),
            make_unit_snapshot(
                UnitId::new(3, 0),
                unit_ids::GUNSHIP,
                TeamId(1),
                Vec2Fx::from_ints(30, 30),
                260,
                260,
                false,
                MoveDomain::Air,
            ),
        ],
    );

    let mut commander = AiCommander::new(TeamId(0), PlayerId(0));
    let cmds = commander.run_economy_loop(&snapshot, &modded_registry, &[TilePos::new(14, 14)]);

    let queued_modded = cmds.iter().any(|cmd| {
        matches!(
            cmd,
            SimCommand::Player {
                command: PlayerCommand::QueueProduction { unit_type, .. },
                ..
            } if *unit_type == modded_id
        )
    });
    assert!(
        queued_modded,
        "expected Loop 1 to dynamically select modded UnitTypeId(999), got commands: {cmds:?}"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end integration test exercises Loops 2, 3, and 5 together"
)]
fn loops_2_3_and_5_work_end_to_end() {
    let registry = default_cyberpunk_registry();

    let mut silo = make_unit_snapshot(
        UnitId::new(9, 0),
        unit_ids::NUKE_SILO,
        TeamId(0),
        Vec2Fx::from_ints(8, 8),
        2_000,
        2_000,
        true,
        MoveDomain::Land,
    );
    silo.stored_nukes = 1;

    let snapshot = make_minimal_snapshot(
        Tick(240),
        3_000,
        vec![
            silo,
            make_unit_snapshot(
                UnitId::new(10, 0),
                unit_ids::TANK,
                TeamId(0),
                Vec2Fx::from_ints(20, 20),
                420,
                420,
                false,
                MoveDomain::Land,
            ),
            make_unit_snapshot(
                UnitId::new(11, 0),
                unit_ids::GUNSHIP,
                TeamId(1),
                Vec2Fx::from_ints(25, 22),
                260,
                260,
                false,
                MoveDomain::Air,
            ),
            make_unit_snapshot(
                UnitId::new(12, 0),
                unit_ids::GUNSHIP,
                TeamId(1),
                Vec2Fx::from_ints(26, 22),
                260,
                260,
                false,
                MoveDomain::Air,
            ),
            make_unit_snapshot(
                UnitId::new(13, 0),
                unit_ids::GUNSHIP,
                TeamId(1),
                Vec2Fx::from_ints(27, 22),
                260,
                260,
                false,
                MoveDomain::Air,
            ),
        ],
    );

    let mut commander =
        AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
    let strat_cmds = commander.run_grand_strategy_loop(&snapshot, &registry);
    assert!(matches!(
        strat_cmds.first(),
        Some(SimCommand::AiDirectiveUpdate { .. })
    ));

    let tactics_cmds = commander.run_tactics_loop(&snapshot, &registry);
    assert!(
        tactics_cmds.iter().any(|c| matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::LaunchNuke { .. },
                ..
            }
        )),
        "expected Loop 2 to emit LaunchNuke when silo is stocked and enemy cluster is present: {tactics_cmds:?}"
    );

    // Loop 5: disabled by default, pulls fragile off-screen builder under fire when enabled.
    let mut assist = MicroAssist::new(TeamId(0), false);
    assert!(!assist.is_enabled());

    let snap_t1 = make_minimal_snapshot(
        Tick(300),
        1_000,
        vec![
            make_unit_snapshot(
                UnitId::new(1, 0),
                unit_ids::COMMAND_CENTER,
                TeamId(0),
                Vec2Fx::from_ints(4, 4),
                4_000,
                4_000,
                true,
                MoveDomain::Land,
            ),
            make_unit_snapshot(
                UnitId::new(2, 0),
                unit_ids::BUILDER,
                TeamId(0),
                Vec2Fx::from_ints(40, 40),
                200,
                200,
                false,
                MoveDomain::Land,
            ),
        ],
    );
    let viewport =
        RectFx::from_center_half_extents(Vec2Fx::from_ints(5, 5), Vec2Fx::from_ints(6, 6));
    assert_eq!(
        assist.evaluate(&snap_t1, &registry, Some(viewport)).len(),
        0
    );

    assist.set_enabled(true);
    // Builder takes unexpected fire off-screen at Tick(340).
    let snap_t2 = make_minimal_snapshot(
        Tick(340),
        1_000,
        vec![
            make_unit_snapshot(
                UnitId::new(1, 0),
                unit_ids::COMMAND_CENTER,
                TeamId(0),
                Vec2Fx::from_ints(4, 4),
                4_000,
                4_000,
                true,
                MoveDomain::Land,
            ),
            make_unit_snapshot(
                UnitId::new(2, 0),
                unit_ids::BUILDER,
                TeamId(0),
                Vec2Fx::from_ints(40, 40),
                120,
                200,
                false,
                MoveDomain::Land,
            ),
            make_unit_snapshot(
                UnitId::new(99, 0),
                unit_ids::TANK,
                TeamId(1),
                Vec2Fx::from_ints(44, 40),
                420,
                420,
                false,
                MoveDomain::Land,
            ),
        ],
    );
    let pullbacks = assist.evaluate(&snap_t2, &registry, Some(viewport));
    assert_eq!(pullbacks.len(), 1);
    assert!(pullbacks[0].confidence >= 0.70);
    assert_eq!(
        pullbacks[0].reason,
        "pulling fragile unit from unexpected fire"
    );
    assert!(matches!(
        pullbacks[0].cmd,
        SimCommand::MoveSquad {
            policy: RoutePolicy::Retreat,
            ..
        }
    ));
}

#[test]
fn native_commander_runs_economy_production_tactics_and_strategy_cleanly() {
    let registry = default_cyberpunk_registry();
    let snapshot = make_minimal_snapshot(
        Tick(60),
        1_200,
        vec![
            make_unit_snapshot(
                UnitId::new(1, 0),
                unit_ids::LAND_FACTORY,
                TeamId(0),
                Vec2Fx::from_ints(8, 8),
                1_500,
                1_500,
                true,
                MoveDomain::Land,
            ),
            make_unit_snapshot(
                UnitId::new(2, 0),
                unit_ids::BUILDER,
                TeamId(0),
                Vec2Fx::from_ints(10, 8),
                200,
                200,
                false,
                MoveDomain::Land,
            ),
            make_unit_snapshot(
                UnitId::new(3, 0),
                unit_ids::TANK,
                TeamId(0),
                Vec2Fx::from_ints(14, 14),
                420,
                420,
                false,
                MoveDomain::Land,
            ),
            make_unit_snapshot(
                UnitId::new(4, 0),
                unit_ids::TANK,
                TeamId(1),
                Vec2Fx::from_ints(22, 16),
                420,
                420,
                false,
                MoveDomain::Land,
            ),
        ],
    );

    let mut commander = AiCommander::new(TeamId(0), PlayerId(0));
    let cmds = commander.tick(&snapshot, &registry, &[TilePos::new(12, 12)], false);
    assert!(
        cmds.len() >= 3,
        "native commander should keep economy, production, tactics, and strategy alive: {cmds:?}"
    );
}

#[expect(
    clippy::too_many_lines,
    reason = "full 1800-tick live dual_ridge.tmx + mods/core economy/production/combat integration harness"
)]
fn run_dual_ridge_1800_ticks() -> Result<(), String> {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let loaded_map = load_tmx_map(&repo_root.join("maps/dual_ridge.tmx"))
        .map_err(|e| format!("failed to load dual_ridge.tmx: {e:?}"))?;
    let pack = ModLoader::new()
        .load_directory(&repo_root.join("mods"))
        .map_err(|e| format!("failed to load mods/core: {e:?}"))?;
    let registry = Arc::new(pack.registry);

    let cc_id = pack.unit_ids_by_name["core:command_center"];
    let builder_id = pack.unit_ids_by_name["core:builder"];
    let ext_t1_id = pack.unit_ids_by_name["core:extractor_t1"];
    let land_fac_t1_id = pack.unit_ids_by_name["core:land_factory_t1"];

    let mut cfg = MatchConfig::default_skirmish(0xD0A1_1800, "dual_ridge");
    cfg.biome = loaded_map.map.biome;
    cfg.starting_credits = 4_000;

    let mut world = SimWorld::with_world(
        loaded_map.map.clone(),
        Arc::clone(&registry),
        cfg.seed,
        2,
        cfg,
    );

    // Seed canonical starting forces at each team's spawn tile (Command Center + Builder).
    for (team, &spawn_tile) in [TeamId(0), TeamId(1)]
        .into_iter()
        .zip(&loaded_map.map.spawns)
    {
        let cc_pos = spawn_tile.to_world_center(loaded_map.map.tile_size);
        let builder_pos =
            TilePos::new(spawn_tile.x + 2, spawn_tile.y).to_world_center(loaded_map.map.tile_size);
        assert!(world.spawn_unit(team, cc_id, cc_pos).is_some());
        assert!(world.spawn_unit(team, builder_id, builder_pos).is_some());
    }

    let mut cmd_t0 = AiCommander::new(TeamId(0), PlayerId(0));
    let mut cmd_t1 = AiCommander::new(TeamId(1), PlayerId(1));
    let resource_nodes = loaded_map.map.resource_nodes.clone();

    let ext_reinforced_id = pack.unit_ids_by_name["core:extractor_reinforced"];
    let modular_spider_id = pack.unit_ids_by_name["core:modular_spider"];
    let aa_missile_tank_id = pack.unit_ids_by_name["core:aa_missile_tank"];

    let mut attack_orders_issued = [0_u32; 2];
    let mut prod_completed = [0_u32; 2];

    for t in 0_u64..1_800 {
        let mut step_cmds = Vec::new();
        // gcd(45, 90, 240) = 15 -> captures every exact Loop 1/2/3 cadence tick cleanly.
        if t.is_multiple_of(15) {
            let snap = world.snapshot();
            let c0 = cmd_t0.tick_with_map(
                &snap,
                &registry,
                &resource_nodes,
                Some(&loaded_map.map),
                false,
            );
            let c1 = cmd_t1.tick_with_map(
                &snap,
                &registry,
                &resource_nodes,
                Some(&loaded_map.map),
                false,
            );

            for (idx, list) in [c0, c1].into_iter().enumerate() {
                for cmd in &list {
                    match cmd {
                        SimCommand::Player {
                            command: PlayerCommand::BuildStructure { structure_type, .. },
                            ..
                        } => {
                            assert_ne!(
                                *structure_type, ext_reinforced_id,
                                "T1 builder must never emit illegal extractor_reinforced order"
                            );
                        }
                        SimCommand::Player {
                            command: PlayerCommand::QueueProduction { unit_type, .. },
                            ..
                        } => {
                            assert_ne!(
                                *unit_type, modular_spider_id,
                                "T1 factory/CC must never queue illegal modular_spider"
                            );
                            assert_ne!(
                                *unit_type, aa_missile_tank_id,
                                "T1 factory/CC must never queue illegal T2 aa_missile_tank"
                            );
                        }
                        SimCommand::Player {
                            command:
                                PlayerCommand::AttackMove { .. }
                                | PlayerCommand::AttackTarget { .. }
                                | PlayerCommand::MoveSquad { .. },
                            ..
                        }
                        | SimCommand::MoveSquad { .. } => {
                            attack_orders_issued[idx] += 1;
                        }
                        _ => {}
                    }
                }
                step_cmds.extend(list);
            }
        }

        let events = world.step(&step_cmds);
        for ev in &events.spawned {
            if !world.unit_profile(ev.unit_type).is_structure && ev.unit_type != builder_id {
                prod_completed[usize::from(ev.team.0)] += 1;
            }
        }
    }

    for (team_idx, team) in [TeamId(0), TeamId(1)].into_iter().enumerate() {
        let extractors = world
            .units()
            .dense_slice()
            .iter()
            .filter(|u| u.team == team && u.unit_type == ext_t1_id && !u.under_construction)
            .count();
        let factories = world
            .units()
            .dense_slice()
            .iter()
            .filter(|u| u.team == team && u.unit_type == land_fac_t1_id && !u.under_construction)
            .count();
        assert!(
            extractors >= 1,
            "team {team_idx} must construct >= 1 extractor_t1 on dual_ridge.tmx, built {extractors}"
        );
        assert!(
            factories >= 1,
            "team {team_idx} must construct >= 1 land_factory_t1 on dual_ridge.tmx, built {factories}"
        );
        assert!(
            prod_completed[team_idx] >= 1,
            "team {team_idx} must produce >= 1 combat unit, produced {}",
            prod_completed[team_idx]
        );
        assert!(
            attack_orders_issued[team_idx] >= 1,
            "team {team_idx} must issue >= 1 combat attack order, issued {}",
            attack_orders_issued[team_idx]
        );
    }
    Ok(())
}

#[test]
fn live_1800_tick_dual_ridge_core_mod_native_ai() {
    run_dual_ridge_1800_ticks().unwrap();
}

#[test]
fn nuke_ready_launches_when_squads_empty_and_respects_tile_size_scaling() {
    let registry = default_cyberpunk_registry();

    let mut silo = make_unit_snapshot(
        UnitId::new(1, 0),
        unit_ids::NUKE_SILO,
        TeamId(0),
        Vec2Fx::from_ints(16, 16),
        2_000,
        2_000,
        true,
        MoveDomain::Land,
    );
    silo.stored_nukes = 1;

    // Zero friendly mobile squads, 1 ready nuke silo, 3 enemy units, non-unit tile_size = 2.
    let mut snapshot = make_minimal_snapshot(
        Tick(120),
        1_000,
        vec![
            silo,
            make_unit_snapshot(
                UnitId::new(10, 0),
                unit_ids::TANK,
                TeamId(1),
                Vec2Fx::from_ints(80, 80),
                420,
                420,
                false,
                MoveDomain::Land,
            ),
            make_unit_snapshot(
                UnitId::new(11, 0),
                unit_ids::TANK,
                TeamId(1),
                Vec2Fx::from_ints(82, 80),
                420,
                420,
                false,
                MoveDomain::Land,
            ),
            make_unit_snapshot(
                UnitId::new(12, 0),
                unit_ids::TANK,
                TeamId(1),
                Vec2Fx::from_ints(84, 80),
                420,
                420,
                false,
                MoveDomain::Land,
            ),
        ],
    );
    snapshot.tile_size = Fixed::from_int(2);

    let mut cmd = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
    let out = cmd.run_tactics_loop(&snapshot, &registry);
    assert!(
        out.iter().any(|c| matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::LaunchNuke { .. },
                ..
            }
        )),
        "AiCommander must launch ready nuke even when squads.is_empty(): {out:?}"
    );
}

#[test]
fn loop4_smart_pathing_avoids_cliffs_and_flanks_on_safe_side_in_bounds() {
    let advisor = SmartPathAdvisor::new(true);

    // 32x32 land map with a solid cliff wall blocking the ENTIRE north half (y = 0..=12, x = 8..=22)
    // and an enemy turret on the direct corridor at (15, 15). The ONLY safe passable flank is SOUTH (y > 16)!
    let mut map = MapData::flat_industrial(32, 32);
    for y in 0..=12 {
        for x in 8..=22 {
            let _ = map.set_tile(TilePos::new(x, y), TerrainKind::MegastructureCliff);
        }
    }
    let mut pathing = PathingEngine::new(&map);
    pathing.update_danger_map(
        TeamId(0),
        &[ThreatSource {
            pos: TilePos::new(15, 15),
            radius_tiles: 4,
            ground_dps: 120,
            air_dps: 0,
            naval_dps: 0,
        }],
        &[],
    );

    let dispatch = advisor.submit_move_order(
        MoveOrderRequest {
            tick: Tick(10),
            team: TeamId(0),
            player: PlayerId(0),
            squad_id: SquadId(1),
            order_id: OrderId(88),
            units: vec![UnitId::new(1, 0)],
            origin: Vec2Fx::from_ints(2, 16),
            destination: Vec2Fx::from_ints(28, 16),
            tile_size: Fixed::ONE,
            composition: SquadComposition {
                domain: MoveDomain::Land,
                unit_count: 4,
                avg_health_pct: 100,
                total_cost_value: 2_000,
                is_fragile: false,
                has_anti_air: false,
            },
            double_click: false,
            force_direct: false,
            queued: false,
        },
        &mut pathing,
    );
    assert!(dispatch.refinement_dispatched);

    let refinements = advisor.poll_refinements();
    assert_eq!(refinements.len(), 1);
    let r = &refinements[0];
    assert_eq!(r.route_policy, RoutePolicy::SafeFlank);
    assert!(r.ghost_waypoints.len() >= 2);
    for &wp in &r.ghost_waypoints {
        let tile = TilePos::from_world(wp, Fixed::ONE);
        assert!(
            map.in_bounds(tile),
            "waypoint {wp:?} ({tile:?}) must stay strictly within map bounds"
        );
        let terrain = map.tile_at(tile).unwrap();
        assert!(
            is_passable(terrain, MoveDomain::Land),
            "land SafeFlank waypoint {tile:?} landed on impassable terrain {terrain:?}"
        );
    }
    // Intermediate flank apex must curve SOUTH (y > 17), never blindly north into the cliff/turret!
    assert!(
        r.ghost_waypoints[0].y > Fixed::from_int(17),
        "expected south SafeFlank waypoint away from north cliff & turret, got {:?}",
        r.ghost_waypoints
    );
}

#[test]
fn micro_assist_prunes_dead_units_preventing_unbounded_growth() {
    let registry = default_cyberpunk_registry();
    let mut assist = MicroAssist::new(TeamId(0), true);

    // Frame 1: 40 live friendly builders at full HP.
    let mut units_t1: Vec<UnitSnapshot> = (1_u32..=40)
        .map(|i| {
            make_unit_snapshot(
                UnitId::new(i, 1),
                unit_ids::BUILDER,
                TeamId(0),
                Vec2Fx::from_ints(30, 30),
                200,
                200,
                false,
                MoveDomain::Land,
            )
        })
        .collect();
    units_t1.push(make_unit_snapshot(
        UnitId::new(99, 1),
        unit_ids::TANK,
        TeamId(1),
        Vec2Fx::from_ints(34, 30),
        420,
        420,
        false,
        MoveDomain::Land,
    ));
    let snap1 = make_minimal_snapshot(Tick(100), 1_000, units_t1);
    let _ = assist.evaluate(&snap1, &registry, None);
    assert_eq!(assist.tracked_unit_count(), 40);

    // Frame 2: damage first 5 builders so they enter `unit_cooldowns`.
    let mut units_t2 = snap1.units.clone();
    for u in units_t2.iter_mut().take(5) {
        u.hp = 120;
    }
    let snap2 = make_minimal_snapshot(Tick(140), 1_000, units_t2);
    let actions = assist.evaluate(&snap2, &registry, None);
    assert_eq!(actions.len(), 5);
    assert_eq!(assist.active_cooldown_count(), 5);

    // Frame 3: 38 builders died, only 2 survive (neither from the first 5).
    let snap3 = make_minimal_snapshot(
        Tick(200),
        1_000,
        vec![
            make_unit_snapshot(
                UnitId::new(39, 1),
                unit_ids::BUILDER,
                TeamId(0),
                Vec2Fx::from_ints(30, 30),
                200,
                200,
                false,
                MoveDomain::Land,
            ),
            make_unit_snapshot(
                UnitId::new(40, 1),
                unit_ids::BUILDER,
                TeamId(0),
                Vec2Fx::from_ints(30, 30),
                200,
                200,
                false,
                MoveDomain::Land,
            ),
        ],
    );
    let _ = assist.evaluate(&snap3, &registry, None);
    assert_eq!(assist.tracked_unit_count(), 2);
    assert_eq!(assist.active_cooldown_count(), 0);
}

fn set_fog_rect(
    bitset: &mut [u64],
    map_width: u16,
    x_range: std::ops::RangeInclusive<i32>,
    y_range: std::ops::RangeInclusive<i32>,
) {
    let w = usize::from(map_width);
    for y in y_range {
        for x in x_range.clone() {
            if let (Ok(ux), Ok(uy)) = (usize::try_from(x), usize::try_from(y)) {
                let idx = uy * w + ux;
                if let Some(slot) = bitset.get_mut(idx / 64) {
                    *slot |= 1_u64 << (idx % 64);
                }
            }
        }
    }
}

fn make_team_fog(map_width: u16, map_height: u16, team: TeamId) -> TeamFogSnapshot {
    let words = (usize::from(map_width) * usize::from(map_height)).div_ceil(64);
    TeamFogSnapshot {
        team,
        reveal_all: false,
        explicit_reveal_all: false,
        fog_mode: rw_types::FogMode::Los,
        explored: vec![0_u64; words],
        visible: vec![0_u64; words],
        radar: vec![0_u64; words],
        stealth_detect: vec![0_u64; words],
        remembered_structures: Vec::new(),
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "hostile zero-cheat audit verifies hidden fog, stealth, submerged, wreck, projectile, scout reveal, and IntelMemory decay"
)]
fn commander_never_cheats_hidden_fog_stealth_or_submerged_units_and_tracks_fair_intel_memory() {
    let registry = default_cyberpunk_registry();

    // Friendly base at (4..12, 4..12) AND a forward scout tank at (22, 22) (outside Command Center's
    // 12-tile stealth detector aura!). Visible tiles cover base (0..=15, 0..=15) + scout (18..=28, 18..=28).
    let mut fog_t0 = make_team_fog(64, 64, TeamId(0));
    set_fog_rect(&mut fog_t0.explored, 64, 0..=15, 0..=15);
    set_fog_rect(&mut fog_t0.visible, 64, 0..=15, 0..=15);
    set_fog_rect(&mut fog_t0.explored, 64, 18..=28, 18..=28);
    set_fog_rect(&mut fog_t0.visible, 64, 18..=28, 18..=28);
    // Stamp radar-only ring over (24..=27, 23..=25) (inside scout visible tiles) AND over
    // (33..=37, 33..=37) (outside direct sight) WITHOUT `stealth_detect`: in `FogOfWar`, `radar`
    // NEVER reveals cloaked stealth units OR submerged submarines!
    set_fog_rect(&mut fog_t0.radar, 64, 24..=27, 23..=25);
    set_fog_rect(&mut fog_t0.radar, 64, 33..=37, 33..=37);

    // Also place a 1%-built (under-construction) friendly radar near (24, 24): incomplete
    // detectors MUST NOT grant stealth/sub detection (matching `SimWorld::rebuild_fog`)!
    let mut incomplete_radar = make_unit_snapshot(
        UnitId::new(5, 0),
        unit_ids::RADAR_TOWER,
        TeamId(0),
        Vec2Fx::from_ints(24, 24),
        40,
        400,
        true,
        MoveDomain::Land,
    );
    incomplete_radar.build_progress_pct = 1;

    let mut silo = make_unit_snapshot(
        UnitId::new(2, 0),
        unit_ids::NUKE_SILO,
        TeamId(0),
        Vec2Fx::from_ints(6, 6),
        2_000,
        2_000,
        true,
        MoveDomain::Land,
    );
    silo.stored_nukes = 1;

    // Cloaked stealth unit sitting INSIDE the scout tank's visible tiles at (25, 24) WITHOUT
    // `stealth_detect`, AND submerged submarine sitting OUTSIDE direct sight at (35, 35) inside a
    // surface radar-only ring -> BOTH MUST remain 100% hidden (neither visible nor radar blip)!
    let mut stealth_enemy = make_unit_snapshot(
        UnitId::new(40, 0),
        unit_ids::TANK,
        TeamId(1),
        Vec2Fx::from_ints(25, 24),
        420,
        420,
        false,
        MoveDomain::Land,
    );
    stealth_enemy.is_stealth = true;

    let mut sub_enemy = make_unit_snapshot(
        UnitId::new(41, 0),
        unit_ids::TANK,
        TeamId(1),
        Vec2Fx::from_ints(35, 35),
        420,
        420,
        false,
        MoveDomain::Naval,
    );
    sub_enemy.is_submerged = true;

    // Hidden enemy HQ + extractor + 4 air gunships + hidden wreck + hidden splash projectile in fog at (50, 50).
    let hidden_units = vec![
        make_unit_snapshot(
            UnitId::new(1, 0),
            unit_ids::COMMAND_CENTER,
            TeamId(0),
            Vec2Fx::from_ints(5, 5),
            4_000,
            4_000,
            true,
            MoveDomain::Land,
        ),
        silo,
        incomplete_radar,
        make_unit_snapshot(
            UnitId::new(3, 0),
            unit_ids::BUILDER,
            TeamId(0),
            Vec2Fx::from_ints(7, 5),
            200,
            200,
            false,
            MoveDomain::Land,
        ),
        make_unit_snapshot(
            UnitId::new(4, 0),
            unit_ids::TANK,
            TeamId(0),
            Vec2Fx::from_ints(8, 6),
            420,
            420,
            false,
            MoveDomain::Land,
        ),
        stealth_enemy,
        sub_enemy,
        make_unit_snapshot(
            UnitId::new(50, 0),
            unit_ids::COMMAND_CENTER,
            TeamId(1),
            Vec2Fx::from_ints(50, 50),
            4_000,
            4_000,
            true,
            MoveDomain::Land,
        ),
        make_unit_snapshot(
            UnitId::new(51, 0),
            unit_ids::EXTRACTOR_T1,
            TeamId(1),
            Vec2Fx::from_ints(52, 50),
            800,
            800,
            true,
            MoveDomain::Land,
        ),
        make_unit_snapshot(
            UnitId::new(52, 0),
            unit_ids::GUNSHIP,
            TeamId(1),
            Vec2Fx::from_ints(50, 52),
            260,
            260,
            false,
            MoveDomain::Air,
        ),
        make_unit_snapshot(
            UnitId::new(53, 0),
            unit_ids::GUNSHIP,
            TeamId(1),
            Vec2Fx::from_ints(51, 52),
            260,
            260,
            false,
            MoveDomain::Air,
        ),
        make_unit_snapshot(
            UnitId::new(54, 0),
            unit_ids::GUNSHIP,
            TeamId(1),
            Vec2Fx::from_ints(52, 52),
            260,
            260,
            false,
            MoveDomain::Air,
        ),
        make_unit_snapshot(
            UnitId::new(55, 0),
            unit_ids::GUNSHIP,
            TeamId(1),
            Vec2Fx::from_ints(53, 52),
            260,
            260,
            false,
            MoveDomain::Air,
        ),
    ];

    let mut snap_hidden = make_minimal_snapshot(Tick(120), 2_500, hidden_units);
    snap_hidden.fog = vec![fog_t0.clone()];
    snap_hidden.wrecks = vec![WreckSnapshot {
        id: WreckId::new(1, 0),
        pos: Vec2Fx::from_ints(49, 49),
        heading: AngleFx::ZERO,
        remaining_credits: 900,
        max_credits: 900,
        unit_type: unit_ids::TANK,
    }];
    snap_hidden.projectiles = vec![ProjectileSnapshot {
        creation_seq: 1,
        apex_reached: false,
        id: ProjectileId::new(1, 0),
        weapon_id: weapon_ids::RAILGUN,
        team: TeamId(1),
        source: UnitId::new(999, 0),
        source_stealth: false,
        source_submerged: false,
        source_pos: Vec2Fx::from_ints(47, 48),
        kind: ProjectileKind::Ballistic,
        pos: Vec2Fx::from_ints(48, 48),
        prev_pos: Vec2Fx::from_ints(47, 48),
        vel: Vec2Fx::ZERO,
        target_pos: Vec2Fx::from_ints(8, 6),
        splash_radius: Fixed::from_int(3),
    }];

    // Verify TeamPerception sees zero hidden enemies, zero hidden wrecks, and zero hidden projectiles!
    let hidden_perc = TeamPerception::from_snapshot(&snap_hidden, TeamId(0), &registry, None);
    assert_eq!(
        hidden_perc.visible_enemies.len(),
        0,
        "TeamPerception leaked hidden/stealth/sub enemies: {:?}",
        hidden_perc.visible_enemies
    );
    assert_eq!(
        hidden_perc.visible_wrecks.len(),
        0,
        "TeamPerception leaked fogged wreck"
    );
    assert_eq!(
        hidden_perc.visible_enemy_projectiles.len(),
        0,
        "TeamPerception leaked fogged projectile"
    );

    // Test Medium, Hard, and Impossible against hidden fog + stealth + sub -> ZERO leaks!
    for diff in [
        AiDifficulty::Medium,
        AiDifficulty::Hard,
        AiDifficulty::Impossible,
    ] {
        let mut commander = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(diff);
        let emitted = commander.tick(
            &snap_hidden,
            &registry,
            &[TilePos::new(12, 12), TilePos::new(52, 50)],
            false,
        );

        // ZERO un-scouted nuke launches or direct attack-target locks on hidden enemies!
        assert!(
            !emitted.iter().any(|c| matches!(
                c,
                SimCommand::Player {
                    command: PlayerCommand::LaunchNuke { .. } | PlayerCommand::AttackTarget { .. },
                    ..
                }
            )),
            "[{diff:?}] must NEVER nuke or lock onto hidden fog/stealth/sub enemies: {emitted:?}"
        );
        // Strategic directive must NEVER leak the hidden enemy HQ coordinate (50, 50)!
        assert_ne!(
            commander.directive().attack_sector,
            Some(TilePos::new(50, 50)),
            "[{diff:?}] leaked hidden enemy HQ coordinates into AiDirective::attack_sector!"
        );
    }

    // Now simulate a friendly scout revealing (46..=56, 46..=56) AND direct sight over the
    // submerged sub at (33..=37, 33..=37) AND true-sight `stealth_detect` covering (24..=27, 23..=25)!
    let mut hard_cmdr =
        AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
    let mut snap_revealed = snap_hidden.clone();
    snap_revealed.tick = Tick(400);
    set_fog_rect(&mut snap_revealed.fog[0].explored, 64, 46..=56, 46..=56);
    set_fog_rect(&mut snap_revealed.fog[0].visible, 64, 46..=56, 46..=56);
    set_fog_rect(&mut snap_revealed.fog[0].explored, 64, 33..=37, 33..=37);
    set_fog_rect(&mut snap_revealed.fog[0].visible, 64, 33..=37, 33..=37);
    set_fog_rect(
        &mut snap_revealed.fog[0].stealth_detect,
        64,
        24..=27,
        23..=25,
    );

    let revealed_cmds = hard_cmdr.tick(
        &snap_revealed,
        &registry,
        &[TilePos::new(12, 12), TilePos::new(52, 50)],
        false,
    );
    // Scouted enemies (6) + radar-detected stealth & sub (2) = 8 contacts in IntelMemory!
    assert_eq!(
        hard_cmdr.intel_memory().len(),
        8,
        "Hard IntelMemory should record all 6 scouted enemies + 2 radar-detected stealth/sub contacts, got {}",
        hard_cmdr.intel_memory().len()
    );
    assert!(
        revealed_cmds.iter().any(|c| matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::LaunchNuke { .. },
                ..
            }
        )),
        "Hard commander should legally launch ready nuke once enemy cluster is scouted: {revealed_cmds:?}"
    );

    // Re-cloak (46..=56, 46..=56) (`visible` cleared, `explored` kept): Hard remembers enemy HQ fairly!
    let mut snap_recloaked = snap_hidden.clone();
    snap_recloaked.tick = Tick(700);
    set_fog_rect(&mut snap_recloaked.fog[0].explored, 64, 46..=56, 46..=56);
    let _ = hard_cmdr.run_grand_strategy_loop(&snap_recloaked, &registry);
    assert!(
        !hard_cmdr.intel_memory().is_empty(),
        "Hard IntelMemory should persist scouted enemy contacts after fog re-cloaks"
    );

    // Revisit (46..=56, 46..=56) and (33..=37, 33..=37) with live vision after enemy units are gone -> IntelMemory clears them!
    let mut snap_cleared = snap_recloaked;
    snap_cleared.tick = Tick(1_000);
    set_fog_rect(&mut snap_cleared.fog[0].visible, 64, 46..=56, 46..=56);
    set_fog_rect(&mut snap_cleared.fog[0].visible, 64, 33..=37, 33..=37);
    snap_cleared.units.retain(|u| u.team == TeamId(0));
    let _ = hard_cmdr.run_grand_strategy_loop(&snap_cleared, &registry);
    assert_eq!(
        hard_cmdr.intel_memory().len(),
        0,
        "IntelMemory must clear contacts once their tiles are revisited and confirmed empty"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies zero-cheat hidden AA turret handling and rich fog-fair Loop 4 ambush handoff"
)]
fn loop4_pathing_never_cheats_hidden_fog_turret_and_hands_back_safeflank_on_reveal() {
    let advisor = SmartPathAdvisor::new(true);

    let map = MapData::flat_industrial(32, 32);
    let mut pathing = PathingEngine::new(&map);

    // Fog for Team 0: only origin corridor (0..=10, 0..=31) explored; (11..=31) is shroud!
    // An enemy AA turret sits in shroud at (15, 16), so fog-fair danger_map has NO entry yet.
    let mut fog = make_team_fog(32, 32, TeamId(0));
    set_fog_rect(&mut fog.explored, 32, 0..=10, 0..=31);
    set_fog_rect(&mut fog.visible, 32, 0..=10, 0..=31);

    let ctx = SquadTacticalContext {
        damaged_ratio_pct: 25,
        has_anti_ground: true,
        under_fire: false,
        nearby_friendly_escorts: 2,
        recent_death_heat: 0,
    };

    // 1. Before scouting the turret, Loop 4 MUST take direct fast-path (ZERO cheating dodge!).
    let dispatch = advisor.submit_move_order_with_context(
        MoveOrderRequest {
            tick: Tick(100),
            team: TeamId(0),
            player: PlayerId(0),
            squad_id: SquadId(4),
            order_id: OrderId(401),
            units: vec![UnitId::new(10, 0), UnitId::new(11, 0)],
            origin: Vec2Fx::from_ints(2, 16),
            destination: Vec2Fx::from_ints(28, 16),
            tile_size: Fixed::ONE,
            composition: SquadComposition {
                domain: MoveDomain::Air,
                unit_count: 2,
                avg_health_pct: 80,
                total_cost_value: 1_300,
                is_fragile: true,
                has_anti_air: false,
            },
            double_click: false,
            force_direct: false,
            queued: false,
        },
        &mut pathing,
        Some(&fog),
        32,
        32,
        ctx,
    );
    assert!(!dispatch.refinement_dispatched);
    assert_eq!(dispatch.skipped_reason, Some("safe_corridor_fast_path"));
    assert!(matches!(
        dispatch.move_cmd,
        SimCommand::MoveSquad {
            policy: RoutePolicy::Direct,
            ..
        }
    ));

    // 2. Scout reveals AA turret at (15, 16) while (20..=31) remains unexplored fog!
    set_fog_rect(&mut fog.explored, 32, 11..=19, 10..=22);
    set_fog_rect(&mut fog.visible, 32, 11..=19, 10..=22);
    pathing.update_danger_map(
        TeamId(0),
        &[ThreatSource {
            pos: TilePos::new(15, 16),
            radius_tiles: 5,
            ground_dps: 40,
            air_dps: 140,
            naval_dps: 0,
        }],
        &[(TilePos::new(13, 16), 35)],
    );

    let ambush_ctx = SquadTacticalContext {
        damaged_ratio_pct: 25,
        has_anti_ground: true,
        under_fire: true,
        nearby_friendly_escorts: 2,
        recent_death_heat: 35,
    };
    let triggered = advisor.check_transit_ambush_with_context(
        TransitAmbushCheck {
            tick: Tick(140),
            team: TeamId(0),
            player: PlayerId(0),
            squad_id: SquadId(4),
            order_id: OrderId(401),
            units: vec![UnitId::new(10, 0), UnitId::new(11, 0)],
            current_pos: Vec2Fx::from_ints(7, 16),
            destination: Vec2Fx::from_ints(28, 16),
            tile_size: Fixed::ONE,
            composition: SquadComposition {
                domain: MoveDomain::Air,
                unit_count: 2,
                avg_health_pct: 75,
                total_cost_value: 1_300,
                is_fragile: true,
                has_anti_air: false,
            },
            threat_delta: 140,
        },
        &mut pathing,
        Some(&fog),
        32,
        32,
        ambush_ctx,
    );
    assert!(triggered);

    let refinements = advisor.poll_refinements();
    assert_eq!(refinements.len(), 1);
    let r = &refinements[0];
    assert_eq!(r.route_policy, RoutePolicy::SafeFlank);
    assert!(r.is_ambush_reroute);
    assert!(r.ghost_reason.starts_with("AMBUSH EVADE:"));
    assert!(
        r.threat_peak_pos.is_some(),
        "expected detected AA killzone threat_peak_pos after scout reveal"
    );
    assert!(
        !rw_ai::fog_tile_bit(&fog.explored, 32, 32, TilePos::new(24, 16)),
        "expected corridor beyond scouted pocket to remain unexplored in TeamFogSnapshot::explored"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies 6-tier AI income/cadence/expansion/wave/scouting differentiation"
)]
fn difficulty_levels_produce_genuinely_distinct_behavior_with_zero_cheating() {
    // 1. Verify AI income multipliers & strictly ordered cadences.
    assert_eq!(
        AiDifficulty::ALL.map(AiDifficulty::income_multiplier_pct),
        [40, 70, 100, 140, 180, 370]
    );
    assert_eq!(
        AiDifficulty::ALL.map(AiDifficulty::max_tech_tier),
        [1, 2, 3, 3, 3, 3]
    );
    assert_eq!(
        AiDifficulty::ALL.map(AiDifficulty::min_attack_wave_size),
        [1, 2, 3, 5, 6, 8]
    );
    for pair in AiDifficulty::ALL.windows(2) {
        assert!(pair[0].economy_cadence_ticks() > pair[1].economy_cadence_ticks());
        assert!(pair[0].tactics_cadence_ticks() > pair[1].tactics_cadence_ticks());
        assert!(pair[0].strategy_cadence_ticks() > pair[1].strategy_cadence_ticks());
    }

    let registry = default_cyberpunk_registry();

    // 2. Cap differentiation: give Team 0 already 2 extractors + 1 factory + 2 tanks + unexplored fog.
    let mut fog_t0 = make_team_fog(64, 64, TeamId(0));
    set_fog_rect(&mut fog_t0.explored, 64, 0..=16, 0..=16);
    set_fog_rect(&mut fog_t0.visible, 64, 0..=16, 0..=16);

    let mut snap = make_minimal_snapshot(
        Tick(0),
        3_000,
        vec![
            make_unit_snapshot(
                UnitId::new(1, 0),
                unit_ids::COMMAND_CENTER,
                TeamId(0),
                Vec2Fx::from_ints(6, 6),
                4_000,
                4_000,
                true,
                MoveDomain::Land,
            ),
            make_unit_snapshot(
                UnitId::new(2, 0),
                unit_ids::EXTRACTOR_T1,
                TeamId(0),
                Vec2Fx::from_ints(10, 6),
                800,
                800,
                true,
                MoveDomain::Land,
            ),
            make_unit_snapshot(
                UnitId::new(3, 0),
                unit_ids::EXTRACTOR_T1,
                TeamId(0),
                Vec2Fx::from_ints(10, 10),
                800,
                800,
                true,
                MoveDomain::Land,
            ),
            make_unit_snapshot(
                UnitId::new(4, 0),
                unit_ids::LAND_FACTORY,
                TeamId(0),
                Vec2Fx::from_ints(6, 10),
                1_500,
                1_500,
                true,
                MoveDomain::Land,
            ),
            make_unit_snapshot(
                UnitId::new(5, 0),
                unit_ids::BUILDER,
                TeamId(0),
                Vec2Fx::from_ints(8, 8),
                200,
                200,
                false,
                MoveDomain::Land,
            ),
            make_unit_snapshot(
                UnitId::new(6, 0),
                unit_ids::TANK,
                TeamId(0),
                Vec2Fx::from_ints(12, 8),
                420,
                420,
                false,
                MoveDomain::Land,
            ),
            make_unit_snapshot(
                UnitId::new(7, 0),
                unit_ids::TANK,
                TeamId(0),
                Vec2Fx::from_ints(12, 9),
                420,
                420,
                false,
                MoveDomain::Land,
            ),
        ],
    );
    snap.fog = vec![fog_t0];

    let nodes = [
        TilePos::new(10, 6),
        TilePos::new(10, 10),
        TilePos::new(14, 14),
    ];

    // VeryEasy already hit its 2-extractor / 1-factory cap -> builds NEITHER extractor nor factory.
    // During its 2-minute early grace period (`tick < 7_200`) with no home threat, it holds safely;
    // once grace expires (`tick >= 7_200`), it trickles out directly (`RoutePolicy::Direct`).
    let mut ve = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::VeryEasy);
    let ve_eco = ve.run_economy_loop(&snap, &registry, &nodes);
    assert!(
        !ve_eco.iter().any(|c| matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::BuildStructure { structure_type, .. },
                ..
            } if *structure_type == unit_ids::EXTRACTOR_T1 || *structure_type == unit_ids::LAND_FACTORY
        )),
        "VeryEasy must respect its 2-extractor / 1-factory cap: {ve_eco:?}"
    );
    let ve_tac_grace = ve.run_tactics_loop(&snap, &registry);
    assert!(
        ve_tac_grace.iter().any(|c| matches!(
            c,
            SimCommand::MoveSquad {
                policy: RoutePolicy::HoldSafe,
                ..
            } | SimCommand::Player {
                command: PlayerCommand::MoveSquad {
                    policy: RoutePolicy::HoldSafe,
                    ..
                },
                ..
            }
        )),
        "VeryEasy must hold defensively during its 2-min early grace period: {ve_tac_grace:?}"
    );
    let mut snap_after_grace = snap.clone();
    snap_after_grace.tick = Tick(AiDifficulty::VeryEasy.first_attack_grace_ticks());
    let ve_tac = ve.run_tactics_loop(&snap_after_grace, &registry);
    assert!(
        ve_tac.iter().any(|c| matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::AttackMove {
                    policy: RoutePolicy::Direct,
                    ..
                },
                ..
            }
        )),
        "VeryEasy should issue Direct attack-move without flanking after grace period: {ve_tac:?}"
    );

    // Hard expands to the 3rd extractor AND detaches 1 active scout toward unexplored fog while
    // staging (2 tanks < 5 wave threshold)!
    let mut hard = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
    let hard_eco = hard.run_economy_loop(&snap, &registry, &nodes);
    assert!(
        hard_eco.iter().any(|c| matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::BuildStructure { structure_type, .. },
                ..
            } if *structure_type == unit_ids::EXTRACTOR_T1
        )),
        "Hard should expand to unclaimed 3rd resource node: {hard_eco:?}"
    );
    let hard_tac = hard.run_tactics_loop(&snap, &registry);
    assert!(
        hard_tac.iter().any(|c| matches!(
            c,
            SimCommand::MoveSquad {
                squad_id: None,
                policy: RoutePolicy::SafeFlank,
                units,
                ..
            } if units.len() == 1
        ) || matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::MoveSquad {
                    policy: RoutePolicy::SafeFlank,
                    units,
                    ..
                },
                ..
            } if units.len() == 1
        )),
        "Hard should actively detach a single scout toward unexplored fog: {hard_tac:?}"
    );

    // Cadence differentiation over 360 ticks: Impossible fires far more decisions than VeryEasy!
    let mut ve_cadence =
        AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::VeryEasy);
    let mut imp_cadence =
        AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Impossible);
    let mut ve_cmds = 0_usize;
    let mut imp_cmds = 0_usize;
    for t in (0_u64..360).step_by(12) {
        let mut s = snap.clone();
        s.tick = Tick(t);
        ve_cmds += ve_cadence.tick(&s, &registry, &nodes, false).len();
        imp_cmds += imp_cadence.tick(&s, &registry, &nodes, false).len();
    }
    assert!(
        imp_cmds > ve_cmds.saturating_mul(2),
        "Impossible ({imp_cmds} cmds) must run significantly more actively than VeryEasy ({ve_cmds} cmds)"
    );
}

#[test]
fn adversarial_bug5_radar_ring_and_incomplete_detector_never_reveal_stealth() {
    let registry = default_cyberpunk_registry();
    let mut cfg = MatchConfig::default_skirmish(0xB505, "bug5");
    cfg.elevation_tactics = true;
    let mut world = SimWorld::new(cfg).unwrap();

    // Place a completed T1 Radar Tower (radar_range=36, detects_stealth_range=22) at (10, 10),
    // a forward friendly scout Tank at (38, 10) giving vision at (38, 10), AND an enemy stealth
    // striker at (38, 10) (distance 28 from Radar: INSIDE radar=36, OUTSIDE stealth_detect=22!).
    // Also place a 1%-built (under-construction) Radar blueprint right next to the stealth unit!
    let _ = world.step(&[
        SimCommand::SandboxSpawnUnit {
            team: TeamId(0),
            owner: None,
            unit_type: unit_ids::RADAR_TOWER,
            pos: Vec2Fx::from_ints(10, 10),
            count: 1,
        },
        SimCommand::SandboxSpawnUnit {
            team: TeamId(0),
            owner: None,
            unit_type: unit_ids::TANK,
            pos: Vec2Fx::from_ints(38, 10),
            count: 1,
        },
        SimCommand::SandboxSpawnUnit {
            team: TeamId(1),
            owner: None,
            unit_type: unit_ids::STEALTH_STRIKER,
            pos: Vec2Fx::from_ints(38, 10),
            count: 1,
        },
    ]);

    let mut snap = world.snapshot();
    // Inject a 1%-built friendly Radar blueprint right on top of the stealth enemy at (37, 10).
    let mut blueprint_radar = make_unit_snapshot(
        UnitId::new(999, 0),
        unit_ids::RADAR_TOWER,
        TeamId(0),
        Vec2Fx::from_ints(37, 10),
        10,
        400,
        true,
        MoveDomain::Land,
    );
    blueprint_radar.build_progress_pct = 1;
    snap.units.push(blueprint_radar);

    let stealth_id = snap
        .units
        .iter()
        .find(|u| u.team == TeamId(1) && u.unit_type == unit_ids::STEALTH_STRIKER)
        .expect("spawned stealth enemy")
        .id;

    // Verify tile (38, 10) IS visible and IS covered by `fog.radar`, yet NOT `fog.stealth_detect`!
    let my_fog = snap.fog.iter().find(|f| f.team == TeamId(0)).unwrap();
    let tile = TilePos::new(38, 10);
    assert!(fog_tile_bit(
        &my_fog.visible,
        snap.map_width,
        snap.map_height,
        tile
    ));
    assert!(fog_tile_bit(
        &my_fog.radar,
        snap.map_width,
        snap.map_height,
        tile
    ));
    assert!(!fog_tile_bit(
        &my_fog.stealth_detect,
        snap.map_width,
        snap.map_height,
        tile
    ));

    // Zero-cheat invariant: stealth unit MUST be hidden from TeamPerception!
    let perception = TeamPerception::from_snapshot(&snap, TeamId(0), &registry, None);
    assert!(
        !perception
            .visible_enemies
            .iter()
            .any(|e| e.id == stealth_id),
        "stealth enemy inside radar-only ring / next to 1%-built radar MUST stay hidden!"
    );

    // Once that friendly Radar finishes (`build_progress_pct = 100`), stealth enemy becomes visible!
    if let Some(u) = snap.units.iter_mut().find(|u| u.id == UnitId::new(999, 0)) {
        u.build_progress_pct = 100;
    }
    // Completion on its own cannot disclose the target until the simulation stamps detection.
    let before_stamp = TeamPerception::from_snapshot(&snap, TeamId(0), &registry, None);
    assert!(
        !before_stamp
            .visible_enemies
            .iter()
            .any(|e| e.id == stealth_id)
    );
    set_fog_rect(
        &mut snap.fog[0].stealth_detect,
        snap.map_width,
        38..=38,
        10..=10,
    );
    let perception_after = TeamPerception::from_snapshot(&snap, TeamId(0), &registry, None);
    assert!(
        perception_after
            .visible_enemies
            .iter()
            .any(|e| e.id == stealth_id),
        "completed detector at dist 1 MUST reveal stealth unit"
    );
}

#[test]
fn adversarial_bug6_micro_assist_detects_damage_between_cadence_sweeps() {
    let registry = default_cyberpunk_registry();
    let mut assist = MicroAssist::new(TeamId(0), true);

    let builder_id = UnitId::new(10, 0);
    let make_snap = |tick: u64, hp: i32| {
        make_minimal_snapshot(
            Tick(tick),
            1_000,
            vec![
                make_unit_snapshot(
                    UnitId::new(1, 0),
                    unit_ids::COMMAND_CENTER,
                    TeamId(0),
                    Vec2Fx::from_ints(6, 6),
                    4_000,
                    4_000,
                    true,
                    MoveDomain::Land,
                ),
                make_unit_snapshot(
                    builder_id,
                    unit_ids::BUILDER,
                    TeamId(0),
                    Vec2Fx::from_ints(42, 42),
                    hp,
                    200,
                    false,
                    MoveDomain::Land,
                ),
            ],
        )
    };

    // Viewport focused on base (0..20, 0..20) -> builder at (42, 42) is off-screen, NO visible enemy!
    let vp = Some(RectFx::from_corners(
        Vec2Fx::from_ints(0, 0),
        Vec2Fx::from_ints(20, 20),
    ));

    // Tick 0: baseline HP observation only (`is_sweep_due_at(Tick(0)) == false`).
    assert_eq!(assist.evaluate(&make_snap(0, 200), &registry, vp).len(), 0);
    // Tick 1: first cadence sweep establishes `last_sweep_tick = Some(Tick(1))` (0 actions).
    assert_eq!(assist.evaluate(&make_snap(1, 200), &registry, vp).len(), 0);

    // Ticks 2..30: builder takes long-range/fogged artillery fire at tick 10 (200 -> 150 HP),
    // then stays at 150 HP through tick 30 (all non-cadence ticks!).
    for t in 2_u64..10 {
        assert_eq!(assist.evaluate(&make_snap(t, 200), &registry, vp).len(), 0);
    }
    for t in 10_u64..31 {
        assert_eq!(assist.evaluate(&make_snap(t, 150), &registry, vp).len(), 0);
    }

    // Tick 31: cadence sweep (1 + 30) MUST detect the 50 damage taken on tick 10 and pull builder back!
    let actions = assist.evaluate(&make_snap(31, 150), &registry, vp);
    assert_eq!(
        actions.len(),
        1,
        "MicroAssist must trigger self-preservation for damage taken between cadence sweeps"
    );
    assert_eq!(actions[0].unit_id, builder_id);
}

#[test]
fn adversarial_bug14_wave_ready_never_overwrites_active_scout_order() {
    let registry = default_cyberpunk_registry();
    let mut fog_t0 = make_team_fog(64, 64, TeamId(0));
    set_fog_rect(&mut fog_t0.explored, 64, 0..=15, 0..=15);
    set_fog_rect(&mut fog_t0.visible, 64, 0..=15, 0..=15);

    // Post-grace tick (Tick(10_000)) with 6 tanks in one squad -> `wave_ready == true`,
    // 0 visible enemies, unexplored fog exists -> Hard detaches 1 scout AND orders remaining 5!
    let mut units = vec![make_unit_snapshot(
        UnitId::new(1, 0),
        unit_ids::COMMAND_CENTER,
        TeamId(0),
        Vec2Fx::from_ints(6, 6),
        4_000,
        4_000,
        true,
        MoveDomain::Land,
    )];
    for i in 0_i16..6 {
        let uid = u32::try_from(10 + i).unwrap();
        units.push(make_unit_snapshot(
            UnitId::new(uid, 0),
            unit_ids::TANK,
            TeamId(0),
            Vec2Fx::from_ints(10 + (i % 3), 10 + (i / 3)),
            420,
            420,
            false,
            MoveDomain::Land,
        ));
    }
    let mut snap = make_minimal_snapshot(Tick(10_000), 2_000, units);
    snap.fog = vec![fog_t0];

    let check_scout_not_overwritten = |cmds: &[SimCommand], label: &str| {
        let scout_unit = cmds
            .iter()
            .find_map(|c| match c {
                SimCommand::MoveSquad {
                    squad_id: None,
                    policy: RoutePolicy::SafeFlank,
                    units,
                    ..
                }
                | SimCommand::Player {
                    command:
                        PlayerCommand::MoveSquad {
                            policy: RoutePolicy::SafeFlank,
                            units,
                            ..
                        },
                    ..
                } if units.len() == 1 => Some(units[0]),
                _ => None,
            })
            .unwrap_or_else(|| panic!("[{label}] expected detached active scout order: {cmds:?}"));

        let mut mentions = 0_usize;
        for c in cmds {
            match c {
                SimCommand::MoveSquad { units, .. }
                | SimCommand::Player {
                    command:
                        PlayerCommand::MoveSquad { units, .. }
                        | PlayerCommand::AttackMove { units, .. }
                        | PlayerCommand::AttackTarget { units, .. },
                    ..
                } if units.contains(&scout_unit) => {
                    mentions += 1;
                }
                _ => {}
            }
        }
        assert_eq!(
            mentions, 1,
            "[{label}] active scout {scout_unit:?} must receive ONLY its scout order (got {mentions} orders): {cmds:?}"
        );
    };

    let mut ai = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
    let orders = ai.run_tactics_loop(&snap, &registry);
    check_scout_not_overwritten(&orders, "native");
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies Loop 3 first-tick MapData island detection and Loop 1 non-double-reserved ordnance credits"
)]
fn adversarial_bug15_loop3_uses_map_on_first_tick_and_no_double_ordnance_reserve() {
    let registry = default_cyberpunk_registry();

    // 1. Island MapData with non-water biome (`NeonRidge`) and empty `snapshot.elevation`:
    //    WITHOUT passing `map` into Loop 3, elevation fallback wrongly sets `is_water_map = false`!
    //    WITH `map` passed on tick 0, Loop 3 computes exact island BFS -> `is_water_map = true`!
    let mut island_map = MapData::flat_industrial(32, 32).with_biome(BiomeKind::NeonRidge);
    for y in 0..32_i32 {
        for x in 0..32_i32 {
            let on_island_a = (2..=9).contains(&x) && (2..=9).contains(&y);
            let on_island_b = (22..=29).contains(&x) && (22..=29).contains(&y);
            if !on_island_a && !on_island_b {
                let _ = island_map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater);
            }
        }
    }
    let mut snap = make_minimal_snapshot(
        Tick(1),
        2_000,
        vec![make_unit_snapshot(
            UnitId::new(1, 0),
            unit_ids::COMMAND_CENTER,
            TeamId(0),
            Vec2Fx::from_ints(5, 5),
            4_000,
            4_000,
            true,
            MoveDomain::Land,
        )],
    );
    snap.map_width = 32;
    snap.map_height = 32;

    let mut cmdr = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
    let _ = cmdr.tick_with_map(&snap, &registry, &[], Some(&island_map), false);
    assert_eq!(
        cmdr.directive().preferred_domain,
        Some(MoveDomain::Naval),
        "Loop 3 MUST receive MapData on tick 0 so island BFS detects water map and prefers Naval: {:?}",
        cmdr.directive()
    );

    // 2. No double-reserve on `empty_ordnance_cost`: completed empty Anti-Nuke Launcher
    //    (interceptor cost = 5,000) with 6,400 credits (1,400 left < 5,000) + idle builder +
    //    unclaimed resource node MUST queue the interceptor AND spend remaining credits on the SAME tick!
    let mut eco_ai = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
    let mut anti_nuke = make_unit_snapshot(
        UnitId::new(2, 0),
        unit_ids::ANTI_NUKE,
        TeamId(0),
        Vec2Fx::from_ints(8, 8),
        1_200,
        1_200,
        true,
        MoveDomain::Land,
    );
    anti_nuke.stored_anti_nukes = 0;
    anti_nuke.build_progress_pct = 100;
    let eco_snap = make_minimal_snapshot(
        Tick(600),
        6_400,
        vec![
            make_unit_snapshot(
                UnitId::new(1, 0),
                unit_ids::COMMAND_CENTER,
                TeamId(0),
                Vec2Fx::from_ints(6, 6),
                4_000,
                4_000,
                true,
                MoveDomain::Land,
            ),
            anti_nuke,
            make_unit_snapshot(
                UnitId::new(3, 0),
                unit_ids::BUILDER,
                TeamId(0),
                Vec2Fx::from_ints(9, 6),
                200,
                200,
                false,
                MoveDomain::Land,
            ),
            make_unit_snapshot(
                UnitId::new(4, 0),
                unit_ids::LAND_FACTORY,
                TeamId(0),
                Vec2Fx::from_ints(12, 6),
                1_200,
                1_200,
                true,
                MoveDomain::Land,
            ),
        ],
    );
    let eco_orders = eco_ai.run_economy_loop(&eco_snap, &registry, &[TilePos::new(14, 14)]);
    let queued_anti_nuke = eco_orders.iter().any(|c| {
        matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::QueueAntiNuke { .. },
                ..
            }
        )
    });
    let also_spent_remainder = eco_orders.iter().any(|c| {
        matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::BuildStructure { .. }
                    | PlayerCommand::QueueProduction { .. },
                ..
            }
        )
    });
    assert!(
        queued_anti_nuke,
        "expected QueueAntiNuke for empty launcher: {eco_orders:?}"
    );
    assert!(
        also_spent_remainder,
        "credits left after queueing Anti-Nuke must NOT be frozen by double-reserving empty_ordnance_cost: {eco_orders:?}"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies 4 distinct #223 #6 direct-override invalidation paths cleanly"
)]
fn w12_bug6_smart_path_advisor_direct_override_cancels_inflight_and_ready_stale_refinements() {
    let advisor = SmartPathAdvisor::new(true);
    let mut pathing = build_aa_corridor_pathing();

    let u1 = UnitId::new(101, 0);
    let u2 = UnitId::new(102, 0);
    let u3 = UnitId::new(103, 0);
    let u4 = UnitId::new(104, 0);
    let fragile_air = SquadComposition {
        domain: MoveDomain::Air,
        unit_count: 2,
        avg_health_pct: 95,
        total_cost_value: 1_500,
        is_fragile: true,
        has_anti_air: false,
    };

    // Case 1 (Exact #223 #6 repro): right-click dangerous corridor (order_id=1), then
    // Alt+RightClick `record_direct_override` (order_id=2) before polling refinements!
    let d1 = advisor.submit_move_order(
        MoveOrderRequest {
            tick: Tick(10),
            team: TeamId(0),
            player: PlayerId(0),
            squad_id: SquadId(44),
            order_id: OrderId(1),
            units: vec![u1, u2],
            origin: Vec2Fx::from_ints(2, 16),
            destination: Vec2Fx::from_ints(28, 16),
            tile_size: Fixed::ONE,
            composition: fragile_air,
            double_click: false,
            force_direct: false,
            queued: false,
        },
        &mut pathing,
    );
    assert!(d1.refinement_dispatched);
    advisor.record_direct_override(SquadId(44), OrderId(2), &[u1, u2]);
    assert!(
        advisor.poll_refinements().is_empty(),
        "stale FLANK / formation_cmd MUST be dropped after record_direct_override"
    );

    // Case 2: Subset unit Alt+RightClick under a DIFFERENT SquadId still invalidates overlapping job!
    let d2 = advisor.submit_move_order(
        MoveOrderRequest {
            tick: Tick(20),
            team: TeamId(0),
            player: PlayerId(0),
            squad_id: SquadId(45),
            order_id: OrderId(10),
            units: vec![u1, u2],
            origin: Vec2Fx::from_ints(2, 16),
            destination: Vec2Fx::from_ints(28, 16),
            tile_size: Fixed::ONE,
            composition: fragile_air,
            double_click: false,
            force_direct: false,
            queued: false,
        },
        &mut pathing,
    );
    assert!(d2.refinement_dispatched);
    advisor.record_direct_override(SquadId(46), OrderId(11), &[u1]);
    assert!(
        advisor.poll_refinements().is_empty(),
        "subset-unit direct override on a different SquadId must also invalidate stale refinement"
    );

    // Case 3: Already-completed refinement sitting in `ready_refinements` is purged immediately!
    let d3 = advisor.submit_move_order(
        MoveOrderRequest {
            tick: Tick(30),
            team: TeamId(0),
            player: PlayerId(0),
            squad_id: SquadId(47),
            order_id: OrderId(20),
            units: vec![u3],
            origin: Vec2Fx::from_ints(2, 16),
            destination: Vec2Fx::from_ints(28, 16),
            tile_size: Fixed::ONE,
            composition: fragile_air,
            double_click: false,
            force_direct: false,
            queued: false,
        },
        &mut pathing,
    );
    assert!(d3.refinement_dispatched);
    // Order 20 sits in `ready_refinements`. Direct override arrives BEFORE poll!
    advisor.record_direct_override(SquadId(47), OrderId(21), &[u3]);
    assert!(
        advisor.poll_refinements().is_empty(),
        "already-ready refinement must be purged when direct override arrives before poll"
    );

    // Case 4: submit_move_order with force_direct=true drops order 30 cleanly.
    let d4 = advisor.submit_move_order(
        MoveOrderRequest {
            tick: Tick(40),
            team: TeamId(0),
            player: PlayerId(0),
            squad_id: SquadId(48),
            order_id: OrderId(30),
            units: vec![u4],
            origin: Vec2Fx::from_ints(2, 16),
            destination: Vec2Fx::from_ints(28, 16),
            tile_size: Fixed::ONE,
            composition: fragile_air,
            double_click: false,
            force_direct: false,
            queued: false,
        },
        &mut pathing,
    );
    assert!(d4.refinement_dispatched);
    let override_dispatch = advisor.submit_move_order(
        MoveOrderRequest {
            tick: Tick(41),
            team: TeamId(0),
            player: PlayerId(0),
            squad_id: SquadId(48),
            order_id: OrderId(31),
            units: vec![u4],
            origin: Vec2Fx::from_ints(2, 16),
            destination: Vec2Fx::from_ints(28, 16),
            tile_size: Fixed::ONE,
            composition: fragile_air,
            double_click: true,
            force_direct: true,
            queued: false,
        },
        &mut pathing,
    );
    assert!(!override_dispatch.refinement_dispatched);
    assert_eq!(override_dispatch.skipped_reason, Some("force_direct"));
    assert_eq!(advisor.poll_refinements().len(), 0);

    let stats = advisor.stats();
    assert_eq!(stats.force_direct_bypasses, 4);
    assert_eq!(
        stats.coalesced_drops + stats.stale_order_drops,
        4,
        "all 4 superseded jobs must be dropped via coalescing or stale fencing: {stats:?}"
    );
    assert!(
        stats.stale_order_drops >= 2,
        "expected >= 2 post-dispatch stale drops, got {stats:?}"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies #223 #7 nukes_enabled=false across Hard/Impossible and live SimWorld"
)]
fn w12_bug7_ai_commander_respects_nukes_enabled_false_without_45k_hoarding_or_silo_spam() {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let pack = ModLoader::new()
        .load_directory(&repo_root.join("mods"))
        .unwrap();
    let registry = Arc::new(pack.registry.clone());
    let nuke_silo_id = pack.unit_ids_by_name["core:nuke_launcher"];
    let anti_nuke_id = pack.unit_ids_by_name["core:anti_nuke_defense"];
    let exp_fac_id = pack.unit_ids_by_name["core:experimental_factory"];
    let t2_eng_id = pack.unit_ids_by_name["core:combat_engineer"];
    let land_fac_id = pack.unit_ids_by_name["core:land_factory_t2"];
    let cc_id = pack.unit_ids_by_name["core:command_center"];
    let exp_tank_id = pack.unit_ids_by_name["core:experimental_tank"];
    let tank_id = pack.unit_ids_by_name["core:tank"];

    // Late-game snapshot where Hard/Impossible has T2 Engineer + Exp Factory + Anti-Nuke (armed)
    // + 1st Experimental + $22,000 credits + 200/s income (the exact trigger for $45k NukeSilo
    // milestone hoarding when nukes_enabled is ignored!), PLUS a pre-existing nuke silo with 1
    // stored warhead and 3 visible enemies so QueueNukeMissile & LaunchNuke gating are also proven.
    let build_late_snap = |credits: i32, include_existing_silo: bool| {
        let mut anti_nuke = make_unit_snapshot(
            UnitId::new(4, 0),
            anti_nuke_id,
            TeamId(0),
            Vec2Fx::from_ints(12, 10),
            1_800,
            1_800,
            true,
            MoveDomain::Land,
        );
        anti_nuke.stored_anti_nukes = 4;
        let mut units = vec![
            make_unit_snapshot(
                UnitId::new(1, 0),
                cc_id,
                TeamId(0),
                Vec2Fx::from_ints(8, 8),
                4_000,
                4_000,
                true,
                MoveDomain::Land,
            ),
            make_unit_snapshot(
                UnitId::new(2, 0),
                t2_eng_id,
                TeamId(0),
                Vec2Fx::from_ints(10, 10),
                600,
                600,
                false,
                MoveDomain::Land,
            ),
            make_unit_snapshot(
                UnitId::new(3, 0),
                exp_fac_id,
                TeamId(0),
                Vec2Fx::from_ints(16, 10),
                3_500,
                3_500,
                true,
                MoveDomain::Land,
            ),
            anti_nuke,
            make_unit_snapshot(
                UnitId::new(5, 0),
                land_fac_id,
                TeamId(0),
                Vec2Fx::from_ints(12, 16),
                2_000,
                2_000,
                true,
                MoveDomain::Land,
            ),
            make_unit_snapshot(
                UnitId::new(6, 0),
                exp_tank_id,
                TeamId(0),
                Vec2Fx::from_ints(20, 14),
                6_000,
                6_000,
                false,
                MoveDomain::Land,
            ),
            // 3 visible enemies to tempt strategic nuke launch
            make_unit_snapshot(
                UnitId::new(20, 0),
                tank_id,
                TeamId(1),
                Vec2Fx::from_ints(48, 48),
                500,
                500,
                false,
                MoveDomain::Land,
            ),
            make_unit_snapshot(
                UnitId::new(21, 0),
                tank_id,
                TeamId(1),
                Vec2Fx::from_ints(49, 48),
                500,
                500,
                false,
                MoveDomain::Land,
            ),
            make_unit_snapshot(
                UnitId::new(22, 0),
                tank_id,
                TeamId(1),
                Vec2Fx::from_ints(50, 48),
                500,
                500,
                false,
                MoveDomain::Land,
            ),
        ];
        if include_existing_silo {
            let mut silo = make_unit_snapshot(
                UnitId::new(7, 0),
                nuke_silo_id,
                TeamId(0),
                Vec2Fx::from_ints(18, 18),
                2_500,
                2_500,
                true,
                MoveDomain::Land,
            );
            silo.stored_nukes = 1;
            units.push(silo);
        }
        let mut snap = make_minimal_snapshot(Tick(12_000), credits, units);
        snap.teams[0].income_per_sec = 220;
        snap.players[0].income_per_sec = 220;
        snap
    };

    for difficulty in [AiDifficulty::Hard, AiDifficulty::Impossible] {
        // 1. At $22,000 credits (below $45k Nuke Silo cost), nukes_enabled=false MUST NOT hoard
        //    for $45k — it must actively queue an Experimental / combat production immediately!
        let mut cmdr = AiCommander::new(TeamId(0), PlayerId(0))
            .with_difficulty(difficulty)
            .with_nukes_enabled(false);
        assert!(!cmdr.nukes_enabled());
        let snap_22k = build_late_snap(22_000, false);
        let cmds_22k = cmdr.run_economy_loop(&snap_22k, &registry, &[]);
        assert!(
            !cmds_22k.iter().any(|c| matches!(
                c,
                SimCommand::Player {
                    command: PlayerCommand::BuildStructure { structure_type, .. },
                    ..
                } if *structure_type == nuke_silo_id
            )),
            "[{difficulty:?}] must NEVER build nuke_silo when nukes_enabled=false"
        );
        assert!(
            cmds_22k.iter().any(|c| matches!(
                c,
                SimCommand::Player {
                    command: PlayerCommand::QueueProduction { factory, .. },
                    ..
                } if *factory == UnitId::new(3, 0)
            )),
            "[{difficulty:?}] at $22k with nukes_enabled=false must queue Experimental instead of hoarding $45k: {cmds_22k:?}"
        );

        // 2. Even at $55,000 credits + existing silo with 1 nuke, nukes_enabled=false MUST emit
        //    ZERO BuildStructure(nuke_silo), ZERO QueueNukeMissile, and ZERO LaunchNuke!
        let mut cmdr_rich = AiCommander::new(TeamId(0), PlayerId(0))
            .with_difficulty(difficulty)
            .with_nukes_enabled(false);
        let snap_55k = build_late_snap(55_000, true);
        let eco_55k = cmdr_rich.run_economy_loop(&snap_55k, &registry, &[]);
        let tac_55k = cmdr_rich.run_tactics_loop(&snap_55k, &registry);
        for cmd in eco_55k.iter().chain(tac_55k.iter()) {
            assert!(
                !matches!(
                    cmd,
                    SimCommand::Player {
                        command: PlayerCommand::BuildStructure { structure_type, .. },
                        ..
                    } if *structure_type == nuke_silo_id
                ),
                "[{difficulty:?}] emitted BuildStructure(nuke_silo) with nukes_enabled=false: {cmd:?}"
            );
            assert!(
                !matches!(
                    cmd,
                    SimCommand::Player {
                        command: PlayerCommand::QueueNukeMissile { .. }
                            | PlayerCommand::LaunchNuke { .. },
                        ..
                    }
                ),
                "[{difficulty:?}] emitted QueueNukeMissile/LaunchNuke with nukes_enabled=false: {cmd:?}"
            );
        }
    }

    // 3. Real SimWorld integration with `cfg.nukes_enabled = false` proving zero rejected
    //    `nuke_silo` spam and active late-game spending over 300 ticks!
    let mut cfg = MatchConfig::default_skirmish(0x0012_0007, "no_nukes_skirmish");
    cfg.nukes_enabled = false;
    cfg.starting_credits = 48_000;
    let map = MapData::flat_industrial(64, 64);
    let mut world = SimWorld::with_world(map.clone(), Arc::clone(&registry), cfg.seed, 2, cfg);
    let _ = world.step(&[
        SimCommand::SandboxSpawnUnit {
            team: TeamId(0),
            owner: None,
            unit_type: cc_id,
            pos: Vec2Fx::from_ints(10, 10),
            count: 1,
        },
        SimCommand::SandboxSpawnUnit {
            team: TeamId(0),
            owner: None,
            unit_type: t2_eng_id,
            pos: Vec2Fx::from_ints(14, 10),
            count: 1,
        },
        SimCommand::SandboxSpawnUnit {
            team: TeamId(0),
            owner: None,
            unit_type: exp_fac_id,
            pos: Vec2Fx::from_ints(20, 10),
            count: 1,
        },
        SimCommand::SandboxSpawnUnit {
            team: TeamId(0),
            owner: None,
            unit_type: anti_nuke_id,
            pos: Vec2Fx::from_ints(14, 16),
            count: 1,
        },
        SimCommand::SandboxSpawnUnit {
            team: TeamId(0),
            owner: None,
            unit_type: land_fac_id,
            pos: Vec2Fx::from_ints(10, 18),
            count: 1,
        },
        SimCommand::SandboxSpawnUnit {
            team: TeamId(1),
            owner: None,
            unit_type: cc_id,
            pos: Vec2Fx::from_ints(54, 54),
            count: 1,
        },
    ]);
    // Stock the anti-nuke launcher so credits aren't held for anti-nuke ammo.
    let anti_id = world
        .units()
        .dense_slice()
        .iter()
        .find(|u| u.team == TeamId(0) && u.unit_type == anti_nuke_id)
        .unwrap()
        .id;
    let _ = world.step(&[SimCommand::SandboxStockpileOrdnance {
        unit: anti_id,
        count: 4,
    }]);

    let mut live_ai =
        AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Impossible);
    live_ai.set_nukes_enabled(false);
    let mut total_queues = 0_usize;
    for _ in 0..300 {
        let cur = world.tick();
        let cmds = if live_ai.is_due_at(cur) {
            let snap = world.snapshot();
            live_ai.tick_with_map(&snap, &registry, &[], Some(&map), false)
        } else {
            Vec::new()
        };
        for c in &cmds {
            assert!(
                !matches!(
                    c,
                    SimCommand::Player {
                        command: PlayerCommand::BuildStructure { structure_type, .. },
                        ..
                    } if *structure_type == nuke_silo_id
                ),
                "live SimWorld AI emitted rejected nuke_silo when nukes_enabled=false"
            );
            if matches!(
                c,
                SimCommand::Player {
                    command: PlayerCommand::QueueProduction { .. },
                    ..
                }
            ) {
                total_queues += 1;
            }
        }
        let _ = world.step(&cmds);
    }
    assert!(
        total_queues >= 2,
        "AI with nukes_enabled=false should actively spend on production/Experimentals (queues={total_queues})"
    );
    assert!(
        world.team_credits(TeamId(0)) < 35_000,
        "AI should have spent down its $48,000 treasury instead of hoarding $45k (credits={})",
        world.team_credits(TeamId(0))
    );
}

#[test]
fn w12_bug11_micro_assist_observe_damage_tick_preserves_healed_intersweep_damage() {
    let registry = default_cyberpunk_registry();
    let mut micro = MicroAssist::new(TeamId(0), true);
    assert!(micro.is_enabled());

    let builder_id = UnitId::new(501, 0);
    let cc_id = UnitId::new(502, 0);
    let mk_snap = |tick: u64, builder_hp: i32| {
        make_minimal_snapshot(
            Tick(tick),
            1_000,
            vec![
                make_unit_snapshot(
                    cc_id,
                    unit_ids::COMMAND_CENTER,
                    TeamId(0),
                    Vec2Fx::from_ints(6, 6),
                    4_000,
                    4_000,
                    true,
                    MoveDomain::Land,
                ),
                make_unit_snapshot(
                    builder_id,
                    unit_ids::BUILDER,
                    TeamId(0),
                    Vec2Fx::from_ints(45, 45),
                    builder_hp,
                    200,
                    false,
                    MoveDomain::Land,
                ),
            ],
        )
    };

    // Per-tick synchronous damage tracking during ticks 1..29:
    micro.observe_damage_tick(&mk_snap(1, 200));
    assert_eq!(micro.pending_damage_for(builder_id), 0);

    // Tick 10: builder takes 60 damage (200 -> 140).
    micro.observe_damage_tick(&mk_snap(10, 140));
    assert_eq!(micro.pending_damage_for(builder_id), 60);
    // Tick 15: builder takes another 20 damage (140 -> 120).
    micro.observe_damage_tick(&mk_snap(15, 120));
    assert_eq!(micro.pending_damage_for(builder_id), 80);
    // Tick 25: builder is fully healed back to 200/200 BEFORE the tick-30 sweep!
    micro.observe_damage_tick(&mk_snap(25, 200));
    assert_eq!(
        micro.pending_damage_for(builder_id),
        80,
        "healing back to full HP before tick 30 must NOT erase accumulated inter-sweep damage"
    );

    // Tick 30: calling observe_damage_tick followed by evaluate on the SAME tick is idempotent
    // and triggers Loop 5 self-preservation pullback from the preserved 80 inter-sweep damage!
    let snap_30 = mk_snap(30, 200);
    micro.observe_damage_tick(&snap_30);
    assert!(micro.is_sweep_due_at(Tick(30)));
    let viewport = RectFx::from_corners(Vec2Fx::from_ints(0, 0), Vec2Fx::from_ints(20, 20));
    let actions = micro.evaluate(&snap_30, &registry, Some(viewport));
    assert_eq!(
        actions.len(),
        1,
        "expected Loop 5 self-preservation pullback from preserved inter-sweep damage: {actions:?}"
    );
    assert_eq!(actions[0].unit_id, builder_id);
    assert_eq!(micro.pending_damage_for(builder_id), 0);
    assert!(!micro.is_sweep_due_at(Tick(31)));
    assert!(micro.is_sweep_due_at(Tick(60)));

    // Verify standalone `evaluate()` (without calling `observe_damage_tick` directly) still works!
    let mut standalone = MicroAssist::new(TeamId(0), true);
    assert_eq!(
        standalone
            .evaluate(&mk_snap(1, 200), &registry, Some(viewport))
            .len(),
        0
    );
    assert_eq!(
        standalone
            .evaluate(&mk_snap(15, 130), &registry, Some(viewport))
            .len(),
        0
    );
    assert_eq!(
        standalone
            .evaluate(&mk_snap(25, 200), &registry, Some(viewport))
            .len(),
        0
    );
    let standalone_acts = standalone.evaluate(&mk_snap(31, 200), &registry, Some(viewport));
    assert_eq!(standalone_acts.len(), 1);
    assert_eq!(standalone_acts[0].unit_id, builder_id);
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "4-player FFA multi-enemy targeting test verifying TeamPerception, Loop 2, Loop 3, and mirror symmetry"
)]
fn multi_enemy_4p_ffa_targeting_has_zero_team0_bias() {
    let registry = default_cyberpunk_registry();

    // 4-player FFA arena where Team 0 is spawned FIRST in arena order (far away at (6, 6)),
    // Team 1 is medium-far at (6, 56), Team 2 is RIGHT NEXT to Team 3 at (42, 52),
    // and Team 3 is at (54, 54). Team 3 MUST target nearby Team 2 — NEVER Team 0!
    let t0_pos = Vec2Fx::from_ints(6, 6);
    let t1_pos = Vec2Fx::from_ints(6, 56);
    let t2_pos = Vec2Fx::from_ints(42, 52);
    let t3_base = Vec2Fx::from_ints(54, 54);

    let mut units = vec![
        // Team 0 spawned FIRST in arena (far corner!)
        make_unit_snapshot(
            UnitId::new(0, 1),
            unit_ids::COMMAND_CENTER,
            TeamId(0),
            t0_pos,
            4_000,
            4_000,
            true,
            MoveDomain::Land,
        ),
        make_unit_snapshot(
            UnitId::new(1, 1),
            unit_ids::TANK,
            TeamId(0),
            Vec2Fx::from_ints(8, 6),
            350,
            350,
            false,
            MoveDomain::Land,
        ),
        // Team 1 spawned second (far west)
        make_unit_snapshot(
            UnitId::new(2, 1),
            unit_ids::COMMAND_CENTER,
            TeamId(1),
            t1_pos,
            4_000,
            4_000,
            true,
            MoveDomain::Land,
        ),
        // Team 2 spawned third (nearest neighbor to Team 3!)
        make_unit_snapshot(
            UnitId::new(3, 1),
            unit_ids::COMMAND_CENTER,
            TeamId(2),
            t2_pos,
            4_000,
            4_000,
            true,
            MoveDomain::Land,
        ),
        make_unit_snapshot(
            UnitId::new(4, 1),
            unit_ids::TANK,
            TeamId(2),
            Vec2Fx::from_ints(44, 52),
            350,
            350,
            false,
            MoveDomain::Land,
        ),
        // Team 3 own base + 12 combat tanks ready for assault wave
        make_unit_snapshot(
            UnitId::new(5, 1),
            unit_ids::COMMAND_CENTER,
            TeamId(3),
            t3_base,
            4_000,
            4_000,
            true,
            MoveDomain::Land,
        ),
    ];
    for idx in 0_u32..12 {
        let dx = i16::try_from(idx % 4).unwrap_or(0);
        units.push(make_unit_snapshot(
            UnitId::new(10 + idx, 1),
            unit_ids::TANK,
            TeamId(3),
            Vec2Fx::from_ints(50 + dx, 50),
            350,
            350,
            false,
            MoveDomain::Land,
        ));
    }

    let mut snap = make_minimal_snapshot(Tick(2_400), 4_000, units);
    // Add teams 2 & 3 entries
    for team_idx in 2_u8..4 {
        snap.teams.push(rw_sim::TeamSnapshot {
            team: TeamId(team_idx),
            credits: 4_000,
            income_per_sec: 18,
            unit_count: 13,
            structure_count: 1,
            directive: rw_sim::AiDirective::default(),
        });
        snap.fog.push(TeamFogSnapshot {
            team: TeamId(team_idx),
            reveal_all: true,
            explicit_reveal_all: false,
            fog_mode: rw_types::FogMode::None,
            explored: Vec::new(),
            visible: Vec::new(),
            radar: Vec::new(),
            stealth_detect: Vec::new(),
            remembered_structures: Vec::new(),
        });
    }

    // 1. TeamPerception MUST sort visible_enemies nearest-first relative to Team 3, NOT Team 0 first!
    let perception = TeamPerception::from_snapshot(&snap, TeamId(3), &registry, None);
    assert!(
        !perception.visible_enemies.is_empty(),
        "visible enemies must be populated"
    );
    assert_eq!(
        perception.visible_enemies[0].team,
        TeamId(2),
        "TeamPerception must sort nearest visible enemy (Team 2) first, not arena-order Team 0!"
    );

    // 2. Loop 3 Grand Strategy MUST set attack_sector to Team 2's nearby base, NOT overwrite with
    //    the last arena-order enemy or Team 0!
    let mut cmdr = AiCommander::new(TeamId(3), PlayerId(3)).with_difficulty(AiDifficulty::Hard);
    let strat_cmds = cmdr.run_grand_strategy_loop(&snap, &registry);
    let attack_sector = strat_cmds.iter().find_map(|c| match c {
        SimCommand::AiDirectiveUpdate { directive, .. } => directive.attack_sector,
        _ => None,
    });
    let sector_world = attack_sector
        .expect("Loop 3 must select an attack_sector")
        .to_world_center(snap.tile_size);
    assert!(
        sector_world.distance(t2_pos) < sector_world.distance(t0_pos)
            && sector_world.distance(t2_pos) < sector_world.distance(t1_pos),
        "Loop 3 attack_sector ({sector_world:?}) must lock onto nearby Team 2 ({t2_pos:?}), not distant Team 0 ({t0_pos:?}) or Team 1 ({t1_pos:?})"
    );

    // 3. Loop 2 Tactics MUST send Team 3's assault wave toward nearby Team 2, NOT distant Team 0!
    let tactics_cmds = cmdr.run_tactics_loop(&snap, &registry);
    let attack_dest = tactics_cmds.iter().find_map(|c| match c {
        SimCommand::Player {
            command: PlayerCommand::AttackMove { destination, .. },
            ..
        }
        | SimCommand::MoveSquad { destination, .. } => Some(*destination),
        _ => None,
    });
    let dest = attack_dest.expect("Loop 2 must emit an attack movement order");
    assert!(
        dest.distance(t2_pos) < dest.distance(t0_pos),
        "Loop 2 squad destination ({dest:?}) must target nearby Team 2 ({t2_pos:?}) rather than distant Team 0 ({t0_pos:?})"
    );

    // 4. Mirror symmetry check: place Team 1 nearest to Team 0 while Team 2 is spawned AFTER Team 1
    //    and farther away -> verify Loop 3 doesn't overwrite `enemy_anchor` with the last enemy (Team 2)!
    let mut cmdr0 = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
    let mut snap_mirror = snap.clone();
    // Move Team 1 right next to Team 0 at (14, 10); Team 2 & Team 3 remain far at (42, 52)/(54, 54).
    for u in &mut snap_mirror.units {
        if u.team == TeamId(1) {
            u.pos = Vec2Fx::from_ints(14, 10);
        }
    }
    let strat0 = cmdr0.run_grand_strategy_loop(&snap_mirror, &registry);
    let sector0 = strat0
        .iter()
        .find_map(|c| match c {
            SimCommand::AiDirectiveUpdate { directive, .. } => directive.attack_sector,
            _ => None,
        })
        .expect("Team 0 Loop 3 must emit attack_sector")
        .to_world_center(snap_mirror.tile_size);
    assert!(
        sector0.distance(Vec2Fx::from_ints(14, 10)) < sector0.distance(t3_base),
        "Loop 3 must NOT overwrite enemy_anchor with last arena enemy Team 3; expected nearby Team 1 ({sector0:?})"
    );
}

#[expect(clippy::expect_used, reason = "test fixture registry builder")]
fn with_modded_stealth_recon(
    base: BakedRegistry,
    template_id: UnitTypeId,
) -> (Arc<BakedRegistry>, UnitTypeId) {
    let mut units = base.units;
    let next_id = UnitTypeId(
        units
            .iter()
            .map(|u| u.id.0)
            .max()
            .unwrap_or(0)
            .saturating_add(1),
    );
    let mut proto = units
        .iter()
        .find(|u| u.id == template_id)
        .cloned()
        .expect("template unit proto");
    proto.id = next_id;
    proto.code_name = String::from("mod:stealth_recon");
    proto.display_name = String::from("Stealth Recon (Modded)");
    proto.traits.is_stealth = Some(true);
    units.push(proto);
    let baked = BakedRegistry::bake(base.mods, units, base.weapons, base.abilities)
        .expect("bake modded stealth registry");
    (Arc::new(baked), next_id)
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies submerged direct sight, radar exclusion, FogMode::None, and SandboxRevealFog together"
)]
fn fow_ai_sees_submerged_sub_in_normal_sight_and_honors_reveal_all() {
    let repo_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let pack = rw_modding::ModLoader::new()
        .load_directory(&repo_root.join("mods"))
        .expect("load mods/core");
    let ids = pack.unit_ids_by_name;
    // Core `core:spy_drone` has `stealth = false`; inject a modded cloaked unit
    // (`is_stealth = true`) to verify `TeamPerception`'s strict stealth-detection gate!
    let (registry, modded_stealth_id) =
        with_modded_stealth_recon(pack.registry, ids["core:spy_drone"]);

    // 1. Live FogMode::Los world: submerged sub inside a normal unit's direct sight (NO detector!)
    //    MUST be visible in `TeamPerception` (matching `FogOfWar::unit_visibility`), whereas a
    //    submerged sub outside sight (even inside Watch Tower radar!) MUST stay hidden!
    let map = MapData::new(64, 64, TerrainKind::DeepWater);
    let mut cfg = MatchConfig::default_skirmish(6101, "sub_sight_test");
    cfg.elevation_tactics = true;
    cfg.set_fog_mode(rw_types::FogMode::Los);
    let mut world = SimWorld::with_world(map.clone(), Arc::clone(&registry), 6101, 2, cfg);

    // Team 0 Gunboat (no stealth detector!) at (10, 10) + Watch Tower at (10, 40) (sight=34, radar=42).
    let _ = world.spawn_unit(TeamId(0), ids["core:gunboat"], Vec2Fx::from_ints(10, 10));
    let _ = world.spawn_unit(
        TeamId(0),
        ids["core:watch_tower_t1"],
        Vec2Fx::from_ints(10, 40),
    );
    let near_sub = world
        .spawn_unit(TeamId(1), ids["core:heavy_sub"], Vec2Fx::from_ints(14, 10))
        .expect("spawn near sub");
    // Place radar-ring sub at (48, 40) (dist 38: outside 34t direct sight, inside 42t radar ring).
    let radar_sub = world
        .spawn_unit(TeamId(1), ids["core:heavy_sub"], Vec2Fx::from_ints(48, 40))
        .expect("spawn radar-ring sub");
    for _ in 0..8 {
        let _ = world.step(&[]);
    }

    let snap = world.snapshot();
    assert!(
        snap.units
            .iter()
            .find(|u| u.id == near_sub)
            .is_some_and(|u| u.is_submerged),
        "heavy_sub must start submerged"
    );
    assert!(
        snap.units
            .iter()
            .find(|u| u.id == radar_sub)
            .is_some_and(|u| u.is_submerged),
        "radar-ring heavy_sub must start submerged"
    );
    let perception = TeamPerception::from_snapshot(&snap, TeamId(0), &registry, None);
    assert!(perception.fog_active);
    assert!(
        perception.visible_enemies.iter().any(|u| u.id == near_sub),
        "AI MUST see submerged submarine inside normal direct sight without stealth_detect!"
    );
    assert!(
        !perception.visible_enemies.iter().any(|u| u.id == radar_sub),
        "submerged sub outside sight must NOT be directly visible"
    );
    assert!(
        perception.radar_blips.is_empty(),
        "submerged sub inside surface Watch Tower radar must NOT emit a radar blip: {:?}",
        perception.radar_blips
    );

    // 2. `FogMode::None` (`reveal_all == true`): AI MUST NOT be fog-blind!
    let mut cfg_none = MatchConfig::default_skirmish(6102, "no_fog_test");
    cfg_none.set_fog_mode(rw_types::FogMode::None);
    let mut world_none = SimWorld::with_world(
        MapData::flat_industrial(64, 64),
        Arc::clone(&registry),
        6102,
        2,
        cfg_none,
    );
    let _ = world_none.spawn_unit(TeamId(0), ids["core:tank"], Vec2Fx::from_ints(6, 6));
    let far_tank = world_none
        .spawn_unit(TeamId(1), ids["core:tank"], Vec2Fx::from_ints(56, 56))
        .expect("spawn far tank");
    // A completed stock tower beside the cloaked unit must not let the AI
    // reconstruct detection from the optional range in its unit profile.
    world_none
        .spawn_unit(
            TeamId(0),
            ids["core:watch_tower_t1"],
            Vec2Fx::from_ints(54, 54),
        )
        .unwrap();
    let far_stealth = world_none
        .spawn_unit(TeamId(1), modded_stealth_id, Vec2Fx::from_ints(56, 54))
        .expect("spawn far modded stealth");
    for _ in 0..8 {
        let _ = world_none.step(&[]);
    }
    let snap_none = world_none.snapshot();
    let perc_none = TeamPerception::from_snapshot(&snap_none, TeamId(0), &registry, None);
    assert!(
        !perc_none.fog_active,
        "FogMode::None must mark TeamPerception.fog_active = false"
    );
    assert_eq!(perc_none.explored_pct, 100);
    assert_eq!(perc_none.unexplored_sectors.len(), 0);
    assert!(
        perc_none.visible_enemies.iter().any(|u| u.id == far_tank),
        "AI MUST see distant non-stealth enemy in FogMode::None!"
    );
    assert!(
        !perc_none
            .visible_enemies
            .iter()
            .any(|u| u.id == far_stealth),
        "FogMode::None must still gate cloaked stealth units behind stealth_detect!"
    );

    // 3. `SandboxRevealFog` (`set_reveal_all(TeamId(0), true)` in `FogMode::Los`): reveals ALL!
    let mut cfg_sbx = MatchConfig::default_skirmish(6103, "sandbox_reveal_test");
    cfg_sbx.set_fog_mode(rw_types::FogMode::Los);
    let mut world_sbx = SimWorld::with_world(
        MapData::flat_industrial(64, 64),
        Arc::clone(&registry),
        6103,
        2,
        cfg_sbx,
    );
    let _ = world_sbx.spawn_unit(TeamId(0), ids["core:tank"], Vec2Fx::from_ints(6, 6));
    let far_sbx_tank = world_sbx
        .spawn_unit(TeamId(1), ids["core:tank"], Vec2Fx::from_ints(56, 56))
        .expect("spawn far tank");
    let far_sbx_stealth = world_sbx
        .spawn_unit(TeamId(1), modded_stealth_id, Vec2Fx::from_ints(56, 54))
        .expect("spawn far stealth");
    let _ = world_sbx.step(&[SimCommand::SandboxRevealFog {
        team: TeamId(0),
        enabled: true,
    }]);
    let snap_sbx = world_sbx.snapshot();
    let perc_sbx = TeamPerception::from_snapshot(&snap_sbx, TeamId(0), &registry, None);
    assert!(!perc_sbx.fog_active);
    assert!(
        perc_sbx
            .visible_enemies
            .iter()
            .any(|u| u.id == far_sbx_tank)
    );
    assert!(
        perc_sbx
            .visible_enemies
            .iter()
            .any(|u| u.id == far_sbx_stealth),
        "SandboxRevealFog must reveal even cloaked units!"
    );
}

#[test]
fn fow_ai_perceives_watch_tower_radar_blips_and_never_expands_to_unexplored_nodes() {
    let repo_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let pack = rw_modding::ModLoader::new()
        .load_directory(&repo_root.join("mods"))
        .expect("load mods/core");
    let ids = pack.unit_ids_by_name;
    let (registry, modded_stealth_id) =
        with_modded_stealth_recon(pack.registry, ids["core:spy_drone"]);

    // Part A: Watch Tower radar blips populate `TeamPerception.radar_blips` (excluding stealth/sub)
    // and feed AI Loops 1/2/3 cleanly!
    let mut map = MapData::flat_industrial(64, 64);
    // Resource node at (34, 8): distance 26 from (8, 8) — strictly UNEXPLORED under CC sight (20),
    // well inside the old cheated 38-tile radius!
    let unexplored_node = TilePos::new(34, 8);
    let _ = map.set_tile(unexplored_node, TerrainKind::ResourceNode);

    let mut cfg = MatchConfig::default_skirmish(6110, "radar_and_zero_cheat_exp");
    cfg.elevation_tactics = true;
    cfg.set_fog_mode(rw_types::FogMode::Los);
    cfg.starting_credits = 5_000;
    let mut world = SimWorld::with_world(map.clone(), Arc::clone(&registry), 6110, 2, cfg);

    let _ = world.spawn_unit(
        TeamId(0),
        ids["core:command_center"],
        Vec2Fx::from_ints(8, 8),
    );
    let _ = world.spawn_unit(TeamId(0), ids["core:builder"], Vec2Fx::from_ints(10, 8));
    let _ = world.spawn_unit(
        TeamId(0),
        ids["core:watch_tower_t1"],
        Vec2Fx::from_ints(10, 48),
    );
    // Enemy surface tank + air gunship inside Watch Tower radar (dist 38 < 42 radar, > 34 sight, > 22 detect)
    // PLUS a cloaked modded stealth unit at the same distance (must NOT produce a radar blip!).
    let _ = world.spawn_unit(TeamId(1), ids["core:tank"], Vec2Fx::from_ints(48, 48));
    let _ = world.spawn_unit(TeamId(1), ids["core:gunship"], Vec2Fx::from_ints(48, 50));
    let _ = world.spawn_unit(TeamId(1), modded_stealth_id, Vec2Fx::from_ints(48, 46));
    for _ in 0..8 {
        let _ = world.step(&[]);
    }

    let snap = world.snapshot();
    // Confirm (34, 8) is strictly UNEXPLORED for Team 0!
    assert!(!fog_tile_bit(
        &snap.fog[0].explored,
        snap.map_width,
        snap.map_height,
        unexplored_node
    ));

    let perc = TeamPerception::from_snapshot(&snap, TeamId(0), &registry, None);
    assert!(
        perc.visible_enemies.is_empty(),
        "enemies at dist 38 from Watch Tower (sight=34) must NOT be directly visible: {:?}",
        perc.visible_enemies
    );
    assert_eq!(
        perc.radar_blips.len(),
        2,
        "Watch Tower MUST surface exactly 2 unidentified radar blips (tank + gunship, excluding cloaked unit): {:?}",
        perc.radar_blips
    );
    assert!(
        perc.radar_blips
            .iter()
            .any(|b| b.domain == MoveDomain::Land)
    );
    assert!(perc.radar_blips.iter().any(|b| b.domain == MoveDomain::Air));

    // Part B: Verify ZERO-CHEAT expansion across ALL 6 difficulties — NEVER dispatch a builder
    // to build an extractor on pitch-black Unexplored resource node `(34, 8)`!
    for diff in AiDifficulty::ALL {
        let mut cmdr = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(diff);
        let eco_cmds =
            cmdr.run_economy_loop_with_map(&snap, &registry, &map.resource_nodes, Some(&map));
        assert!(
            !eco_cmds.iter().any(|c| matches!(
                c,
                SimCommand::Player {
                    command: PlayerCommand::BuildStructure { tile, .. },
                    ..
                } if *tile == unexplored_node
            )),
            "[{diff:?}] CHEAT DETECTED: dispatched builder to UNEXPLORED resource node {unexplored_node:?}: {eco_cmds:?}"
        );
    }

    // Part C: Once `(34, 8)` IS legitimately explored, AiCommander CAN build an extractor there!
    let mut snap_explored = snap;
    set_fog_rect(&mut snap_explored.fog[0].explored, 64, 32..=36, 6..=10);
    set_fog_rect(&mut snap_explored.fog[0].visible, 64, 32..=36, 6..=10);
    let mut cmdr_fair =
        AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
    let fair_cmds = cmdr_fair.run_economy_loop_with_map(
        &snap_explored,
        &registry,
        &map.resource_nodes,
        Some(&map),
    );
    assert!(
        fair_cmds.iter().any(|c| matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::BuildStructure { tile, .. },
                ..
            } if *tile == unexplored_node
        )),
        "once resource node {unexplored_node:?} is explored, AiCommander must legally claim it: {fair_cmds:?}"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies self-nuke prevention around own/allied CC, high-value friendly army guard, and farthest-from-base tie-breaking"
)]
fn w14_p0_ai_commander_never_nukes_own_base_or_high_value_friendly_army_and_breaks_ties_farthest() {
    let registry = default_cyberpunk_registry();

    // Case A (#341 #3 repro): 4 enemy tanks attacking 3.35 tiles from AI's own Command Center.
    // Must NEVER launch a nuke on top of its own base!
    let mut silo = make_unit_snapshot(
        UnitId::new(2, 0),
        unit_ids::NUKE_SILO,
        TeamId(0),
        Vec2Fx::from_ints(16, 20),
        2_000,
        2_000,
        true,
        MoveDomain::Land,
    );
    silo.stored_nukes = 1;
    let home_attack_snap = make_minimal_snapshot(
        Tick(2_400),
        5_000,
        vec![
            make_unit_snapshot(
                UnitId::new(1, 0),
                unit_ids::COMMAND_CENTER,
                TeamId(0),
                Vec2Fx::from_ints(20, 20),
                3_000,
                3_000,
                true,
                MoveDomain::Land,
            ),
            silo.clone(),
            make_unit_snapshot(
                UnitId::new(10, 0),
                unit_ids::TANK,
                TeamId(1),
                Vec2Fx::from_ints(22, 23),
                420,
                420,
                false,
                MoveDomain::Land,
            ),
            make_unit_snapshot(
                UnitId::new(11, 0),
                unit_ids::TANK,
                TeamId(1),
                Vec2Fx::from_ints(21, 23),
                420,
                420,
                false,
                MoveDomain::Land,
            ),
            make_unit_snapshot(
                UnitId::new(12, 0),
                unit_ids::TANK,
                TeamId(1),
                Vec2Fx::from_ints(22, 22),
                420,
                420,
                false,
                MoveDomain::Land,
            ),
            make_unit_snapshot(
                UnitId::new(13, 0),
                unit_ids::TANK,
                TeamId(1),
                Vec2Fx::from_ints(23, 22),
                420,
                420,
                false,
                MoveDomain::Land,
            ),
        ],
    );

    let mut ai = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
    let out = ai.run_tactics_loop(&home_attack_snap, &registry);
    assert!(
        !out.iter().any(|c| matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::LaunchNuke { .. },
                ..
            }
        )),
        "AiCommander must NEVER nuke enemies attacking within 18t of own CC: {out:?}"
    );

    // Case B: Two equal-score enemy clusters both >= 18t from base:
    // Near cluster at (30, 10) (~22t from CC at (8, 8)) vs Far cluster at (58, 58) (~71t).
    // Score ties MUST break by FARTHEST distance from base_world!
    let mut far_silo = make_unit_snapshot(
        UnitId::new(2, 0),
        unit_ids::NUKE_SILO,
        TeamId(0),
        Vec2Fx::from_ints(10, 8),
        2_000,
        2_000,
        true,
        MoveDomain::Land,
    );
    far_silo.stored_nukes = 1;
    let tie_snap = make_minimal_snapshot(
        Tick(2_400),
        5_000,
        vec![
            make_unit_snapshot(
                UnitId::new(1, 0),
                unit_ids::COMMAND_CENTER,
                TeamId(0),
                Vec2Fx::from_ints(8, 8),
                3_000,
                3_000,
                true,
                MoveDomain::Land,
            ),
            far_silo.clone(),
            // Cluster 1 (nearer, ~22t from (8,8), 3 tanks)
            make_unit_snapshot(
                UnitId::new(20, 0),
                unit_ids::TANK,
                TeamId(1),
                Vec2Fx::from_ints(30, 10),
                420,
                420,
                false,
                MoveDomain::Land,
            ),
            make_unit_snapshot(
                UnitId::new(21, 0),
                unit_ids::TANK,
                TeamId(1),
                Vec2Fx::from_ints(31, 10),
                420,
                420,
                false,
                MoveDomain::Land,
            ),
            make_unit_snapshot(
                UnitId::new(22, 0),
                unit_ids::TANK,
                TeamId(1),
                Vec2Fx::from_ints(32, 10),
                420,
                420,
                false,
                MoveDomain::Land,
            ),
            // Cluster 2 (farther, ~71t from (8,8), 3 tanks -> identical cluster_score!)
            make_unit_snapshot(
                UnitId::new(30, 0),
                unit_ids::TANK,
                TeamId(1),
                Vec2Fx::from_ints(58, 58),
                420,
                420,
                false,
                MoveDomain::Land,
            ),
            make_unit_snapshot(
                UnitId::new(31, 0),
                unit_ids::TANK,
                TeamId(1),
                Vec2Fx::from_ints(59, 58),
                420,
                420,
                false,
                MoveDomain::Land,
            ),
            make_unit_snapshot(
                UnitId::new(32, 0),
                unit_ids::TANK,
                TeamId(1),
                Vec2Fx::from_ints(60, 58),
                420,
                420,
                false,
                MoveDomain::Land,
            ),
        ],
    );
    let mut tie_ai = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
    let tie_out = tie_ai.run_tactics_loop(&tie_snap, &registry);
    let launched_target = tie_out.iter().find_map(|c| match c {
        SimCommand::Player {
            command: PlayerCommand::LaunchNuke { target, .. },
            ..
        } => Some(*target),
        _ => None,
    });
    assert!(
        launched_target.is_some_and(|t| t.x >= Fixed::from_int(55) && t.y >= Fixed::from_int(55)),
        "expected equal-score nuke tie to break FARTHEST from base_world (~58,58), got {launched_target:?}"
    );

    // Case C: High-value friendly mobile army cluster exceeding enemy value in blast zone -> NO nuke!
    let mut army_units = vec![
        make_unit_snapshot(
            UnitId::new(1, 0),
            unit_ids::COMMAND_CENTER,
            TeamId(0),
            Vec2Fx::from_ints(8, 8),
            3_000,
            3_000,
            true,
            MoveDomain::Land,
        ),
        far_silo,
        make_unit_snapshot(
            UnitId::new(40, 0),
            unit_ids::TANK,
            TeamId(1),
            Vec2Fx::from_ints(50, 50),
            420,
            420,
            false,
            MoveDomain::Land,
        ),
        make_unit_snapshot(
            UnitId::new(41, 0),
            unit_ids::TANK,
            TeamId(1),
            Vec2Fx::from_ints(51, 50),
            420,
            420,
            false,
            MoveDomain::Land,
        ),
        make_unit_snapshot(
            UnitId::new(42, 0),
            unit_ids::TANK,
            TeamId(1),
            Vec2Fx::from_ints(52, 50),
            420,
            420,
            false,
            MoveDomain::Land,
        ),
    ];
    // Put 5 friendly heavy tanks right on top of the 3 enemy tanks at (50, 50).
    for i in 0_u32..5 {
        army_units.push(make_unit_snapshot(
            UnitId::new(60 + i, 0),
            unit_ids::TANK,
            TeamId(0),
            Vec2Fx::from_ints(50 + i16::try_from(i).unwrap_or(0), 51),
            420,
            420,
            false,
            MoveDomain::Land,
        ));
    }
    let army_snap = make_minimal_snapshot(Tick(2_400), 5_000, army_units);
    let mut army_ai = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
    let army_out = army_ai.run_tactics_loop(&army_snap, &registry);
    assert!(
        !army_out.iter().any(|c| matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::LaunchNuke { .. },
                ..
            }
        )),
        "must NEVER nuke a target where friendly mobile army value exceeds enemy value: {army_out:?}"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies 2v2 allied AiCommander strict PlayerId unit ownership across Loops 1 and 2"
)]
fn w14_p1_allied_2v2_ai_commander_never_hijacks_human_ally_or_sibling_ai_units() {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let pack = ModLoader::new()
        .load_directory(&repo_root.join("mods"))
        .expect("load mods/core");
    let registry = Arc::new(pack.registry);
    let ids = &pack.unit_ids_by_name;

    // 2v2 setup: PlayerId(0) Human + PlayerId(1) Ai on TeamId(0); PlayerId(2) + PlayerId(3) on TeamId(1).
    let mut cfg = MatchConfig::default_skirmish(7_001, "w14_2v2_ownership");
    cfg.set_fog_mode(rw_types::FogMode::None);
    cfg.starting_credits = 20_000;
    cfg.players = vec![
        rw_types::PlayerSlot {
            id: PlayerId(0),
            team: TeamId(0),
            name: String::from("Human"),
            control: rw_types::PlayerControl::Human,
            color_index: 0,
        },
        rw_types::PlayerSlot {
            id: PlayerId(1),
            team: TeamId(0),
            name: String::from("AllyAI"),
            control: rw_types::PlayerControl::Ai,
            color_index: 1,
        },
        rw_types::PlayerSlot {
            id: PlayerId(2),
            team: TeamId(1),
            name: String::from("Enemy1"),
            control: rw_types::PlayerControl::Ai,
            color_index: 2,
        },
        rw_types::PlayerSlot {
            id: PlayerId(3),
            team: TeamId(1),
            name: String::from("Enemy2"),
            control: rw_types::PlayerControl::Ai,
            color_index: 3,
        },
    ];

    let mut map = MapData::flat_industrial(64, 64);
    let _ = map.set_tile(TilePos::new(14, 14), TerrainKind::ResourceNode);
    let _ = map.set_tile(TilePos::new(48, 48), TerrainKind::ResourceNode);
    let mut world = SimWorld::with_world(map.clone(), Arc::clone(&registry), 7_001, 2, cfg);

    // Spawn Human PlayerId(0) base, builder, factory, tanks, silo, and dropship on TeamId(0).
    let human_cc = world
        .spawn_unit_for_player(
            PlayerId(0),
            ids["core:command_center"],
            Vec2Fx::from_ints(10, 10),
        )
        .expect("human cc");
    let human_builder = world
        .spawn_unit_for_player(PlayerId(0), ids["core:builder"], Vec2Fx::from_ints(12, 10))
        .expect("human builder");
    let human_fac = world
        .spawn_unit_for_player(
            PlayerId(0),
            ids["core:land_factory_t1"],
            Vec2Fx::from_ints(16, 10),
        )
        .expect("human factory");
    let human_tank1 = world
        .spawn_unit_for_player(PlayerId(0), ids["core:tank"], Vec2Fx::from_ints(18, 12))
        .expect("human tank 1");
    let human_tank2 = world
        .spawn_unit_for_player(PlayerId(0), ids["core:tank"], Vec2Fx::from_ints(19, 12))
        .expect("human tank 2");
    let human_units = [human_cc, human_builder, human_fac, human_tank1, human_tank2];

    // Spawn enemies on TeamId(1) far away.
    let _ = world.spawn_unit_for_player(
        PlayerId(2),
        ids["core:command_center"],
        Vec2Fx::from_ints(54, 54),
    );
    let _ = world.spawn_unit_for_player(PlayerId(2), ids["core:tank"], Vec2Fx::from_ints(50, 50));

    for _ in 0..5 {
        let _ = world.step(&[]);
    }
    let snap_zero_ai_units = world.snapshot();

    // Helper verifying NO command ever targets any unit in `forbidden_ids`.
    let assert_no_hijack = |cmds: &[SimCommand], forbidden: &[UnitId], context: &str| {
        for cmd in cmds {
            match cmd {
                SimCommand::MoveSquad { units, .. } | SimCommand::RefineRoute { units, .. } => {
                    for u in units {
                        assert!(
                            !forbidden.contains(u),
                            "[{context}] hijacked ally unit {u:?} in {cmd:?}"
                        );
                    }
                }
                SimCommand::UpgradeStructure { structure, .. } => {
                    assert!(
                        !forbidden.contains(structure),
                        "[{context}] hijacked ally structure {structure:?} in {cmd:?}"
                    );
                }
                SimCommand::Player { command, .. } => match command {
                    PlayerCommand::BuildStructure { builders, .. }
                    | PlayerCommand::Reclaim { builders, .. } => {
                        for u in builders {
                            assert!(
                                !forbidden.contains(u),
                                "[{context}] hijacked ally builder {u:?} in {cmd:?}"
                            );
                        }
                    }
                    PlayerCommand::QueueProduction { factory, .. } => {
                        assert!(
                            !forbidden.contains(factory),
                            "[{context}] hijacked ally factory {factory:?} in {cmd:?}"
                        );
                    }
                    PlayerCommand::Move { units, .. }
                    | PlayerCommand::AttackMove { units, .. }
                    | PlayerCommand::AttackTarget { units, .. }
                    | PlayerCommand::Guard { units, .. }
                    | PlayerCommand::UseAbility { units, .. } => {
                        for u in units {
                            assert!(
                                !forbidden.contains(u),
                                "[{context}] hijacked ally unit {u:?} in {cmd:?}"
                            );
                        }
                    }
                    PlayerCommand::LaunchNuke { silo, .. }
                    | PlayerCommand::QueueNukeMissile { silo, .. } => {
                        assert!(
                            !forbidden.contains(silo),
                            "[{context}] hijacked ally silo {silo:?} in {cmd:?}"
                        );
                    }
                    PlayerCommand::QueueAntiNuke { launcher, .. } => {
                        assert!(
                            !forbidden.contains(launcher),
                            "[{context}] hijacked ally anti-nuke {launcher:?} in {cmd:?}"
                        );
                    }
                    PlayerCommand::LoadTransport {
                        transport,
                        passengers,
                    } => {
                        assert!(
                            !forbidden.contains(transport),
                            "[{context}] hijacked transport"
                        );
                        for p in passengers {
                            assert!(!forbidden.contains(p), "[{context}] hijacked passenger");
                        }
                    }
                    PlayerCommand::UnloadTransport { transport, .. } => {
                        assert!(
                            !forbidden.contains(transport),
                            "[{context}] hijacked transport"
                        );
                    }
                    _ => {}
                },
                _ => {}
            }
        }
    };

    // Part A: PlayerId(1) owns 0 units -> MUST emit ZERO unit/structure commands!
    let mut ally_ai_empty =
        AiCommander::new(TeamId(0), PlayerId(1)).with_difficulty(AiDifficulty::Hard);
    let eco_empty = ally_ai_empty.run_economy_loop_with_map(
        &snap_zero_ai_units,
        &registry,
        &map.resource_nodes,
        Some(&map),
    );
    let tac_empty =
        ally_ai_empty.run_tactics_loop_with_map(&snap_zero_ai_units, &registry, Some(&map));
    assert!(
        eco_empty.is_empty(),
        "allied AI owning 0 units emitted economy commands: {eco_empty:?}"
    );
    assert!(
        tac_empty.is_empty(),
        "allied AI owning 0 units emitted tactics commands: {tac_empty:?}"
    );

    // Part B: Give PlayerId(1) its own separate base & army on TeamId(0).
    // PlayerId(1) commands ONLY its own units and NEVER touches PlayerId(0)'s units!
    let _ai_cc = world
        .spawn_unit_for_player(
            PlayerId(1),
            ids["core:command_center"],
            Vec2Fx::from_ints(10, 30),
        )
        .expect("ai cc");
    let _ai_builder = world
        .spawn_unit_for_player(PlayerId(1), ids["core:builder"], Vec2Fx::from_ints(12, 30))
        .expect("ai builder");
    let _ai_fac = world
        .spawn_unit_for_player(
            PlayerId(1),
            ids["core:land_factory_t1"],
            Vec2Fx::from_ints(16, 30),
        )
        .expect("ai factory");
    for offset in 0..5_i16 {
        let _ = world.spawn_unit_for_player(
            PlayerId(1),
            ids["core:tank"],
            Vec2Fx::from_ints(18 + offset, 32),
        );
    }
    let _ = world.step(&[]);
    let snap_both_owned = world.snapshot();

    let mut ally_ai = AiCommander::new(TeamId(0), PlayerId(1)).with_difficulty(AiDifficulty::Hard);
    let eco = ally_ai.run_economy_loop_with_map(
        &snap_both_owned,
        &registry,
        &map.resource_nodes,
        Some(&map),
    );
    let tac = ally_ai.run_tactics_loop_with_map(&snap_both_owned, &registry, Some(&map));
    assert!(
        !eco.is_empty(),
        "allied AI with its own base should emit economy commands for its own units"
    );
    assert!(
        !tac.is_empty(),
        "allied AI with its own army should emit tactics commands for its own units"
    );
    assert_no_hijack(&eco, &human_units, "eco");
    assert_no_hijack(&tac, &human_units, "tac");
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies unit_cap_per_team treasury protection, AcidSwamp/Bridge placement rejection, and HQ base anchoring"
)]
fn w14_p1_ai_commander_respects_unit_cap_rejects_acid_swamp_and_bridge_and_anchors_on_hq() {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let pack = ModLoader::new()
        .load_directory(&repo_root.join("mods"))
        .expect("load mods/core");
    let registry = Arc::new(pack.registry);
    let ids = &pack.unit_ids_by_name;

    // Part A: `unit_cap_per_team = 3` with 3 live mobile units -> ZERO QueueProduction, ZERO treasury drain!
    let map = MapData::flat_industrial(64, 64);
    let build_capped_world = |cap: u32, extra_factory: bool| -> SimWorld {
        let mut cfg = MatchConfig::default_skirmish(7_002, "w14_unit_cap");
        cfg.set_fog_mode(rw_types::FogMode::None);
        cfg.unit_cap_per_team = cap;
        cfg.starting_credits = 10_000;
        let mut w = SimWorld::with_world(map.clone(), Arc::clone(&registry), 7_002, 2, cfg);
        let _ = w.spawn_unit(
            TeamId(0),
            ids["core:command_center"],
            Vec2Fx::from_ints(10, 10),
        );
        let _ = w.spawn_unit(
            TeamId(0),
            ids["core:land_factory_t1"],
            Vec2Fx::from_ints(16, 10),
        );
        if extra_factory {
            let _ = w.spawn_unit(
                TeamId(0),
                ids["core:land_factory_t1"],
                Vec2Fx::from_ints(16, 16),
            );
        }
        let _ = w.spawn_unit(TeamId(0), ids["core:tank"], Vec2Fx::from_ints(20, 10));
        let _ = w.spawn_unit(TeamId(0), ids["core:tank"], Vec2Fx::from_ints(22, 10));
        let _ = w.spawn_unit(TeamId(0), ids["core:tank"], Vec2Fx::from_ints(24, 10));
        let _ = w.spawn_unit(
            TeamId(1),
            ids["core:command_center"],
            Vec2Fx::from_ints(54, 54),
        );
        let _ = w.step(&[]);
        w
    };

    let mut ai = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Medium);
    let mut w_run = build_capped_world(3, false);
    let mut zero_cap = w_run.snapshot();
    zero_cap.unit_cap_per_team = 0;
    let mut legacy_ai = AiCommander::new(TeamId(0), PlayerId(0));
    let commands = legacy_ai.run_economy_loop_with_map(&zero_cap, &registry, &[], Some(&map));
    assert!(!commands.iter().any(|c| matches!(
        c,
        SimCommand::Player {
            command: PlayerCommand::QueueProduction { .. },
            ..
        }
    )));
    let credits_before = w_run.team_credits(TeamId(0));
    for sweep in 0..10 {
        let snap = w_run.snapshot();
        assert_eq!(snap.unit_cap_per_team, 3);
        let out = ai.run_economy_loop_with_map(&snap, &registry, &[], Some(&map));
        assert!(
            !out.iter().any(|c| matches!(
                c,
                SimCommand::Player {
                    command: PlayerCommand::QueueProduction { .. },
                    ..
                }
            )),
            "sweep {sweep}: must NOT emit QueueProduction at unit_cap_per_team=3: {out:?}"
        );
        let _ = w_run.step(&out);
        for _ in 0..90 {
            let _ = w_run.step(&[]);
        }
    }
    assert!(
        w_run.team_credits(TeamId(0)) >= credits_before,
        "treasury must not drain at unit cap (before={credits_before}, after={})",
        w_run.team_credits(TeamId(0))
    );

    // Part A2: 1 slot below cap (`unit_cap = 4`, 3 live units, 2 completed factories) -> EXACTLY 1 queue!
    let mut world4 = build_capped_world(4, true);
    let snap4 = world4.snapshot();
    let mut ai4 = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
    let sweep1_out = ai4.run_economy_loop_with_map(&snap4, &registry, &[], Some(&map));
    let queued_sweep1 = sweep1_out
        .iter()
        .filter(|c| {
            matches!(
                c,
                SimCommand::Player {
                    command: PlayerCommand::QueueProduction { .. },
                    ..
                }
            )
        })
        .count();
    assert_eq!(
        queued_sweep1, 1,
        "P2AH-029: with 1 slot below cap (3/4), exactly 1 QueueProduction must be emitted, got {queued_sweep1}: {sweep1_out:?}"
    );
    let _ = world4.step(&sweep1_out);
    let snap4_after = world4.snapshot();
    let sweep2_out = ai4.run_economy_loop_with_map(&snap4_after, &registry, &[], Some(&map));
    assert!(
        !sweep2_out.iter().any(|c| matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::QueueProduction { .. },
                ..
            }
        )),
        "pending queued unit already fills 4/4 cap; sweep 2 must emit 0 QueueProduction: {sweep2_out:?}"
    );

    // Part B: Surround base with unbuildable hazards (DeepWater, MegastructureCliff, and
    // blocked Bridge tiles with `extra_move_cost == -1`) plus valid AcidSwamp / IndustrialFloor
    // outside. AiCommander MUST NEVER emit BuildStructure onto unbuildable terrain, and every
    // emitted placement MUST pass `SimWorld::can_place_structure_at` (including valid AcidSwamp
    // for land structures while rejecting blocked bridges / cliffs / deep water)!
    let mut hazard_map = MapData::flat_industrial(48, 48);
    hazard_map.extra_move_cost = vec![0; 48 * 48];
    for y in 6..=26 {
        for x in 6..=26 {
            let idx = y * 48 + x;
            match (x + y) % 3 {
                0 => hazard_map.tiles[idx] = TerrainKind::DeepWater,
                1 => hazard_map.tiles[idx] = TerrainKind::MegastructureCliff,
                _ => {
                    hazard_map.tiles[idx] = TerrainKind::Bridge;
                    hazard_map.extra_move_cost[idx] = -1;
                }
            }
        }
    }
    // Keep CC's own tile and a 1-tile land causeway to the south passable so the builder can
    // walk outside the unbuildable ring without fitting a 3x3 factory inside it, and place an
    // AcidSwamp band just south of the ring (valid for land structures per M01, invalid for naval).
    for y in 16..=26 {
        let idx = y * 48 + 16;
        hazard_map.tiles[idx] = TerrainKind::IndustrialFloor;
        hazard_map.extra_move_cost[idx] = 0;
    }
    for y in 27..=34 {
        for x in 10..=24 {
            hazard_map.tiles[y * 48 + x] = TerrainKind::AcidSwamp;
        }
    }
    let mut haz_cfg = MatchConfig::default_skirmish(7_003, "w14_hazard_terrain");
    haz_cfg.set_fog_mode(rw_types::FogMode::None);
    haz_cfg.starting_credits = 5_000;
    let mut haz_world =
        SimWorld::with_world(hazard_map.clone(), Arc::clone(&registry), 7_003, 2, haz_cfg);
    let _ = haz_world.spawn_unit(
        TeamId(0),
        ids["core:command_center"],
        Vec2Fx::from_ints(16, 16),
    );
    let _ = haz_world.spawn_unit(TeamId(0), ids["core:builder"], Vec2Fx::from_ints(16, 18));
    let _ = haz_world.spawn_unit(
        TeamId(1),
        ids["core:command_center"],
        Vec2Fx::from_ints(40, 40),
    );
    let _ = haz_world.step(&[]);
    let haz_snap = haz_world.snapshot();
    let mut haz_ai = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Medium);
    let haz_out = haz_ai.run_economy_loop_with_map(&haz_snap, &registry, &[], Some(&hazard_map));
    let mut saw_build = false;
    for cmd in &haz_out {
        if let SimCommand::Player {
            command:
                PlayerCommand::BuildStructure {
                    structure_type,
                    tile,
                    ..
                },
            ..
        } = cmd
        {
            saw_build = true;
            assert!(
                haz_world.can_place_structure_at(TeamId(0), *structure_type, *tile),
                "BuildStructure at {tile:?} must pass SimWorld::can_place_structure_at"
            );
            let proto = registry.unit(*structure_type).expect("structure proto");
            let fp = rw_sim::StructureLayout::for_unit(proto, false).construction(*tile);
            for cell in fp.tiles() {
                let terrain = hazard_map.tile_at(cell).expect("in-bounds tile");
                assert!(
                    !matches!(
                        terrain,
                        TerrainKind::DeepWater
                            | TerrainKind::MegastructureCliff
                            | TerrainKind::Bridge
                    ),
                    "BuildStructure footprint overlapped illegal hazard {terrain:?} at {cell:?}"
                );
            }
        }
    }
    assert!(
        saw_build,
        "expected a valid BuildStructure outside the hazard ring: {haz_out:?}"
    );

    // Part C: `choose_placement_tile` anchors on Command Center (`friendly_base_anchor`), NOT an
    // exposed forward turret appearing earlier in `snapshot.units`!
    let anchor_snap = make_minimal_snapshot(
        Tick(120),
        5_000,
        vec![
            // Forward turret appears FIRST in snapshot.units at (50, 50)!
            make_unit_snapshot(
                UnitId::new(1, 0),
                ids["core:turret_t1"],
                TeamId(0),
                Vec2Fx::from_ints(50, 50),
                500,
                500,
                true,
                MoveDomain::Land,
            ),
            // Command Center appears SECOND at (10, 10).
            make_unit_snapshot(
                UnitId::new(2, 0),
                ids["core:command_center"],
                TeamId(0),
                Vec2Fx::from_ints(10, 10),
                3_000,
                3_000,
                true,
                MoveDomain::Land,
            ),
            make_unit_snapshot(
                UnitId::new(3, 0),
                ids["core:builder"],
                TeamId(0),
                Vec2Fx::from_ints(12, 10),
                160,
                160,
                false,
                MoveDomain::Land,
            ),
        ],
    );
    let mut anchor_ai =
        AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Medium);
    let anchor_out = anchor_ai.run_economy_loop_with_map(&anchor_snap, &registry, &[], Some(&map));
    let built_tile = anchor_out.iter().find_map(|c| match c {
        SimCommand::Player {
            command: PlayerCommand::BuildStructure { tile, .. },
            ..
        } => Some(*tile),
        _ => None,
    });
    let tile = built_tile.expect("expected BuildStructure for first factory near CC");
    let dist_to_cc = (tile.x - 10).abs().max((tile.y - 10).abs());
    let dist_to_forward_turret = (tile.x - 50).abs().max((tile.y - 50).abs());
    assert!(
        dist_to_cc < dist_to_forward_turret && dist_to_cc <= 12,
        "new factory must anchor near CC (10,10), not forward turret (50,50); got {tile:?}"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies MicroAssist protection for has_active_order, HoldPosition, is_deployed, off-screen force_direct, and safe domain-compatible retreat anchor"
)]
fn w14_p1_micro_assist_respects_active_orders_hold_position_deployed_force_direct_and_safe_retreat()
{
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let pack = ModLoader::new()
        .load_directory(&repo_root.join("mods"))
        .expect("load mods/core");
    let registry = pack.registry;
    let ids = &pack.unit_ids_by_name;

    let cc_id = ids["core:command_center"];
    let turret_id = ids["core:turret_t1"];
    let shipyard_id = ids["core:sea_factory_t1"];
    let builder_id = ids["core:builder"];
    let builder_ship_id = ids["core:builder_ship"];
    let tank_id = ids["core:tank"];

    // Viewport covers [0..35, 0..35]. Units at (26, 28) are ON-SCREEN; units at (52, 52) are OFF-SCREEN.
    let viewport = Some(RectFx::from_corners(
        Vec2Fx::from_ints(0, 0),
        Vec2Fx::from_ints(35, 35),
    ));

    // Setup Advisor with an active `force_direct` order (OrderId(777)) for unit 13!
    let advisor = SmartPathAdvisor::new(true);
    let force_direct_oid = OrderId(777);
    let unit_force_direct = UnitId::new(13, 0);
    advisor.record_direct_override(SquadId(99), force_direct_oid, &[unit_force_direct]);
    let active_direct = advisor.active_force_direct_orders();
    assert!(
        active_direct.contains(&force_direct_oid),
        "SmartPathAdvisor::active_force_direct_orders must expose recorded force_direct OrderId"
    );

    let make_protected_snap = |tick: Tick, hp_builder: i32, hp_others: i32| {
        // 1. On-screen builder executing Reclaim (`has_active_order = true`, `active_order_id = None`).
        let mut onscreen_reclaiming = make_unit_snapshot(
            UnitId::new(10, 0),
            builder_id,
            TeamId(0),
            Vec2Fx::from_ints(26, 28),
            hp_builder,
            160,
            false,
            MoveDomain::Land,
        );
        onscreen_reclaiming.has_active_order = true;

        // 2. Off-screen fragile builder in explicit ambush/hold stances (`HoldFire`, `ReturnFire`).
        //    (Wave 15 made `HoldPosition` the default RW `onlyInRange` stance, so Loop 5 protects
        //    default `HoldPosition` units while strictly honoring `HoldFire` & `ReturnFire`!)
        let mut offscreen_hold = make_unit_snapshot(
            UnitId::new(11, 0),
            builder_id,
            TeamId(0),
            Vec2Fx::from_ints(52, 52),
            hp_builder,
            160,
            false,
            MoveDomain::Land,
        );
        offscreen_hold.stance = Stance::HoldFire;

        let mut offscreen_return_fire = make_unit_snapshot(
            UnitId::new(14, 0),
            builder_id,
            TeamId(0),
            Vec2Fx::from_ints(52, 54),
            hp_builder,
            160,
            false,
            MoveDomain::Land,
        );
        offscreen_return_fire.stance = Stance::ReturnFire;

        // 3. Off-screen damaged unit rooted in deployed siege mode (`is_deployed = true`).
        let mut offscreen_deployed = make_unit_snapshot(
            UnitId::new(12, 0),
            tank_id,
            TeamId(0),
            Vec2Fx::from_ints(53, 52),
            hp_others,
            400,
            false,
            MoveDomain::Land,
        );
        offscreen_deployed.is_deployed = true;

        // 4. Off-screen fragile builder executing explicit `force_direct` OrderId(777).
        let mut offscreen_direct = make_unit_snapshot(
            unit_force_direct,
            builder_id,
            TeamId(0),
            Vec2Fx::from_ints(54, 52),
            hp_builder,
            160,
            false,
            MoveDomain::Land,
        );
        offscreen_direct.active_order_id = Some(force_direct_oid);
        offscreen_direct.has_active_order = true;

        make_minimal_snapshot(
            tick,
            2_000,
            vec![
                make_unit_snapshot(
                    UnitId::new(1, 0),
                    cc_id,
                    TeamId(0),
                    Vec2Fx::from_ints(8, 8),
                    3_000,
                    3_000,
                    true,
                    MoveDomain::Land,
                ),
                onscreen_reclaiming,
                offscreen_hold,
                offscreen_return_fire,
                offscreen_deployed,
                offscreen_direct,
                make_unit_snapshot(
                    UnitId::new(90, 0),
                    tank_id,
                    TeamId(1),
                    Vec2Fx::from_ints(29, 28),
                    400,
                    400,
                    false,
                    MoveDomain::Land,
                ),
                make_unit_snapshot(
                    UnitId::new(91, 0),
                    tank_id,
                    TeamId(1),
                    Vec2Fx::from_ints(56, 52),
                    400,
                    400,
                    false,
                    MoveDomain::Land,
                ),
            ],
        )
    };

    let mut micro = MicroAssist::new(TeamId(0), true);
    micro.set_force_direct_orders(active_direct.iter().copied());

    // Baseline tick, then all 4 protected units take heavy damage.
    let _ = micro.evaluate(
        &make_protected_snap(Tick(30), 160, 400),
        &registry,
        viewport,
    );
    let actions = micro.evaluate(&make_protected_snap(Tick(90), 50, 90), &registry, viewport);
    assert!(
        actions.is_empty(),
        "MicroAssist MUST NEVER override on-screen active orders, HoldPosition, is_deployed, or off-screen force_direct: {actions:?}"
    );

    // Part E1: Retreat anchor MUST choose safe rear Command Center (8, 8), NEVER frontline turret
    // under fire at (29, 28) even when the turret appears FIRST in snapshot.units!
    let make_retreat_land_snap = |tick: Tick, hp: i32| {
        make_minimal_snapshot(
            tick,
            2_000,
            vec![
                // Frontline turret under fire listed FIRST!
                make_unit_snapshot(
                    UnitId::new(1, 0),
                    turret_id,
                    TeamId(0),
                    Vec2Fx::from_ints(29, 28),
                    500,
                    500,
                    true,
                    MoveDomain::Land,
                ),
                // Safe rear Command Center listed SECOND!
                make_unit_snapshot(
                    UnitId::new(2, 0),
                    cc_id,
                    TeamId(0),
                    Vec2Fx::from_ints(8, 8),
                    3_000,
                    3_000,
                    true,
                    MoveDomain::Land,
                ),
                // Idle fragile builder taking fire near the frontline turret.
                make_unit_snapshot(
                    UnitId::new(20, 0),
                    builder_id,
                    TeamId(0),
                    Vec2Fx::from_ints(27, 28),
                    hp,
                    160,
                    false,
                    MoveDomain::Land,
                ),
                // Enemy tank firing at the frontline.
                make_unit_snapshot(
                    UnitId::new(92, 0),
                    tank_id,
                    TeamId(1),
                    Vec2Fx::from_ints(31, 28),
                    400,
                    400,
                    false,
                    MoveDomain::Land,
                ),
            ],
        )
    };
    let mut micro_land = MicroAssist::new(TeamId(0), true);
    let _ = micro_land.evaluate(&make_retreat_land_snap(Tick(30), 160), &registry, viewport);
    let land_actions =
        micro_land.evaluate(&make_retreat_land_snap(Tick(90), 70), &registry, viewport);
    assert_eq!(land_actions.len(), 1, "expected 1 pullback action");
    if let SimCommand::MoveSquad { destination, .. } = &land_actions[0].cmd {
        assert_eq!(
            *destination,
            Vec2Fx::from_ints(8, 8),
            "land builder must retreat to safe rear CC (8,8), NOT frontline turret (29,28)"
        );
    } else {
        panic!("expected MoveSquad pullback command");
    }

    // Part E2: Naval `builder_ship` retreats to domain-compatible Naval Shipyard (10, 50), NEVER to
    // the dry-land Command Center (8, 8) listed first!
    let make_retreat_naval_snap = |tick: Tick, hp: i32, include_shipyard: bool| {
        let mut units = vec![make_unit_snapshot(
            UnitId::new(1, 0),
            cc_id,
            TeamId(0),
            Vec2Fx::from_ints(8, 8),
            3_000,
            3_000,
            true,
            MoveDomain::Land,
        )];
        if include_shipyard {
            units.push(make_unit_snapshot(
                UnitId::new(2, 0),
                shipyard_id,
                TeamId(0),
                Vec2Fx::from_ints(10, 50),
                1_800,
                1_800,
                true,
                MoveDomain::Naval,
            ));
        }
        units.push(make_unit_snapshot(
            UnitId::new(21, 0),
            builder_ship_id,
            TeamId(0),
            Vec2Fx::from_ints(30, 48),
            hp,
            240,
            false,
            MoveDomain::Naval,
        ));
        units.push(make_unit_snapshot(
            UnitId::new(93, 0),
            tank_id,
            TeamId(1),
            Vec2Fx::from_ints(34, 48),
            400,
            400,
            false,
            MoveDomain::Naval,
        ));
        make_minimal_snapshot(tick, 2_000, units)
    };
    let mut micro_naval = MicroAssist::new(TeamId(0), true);
    let _ = micro_naval.evaluate(
        &make_retreat_naval_snap(Tick(30), 240, true),
        &registry,
        viewport,
    );
    let naval_actions = micro_naval.evaluate(
        &make_retreat_naval_snap(Tick(90), 90, true),
        &registry,
        viewport,
    );
    assert_eq!(naval_actions.len(), 1);
    if let SimCommand::MoveSquad { destination, .. } = &naval_actions[0].cmd {
        assert_eq!(
            *destination,
            Vec2Fx::from_ints(10, 50),
            "naval builder_ship must retreat to Naval Shipyard (10,50), NOT dry-land CC (8,8)"
        );
    } else {
        panic!("expected MoveSquad pullback command");
    }

    // Part E3: Naval `builder_ship` with NO naval structures on map retreats away from threat, NEVER
    // onto dry-land CC (8, 8)!
    let mut micro_naval_no_yard = MicroAssist::new(TeamId(0), true);
    let _ = micro_naval_no_yard.evaluate(
        &make_retreat_naval_snap(Tick(30), 240, false),
        &registry,
        viewport,
    );
    let naval_away = micro_naval_no_yard.evaluate(
        &make_retreat_naval_snap(Tick(90), 90, false),
        &registry,
        viewport,
    );
    assert_eq!(naval_away.len(), 1);
    if let SimCommand::MoveSquad { destination, .. } = &naval_away[0].cmd {
        assert_ne!(
            *destination,
            Vec2Fx::from_ints(8, 8),
            "naval builder_ship must NEVER retreat to dry-land CC (8,8)"
        );
        assert!(
            destination.x < Fixed::from_int(30),
            "expected naval builder_ship to retreat west away from enemy at (34,48), got {destination:?}"
        );
    } else {
        panic!("expected MoveSquad pullback command");
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies 40/70/100/140/180/370% multipliers and Sandbox FreezeAi zero-command behavior"
)]
fn w15_ai_difficulty_multipliers_and_sandbox_freeze_ai() {
    // 1. AI difficulty income multipliers matching `rw_types::AI_INCOME_PCT_*`.
    assert_eq!(
        AiDifficulty::ALL.map(AiDifficulty::income_multiplier_pct),
        [
            AI_INCOME_PCT_VERY_EASY,
            AI_INCOME_PCT_EASY,
            AI_INCOME_PCT_MEDIUM,
            AI_INCOME_PCT_HARD,
            AI_INCOME_PCT_VERY_HARD,
            AI_INCOME_PCT_IMPOSSIBLE,
        ]
    );
    assert_eq!(
        AiDifficulty::ALL.map(AiDifficulty::income_multiplier_pct),
        [40, 70, 100, 140, 180, 370]
    );

    // 2. Sandbox `FreezeAi`: `set_frozen(true)` -> `is_frozen() == true`, `is_due_at == false`,
    //    and ZERO commands emitted across all loops!
    let registry = default_cyberpunk_registry();
    let map = MapData::flat_industrial(48, 48);
    let snap = make_minimal_snapshot(
        Tick(120),
        5_000,
        vec![
            make_unit_snapshot(
                UnitId::new(1, 0),
                unit_ids::COMMAND_CENTER,
                TeamId(0),
                Vec2Fx::from_ints(8, 8),
                4_000,
                4_000,
                true,
                MoveDomain::Land,
            ),
            make_unit_snapshot(
                UnitId::new(2, 0),
                unit_ids::LAND_FACTORY,
                TeamId(0),
                Vec2Fx::from_ints(12, 8),
                1_500,
                1_500,
                true,
                MoveDomain::Land,
            ),
            make_unit_snapshot(
                UnitId::new(3, 0),
                unit_ids::BUILDER,
                TeamId(0),
                Vec2Fx::from_ints(10, 10),
                170,
                170,
                false,
                MoveDomain::Land,
            ),
            make_unit_snapshot(
                UnitId::new(4, 0),
                unit_ids::TANK,
                TeamId(0),
                Vec2Fx::from_ints(14, 14),
                210,
                210,
                false,
                MoveDomain::Land,
            ),
            make_unit_snapshot(
                UnitId::new(10, 0),
                unit_ids::TANK,
                TeamId(1),
                Vec2Fx::from_ints(20, 14),
                210,
                210,
                false,
                MoveDomain::Land,
            ),
        ],
    );
    let nodes = [TilePos::new(14, 10)];

    let mut cmdr = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
    assert!(
        !cmdr.is_frozen(),
        "newly created commander must not be frozen"
    );
    assert!(cmdr.is_due_at(Tick(120)));

    cmdr.set_frozen(true);
    assert!(cmdr.is_frozen());
    assert!(
        !cmdr.is_due_at(Tick(120)),
        "frozen commander must report is_due_at == false"
    );
    assert!(
        cmdr.tick(&snap, &registry, &nodes, true).is_empty(),
        "frozen tick() must emit 0 commands even with urgent_event=true"
    );
    assert!(
        cmdr.tick_with_map(&snap, &registry, &nodes, Some(&map), true)
            .is_empty(),
        "frozen tick_with_map() must emit 0 commands"
    );
    assert!(
        cmdr.run_economy_loop_with_map(&snap, &registry, &nodes, Some(&map))
            .is_empty(),
        "frozen run_economy_loop_with_map() must emit 0 commands"
    );
    assert!(
        cmdr.run_tactics_loop_with_map(&snap, &registry, Some(&map))
            .is_empty(),
        "frozen run_tactics_loop_with_map() must emit 0 commands"
    );
    assert!(
        cmdr.run_grand_strategy_loop_with_map(&snap, &registry, Some(&map))
            .is_empty(),
        "frozen run_grand_strategy_loop_with_map() must emit 0 commands"
    );

    // Unfreezing resumes normal command generation immediately!
    cmdr.set_frozen(false);
    assert!(!cmdr.is_frozen());
    assert!(cmdr.is_due_at(Tick(120)));
    let resumed = cmdr.tick_with_map(&snap, &registry, &nodes, Some(&map), false);
    assert!(
        !resumed.is_empty(),
        "unfrozen commander must immediately resume emitting commands"
    );

    // 3. End-to-end integration with `SimWorld::is_ai_frozen` via `SimCommand::SandboxSetFreezeAi`.
    let mut cfg = MatchConfig::default_skirmish(15_001, "w15_freeze_world");
    cfg.set_fog_mode(rw_types::FogMode::None);
    let mut world = SimWorld::with_world(map.clone(), Arc::new(registry.clone()), 15_001, 2, cfg);
    let _ = world.spawn_unit(TeamId(0), unit_ids::COMMAND_CENTER, Vec2Fx::from_ints(8, 8));
    let _ = world.spawn_unit(TeamId(0), unit_ids::BUILDER, Vec2Fx::from_ints(10, 8));
    let _ = world.step(&[SimCommand::SandboxSetFreezeAi {
        team: Some(TeamId(0)),
        ticks: 60,
    }]);
    assert!(world.is_ai_frozen(TeamId(0)));
    let mut world_cmdr = AiCommander::new(TeamId(0), PlayerId(0));
    world_cmdr.set_frozen(world.is_ai_frozen(TeamId(0)));
    let frozen_out =
        world_cmdr.tick_with_map(&world.snapshot(), &registry, &nodes, Some(&map), false);
    assert!(
        frozen_out.is_empty(),
        "frozen world commander must emit 0 commands: {frozen_out:?}"
    );
    world.step_ticks(65);
    assert!(!world.is_ai_frozen(TeamId(0)));
    world_cmdr.set_frozen(world.is_ai_frozen(TeamId(0)));
    let unfrozen_out =
        world_cmdr.tick_with_map(&world.snapshot(), &registry, &nodes, Some(&map), false);
    assert!(
        !unfrozen_out.is_empty(),
        "unfrozen world commander must resume emitting commands"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies tech-tree catalog rules, sandbox_only exclusion, unit cap with embarked passengers, and HoldPosition attack-wave engagement"
)]
fn w15_rw_v115_tech_tree_sandbox_only_exclusion_and_hold_position_engagement() {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let pack = ModLoader::new()
        .load_directory(&repo_root.join("mods"))
        .expect("load mods/core");
    let registry = Arc::new(pack.registry);
    let ids = &pack.unit_ids_by_name;
    let catalog = RegistryCatalog::from_registry(&registry);

    // 1. T1 `builder` is NOT misclassified as T2 engineer even though `can_build_nuke == true`,
    //    and CAN build `experimental_factory`, `nuke_launcher`, `anti_nuke_defense`, `mech_factory_t1`!
    let builder = catalog.get(ids["core:builder"]).expect("core:builder");
    let combat_eng = catalog
        .get(ids["core:combat_engineer"])
        .expect("core:combat_engineer");
    let mech_eng = catalog
        .get(ids["core:mech_engineer"])
        .expect("core:mech_engineer");
    let exp_fac = catalog
        .get(ids["core:experimental_factory"])
        .expect("core:experimental_factory");
    let nuke_silo = catalog
        .get(ids["core:nuke_launcher"])
        .expect("core:nuke_launcher");
    let anti_nuke = catalog
        .get(ids["core:anti_nuke_defense"])
        .expect("core:anti_nuke_defense");
    let mech_fac = catalog
        .get(ids["core:mech_factory_t1"])
        .expect("core:mech_factory_t1");

    assert!(builder.is_builder);
    assert!(
        !builder.is_t2_engineer(),
        "T1 builder must NOT be misclassified as a T2 engineer"
    );
    assert!(builder.can_build_nuke);
    assert!(builder.can_build_structure(exp_fac));
    assert!(builder.can_build_structure(nuke_silo));
    assert!(builder.can_build_structure(anti_nuke));
    assert!(builder.can_build_structure(mech_fac));
    assert!(combat_eng.is_t2_engineer());
    assert!(mech_eng.is_t2_engineer());

    // 2. `dropship` is T2 (only air_factory_t2, NOT air_factory_t1) and `command_center` is $3,000!
    let dropship = catalog.get(ids["core:dropship"]).expect("core:dropship");
    let air_t1 = catalog
        .get(ids["core:air_factory_t1"])
        .expect("core:air_factory_t1");
    let air_t2 = catalog
        .get(ids["core:air_factory_t2"])
        .expect("core:air_factory_t2");
    let cc = catalog
        .get(ids["core:command_center"])
        .expect("core:command_center");
    assert_eq!(dropship.tech_tier, 2);
    assert!(!air_t1.can_produce_unit(dropship));
    assert!(air_t2.can_produce_unit(dropship));
    assert_eq!(cc.cost_credits, 3_000);
    assert_eq!(cc.tech_tier, 1);

    // 3. `robot_crab` is combat/repair (not a structure builder), and ALL 6 `sandbox_only` units
    //    are strictly excluded from `buildable_structures`, `producible_units`, and AI commands!
    let crab = catalog
        .get(ids["core:robot_crab"])
        .expect("core:robot_crab");
    assert!(!crab.is_builder && !crab.can_build_structures && crab.starter_unit_only);

    let sandbox_slugs = [
        "core:flying_mech",
        "core:laboratory",
        "core:mega_tank",
        "core:tank_destroyer",
        "core:supply_depot",
        "core:wall_v",
    ];
    let buildable = catalog.buildable_structures();
    let producible = catalog.producible_units();
    for slug in sandbox_slugs {
        let entry = catalog.get(ids[slug]).expect(slug);
        assert!(entry.sandbox_only, "{slug} must be marked sandbox_only");
        assert!(
            !buildable.iter().any(|e| e.id == entry.id),
            "sandbox_only {slug} must never appear in buildable_structures()"
        );
        assert!(
            !producible.iter().any(|e| e.id == entry.id),
            "sandbox_only {slug} must never appear in producible_units()"
        );
        assert!(!builder.can_build_structure(entry));
        assert!(!air_t2.can_produce_unit(entry));
    }

    // 4. Default `Stance::HoldPosition`: attack waves emit explicit `AttackMove` / `AttackTarget`
    //    orders and engage/destroy enemies in a real SimWorld!
    let map = MapData::flat_industrial(64, 64);
    let mut cfg = MatchConfig::default_skirmish(15_002, "w15_hold_pos");
    cfg.set_fog_mode(rw_types::FogMode::None);
    let mut world = SimWorld::with_world(map.clone(), Arc::clone(&registry), 15_002, 2, cfg);
    let _ = world.spawn_unit(
        TeamId(0),
        ids["core:command_center"],
        Vec2Fx::from_ints(8, 32),
    );
    for i in 0_i16..6 {
        let uid = world
            .spawn_unit(
                TeamId(0),
                ids["core:heavy_tank"],
                Vec2Fx::from_ints(14, 29 + i),
            )
            .expect("spawn heavy_tank");
        assert_eq!(
            world.unit(uid).expect("unit").stance,
            Stance::HoldPosition,
            "newly spawned units must default to Stance::HoldPosition"
        );
    }
    let enemy_ext = world
        .spawn_unit(
            TeamId(1),
            ids["core:extractor_t1"],
            Vec2Fx::from_ints(34, 32),
        )
        .expect("spawn enemy extractor");
    let _ = world.step(&[]);

    let mut combat_cmdr =
        AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
    let snap = world.snapshot();
    let initial_out = combat_cmdr.run_tactics_loop_with_map(&snap, &registry, Some(&map));
    assert!(
        initial_out.iter().any(|c| matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::AttackMove { .. } | PlayerCommand::AttackTarget { .. },
                ..
            }
        )),
        "attack wave must emit explicit AttackMove/AttackTarget under HoldPosition: {initial_out:?}"
    );

    // Execute those commands and verify the HoldPosition tank wave actually engages & destroys the enemy!
    let _ = world.step(&initial_out);
    for _ in 0..900 {
        let now = world.tick();
        let step_cmds = if combat_cmdr.is_due_at(now) {
            let s = world.snapshot();
            combat_cmdr.run_tactics_loop_with_map(&s, &registry, Some(&map))
        } else {
            Vec::new()
        };
        let _ = world.step(&step_cmds);
        if world.unit(enemy_ext).is_none() {
            break;
        }
    }
    assert!(
        world.unit(enemy_ext).is_none(),
        "HoldPosition attack wave must advance and destroy visible enemy extractor"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies Wave 16 Loop 5 HoldPosition eligibility, super-heavy non-fragile fix, top-16 batch cap, terrain-passable retreat, and disabled skip"
)]
fn w16_p0_micro_assist_hold_position_super_heavy_batch_cap_terrain_and_disabled() {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let pack = ModLoader::new()
        .load_directory(&repo_root.join("mods"))
        .expect("load mods/core");
    let registry = pack.registry;
    let ids = &pack.unit_ids_by_name;

    let cc_id = ids["core:command_center"];
    let builder_id = ids["core:builder"];
    let tank_id = ids["core:tank"];

    // Part A: Default `Stance::HoldPosition` fragile builder taking fire IS assisted!
    let make_hold_pos_snap = |tick: Tick, hp: i32| {
        let mut b = make_unit_snapshot(
            UnitId::new(10, 0),
            builder_id,
            TeamId(0),
            Vec2Fx::from_ints(26, 28),
            hp,
            160,
            false,
            MoveDomain::Land,
        );
        b.stance = Stance::HoldPosition;
        make_minimal_snapshot(
            tick,
            2_000,
            vec![
                make_unit_snapshot(
                    UnitId::new(1, 0),
                    cc_id,
                    TeamId(0),
                    Vec2Fx::from_ints(8, 8),
                    3_000,
                    3_000,
                    true,
                    MoveDomain::Land,
                ),
                b,
                make_unit_snapshot(
                    UnitId::new(90, 0),
                    tank_id,
                    TeamId(1),
                    Vec2Fx::from_ints(30, 28),
                    400,
                    400,
                    false,
                    MoveDomain::Land,
                ),
            ],
        )
    };
    let mut micro = MicroAssist::new(TeamId(0), true);
    let _ = micro.evaluate(&make_hold_pos_snap(Tick(30), 160), &registry, None);
    let actions = micro.evaluate(&make_hold_pos_snap(Tick(90), 95), &registry, None);
    assert_eq!(
        actions.len(),
        1,
        "default Stance::HoldPosition fragile builder taking fire MUST receive MicroAssist pullback"
    );
    assert_eq!(actions[0].unit_id, UnitId::new(10, 0));

    // Part B: Full-HP / lightly-scratched super-heavies (> 1,200 HP / experimental) are NEVER fragile!
    let super_heavies = [
        ("core:support_hovertank", 8_000, MoveDomain::Hover),
        ("core:experimental_tank", 6_000, MoveDomain::Land),
        ("core:carrier", 6_000, MoveDomain::Naval),
        ("core:heavy_battleship", 4_000, MoveDomain::Naval),
        ("core:nautilus", 4_000, MoveDomain::Amphibious),
        ("core:heavy_missile_ship", 3_000, MoveDomain::Naval),
        ("core:heavy_anti_air_mech", 2_500, MoveDomain::Land),
    ];
    let make_super_heavy_snap = |tick: Tick, dmg: i32| {
        let mut units = vec![make_unit_snapshot(
            UnitId::new(1, 0),
            cc_id,
            TeamId(0),
            Vec2Fx::from_ints(8, 8),
            3_000,
            3_000,
            true,
            MoveDomain::Land,
        )];
        for (idx, (slug, max_hp, domain)) in super_heavies.iter().enumerate() {
            let mut u = make_unit_snapshot(
                UnitId::new(100 + u32::try_from(idx).expect("idx"), 0),
                ids[*slug],
                TeamId(0),
                Vec2Fx::from_ints(26, 20 + i16::try_from(idx).expect("idx")),
                max_hp - dmg,
                *max_hp,
                false,
                *domain,
            );
            u.stance = Stance::HoldPosition;
            units.push(u);
        }
        units.push(make_unit_snapshot(
            UnitId::new(90, 0),
            tank_id,
            TeamId(1),
            Vec2Fx::from_ints(30, 23),
            400,
            400,
            false,
            MoveDomain::Land,
        ));
        make_minimal_snapshot(tick, 2_000, units)
    };
    let mut micro_sh = MicroAssist::new(TeamId(0), true);
    let _ = micro_sh.evaluate(&make_super_heavy_snap(Tick(30), 0), &registry, None);
    let sh_actions = micro_sh.evaluate(&make_super_heavy_snap(Tick(90), 150), &registry, None);
    assert!(
        sh_actions.is_empty(),
        "super-heavies above 45% HP must NEVER be classified as fragile: {sh_actions:?}"
    );

    // Part C: Top-16 most-threatened batch cap with 24 threatened fragile builders!
    let make_24_builders_snap = |tick: Tick, damaged: bool| {
        let mut units = vec![make_unit_snapshot(
            UnitId::new(1, 0),
            cc_id,
            TeamId(0),
            Vec2Fx::from_ints(8, 8),
            3_000,
            3_000,
            true,
            MoveDomain::Land,
        )];
        for i in 0_u32..24 {
            let hp = if damaged {
                // Builders 20..24 are most critically hurt (hp 20..40) and must make the top-16 cut!
                if i >= 20 { 25 } else { 110 }
            } else {
                160
            };
            units.push(make_unit_snapshot(
                UnitId::new(200 + i, 0),
                builder_id,
                TeamId(0),
                Vec2Fx::from_ints(
                    26 + i16::try_from(i % 6).expect("i"),
                    26 + i16::try_from(i / 6).expect("i"),
                ),
                hp,
                160,
                false,
                MoveDomain::Land,
            ));
        }
        units.push(make_unit_snapshot(
            UnitId::new(90, 0),
            tank_id,
            TeamId(1),
            Vec2Fx::from_ints(33, 28),
            400,
            400,
            false,
            MoveDomain::Land,
        ));
        make_minimal_snapshot(tick, 2_000, units)
    };
    let mut micro_cap = MicroAssist::new(TeamId(0), true);
    let _ = micro_cap.evaluate(&make_24_builders_snap(Tick(30), false), &registry, None);
    let cap_actions = micro_cap.evaluate(&make_24_builders_snap(Tick(90), true), &registry, None);
    assert_eq!(
        cap_actions.len(),
        MAX_MICRO_ASSIST_BATCH_CANDIDATES,
        "Loop 5 batch must be capped at {MAX_MICRO_ASSIST_BATCH_CANDIDATES}, got {}",
        cap_actions.len()
    );
    for critical_idx in 20_u32..24 {
        let uid = UnitId::new(200 + critical_idx, 0);
        assert!(
            cap_actions.iter().any(|a| a.unit_id == uid),
            "critically damaged builder {uid:?} must be prioritized inside top-16 batch"
        );
    }

    // Part D: Terrain passability + island connectivity (never retreating Land across lava or to blind (4,4))!
    let mut lava_map = MapData::flat_industrial(48, 48).with_biome(BiomeKind::SlagCaldera);
    // Vertical MoltenSlag wall across x = 18..=21 separating CC at (8, 24) from builder at (28, 24).
    for y in 0..48 {
        for x in 18..=21 {
            let _ = lava_map.set_tile(TilePos::new(x, y), TerrainKind::MoltenSlag);
        }
    }
    let make_lava_snap = |tick: Tick, hp: i32| {
        let mut snap = make_minimal_snapshot(
            tick,
            2_000,
            vec![
                make_unit_snapshot(
                    UnitId::new(1, 0),
                    cc_id,
                    TeamId(0),
                    Vec2Fx::from_ints(8, 24),
                    3_000,
                    3_000,
                    true,
                    MoveDomain::Land,
                ),
                make_unit_snapshot(
                    UnitId::new(30, 0),
                    builder_id,
                    TeamId(0),
                    Vec2Fx::from_ints(28, 24),
                    hp,
                    160,
                    false,
                    MoveDomain::Land,
                ),
                make_unit_snapshot(
                    UnitId::new(90, 0),
                    tank_id,
                    TeamId(1),
                    Vec2Fx::from_ints(26, 24),
                    400,
                    400,
                    false,
                    MoveDomain::Land,
                ),
            ],
        );
        snap.map_width = 48;
        snap.map_height = 48;
        snap.biome = BiomeKind::SlagCaldera;
        snap
    };
    let empty_direct = std::collections::BTreeSet::new();
    let mut micro_lava = MicroAssist::new(TeamId(0), true);
    let _ = micro_lava.evaluate_with_map(
        &make_lava_snap(Tick(30), 160),
        &registry,
        None,
        &empty_direct,
        Some(&lava_map),
    );
    let lava_actions = micro_lava.evaluate_with_map(
        &make_lava_snap(Tick(90), 80),
        &registry,
        None,
        &empty_direct,
        Some(&lava_map),
    );
    assert_eq!(lava_actions.len(), 1, "expected 1 safe dry-land pullback");
    if let SimCommand::MoveSquad { destination, .. } = &lava_actions[0].cmd {
        let dest_tile = TilePos::from_world(*destination, Fixed::ONE);
        assert!(
            dest_tile.x > 21,
            "Land builder east of lava wall MUST NOT retreat across MoltenSlag to CC (8,24) or (4,4): got {dest_tile:?}"
        );
        assert!(
            lava_map
                .tile_at(dest_tile)
                .is_some_and(|t| is_passable(t, MoveDomain::Land)),
            "retreat tile {dest_tile:?} must be Land-passable"
        );
    } else {
        panic!("expected MoveSquad command");
    }

    // Boxed-in 1-tile island surrounded by lava -> returns 0 actions (NEVER blind (4, 4)!).
    let mut boxed_map =
        MapData::new(24, 24, TerrainKind::MoltenSlag).with_biome(BiomeKind::SlagCaldera);
    let _ = boxed_map.set_tile(TilePos::new(12, 12), TerrainKind::IndustrialFloor);
    let make_boxed_snap = |tick: Tick, hp: i32| {
        let mut snap = make_minimal_snapshot(
            tick,
            2_000,
            vec![
                make_unit_snapshot(
                    UnitId::new(31, 0),
                    builder_id,
                    TeamId(0),
                    Vec2Fx::from_ints(12, 12),
                    hp,
                    160,
                    false,
                    MoveDomain::Land,
                ),
                make_unit_snapshot(
                    UnitId::new(91, 0),
                    tank_id,
                    TeamId(1),
                    Vec2Fx::from_ints(16, 12),
                    400,
                    400,
                    false,
                    MoveDomain::Air,
                ),
            ],
        );
        snap.map_width = 24;
        snap.map_height = 24;
        snap.biome = BiomeKind::SlagCaldera;
        snap
    };
    let mut micro_boxed = MicroAssist::new(TeamId(0), true);
    let _ = micro_boxed.evaluate_with_map(
        &make_boxed_snap(Tick(30), 160),
        &registry,
        None,
        &empty_direct,
        Some(&boxed_map),
    );
    let boxed_actions = micro_boxed.evaluate_with_map(
        &make_boxed_snap(Tick(90), 80),
        &registry,
        None,
        &empty_direct,
        Some(&boxed_map),
    );
    assert!(
        boxed_actions.is_empty(),
        "boxed-in builder with no passable retreat tile must emit 0 actions (never blind (4,4)): {boxed_actions:?}"
    );

    // Part E: Disabled `MicroAssist` skips immediately!
    let mut micro_off = MicroAssist::new(TeamId(0), false);
    let _ = micro_off.evaluate(&make_hold_pos_snap(Tick(30), 160), &registry, None);
    let off_actions = micro_off.evaluate(&make_hold_pos_snap(Tick(90), 60), &registry, None);
    assert!(
        off_actions.is_empty(),
        "disabled MicroAssist must emit 0 actions: {off_actions:?}"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies all 6 Air-only lava/cliff divide TMX maps, control maps, combat_engineer hover_island gating, stranded hover staging, and SlagCaldera map==None fallback"
)]
fn w16_p0_air_only_lava_cliff_divide_maps_and_slag_caldera_fallback() {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let pack = ModLoader::new()
        .load_directory(&repo_root.join("mods"))
        .expect("load mods/core");
    let registry = Arc::new(pack.registry);
    let ids = &pack.unit_ids_by_name;
    let catalog = RegistryCatalog::from_registry(&registry);

    // Part A: ALL 6 Air-only lava/cliff divide maps MUST detect air_only_isolated, pick Air domain,
    // and build Air Factory (NEVER Naval Shipyard or Land Factory)!
    let air_only_maps = [
        "lava_divide.tmx",
        "interlocked_large.tmx",
        "magma_rift.tmx",
        "lava_bio_grid.tmx",
        "huge_subdivide.tmx",
        "enclosed_island.tmx",
    ];
    for map_file in air_only_maps {
        let map = load_tmx_map(&repo_root.join("maps").join(map_file))
            .unwrap_or_else(|e| panic!("load {map_file}: {e}"))
            .map;
        let spawn = map.spawns.first().copied().expect("spawn 0");
        let mut cfg = MatchConfig::default_skirmish(16_001, map_file);
        cfg.biome = map.biome;
        cfg.set_fog_mode(rw_types::FogMode::None);
        cfg.starting_credits = 4_000;
        // RC3159: `enclosed_island.tmx` is a 10-player ring map whose starts 0 and 1 share
        // hover-connected water while outer starts 6..9 lie across impassable cliffs. Configure
        // all map spawns when testing its full-map air-only classification.
        if map_file == "enclosed_island.tmx" {
            cfg.players = (0..map.spawns.len())
                .map(|idx| {
                    let b = u8::try_from(idx).unwrap_or(0);
                    rw_types::PlayerSlot {
                        id: PlayerId(b),
                        team: TeamId(b),
                        name: format!("P{}", idx + 1),
                        control: rw_types::PlayerControl::Ai,
                        color_index: b % 10,
                    }
                })
                .collect();
        }
        let team_count = u8::try_from(cfg.players.len()).unwrap_or(2).max(2);
        let mut world =
            SimWorld::with_world(map.clone(), Arc::clone(&registry), 16_001, team_count, cfg);
        let _ = world.spawn_unit(
            TeamId(0),
            ids["core:command_center"],
            spawn.to_world_center(Fixed::ONE),
        );
        let _ = world.spawn_unit(
            TeamId(0),
            ids["core:builder"],
            TilePos::new(spawn.x + 2, spawn.y).to_world_center(Fixed::ONE),
        );
        let _ = world.step(&[]);
        let snap = world.snapshot();

        let mut cmdr = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
        let strat_cmds = cmdr.run_grand_strategy_loop_with_map(&snap, &registry, Some(&map));
        let pref_domain = strat_cmds.iter().find_map(|c| match c {
            SimCommand::AiDirectiveUpdate { directive, .. } => directive.preferred_domain,
            _ => None,
        });
        assert_eq!(
            pref_domain,
            Some(MoveDomain::Air),
            "[{map_file}] Air-only map MUST set preferred_domain = Some(Air), got {pref_domain:?}"
        );

        // With no unclaimed nodes passed so Loop 1 picks its first factory immediately!
        let eco_cmds = cmdr.run_economy_loop_with_map(&snap, &registry, &[], Some(&map));
        let built_types: Vec<&str> = eco_cmds
            .iter()
            .filter_map(|c| match c {
                SimCommand::Player {
                    command: PlayerCommand::BuildStructure { structure_type, .. },
                    ..
                } => catalog.get(*structure_type).map(|e| e.code_name.as_str()),
                _ => None,
            })
            .collect();
        assert!(
            built_types.iter().any(|c| c.contains("air_factory")),
            "[{map_file}] Air-only map MUST prioritize air_factory_t1, got {built_types:?}"
        );
        assert!(
            !built_types.iter().any(|c| c.contains("sea_factory")),
            "[{map_file}] Air-only map MUST NEVER build sea_factory, got {built_types:?}"
        );
    }

    // Part B: Non-air-only control maps (`archipelago_eight.tmx`, `dual_ridge.tmx`, `bridges_over_lava.tmx`)
    // MUST NOT be falsely marked air-only!
    for (map_file, expected_domain) in [
        ("archipelago_eight.tmx", MoveDomain::Naval),
        ("dual_ridge.tmx", MoveDomain::Land),
        ("bridges_over_lava.tmx", MoveDomain::Land),
    ] {
        let map = load_tmx_map(&repo_root.join("maps").join(map_file))
            .unwrap_or_else(|e| panic!("load {map_file}: {e}"))
            .map;
        let spawn = map.spawns.first().copied().expect("spawn 0");
        let mut cfg = MatchConfig::default_skirmish(16_002, map_file);
        cfg.biome = map.biome;
        cfg.set_fog_mode(rw_types::FogMode::None);
        let mut world = SimWorld::with_world(map.clone(), Arc::clone(&registry), 16_002, 2, cfg);
        let _ = world.spawn_unit(
            TeamId(0),
            ids["core:command_center"],
            spawn.to_world_center(Fixed::ONE),
        );
        let _ = world.step(&[]);
        let snap = world.snapshot();
        let mut cmdr = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
        let strat_cmds = cmdr.run_grand_strategy_loop_with_map(&snap, &registry, Some(&map));
        let pref_domain = strat_cmds.iter().find_map(|c| match c {
            SimCommand::AiDirectiveUpdate { directive, .. } => directive.preferred_domain,
            _ => None,
        });
        assert_eq!(
            pref_domain,
            Some(expected_domain),
            "[{map_file}] expected preferred_domain={expected_domain:?}, got {pref_domain:?}"
        );
    }

    // Part C: Live 3,600-tick match on `lava_divide.tmx` builds Air Factory + Air units and 0 Naval!
    let lava_divide = load_tmx_map(&repo_root.join("maps/lava_divide.tmx"))
        .expect("load lava_divide.tmx")
        .map;
    let mut ld_cfg = MatchConfig::default_skirmish(16_003, "lava_divide_live");
    ld_cfg.biome = lava_divide.biome;
    ld_cfg.set_fog_mode(rw_types::FogMode::Los);
    ld_cfg.starting_credits = 4_000;
    let mut ld_world = SimWorld::with_world(
        lava_divide.clone(),
        Arc::clone(&registry),
        16_003,
        2,
        ld_cfg,
    );
    let sp0 = lava_divide.spawns[0];
    let _ = ld_world.spawn_unit(
        TeamId(0),
        ids["core:command_center"],
        sp0.to_world_center(Fixed::ONE),
    );
    let _ = ld_world.spawn_unit(
        TeamId(0),
        ids["core:builder"],
        TilePos::new(sp0.x + 2, sp0.y).to_world_center(Fixed::ONE),
    );
    let _ = ld_world.spawn_unit(
        TeamId(1),
        ids["core:command_center"],
        lava_divide.spawns[1].to_world_center(Fixed::ONE),
    );
    let mut ld_cmdr = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
    let ld_nodes = lava_divide.resource_nodes.clone();
    for _ in 0..3_600 {
        let now = ld_world.tick();
        let cmds = if ld_cmdr.is_due_at(now) {
            let s = ld_world.snapshot();
            ld_cmdr.tick_with_map(&s, &registry, &ld_nodes, Some(&lava_divide), false)
        } else {
            Vec::new()
        };
        let _ = ld_world.step(&cmds);
    }
    let mut air_facs = 0_usize;
    let mut naval_facs = 0_usize;
    let mut air_units = 0_usize;
    for u in ld_world.units().dense_slice() {
        if u.team != TeamId(0) {
            continue;
        }
        if let Some(e) = catalog.get(u.unit_type) {
            if e.is_factory && e.code_name.contains("air") {
                air_facs += 1;
            }
            if e.is_factory && e.move_domain == MoveDomain::Naval {
                naval_facs += 1;
            }
            if !e.is_structure && !e.is_builder && u.move_domain == MoveDomain::Air {
                air_units += 1;
            }
        }
    }
    assert!(
        air_facs >= 1 && air_units >= 1 && naval_facs == 0,
        "lava_divide.tmx must build Air Factory ({air_facs}) + Air units ({air_units}) and 0 Naval ({naval_facs})"
    );

    // Part D: `combat_engineer` (Hover) resource-node search gated by `hover_island`, AND stranded
    // Hover squad stays staged (`HoldSafe`) while Air squad advances across `MoltenSlag` lava!
    let mut lava_chasm = MapData::flat_industrial(48, 32).with_biome(BiomeKind::SlagCaldera);
    for y in 0..32 {
        for x in 20..=26 {
            let _ = lava_chasm.set_tile(TilePos::new(x, y), TerrainKind::MoltenSlag);
        }
    }
    lava_chasm.spawns = vec![TilePos::new(8, 16), TilePos::new(38, 16)];
    let across_lava_node = TilePos::new(34, 16);
    let _ = lava_chasm.set_tile(across_lava_node, TerrainKind::ResourceNode);
    let mut chasm_cfg = MatchConfig::default_skirmish(16_004, "lava_chasm");
    chasm_cfg.biome = BiomeKind::SlagCaldera;
    chasm_cfg.set_fog_mode(rw_types::FogMode::None);
    chasm_cfg.starting_credits = 5_000;
    let mut chasm_world = SimWorld::with_world(
        lava_chasm.clone(),
        Arc::clone(&registry),
        16_004,
        2,
        chasm_cfg,
    );
    let _ = chasm_world.spawn_unit(
        TeamId(0),
        ids["core:command_center"],
        Vec2Fx::from_ints(8, 16),
    );
    let combat_eng = chasm_world
        .spawn_unit(
            TeamId(0),
            ids["core:combat_engineer"],
            Vec2Fx::from_ints(10, 16),
        )
        .expect("combat_engineer");
    let hover1 = chasm_world
        .spawn_unit(TeamId(0), ids["core:hovertank"], Vec2Fx::from_ints(12, 14))
        .expect("hovertank");
    let air1 = chasm_world
        .spawn_unit(TeamId(0), ids["core:gunship"], Vec2Fx::from_ints(12, 18))
        .expect("gunship");
    // 10 more air units so `wave_ready == true` cleanly!
    for i in 0_i16..10 {
        let _ = chasm_world.spawn_unit(
            TeamId(0),
            ids["core:gunship"],
            Vec2Fx::from_ints(12, 10 + i),
        );
    }
    let _ = chasm_world.spawn_unit(
        TeamId(1),
        ids["core:command_center"],
        Vec2Fx::from_ints(38, 16),
    );
    let _ = chasm_world.step(&[]);
    let chasm_snap = chasm_world.snapshot();
    let mut chasm_cmdr =
        AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
    let chasm_eco = chasm_cmdr.run_economy_loop_with_map(
        &chasm_snap,
        &registry,
        &[across_lava_node],
        Some(&lava_chasm),
    );
    let tried_cross_lava_ext = chasm_eco.iter().any(|c| {
        matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::BuildStructure { builders, tile, .. },
                ..
            } if builders.contains(&combat_eng) && *tile == across_lava_node
        )
    });
    assert!(
        !tried_cross_lava_ext,
        "combat_engineer MUST NOT be dispatched to a resource node across MoltenSlag lava: {chasm_eco:?}"
    );
    let chasm_tac = chasm_cmdr.run_tactics_loop_with_map(&chasm_snap, &registry, Some(&lava_chasm));
    let hover_held = chasm_tac.iter().any(|c| {
        matches!(
            c,
            SimCommand::MoveSquad {
                units,
                policy: RoutePolicy::HoldSafe,
                ..
            } if units.contains(&hover1)
        ) || matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::MoveSquad {
                    units,
                    policy: RoutePolicy::HoldSafe,
                    ..
                },
                ..
            } if units.contains(&hover1)
        )
    });
    let air_attacked = chasm_tac.iter().any(|c| {
        matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::AttackMove { units, .. },
                ..
            } if units.contains(&air1)
        )
    });
    assert!(
        hover_held,
        "stranded Hover squad on air_only_isolated map must stage with HoldSafe: {chasm_tac:?}"
    );
    assert!(
        air_attacked,
        "Air squad on air_only_isolated map must freely AttackMove across lava: {chasm_tac:?}"
    );

    // Part E: `map == None` `SlagCaldera` elevation fallback treats `elev == 0` as impassable lava
    // (NOT Hover-passable water!) and detects `air_only_isolated` -> `preferred_domain == Some(Air)`.
    let mut elev = vec![3_u8; 48 * 32];
    for y in 0..32_usize {
        for x in 20..=26_usize {
            elev[y * 48 + x] = 0; // MoltenSlag on SlagCaldera!
        }
    }
    let mut no_map_snap = make_minimal_snapshot(
        Tick(60),
        3_000,
        vec![make_unit_snapshot(
            UnitId::new(1, 0),
            ids["core:command_center"],
            TeamId(0),
            Vec2Fx::from_ints(8, 16),
            3_000,
            3_000,
            true,
            MoveDomain::Land,
        )],
    );
    no_map_snap.map_width = 48;
    no_map_snap.map_height = 32;
    no_map_snap.biome = BiomeKind::SlagCaldera;
    no_map_snap.elevation = elev;

    let mut no_map_cmdr =
        AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
    let no_map_strat = no_map_cmdr.run_grand_strategy_loop(&no_map_snap, &registry);
    let no_map_domain = no_map_strat.iter().find_map(|c| match c {
        SimCommand::AiDirectiveUpdate { directive, .. } => directive.preferred_domain,
        _ => None,
    });
    assert_eq!(
        no_map_domain,
        Some(MoveDomain::Air),
        "SlagCaldera map==None fallback must treat elev==0 lava as Hover-impassable -> Air domain"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies ModularSpider late-game production, Loop 1 ModularSlotAction outfitting + T1->T2 upgrades + nukes_enabled gate, and Loop 2 tactical Blink"
)]
fn w16_p1_modular_spider_production_outfitting_and_tactical_blink() {
    use rw_types::{ModularSlotAction, ModularSlotKind};

    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let pack = ModLoader::new()
        .load_directory(&repo_root.join("mods"))
        .expect("load mods/core");
    let registry = Arc::new(pack.registry);
    let ids = &pack.unit_ids_by_name;
    let spider_type = ids["core:modular_spider"];
    let exp_fac_id = ids["core:experimental_factory"];

    // Part A: `ModularSpider` (`0` innate weapons, `max_module_slots == 6`) is combat-capable and
    // queued from `experimental_factory` when `with_allow_starter_units(true)` is enabled!
    let catalog = RegistryCatalog::from_registry(&registry);
    let spider_entry = catalog.get(spider_type).expect("core:modular_spider");
    assert_eq!(spider_entry.max_module_slots, 6);
    assert!(
        spider_entry.is_combat_capable(),
        "ModularSpider must be combat-capable despite 0 base weapons"
    );
    let exp_entry = catalog.get(exp_fac_id).expect("core:experimental_factory");
    assert!(
        exp_entry.can_produce_unit_ext(spider_entry, true),
        "experimental_factory must be able to produce ModularSpider when allow_starter_units=true"
    );
    assert!(
        catalog
            .producible_units_ext(true)
            .iter()
            .any(|e| e.code_name == "core:modular_spider"),
        "ModularSpider must appear in producible_units_ext(true)"
    );

    let map = MapData::flat_industrial(64, 64);
    let mut prod_cfg = MatchConfig::default_skirmish(16_010, "modular_prod");
    prod_cfg.set_fog_mode(rw_types::FogMode::None);
    prod_cfg.starting_credits = 120_000;
    let mut prod_world =
        SimWorld::with_world(map.clone(), Arc::clone(&registry), 16_010, 2, prod_cfg);
    let _ = prod_world.spawn_unit(
        TeamId(0),
        ids["core:command_center"],
        Vec2Fx::from_ints(8, 8),
    );
    for i in 0..3_i16 {
        let _ = prod_world.spawn_unit(
            TeamId(0),
            ids["core:combat_engineer"],
            Vec2Fx::from_ints(6 + i, 12),
        );
    }
    let spawned_exp_fac = prod_world
        .spawn_unit(TeamId(0), exp_fac_id, Vec2Fx::from_ints(14, 8))
        .expect("spawn experimental_factory");
    let _ = prod_world.step(&[]);
    let mut prod_cmdr = AiCommander::new(TeamId(0), PlayerId(0))
        .with_difficulty(AiDifficulty::Impossible)
        .with_allow_starter_units(true);
    let prod_orders =
        prod_cmdr.run_economy_loop_with_map(&prod_world.snapshot(), &registry, &[], Some(&map));
    let queued_from_exp = prod_orders.iter().find_map(|c| match c {
        SimCommand::Player {
            command:
                PlayerCommand::QueueProduction {
                    factory, unit_type, ..
                },
            ..
        } if *factory == spawned_exp_fac => Some(*unit_type),
        _ => None,
    });
    assert!(
        queued_from_exp
            .and_then(|ty| catalog.get(ty))
            .is_some_and(|e| e.is_experimental),
        "expected experimental_factory to queue an experimental unit when allow_starter_units=true: {prod_orders:?}"
    );
    // Also verify ModularSpider specifically is queued when it is the experimental factory's
    // sole producible experimental unit (proving 0-base-weapon combat eligibility end-to-end).
    let mut spider_only_reg = (*registry).clone();
    if let Some(exp_proto) = spider_only_reg
        .units
        .iter_mut()
        .find(|u| u.id == exp_fac_id)
    {
        exp_proto.traits.can_produce = vec![spider_type];
    }
    spider_only_reg.content_hash[0] ^= 0x5A;
    let mut spider_only_cmdr = AiCommander::new(TeamId(0), PlayerId(0))
        .with_difficulty(AiDifficulty::Impossible)
        .with_allow_starter_units(true);
    let spider_orders = spider_only_cmdr.run_economy_loop_with_map(
        &prod_world.snapshot(),
        &spider_only_reg,
        &[],
        Some(&map),
    );
    assert!(
        spider_orders.iter().any(|c| matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::QueueProduction {
                    factory,
                    unit_type,
                    ..
                },
                ..
            } if *factory == spawned_exp_fac && *unit_type == spider_type
        )),
        "expected experimental_factory to specifically queue core:modular_spider: {spider_orders:?}"
    );

    // Part B: Loop 1 `ModularSlotAction` outfitting in a live `SimWorld`!
    // Subcase B1: `nukes_enabled = false` -> equips 6 balanced slots (ZERO AntiNuke!) and upgrades T1 -> T2!
    let mut outfit_cfg = MatchConfig::default_skirmish(16_011, "modular_outfit");
    outfit_cfg.set_fog_mode(rw_types::FogMode::None);
    outfit_cfg.nukes_enabled = false;
    outfit_cfg.starting_credits = 80_000;
    let mut outfit_world =
        SimWorld::with_world(map.clone(), Arc::clone(&registry), 16_011, 2, outfit_cfg);
    let _ = outfit_world.spawn_unit(
        TeamId(0),
        ids["core:command_center"],
        Vec2Fx::from_ints(8, 8),
    );
    let spider_uid = outfit_world
        .spawn_unit(TeamId(0), spider_type, Vec2Fx::from_ints(10, 14))
        .expect("spawn modular_spider");
    // Enemy tank inside 24t home_radius from CC (8,8) (20.9t away) AND 18t from spider (10,14)
    // so home_under_threat==true and tactical Blink standoff distance (10t >= 6t) triggers cleanly!
    let _ = outfit_world.spawn_unit(TeamId(1), ids["core:heavy_tank"], Vec2Fx::from_ints(28, 14));
    let _ = outfit_world.step(&[]);

    // Before outfitting: Loop 2 MUST NEVER spam `abilities.first()` (`modular_install_small_gun`)!
    let mut tac_cmdr = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
    let pre_tac =
        tac_cmdr.run_tactics_loop_with_map(&outfit_world.snapshot(), &registry, Some(&map));
    assert!(
        !pre_tac.iter().any(|c| matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::UseAbility { .. },
                ..
            }
        )),
        "unarmed ModularSpider without Blink MUST NEVER spam abilities.first(): {pre_tac:?}"
    );

    // Run Loop 1 tick 1 -> installs 6 balanced modules!
    let mut outfit_cmdr = AiCommander::new(TeamId(0), PlayerId(0))
        .with_difficulty(AiDifficulty::Hard)
        .with_nukes_enabled(false);
    let eco_install =
        outfit_cmdr.run_economy_loop_with_map(&outfit_world.snapshot(), &registry, &[], Some(&map));
    let install_cmds: Vec<_> = eco_install
        .iter()
        .filter(|c| {
            matches!(
                c,
                SimCommand::ModularSlotAction {
                    action: ModularSlotAction::Install(_),
                    ..
                } | SimCommand::Player {
                    command: PlayerCommand::ModularSlotAction {
                        action: ModularSlotAction::Install(_),
                        ..
                    },
                    ..
                }
            )
        })
        .collect();
    assert_eq!(
        install_cmds.len(),
        6,
        "expected Loop 1 to outfit all 6 ModularSpider slots, got {install_cmds:?}"
    );
    let _ = outfit_world.step(&eco_install);
    // Allow all 6 queued 1,000-tick modular installs to complete.
    outfit_world.step_ticks(6_010);
    let fitted = outfit_world.unit(spider_uid).expect("spider alive");
    assert!(
        fitted
            .modular_slots
            .iter()
            .all(ModularSlotState::is_occupied),
        "all 6 slots must be occupied after SimWorld::step: {:?}",
        fitted.modular_slots
    );
    assert!(
        !fitted
            .modular_slots
            .iter()
            .any(|s| s.kind == ModularSlotKind::AntiNuke),
        "nukes_enabled=false MUST NEVER install AntiNuke: {:?}",
        fitted.modular_slots
    );
    assert!(
        fitted
            .modular_slots
            .iter()
            .any(|s| s.kind == ModularSlotKind::LaserDefense),
        "expected LaserDefense module: {:?}",
        fitted.modular_slots
    );
    assert!(
        fitted
            .modular_slots
            .iter()
            .any(|s| s.kind == ModularSlotKind::ShieldGen),
        "expected ShieldGen module: {:?}",
        fitted.modular_slots
    );
    assert!(
        fitted
            .modular_slots
            .iter()
            .any(|s| s.kind == ModularSlotKind::Blink),
        "expected Blink module: {:?}",
        fitted.modular_slots
    );

    // Run Loop 1 tick 2 -> upgrades installed T1 weapon slots to T2!
    let eco_upgrade =
        outfit_cmdr.run_economy_loop_with_map(&outfit_world.snapshot(), &registry, &[], Some(&map));
    assert!(
        eco_upgrade.iter().any(|c| matches!(
            c,
            SimCommand::ModularSlotAction {
                action: ModularSlotAction::Upgrade(_),
                ..
            } | SimCommand::Player {
                command: PlayerCommand::ModularSlotAction {
                    action: ModularSlotAction::Upgrade(_),
                    ..
                },
                ..
            }
        )),
        "expected Loop 1 to emit ModularSlotAction::Upgrade for T1->T2 modules: {eco_upgrade:?}"
    );
    let _ = outfit_world.step(&eco_upgrade);
    // Allow queued 960-tick T1->T2 weapon slot upgrades to complete.
    outfit_world.step_ticks(2_000);
    let upgraded = outfit_world.unit(spider_uid).expect("spider alive");
    assert!(
        upgraded.modular_slots.iter().any(|s| matches!(
            s.kind,
            ModularSlotKind::GunTurretT2 | ModularSlotKind::AaTurretT2 | ModularSlotKind::AaFlak
        )),
        "SimWorld must apply T1->T2 modular upgrades: {:?}",
        upgraded.modular_slots
    );

    // Part C: Loop 2 tactical `modular_blink` casting + cooldown enforcement once Blink is installed!
    // Ensure a fresh enemy heavy tank stands 18t from the spider inside home_radius for Blink targeting.
    let _ = outfit_world.spawn_unit(TeamId(1), ids["core:heavy_tank"], Vec2Fx::from_ints(28, 14));
    let _ = outfit_world.step(&[]);
    let mut blink_ai = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
    let blink_out =
        blink_ai.run_tactics_loop_with_map(&outfit_world.snapshot(), &registry, Some(&map));
    let blink_ability_used = blink_out.iter().find_map(|c| match c {
        SimCommand::Player {
            command:
                PlayerCommand::UseAbility {
                    units,
                    ability,
                    target_point: Some(pt),
                    ..
                },
            ..
        } if units.contains(&spider_uid) => registry
            .ability(*ability)
            .map(|ab| (ab.code_name.as_str(), *pt)),
        _ => None,
    });
    assert!(
        blink_ability_used.is_some_and(|(code, _)| code.ends_with("modular_blink")),
        "ModularSpider with Blink installed must cast modular_blink tactically in Loop 2: {blink_out:?}"
    );
    // P2AH-017: Step the world so `snapshot.tick` genuinely advances before re-running
    // snapshot-only `run_tactics_loop_with_map` — proving optimistic cooldown tracking prevents
    // `UseAbility` spam across distinct ticks when `world == None`!
    let _ = outfit_world.step(&blink_out);
    let _ = outfit_world.step(&[]);
    let blink_out_cd =
        blink_ai.run_tactics_loop_with_map(&outfit_world.snapshot(), &registry, Some(&map));
    assert!(
        !blink_out_cd.iter().any(|c| matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::UseAbility { .. },
                ..
            }
        )),
        "modular_blink must respect cooldown and not spam on the next tick: {blink_out_cd:?}"
    );

    // Subcase B2: `nukes_enabled = true` and `anti_nuke_count == 0` -> installs AntiNuke!
    let mut nuke_cfg = MatchConfig::default_skirmish(16_012, "modular_antinuke");
    nuke_cfg.set_fog_mode(rw_types::FogMode::None);
    nuke_cfg.nukes_enabled = true;
    nuke_cfg.starting_credits = 80_000;
    let mut nuke_world =
        SimWorld::with_world(map.clone(), Arc::clone(&registry), 16_012, 2, nuke_cfg);
    let _ = nuke_world.spawn_unit(
        TeamId(0),
        ids["core:command_center"],
        Vec2Fx::from_ints(8, 8),
    );
    let nuke_spider = nuke_world
        .spawn_unit(TeamId(0), spider_type, Vec2Fx::from_ints(14, 14))
        .expect("spawn spider");
    let _ = nuke_world.step(&[]);
    let mut nuke_cmdr = AiCommander::new(TeamId(0), PlayerId(0))
        .with_difficulty(AiDifficulty::Hard)
        .with_nukes_enabled(true);
    let nuke_eco =
        nuke_cmdr.run_economy_loop_with_map(&nuke_world.snapshot(), &registry, &[], Some(&map));
    let _ = nuke_world.step(&nuke_eco);
    assert!(
        nuke_world
            .unit(nuke_spider)
            .expect("spider")
            .modular_slots
            .iter()
            .any(|s| s.kind == ModularSlotKind::AntiNuke),
        "nukes_enabled=true with 0 anti-nuke launchers should install AntiNuke module on ModularSpider"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies 350x350 dynamic waypoint trace scaling, over_cliff routing for spider/crab units, and bounded memory pruning"
)]
fn w16_p1_smart_path_advisor_350x350_over_cliff_and_memory_pruning() {
    // Part A: `350×350` cross-map SafeFlank trace must NOT truncate at 192 steps!
    let big_map = MapData::flat_industrial(350, 350);
    let mut big_pathing = PathingEngine::new(&big_map);
    big_pathing.update_danger_map(
        TeamId(0),
        &[ThreatSource {
            pos: TilePos::new(175, 175),
            radius_tiles: 12,
            ground_dps: 120,
            air_dps: 160,
            naval_dps: 0,
        }],
        &[],
    );
    let advisor_big = SmartPathAdvisor::new(true);
    let dispatch = advisor_big.submit_move_order(
        MoveOrderRequest {
            tick: Tick(100),
            team: TeamId(0),
            player: PlayerId(0),
            squad_id: SquadId(1),
            order_id: OrderId(1001),
            units: vec![UnitId::new(1, 0)],
            origin: Vec2Fx::from_ints(10, 10),
            destination: Vec2Fx::from_ints(338, 338),
            tile_size: Fixed::ONE,
            composition: SquadComposition {
                domain: MoveDomain::Air,
                unit_count: 1,
                avg_health_pct: 80,
                total_cost_value: 1_500,
                is_fragile: true,
                has_anti_air: false,
            },
            double_click: false,
            force_direct: false,
            queued: false,
        },
        &mut big_pathing,
    );
    assert!(
        dispatch.refinement_dispatched,
        "350x350 danger corridor must dispatch tactical flank refinement"
    );
    let refined = advisor_big
        .poll_refinements()
        .into_iter()
        .next()
        .expect("expected 350x350 refinement");
    assert_eq!(refined.route_policy, RoutePolicy::SafeFlank);
    let last_wp = refined
        .ghost_waypoints
        .last()
        .copied()
        .expect("non-empty waypoints");
    assert!(
        last_wp.distance(Vec2Fx::from_ints(338, 338)) <= Fixed::from_int(3),
        "350x350 flank trace must reach destination (338,338) without truncating mid-map, got {last_wp:?} ({} waypoints)",
        refined.ghost_waypoints.len()
    );
    assert!(
        refined.ghost_waypoints.len() >= 2,
        "expected multi-waypoint flank route on 350x350 map"
    );

    // Part B: `squad_supports_over_cliff` + `over_cliff` routing over a `MegastructureCliff` wall!
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let pack = ModLoader::new()
        .load_directory(&repo_root.join("mods"))
        .expect("load mods/core");
    let registry = &pack.registry;
    let ids = &pack.unit_ids_by_name;
    let make_probe = |uid: u32, ut: UnitTypeId| {
        make_unit_snapshot(
            UnitId::new(uid, 0),
            ut,
            TeamId(0),
            Vec2Fx::from_ints(10, 10),
            500,
            500,
            false,
            MoveDomain::Land,
        )
    };
    let crab_u = make_probe(1, ids["core:robot_crab"]);
    let exp_spider_u = make_probe(2, ids["core:experimental_spider"]);
    let mod_spider_u = make_probe(3, ids["core:modular_spider"]);
    let tank_u = make_probe(4, ids["core:tank"]);
    assert!(squad_supports_over_cliff(&[&crab_u], registry));
    assert!(squad_supports_over_cliff(&[&exp_spider_u], registry));
    assert!(squad_supports_over_cliff(&[&mod_spider_u], registry));
    assert!(!squad_supports_over_cliff(&[&tank_u], registry));
    assert!(!squad_supports_over_cliff(
        &[&mod_spider_u, &tank_u],
        registry
    ));

    // Cliff wall along x = 20 with a far detour gap only at y = 3..=4; units move from (10, 26) -> (30, 26).
    let mut cliff_map = MapData::flat_industrial(40, 32);
    for y in 0..32 {
        if !(3..=4).contains(&y) {
            let _ = cliff_map.set_tile(TilePos::new(20, y), TerrainKind::MegastructureCliff);
        }
    }
    let mut cliff_pathing = PathingEngine::new(&cliff_map);
    // Threat on the north detour gap forces normal tanks to notice threat, while cliff climbers walk straight!
    cliff_pathing.update_danger_map(
        TeamId(0),
        &[ThreatSource {
            pos: TilePos::new(20, 4),
            radius_tiles: 3,
            ground_dps: 140,
            air_dps: 0,
            naval_dps: 0,
        }],
        &[],
    );
    let make_cliff_req = |oid: u64| MoveOrderRequest {
        tick: Tick(200),
        team: TeamId(0),
        player: PlayerId(0),
        squad_id: SquadId(u32::try_from(oid).expect("oid")),
        order_id: OrderId(oid),
        units: vec![UnitId::new(10, 0)],
        origin: Vec2Fx::from_ints(10, 26),
        destination: Vec2Fx::from_ints(30, 26),
        tile_size: Fixed::ONE,
        composition: SquadComposition {
            domain: MoveDomain::Land,
            unit_count: 1,
            avg_health_pct: 90,
            total_cost_value: 4_000,
            is_fragile: false,
            has_anti_air: false,
        },
        double_click: false,
        force_direct: false,
        queued: false,
    };
    let advisor_cliff = SmartPathAdvisor::new(true);
    let disp_climb = advisor_cliff.submit_move_order_ext(
        make_cliff_req(1),
        &mut cliff_pathing,
        None,
        40,
        32,
        SquadTacticalContext::default(),
        true,
    );
    let disp_land = advisor_cliff.submit_move_order_ext(
        make_cliff_req(2),
        &mut cliff_pathing,
        None,
        40,
        32,
        SquadTacticalContext::default(),
        false,
    );
    assert!(
        !disp_climb.refinement_dispatched,
        "over_cliff=true spider should cross cliff at y=26 cleanly without hitting the north-gap threat"
    );
    assert!(
        disp_land.refinement_dispatched,
        "over_cliff=false tank must detour through the threatened north gap at y=4 and dispatch flank refinement"
    );

    // Part C: Memory leak pruning bounds `SharedAdvisorState` maps cleanly!
    let advisor_mem = SmartPathAdvisor::new(true);
    let mut flat_pathing = PathingEngine::new(&MapData::flat_industrial(32, 32));
    for i in 1_u32..=2_400 {
        let uid = UnitId::new(i, 0);
        let _ = advisor_mem.submit_move_order(
            MoveOrderRequest {
                tick: Tick(u64::from(i)),
                team: TeamId(0),
                player: PlayerId(0),
                squad_id: SquadId(i),
                order_id: OrderId(u64::from(i)),
                units: vec![uid],
                origin: Vec2Fx::from_ints(4, 4),
                destination: Vec2Fx::from_ints(20, 20),
                tile_size: Fixed::ONE,
                composition: SquadComposition {
                    domain: MoveDomain::Land,
                    unit_count: 1,
                    avg_health_pct: 100,
                    total_cost_value: 350,
                    is_fragile: false,
                    has_anti_air: false,
                },
                double_click: false,
                force_direct: false,
                queued: false,
            },
            &mut flat_pathing,
        );
    }
    let (squads_capped, units_capped, _) = advisor_mem.tracked_state_counts();
    assert!(
        squads_capped <= 2_048,
        "auto-eviction cap must bound latest_order_by_squad <= 2048, got {squads_capped}"
    );
    assert!(units_capped <= 8_192);

    // Explicit `prune_stale_state` retains ONLY live units (2 units live) and prunes dead/expired!
    let live: std::collections::BTreeSet<UnitId> = [UnitId::new(2_399, 0), UnitId::new(2_400, 0)]
        .into_iter()
        .collect();
    advisor_mem.prune_stale_state(Tick(30_000), &live);
    let (squads_after, units_after, checks_after) = advisor_mem.tracked_state_counts();
    assert_eq!(
        squads_after, 0,
        "expired squads > 18,000 ticks must be pruned"
    );
    assert_eq!(
        units_after, 0,
        "expired unit orders > 18,000 ticks must be pruned"
    );
    assert_eq!(checks_after, 0, "expired ambush checks must be pruned");
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies transport never re-boards landed enemy-island tanks, exclude_island drops across narrow straits, and air_factory_t1->t2 bucket-0 priority"
)]
fn w16_p1_transport_no_reboard_exclude_home_island_and_dropship_t2_priority() {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let pack = ModLoader::new()
        .load_directory(&repo_root.join("mods"))
        .expect("load mods/core");
    let registry = Arc::new(pack.registry);
    let ids = &pack.unit_ids_by_name;

    // Part A: Empty Dropship hovering on the enemy east island right next to freshly landed
    // friendly tanks MUST NEVER re-board them! Instead it shuttles back west toward home tanks!
    let mut two_islands = MapData::new(48, 32, TerrainKind::DeepWater)
        .with_name("no_reboard_test")
        .with_biome(BiomeKind::DarkArchipelago);
    for y in 8..=22 {
        for x in 4..=14 {
            let _ = two_islands.set_tile(TilePos::new(x, y), TerrainKind::IndustrialFloor);
        }
        for x in 32..=42 {
            let _ = two_islands.set_tile(TilePos::new(x, y), TerrainKind::IndustrialFloor);
        }
    }
    two_islands.spawns = vec![TilePos::new(8, 15), TilePos::new(38, 15)];

    let mut cfg = MatchConfig::default_skirmish(16_020, "no_reboard");
    cfg.biome = BiomeKind::DarkArchipelago;
    cfg.set_fog_mode(rw_types::FogMode::None);
    let mut world =
        SimWorld::with_world(two_islands.clone(), Arc::clone(&registry), 16_020, 2, cfg);
    let _ = world.spawn_unit(
        TeamId(0),
        ids["core:command_center"],
        Vec2Fx::from_ints(7, 15),
    );
    let dropship = world
        .spawn_unit(TeamId(0), ids["core:dropship"], Vec2Fx::from_ints(34, 15))
        .expect("dropship on east island");
    let landed_tank1 = world
        .spawn_unit(TeamId(0), ids["core:tank"], Vec2Fx::from_ints(34, 14))
        .expect("landed tank1");
    let landed_tank2 = world
        .spawn_unit(TeamId(0), ids["core:tank"], Vec2Fx::from_ints(34, 16))
        .expect("landed tank2");
    let home_tank = world
        .spawn_unit(TeamId(0), ids["core:tank"], Vec2Fx::from_ints(11, 15))
        .expect("waiting home tank");
    let _ = world.spawn_unit(
        TeamId(1),
        ids["core:extractor_t1"],
        Vec2Fx::from_ints(40, 15),
    );
    let _ = world.step(&[]);

    let mut transport_ai =
        AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
    let tac_out =
        transport_ai.run_tactics_loop_with_map(&world.snapshot(), &registry, Some(&two_islands));
    let reboarded_landed = tac_out.iter().any(|c| {
        matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::LoadTransport { passengers, .. },
                ..
            } if passengers.contains(&landed_tank1) || passengers.contains(&landed_tank2)
        )
    });
    assert!(
        !reboarded_landed,
        "empty Dropship on enemy island MUST NEVER re-board freshly landed tanks: {tac_out:?}"
    );
    let shuttled_home = tac_out.iter().any(|c| {
        matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::Move { units, destination, .. },
                ..
            } if units.contains(&dropship) && destination.x <= Fixed::from_int(15)
        ) || matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::LoadTransport { passengers, .. },
                ..
            } if passengers.contains(&home_tank)
        )
    });
    assert!(
        shuttled_home,
        "empty Dropship should shuttle back toward home-island tank {home_tank:?}: {tac_out:?}"
    );

    // Part B: Narrow strait target over water closer to `home_island` than enemy island MUST
    // exclude `home_island` and unload on the enemy island!
    let mut strait_map = MapData::new(40, 24, TerrainKind::DeepWater)
        .with_name("narrow_strait")
        .with_biome(BiomeKind::DarkArchipelago);
    for y in 4..=18 {
        for x in 4..=14 {
            let _ = strait_map.set_tile(TilePos::new(x, y), TerrainKind::IndustrialFloor);
        }
        for x in 20..=34 {
            let _ = strait_map.set_tile(TilePos::new(x, y), TerrainKind::IndustrialFloor);
        }
    }
    strait_map.spawns = vec![TilePos::new(8, 12), TilePos::new(28, 12)];
    let mut strait_snap = make_minimal_snapshot(
        Tick(120),
        2_000,
        vec![
            make_unit_snapshot(
                UnitId::new(1, 0),
                ids["core:command_center"],
                TeamId(0),
                Vec2Fx::from_ints(8, 12),
                3_000,
                3_000,
                true,
                MoveDomain::Land,
            ),
            {
                let mut d = make_unit_snapshot(
                    UnitId::new(2, 0),
                    ids["core:dropship"],
                    TeamId(0),
                    Vec2Fx::from_ints(12, 12),
                    1_200,
                    1_200,
                    false,
                    MoveDomain::Air,
                );
                d.passenger_count = 2;
                d
            },
            // Enemy warship sitting in the strait at x=16 (2 tiles from home x=14, 4 tiles from enemy x=20)!
            make_unit_snapshot(
                UnitId::new(90, 0),
                ids["core:gunboat"],
                TeamId(1),
                Vec2Fx::from_ints(16, 12),
                400,
                400,
                false,
                MoveDomain::Naval,
            ),
        ],
    );
    strait_snap.map_width = 40;
    strait_snap.map_height = 24;
    strait_snap.biome = BiomeKind::DarkArchipelago;
    let mut strait_ai =
        AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
    let strait_out =
        strait_ai.run_tactics_loop_with_map(&strait_snap, &registry, Some(&strait_map));
    let unload_dest = strait_out.iter().find_map(|c| match c {
        SimCommand::Player {
            command: PlayerCommand::UnloadTransport { destination, .. },
            ..
        } => Some(*destination),
        _ => None,
    });
    assert!(
        unload_dest.is_some_and(|dest| dest.x >= Fixed::from_int(20)),
        "across-water UnloadTransport MUST exclude home_island (x<=14) and land on enemy island (x>=20), got {unload_dest:?}"
    );

    // Part C: `air_factory_t1 -> air_factory_t2` stays priority bucket 0 on water maps even when
    // `sea_factory_t2` already exists (`t2_factory_count >= 1`, `air_t2_factory_count == 0`)!
    let mut t2_world =
        SimWorld::with_world(two_islands.clone(), Arc::clone(&registry), 16_021, 2, {
            let mut c = MatchConfig::default_skirmish(16_021, "air_t2_prio");
            c.biome = BiomeKind::DarkArchipelago;
            c.set_fog_mode(rw_types::FogMode::None);
            c.starting_credits = 2_600;
            c
        });
    let _ = t2_world.spawn_unit(
        TeamId(0),
        ids["core:command_center"],
        Vec2Fx::from_ints(7, 15),
    );
    let _ = t2_world.spawn_unit(
        TeamId(0),
        ids["core:sea_factory_t2"],
        Vec2Fx::from_ints(16, 15),
    );
    let air_t1_uid = t2_world
        .spawn_unit(
            TeamId(0),
            ids["core:air_factory_t1"],
            Vec2Fx::from_ints(10, 12),
        )
        .expect("air_factory_t1");
    let _ = t2_world.spawn_unit(
        TeamId(0),
        ids["core:extractor_t1"],
        Vec2Fx::from_ints(6, 11),
    );
    // 5 combat units so T2 factory milestone triggers cleanly!
    for i in 0_i16..5 {
        let _ = t2_world.spawn_unit(
            TeamId(0),
            ids["core:interceptor"],
            Vec2Fx::from_ints(10 + i, 18),
        );
    }
    let _ = t2_world.step(&[]);
    let mut t2_cmdr = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
    let t2_eco =
        t2_cmdr.run_economy_loop_with_map(&t2_world.snapshot(), &registry, &[], Some(&two_islands));
    assert!(
        t2_eco.iter().any(|c| matches!(
            c,
            SimCommand::UpgradeStructure {
                structure,
                target_type,
                ..
            } | SimCommand::Player {
                command: PlayerCommand::UpgradeStructure {
                    structure,
                    target_type,
                },
                ..
            } if *structure == air_t1_uid && *target_type == ids["core:air_factory_t2"]
        )),
        "water map with existing sea_factory_t2 and air_t2==0 MUST prioritize upgrading air_factory_t1 -> air_factory_t2 immediately: {t2_eco:?}"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies multi-silo dynamic 13.0t nuke min_range, 350x350 scouting grid scaling, and $0 credits Loop 1 handling"
)]
fn w16_p2_multi_silo_nuke_min_range_large_scout_grid_and_zero_credits() {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let pack = ModLoader::new()
        .load_directory(&repo_root.join("mods"))
        .expect("load mods/core");
    let registry = Arc::new(pack.registry);
    let ids = &pack.unit_ids_by_name;
    let catalog = RegistryCatalog::from_registry(&registry);

    // Part A: Dynamic `nuke_min_range == 13.0t` + multi-silo scan!
    let nuke_entry = catalog
        .get(ids["core:nuke_launcher"])
        .expect("nuke_launcher");
    assert_eq!(
        nuke_entry.nuke_min_range,
        Fixed::from_int(13),
        "nuke_launcher min_range must dynamically reflect 13.0t"
    );

    // Silo 0 is ONLY 8t from enemy cluster (< 13.0t min_range!), while Silo 1 is 30t away (>= 13.0t)!
    // Friendly CC is safely at (8, 8) (> 18t from enemies at (42, 42)).
    let silo0_id = UnitId::new(10, 0);
    let silo1_id = UnitId::new(11, 0);
    let make_nuke_snap = |silo0_pos: Vec2Fx, include_silo1: bool| {
        let mut units = vec![
            make_unit_snapshot(
                UnitId::new(1, 0),
                ids["core:command_center"],
                TeamId(0),
                Vec2Fx::from_ints(8, 8),
                3_000,
                3_000,
                true,
                MoveDomain::Land,
            ),
            {
                let mut s = make_unit_snapshot(
                    silo0_id,
                    ids["core:nuke_launcher"],
                    TeamId(0),
                    silo0_pos,
                    1_000,
                    1_000,
                    true,
                    MoveDomain::Land,
                );
                s.stored_nukes = 1;
                s
            },
        ];
        if include_silo1 {
            let mut s1 = make_unit_snapshot(
                silo1_id,
                ids["core:nuke_launcher"],
                TeamId(0),
                Vec2Fx::from_ints(12, 12),
                1_000,
                1_000,
                true,
                MoveDomain::Land,
            );
            s1.stored_nukes = 1;
            units.push(s1);
        }
        // Enemy cluster at (42, 42) — well outside 18t of friendly structures when silo0 is far,
        // wait: silo0 at (34, 42) is 8t from (42, 42) which is inside 18t friendly safety radius!
        // Put silo0 at (20, 42) (22t from target >= 18t friendly safety) for the 15t test, and for
        // the multi-silo test place Silo0 as a mobile-free silo? Wait: friendly structure safety is 18t!
        // So place Silo0 at (42, 23) (19t from enemy at (42, 42), > 18t safety, AND test custom min_range OR
        // test with enemy cluster at (42, 42), Silo0 at (42, 27) — wait: 15t < 18t safety!
        // Let's verify BOTH:
        // (1) Multi-silo: Silo 0 has 19t safety cleared? No, `NUKE_FRIENDLY_SAFETY_RADIUS_TILES = 18`!
        // Wait: if Silo0 is 8t from enemy, it's < 18t safety anyway; to test `nuke_min_range` specifically
        // against multi-silo when Silo0 fails `min_range` while Silo1 passes, use a custom registry proto
        // with `min_range = 28.0t` where Silo0 is 22t away (passes 18t safety, fails 28t min_range)
        // and Silo1 is 40t away (passes BOTH 18t safety AND 28t min_range)!
        for i in 0_i16..3 {
            units.push(make_unit_snapshot(
                UnitId::new(90 + u32::try_from(i).expect("i"), 0),
                ids["core:heavy_tank"],
                TeamId(1),
                Vec2Fx::from_ints(52 + i, 52),
                600,
                600,
                false,
                MoveDomain::Land,
            ));
        }
        make_minimal_snapshot(Tick(120), 2_000, units)
    };
    let mut custom_reg = (*registry).clone();
    if let Some(proto) = custom_reg
        .units
        .iter_mut()
        .find(|u| u.id == ids["core:nuke_launcher"])
    {
        proto.traits.nuke_spec = Some(rw_types::NukeSpecProto {
            build_cost: 11_000,
            build_ticks: 3_333,
            max_stored: 4,
            core_damage: 5_400,
            splash_damage: 1_800,
            splash_radius: Fixed::from_int(13),
            launch_speed: Fixed::from_int(8),
            min_range: Some(Fixed::from_int(28)),
            ..Default::default()
        });
    }
    let multi_silo_snap = make_nuke_snap(Vec2Fx::from_ints(30, 52), true);
    let mut nuke_cmdr = AiCommander::new(TeamId(0), PlayerId(0))
        .with_difficulty(AiDifficulty::Hard)
        .with_nukes_enabled(true);
    let multi_cmds = nuke_cmdr.run_tactics_loop(&multi_silo_snap, &custom_reg);
    let launched_silo = multi_cmds.iter().find_map(|c| match c {
        SimCommand::Player {
            command: PlayerCommand::LaunchNuke { silo, .. },
            ..
        } => Some(*silo),
        _ => None,
    });
    assert_eq!(
        launched_silo,
        Some(silo1_id),
        "when Silo 0 (22t) fails dynamic min_range (28t), Loop 2 MUST pick valid Silo 1 (40t): {multi_cmds:?}"
    );
    // And with `min_range = 13t`, Silo 0 alone at 20t (which would have been blocked
    // by old hardcoded `22.5t`!) CAN launch cleanly!
    let core_silo0_snap = make_nuke_snap(Vec2Fx::from_ints(32, 52), false);
    let mut core_nuke_ai = AiCommander::new(TeamId(0), PlayerId(0))
        .with_difficulty(AiDifficulty::Hard)
        .with_nukes_enabled(true);
    let core_nuke_out = core_nuke_ai.run_tactics_loop(&core_silo0_snap, &registry);
    assert!(
        core_nuke_out.iter().any(|c| matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::LaunchNuke { silo, .. },
                ..
            } if *silo == silo0_id
        )),
        "with dynamic 13.0t min_range, Silo 0 at 20t MUST launch (old 22.5t hardcode blocked it): {core_nuke_out:?}"
    );

    // Part B: Large `350×350` scouting grid scales to `10 × 10 = 100` sectors!
    let mut big_fog_snap = make_minimal_snapshot(Tick(10), 1_000, Vec::new());
    big_fog_snap.map_width = 350;
    big_fog_snap.map_height = 350;
    big_fog_snap.fog = vec![make_team_fog(350, 350, TeamId(0))];
    let perception_big = TeamPerception::from_snapshot(&big_fog_snap, TeamId(0), &registry, None);
    assert_eq!(
        perception_big.unexplored_sectors.len(),
        100,
        "350x350 map must scale scouting grid to 10x10 = 100 sectors"
    );

    // Part C: `$0` credits Loop 1 runs cleanly without panicking!
    let zero_cred_snap = make_minimal_snapshot(
        Tick(120),
        0,
        vec![
            make_unit_snapshot(
                UnitId::new(1, 0),
                ids["core:command_center"],
                TeamId(0),
                Vec2Fx::from_ints(8, 8),
                3_000,
                3_000,
                true,
                MoveDomain::Land,
            ),
            make_unit_snapshot(
                UnitId::new(2, 0),
                ids["core:builder"],
                TeamId(0),
                Vec2Fx::from_ints(10, 8),
                160,
                160,
                false,
                MoveDomain::Land,
            ),
        ],
    );
    let mut zero_cmdr =
        AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
    let zero_out = zero_cmdr.run_economy_loop(&zero_cred_snap, &registry, &[]);
    assert!(
        zero_out.is_empty(),
        "$0 credits Loop 1 must skip unaffordable structures cleanly: {zero_out:?}"
    );
}

#[test]
fn w17_intel_difficulty_all_accessors_monotonic() {
    use rw_types::AiPosture;

    let tiers = AiDifficulty::ALL;
    assert_eq!(tiers.len(), 6);
    for (i, &d) in tiers.iter().enumerate() {
        assert_ne!(d.label(), "");
        assert_eq!(d.next(), tiers[(i + 1) % tiers.len()]);
        assert_eq!(d.prev(), tiers[(i + tiers.len() - 1) % tiers.len()]);
    }

    // Strict/weak monotonic progression checks across ALL 23+ `AiDifficulty` accessors!
    for w in tiers.windows(2) {
        let (lo, hi) = (w[0], w[1]);
        assert!(lo.income_multiplier_pct() < hi.income_multiplier_pct());
        assert!(lo.max_extractors() <= hi.max_extractors());
        assert!(lo.max_factories() <= hi.max_factories());
        assert!(lo.max_parallel_builds_per_tick() <= hi.max_parallel_builds_per_tick());
        assert!(lo.max_parallel_queues_per_tick() <= hi.max_parallel_queues_per_tick());
        assert!(lo.first_attack_grace_ticks() >= hi.first_attack_grace_ticks());
        assert!(lo.max_combat_units() < hi.max_combat_units());
        assert!(lo.target_builder_count() < hi.target_builder_count());
        assert!(lo.max_fabricators() < hi.max_fabricators());
        assert!(lo.min_attack_wave_size() < hi.min_attack_wave_size());
        assert!(lo.naval_attack_wave_size() <= hi.naval_attack_wave_size());
        assert!(lo.defense_squad_size() <= hi.defense_squad_size());
        assert!(lo.zone_build_cooldown_ticks() >= hi.zone_build_cooldown_ticks());
        assert!(lo.max_aa_turrets_per_zone() <= hi.max_aa_turrets_per_zone());
        assert!(lo.expansion_cooldown_ticks() >= hi.expansion_cooldown_ticks());
        assert!(lo.economy_cadence_ticks() >= hi.economy_cadence_ticks());
        assert!(lo.tactics_cadence_ticks() >= hi.tactics_cadence_ticks());
        assert!(lo.strategy_cadence_ticks() >= hi.strategy_cadence_ticks());
        assert!(lo.max_tech_tier() <= hi.max_tech_tier());
        assert!(u8::from(lo.allows_experimentals()) <= u8::from(hi.allows_experimentals()));
        assert!(u8::from(lo.uses_nukes()) <= u8::from(hi.uses_nukes()));
        assert!(
            u8::from(lo.prioritizes_anti_nuke_and_defense())
                <= u8::from(hi.prioritizes_anti_nuke_and_defense())
        );
        assert!(
            u8::from(lo.uses_upgrades_and_reclaim()) <= u8::from(hi.uses_upgrades_and_reclaim())
        );
        assert!(u8::from(lo.uses_abilities()) <= u8::from(hi.uses_abilities()));
        assert!(u8::from(lo.uses_flanking()) <= u8::from(hi.uses_flanking()));
        assert!(u8::from(lo.uses_intel_memory()) <= u8::from(hi.uses_intel_memory()));
        assert!(u8::from(lo.uses_active_scouting()) <= u8::from(hi.uses_active_scouting()));
    }

    // Wave escalation, naval/defense sizing, cooldowns, and posture modulation!
    assert_eq!(AiDifficulty::VeryEasy.assault_wave_size_for_wave(0), 2);
    assert_eq!(AiDifficulty::VeryEasy.assault_wave_size_for_wave(3), 3);
    assert_eq!(AiDifficulty::Medium.assault_wave_size_for_wave(0), 3);
    assert_eq!(AiDifficulty::Medium.assault_wave_size_for_wave(2), 5);
    assert_eq!(AiDifficulty::Medium.assault_wave_size_for_wave(5), 7);
    assert_eq!(AiDifficulty::Hard.assault_wave_size_for_wave(0), 4);
    assert_eq!(AiDifficulty::Hard.assault_wave_size_for_wave(2), 6);
    assert_eq!(AiDifficulty::Hard.assault_wave_size_for_wave(5), 8);
    assert_eq!(AiDifficulty::VeryHard.assault_wave_size_for_wave(0), 5);
    assert_eq!(AiDifficulty::VeryHard.assault_wave_size_for_wave(2), 7);
    assert_eq!(AiDifficulty::VeryHard.assault_wave_size_for_wave(5), 10);
    assert_eq!(AiDifficulty::Impossible.assault_wave_size_for_wave(0), 3);
    assert_eq!(AiDifficulty::Impossible.assault_wave_size_for_wave(2), 5);
    assert_eq!(AiDifficulty::Impossible.assault_wave_size_for_wave(5), 14);
    assert_eq!(AiDifficulty::Impossible.assault_wave_size_for_wave(25), 18);
    assert_eq!(AiDifficulty::Medium.naval_attack_wave_size(), 5);
    assert_eq!(AiDifficulty::Impossible.naval_attack_wave_size(), 10);
    assert_eq!(AiDifficulty::Medium.defense_squad_size(), 8);
    assert_eq!(AiDifficulty::Impossible.defense_squad_size(), 10);
    assert_eq!(AiDifficulty::Hard.zone_build_cooldown_ticks(), 270);
    assert_eq!(AiDifficulty::Impossible.zone_build_cooldown_ticks(), 190);
    assert_eq!(AiDifficulty::Hard.max_aa_turrets_per_zone(), 3);
    assert_eq!(AiDifficulty::Impossible.max_aa_turrets_per_zone(), 4);
    assert_eq!(AiDifficulty::Hard.expansion_cooldown_ticks(), 2_000);
    assert_eq!(AiDifficulty::Impossible.expansion_cooldown_ticks(), 400);
    assert_eq!(
        AiDifficulty::Hard.effective_assault_wave_size(0, AiPosture::Turtle, false),
        None
    );
    assert_eq!(
        AiDifficulty::Hard.effective_assault_wave_size(0, AiPosture::Harass, false),
        Some(2)
    );
    assert_eq!(
        AiDifficulty::Impossible.effective_assault_wave_size(0, AiPosture::TimingPush, false),
        Some(4)
    );
    assert_eq!(
        AiDifficulty::Impossible.effective_assault_wave_size(5, AiPosture::TimingPush, false),
        Some(17)
    );
    assert_eq!(
        AiDifficulty::ALL.map(AiDifficulty::allows_experimentals),
        [false, false, false, false, true, true]
    );
    assert!(AiDifficulty::Hard.allows_experimental_factory_in_context(
        AiPosture::TechRush,
        16_000,
        0
    ));
    assert!(!AiDifficulty::Hard.allows_experimental_factory_in_context(AiPosture::Boom, 16_000, 0));
    assert!(AiDifficulty::VeryHard.allows_experimental_units_in_context(
        AiPosture::Boom,
        2_000,
        true
    ));
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies Wave 19 P1-1 reclaim dispatch when unaffordable or affordable bucket <= 2 upgrades exist"
)]
fn w19_p1_1_loop1_reclaim_executes_when_unaffordable_bucket_le2_upgrade_exists() {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let pack = ModLoader::new()
        .load_directory(&repo_root.join("mods"))
        .expect("load mods/core");
    let registry = Arc::new(pack.registry);
    let ids = &pack.unit_ids_by_name;
    let map = MapData::flat_industrial(64, 64);

    let builder_id = UnitId::new(4, 0);
    let wreck_pos = Vec2Fx::from_ints(14, 10);
    let build_snap = || {
        let mut snap = make_minimal_snapshot(
            Tick(1_800),
            200, // Unaffordable for $1,400 extractor_t1 -> extractor_t2 (bucket 1 <= 2) & structures!
            vec![
                make_unit_snapshot(
                    UnitId::new(1, 0),
                    ids["core:command_center"],
                    TeamId(0),
                    Vec2Fx::from_ints(8, 8),
                    4_000,
                    4_000,
                    true,
                    MoveDomain::Land,
                ),
                make_unit_snapshot(
                    UnitId::new(2, 0),
                    ids["core:land_factory_t1"],
                    TeamId(0),
                    Vec2Fx::from_ints(8, 14),
                    1_200,
                    1_200,
                    true,
                    MoveDomain::Land,
                ),
                make_unit_snapshot(
                    UnitId::new(3, 0),
                    ids["core:extractor_t1"],
                    TeamId(0),
                    Vec2Fx::from_ints(12, 8),
                    800,
                    800,
                    true,
                    MoveDomain::Land,
                ),
                make_unit_snapshot(
                    builder_id,
                    ids["core:builder"],
                    TeamId(0),
                    Vec2Fx::from_ints(12, 10),
                    300,
                    300,
                    false,
                    MoveDomain::Land,
                ),
                // Combat units so extractor upgrade milestone / bucket 1 is active
                make_unit_snapshot(
                    UnitId::new(5, 0),
                    ids["core:tank"],
                    TeamId(0),
                    Vec2Fx::from_ints(16, 16),
                    420,
                    420,
                    false,
                    MoveDomain::Land,
                ),
                make_unit_snapshot(
                    UnitId::new(6, 0),
                    ids["core:tank"],
                    TeamId(0),
                    Vec2Fx::from_ints(17, 16),
                    420,
                    420,
                    false,
                    MoveDomain::Land,
                ),
                make_unit_snapshot(
                    UnitId::new(7, 0),
                    ids["core:tank"],
                    TeamId(0),
                    Vec2Fx::from_ints(18, 16),
                    420,
                    420,
                    false,
                    MoveDomain::Land,
                ),
                make_unit_snapshot(
                    UnitId::new(8, 0),
                    ids["core:tank"],
                    TeamId(0),
                    Vec2Fx::from_ints(19, 16),
                    420,
                    420,
                    false,
                    MoveDomain::Land,
                ),
            ],
        );
        snap.wrecks = vec![WreckSnapshot {
            id: WreckId::new(1, 0),
            pos: wreck_pos,
            heading: AngleFx::ZERO,
            remaining_credits: 450,
            max_credits: 450,
            unit_type: ids["core:tank"],
        }];
        snap
    };

    // Case 1: credits=$200 < $1,400 extractor T1->T2 upgrade (bucket 1 <= 2) + nearby wreck=$450
    // -> Loop 1 MUST dispatch idle builder to Reclaim!
    for diff in [AiDifficulty::Easy, AiDifficulty::Medium, AiDifficulty::Hard] {
        let mut commander = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(diff);
        let snap = build_snap();
        let eco_orders = commander.run_economy_loop_with_map(&snap, &registry, &[], Some(&map));
        assert!(
            eco_orders.iter().any(|c| matches!(
                c,
                SimCommand::Player {
                    command: PlayerCommand::ReclaimTarget {
                        builders,
                        target_wreck: Some(wid),
                        target_unit: None,
                        ..
                    },
                    ..
                } if builders.contains(&builder_id) && *wid == WreckId::new(1, 0)
            )),
            "[{diff:?}] Loop 1 MUST emit ReclaimTarget even when unaffordable bucket <= 2 upgrade exists: {eco_orders:?}"
        );
    }

    // Case 2: At $3,000 credits, affordable bucket 1 upgrade runs cleanly alongside economy actions.
    let mut snap_rich = build_snap();
    snap_rich.teams[0].credits = 3_000;
    snap_rich.players[0].credits = 3_000;
    let mut rich_commander =
        AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
    let rich_orders =
        rich_commander.run_economy_loop_with_map(&snap_rich, &registry, &[], Some(&map));
    assert!(
        rich_orders.iter().any(|c| matches!(
            c,
            SimCommand::UpgradeStructure { .. }
                | SimCommand::Player {
                    command: PlayerCommand::UpgradeStructure { .. },
                    ..
                }
        )),
        "expected bucket 1 pre-structure upgrade to run at $3,000: {rich_orders:?}"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies Wave 19 P1-2 nukes_enabled=false anti-nuke & ordnance gating across Hard/VeryHard/Impossible, mobile ordnance carriers, and live SimWorld"
)]
fn w19_p1_2_nukes_enabled_false_never_builds_anti_nuke_or_loops_ordnance_ammo() {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let pack = ModLoader::new()
        .load_directory(&repo_root.join("mods"))
        .expect("load mods/core");
    let registry = Arc::new(pack.registry);
    let ids = &pack.unit_ids_by_name;
    let anti_nuke_id = ids["core:anti_nuke_defense"];
    let nuke_silo_id = ids["core:nuke_launcher"];
    let exp_fac_id = ids["core:experimental_factory"];
    let t2_eng_id = ids["core:combat_engineer"];
    let land_fac_id = ids["core:land_factory_t2"];
    let cc_id = ids["core:command_center"];
    let exp_tank_id = ids["core:experimental_tank"];
    let nautilus_id = ids["core:nautilus"];
    let carrier_id = ids["core:carrier"];
    let map = MapData::flat_industrial(64, 64);

    // Build a late-game snapshot with NO anti-nuke (tests AntiNukeLauncher milestone & construction),
    // OR WITH pre-existing empty anti-nuke + nautilus + carrier (tests OrdnanceAmmo & QueueAntiNuke).
    let build_late_snap = |credits: i32, with_empty_ordnance_carriers: bool| {
        let mut units = vec![
            make_unit_snapshot(
                UnitId::new(1, 0),
                cc_id,
                TeamId(0),
                Vec2Fx::from_ints(8, 8),
                4_000,
                4_000,
                true,
                MoveDomain::Land,
            ),
            make_unit_snapshot(
                UnitId::new(2, 0),
                t2_eng_id,
                TeamId(0),
                Vec2Fx::from_ints(10, 10),
                600,
                600,
                false,
                MoveDomain::Land,
            ),
            make_unit_snapshot(
                UnitId::new(3, 0),
                exp_fac_id,
                TeamId(0),
                Vec2Fx::from_ints(16, 10),
                3_500,
                3_500,
                true,
                MoveDomain::Land,
            ),
            make_unit_snapshot(
                UnitId::new(4, 0),
                land_fac_id,
                TeamId(0),
                Vec2Fx::from_ints(12, 16),
                2_000,
                2_000,
                true,
                MoveDomain::Land,
            ),
            make_unit_snapshot(
                UnitId::new(5, 0),
                exp_tank_id,
                TeamId(0),
                Vec2Fx::from_ints(20, 14),
                6_000,
                6_000,
                false,
                MoveDomain::Land,
            ),
        ];
        if with_empty_ordnance_carriers {
            let mut empty_anti = make_unit_snapshot(
                UnitId::new(6, 0),
                anti_nuke_id,
                TeamId(0),
                Vec2Fx::from_ints(14, 14),
                1_800,
                1_800,
                true,
                MoveDomain::Land,
            );
            empty_anti.stored_anti_nukes = 0;
            let mut empty_nautilus = make_unit_snapshot(
                UnitId::new(7, 0),
                nautilus_id,
                TeamId(0),
                Vec2Fx::from_ints(24, 20),
                4_000,
                4_000,
                false,
                MoveDomain::Naval,
            );
            empty_nautilus.stored_anti_nukes = 0;
            let mut empty_carrier = make_unit_snapshot(
                UnitId::new(8, 0),
                carrier_id,
                TeamId(0),
                Vec2Fx::from_ints(28, 20),
                5_000,
                5_000,
                false,
                MoveDomain::Naval,
            );
            empty_carrier.stored_anti_nukes = 0;
            units.push(empty_anti);
            units.push(empty_nautilus);
            units.push(empty_carrier);
        }
        let mut snap = make_minimal_snapshot(Tick(12_000), credits, units);
        snap.teams[0].income_per_sec = 260;
        snap.players[0].income_per_sec = 260;
        snap
    };

    for difficulty in [
        AiDifficulty::Hard,
        AiDifficulty::VeryHard,
        AiDifficulty::Impossible,
    ] {
        // Subcase A: No anti-nuke built, $25,000 credits, nukes_enabled=false -> MUST NEVER
        // build anti_nuke_defense or nuke_launcher!
        let mut ai_no_anti = AiCommander::new(TeamId(0), PlayerId(0))
            .with_difficulty(difficulty)
            .with_nukes_enabled(false);
        let snap_a = build_late_snap(25_000, false);
        let orders_a = ai_no_anti.run_economy_loop_with_map(&snap_a, &registry, &[], Some(&map));
        for cmd in &orders_a {
            assert!(
                !matches!(
                    cmd,
                    SimCommand::Player {
                        command: PlayerCommand::BuildStructure { structure_type, .. },
                        ..
                    } if *structure_type == anti_nuke_id || *structure_type == nuke_silo_id
                ),
                "[{difficulty:?}] emitted BuildStructure(anti_nuke/nuke) with nukes_enabled=false: {cmd:?}"
            );
            assert!(
                !matches!(
                    cmd,
                    SimCommand::Player {
                        command: PlayerCommand::QueueAntiNuke { .. }
                            | PlayerCommand::QueueNukeMissile { .. },
                        ..
                    }
                ),
                "[{difficulty:?}] emitted ordnance queue with nukes_enabled=false: {cmd:?}"
            );
        }

        // Subcase B: Existing empty anti_nuke_defense + nautilus + carrier -> MUST NEVER emit
        // QueueAntiNuke for static OR mobile launchers!
        let mut ai_empty_carriers = AiCommander::new(TeamId(0), PlayerId(0))
            .with_difficulty(difficulty)
            .with_nukes_enabled(false);
        let snap_b = build_late_snap(25_000, true);
        let orders_b =
            ai_empty_carriers.run_economy_loop_with_map(&snap_b, &registry, &[], Some(&map));
        assert!(
            !orders_b.iter().any(|c| matches!(
                c,
                SimCommand::Player {
                    command: PlayerCommand::QueueAntiNuke { .. },
                    ..
                }
            )),
            "[{difficulty:?}] emitted QueueAntiNuke for anti_nuke/nautilus/carrier with nukes_enabled=false: {orders_b:?}"
        );
        assert!(
            orders_b.iter().any(|c| matches!(
                c,
                SimCommand::Player {
                    command: PlayerCommand::QueueProduction { .. },
                    ..
                }
            )),
            "[{difficulty:?}] must spend on real unit production instead of stalling on OrdnanceAmmo: {orders_b:?}"
        );
    }

    // Subcase C: Live SimWorld integration (`cfg.nukes_enabled = false`) with NO anti-nuke AND
    // empty `nautilus` + `carrier`, stepped 300 ticks on Hard, VeryHard, Impossible:
    // proves ZERO anti_nuke_defense builds, ZERO QueueAntiNuke spam, and active real spending!
    for difficulty in [
        AiDifficulty::Hard,
        AiDifficulty::VeryHard,
        AiDifficulty::Impossible,
    ] {
        let mut cfg = MatchConfig::default_skirmish(0x0019_0002, "no_anti_nuke_loop");
        cfg.nukes_enabled = false;
        cfg.starting_credits = 20_000;
        let mut world = SimWorld::with_world(map.clone(), Arc::clone(&registry), cfg.seed, 2, cfg);
        let _ = world.step(&[
            SimCommand::SandboxSpawnUnit {
                team: TeamId(0),
                owner: None,
                unit_type: cc_id,
                pos: Vec2Fx::from_ints(10, 10),
                count: 1,
            },
            SimCommand::SandboxSpawnUnit {
                team: TeamId(0),
                owner: None,
                unit_type: t2_eng_id,
                pos: Vec2Fx::from_ints(14, 10),
                count: 1,
            },
            SimCommand::SandboxSpawnUnit {
                team: TeamId(0),
                owner: None,
                unit_type: exp_fac_id,
                pos: Vec2Fx::from_ints(20, 10),
                count: 1,
            },
            SimCommand::SandboxSpawnUnit {
                team: TeamId(0),
                owner: None,
                unit_type: land_fac_id,
                pos: Vec2Fx::from_ints(10, 18),
                count: 1,
            },
            SimCommand::SandboxSpawnUnit {
                team: TeamId(0),
                owner: None,
                unit_type: nautilus_id,
                pos: Vec2Fx::from_ints(26, 20),
                count: 1,
            },
            SimCommand::SandboxSpawnUnit {
                team: TeamId(0),
                owner: None,
                unit_type: carrier_id,
                pos: Vec2Fx::from_ints(30, 20),
                count: 1,
            },
            SimCommand::SandboxSpawnUnit {
                team: TeamId(1),
                owner: None,
                unit_type: cc_id,
                pos: Vec2Fx::from_ints(54, 54),
                count: 1,
            },
        ]);
        let mut live_ai = AiCommander::new(TeamId(0), PlayerId(0))
            .with_difficulty(difficulty)
            .with_nukes_enabled(false);
        let mut total_queues = 0_usize;
        for _ in 0..300 {
            let cur = world.tick();
            let cmds = if live_ai.is_due_at(cur) {
                let snap = world.snapshot();
                live_ai.tick_with_map(&snap, &registry, &[], Some(&map), false)
            } else {
                Vec::new()
            };
            for c in &cmds {
                assert!(
                    !matches!(
                        c,
                        SimCommand::Player {
                            command: PlayerCommand::BuildStructure { structure_type, .. },
                            ..
                        } if *structure_type == anti_nuke_id || *structure_type == nuke_silo_id
                    ),
                    "[{difficulty:?}] live SimWorld built anti_nuke/nuke with nukes_enabled=false: {c:?}"
                );
                assert!(
                    !matches!(
                        c,
                        SimCommand::Player {
                            command: PlayerCommand::QueueAntiNuke { .. }
                                | PlayerCommand::QueueNukeMissile { .. },
                            ..
                        }
                    ),
                    "[{difficulty:?}] live SimWorld emitted QueueAntiNuke/QueueNukeMissile with nukes_enabled=false: {c:?}"
                );
                if matches!(
                    c,
                    SimCommand::Player {
                        command: PlayerCommand::QueueProduction { .. },
                        ..
                    }
                ) {
                    total_queues += 1;
                }
            }
            let _ = world.step(&cmds);
        }
        assert!(
            total_queues >= 1,
            "[{difficulty:?}] live SimWorld AI must actively produce units with nukes_enabled=false (queues={total_queues})"
        );
        assert!(
            world.team_credits(TeamId(0)) < 18_000,
            "[{difficulty:?}] live SimWorld AI must spend credits instead of hoarding $15k for Anti-Nuke (credits={})",
            world.team_credits(TeamId(0))
        );
    }
}

#[test]
fn native_commanders_only_act_on_team_information() {
    let registry = default_cyberpunk_registry();
    let unit = |id, ty, x, y, team, building, domain| {
        make_unit_snapshot(
            UnitId::new(id, 0),
            ty,
            TeamId(team),
            Vec2Fx::from_ints(x, y),
            400,
            400,
            building,
            domain,
        )
    };
    let mut base = make_minimal_snapshot(
        Tick(7500),
        4000,
        vec![
            unit(1, unit_ids::COMMAND_CENTER, 5, 5, 0, true, MoveDomain::Land),
            unit(2, unit_ids::BUILDER, 7, 5, 0, false, MoveDomain::Land),
            unit(3, unit_ids::TANK, 8, 6, 0, false, MoveDomain::Land),
            unit(4, unit_ids::GUNSHIP, 9, 6, 1, false, MoveDomain::Air),
            unit(5, unit_ids::TANK, 13, 7, 1, false, MoveDomain::Land),
            unit(
                6,
                unit_ids::COMMAND_CENTER,
                54,
                50,
                1,
                true,
                MoveDomain::Land,
            ),
        ],
    );
    let mut fog = make_team_fog(64, 64, TeamId(0));
    set_fog_rect(&mut fog.explored, 64, 0..=15, 0..=15);
    set_fog_rect(&mut fog.visible, 64, 0..=15, 0..=15);
    set_fog_rect(&mut fog.explored, 64, 52..=55, 49..=51);
    set_fog_rect(&mut fog.visible, 64, 52..=55, 49..=51);
    base.units[5].hp = 9000;
    base.units[5].max_hp = 9000;
    let play = |tier, view: &WorldRenderSnapshot, sites: &[TilePos]| {
        let mut ai = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(tier);
        let mut map = MapData::flat_industrial(64, 64).with_tile_size(Fixed::ONE);
        map.resource_nodes = sites.to_vec();
        ai.tick_with_map(view, &registry, sites, Some(&map), false)
    };
    let nodes = [TilePos::new(11, 10), TilePos::new(51, 55)];
    base.fog.clear();
    assert_eq!(play(AiDifficulty::Impossible, &base, &nodes), Vec::new());
    base.fog.push(fog);
    let mut hidden = base.clone();
    hidden.teams[1].credits = 999_999;
    hidden.teams[1].unit_count += 3;
    for id in 7..10 {
        hidden.units.push(unit(
            id,
            unit_ids::GUNSHIP,
            49,
            50,
            1,
            false,
            MoveDomain::Air,
        ));
    }
    for tier in AiDifficulty::ALL {
        let commands = play(tier, &base, &nodes[..1]);
        assert_eq!(
            commands,
            play(tier, &hidden, &nodes),
            "{tier:?} changed orders in response to hidden information"
        );
        assert!(
            commands
                .iter()
                .any(|command| matches!(command,SimCommand::Player{
            command:PlayerCommand::AttackMove{units,destination,..},..
        } if units.contains(&base.units[2].id) && *destination==base.units[4].pos)),
            "{tier:?} defenders should engage the nearby ground threat: {commands:?}"
        );
        let mut air_only = base.clone();
        air_only.units.remove(4);
        let defend = play(tier, &air_only, &nodes);
        assert!(!defend.iter().any(|command|matches!(command,SimCommand::Player{command:PlayerCommand::AttackMove{units,..},..} if units.contains(&base.units[2].id))));
    }
}

fn native_wave_fixture() -> (AiCommander, WorldRenderSnapshot, MapData, BakedRegistry) {
    let mut ai = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Medium);
    ai.set_directive(AiDirective {
        posture: rw_types::AiPosture::Boom,
        target_priority: rw_types::TargetPriority::Structure,
        ..AiDirective::default()
    });
    let unit = |id, ty, team, x, y| {
        make_unit_snapshot(
            UnitId::new(id, 0),
            ty,
            TeamId(team),
            Vec2Fx::from_ints(x, y),
            400,
            400,
            ty == unit_ids::COMMAND_CENTER,
            MoveDomain::Land,
        )
    };
    let mut snap = make_minimal_snapshot(
        Tick(600),
        4000,
        vec![
            unit(0, unit_ids::COMMAND_CENTER, 0, 5, 5),
            unit(1, unit_ids::COMMAND_CENTER, 1, 57, 56),
            unit(2, unit_ids::TANK, 0, 7, 9),
            unit(3, unit_ids::TANK, 0, 9, 9),
            unit(4, unit_ids::TANK, 0, 11, 9),
        ],
    );
    let mut fog = make_team_fog(64, 64, TeamId(0));
    set_fog_rect(&mut fog.explored, 64, 0..=63, 0..=63);
    set_fog_rect(&mut fog.visible, 64, 0..=63, 0..=63);
    snap.fog = vec![fog];
    (
        ai,
        snap,
        MapData::flat_industrial(64, 64),
        default_cyberpunk_registry(),
    )
}

#[test]
fn native_wave_counts_once_when_opening_grace_ends() {
    let (mut ai, mut snap, map, registry) = native_wave_fixture();
    let early = ai.run_tactics_loop_with_map(&snap, &registry, Some(&map));
    assert!(!early.iter().any(|c| matches!(
        c,
        SimCommand::Player {
            command: PlayerCommand::AttackMove { .. },
            ..
        }
    )));
    assert_eq!(ai.attack_wave_count(), 0);
    snap.tick = Tick(AiDifficulty::Medium.first_attack_grace_ticks());
    let ready = ai.run_tactics_loop_with_map(&snap, &registry, Some(&map));
    assert!(ready.iter().any(|c| matches!(
        c,
        SimCommand::Player {
            command: PlayerCommand::AttackMove { .. },
            ..
        }
    )));
    assert_eq!(ai.attack_wave_count(), 1);
    snap.tick = snap.tick.advancing(120);
    let _ = ai.run_tactics_loop_with_map(&snap, &registry, Some(&map));
    assert_eq!(ai.attack_wave_count(), 1);
}

#[test]
fn native_wave_rearms_after_total_losses_and_ignores_home_reserves() {
    let (mut ai, mut snap, map, registry) = native_wave_fixture();
    snap.tick = Tick(3600);
    let hq = snap.units[1].pos;
    snap.units[1].pos = Vec2Fx::from_ints(15, 8);
    let _ = ai.run_tactics_loop_with_map(&snap, &registry, Some(&map));
    assert_eq!(ai.attack_wave_count(), 0);
    snap.units[1].pos = hq;
    snap.tick = snap.tick.advancing(120);
    let _ = ai.run_tactics_loop_with_map(&snap, &registry, Some(&map));
    assert_eq!(ai.attack_wave_count(), 1);
    let units = snap.units.split_off(2);
    snap.tick = snap.tick.advancing(120);
    let _ = ai.run_tactics_loop_with_map(&snap, &registry, Some(&map));
    snap.units.extend(units);
    snap.tick = snap.tick.advancing(120);
    let _ = ai.run_tactics_loop_with_map(&snap, &registry, Some(&map));
    assert_eq!(ai.attack_wave_count(), 2);
}

#[test]
fn native_wave_stages_reinforcements_separately_from_the_front() {
    let (mut ai, mut snap, map, registry) = native_wave_fixture();
    snap.tick = Tick(3600);
    let mut recruits = snap.units[2..].to_vec();
    for unit in &mut recruits {
        unit.id.index += 3;
    }
    for unit in &mut snap.units[2..] {
        unit.pos += Vec2Fx::from_ints(36, 36);
    }
    let first = recruits.remove(0);
    let recruit_id = first.id;
    snap.units.push(first);
    let orders = ai.run_tactics_loop_with_map(&snap, &registry, Some(&map));
    let attacks = |orders: &[SimCommand], id| {
        orders.iter().any(|cmd| {
            matches!(
                cmd,
                SimCommand::Player { command: PlayerCommand::AttackMove { units, .. }, .. }
                    if units.contains(&id)
            )
        })
    };
    assert!(attacks(&orders, snap.units[2].id));
    assert!(!attacks(&orders, recruit_id));
    assert!(orders.iter().any(|cmd| matches!(
        cmd,
        SimCommand::MoveSquad { units, policy: RoutePolicy::HoldSafe, .. }
            | SimCommand::Player {
                command: PlayerCommand::MoveSquad { units, policy: RoutePolicy::HoldSafe, .. },
                ..
            }
            if units.contains(&recruit_id)
    )));

    snap.tick = snap.tick.advancing(120);
    snap.units.extend(recruits);
    let orders = ai.run_tactics_loop_with_map(&snap, &registry, Some(&map));
    assert!(snap.units[5..].iter().all(|u| attacks(&orders, u.id)));
}

#[test]
fn native_wave_local_contact_cannot_authorize_a_distant_attack() {
    let (mut ai, mut snap, map, registry) = native_wave_fixture();
    snap.units.truncate(3);
    snap.units[2].pos = Vec2Fx::from_ints(35, 9);
    let raider = Vec2Fx::from_ints(40, 9);
    snap.units.push(make_unit_snapshot(
        UnitId::new(10, 0),
        unit_ids::TANK,
        TeamId(1),
        raider,
        400,
        400,
        false,
        MoveDomain::Land,
    ));
    let orders = ai.run_tactics_loop_with_map(&snap, &registry, Some(&map));
    assert!(
        orders.iter().any(|c| matches!(
            c,
            SimCommand::Player { command: PlayerCommand::AttackMove { destination, .. }, .. }
            if *destination == raider
        )),
        "{orders:?}"
    );
    snap.units.pop();
    snap.tick = snap.tick.advancing(120);
    let regroup = ai.run_tactics_loop_with_map(&snap, &registry, Some(&map));
    assert!(
        regroup.iter().any(|c| matches!(
            c,
            SimCommand::MoveSquad { destination, policy, .. }
                | SimCommand::Player {
                    command: PlayerCommand::MoveSquad { destination, policy, .. },
                    ..
                }
            if *policy != RoutePolicy::HoldSafe
                && destination.distance(snap.units[0].pos) < Fixed::from_int(3)
        )),
        "{regroup:?}"
    );
}

#[test]
fn native_wave_prefers_an_accessible_target_over_an_isolated_headquarters() {
    let (mut ai, mut snap, mut map, registry) = native_wave_fixture();
    snap.tick = Tick(3600);
    for y in 0..64 {
        for x in 20..45 {
            assert!(map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater));
        }
    }
    let enemy = Vec2Fx::from_ints(12, 53);
    snap.units.push(make_unit_snapshot(
        UnitId::new(10, 0),
        unit_ids::TANK,
        TeamId(1),
        enemy,
        400,
        400,
        false,
        MoveDomain::Land,
    ));
    let orders = ai.run_tactics_loop_with_map(&snap, &registry, Some(&map));
    assert!(
        orders.iter().any(|c| matches!(
            c,
            SimCommand::Player { command: PlayerCommand::AttackMove { destination, .. }, .. }
            if *destination == enemy
        )),
        "{orders:?}"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies both active builder repair and Medium+ repair_bay construction"
)]
fn ai_active_builder_repairs_damaged_structure_and_builds_repair_bay() {
    let registry = default_cyberpunk_registry();
    let map = MapData::flat_industrial(64, 64);
    let mut ai = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Medium);

    // 1. Idle builder repairs damaged completed Command Center on Easy+.
    let mut snap = make_minimal_snapshot(Tick(120), 200, Vec::new());
    snap.units.push(make_unit_snapshot(
        UnitId::new(1, 0),
        unit_ids::COMMAND_CENTER,
        TeamId(0),
        Vec2Fx::from_ints(12, 12),
        1_200,
        3_000,
        true,
        MoveDomain::Land,
    ));
    snap.units.push(make_unit_snapshot(
        UnitId::new(2, 0),
        unit_ids::BUILDER,
        TeamId(0),
        Vec2Fx::from_ints(14, 12),
        250,
        250,
        false,
        MoveDomain::Land,
    ));
    let eco_cmds = ai.run_economy_loop_with_map(&snap, &registry, &[], Some(&map));
    assert!(
        eco_cmds.iter().any(|c| matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::Repair { target, .. },
                ..
            } if *target == UnitId::new(1, 0)
        )),
        "expected idle builder to issue PlayerCommand::Repair for damaged HQ, got: {eco_cmds:?}"
    );

    // 2. Medium+ AI with factory + turret selects & constructs a repair bay when affordable.
    let repo_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let pack = rw_modding::ModLoader::new()
        .load_directory(&repo_root.join("mods"))
        .expect("load core mod");
    let cc_id = pack.unit_ids_by_name["core:command_center"];
    let fac_id = pack.unit_ids_by_name["core:land_factory_t1"];
    let turret_id = pack.unit_ids_by_name["core:turret_t1"];
    let builder_id = pack.unit_ids_by_name["core:builder"];
    let repair_bay_id = pack.unit_ids_by_name["core:repair_bay"];

    let mut snap2 = make_minimal_snapshot(Tick(600), 10_000, Vec::new());
    snap2.units.push(make_unit_snapshot(
        UnitId::new(1, 0),
        cc_id,
        TeamId(0),
        Vec2Fx::from_ints(12, 12),
        3_000,
        3_000,
        true,
        MoveDomain::Land,
    ));
    for i in 0..4_i16 {
        snap2.units.push(make_unit_snapshot(
            UnitId::new(10 + u32::try_from(i).unwrap_or(0), 0),
            fac_id,
            TeamId(0),
            Vec2Fx::from_ints(16 + i * 3, 12),
            1_200,
            1_200,
            true,
            MoveDomain::Land,
        ));
    }
    for i in 0..3_i16 {
        snap2.units.push(make_unit_snapshot(
            UnitId::new(20 + u32::try_from(i).unwrap_or(0), 0),
            pack.unit_ids_by_name["core:fabricator_t1"],
            TeamId(0),
            Vec2Fx::from_ints(8, 16 + i * 3),
            800,
            800,
            true,
            MoveDomain::Land,
        ));
    }
    snap2.units.push(make_unit_snapshot(
        UnitId::new(30, 0),
        turret_id,
        TeamId(0),
        Vec2Fx::from_ints(20, 18),
        600,
        600,
        true,
        MoveDomain::Land,
    ));
    snap2.units.push(make_unit_snapshot(
        UnitId::new(40, 0),
        builder_id,
        TeamId(0),
        Vec2Fx::from_ints(14, 15),
        250,
        250,
        false,
        MoveDomain::Land,
    ));
    let mut ai2 = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Medium);
    let build_cmds = ai2.run_economy_loop_with_map(&snap2, &pack.registry, &[], Some(&map));
    assert!(
        build_cmds.iter().any(|c| matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::BuildStructure { structure_type, .. },
                ..
            } if *structure_type == repair_bay_id
        )),
        "expected Medium AI to construct repair_bay alongside defenses, got: {build_cmds:?}"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies ally cooperation, no-HQ recovery, blocked exit nudge, and trapped builder recovery"
)]
fn ai_ally_cooperation_blocked_exit_trapped_builder_and_no_hq_recovery() {
    let registry = default_cyberpunk_registry();
    let map = MapData::flat_industrial(64, 64);

    // 1. Ally cooperation: enemy attacks allied Player 0's HQ far from AI Player 1's base
    //    during early attack grace — Player 1 AI must respond immediately!
    let mut ai = AiCommander::new(TeamId(0), PlayerId(1)).with_difficulty(AiDifficulty::Easy);
    let mut snap = make_minimal_snapshot(Tick(120), 2_000, Vec::new());
    // Ally HQ at (48, 48) owned by Player 0.
    let mut ally_hq = make_unit_snapshot(
        UnitId::new(1, 0),
        unit_ids::COMMAND_CENTER,
        TeamId(0),
        Vec2Fx::from_ints(48, 48),
        3_000,
        3_000,
        true,
        MoveDomain::Land,
    );
    ally_hq.owner = PlayerId(0);
    snap.units.push(ally_hq);
    // AI Player 1's own HQ & tank at (10, 10) — far from enemy at (46, 48).
    let mut own_hq = make_unit_snapshot(
        UnitId::new(2, 0),
        unit_ids::COMMAND_CENTER,
        TeamId(0),
        Vec2Fx::from_ints(10, 10),
        3_000,
        3_000,
        true,
        MoveDomain::Land,
    );
    own_hq.owner = PlayerId(1);
    snap.units.push(own_hq);
    let mut own_tank = make_unit_snapshot(
        UnitId::new(3, 0),
        unit_ids::TANK,
        TeamId(0),
        Vec2Fx::from_ints(12, 12),
        400,
        400,
        false,
        MoveDomain::Land,
    );
    own_tank.owner = PlayerId(1);
    snap.units.push(own_tank);
    // Visible enemy attacking ally's HQ at (46, 48).
    snap.units.push(make_unit_snapshot(
        UnitId::new(4, 0),
        unit_ids::TANK,
        TeamId(1),
        Vec2Fx::from_ints(46, 48),
        400,
        400,
        false,
        MoveDomain::Land,
    ));
    let ally_cmds = ai.run_tactics_loop_with_map(&snap, &registry, Some(&map));
    assert!(
        ally_cmds.iter().any(|c| matches!(
            c,
            SimCommand::Player {
                player: PlayerId(1),
                command: PlayerCommand::AttackMove { .. },
            }
        )),
        "allied AI must respond immediately when teammate's structure is under attack: {ally_cmds:?}"
    );

    // 2. No-HQ recovery: AI with ONLY a builder (no Command Center) anchors on builder and builds a factory!
    let mut no_hq_ai =
        AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Medium);
    let mut no_hq_snap = make_minimal_snapshot(Tick(120), 4_000, Vec::new());
    no_hq_snap.units.push(make_unit_snapshot(
        UnitId::new(1, 0),
        unit_ids::BUILDER,
        TeamId(0),
        Vec2Fx::from_ints(16, 16),
        250,
        250,
        false,
        MoveDomain::Land,
    ));
    let no_hq_cmds = no_hq_ai.run_economy_loop_with_map(&no_hq_snap, &registry, &[], Some(&map));
    assert!(
        no_hq_cmds.iter().any(|c| matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::BuildStructure { .. },
                ..
            }
        )),
        "AI with no HQ must recover by building a factory from its builder anchor: {no_hq_cmds:?}"
    );

    // 3. Blocked factory exit recovery: idle unit parked right on a busy factory gets nudged clear!
    let mut exit_ai =
        AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Medium);
    let mut exit_snap = make_minimal_snapshot(Tick(180), 4_000, Vec::new());
    exit_snap.units.push(make_unit_snapshot(
        UnitId::new(1, 0),
        unit_ids::LAND_FACTORY,
        TeamId(0),
        Vec2Fx::from_ints(16, 16),
        1_200,
        1_200,
        true,
        MoveDomain::Land,
    ));
    // Run economy loop first so the factory queues a unit and enters `producer_queue_free_tick`.
    let _ = exit_ai.run_economy_loop_with_map(&exit_snap, &registry, &[], Some(&map));
    // Now park an idle tank directly on top of the factory exit.
    exit_snap.units.push(make_unit_snapshot(
        UnitId::new(2, 0),
        unit_ids::TANK,
        TeamId(0),
        Vec2Fx::from_ints(16, 17),
        400,
        400,
        false,
        MoveDomain::Land,
    ));
    let exit_cmds = exit_ai.run_tactics_loop_with_map(&exit_snap, &registry, Some(&map));
    assert!(
        exit_cmds.iter().any(|c| matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::Move { units, .. },
                ..
            } if units.contains(&UnitId::new(2, 0))
        )),
        "idle unit blocking busy factory exit must be nudged clear: {exit_cmds:?}"
    );

    // 4. Trapped builder recovery: a builder that fails to move across 2 economy ticks is released
    //    without marking the target tile contested!
    let mut trap_ai =
        AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Medium);
    let mut trap_snap = make_minimal_snapshot(Tick(120), 4_000, Vec::new());
    trap_snap.units.push(make_unit_snapshot(
        UnitId::new(1, 0),
        unit_ids::COMMAND_CENTER,
        TeamId(0),
        Vec2Fx::from_ints(12, 12),
        3_000,
        3_000,
        true,
        MoveDomain::Land,
    ));
    // Place builder far from target node so it stays >2 tiles away when immobile.
    trap_snap.units.push(make_unit_snapshot(
        UnitId::new(2, 0),
        unit_ids::BUILDER,
        TeamId(0),
        Vec2Fx::from_ints(12, 16),
        250,
        250,
        false,
        MoveDomain::Land,
    ));
    let nodes = vec![TilePos::new(22, 12)];
    let mut trap_map = map.clone();
    assert!(trap_map.set_tile(TilePos::new(22, 12), TerrainKind::ResourceNode));
    let first = trap_ai.run_economy_loop_with_map(&trap_snap, &registry, &nodes, Some(&trap_map));
    assert!(first.iter().any(|c| matches!(
        c,
        SimCommand::Player {
            command: PlayerCommand::BuildStructure { .. },
            ..
        }
    )));
    // Simulate builder with active route waypoint toward (22, 12) stuck immobile on (12, 16)
    // for 4 economy ticks — trapped-builder detector releases it without marking tile contested!
    trap_snap.units[1].queued_waypoints = vec![Vec2Fx::from_ints(22, 12)];
    for step in 1..=4_u64 {
        trap_snap.tick = Tick(120 + step * 90);
        let _ = trap_ai.run_economy_loop_with_map(&trap_snap, &registry, &nodes, Some(&trap_map));
    }
    let state = trap_ai.export_state();
    assert!(
        state.contested_tile_cooldown.is_empty(),
        "trapped builder stall must NOT falsely mark target tile as enemy-contested: {:?}",
        state.contested_tile_cooldown
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies wreck non-blocking, exit-pad extractor parity, and cross-tick blueprint reservation together"
)]
fn pass2_ai_placement_ignores_wrecks_reserves_blueprints_and_matches_sim_rules() {
    let registry = Arc::new(default_cyberpunk_registry());
    let mut map = MapData::flat_industrial(64, 64);
    let node = TilePos::new(18, 12);
    assert!(map.set_tile(node, TerrainKind::ResourceNode));

    // 1. A wreck sitting directly on a ResourceNode must NOT claim the node or block AI placement
    //    (matching SimWorld::can_place_structure_at where wrecks auto-clear).
    let mut snap = make_minimal_snapshot(Tick(120), 4_000, Vec::new());
    snap.units.push(make_unit_snapshot(
        UnitId::new(1, 0),
        unit_ids::COMMAND_CENTER,
        TeamId(0),
        Vec2Fx::from_ints(12, 12),
        3_000,
        3_000,
        true,
        MoveDomain::Land,
    ));
    snap.units.push(make_unit_snapshot(
        UnitId::new(2, 0),
        unit_ids::BUILDER,
        TeamId(0),
        Vec2Fx::from_ints(14, 12),
        250,
        250,
        false,
        MoveDomain::Land,
    ));
    // Place a factory whose southern exit padding touches `node` (`(18, 12)`) without its solid
    // 3x3 occupied footprint (`(17..=19, 8..=10)`) covering `node`: RW still allows the extractor!
    snap.units.push(make_unit_snapshot(
        UnitId::new(3, 0),
        unit_ids::LAND_FACTORY,
        TeamId(0),
        Vec2Fx::from_ints(18, 9),
        1_200,
        1_200,
        true,
        MoveDomain::Land,
    ));
    snap.wrecks.push(WreckSnapshot {
        id: WreckId::new(1, 0),
        unit_type: unit_ids::TANK,
        pos: map.tile_to_world_center(node),
        heading: AngleFx::ZERO,
        remaining_credits: 250,
        max_credits: 250,
    });

    let perception = TeamPerception::from_snapshot(&snap, TeamId(0), &registry, None);
    assert!(
        !perception.is_resource_node_known_claimed(node, snap.tile_size),
        "wreck and neighboring factory exit padding must NOT falsely claim unoccupied resource node"
    );

    let mut ai = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Medium);
    let cmds = ai.run_economy_loop_with_map(&snap, &registry, &[node], Some(&map));
    assert!(
        cmds.iter().any(|c| matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::BuildStructure {
                    structure_type,
                    tile,
                    ..
                },
                ..
            } if *structure_type == unit_ids::EXTRACTOR_T1 && *tile == node
        )),
        "AI must still build extractor on a resource node covered only by a wreck / neighboring exit padding: {cmds:?}"
    );

    // 2. Cross-tick queued blueprint reservation: Builder 1 assigned an en-route factory at tick 120
    //    reserves its layout across ticks so Builder 2 at tick 270 never overlaps its construction footprint!
    let mut bp_ai = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
    let mut bp_snap = make_minimal_snapshot(Tick(120), 6_000, Vec::new());
    bp_snap.units.push(make_unit_snapshot(
        UnitId::new(1, 0),
        unit_ids::COMMAND_CENTER,
        TeamId(0),
        Vec2Fx::from_ints(20, 20),
        3_000,
        3_000,
        true,
        MoveDomain::Land,
    ));
    bp_snap.units.push(make_unit_snapshot(
        UnitId::new(2, 0),
        unit_ids::BUILDER,
        TeamId(0),
        Vec2Fx::from_ints(22, 20),
        250,
        250,
        false,
        MoveDomain::Land,
    ));
    let cmds1 = bp_ai.run_economy_loop_with_map(&bp_snap, &registry, &[], Some(&map));
    let (first_ty, first_tile) = cmds1
        .iter()
        .find_map(|c| match c {
            SimCommand::Player {
                command:
                    PlayerCommand::BuildStructure {
                        structure_type,
                        tile,
                        ..
                    },
                ..
            } => Some((*structure_type, *tile)),
            _ => None,
        })
        .expect("builder 1 should issue a BuildStructure");
    // Builder 1 is still walking toward `first_tile` (no site spawned yet!), and Builder 2 arrives.
    bp_snap.tick = Tick(270);
    bp_snap.units[1].queued_waypoints = vec![map.tile_to_world_center(first_tile)];
    bp_snap.units.push(make_unit_snapshot(
        UnitId::new(3, 0),
        unit_ids::BUILDER,
        TeamId(0),
        Vec2Fx::from_ints(22, 21),
        250,
        250,
        false,
        MoveDomain::Land,
    ));
    let cmds2 = bp_ai.run_economy_loop_with_map(&bp_snap, &registry, &[], Some(&map));
    let (second_ty, second_tile) = cmds2
        .iter()
        .find_map(|c| match c {
            SimCommand::Player {
                command:
                    PlayerCommand::BuildStructure {
                        structure_type,
                        tile,
                        ..
                    },
                ..
            } => Some((*structure_type, *tile)),
            _ => None,
        })
        .expect("builder 2 must issue a second non-overlapping BuildStructure order");
    let first_layout =
        rw_sim::StructureLayout::for_unit(registry.unit(first_ty).expect("first proto"), false);
    let second_layout =
        rw_sim::StructureLayout::for_unit(registry.unit(second_ty).expect("second proto"), false);
    assert!(
        !first_layout
            .blocking(first_tile, MoveDomain::Land)
            .overlaps(second_layout.construction(second_tile)),
        "cross-tick reserved blueprint at {first_tile:?} must never overlap second build at {second_tile:?}"
    );
    let exported = bp_ai.export_state();
    assert!(
        !exported.assigned_build_types.is_empty(),
        "assigned_build_types must persist in AiCommanderState for save/load parity"
    );

    // Very Easy has one factory slot. The pending order must occupy it even
    // after restoring the commander, and cancelling the order must free it.
    let mut capped = AiCommander::new(TeamId(0), PlayerId(0));
    capped.restore_state(exported);
    capped.set_difficulty(AiDifficulty::VeryEasy);
    let catalog = RegistryCatalog::from_registry(&registry);
    assert!(catalog.get(first_ty).unwrap().is_factory);
    let orders_factory = |cmd: &SimCommand| {
        matches!(
            cmd,
            SimCommand::Player {
                command: PlayerCommand::BuildStructure { structure_type, .. },
                ..
            } if catalog.get(*structure_type).unwrap().is_factory
        )
    };
    let pending = capped.run_economy_loop_with_map(&bp_snap, &registry, &[], Some(&map));
    assert!(!pending.iter().any(orders_factory));
    bp_snap.units[1].queued_waypoints.clear();
    bp_snap.tick = bp_snap
        .tick
        .advancing(AiDifficulty::VeryEasy.economy_cadence_ticks());
    let cancelled = capped.run_economy_loop_with_map(&bp_snap, &registry, &[], Some(&map));
    assert!(cancelled.iter().any(orders_factory));
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies both 180-degree point symmetry and N/S mirror symmetry on mirrored maps"
)]
fn pass2_ai_position_reversed_symmetry_on_mirrored_map() {
    let registry = Arc::new(default_cyberpunk_registry());

    // 1. 180-degree point-symmetric map (64x64): Team 0 at (12, 12) vs Team 1 at (51, 51)
    //    with two equidistant resource nodes per side.
    let mut map = MapData::flat_industrial(64, 64);
    let mirror = |t: TilePos| TilePos::new(63 - t.x, 63 - t.y);
    let t0_base = TilePos::new(12, 12);
    let t1_base = mirror(t0_base); // (51, 51)
    let t0_node_a = TilePos::new(16, 12);
    let t0_node_b = TilePos::new(12, 16);
    let t1_node_a = mirror(t0_node_a); // (47, 51)
    let t1_node_b = mirror(t0_node_b); // (51, 47)
    for n in [t0_node_a, t0_node_b, t1_node_a, t1_node_b] {
        assert!(map.set_tile(n, TerrainKind::ResourceNode));
    }
    let all_nodes = vec![t0_node_a, t0_node_b, t1_node_a, t1_node_b];

    let run_side = |team: TeamId, base: TilePos| -> (TilePos, TilePos) {
        let mut snap = make_minimal_snapshot(Tick(120), 6_000, Vec::new());
        snap.players[usize::from(team.0)].credits = 6_000;
        snap.teams = vec![TeamSnapshot {
            team,
            credits: 6_000,
            income_per_sec: 18,
            unit_count: 2,
            structure_count: 1,
            directive: AiDirective::default(),
        }];
        snap.units.push(make_unit_snapshot(
            UnitId::new(1, 0),
            unit_ids::COMMAND_CENTER,
            team,
            map.tile_to_world_center(base),
            3_000,
            3_000,
            true,
            MoveDomain::Land,
        ));
        snap.units.push(make_unit_snapshot(
            UnitId::new(2, 0),
            unit_ids::BUILDER,
            team,
            map.tile_to_world_center(base),
            250,
            250,
            false,
            MoveDomain::Land,
        ));
        snap.units.push(make_unit_snapshot(
            UnitId::new(3, 0),
            unit_ids::BUILDER,
            team,
            map.tile_to_world_center(base),
            250,
            250,
            false,
            MoveDomain::Land,
        ));
        let mut ai = AiCommander::new(team, PlayerId(team.0)).with_difficulty(AiDifficulty::Medium);
        let cmds = ai.run_economy_loop_with_map(&snap, &registry, &all_nodes, Some(&map));
        let ext_tile = cmds
            .iter()
            .find_map(|c| match c {
                SimCommand::Player {
                    command:
                        PlayerCommand::BuildStructure {
                            structure_type,
                            tile,
                            ..
                        },
                    ..
                } if *structure_type == unit_ids::EXTRACTOR_T1 => Some(*tile),
                _ => None,
            })
            .expect("AI must build an extractor");
        let fac_tile = cmds
            .iter()
            .find_map(|c| match c {
                SimCommand::Player {
                    command:
                        PlayerCommand::BuildStructure {
                            structure_type,
                            tile,
                            ..
                        },
                    ..
                } if *structure_type != unit_ids::EXTRACTOR_T1 => Some(*tile),
                _ => None,
            })
            .expect("AI must build a factory");
        (ext_tile, fac_tile)
    };

    let (t0_ext, t0_fac) = run_side(TeamId(0), t0_base);
    let (t1_ext, t1_fac) = run_side(TeamId(1), t1_base);
    assert_eq!(
        t1_ext,
        mirror(t0_ext),
        "position-reversed equidistant extractor choice must mirror exactly (t0={t0_ext:?}, t1={t1_ext:?})"
    );
    assert_eq!(
        t1_fac,
        mirror(t0_fac),
        "position-reversed factory placement must mirror exactly (t0={t0_fac:?}, t1={t1_fac:?})"
    );

    // 2. North-South symmetric map: Team 0 at (32, 10) vs Team 1 at (32, 53) — forward vector
    //    must aim straight South/North (NOT forced East with `dir_x = 1`)!
    let ns_map = MapData::flat_industrial(64, 64);
    let run_ns_frontline = |team: TeamId, base: TilePos| -> TilePos {
        let mut snap = make_minimal_snapshot(Tick(120), 6_000, Vec::new());
        snap.players[usize::from(team.0)].credits = 6_000;
        snap.teams = vec![TeamSnapshot {
            team,
            credits: 6_000,
            income_per_sec: 18,
            unit_count: 1,
            structure_count: 2,
            directive: AiDirective {
                posture: rw_types::AiPosture::Turtle,
                ..AiDirective::default()
            },
        }];
        snap.units.push(make_unit_snapshot(
            UnitId::new(1, 0),
            unit_ids::COMMAND_CENTER,
            team,
            ns_map.tile_to_world_center(base),
            3_000,
            3_000,
            true,
            MoveDomain::Land,
        ));
        snap.units.push(make_unit_snapshot(
            UnitId::new(2, 0),
            unit_ids::LAND_FACTORY,
            team,
            ns_map.tile_to_world_center(TilePos::new(base.x - 5, base.y)),
            1_200,
            1_200,
            true,
            MoveDomain::Land,
        ));
        snap.units.push(make_unit_snapshot(
            UnitId::new(3, 0),
            unit_ids::BUILDER,
            team,
            ns_map.tile_to_world_center(base),
            250,
            250,
            false,
            MoveDomain::Land,
        ));
        let mut ai = AiCommander::new(team, PlayerId(team.0)).with_difficulty(AiDifficulty::Medium);
        let cmds = ai.run_economy_loop_with_map(&snap, &registry, &[], Some(&ns_map));
        cmds.iter()
            .find_map(|c| match c {
                SimCommand::Player {
                    command: PlayerCommand::BuildStructure { tile, .. },
                    ..
                } => Some(*tile),
                _ => None,
            })
            .expect("Turtle AI must place a frontline defense or structure")
    };
    let north_build = run_ns_frontline(TeamId(0), TilePos::new(32, 10));
    let south_build = run_ns_frontline(TeamId(1), TilePos::new(32, 53));
    assert_eq!(
        north_build.y + south_build.y,
        63,
        "N/S symmetric bases must mirror y exactly across map center (north={north_build:?}, south={south_build:?})"
    );
    assert_eq!(
        (north_build.x, south_build.x),
        (32, 32),
        "N/S symmetric bases must NOT drift diagonally East due to forced dir_x=1 (north={north_build:?}, south={south_build:?})"
    );
}

#[test]
fn pass2_ai_hq_rebuild_and_allied_cc_uniqueness() {
    // Customize a registry where `builder` is allowed to construct `command_center`.
    let mut reg = default_cyberpunk_registry();
    if let Some(builder) = reg.units.iter_mut().find(|u| u.id == unit_ids::BUILDER) {
        builder.traits.can_build = vec![
            unit_ids::COMMAND_CENTER,
            unit_ids::LAND_FACTORY,
            unit_ids::EXTRACTOR_T1,
        ];
    }
    let registry = Arc::new(reg);
    let map = MapData::flat_industrial(64, 64);

    // 1. Solo team with NO Command Center and a modded HQ-capable builder MUST rebuild Command Center!
    let mut solo_ai =
        AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Medium);
    let mut solo_snap = make_minimal_snapshot(Tick(120), 6_000, Vec::new());
    solo_snap.units.push(make_unit_snapshot(
        UnitId::new(1, 0),
        unit_ids::BUILDER,
        TeamId(0),
        map.tile_to_world_center(TilePos::new(18, 18)),
        250,
        250,
        false,
        MoveDomain::Land,
    ));
    let solo_cmds = solo_ai.run_economy_loop_with_map(&solo_snap, &registry, &[], Some(&map));
    assert!(
        solo_cmds.iter().any(|c| matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::BuildStructure { structure_type, .. },
                ..
            } if *structure_type == unit_ids::COMMAND_CENTER
        )),
        "AI with no HQ and HQ-capable builder must prioritize rebuilding Command Center: {solo_cmds:?}"
    );

    // 2. Allied 2v2: Player 1 has no HQ of its own, but allied Player 0 on Team 0 STILL owns a
    //    Command Center -> Player 1 must NOT attempt a doomed Command Center rebuild!
    let mut ally_ai =
        AiCommander::new(TeamId(0), PlayerId(1)).with_difficulty(AiDifficulty::Medium);
    let mut ally_snap = make_minimal_snapshot(Tick(120), 6_000, Vec::new());
    let mut p0_hq = make_unit_snapshot(
        UnitId::new(1, 0),
        unit_ids::COMMAND_CENTER,
        TeamId(0),
        map.tile_to_world_center(TilePos::new(12, 12)),
        3_000,
        3_000,
        true,
        MoveDomain::Land,
    );
    p0_hq.owner = PlayerId(0);
    ally_snap.units.push(p0_hq);
    let mut p1_builder = make_unit_snapshot(
        UnitId::new(2, 0),
        unit_ids::BUILDER,
        TeamId(0),
        map.tile_to_world_center(TilePos::new(24, 24)),
        250,
        250,
        false,
        MoveDomain::Land,
    );
    p1_builder.owner = PlayerId(1);
    ally_snap.units.push(p1_builder);
    let ally_cmds = ally_ai.run_economy_loop_with_map(&ally_snap, &registry, &[], Some(&map));
    assert!(
        !ally_cmds.iter().any(|c| matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::BuildStructure { structure_type, .. },
                ..
            } if *structure_type == unit_ids::COMMAND_CENTER
        )),
        "allied AI must NOT try to rebuild Command Center while teammate on same team already owns one: {ally_cmds:?}"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies 180-degree position-reversed AI symmetry on both even-sized land and water/island maps"
)]
fn pass3_ai_position_reversed_symmetry_land_and_water_maps() {
    let registry = Arc::new(default_cyberpunk_registry());

    // 1. Even-sized 64x64 land map: mirrored bases at (10, 10) vs (53, 53), mirrored tank pairs,
    //    and mirrored fog explored around spawn. Both scout selection and expansion probes must
    //    be exact 180-degree mirrors (`x0 + x1 == 63`, `y0 + y1 == 63`).
    let land_map = MapData::flat_industrial(64, 64);
    let run_land_side = |team: TeamId, base: TilePos, tanks: [TilePos; 2]| {
        let mut snap = make_minimal_snapshot(Tick(4_000), 4_000, Vec::new());
        snap.units.push(make_unit_snapshot(
            UnitId::new(1, 0),
            unit_ids::COMMAND_CENTER,
            team,
            land_map.tile_to_world_center(base),
            3_000,
            3_000,
            true,
            MoveDomain::Land,
        ));
        snap.units.push(make_unit_snapshot(
            UnitId::new(2, 0),
            unit_ids::BUILDER,
            team,
            land_map.tile_to_world_center(base),
            250,
            250,
            false,
            MoveDomain::Land,
        ));
        for (i, t) in tanks.iter().enumerate() {
            snap.units.push(make_unit_snapshot(
                UnitId::new(10 + u32::try_from(i).unwrap_or(0), 0),
                unit_ids::TANK,
                team,
                land_map.tile_to_world_center(*t),
                450,
                450,
                false,
                MoveDomain::Land,
            ));
        }
        let mut fog = make_team_fog(64, 64, team);
        let x_lo = base.x.saturating_sub(8).max(0);
        let x_hi = base.x.saturating_add(8).min(63);
        let y_lo = base.y.saturating_sub(8).max(0);
        let y_hi = base.y.saturating_add(8).min(63);
        set_fog_rect(&mut fog.explored, 64, x_lo..=x_hi, y_lo..=y_hi);
        set_fog_rect(&mut fog.visible, 64, x_lo..=x_hi, y_lo..=y_hi);
        snap.fog = vec![fog];

        let mut ai = AiCommander::new(team, PlayerId(team.0)).with_difficulty(AiDifficulty::Medium);
        let cmds = ai.run_tactics_loop_with_map(&snap, &registry, Some(&land_map));
        cmds.iter()
            .find_map(|c| match c {
                SimCommand::MoveSquad {
                    units, destination, ..
                }
                | SimCommand::Player {
                    command:
                        PlayerCommand::MoveSquad {
                            units, destination, ..
                        },
                    ..
                } => Some((
                    units.clone(),
                    TilePos::from_world(*destination, snap.tile_size),
                )),
                _ => None,
            })
            .expect("Medium AI must dispatch an active scout under fog")
    };

    let (scout0_units, scout0_tile) = run_land_side(
        TeamId(0),
        TilePos::new(10, 10),
        [TilePos::new(14, 10), TilePos::new(10, 14)],
    );
    let (scout1_units, scout1_tile) = run_land_side(
        TeamId(1),
        TilePos::new(53, 53),
        [TilePos::new(49, 53), TilePos::new(53, 49)],
    );
    assert_eq!(
        scout0_units, scout1_units,
        "mirrored armies must pick the exact mirrored scout unit index ({scout0_units:?} vs {scout1_units:?})"
    );
    assert_eq!(
        (scout0_tile.x + scout1_tile.x, scout0_tile.y + scout1_tile.y),
        (63, 63),
        "even 64x64 land map scout/probe destination must be 180-degree symmetric ({scout0_tile:?} vs {scout1_tile:?})"
    );

    // 2. Even-sized 64x64 mirrored water/island map: dropship carrying a passenger over water
    //    must choose exact 180-degree mirrored coastal landing tiles (`x0 + x1 == 63`, `y0 + y1 == 63`).
    let mut water_map = MapData::flat_industrial(64, 64);
    for y in 0..64_i32 {
        for x in 0..64_i32 {
            let on_nw = (4..=16).contains(&x) && (4..=16).contains(&y);
            let on_se = (47..=59).contains(&x) && (47..=59).contains(&y);
            // Symmetric L-shaped landing strips near each enemy island to create equidistant ties.
            let on_se_target =
                (x == 46 && (48..=52).contains(&y)) || (y == 46 && (48..=52).contains(&x));
            let on_nw_target =
                (x == 17 && (11..=15).contains(&y)) || (y == 17 && (11..=15).contains(&x));
            if !(on_nw || on_se || on_se_target || on_nw_target) {
                water_map.set_tile(TilePos::new(x, y), rw_types::TerrainKind::DeepWater);
            }
        }
    }
    let run_water_drop = |team: TeamId, base: TilePos, enemy_cc: TilePos| -> TilePos {
        let mut snap = make_minimal_snapshot(Tick(6_000), 6_000, Vec::new());
        snap.units.push(make_unit_snapshot(
            UnitId::new(1, 0),
            unit_ids::COMMAND_CENTER,
            team,
            water_map.tile_to_world_center(base),
            3_000,
            3_000,
            true,
            MoveDomain::Land,
        ));
        let mut dropship = make_unit_snapshot(
            UnitId::new(2, 0),
            unit_ids::DROPSHIP,
            team,
            water_map.tile_to_world_center(base),
            800,
            800,
            false,
            MoveDomain::Air,
        );
        dropship.passenger_count = 2;
        snap.units.push(dropship);
        // Visible enemy target over water near the symmetric L-shaped beachhead so `find_nearest_land_drop_tile`
        // faces equidistant land candidates on both sides!
        snap.units.push(make_unit_snapshot(
            UnitId::new(3, 0),
            unit_ids::NAVAL_DESTROYER,
            TeamId(1 - team.0),
            water_map.tile_to_world_center(enemy_cc),
            2_000,
            2_000,
            false,
            MoveDomain::Naval,
        ));
        let mut fog = make_team_fog(64, 64, team);
        fog.reveal_all = true;
        snap.fog = vec![fog];

        let mut ai = AiCommander::new(team, PlayerId(team.0)).with_difficulty(AiDifficulty::Medium);
        let cmds = ai.run_tactics_loop_with_map(&snap, &registry, Some(&water_map));
        cmds.iter()
            .find_map(|c| match c {
                SimCommand::Player {
                    command: PlayerCommand::UnloadTransport { destination, .. },
                    ..
                } => Some(TilePos::from_world(*destination, snap.tile_size)),
                _ => None,
            })
            .expect("loaded dropship must emit UnloadTransport to nearest symmetric land drop tile")
    };

    let drop0 = run_water_drop(TeamId(0), TilePos::new(10, 10), TilePos::new(45, 45));
    let drop1 = run_water_drop(TeamId(1), TilePos::new(53, 53), TilePos::new(18, 18));
    assert_eq!(
        (drop0.x + drop1.x, drop0.y + drop1.y),
        (63, 63),
        "water-map dropship landing tiles must be exact 180-degree mirrors ({drop0:?} vs {drop1:?})"
    );
}

#[test]
fn pass3_ai_ground_squad_advances_when_only_air_enemy_is_visible() {
    let registry = Arc::new(default_cyberpunk_registry());
    let map = MapData::flat_industrial(64, 64);
    let mut ai = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);

    // Tick 1: Team 0 spots Enemy Command Center at (54, 54) so IntelMemory remembers it.
    let mut fog_seen = make_team_fog(64, 64, TeamId(0));
    set_fog_rect(&mut fog_seen.explored, 64, 0..=63, 0..=63);
    set_fog_rect(&mut fog_seen.visible, 64, 0..=20, 0..=20);
    set_fog_rect(&mut fog_seen.visible, 64, 50..=58, 50..=58);

    let mut units_t1 = vec![
        make_unit_snapshot(
            UnitId::new(1, 0),
            unit_ids::COMMAND_CENTER,
            TeamId(0),
            map.tile_to_world_center(TilePos::new(10, 10)),
            3_000,
            3_000,
            true,
            MoveDomain::Land,
        ),
        make_unit_snapshot(
            UnitId::new(99, 0),
            unit_ids::COMMAND_CENTER,
            TeamId(1),
            map.tile_to_world_center(TilePos::new(54, 54)),
            3_000,
            3_000,
            true,
            MoveDomain::Land,
        ),
    ];
    for i in 0..6_u32 {
        units_t1.push(make_unit_snapshot(
            UnitId::new(10 + i, 0),
            unit_ids::TANK,
            TeamId(0),
            map.tile_to_world_center(TilePos::new(14 + i32::try_from(i).unwrap_or(0), 12)),
            450,
            450,
            false,
            MoveDomain::Land,
        ));
    }
    let mut snap_t1 = make_minimal_snapshot(Tick(12_000), 4_000, units_t1);
    snap_t1.fog = vec![fog_seen];
    let _ = ai.run_tactics_loop_with_map(&snap_t1, &registry, Some(&map));

    // Tick 2: Vision over enemy HQ is lost (now only remembered), and ONLY an unengageable enemy
    // Air Gunship is visible in the middle of the map at (30, 30).
    let mut fog_air = make_team_fog(64, 64, TeamId(0));
    set_fog_rect(&mut fog_air.explored, 64, 0..=63, 0..=63);
    set_fog_rect(&mut fog_air.visible, 64, 0..=35, 0..=35);
    let mut units_t2 = snap_t1.units.clone();
    units_t2.push(make_unit_snapshot(
        UnitId::new(100, 0),
        unit_ids::GUNSHIP,
        TeamId(1),
        map.tile_to_world_center(TilePos::new(30, 30)),
        300,
        300,
        false,
        MoveDomain::Air,
    ));
    let mut snap_t2 = make_minimal_snapshot(Tick(12_060), 4_000, units_t2);
    snap_t2.fog = vec![fog_air];

    let cmds = ai.run_tactics_loop_with_map(&snap_t2, &registry, Some(&map));
    let attack_dest = cmds
        .iter()
        .find_map(|c| match c {
            SimCommand::Player {
                command: PlayerCommand::AttackMove { destination, .. },
                ..
            } => Some(TilePos::from_world(*destination, snap_t2.tile_size)),
            _ => None,
        })
        .expect("ground tank wave must NOT freeze when only an unengageable air unit is visible");
    assert_eq!(
        attack_dest,
        TilePos::new(54, 54),
        "ground tank wave must advance on the remembered enemy HQ rather than freezing or chasing the air gunship"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies wreck reclaim safety/reachability filtering and domain-passable blocked-exit recovery"
)]
fn pass3_ai_wreck_reclaim_skips_danger_and_unreachable_islands_and_clears_blocked_exits() {
    let registry = Arc::new(default_cyberpunk_registry());

    // 1. Water-divided map: home island (4..=20), unreachable island (36..=56).
    let mut map = MapData::flat_industrial(64, 64);
    for y in 0..64_i32 {
        for x in 0..64_i32 {
            let on_home = (4..=20).contains(&x) && (4..=20).contains(&y);
            let on_far = (36..=56).contains(&x) && (36..=56).contains(&y);
            if !on_home && !on_far {
                map.set_tile(TilePos::new(x, y), rw_types::TerrainKind::DeepWater);
            }
        }
    }

    let mut snap = make_minimal_snapshot(
        Tick(1_200),
        0, // $0 credits so builder can't construct anything and would reclaim if wreck were valid
        vec![
            make_unit_snapshot(
                UnitId::new(1, 0),
                unit_ids::COMMAND_CENTER,
                TeamId(0),
                map.tile_to_world_center(TilePos::new(10, 10)),
                3_000,
                3_000,
                true,
                MoveDomain::Land,
            ),
            make_unit_snapshot(
                UnitId::new(2, 0),
                unit_ids::BUILDER,
                TeamId(0),
                map.tile_to_world_center(TilePos::new(12, 10)),
                250,
                250,
                false,
                MoveDomain::Land,
            ),
            // Visible enemy tank guarding the on-island wreck at (18, 18)
            make_unit_snapshot(
                UnitId::new(3, 0),
                unit_ids::TANK,
                TeamId(1),
                map.tile_to_world_center(TilePos::new(18, 17)),
                450,
                450,
                false,
                MoveDomain::Land,
            ),
        ],
    );
    snap.wrecks = vec![
        rw_sim::WreckSnapshot {
            id: rw_sim::WreckId::new(1, 0),
            unit_type: unit_ids::TANK,
            pos: map.tile_to_world_center(TilePos::new(18, 18)), // guarded by enemy tank!
            heading: rw_types::AngleFx::ZERO,
            remaining_credits: 500,
            max_credits: 500,
        },
        rw_sim::WreckSnapshot {
            id: rw_sim::WreckId::new(2, 0),
            unit_type: unit_ids::TANK,
            pos: map.tile_to_world_center(TilePos::new(40, 40)), // unreachable across water!
            heading: rw_types::AngleFx::ZERO,
            remaining_credits: 900,
            max_credits: 900,
        },
    ];
    let mut fog = make_team_fog(64, 64, TeamId(0));
    fog.reveal_all = true;
    snap.fog = vec![fog];

    let mut ai = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Medium);
    let cmds_unsafe = ai.run_economy_loop_with_map(&snap, &registry, &[], Some(&map));
    assert!(
        !cmds_unsafe.iter().any(|c| matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::Reclaim { .. } | PlayerCommand::ReclaimTarget { .. },
                ..
            }
        )),
        "land builder must NOT reclaim enemy-guarded or cross-water unreachable wrecks: {cmds_unsafe:?}"
    );

    // Add a safe reachable wreck at (6, 6) (>12 tiles from enemy tank at (18, 17)) -> builder reclaims it!
    snap.wrecks.push(rw_sim::WreckSnapshot {
        id: rw_sim::WreckId::new(3, 0),
        unit_type: unit_ids::TANK,
        pos: map.tile_to_world_center(TilePos::new(6, 6)),
        heading: rw_types::AngleFx::ZERO,
        remaining_credits: 400,
        max_credits: 400,
    });
    let cmds_safe = ai.run_economy_loop_with_map(&snap, &registry, &[], Some(&map));
    assert!(
        cmds_safe.iter().any(|c| matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::ReclaimTarget {
                    target_wreck: Some(wid),
                    target_unit: None,
                    ..
                },
                ..
            } if *wid == rw_sim::WreckId::new(3, 0)
        )),
        "land builder must reclaim the safe, reachable wreck on home island: {cmds_safe:?}"
    );

    // 2. Blocked factory exit recovery: completed Sea Factory in deep water with an idle gunboat
    //    parked directly on its exit (and NO active `producer_queue_free_tick`) must nudge the
    //    gunboat onto a deep-water tile, NOT onto land!
    let mut sea_snap = make_minimal_snapshot(
        Tick(2_400),
        4_000,
        vec![
            make_unit_snapshot(
                UnitId::new(1, 0),
                unit_ids::COMMAND_CENTER,
                TeamId(0),
                map.tile_to_world_center(TilePos::new(10, 10)),
                3_000,
                3_000,
                true,
                MoveDomain::Land,
            ),
            make_unit_snapshot(
                UnitId::new(10, 0),
                unit_ids::NAVAL_FACTORY,
                TeamId(0),
                map.tile_to_world_center(TilePos::new(26, 26)),
                1_500,
                1_500,
                true,
                MoveDomain::Naval,
            ),
            make_unit_snapshot(
                UnitId::new(11, 0),
                unit_ids::NAVAL_DESTROYER,
                TeamId(0),
                map.tile_to_world_center(TilePos::new(27, 26)),
                300,
                300,
                false,
                MoveDomain::Naval,
            ),
        ],
    );
    let mut sea_fog = make_team_fog(64, 64, TeamId(0));
    sea_fog.reveal_all = true;
    sea_snap.fog = vec![sea_fog];
    let mut sea_ai = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Medium);
    let sea_cmds = sea_ai.run_tactics_loop_with_map(&sea_snap, &registry, Some(&map));
    let nudge_tile = sea_cmds
        .iter()
        .find_map(|c| match c {
            SimCommand::Player {
                command: PlayerCommand::Move { units, destination, .. },
                ..
            } if units.contains(&UnitId::new(11, 0)) => {
                Some(TilePos::from_world(*destination, sea_snap.tile_size))
            }
            _ => None,
        })
        .expect("idle gunboat blocking sea factory exit must be nudged even without an active queue timer");
    assert_eq!(
        map.tile_at(nudge_tile),
        Some(rw_types::TerrainKind::DeepWater),
        "sea factory exit nudge destination must be passable DeepWater, got {nudge_tile:?}"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies Pass 4 AI parity fixes: ExpFactory bypass of max_fac, trapped-builder Stop, squad formation transition/reset, and single-target high-value nuke launch"
)]
fn pass4_ai_exp_factory_cap_trapped_stop_formation_transitions_and_high_value_nuke() {
    let mut reg = default_cyberpunk_registry();
    let exp_fac_id = UnitTypeId(99);
    let mut exp_fac = reg
        .unit(unit_ids::LAND_FACTORY)
        .expect("land factory")
        .clone();
    exp_fac.id = exp_fac_id;
    exp_fac.code_name = String::from("core:experimental_factory");
    exp_fac.display_name = String::from("Experimental Factory");
    exp_fac.cost_credits = 15_000;
    exp_fac.traits.tech_tier = Some(3);
    exp_fac.traits.is_structure = Some(true);
    exp_fac.traits.role = Some(String::from("factory"));
    reg.units.push(exp_fac);
    if let Some(eng) = reg
        .units
        .iter_mut()
        .find(|u| u.id == unit_ids::COMBAT_ENGINEER)
    {
        eng.traits.can_build = vec![exp_fac_id, unit_ids::LAND_FACTORY, unit_ids::EXTRACTOR_T1];
    }
    let registry = Arc::new(reg);
    let map = MapData::flat_industrial(64, 64);

    // 1. VeryHard AI at max_factories() (8 regular factories) with >20_000 credits and a T2
    //    Combat Engineer MUST still be allowed to construct an Experimental Factory!
    let mut exp_units = vec![
        make_unit_snapshot(
            UnitId::new(1, 0),
            unit_ids::COMMAND_CENTER,
            TeamId(0),
            map.tile_to_world_center(TilePos::new(10, 10)),
            3_000,
            3_000,
            true,
            MoveDomain::Land,
        ),
        make_unit_snapshot(
            UnitId::new(2, 0),
            unit_ids::COMBAT_ENGINEER,
            TeamId(0),
            map.tile_to_world_center(TilePos::new(14, 14)),
            600,
            600,
            false,
            MoveDomain::Hover,
        ),
    ];
    for idx in 0..8_u32 {
        let row = i32::try_from(idx / 4).unwrap_or(0);
        let col = i32::try_from(idx % 4).unwrap_or(0);
        exp_units.push(make_unit_snapshot(
            UnitId::new(10 + idx, 0),
            unit_ids::LAND_FACTORY,
            TeamId(0),
            map.tile_to_world_center(TilePos::new(6 + col * 5, 22 + row * 5)),
            1_800,
            1_800,
            true,
            MoveDomain::Land,
        ));
    }
    let mut exp_snap = make_minimal_snapshot(Tick(12_000), 30_000, exp_units);
    exp_snap.teams[0].income_per_sec = 80;
    exp_snap.players[0].income_per_sec = 80;
    let mut exp_fog = make_team_fog(64, 64, TeamId(0));
    exp_fog.reveal_all = true;
    exp_snap.fog = vec![exp_fog];
    let mut exp_ai =
        AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::VeryHard);
    let exp_cmds = exp_ai.run_economy_loop_with_map(&exp_snap, &registry, &[], Some(&map));
    assert!(
        exp_cmds.iter().any(|c| matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::BuildStructure { structure_type, .. },
                ..
            } if *structure_type == exp_fac_id
        )),
        "VeryHard AI with 8 regular factories and 30_000 credits must still build ExperimentalFactory: {exp_cmds:?}"
    );

    // 2. Trapped builder stalled for 3 consecutive economy ticks must emit PlayerCommand::Stop
    //    and clear its stuck assignment & stall tracker cleanly.
    let mut trap_ai =
        AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Medium);
    let mut trap_state = trap_ai.export_state();
    let builder_id = UnitId::new(2, 0);
    trap_state
        .assigned_build_targets
        .push((builder_id, TilePos::new(30, 30)));
    trap_state
        .assigned_build_types
        .push((builder_id, unit_ids::LAND_FACTORY));
    trap_ai.restore_state(trap_state);

    let mut stalled_builder = make_unit_snapshot(
        builder_id,
        unit_ids::BUILDER,
        TeamId(0),
        map.tile_to_world_center(TilePos::new(10, 10)),
        250,
        250,
        false,
        MoveDomain::Land,
    );
    stalled_builder.is_moving = false;
    stalled_builder
        .queued_waypoints
        .push(map.tile_to_world_center(TilePos::new(30, 30)));
    let mut trap_snap = make_minimal_snapshot(
        Tick(1_200),
        1_000,
        vec![
            make_unit_snapshot(
                UnitId::new(1, 0),
                unit_ids::COMMAND_CENTER,
                TeamId(0),
                map.tile_to_world_center(TilePos::new(8, 8)),
                3_000,
                3_000,
                true,
                MoveDomain::Land,
            ),
            stalled_builder,
        ],
    );
    let mut trap_fog = make_team_fog(64, 64, TeamId(0));
    trap_fog.reveal_all = true;
    trap_snap.fog = vec![trap_fog];

    let mut saw_stop = false;
    for step in 0..4_u64 {
        trap_snap.tick = Tick(1_200 + step * 120);
        let cmds = trap_ai.run_economy_loop_with_map(&trap_snap, &registry, &[], Some(&map));
        if cmds.iter().any(|c| {
            matches!(
                c,
                SimCommand::Player {
                    command: PlayerCommand::Stop { units },
                    ..
                } if units.contains(&builder_id)
            )
        }) {
            saw_stop = true;
            break;
        }
    }
    assert!(
        saw_stop,
        "trapped builder stalled across 3 economy ticks must emit PlayerCommand::Stop"
    );

    // 3. Squad formation transitions: under splash danger, emit SpreadAntiSplash ONCE (no spam),
    //    then emit Default once splash danger clears.
    let mut form_ai = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
    let squad_pos = map.tile_to_world_center(TilePos::new(20, 20));
    let enemy_pos = map.tile_to_world_center(TilePos::new(28, 20));
    let mut form_units = vec![
        make_unit_snapshot(
            UnitId::new(1, 0),
            unit_ids::COMMAND_CENTER,
            TeamId(0),
            map.tile_to_world_center(TilePos::new(8, 8)),
            3_000,
            3_000,
            true,
            MoveDomain::Land,
        ),
        make_unit_snapshot(
            UnitId::new(90, 0),
            unit_ids::COMMAND_CENTER,
            TeamId(1),
            enemy_pos,
            3_000,
            3_000,
            true,
            MoveDomain::Land,
        ),
    ];
    for idx in 0..8_u32 {
        form_units.push(make_unit_snapshot(
            UnitId::new(20 + idx, 0),
            unit_ids::TANK,
            TeamId(0),
            squad_pos,
            300,
            300,
            false,
            MoveDomain::Land,
        ));
    }
    let mut form_snap = make_minimal_snapshot(Tick(12_000), 2_000, form_units);
    let mut form_fog = make_team_fog(64, 64, TeamId(0));
    form_fog.reveal_all = true;
    form_fog.explicit_reveal_all = true;
    form_snap.fog = vec![form_fog];
    form_snap.projectiles.push(rw_sim::ProjectileSnapshot {
        creation_seq: 1,
        apex_reached: false,
        id: rw_types::ProjectileId::new(1, 0),
        weapon_id: rw_types::WeaponId(0),
        kind: rw_types::ProjectileKind::Ballistic,
        team: TeamId(1),
        source: UnitId::new(90, 0),
        source_stealth: false,
        source_submerged: false,
        source_pos: enemy_pos,
        pos: enemy_pos,
        prev_pos: enemy_pos,
        vel: Vec2Fx::ZERO,
        target_pos: squad_pos,
        splash_radius: Fixed::from_int(3),
    });

    let c1 = form_ai.run_tactics_loop_with_map(&form_snap, &registry, Some(&map));
    assert!(
        c1.iter().any(|c| matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::SetFormation {
                    formation: rw_types::Formation::SpreadAntiSplash,
                    ..
                },
                ..
            }
        )),
        "first splash tactics tick must transition squad to SpreadAntiSplash: {c1:?}"
    );
    form_snap.tick = Tick(12_060);
    let c2 = form_ai.run_tactics_loop_with_map(&form_snap, &registry, Some(&map));
    assert!(
        !c2.iter().any(|c| matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::SetFormation { .. },
                ..
            }
        )),
        "subsequent splash tick must NOT spam duplicate SetFormation commands: {c2:?}"
    );
    form_snap.projectiles.clear();
    form_snap.tick = Tick(12_120);
    let c3 = form_ai.run_tactics_loop_with_map(&form_snap, &registry, Some(&map));
    assert!(
        c3.iter().any(|c| matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::SetFormation {
                    formation: rw_types::Formation::Default,
                    ..
                },
                ..
            }
        )),
        "clearing splash danger must restore squad to Formation::Default: {c3:?}"
    );

    // 4. Ready Nuke Silo launches at a single visible enemy Command Center without needing >= 3
    //    visible enemy units.
    let mut silo = make_unit_snapshot(
        UnitId::new(50, 0),
        unit_ids::NUKE_SILO,
        TeamId(0),
        map.tile_to_world_center(TilePos::new(10, 10)),
        2_000,
        2_000,
        true,
        MoveDomain::Land,
    );
    silo.stored_nukes = 1;
    let mut nuke_snap = make_minimal_snapshot(
        Tick(15_000),
        2_000,
        vec![
            make_unit_snapshot(
                UnitId::new(1, 0),
                unit_ids::COMMAND_CENTER,
                TeamId(0),
                map.tile_to_world_center(TilePos::new(8, 8)),
                3_000,
                3_000,
                true,
                MoveDomain::Land,
            ),
            silo,
            make_unit_snapshot(
                UnitId::new(99, 0),
                unit_ids::COMMAND_CENTER,
                TeamId(1),
                map.tile_to_world_center(TilePos::new(52, 52)),
                3_000,
                3_000,
                true,
                MoveDomain::Land,
            ),
        ],
    );
    let mut nuke_fog = make_team_fog(64, 64, TeamId(0));
    nuke_fog.reveal_all = true;
    nuke_snap.fog = vec![nuke_fog];
    let mut nuke_ai =
        AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::VeryHard);
    let nuke_cmds = nuke_ai.run_tactics_loop_with_map(&nuke_snap, &registry, Some(&map));
    assert!(
        nuke_cmds.iter().any(|c| matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::LaunchNuke { silo, .. },
                ..
            } if *silo == UnitId::new(50, 0)
        )),
        "loaded nuke silo must launch at a lone visible enemy Command Center: {nuke_cmds:?}"
    );
}

#[test]
fn pass5_ensure_water_profile_recomputes_when_upgrading_from_elevation_fallback_to_map_data() {
    let registry = default_cyberpunk_registry();
    let mut map = MapData::flat_industrial(64, 64);
    map.spawns = vec![TilePos::new(10, 10), TilePos::new(54, 54)];
    // Carve an impassable lava divide across the middle on `MapData` while leaving `snapshot.elevation`
    // flat land (`3`), so elevation-fallback sees a connected land map while authoritative `MapData`
    // detects `air_only_isolated == true`.
    for y in 0..64 {
        for x in 30..=33 {
            let _ = map.set_tile(TilePos::new(x, y), TerrainKind::MoltenSlag);
        }
    }

    let cc = make_unit_snapshot(
        UnitId::new(1, 0),
        unit_ids::COMMAND_CENTER,
        TeamId(0),
        map.tile_to_world_center(TilePos::new(10, 10)),
        4_000,
        4_000,
        true,
        MoveDomain::Land,
    );
    let mut snap = make_minimal_snapshot(Tick(120), 4_000, vec![cc]);
    snap.elevation = vec![3_u8; 64 * 64];
    let mut fog = make_team_fog(64, 64, TeamId(0));
    fog.reveal_all = true;
    snap.fog = vec![fog];

    let mut ai = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Hard);
    // Step 1: call without `MapData` (populates elevation-fallback water profile & island masks).
    let _ = ai.run_grand_strategy_loop(&snap, &registry);
    assert_eq!(
        ai.directive().preferred_domain,
        Some(MoveDomain::Land),
        "elevation-fallback flat land should prefer Land"
    );

    // Step 2: advance past posture hold window and supply authoritative `MapData` with lava divide.
    snap.tick = Tick(1_000);
    let _ = ai.run_grand_strategy_loop_with_map(&snap, &registry, Some(&map));
    assert_eq!(
        ai.directive().preferred_domain,
        Some(MoveDomain::Air),
        "providing authoritative MapData after elevation fallback must invalidate cached water profile and detect air-only lava divide"
    );
}

#[test]
fn pass5_central_lake_land_army_never_stalls_on_unreachable_center_island() {
    let map_path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../maps/central_lake.tmx");
    let loaded = rw_sim::tmx::load_tmx_map(&map_path).expect("load central_lake.tmx");
    let map = loaded.map;
    let registry = default_cyberpunk_registry();

    let sp0 = map.spawns[0];
    let sp1 = map.spawns[1];

    // Build T0 base + 10 land tanks at spawn 0, with fog explored everywhere EXCEPT the
    // unreachable central lake island (so both `unexplored_sectors` and `map_center` point to
    // the water-ringed center island) and NO visible enemies.
    let mut units = vec![make_unit_snapshot(
        UnitId::new(1, 0),
        unit_ids::COMMAND_CENTER,
        TeamId(0),
        map.tile_to_world_center(sp0),
        4_000,
        4_000,
        true,
        MoveDomain::Land,
    )];
    for i in 0..10_u32 {
        units.push(make_unit_snapshot(
            UnitId::new(10 + i, 0),
            unit_ids::TANK,
            TeamId(0),
            map.tile_to_world_center(TilePos::new(
                sp0.x + i32::try_from(i % 4).unwrap_or(0) - 2,
                sp0.y - 3,
            )),
            400,
            400,
            false,
            MoveDomain::Land,
        ));
    }

    let mut snap = make_minimal_snapshot(Tick(48_000), 4_000, units);
    snap.map_width = map.width;
    snap.map_height = map.height;
    snap.tile_size = map.tile_size;
    let mut fog = make_team_fog(map.width, map.height, TeamId(0));
    // Mark all tiles explored EXCEPT the central lake region (x in 45..=85, y in 45..=85).
    for y in 0..usize::from(map.height) {
        for x in 0..usize::from(map.width) {
            if !(45..=85).contains(&x) || !(45..=85).contains(&y) {
                let idx = y * usize::from(map.width) + x;
                fog.explored[idx / 64] |= 1_u64 << (idx % 64);
            }
        }
    }
    snap.fog = vec![fog];

    let mut ai = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Medium);
    let _ = ai.run_grand_strategy_loop_with_map(&snap, &registry, Some(&map));
    let cmds = ai.run_tactics_loop_with_map(&snap, &registry, Some(&map));

    let attack_dests: Vec<TilePos> = cmds
        .iter()
        .filter_map(|c| match c {
            SimCommand::Player {
                command: PlayerCommand::AttackMove { destination, .. },
                ..
            } => Some(TilePos::from_world(*destination, map.tile_size)),
            _ => None,
        })
        .collect();
    assert!(
        !attack_dests.is_empty(),
        "Medium land army must emit AttackMove after grace period on central_lake: {cmds:?}"
    );
    for dest in attack_dests {
        let on_center_island = (48..=72).contains(&dest.x) && (50..=72).contains(&dest.y);
        assert!(
            !on_center_island,
            "Land army on central_lake must NEVER target unreachable center lake island, got {dest:?}"
        );
        // Destination must be land-passable and in the northern half heading toward sp1!
        assert!(
            rw_sim::pathing::terrain_passable_at(&map, dest, MoveDomain::Land, false),
            "Land army fallback destination {dest:?} must be Land-passable on central_lake"
        );
        assert!(
            dest.y.abs_diff(sp1.y) <= 24,
            "Land army fallback destination {dest:?} must route toward reachable north spawn {sp1:?}"
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end allied AI per-player budget and unit-cap isolation test"
)]
fn f1_f19_allied_ai_respects_per_player_budget_and_unit_cap() {
    let registry = Arc::new(default_cyberpunk_registry());
    let map = MapData::flat_industrial(48, 48);
    let mut cfg = MatchConfig::default_skirmish(0xF119_0001, "allied_ai_budget_cap");
    cfg.set_fog_mode(rw_types::FogMode::None);
    cfg.starting_credits = 0;
    cfg.unit_cap_per_team = 2;
    cfg.players = vec![
        rw_types::PlayerSlot {
            id: PlayerId(0),
            team: TeamId(0),
            name: String::from("HumanAlly"),
            control: rw_types::PlayerControl::Human,
            color_index: 0,
        },
        rw_types::PlayerSlot {
            id: PlayerId(1),
            team: TeamId(0),
            name: String::from("AiAlly"),
            control: rw_types::PlayerControl::Ai,
            color_index: 1,
        },
        rw_types::PlayerSlot {
            id: PlayerId(2),
            team: TeamId(1),
            name: String::from("Enemy"),
            control: rw_types::PlayerControl::Ai,
            color_index: 2,
        },
    ];
    let mut world = SimWorld::with_world(map.clone(), Arc::clone(&registry), cfg.seed, 2, cfg);
    // Give Human ally P0 $50,000 and 5 tanks, while AI ally P1 has $0 and 1 factory + 0 mobile units.
    world.set_player_credits(PlayerId(0), 50_000);
    world.set_player_credits(PlayerId(1), 0);
    let mut setup_cmds = Vec::new();
    for i in 0..5 {
        setup_cmds.push(SimCommand::SandboxSpawnUnit {
            team: TeamId(0),
            owner: Some(PlayerId(0)),
            unit_type: unit_ids::TANK,
            pos: Vec2Fx::from_ints(8 + i * 2, 8),
            count: 1,
        });
    }
    setup_cmds.push(SimCommand::SandboxSpawnUnit {
        team: TeamId(0),
        owner: Some(PlayerId(1)),
        unit_type: unit_ids::LAND_FACTORY,
        pos: Vec2Fx::from_ints(12, 16),
        count: 1,
    });
    setup_cmds.push(SimCommand::SandboxSpawnUnit {
        team: TeamId(1),
        owner: Some(PlayerId(2)),
        unit_type: unit_ids::COMMAND_CENTER,
        pos: Vec2Fx::from_ints(38, 38),
        count: 1,
    });
    let _ = world.step(&setup_cmds);

    let mut ai = AiCommander::new(TeamId(0), PlayerId(1)).with_difficulty(AiDifficulty::Hard);
    let snap_broke = world.snapshot();
    let cmds_broke = ai.run_economy_loop_with_map(&snap_broke, &registry, &[], Some(&map));
    assert!(
        !cmds_broke.iter().any(|c| matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::QueueProduction { .. }
                    | PlayerCommand::BuildStructure { .. },
                ..
            }
        )),
        "Allied AI P1 with $0 must NOT spend Human ally P0's $50,000 budget: {cmds_broke:?}"
    );

    // Now give P1 $10,000 while P0 still owns 5 tanks (> cap 2). Since unit cap is per-player,
    // P1 (0 mobile units < cap 2) MUST still be allowed to queue production!
    world.set_player_credits(PlayerId(1), 10_000);
    let snap_funded = world.snapshot();
    let cmds_funded = ai.run_economy_loop_with_map(&snap_funded, &registry, &[], Some(&map));
    assert!(
        cmds_funded.iter().any(|c| matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::QueueProduction { .. },
                ..
            }
        )),
        "Allied AI P1 with 0/2 owned units must queue production even when ally P0 owns 5 units: {cmds_funded:?}"
    );

    // Once P1 itself owns 2 mobile units (== cap 2), P1 MUST respect its own per-player cap!
    let _ = world.step(&[
        SimCommand::SandboxSpawnUnit {
            team: TeamId(0),
            owner: Some(PlayerId(1)),
            unit_type: unit_ids::TANK,
            pos: Vec2Fx::from_ints(14, 20),
            count: 1,
        },
        SimCommand::SandboxSpawnUnit {
            team: TeamId(0),
            owner: Some(PlayerId(1)),
            unit_type: unit_ids::TANK,
            pos: Vec2Fx::from_ints(16, 20),
            count: 1,
        },
    ]);
    let mut ai_capped =
        AiCommander::new(TeamId(0), PlayerId(1)).with_difficulty(AiDifficulty::Hard);
    let snap_capped = world.snapshot();
    let cmds_capped = ai_capped.run_economy_loop_with_map(&snap_capped, &registry, &[], Some(&map));
    assert!(
        !cmds_capped.iter().any(|c| matches!(
            c,
            SimCommand::Player {
                command: PlayerCommand::QueueProduction { .. },
                ..
            }
        )),
        "Allied AI P1 at 2/2 owned units must NOT queue more units: {cmds_capped:?}"
    );
}

#[test]
fn radar_preserves_subtile_precision_at_large_world_coordinates() {
    let pos = Vec2Fx::new(Fixed::from_raw(300 * Fixed::SCALE + 1), Fixed::from_int(40));
    let enemy = make_unit_snapshot(
        UnitId::new(1, 0),
        unit_ids::TANK,
        TeamId(1),
        pos,
        100,
        100,
        false,
        MoveDomain::Land,
    );
    let mut snap = make_minimal_snapshot(Tick(1), 100, vec![enemy]);
    snap.tile_size = Fixed::from_int(8);
    snap.fog[0] = make_team_fog(64, 64, TeamId(0));
    set_fog_rect(&mut snap.fog[0].radar, 64, 37..=37, 5..=5);
    let registry = default_cyberpunk_registry();
    let intel = TeamPerception::from_snapshot(&snap, TeamId(0), &registry, None);
    assert!(
        intel.visible_enemies.is_empty(),
        "radar must not reveal units"
    );
    assert_eq!(intel.radar_blips.len(), 1);
    assert_eq!(intel.radar_blips[0].pos, pos);
}

#[test]
fn command_center_role_controls_rebuild_even_with_misleading_names() {
    let mut registry = default_cyberpunk_registry();
    for unit in &mut registry.units {
        if unit.id == unit_ids::COMMAND_CENTER {
            unit.code_name = "custom:base".into();
            unit.traits.role = Some("command_center".into());
            unit.traits.is_structure = Some(true);
        } else if unit.id == unit_ids::LAND_FACTORY {
            unit.code_name = "custom:command_center_decoy".into();
            unit.traits.role = Some("factory".into());
            unit.traits.is_structure = Some(true);
        }
    }
    let catalog = RegistryCatalog::from_registry(&registry);
    let hq = catalog.get(unit_ids::COMMAND_CENTER).expect("headquarters");
    let factory = catalog.get(unit_ids::LAND_FACTORY).expect("factory");
    assert!(hq.is_command_center);
    assert!(!factory.is_command_center);
    assert!(!catalog.buildable_structures().contains(&hq));
    assert!(catalog.buildable_structures().contains(&factory));
    assert!(catalog.buildable_structures_with_hq(true).contains(&hq));
}

#[test]
fn medium_army_limit_includes_factory_items_after_estimates_expire() {
    let registry = Arc::new(default_cyberpunk_registry());
    let map = MapData::flat_industrial(64, 64);
    let mut cfg = MatchConfig::default_skirmish(2525, "army_limit");
    cfg.set_fog_mode(rw_types::FogMode::None);
    cfg.starting_credits = 10_000;
    let mut w = SimWorld::with_world(map.clone(), Arc::clone(&registry), cfg.seed, 2, cfg);
    let factory = w
        .spawn_unit(TeamId(0), unit_ids::LAND_FACTORY, Vec2Fx::from_ints(12, 16))
        .expect("factory");
    w.spawn_unit(
        TeamId(0),
        unit_ids::COMBAT_ENGINEER,
        Vec2Fx::from_ints(4, 6),
    )
    .expect("engineer");
    for n in 0..61 {
        w.spawn_unit(
            TeamId(0),
            unit_ids::TANK,
            Vec2Fx::from_ints(20 + n % 10 * 2, 20 + n / 10 * 2),
        )
        .expect("tank");
    }
    let would_queue = |w: &SimWorld| {
        let mut commander =
            AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::Medium);
        let commands =
            commander.run_economy_loop_with_map(&w.snapshot(), &registry, &[], Some(&map));
        commands.iter().any(|command| {
            matches!(
                command,
                SimCommand::Player {
                    command: PlayerCommand::QueueProduction { .. },
                    ..
                }
            )
        })
    };
    assert!(would_queue(&w));
    w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::QueueProduction {
            factory,
            unit_type: unit_ids::TANK,
            count: 1,
        },
    }]);
    assert_eq!(w.player_unit_and_queue_count(PlayerId(0)), 63);
    // A fresh commander has no local timer for the item still in that queue.
    assert!(!would_queue(&w));
}

#[test]
fn stock_tactics_share_decisions_across_income_tiers_and_survive_restore() {
    let registry = Arc::new(default_cyberpunk_registry());
    let map = MapData::flat_industrial(64, 64);
    let mut cfg = MatchConfig::default_skirmish(25, "stock_tactics");
    cfg.set_fog_mode(rw_types::FogMode::None);
    let mut world = SimWorld::with_world(map.clone(), Arc::clone(&registry), cfg.seed, 2, cfg);
    for (team, kind, x) in [
        (0, unit_ids::COMMAND_CENTER, 8),
        (0, unit_ids::LAND_FACTORY, 13),
        (0, unit_ids::BUILDER, 16),
        (0, unit_ids::TANK, 18),
        (1, unit_ids::TANK, 23),
    ] {
        world
            .spawn_unit(TeamId(team), kind, Vec2Fx::from_ints(x, 10))
            .unwrap();
    }
    world.step(&[]);
    let mut snapshot = world.snapshot();
    let mut commanders = AiDifficulty::ALL.map(|tier| {
        let mut ai = AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(tier);
        assert!(!ai.stock_tactics());
        assert_eq!(ai.decision_profile(), tier);
        ai.set_stock_tactics(true);
        assert_eq!(ai.difficulty(), tier);
        ai
    });
    assert_eq!(
        commanders
            .each_ref()
            .map(|c| c.difficulty().income_multiplier_pct()),
        [40, 70, 100, 140, 180, 370]
    );
    for (ai, interval) in commanders.iter_mut().zip([72, 72, 72, 72, 30, 24]) {
        let first = ai.tick_with_map(&snapshot, &registry, &[], Some(&map), false);
        assert!(
            !first.is_empty(),
            "expected orders for {:?}",
            ai.difficulty()
        );
        assert!(!ai.is_due_at(Tick(interval)));
        assert!(ai.is_due_at(Tick(interval + 1)));
        let mut resumed = AiCommander::new(TeamId(0), PlayerId(0));
        resumed
            .restore_from_state_bytes(&ai.to_state_bytes().unwrap())
            .unwrap();
        assert_eq!(resumed.export_state(), ai.export_state());
        *ai = resumed;
    }

    // Present identical observations and funds to isolate decision rules from income.
    for tick in [2, 73, 151, 301, 1_201, 7_201] {
        snapshot.tick = Tick(tick);
        let actions = commanders[..4]
            .iter_mut()
            .map(|ai| ai.tick_with_map(&snapshot, &registry, &[], Some(&map), false))
            .collect::<Vec<_>>();
        assert!(
            actions.windows(2).all(|pair| pair[0] == pair[1]),
            "tick {tick}: {actions:?}"
        );
        let mut expected = commanders[0].export_state();
        for commander in &commanders[1..4] {
            expected.difficulty = commander.difficulty();
            assert_eq!(commander.export_state(), expected);
        }
    }
    let mut missing_stock_tactics = serde_json::to_value(commanders[3].export_state()).unwrap();
    missing_stock_tactics
        .as_object_mut()
        .unwrap()
        .remove("stock_tactics");
    assert!(
        commanders[3]
            .restore_from_state_bytes(&serde_json::to_vec(&missing_stock_tactics).unwrap())
            .is_err(),
        "missing stock_tactics field must be rejected"
    );
    assert!(commanders[3].stock_tactics());

    for legacy_key in [
        "scout_sector_cursor",
        "prev_friendly_combat_power",
        "last_active_tick",
        "was_frozen",
    ] {
        let mut with_legacy = serde_json::to_value(commanders[3].export_state()).unwrap();
        with_legacy
            .as_object_mut()
            .unwrap()
            .insert(String::from(legacy_key), serde_json::json!(0));
        assert!(
            commanders[3]
                .restore_from_state_bytes(&serde_json::to_vec(&with_legacy).unwrap())
                .is_err(),
            "unknown legacy key '{legacy_key}' must be rejected"
        );
    }
}

#[test]
fn stock_tactics_gate_experimental_factories_and_larger_late_groups_separately() {
    let mut ai = AiCommander::new(TeamId(0), PlayerId(0));
    ai.set_stock_tactics(true);
    for tier in AiDifficulty::ALL {
        ai.set_difficulty(tier);
        let profile = ai.decision_profile();
        assert_eq!(
            profile.allows_experimentals(),
            tier >= AiDifficulty::VeryHard
        );
        let impossible = tier == AiDifficulty::Impossible;
        assert_eq!(
            profile.defense_squad_size(),
            if impossible { 10 } else { 8 }
        );
        assert_eq!(
            profile.expansion_cooldown_ticks(),
            if impossible { 400 } else { 2_000 }
        );
        assert_eq!(
            tier.stock_assault_wave_size(0, true),
            if impossible { 10 } else { 5 }
        );
        assert_eq!(
            [0, 1, 2, 4, 5, 24, 25].map(|w| tier.stock_assault_wave_size(w, false)),
            if impossible {
                [3, 3, 5, 5, 14, 14, 18]
            } else {
                [3, 3, 5, 5, 7, 7, 7]
            }
        );
    }
}

#[test]
fn idle_builder_only_assists_an_uncontested_site() {
    let registry = default_cyberpunk_registry();
    let mut site = make_unit_snapshot(
        UnitId::new(2, 0),
        unit_ids::LAND_FACTORY,
        TeamId(0),
        Vec2Fx::from_ints(25, 12),
        500,
        1000,
        true,
        MoveDomain::Land,
    );
    site.build_progress_pct = 50;
    let mut snap = make_minimal_snapshot(
        Tick(120),
        0,
        vec![
            make_unit_snapshot(
                UnitId::new(0, 0),
                unit_ids::COMMAND_CENTER,
                TeamId(0),
                Vec2Fx::from_ints(10, 12),
                3000,
                3000,
                true,
                MoveDomain::Land,
            ),
            make_unit_snapshot(
                UnitId::new(1, 0),
                unit_ids::BUILDER,
                TeamId(0),
                Vec2Fx::from_ints(14, 12),
                250,
                250,
                false,
                MoveDomain::Land,
            ),
            site,
        ],
    );
    let assists = |snapshot: &WorldRenderSnapshot| {
        let mut ai =
            AiCommander::new(TeamId(0), PlayerId(0)).with_difficulty(AiDifficulty::VeryHard);
        ai.run_economy_loop(snapshot, &registry, &[])
            .iter()
            .any(|c| {
                matches!(c,
                    SimCommand::Player { command: PlayerCommand::Guard { units, target }, .. }
                    if *target == UnitId::new(2, 0) && units == &[UnitId::new(1, 0)]
                )
            })
    };
    assert!(assists(&snap));
    snap.units.push(make_unit_snapshot(
        UnitId::new(3, 0),
        unit_ids::TANK,
        TeamId(1),
        Vec2Fx::from_ints(35, 12),
        420,
        420,
        false,
        MoveDomain::Land,
    ));
    assert!(!assists(&snap));
    snap.units[3].pos = Vec2Fx::from_ints(36, 12);
    assert!(assists(&snap));
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers sparse noncontiguous player IDs, allied AI tiers, strict blob rejection, and stock restore parity"
)]
fn current_commander_and_sparse_tiers() {
    let registry = Arc::new(default_cyberpunk_registry());
    let map = MapData::flat_industrial(64, 64);
    let mut cfg = MatchConfig::default_skirmish(303, "sparse_tiers");
    cfg.set_fog_mode(rw_types::FogMode::None);
    cfg.players = vec![
        rw_types::PlayerSlot {
            id: PlayerId(0),
            name: String::from("Human"),
            team: TeamId(0),
            control: rw_types::PlayerControl::Human,
            color_index: 0,
        },
        rw_types::PlayerSlot {
            id: PlayerId(4),
            name: String::from("AlliedEasy"),
            team: TeamId(1),
            control: rw_types::PlayerControl::Ai,
            color_index: 4,
        },
        rw_types::PlayerSlot {
            id: PlayerId(7),
            name: String::from("AlliedImpossible"),
            team: TeamId(1),
            control: rw_types::PlayerControl::Ai,
            color_index: 7,
        },
    ];
    cfg.player_income_multiplier_pct.insert(4, 70);
    cfg.player_income_multiplier_pct.insert(7, 370);

    let mut world = SimWorld::with_world(map.clone(), Arc::clone(&registry), cfg.seed, 2, cfg);
    for (owner, kind, x, y) in [
        (PlayerId(0), unit_ids::COMMAND_CENTER, 8, 8),
        (PlayerId(4), unit_ids::COMMAND_CENTER, 48, 12),
        (PlayerId(4), unit_ids::LAND_FACTORY, 44, 12),
        (PlayerId(4), unit_ids::BUILDER, 42, 12),
        (PlayerId(7), unit_ids::COMMAND_CENTER, 48, 44),
        (PlayerId(7), unit_ids::LAND_FACTORY, 44, 44),
        (PlayerId(7), unit_ids::BUILDER, 42, 44),
    ] {
        world
            .spawn_unit_for_player(owner, kind, Vec2Fx::from_ints(x, y))
            .unwrap();
    }
    world.step(&[]);
    let mut snapshot = world.snapshot();

    // Two allied AI commanders on Team 1 with noncontiguous PlayerIds (4 and 7) and distinct tiers.
    let mut ai_p4_live =
        AiCommander::new(TeamId(1), PlayerId(4)).with_difficulty(AiDifficulty::Easy);
    ai_p4_live.set_stock_tactics(true);
    let mut ai_p7_live =
        AiCommander::new(TeamId(1), PlayerId(7)).with_difficulty(AiDifficulty::Impossible);
    ai_p7_live.set_stock_tactics(true);

    // Advance both commanders to populate stock planner bases, timers, and state.
    for tick in [1_u64, 73, 145] {
        snapshot.tick = Tick(tick);
        let _ = ai_p4_live.tick_with_map(&snapshot, &registry, &[], Some(&map), false);
        let _ = ai_p7_live.tick_with_map(&snapshot, &registry, &[], Some(&map), false);
    }

    let p4_bytes = ai_p4_live.to_state_bytes().expect("serialize P4");
    let p7_bytes = ai_p7_live.to_state_bytes().expect("serialize P7");

    // 1. Strict rejection: malformed JSON and mismatched (team, player) identities.
    let mut probe_p4 = AiCommander::new(TeamId(1), PlayerId(4));
    assert!(probe_p4.restore_from_state_bytes(b"{bad json").is_err());
    assert!(probe_p4.restore_from_state_bytes(&p7_bytes).is_err());
    let mut wrong_team = AiCommander::new(TeamId(2), PlayerId(4));
    assert!(wrong_team.restore_from_state_bytes(&p4_bytes).is_err());

    // 2. Strict rejection: missing required fields (including Option fields and nested stock fields).
    for missing_top in [
        "stock_tactics",
        "stock",
        "voyages",
        "frozen_since",
        "active_scout_sector",
        "builder_stall_tracker",
        "assigned_build_types",
        "pending_modular_slot_work",
    ] {
        let mut val: serde_json::Value = serde_json::from_slice(&p4_bytes).unwrap();
        assert!(
            val.as_object_mut().unwrap().remove(missing_top).is_some(),
            "current serialized AiCommanderState must explicitly emit '{missing_top}'"
        );
        assert!(
            probe_p4
                .restore_from_state_bytes(&serde_json::to_vec(&val).unwrap())
                .is_err(),
            "omitting '{missing_top}' must be rejected"
        );
    }

    for missing_stock in [
        "frozen_offset",
        "last_frozen_tick",
        "upgrade_rng_state",
        "upgrade_cooldown_until",
        "last_upgrade_tick",
    ] {
        let mut val: serde_json::Value = serde_json::from_slice(&p4_bytes).unwrap();
        assert!(
            val["stock"]
                .as_object_mut()
                .unwrap()
                .remove(missing_stock)
                .is_some(),
            "current serialized StockPlanner must explicitly emit '{missing_stock}'"
        );
        assert!(
            probe_p4
                .restore_from_state_bytes(&serde_json::to_vec(&val).unwrap())
                .is_err(),
            "omitting 'stock.{missing_stock}' must be rejected"
        );
    }

    // 3. Strict rejection: deleted legacy keys and unknown nested keys.
    for (key, value) in [
        ("scout_sector_cursor", serde_json::json!(0)),
        ("prev_friendly_combat_power", serde_json::json!(0)),
        ("last_active_tick", serde_json::json!(null)),
        ("was_frozen", serde_json::json!(false)),
    ] {
        let mut val: serde_json::Value = serde_json::from_slice(&p4_bytes).unwrap();
        val.as_object_mut().unwrap().insert(key.to_owned(), value);
        assert!(
            probe_p4
                .restore_from_state_bytes(&serde_json::to_vec(&val).unwrap())
                .is_err(),
            "unknown legacy key '{key}' must be rejected"
        );
    }
    for nested_obj in ["stock", "voyages"] {
        let mut val: serde_json::Value = serde_json::from_slice(&p4_bytes).unwrap();
        val[nested_obj]
            .as_object_mut()
            .unwrap()
            .insert(String::from("unknown_field"), serde_json::json!(1));
        assert!(
            probe_p4
                .restore_from_state_bytes(&serde_json::to_vec(&val).unwrap())
                .is_err(),
            "unknown nested key inside '{nested_obj}' must be rejected"
        );
    }

    // 4. Exact restore & identical stock decisions continuing across subsequent ticks!
    let mut ai_p4_restored = AiCommander::new(TeamId(1), PlayerId(4));
    ai_p4_restored
        .restore_from_state_bytes(&p4_bytes)
        .expect("restore P4");
    let mut ai_p7_restored = AiCommander::new(TeamId(1), PlayerId(7));
    ai_p7_restored
        .restore_from_state_bytes(&p7_bytes)
        .expect("restore P7");

    assert_eq!(ai_p4_restored.difficulty(), AiDifficulty::Easy);
    assert_eq!(ai_p7_restored.difficulty(), AiDifficulty::Impossible);
    assert!(ai_p4_restored.stock_tactics());
    assert!(ai_p7_restored.stock_tactics());
    assert_eq!(ai_p4_restored.export_state(), ai_p4_live.export_state());
    assert_eq!(ai_p7_restored.export_state(), ai_p7_live.export_state());

    for tick in [217_u64, 289, 361, 505] {
        snapshot.tick = Tick(tick);
        let live_p4_cmds = ai_p4_live.tick_with_map(&snapshot, &registry, &[], Some(&map), false);
        let rest_p4_cmds =
            ai_p4_restored.tick_with_map(&snapshot, &registry, &[], Some(&map), false);
        assert_eq!(
            rest_p4_cmds, live_p4_cmds,
            "restored P4 stock decisions diverged at tick {tick}"
        );

        let live_p7_cmds = ai_p7_live.tick_with_map(&snapshot, &registry, &[], Some(&map), false);
        let rest_p7_cmds =
            ai_p7_restored.tick_with_map(&snapshot, &registry, &[], Some(&map), false);
        assert_eq!(
            rest_p7_cmds, live_p7_cmds,
            "restored P7 stock decisions diverged at tick {tick}"
        );
    }
}

#[test]
fn phase3_medium5_nested_ai_directive_and_contacts_reject_unknown_and_omitted_keys() {
    use rw_ai::RememberedContact;
    use rw_types::{AiPosture, TargetPriority};

    let mut ai = AiCommander::new(TeamId(1), PlayerId(1));
    ai.set_directive(AiDirective {
        posture: AiPosture::TimingPush,
        target_priority: TargetPriority::Structure,
        attack_sector: Some(TilePos::new(10, 20)),
        defend_sector: Some(TilePos::new(4, 6)),
        preferred_domain: Some(MoveDomain::Land),
        updated_tick: Tick(120),
    });
    let mut state = ai.export_state();
    state.intel_contacts.push(RememberedContact {
        unit_id: UnitId::new(7, 1),
        unit_type: UnitTypeId(1),
        team: TeamId(0),
        pos: Vec2Fx::from_ints(12, 14),
        tile: TilePos::new(12, 14),
        is_structure: false,
        move_domain: MoveDomain::Land,
        cost_credits: 450,
        last_seen_tick: Tick(100),
    });
    let valid_bytes = serde_json::to_vec(&state).unwrap();

    // 1. Valid snapshot restores exact directive fields and intel contacts.
    let mut probe = AiCommander::new(TeamId(1), PlayerId(1));
    probe
        .restore_from_state_bytes(&valid_bytes)
        .expect("valid nested directive & contact snapshot must restore");
    assert_eq!(probe.directive().attack_sector, Some(TilePos::new(10, 20)));
    assert_eq!(probe.directive().defend_sector, Some(TilePos::new(4, 6)));
    assert_eq!(probe.directive().preferred_domain, Some(MoveDomain::Land));

    // 2. Omitting any nullable key inside `directive` MUST fail instead of silently clearing it.
    for nullable_key in ["attack_sector", "defend_sector", "preferred_domain"] {
        let mut val: serde_json::Value = serde_json::from_slice(&valid_bytes).unwrap();
        assert!(
            val["directive"]
                .as_object_mut()
                .unwrap()
                .remove(nullable_key)
                .is_some(),
            "exported directive must emit '{nullable_key}'"
        );
        assert!(
            probe
                .restore_from_state_bytes(&serde_json::to_vec(&val).unwrap())
                .is_err(),
            "omitting 'directive.{nullable_key}' must be rejected"
        );
    }

    // 3. Unknown field inside `directive` MUST fail.
    let mut extra_dir: serde_json::Value = serde_json::from_slice(&valid_bytes).unwrap();
    extra_dir["directive"]
        .as_object_mut()
        .unwrap()
        .insert(String::from("unexpected_flag"), serde_json::json!(true));
    assert!(
        probe
            .restore_from_state_bytes(&serde_json::to_vec(&extra_dir).unwrap())
            .is_err(),
        "unknown field inside nested directive must be rejected"
    );

    // 4. Unknown field inside `intel_contacts[0]` (`RememberedContact`) MUST fail.
    let mut extra_contact: serde_json::Value = serde_json::from_slice(&valid_bytes).unwrap();
    extra_contact["intel_contacts"][0]
        .as_object_mut()
        .unwrap()
        .insert(String::from("extra_intel"), serde_json::json!(123));
    assert!(
        probe
            .restore_from_state_bytes(&serde_json::to_vec(&extra_contact).unwrap())
            .is_err(),
        "unknown field inside nested RememberedContact must be rejected"
    );

    // 5. Public `AiDirective` remains compatible with optional-field omission (e.g. MCP JSON input).
    let public_minimal = serde_json::json!({
        "posture": "Boom",
        "target_priority": "Nearest",
        "updated_tick": 0
    });
    let parsed_public: AiDirective = serde_json::from_value(public_minimal).unwrap();
    assert_eq!(parsed_public.attack_sector, None);
    assert_eq!(parsed_public.defend_sector, None);
    assert_eq!(parsed_public.preferred_domain, None);
}
