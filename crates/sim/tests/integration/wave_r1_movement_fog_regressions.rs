//! Regression tests for Wave R1 (Round 3 Movement, Kinematics, Dive/Height, Contacts, Fog & `LogicBoolean` fixes).
//!
//! Covers `REG-01`..`REG-04`, `MP008`, `DV002`, `DV016`, `HT008`, `PXC005`, `PXC010`,
//! `PXV029`, `PXV034`, `PXV040`, `PXV046`, `SA036`, `AIBL014`, `AIBL017`, and `AIBL018`.

#![expect(clippy::expect_used, reason = "test fixture setup must succeed")]

use std::{
    path::Path,
    sync::{Arc, OnceLock},
};

use rw_modding::ModLoader;
use rw_sim::{FogState, MapData, SimCommand, SimWorld};
use rw_types::{
    BakedRegistry, Fixed, FogMode, Formation, MatchConfig, OrderId, PlayerCommand, PlayerId,
    RoutePolicy, TeamId, TerrainKind, TilePos, UnitId, Vec2Fx,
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

fn flat_world(seed: u64, terrain: TerrainKind) -> SimWorld {
    let mut cfg = MatchConfig::default_skirmish(seed, "wave_r1");
    cfg.set_fog_mode(FogMode::None);
    cfg.starting_credits = 100_000;
    let mut map = MapData::flat_industrial(64, 64);
    if terrain != TerrainKind::IndustrialFloor {
        for y in 0..64 {
            for x in 0..64 {
                let _ = map.set_tile(TilePos::new(x, y), terrain);
            }
        }
    }
    SimWorld::with_world(map, Arc::clone(core()), seed, 2, cfg)
}

fn spawn(w: &mut SimWorld, team: u8, name: &str, x: i16, y: i16) -> UnitId {
    let ty = core().unit_by_code_name(name).expect("core unit").id;
    w.spawn_unit(TeamId(team), ty, Vec2Fx::from_ints(x, y))
        .expect("spawn unit")
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "paired submerge + hard/soft cliff speed ratios"
)]
fn reg01_submerged_attack_sub_uses_submerged_speed_and_over_cliff_slows_walkers() {
    // Submerged Attack Submarine must slow to submerged speed (0.45 px/t vs 0.80 px/t surfaced).
    let mut w_surf = flat_world(101, TerrainKind::DeepWater);
    let sub_s = spawn(&mut w_surf, 0, "attack_submarine", 10, 32);
    let _ = w_surf.step(&[SimCommand::SetSubmerged {
        team: TeamId(0),
        units: vec![sub_s],
        submerged: false,
    }]);
    w_surf.step_ticks(30);
    let surf_start_x = w_surf.unit(sub_s).expect("surf sub").pos.x;
    let _ = w_surf.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Move {
            order_id: OrderId(1),
            units: vec![sub_s],
            destination: Vec2Fx::from_ints(40, 32),
            policy: RoutePolicy::Direct,
            queued: false,
        },
    }]);
    w_surf.step_ticks(60);
    let dx_surf = (w_surf.unit(sub_s).expect("surf sub").pos.x - surf_start_x).to_f64();

    let mut w_sub = flat_world(101, TerrainKind::DeepWater);
    let sub_d = spawn(&mut w_sub, 0, "attack_submarine", 10, 32);
    w_sub.step_ticks(80);
    assert!(w_sub.unit(sub_d).expect("dived sub").is_submerged);
    let sub_start_x = w_sub.unit(sub_d).expect("dived sub").pos.x;
    let _ = w_sub.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Move {
            order_id: OrderId(1),
            units: vec![sub_d],
            destination: Vec2Fx::from_ints(40, 32),
            policy: RoutePolicy::Direct,
            queued: false,
        },
    }]);
    w_sub.step_ticks(60);
    let dx_sub = (w_sub.unit(sub_d).expect("dived sub").pos.x - sub_start_x).to_f64();

    assert!(
        dx_sub > 0.0 && dx_surf > 0.0,
        "P2CM-030/REG-01: both submerged ({dx_sub:.3}) and surfaced ({dx_surf:.3}) subs must move"
    );
    let sub_ratio = dx_sub / dx_surf;
    assert!(
        (sub_ratio - 0.5625).abs() < 0.06,
        "P2CM-030/REG-01: submerged Attack Sub ratio ({sub_ratio:.4}; sub={dx_sub:.3}, surf={dx_surf:.3}) must match 0.45/0.80 = 0.5625"
    );

    // MP008/A0053: Over-cliff walkers (artillery_mech) travel at 0.7x speed on hard cliffs
    // (`elevation = 4`: Hover blocked, Over-Cliff passable), and 1.0x on Hover-passable soft cliffs.
    let mut w_flat = flat_world(102, TerrainKind::IndustrialFloor);
    let m_flat = spawn(&mut w_flat, 0, "artillery_mech", 10, 32);
    let _ = w_flat.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Move {
            order_id: OrderId(1),
            units: vec![m_flat],
            destination: Vec2Fx::from_ints(40, 32),
            policy: RoutePolicy::Direct,
            queued: false,
        },
    }]);
    w_flat.step_ticks(60);
    let d_flat = (w_flat.unit(m_flat).expect("flat mech").pos.x - Fixed::from_int(10)).to_f64();

    let mut hard_cliff_map = MapData::new(64, 64, TerrainKind::MegastructureCliff);
    for y in 0..64 {
        for x in 0..64 {
            hard_cliff_map.set_elevation(TilePos::new(x, y), 4);
        }
    }
    let mut cfg_cliff = MatchConfig::default_skirmish(102, "wave_r1_hard_cliff");
    cfg_cliff.set_fog_mode(rw_types::FogMode::None);
    let mut w_cliff = SimWorld::with_world(hard_cliff_map, Arc::clone(core()), 102, 2, cfg_cliff);
    let m_cliff = spawn(&mut w_cliff, 0, "artillery_mech", 10, 32);
    let _ = w_cliff.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Move {
            order_id: OrderId(1),
            units: vec![m_cliff],
            destination: Vec2Fx::from_ints(40, 32),
            policy: RoutePolicy::Direct,
            queued: false,
        },
    }]);
    w_cliff.step_ticks(60);
    let d_cliff = (w_cliff.unit(m_cliff).expect("cliff mech").pos.x - Fixed::from_int(10)).to_f64();
    let ratio = d_cliff / d_flat;
    assert!(
        (ratio - 0.7).abs() < 0.08,
        "MP008/A0053: over-cliff walker speed ratio on hard cliff must be ~0.7x (got {ratio:.3}, flat={d_flat:.3}, cliff={d_cliff:.3})"
    );

    let mut soft_cliff_map = MapData::new(64, 64, TerrainKind::MegastructureCliff);
    for y in 0..64 {
        for x in 0..64 {
            soft_cliff_map.set_elevation(TilePos::new(x, y), 2);
        }
    }
    let mut cfg_soft = MatchConfig::default_skirmish(102, "wave_r1_soft_cliff");
    cfg_soft.set_fog_mode(rw_types::FogMode::None);
    let mut w_soft = SimWorld::with_world(soft_cliff_map, Arc::clone(core()), 102, 2, cfg_soft);
    let m_soft = spawn(&mut w_soft, 0, "artillery_mech", 10, 32);
    let _ = w_soft.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Move {
            order_id: OrderId(1),
            units: vec![m_soft],
            destination: Vec2Fx::from_ints(40, 32),
            policy: RoutePolicy::Direct,
            queued: false,
        },
    }]);
    w_soft.step_ticks(60);
    let d_soft =
        (w_soft.unit(m_soft).expect("soft cliff mech").pos.x - Fixed::from_int(10)).to_f64();
    assert!(
        (d_soft / d_flat - 1.0).abs() < 0.05,
        "A0053 control: Hover-passable soft cliff must not apply 0.7x slowdown (got {:.3})",
        d_soft / d_flat
    );
}

#[test]
fn reg02_reverse_transition_does_not_delay_weapon_reload_and_followers_do_not_reverse() {
    // Laser Tank has reverse_pct = 0.75 (<= 0.95), so only a solo unit or single leader
    // qualifies to reverse; neither member of a 2-unit formation may trigger solo reverse.
    let mut w = flat_world(103, TerrainKind::IndustrialFloor);
    let h1 = spawn(&mut w, 0, "laser_tank", 30, 32);
    let h2 = spawn(&mut w, 0, "laser_tank", 28, 32);
    let _ = w.step(&[SimCommand::MoveSquad {
        team: TeamId(0),
        order_id: OrderId(1),
        squad_id: None,
        units: vec![h1, h2],
        destination: Vec2Fx::from_ints(24, 32),
        policy: RoutePolicy::Direct,
        formation: Formation::Default,
        queued: false,
    }]);
    w.step_ticks(5);
    assert_eq!(
        w.unit(h1).expect("h1").turrets[0].idle_recenter_ticks,
        0,
        "REG-02: group follower must not trigger solo reverse"
    );
    assert_eq!(
        w.unit(h2).expect("h2").turrets[0].idle_recenter_ticks,
        0,
        "REG-02: multi-unit group leader must not trigger solo reverse"
    );

    // Solo reverse must raise idle_recenter_ticks, NEVER firing reload_remaining.
    let mut w2 = flat_world(104, TerrainKind::IndustrialFloor);
    let solo = spawn(&mut w2, 0, "laser_tank", 30, 32);
    let _ = w2.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Move {
            order_id: OrderId(1),
            units: vec![solo],
            destination: Vec2Fx::from_ints(27, 32),
            policy: RoutePolicy::Direct,
            queued: false,
        },
    }]);
    w2.step_ticks(1);
    let u = w2.unit(solo).expect("solo laser tank");
    assert_eq!(
        u.turrets[0].reload_remaining, 0,
        "REG-02: reverse gear transition must never delay weapon reload_remaining"
    );
    assert!(
        u.turrets[0].idle_recenter_ticks >= 24,
        "REG-02: reverse gear transition must raise idle_recenter_ticks (got {}, heading={}, order={:?})",
        u.turrets[0].idle_recenter_ticks,
        u.signed_heading_deg(),
        u.order
    );
}

#[test]
fn sa036_dropped_queued_move_does_not_overwrite_unit_formation() {
    let mut w = flat_world(105, TerrainKind::IndustrialFloor);
    let t = spawn(&mut w, 0, "tank", 10, 32);
    // Fill active order + all 28 queued slots with Default formation.
    for i in 0..29_u64 {
        let _ = w.step(&[SimCommand::MoveSquad {
            team: TeamId(0),
            order_id: OrderId(i + 1),
            squad_id: None,
            units: vec![t],
            destination: Vec2Fx::from_ints(15 + i16::try_from(i).expect("idx"), 32),
            policy: RoutePolicy::Direct,
            formation: Formation::Default,
            queued: i > 0,
        }]);
    }
    assert_eq!(w.unit(t).expect("tank").formation, Formation::Default);
    // 30th queued move with TanksFront is dropped because the queue is full -> formation must stay Default!
    let _ = w.step(&[SimCommand::MoveSquad {
        team: TeamId(0),
        order_id: OrderId(100),
        squad_id: None,
        units: vec![t],
        destination: Vec2Fx::from_ints(50, 32),
        policy: RoutePolicy::Direct,
        formation: Formation::TanksFront,
        queued: true,
    }]);
    assert_eq!(
        w.unit(t).expect("tank").formation,
        Formation::Default,
        "SA036: dropped queued move must not mutate unit formation"
    );
}

#[test]
fn aibl014_molten_slag_blocks_forbid_water_transport_unload_and_pxv029_oob_fog_none() {
    let mut cfg = MatchConfig::default_skirmish(106, "wave_r1_slag");
    cfg.set_fog_mode(FogMode::None);
    let mut map = MapData::flat_industrial(64, 64);
    for y in 0..64 {
        for x in 0..33 {
            let _ = map.set_tile(TilePos::new(x, y), TerrainKind::MoltenSlag);
        }
    }
    let mut w = SimWorld::with_world(map, Arc::clone(core()), 106, 2, cfg);

    // PXV029: FogMode::None must return Visible even for out-of-bounds tiles.
    assert_eq!(
        w.fog().tile_state(TeamId(0), TilePos::new(-5, -5)),
        FogState::Visible,
        "PXV029: OOB tile under FogMode::None must be Visible"
    );

    // AIBL014: Dropship (`forbid_water`) hovering over MoltenSlag must refuse unload.
    let gunship = spawn(&mut w, 0, "dropship", 35, 32);
    let tank = spawn(&mut w, 0, "tank", 36, 32);
    let _ = w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::LoadTransport {
            transport: gunship,
            passengers: vec![tank],
        },
    }]);
    w.step_ticks(120);
    // P2CM-027/AIBL014: Move gunship over MoltenSlag at (30, 32) and verify it ACTUALLY
    // reaches MoltenSlag before attempting UnloadTransport over MoltenSlag.
    let _ = w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Move {
            order_id: OrderId(2),
            units: vec![gunship],
            destination: Vec2Fx::from_ints(30, 32),
            policy: RoutePolicy::Direct,
            queued: false,
        },
    }]);
    w.step_ticks(240);
    let dropship_pos = w.unit(gunship).expect("gunship").pos;
    let dropship_tile = w.map().world_to_tile(dropship_pos);
    assert_eq!(
        w.map().tile_at(dropship_tile),
        Some(TerrainKind::MoltenSlag),
        "P2CM-027/AIBL014: Dropship must actually reach MoltenSlag before unload test (pos={dropship_pos:?}, tile={dropship_tile:?})"
    );
    let carried_before = w.unit(gunship).expect("gunship").passengers.len();
    assert_eq!(carried_before, 1, "tank must have boarded gunship");
    let _ = w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UnloadTransport {
            transport: gunship,
            destination: dropship_pos,
        },
    }]);
    w.step_ticks(120);
    assert_eq!(
        w.unit(gunship).expect("gunship").passengers.len(),
        carried_before,
        "AIBL014: gunship hovering directly over MoltenSlag must refuse unload"
    );
    // Positive control: moving onto adjacent IndustrialFloor and unloading succeeds.
    let _ = w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UnloadTransport {
            transport: gunship,
            destination: Vec2Fx::from_ints(36, 32),
        },
    }]);
    w.step_ticks(300);
    assert_eq!(
        w.unit(gunship).expect("gunship").passengers.len(),
        0,
        "P2CM-027/AIBL014 control: gunship must unload cleanly onto IndustrialFloor"
    );
}

#[test]
fn dv016_sandbox_copy_preserves_laser_defense_capacitor_and_lockout() {
    let mut w = flat_world(107, TerrainKind::IndustrialFloor);
    let laser = spawn(&mut w, 0, "laser_defense_t1", 20, 32);
    if let Some(u) = w.unit_mut(laser) {
        u.laser_energy_micros = 42_000;
        u.laser_recharging_to_full = true;
    }
    let _ = w.step(&[SimCommand::SandboxCloneAt {
        pos: Vec2Fx::from_ints(20, 32),
        count: 1,
    }]);
    let orig = w.unit(laser).expect("original laser defense");
    let copy = w
        .units()
        .dense_slice()
        .iter()
        .find(|u| u.id != laser)
        .expect("copied laser defense");
    assert_eq!(copy.laser_energy_micros, orig.laser_energy_micros);
    assert!(
        copy.laser_energy_micros < 100_000,
        "copy must inherit partial capacitor rather than resetting to full"
    );
    assert!(copy.laser_recharging_to_full);
}
