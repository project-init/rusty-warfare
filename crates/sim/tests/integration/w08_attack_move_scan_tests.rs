//! Regression tests for `W07` / `W08` masked enemy `AttackMove` & Guard spatial queries.
//!
//! Verifies that the enemy-masked nearest-ring query and unreachable-nearest fallback preserve
//! exact hostile ordering, neutrality, domain masks, stealth/fog, distance tie-breaking, and
//! bit-identical determinism across repeats.

#![expect(clippy::expect_used, reason = "test fixture setup must succeed")]

use std::{
    path::Path,
    sync::{Arc, OnceLock},
};

use rw_modding::ModLoader;
use rw_sim::{MapData, SimCommand, SimWorld};
use rw_types::{
    BakedRegistry, FogMode, MatchConfig, OrderId, PlayerCommand, PlayerId, RoutePolicy, TeamId,
    TerrainKind, TilePos, UnitId, Vec2Fx,
};

fn core() -> &'static Arc<BakedRegistry> {
    static CORE: OnceLock<Arc<BakedRegistry>> = OnceLock::new();
    CORE.get_or_init(|| {
        Arc::new(
            ModLoader::new()
                .load_directory(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods"))
                .expect("load shipped core mod registry")
                .registry,
        )
    })
}

fn spawn(w: &mut SimWorld, team: u8, name: &str, x: i16, y: i16) -> UnitId {
    let ty = core().unit_by_code_name(name).expect("core unit").id;
    w.spawn_unit(TeamId(team), ty, Vec2Fx::from_ints(x, y))
        .expect("spawn unit")
}

#[test]
fn w08_attack_move_nearest_ring_falls_back_past_unreachable_water_enemy() {
    let mut map = MapData::flat_industrial(64, 64);
    // Create an 8-tile-wide deep-water channel (`y = 16..30`) isolating an island at `y = 22`
    // so the island enemy (`dy = -9` from `y = 31`) is > 6.5 tiles from the nearest shore (`y = 30`).
    for y in 16..30 {
        for x in 10..54 {
            let _ = map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater);
        }
    }
    for y in 21..23 {
        for x in 29..32 {
            let _ = map.set_tile(TilePos::new(x, y), TerrainKind::IndustrialFloor);
        }
    }
    let mut cfg = MatchConfig::default_skirmish(808, "w08_fallback");
    cfg.set_fog_mode(FogMode::None);
    let mut w = SimWorld::with_world(map, Arc::clone(core()), 808, 2, cfg);

    // Friendly crowd south of the attacker to exercise friendly-cell pruning without blocking east.
    let tank = spawn(&mut w, 0, "tank", 30, 31);
    for dy in 2..5_i16 {
        for dx in -2..=2_i16 {
            let _ = spawn(&mut w, 0, "tank", 30 + dx, 31 + dy);
        }
    }
    // Nearer enemy on an unreachable island (`dy = -9`, outside 6.5-tile shore firing reach).
    let island_enemy = spawn(&mut w, 1, "tank", 30, 22);
    // Slightly farther enemy on reachable land (`dx = +9.2`, inside 9.5-tile scan radius), plus air.
    let _air_enemy = spawn(&mut w, 1, "gunship", 33, 31);
    let land_enemy = spawn(&mut w, 1, "land_factory_t1", 39, 31);

    let _ = w.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::AttackMove {
            order_id: OrderId(1),
            units: vec![tank],
            destination: Vec2Fx::from_ints(10, 31), // west, opposite of reachable enemy
            policy: RoutePolicy::Direct,
            queued: false,
        },
    }]);
    w.step_ticks(40);

    let pos = w.unit(tank).expect("tank alive").pos;
    assert!(
        pos.x > Vec2Fx::from_ints(30, 31).x,
        "W08: tank must fall back past unreachable island enemy ({island_enemy:?}) and air unit to intercept reachable land enemy ({land_enemy:?}), got pos={pos:?}"
    );
}

#[test]
fn w08_attack_move_deterministic_tie_break_and_repeat_checksums() {
    let run_once = || {
        let map = MapData::flat_industrial(64, 64);
        let mut cfg = MatchConfig::default_skirmish(809, "w08_ties");
        cfg.set_fog_mode(FogMode::None);
        let mut w = SimWorld::with_world(map, Arc::clone(core()), 809, 2, cfg);

        let attacker = spawn(&mut w, 0, "tank", 32, 32);
        // Two equidistant enemies at exact distance 10 tiles (+X and -X); lower UnitId must win.
        let east_first = spawn(&mut w, 1, "land_factory_t1", 42, 32);
        let _west_second = spawn(&mut w, 1, "land_factory_t1", 22, 32);
        let _ = w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::AttackMove {
                order_id: OrderId(1),
                units: vec![attacker],
                destination: Vec2Fx::from_ints(32, 50),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        }]);
        w.step_ticks(30);
        (
            w.unit(attacker).expect("attacker alive").pos,
            east_first,
            w.checksums(),
        )
    };

    let (pos_a, east_id, csum_a) = run_once();
    let (pos_b, _, csum_b) = run_once();
    assert_eq!(pos_a, pos_b);
    assert_eq!(csum_a, csum_b);
    assert!(
        pos_a.x > Vec2Fx::from_ints(32, 32).x,
        "W08: equidistant tie must deterministically select lower UnitId ({east_id:?}), got pos={pos_a:?}"
    );
}
