//! Focused regression tests for P01, P08, P09, P16, P17, N12, N13, and R16.
#![allow(
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::items_after_statements
)]

use std::sync::Arc;

use rw_sim::{
    MapData, ModEventSink, ModMutation, SimCommand, SimWorld, SimWorldView, UnitSpawnedEvent,
    tmx::load_all_maps_isolated,
};
use rw_types::{
    Fixed, MatchConfig, OrderId, PlayerCommand, PlayerControl, PlayerId, PlayerSlot, RoutePolicy,
    TeamId, Tick, UnitId, UnitTypeId, Vec2Fx,
};

fn load_core_registry() -> Arc<rw_types::BakedRegistry> {
    Arc::clone(crate::common::core_registry())
}

#[test]
fn p01_n12_n13_r16_surrender_revokes_authority_payouts_and_airborne_pods() {
    let reg = load_core_registry();
    let tank_ty = reg.unit_by_code_name("core:tank").expect("tank").id;
    let nautilus_ty = reg.unit_by_code_name("core:nautilus").expect("nautilus").id;
    let launch_ab = reg
        .ability_by_code_name("core:launch_scout_bot")
        .expect("launch_scout_bot")
        .id;

    let mut cfg = MatchConfig::default_skirmish(11, "surrender_test");
    cfg.win_condition = rw_types::WinCondition::Annihilation;
    cfg.shared_control = true;
    cfg.starting_credits = 2000;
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
        PlayerSlot {
            id: PlayerId(3),
            team: TeamId(2),
            name: String::from("Obs"),
            control: PlayerControl::Observer,
            color_index: 3,
        },
    ];
    let mut world = SimWorld::with_world(
        MapData::flat_industrial(64, 64),
        Arc::clone(&reg),
        11,
        3,
        cfg,
    );

    let p0_naut = world
        .spawn_unit_for_player(PlayerId(0), nautilus_ty, Vec2Fx::from_ints(12, 12))
        .expect("p0 nautilus");
    let p1_tank = world
        .spawn_unit_for_player(PlayerId(1), tank_ty, Vec2Fx::from_ints(16, 12))
        .expect("p1 ally tank");
    let _p2_tank = world
        .spawn_unit_for_player(PlayerId(2), tank_ty, Vec2Fx::from_ints(48, 48))
        .expect("p2 enemy tank");

    // Launch an airborne scout pod for P0, then have P0 surrender while ally P1 stays alive.
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::UseAbility {
            units: vec![p0_naut],
            ability: launch_ab,
            target_point: Some(Vec2Fx::from_ints(22, 12)),
            target_unit: None,
        },
    }]);
    let _ = world.step_ticks(30);
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Surrender,
    }]);

    assert!(world.has_surrendered(PlayerId(0)));
    assert!(!world.has_surrendered(PlayerId(1)));
    assert!(!world.is_match_over(), "ally P1 keeps alliance alive");

    // N12: P0 cannot issue commands to ally P1 even under shared_control.
    let ally_pos_before = world.unit(p1_tank).expect("ally alive").pos;
    let _ = world.step(&[SimCommand::Player {
        player: PlayerId(0),
        command: PlayerCommand::Move {
            order_id: OrderId(99),
            units: vec![p1_tank],
            destination: Vec2Fx::from_ints(30, 30),
            policy: RoutePolicy::Direct,
            queued: false,
        },
    }]);
    let _ = world.step_ticks(20);
    assert_eq!(
        world.unit(p1_tank).expect("ally alive").pos,
        ally_pos_before,
        "surrendered P0 must not redirect ally P1"
    );

    // N13: P0's airborne pod must NOT spawn a robot_crab after P0 surrendered.
    let _ = world.step_ticks(300);
    let p0_units = world
        .units()
        .dense_slice()
        .iter()
        .filter(|u| u.owner == PlayerId(0))
        .count();
    assert_eq!(
        p0_units, 0,
        "surrendered player's airborne pod must not spawn units"
    );

    // P01: GivePlayerCredits pays only active non-observer, non-surrendered seats.
    struct PayoutProbe {
        observed_active: Vec<PlayerId>,
        paid: bool,
    }
    impl ModEventSink for PayoutProbe {
        fn on_tick(
            &mut self,
            view: &SimWorldView<'_>,
            _tick: Tick,
            mutations: &mut Vec<ModMutation>,
        ) {
            if !self.paid {
                self.observed_active = view.active_players();
                self.paid = true;
                for pid in [PlayerId(0), PlayerId(1), PlayerId(2), PlayerId(3)] {
                    mutations.push(ModMutation::GivePlayerCredits {
                        player: pid,
                        delta: 500,
                    });
                }
            }
        }
    }
    let p0_cr_before = world.player_credits(PlayerId(0));
    let p1_cr_before = world.player_credits(PlayerId(1));
    let p2_cr_before = world.player_credits(PlayerId(2));
    let mut probe = PayoutProbe {
        observed_active: Vec::new(),
        paid: false,
    };
    let _ = world.step_with_hooks(&[], Some(&mut probe));
    assert_eq!(probe.observed_active, vec![PlayerId(1), PlayerId(2)]);
    assert_eq!(world.player_credits(PlayerId(0)), p0_cr_before);
    assert_eq!(world.player_credits(PlayerId(1)), p1_cr_before + 500);
    assert_eq!(world.player_credits(PlayerId(2)), p2_cr_before + 500);
}

#[test]
fn p08_p09_spawn_cascade_preserves_all_events_and_refreshes_spatial_index() {
    let reg = load_core_registry();
    let tank_ty = reg.unit_by_code_name("core:tank").expect("tank").id;
    let mut world = SimWorld::with_world(
        MapData::flat_industrial(64, 64),
        Arc::clone(&reg),
        7,
        2,
        MatchConfig::default_skirmish(7, "cascade_test"),
    );

    struct CascadeHook {
        tank_ty: UnitTypeId,
        target_depth: usize,
        seen: Vec<UnitId>,
        spatial_mismatches: usize,
    }
    impl ModEventSink for CascadeHook {
        fn on_spawn(
            &mut self,
            view: &SimWorldView<'_>,
            event: &UnitSpawnedEvent,
            mutations: &mut Vec<ModMutation>,
        ) {
            // P09: every newly spawned unit visible via direct lookup must also appear in spatial query.
            let found_in_spatial = view
                .units_in_radius(event.pos, Fixed::from_int(2))
                .contains(&event.unit);
            if !found_in_spatial {
                self.spatial_mismatches += 1;
            }
            self.seen.push(event.unit);
            if self.seen.len() < self.target_depth {
                let step = i16::try_from(self.seen.len()).unwrap_or(1);
                mutations.push(ModMutation::SpawnUnit {
                    team: TeamId(0),
                    unit_type: self.tank_ty,
                    pos: Vec2Fx::from_ints(10 + step * 2, 10),
                });
            }
        }
    }

    let mut hook = CascadeHook {
        tank_ty,
        target_depth: 20,
        seen: Vec::new(),
        spatial_mismatches: 0,
    };
    let _ = world.spawn_unit(TeamId(0), tank_ty, Vec2Fx::from_ints(10, 10));
    // Step 3 ticks so even cascades deeper than the single-tick 16-pass cap carry over cleanly.
    for _ in 0..3 {
        let _ = world.step_with_hooks(&[], Some(&mut hook));
    }
    assert_eq!(
        hook.seen.len(),
        20,
        "20-step legal spawn cascade must never drop events (P08)"
    );
    assert_eq!(
        hook.spatial_mismatches, 0,
        "spatial index must agree with direct unit lookups between hook passes (P09)"
    );
}

#[test]
fn p16_p17_isolated_map_discovery_handles_uppercase_tmx_and_bad_files() {
    let dir = std::env::temp_dir().join(format!("rw_p16_p17_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp map dir");

    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(std::path::Path::parent)
        .expect("workspace root");
    let src_tmx = root.join("maps").join("dual_ridge.tmx");
    std::fs::copy(&src_tmx, dir.join("valid_lower.tmx")).expect("copy lower");
    std::fs::copy(&src_tmx, dir.join("VALID_UPPER.TMX")).expect("copy upper");
    std::fs::copy(&src_tmx, dir.join("Mixed_Case.TmX")).expect("copy mixed");
    std::fs::write(dir.join("broken_map.tmx"), "<not valid tmx").expect("write broken");

    let (maps, errors) = load_all_maps_isolated(&dir).expect("isolated scan must succeed");
    assert_eq!(maps.len(), 3, "all three valid maps (any case) must load");
    assert_eq!(errors.len(), 1, "one malformed map error must be surfaced");

    let _ = std::fs::remove_dir_all(&dir);
}
