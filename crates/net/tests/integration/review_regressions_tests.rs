//! Release review regression tests for `rw-net`:
//!
//! 1. **Defect #6**: File replay verification (`verify_replay_file_with_assets_dir`) uses
//!    `event.caster_team` in `on_ability` so abilities whose caster dies on the exact same tick
//!    verify identically to live play.
//! 2. **Defects #2 & #8**: `ReplayFile` registry transitions and per-team income multiplier
//!    transitions survive `.rwr`/`.rws` binary roundtrips and verify bit-identically.

#![forbid(unsafe_code)]
#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::path::{Path, PathBuf};
use std::sync::Arc;

use rw_modding::ModLoader;
use rw_net::{MatchSave, ReplayCommand, ReplayRecorder, verify_replay_with_assets};
use rw_sim::{MapData, SimWorld};
use rw_types::{MatchConfig, TeamId, Tick, Vec2Fx};

fn core_mods_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .join("mods")
}

#[test]
fn review_p1_p2_replay_and_save_roundtrip_registry_and_income_transitions() {
    let pack = ModLoader::new()
        .load_directory(&core_mods_dir())
        .expect("load core mods");
    let init_reg = Arc::new(pack.registry);
    let mut cfg = MatchConfig::default_skirmish(4242, "transition_arena");
    cfg.team_income_multiplier_pct.insert(1, 40);
    let map = MapData::flat_industrial(64, 64)
        .with_name(cfg.map_id.clone())
        .with_biome(cfg.biome);

    let mut world =
        SimWorld::with_world(map.clone(), Arc::clone(&init_reg), cfg.seed, 2, cfg.clone());
    let mut rec = ReplayRecorder::with_defaults(cfg, map.content_hash(), init_reg.content_hash);
    rec.record_checkpoint(world.checksums());

    let cc_id = init_reg
        .units
        .iter()
        .find(|u| u.code_name.ends_with("command_center"))
        .expect("command_center")
        .id;
    let spawn_cmds = vec![
        ReplayCommand::SandboxSpawnUnit {
            team: TeamId(0),
            unit_type: cc_id,
            pos: Vec2Fx::from_ints(12, 12),
            count: 1,
        },
        ReplayCommand::SandboxSpawnUnit {
            team: TeamId(1),
            unit_type: cc_id,
            pos: Vec2Fx::from_ints(48, 48),
            count: 1,
        },
    ];
    let sim_spawn: Vec<_> = spawn_cmds
        .iter()
        .map(ReplayCommand::to_sim_command)
        .collect();
    world.step(&sim_spawn);
    rec.record_tick(Tick(0), &spawn_cmds, Some(world.checksums()));

    for t in 1..60_u64 {
        world.step(&[]);
        let cp = (t + 1).is_multiple_of(60).then(|| world.checksums());
        rec.record_tick(Tick(t), &[], cp);
    }

    // Apply BOTH a registry mutation AND an income multiplier transition right on checkpoint Tick(60)!
    let mut next_reg = (*init_reg).clone();
    if let Some(cc) = next_reg.units.iter_mut().find(|u| u.id == cc_id) {
        cc.max_hp += 250;
    }
    let next_reg = Arc::new(
        rw_types::BakedRegistry::bake(
            next_reg.mods,
            next_reg.units,
            next_reg.weapons,
            next_reg.abilities,
        )
        .expect("bake updated hot-reload registry"),
    );
    let t60 = world.tick();
    assert_eq!(t60, Tick(60));
    world.swap_registry(Arc::clone(&next_reg));
    rec.record_registry_transition(t60, &init_reg, &next_reg);
    world.set_team_income_multiplier(TeamId(1), 370);
    rec.record_income_multiplier_transition(t60, TeamId(1), 370);

    // Save RIGHT AT the transition boundary tick 60 -> must restore & verify cleanly!
    let save_t60 = MatchSave::capture("at_t60", &rec, &world);
    let save_t60_bytes = save_t60.to_bytes().expect("encode t60 save");
    let decoded_t60 = MatchSave::from_bytes(&save_t60_bytes).expect("decode t60 save");
    let restored_t60 = decoded_t60
        .restore_world(Some(map.clone()), Some(Arc::clone(&next_reg)))
        .expect("restore at t60");
    assert_eq!(restored_t60.tick(), Tick(60));
    assert_eq!(restored_t60.checksums(), world.checksums());
    assert_eq!(
        restored_t60.config().team_income_multiplier_pct.get(&1),
        Some(&370)
    );

    // Continue stepping to tick 90 -> both MatchSave AND verify_replay MUST pass!
    for t in 60..90_u64 {
        world.step(&[]);
        rec.record_tick(Tick(t), &[], None);
    }
    let save_t90 = MatchSave::capture("at_t90", &rec, &world);
    let restored_t90 = MatchSave::from_bytes(&save_t90.to_bytes().expect("encode t90"))
        .expect("decode t90")
        .restore_world(Some(map.clone()), Some(Arc::clone(&next_reg)))
        .expect("restore at t90");
    assert_eq!(restored_t90.checksums(), world.checksums());

    let replay_t90 = rec.finish(world.checksums());
    let verified = verify_replay_with_assets(&replay_t90, Some(map), Some(next_reg))
        .expect("verify replay with transitions");
    assert!(
        verified.passed,
        "replay verification with registry + income transitions must pass: {:?}",
        verified.desync
    );
}

#[test]
fn review_defect6_dead_caster_on_ability_uses_event_caster_team() {
    use std::collections::BTreeMap;

    use rw_modding::{LuauRuntime, LuauRuntimeConfig};
    use rw_net::mod_bridge::LuauModBridgeCore;
    use rw_sim::events::AbilityUsedEvent;
    use rw_sim::{ModEventSink, ModMutation};
    use rw_types::{AbilityId, UnitId};

    struct CaptureSink<'a> {
        inner: &'a mut LuauModBridgeCore,
        captured: Vec<ModMutation>,
    }
    impl ModEventSink for CaptureSink<'_> {
        fn on_tick(
            &mut self,
            view: &rw_sim::SimWorldView<'_>,
            tick: Tick,
            _mutations: &mut Vec<ModMutation>,
        ) {
            if tick == Tick(0) {
                let ev = AbilityUsedEvent {
                    caster: UnitId::new(999, 1),
                    caster_team: TeamId(1),
                    ability: AbilityId(1),
                    target_point: None,
                    target_unit: None,
                    parameters: rw_types::AbilityParameters::default(),
                };
                self.inner.on_ability(view, &ev, &mut self.captured);
            }
        }
    }

    let mut rt = LuauRuntime::new(LuauRuntimeConfig {
        seed: 6006,
        ..LuauRuntimeConfig::default()
    })
    .expect("luau runtime");
    rt.load_mod_script(
        "defect6_mod",
        r"
        rw.on_ability(function(ctx, ev)
            ctx:give_credits(ev.team, 777)
        end)
        ",
    )
    .expect("load on_ability script");

    let mut bridge = LuauModBridgeCore::new(
        rt,
        BTreeMap::new(),
        BTreeMap::new(),
        BTreeMap::new(),
        "defect6_test",
    );

    // Dispatch `on_ability` with a non-existent (already dead) caster `UnitId(999, 1)` on `TeamId(1)`.
    // `LuauModBridgeCore::on_ability` must forward `event.caster_team` (`TeamId(1)`), NOT fallback
    // `TeamId(0)` from `view.unit_team(dead_caster) == None`!
    let cfg = MatchConfig::default_skirmish(6006, "defect6_arena");
    let mut world = SimWorld::new(cfg).expect("sim world");
    let mut capture = CaptureSink {
        inner: &mut bridge,
        captured: Vec::new(),
    };
    world.step_with_hooks(&[], Some(&mut capture));
    assert!(
        capture.captured.iter().any(|m| matches!(
            m,
            ModMutation::GiveCredits {
                team: TeamId(1),
                delta: 777
            }
        )),
        "dead-caster on_ability must attribute credits to event.caster_team (TeamId(1)), got {:?}",
        capture.captured
    );
}
