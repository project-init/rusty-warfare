//! Regression tests for `rw-net` replay, save, and embedded hot-reload verification.

#![forbid(unsafe_code)]
#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::path::{Path, PathBuf};
use std::sync::Arc;

use rw_modding::ModLoader;
use rw_net::NetError;
use rw_net::replay::{
    MatchSave, REPLAY_FORMAT_VERSION, REPLAY_MAGIC, ReplayCommand, ReplayFile, ReplayRecorder,
    SAVE_FORMAT_VERSION, verify_replay_with_assets,
};
use rw_sim::{CombatStateSnapshot, MapData, SimCommand, SimWorld};
use rw_types::{
    BakedRegistry, MatchConfig, PlayerCommand, PlayerId, StampedCommand, TeamId, Tick, Vec2Fx,
};

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

/// `MatchSave` embeds per-command `pending_respect_fog` policy directly as a typed
/// field in `.rws` v1 bytes, preserving mixed policies across serialization and rejecting
/// misaligned policy metadata.
#[test]
fn match_save_pending_respect_fog_tag_round_trip_and_validation() {
    let cfg = MatchConfig::default_skirmish(13_001, "pfg_roundtrip");
    let world = SimWorld::new(cfg.clone()).expect("create world");
    let recorder = ReplayRecorder::with_defaults(
        cfg,
        world.map().content_hash(),
        world.registry().content_hash,
    );
    let pending_cmds = vec![
        (
            Tick(5),
            vec![
                ReplayCommand::SandboxGrantCredits {
                    team: TeamId(0),
                    delta: 100,
                },
                ReplayCommand::SandboxGrantCredits {
                    team: TeamId(1),
                    delta: 200,
                },
            ],
        ),
        (
            Tick(8),
            vec![ReplayCommand::SandboxGrantCredits {
                team: TeamId(0),
                delta: 300,
            }],
        ),
    ];
    let fog_flags = vec![(Tick(5), vec![true, false]), (Tick(8), vec![true])];

    let save = MatchSave::capture("pfg_test", &recorder, &world)
        .with_pending_commands_and_fog(pending_cmds.clone(), fog_flags.clone());
    let bytes = save.to_bytes().expect("serialize save with fog policy");
    let decoded = MatchSave::from_bytes(&bytes).expect("decode save with fog policy");
    assert_eq!(decoded.pending_respect_fog, fog_flags);
    assert_eq!(decoded.pending_commands, pending_cmds);

    // `with_pending_commands` auto-populates aligned `false` flags.
    let desktop_default = MatchSave::capture("desktop_pfg", &recorder, &world)
        .with_pending_commands(pending_cmds.clone());
    let desktop_decoded =
        MatchSave::from_bytes(&desktop_default.to_bytes().expect("encode")).expect("decode");
    assert_eq!(
        desktop_decoded.pending_respect_fog,
        vec![(Tick(5), vec![false, false]), (Tick(8), vec![false])]
    );

    // Misaligned policy length must be rejected by structural validation.
    let bad = MatchSave::capture("bad_pfg", &recorder, &world)
        .with_pending_commands(pending_cmds)
        .with_pending_respect_fog(vec![(Tick(5), vec![true])]);
    assert!(
        matches!(bad.to_bytes(), Err(NetError::InvalidFrame(_))),
        "misaligned pending_respect_fog must be rejected"
    );
}

/// Out-of-tick tree edit and tick-0 queued surrender survive `CombatStateSnapshot`
/// postcard round-trip + import into fresh and dirty worlds, and `MatchSave::capture` ->
/// `MatchSave::restore_world` reproduces identical tick-1 checksums.
#[test]
fn save_and_restore_after_combat_snapshot_import_preserves_tree_and_queued_logs() {
    let cfg = MatchConfig::default_skirmish(6_006, "snapshot_save_roundtrip");
    let map = MapData::flat_industrial(64, 64)
        .with_name(cfg.map_id.clone())
        .with_biome(cfg.biome);
    let registry = Arc::new(rw_sim::default_cyberpunk_registry());

    // Case 1: Out-of-tick tree edit before tick 0 -> step 1 tick -> CombatStateSnapshot postcard
    // round-trip -> import into fresh & dirty worlds -> MatchSave::capture -> restore_world.
    {
        let mut orig =
            SimWorld::with_world(map.clone(), Arc::clone(&registry), cfg.seed, 2, cfg.clone());
        let mut rec =
            ReplayRecorder::with_defaults(cfg.clone(), map.content_hash(), registry.content_hash);
        orig.spawn_destructible_tree(Vec2Fx::from_ints(20, 20), 1, Some(0));
        let _ = orig.step(&[]);
        rec.record_tick(Tick::ZERO, &[], Some(orig.checksums()));

        let snap_bytes = postcard::to_stdvec(&orig.export_combat_state()).expect("encode snapshot");
        let snap: CombatStateSnapshot = postcard::from_bytes(&snap_bytes).expect("decode snapshot");

        for dirty in [false, true] {
            let mut imported =
                SimWorld::with_world(map.clone(), Arc::clone(&registry), cfg.seed, 2, cfg.clone());
            if dirty {
                imported.spawn_destructible_tree(Vec2Fx::from_ints(40, 40), 2, Some(1));
            }
            imported.import_combat_state(snap.clone());
            assert_eq!(imported.checksums(), orig.checksums());
            assert_eq!(imported.tree_edits().len(), 1);

            let save = MatchSave::capture("imported_tree", &rec, &imported);
            let roundtrip =
                MatchSave::from_bytes(&save.to_bytes().expect("encode save")).expect("decode save");
            let restored = roundtrip
                .restore_world(Some(map.clone()), Some(Arc::clone(&registry)))
                .expect("restore save captured after snapshot import (tree edit)");
            assert_eq!(restored.checksums(), orig.checksums());
        }
    }

    // Case 2: Tick-0 queued surrender -> step 1 tick -> CombatStateSnapshot postcard round-trip
    // -> import into fresh & dirty worlds -> MatchSave::capture -> restore_world.
    {
        let mut orig =
            SimWorld::with_world(map.clone(), Arc::clone(&registry), cfg.seed, 2, cfg.clone());
        let mut rec =
            ReplayRecorder::with_defaults(cfg.clone(), map.content_hash(), registry.content_hash);
        orig.queue_command(StampedCommand {
            tick: Tick::ZERO,
            player: PlayerId(1),
            sequence: 1,
            command: PlayerCommand::Surrender,
        })
        .expect("queue tick-0 surrender");
        let _ = orig.step(&[]);
        rec.record_tick(Tick::ZERO, &[], Some(orig.checksums()));

        let snap_bytes = postcard::to_stdvec(&orig.export_combat_state()).expect("encode snapshot");
        let snap: CombatStateSnapshot = postcard::from_bytes(&snap_bytes).expect("decode snapshot");

        for dirty in [false, true] {
            let mut imported =
                SimWorld::with_world(map.clone(), Arc::clone(&registry), cfg.seed, 2, cfg.clone());
            if dirty {
                imported
                    .queue_command(StampedCommand {
                        tick: Tick(5),
                        player: PlayerId(0),
                        sequence: 9,
                        command: PlayerCommand::Surrender,
                    })
                    .expect("seed dirty queued log");
            }
            imported.import_combat_state(snap.clone());
            assert_eq!(imported.checksums(), orig.checksums());
            assert_eq!(imported.queued_command_log().len(), 1);

            let save = MatchSave::capture("imported_surrender", &rec, &imported);
            let roundtrip =
                MatchSave::from_bytes(&save.to_bytes().expect("encode save")).expect("decode save");
            let restored = roundtrip
                .restore_world(Some(map.clone()), Some(Arc::clone(&registry)))
                .expect("restore save captured after snapshot import (queued surrender)");
            assert_eq!(restored.checksums(), orig.checksums());
        }
    }
}

/// A valid 121-unit mixed `Some`/`None` v1 embedded registry hot-reload `.rwr` and
/// `.rws` must decode cleanly on the default debug thread stack (no stack overflow), verify all
/// 32 checkpoints, support strict continuation, and reject tampered embedded registry digests.
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "constructs and verifies a real 121-unit alternating Some/None v1 hot-reload .rwr/.rws under default debug stack"
)]
fn mixed_121_unit_v1_embedded_hot_reload_decodes_on_default_debug_stack() {
    let root = workspace_root();
    let mods_dir = root.join("mods");
    let mut reg0 = ModLoader::new()
        .load_directory(&mods_dir)
        .expect("load shipped core mod pack")
        .registry;
    assert!(
        reg0.units.len() >= 121,
        "shipped core pack must provide >= 121 units, got {}",
        reg0.units.len()
    );

    let bake = |r: &BakedRegistry| {
        BakedRegistry::bake(
            r.mods.clone(),
            r.units.clone(),
            r.weapons.clone(),
            r.abilities.clone(),
        )
        .expect("bake modified registry")
    };

    for u in reg0.units.iter_mut().step_by(2) {
        u.traits.turn_rate_deg_per_tick = None;
    }
    reg0 = bake(&reg0);
    let none_count = reg0
        .units
        .iter()
        .filter(|u| u.traits.turn_rate_deg_per_tick.is_none())
        .count();
    let some_count = reg0.units.len() - none_count;
    assert!(
        none_count >= 60 && some_count >= 50,
        "expected mixed None/Some turn rates across 121 units, got none={none_count} some={some_count}"
    );

    let mut reg1 = reg0.clone();
    reg1.units[0].max_hp += 7;
    reg1 = bake(&reg1);

    let mut cfg = MatchConfig::default_skirmish(333, "mix_121_hot_reload");
    let map = MapData::flat_industrial(64, 64)
        .with_name(cfg.map_id.clone())
        .with_biome(cfg.biome);
    cfg.biome = map.biome;

    let mut world = SimWorld::with_world(map.clone(), Arc::new(reg0.clone()), 333, 2, cfg.clone());
    let mut rec = ReplayRecorder::new(
        cfg,
        map.content_hash(),
        reg0.content_hash,
        reg0.mods
            .iter()
            .map(|m| (m.mod_id.clone(), m.content_hash))
            .collect(),
        60,
    );
    let tank_id = reg0.unit_by_code_name("tank").expect("tank proto").id;
    let spawn_cmd = ReplayCommand::SandboxSpawnUnit {
        team: TeamId(0),
        unit_type: tank_id,
        pos: Vec2Fx::from_ints(12, 15),
        count: 1,
    };
    rec.record_checkpoint(world.checksums());
    for t in 0_u64..31 {
        if t == 1 {
            assert!(
                rec.try_record_registry_transition(Tick(1), &reg0, &reg1)
                    .expect("record registry transition")
            );
            world.swap_registry(Arc::new(reg1.clone()));
        }
        let cmds = if t == 0 {
            vec![spawn_cmd.clone()]
        } else {
            Vec::new()
        };
        let sim_cmds: Vec<SimCommand> = cmds.iter().map(ReplayCommand::to_sim_command).collect();
        let _ = world.step(&sim_cmds);
        rec.record_tick(Tick(t), &cmds, Some(world.checksums()));
    }
    let final_cs = world.checksums();

    let replay = rec.snapshot_world(&world);
    let save = MatchSave::capture("mix_121", &rec, &world);
    let replay_bytes = replay.to_bytes().expect("encode 121-unit v1 .rwr");
    let save_bytes = save.to_bytes().expect("encode 121-unit v1 .rws");

    // 1. Decode both .rwr and .rws on the default thread stack without stack overflow.
    let decoded_replay = ReplayFile::from_bytes(&replay_bytes).expect("decode mixed 121-unit .rwr");
    let decoded_save = MatchSave::from_bytes(&save_bytes).expect("decode mixed 121-unit .rws");
    assert_eq!(decoded_replay.header.version, REPLAY_FORMAT_VERSION);
    assert_eq!(decoded_save.version, SAVE_FORMAT_VERSION);
    let init_units = &decoded_replay
        .initial_registry
        .as_ref()
        .expect("initial_registry")
        .units;
    assert_eq!(init_units.len(), reg0.units.len());
    for (actual, expected) in init_units.iter().zip(reg0.units.iter()) {
        assert_eq!(
            actual.traits.turn_rate_deg_per_tick,
            expected.traits.turn_rate_deg_per_tick
        );
    }
    assert_eq!(decoded_replay.registry_transitions.len(), 1);
    assert_eq!(
        decoded_replay.registry_transitions[0].1.units[0].max_hp,
        reg1.units[0].max_hp
    );

    // 2. Strict replay verification passes all 32 checkpoints.
    let report =
        verify_replay_with_assets(&decoded_replay, Some(map.clone()), None).expect("verify .rwr");
    assert!(report.passed, "expected verify pass: {report:?}");
    assert_eq!(report.checkpoints_verified, 32);
    assert_eq!(report.final_checksum, final_cs);

    // 3. Strict save restore and continuation to tick 32 verify all 33 checkpoints.
    let mut strict_world = decoded_save
        .restore_world(Some(map.clone()), None)
        .expect("strict restore mixed 121-unit .rws");
    assert_eq!(strict_world.tick(), Tick(31));
    assert_eq!(strict_world.checksums(), final_cs);

    let mut cont_rec = decoded_save
        .resume_recorder(&strict_world)
        .expect("resume_recorder");
    let _ = strict_world.step(&[]);
    cont_rec.record_tick(Tick(31), &[], Some(strict_world.checksums()));
    let cont_save = MatchSave::capture("mix_cont", &cont_rec, &strict_world);
    let cont_decoded =
        MatchSave::from_bytes(&cont_save.to_bytes().expect("encode cont")).expect("decode cont");
    let cont_ver = verify_replay_with_assets(&cont_decoded.replay, Some(map.clone()), None)
        .expect("verify continued replay");
    assert!(cont_ver.passed);
    assert_eq!(cont_ver.checkpoints_verified, 33);
    let cont_restored = cont_decoded
        .restore_world(Some(map), None)
        .expect("restore continued save");
    assert_eq!(cont_restored.checksums(), strict_world.checksums());

    // 4. Tampered embedded 121-unit registry digest with recomputed outer BLAKE3 footer must be rejected.
    let mut tampered_replay = decoded_replay;
    tampered_replay.registry_transitions[0].1.content_hash[0] ^= 0xFF;
    let body = postcard::to_stdvec(&tampered_replay).expect("encode tampered body");
    let mut raw = REPLAY_MAGIC.to_vec();
    raw.extend_from_slice(&body);
    let digest = blake3::hash(&raw);
    raw.extend_from_slice(digest.as_bytes());
    assert!(
        ReplayFile::from_bytes(&raw).is_err(),
        "corrupted embedded 121-unit registry hash must be rejected"
    );
}

#[test]
fn identical_swap_registry_preserves_tick1_checksum_and_strict_save_restore() {
    let reg = Arc::new(
        ModLoader::new()
            .load_directory(&workspace_root().join("mods"))
            .expect("load core mods")
            .registry,
    );
    let map = MapData::flat_industrial(64, 64);
    let mut cfg = MatchConfig::default_skirmish(280, &map.name);
    cfg.set_fog_mode(rw_types::FogMode::None);
    cfg.biome = map.biome;
    let mod_hashes: Vec<(String, [u8; 32])> = reg
        .mods
        .iter()
        .map(|m| (m.mod_id.clone(), m.content_hash))
        .collect();

    for slug in ["artillery_mech", "robot_crab", "basic_mech"] {
        let mut rec = ReplayRecorder::new(
            cfg.clone(),
            map.content_hash(),
            reg.content_hash,
            mod_hashes.clone(),
            60,
        );
        let make = || SimWorld::with_world(map.clone(), Arc::clone(&reg), 280, 2, cfg.clone());
        let mut world = make();
        let mut predictor = make();
        let mut cmds = Vec::new();
        let [ship, mech] = ["dropship", slug].map(|name| {
            let unit_type = reg.unit_by_code_name(name).expect(name).id;
            let pos = Vec2Fx::from_ints(20, 20);
            cmds.push(ReplayCommand::SandboxSpawnUnit {
                team: TeamId(0),
                unit_type,
                pos,
                count: 1,
            });
            predictor.spawn_unit(TeamId(0), unit_type, pos).expect(name)
        });
        cmds.push(ReplayCommand::from_sim_command(
            Tick::ZERO,
            PlayerId(0),
            0,
            &SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::LoadTransport {
                    transport: ship,
                    passengers: vec![mech],
                },
            },
        ));
        rec.record_checkpoint(world.checksums());
        let sim_cmds: Vec<SimCommand> = cmds.iter().map(ReplayCommand::to_sim_command).collect();
        let _ = world.step(&sim_cmds);
        rec.record_tick(Tick::ZERO, &cmds, Some(world.checksums()));
        assert_eq!(world.tick(), Tick(1));

        // Identical registry swap right at tick 1 must not perturb checksums or break strict save restore.
        let before_cs = world.checksums();
        assert!(
            !rec.try_record_registry_transition(world.tick(), &reg, &reg)
                .expect("try_record_registry_transition"),
            "({slug}): identical registry should emit no transition"
        );
        world.swap_registry(Arc::clone(&reg));
        assert_eq!(
            world.checksums(),
            before_cs,
            "({slug}): identical swap_registry must preserve tick-1 checksum"
        );
        let save = MatchSave::capture("after_identical_swap", &rec, &world);
        let decoded = MatchSave::from_bytes(&save.to_bytes().expect("encode")).expect("decode");
        let report =
            verify_replay_with_assets(&decoded.replay, Some(map.clone()), Some(Arc::clone(&reg)))
                .expect("verify replay");
        assert!(report.passed, "({slug}): replay verify failed");
        let restored = decoded
            .restore_world(Some(map.clone()), Some(Arc::clone(&reg)))
            .expect("strict save restore immediately after identical swap_registry must pass");
        assert_eq!(restored.tick(), Tick(1));
        assert_eq!(restored.checksums(), before_cs);
    }
}
