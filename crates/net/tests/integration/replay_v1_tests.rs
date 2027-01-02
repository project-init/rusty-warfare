//! Current v1 `.rwr`/`.rws` replay and save integration tests (relocated current tests +
//! Wave 1 single-version v1 format, bounds, envelope, rules, hot-reload, and continuation tests).

use rw_net::{MatchSave, NetError, ReplayFile};
use rw_types::Tick;

#[test]
fn authored_and_explicit_trees_round_trip_in_replay_and_save() {
    use rw_net::{ReplayPlayer, ReplayRecorder, verify_replay_with_assets};
    use rw_sim::{MapData, SimWorld, default_cyberpunk_registry, map::MapTreePlacement};
    use rw_types::{MatchConfig, Vec2Fx};
    use std::sync::Arc;

    let mut map = MapData::flat_industrial(32, 32);
    let pos = Vec2Fx::from_ints(5, 10);
    map.trees.push(MapTreePlacement {
        pos,
        tree_type: 1,
        sub_type: Some(4),
    });
    let cfg = MatchConfig::default_skirmish(457, "trees");
    let reg = Arc::new(default_cyberpunk_registry());
    let mut recorder =
        ReplayRecorder::with_defaults(cfg.clone(), map.content_hash(), reg.content_hash);
    let mut world = SimWorld::with_world(map.clone(), reg, 457, 2, cfg);
    recorder.record_checkpoint(world.checksums());
    world.spawn_destructible_tree(pos, 2, None);
    let direction = Vec2Fx::from_ints(-1, 0);
    world.step_ticks(3);
    world.damage_destructible_tree(0, 24, direction);
    recorder.record_checkpoint(world.checksums());
    world.step_ticks(2);
    recorder.record_checkpoint(world.checksums());
    assert!(world.damage_destructible_tree(1, 102, direction));
    let save = MatchSave::capture("forest", &recorder, &world);
    let decoded = MatchSave::from_bytes(&save.to_bytes().unwrap()).unwrap();
    let restored = decoded.restore_world(Some(map.clone()), None).unwrap();
    assert_eq!(restored.trees(), world.trees());
    assert_eq!(restored.tree_indices_in_tile(5, 10), [0, 1]);
    assert_eq!(restored.trees()[0].hp, 76);
    assert_eq!(restored.trees()[1].fall_angle_deg, 180);
    recorder.record_tree_edits(&world);
    assert_eq!(recorder.snapshot_replay(world.checksums()), decoded.replay);
    let replay = recorder.finish(world.checksums());
    let mut bytes = replay.to_bytes().unwrap();
    let replay = ReplayFile::from_bytes(&bytes).unwrap();
    assert_eq!(replay, decoded.replay);
    assert!(
        verify_replay_with_assets(&replay, Some(map.clone()), None)
            .unwrap()
            .passed
    );
    let mut player = ReplayPlayer::with_world_assets(replay, Some(map), None).unwrap();
    player.seek(Tick(5)).unwrap();
    assert_eq!(player.world().trees(), world.trees());
    player.restart().unwrap();
    player.seek(Tick(5)).unwrap();
    assert_eq!(player.world().trees(), world.trees());
    bytes.push(1);
    assert!(ReplayFile::from_bytes(&bytes).is_err());
}

#[test]
fn allied_difficulty_pairs_retain_exact_wallets_on_fresh_and_resumed_matches() {
    use rw_net::{ReplayCommand, ReplayRecorder, verify_replay};
    use rw_sim::{SimWorld, unit_ids};
    use rw_types::{MatchConfig, PlayerId, TeamId, Vec2Fx};

    // Exact twelve-payout balances for the six difficulties.
    let levels = [
        (40, 21.599_999_427_795_41_f64, 21),
        (70, 37.799_998_283_386_23, 37),
        (100, 54.0, 54),
        (140, 75.599_996_566_772_46, 75),
        (180, 97.199_993_133_544_92, 97),
        (370, 199.799_995_422_363_28, 199),
    ];
    for (first, first_balance, first_whole) in levels {
        for (second, second_balance, second_whole) in levels {
            for resume in [false, true] {
                let mut config = MatchConfig::default_skirmish(27, "allies");
                config.starting_credits = 0;
                config.players[1].team = TeamId(0);
                config.player_income_multiplier_pct = if resume {
                    [(0, 100), (1, 100)].into()
                } else {
                    [(0, first), (1, second)].into()
                };
                let mut world = SimWorld::new(config.clone()).unwrap();
                let mut recorder = ReplayRecorder::with_defaults(
                    config,
                    world.map().content_hash(),
                    world.registry().content_hash,
                );
                if resume {
                    let save = MatchSave::capture("before", &recorder, &world);
                    world = save.restore_world(None, None).unwrap();
                    recorder = save.resume_recorder(&world).unwrap();
                    for (owner, percent) in [(PlayerId(0), first), (PlayerId(1), second)] {
                        world.set_player_income_multiplier(owner, percent);
                        recorder.record_player_income_multiplier_transition(
                            Tick::ZERO,
                            owner,
                            percent,
                        );
                    }
                }
                let commands = [(PlayerId(0), 12), (PlayerId(1), 48)].map(|(owner, x)| {
                    ReplayCommand::SandboxSpawnUnitOwned {
                        team: TeamId(0),
                        owner,
                        unit_type: unit_ids::COMMAND_CENTER,
                        pos: Vec2Fx::from_ints(x, 30),
                        count: 1,
                    }
                });
                world.step(&commands.each_ref().map(ReplayCommand::to_sim_command));
                recorder.record_tick(Tick::ZERO, &commands, None);
                world.step_ticks(119);
                let save = MatchSave::capture("after", &recorder, &world);
                let save = MatchSave::from_bytes(&save.to_bytes().unwrap()).unwrap();
                let restored = save.restore_world(None, None).unwrap();
                assert_eq!(
                    restored.player_credit_bits(PlayerId(0)),
                    first_balance.to_bits()
                );
                assert_eq!(
                    restored.player_credit_bits(PlayerId(1)),
                    second_balance.to_bits()
                );
                assert_eq!(restored.team_credits(TeamId(0)), first_whole + second_whole);
                assert_eq!(restored.checksums(), world.checksums());
                assert!(verify_replay(&save.replay).unwrap().passed);
            }
        }
    }
}

#[test]
fn rc106_rc7118_rc7119_synthetic_2_to_10_spawns_and_missing_map_rejected() {
    use rw_net::replay::{
        ReplayPlayer, ReplayRecorder, build_synthetic_flat_map, verify_replay_file_with_assets_dir,
    };
    use rw_sim::{MapData, SimWorld};
    use rw_types::{MatchConfig, TilePos};

    let dir_guard = crate::TestTempDir::new("rw_rc106_synth");
    let dir = dir_guard.path();

    // 1. 2..=10-spawn synthetic flat maps resolve identically on directory and no-override APIs.
    for slots in [2_u8, 3, 10] {
        let cfg = MatchConfig::default_skirmish(700 + u64::from(slots), "synth_multi");
        let map = build_synthetic_flat_map(&cfg.map_id, cfg.biome, slots);
        let mut world = SimWorld::with_world(
            map.clone(),
            std::sync::Arc::new(rw_sim::default_cyberpunk_registry()),
            cfg.seed,
            2,
            cfg.clone(),
        );
        let mut rec =
            ReplayRecorder::with_defaults(cfg, map.content_hash(), world.registry().content_hash);
        rec.record_checkpoint(world.checksums());
        world.step_ticks(5);
        let save = MatchSave::capture("synth", &rec, &world);
        let restored_dir = save
            .restore_world_with_assets_dir(None, None)
            .expect("directory resolver must reconstruct 2..=10-spawn synthetic flat map");
        assert_eq!(restored_dir.checksums(), world.checksums());
        assert_eq!(restored_dir.map().spawns.len(), usize::from(slots));

        let restored_direct = save
            .restore_world(None, None)
            .expect("no-override restore_world must reconstruct 2..=10-spawn synthetic flat map");
        assert_eq!(restored_direct.checksums(), world.checksums());

        let rwr_path = dir.join(format!("synth_{slots}.rwr"));
        save.replay.save_to_path(&rwr_path).unwrap();
        let rep = verify_replay_file_with_assets_dir(&rwr_path, None, None).unwrap();
        assert!(rep.passed);
    }

    // 2. A missing authored map with a non-matching non-zero hash must fail before simulation.
    let cfg = MatchConfig::default_skirmish(799, "missing_authored_tmx");
    let mut custom_map = MapData::flat_industrial(64, 64)
        .with_name(cfg.map_id.clone())
        .with_biome(cfg.biome);
    custom_map.spawns = vec![TilePos::new(8, 8), TilePos::new(56, 56)];
    let mut world = SimWorld::with_world(
        custom_map.clone(),
        std::sync::Arc::new(rw_sim::default_cyberpunk_registry()),
        cfg.seed,
        2,
        cfg.clone(),
    );
    let mut rec = ReplayRecorder::with_defaults(
        cfg,
        custom_map.content_hash(),
        world.registry().content_hash,
    );
    rec.record_checkpoint(world.checksums());
    world.step_ticks(4);
    let save = MatchSave::capture("missing_map", &rec, &world);
    let missing_rwr = dir.join("missing.rwr");
    save.replay.save_to_path(&missing_rwr).unwrap();
    assert!(matches!(
        save.restore_world_with_assets_dir(None, None),
        Err(NetError::MapHashMismatch { .. })
    ));
    assert!(matches!(
        save.restore_world(None, None),
        Err(NetError::MapHashMismatch { .. })
    ));
    assert!(matches!(
        ReplayPlayer::new(save.replay.clone()),
        Err(NetError::MapHashMismatch { .. })
    ));
    assert!(matches!(
        verify_replay_file_with_assets_dir(&missing_rwr, None, None),
        Err(NetError::MapHashMismatch { .. })
    ));
}

#[test]
fn rc689_writer_enforces_reader_bounds_before_saving_and_preserves_existing_file() {
    use rw_net::replay::{MAX_PENDING_COMMAND_TICKS, ReplayCommand, ReplayRecorder};
    use rw_sim::SimWorld;
    use rw_types::{MatchConfig, PlayerCommand, PlayerId, StampedCommand};

    let cfg = MatchConfig::default_skirmish(689, "save_bounds");
    let world = SimWorld::new(cfg.clone()).unwrap();
    let mut rec = ReplayRecorder::with_defaults(
        cfg,
        world.map().content_hash(),
        world.registry().content_hash,
    );
    rec.record_checkpoint(world.checksums());

    let mk_pending = |count: usize| -> Vec<(Tick, Vec<ReplayCommand>)> {
        (0..count)
            .map(|i| {
                let tick = Tick(u64::try_from(i).unwrap());
                (
                    tick,
                    vec![ReplayCommand::Stamped(StampedCommand {
                        tick,
                        player: PlayerId(0),
                        sequence: u32::try_from(i).unwrap(),
                        command: PlayerCommand::Stop { units: Vec::new() },
                    })],
                )
            })
            .collect()
    };

    let dir_guard = crate::TestTempDir::new("rw_rc689_bounds");
    let save_path = dir_guard.path().join("slot.rws");

    // 4096 distinct pending ticks succeeds and reloads cleanly.
    let ok_save = MatchSave::capture("ok", &rec, &world)
        .with_pending_commands(mk_pending(MAX_PENDING_COMMAND_TICKS));
    ok_save.save_to_path(&save_path).unwrap();
    let orig_bytes = std::fs::read(&save_path).unwrap();
    assert_eq!(MatchSave::load_from_path(&save_path).unwrap(), ok_save);

    // 4097 distinct pending ticks fails before touching disk, preserving the prior valid save.
    let too_many = MatchSave::capture("bad", &rec, &world)
        .with_pending_commands(mk_pending(MAX_PENDING_COMMAND_TICKS + 1));
    assert!(matches!(
        too_many.save_to_path(&save_path),
        Err(NetError::InvalidFrame(_))
    ));
    assert_eq!(
        std::fs::read(&save_path).unwrap(),
        orig_bytes,
        "failed save must preserve existing valid file on disk"
    );
}

#[test]
fn survival_mode_replay_and_mid_wave_save_load_are_bit_identical() {
    use rw_net::replay::{ReplayRecorder, verify_replay_with_assets};
    use rw_sim::{MapData, MapScenario, SimWorld};
    use rw_types::{MatchConfig, ModeRules, PlayerControl, PlayerId, PlayerSlot, TeamId, Vec2Fx};

    let mut map = MapData::flat_industrial(32, 32);
    map.scenario = Some(MapScenario {
        map_type: Some(String::from("survival")),
        attack_points: vec![[560.0, 320.0], [560.0, 80.0]],
        ..MapScenario::default()
    });

    let mut cfg = MatchConfig::default_skirmish(0x5017_0042, "survival_persist");
    cfg.game_mode = String::from("survival");
    cfg.starting_credits = 2_100;
    cfg.players = vec![PlayerSlot {
        id: PlayerId(0),
        team: TeamId(0),
        name: String::from("Defender"),
        control: PlayerControl::Human,
        color_index: 0,
    }];
    cfg.mode_rules = Some(ModeRules {
        is_survival: true,
        survival_classic_waves: false,
        survival_difficulty: 1,
        ..ModeRules::default()
    });

    let reg = std::sync::Arc::new(rw_sim::default_cyberpunk_registry());
    let mut world = SimWorld::with_world(
        map.clone(),
        std::sync::Arc::clone(&reg),
        cfg.seed,
        2,
        cfg.clone(),
    );
    let mut rec = ReplayRecorder::with_defaults(cfg.clone(), map.content_hash(), reg.content_hash);
    rec.record_checkpoint(world.checksums());

    // Step past Wave 1 (tick 1200) into mid-wave 2 countdown (tick 1500).
    let spawn_cmd = rw_sim::SimCommand::SandboxSpawnUnit {
        team: TeamId(0),
        owner: Some(PlayerId(0)),
        unit_type: rw_sim::unit_ids::COMMAND_CENTER,
        pos: Vec2Fx::from_ints(4, 16),
        count: 1,
    };
    for tick in 0_u64..1_500 {
        let cmds: &[rw_sim::SimCommand] = if tick == 0 {
            std::slice::from_ref(&spawn_cmd)
        } else {
            &[]
        };
        let _ = world.step(cmds);
        let cp = (tick + 1).is_multiple_of(300).then(|| world.checksums());
        if !cmds.is_empty() {
            let rcmds = [rw_net::replay::ReplayCommand::from_sim_command(
                rw_types::Tick(tick),
                PlayerId(0),
                1,
                &spawn_cmd,
            )];
            rec.record_tick(rw_types::Tick(tick), &rcmds, cp);
        } else if let Some(cs) = cp {
            rec.record_checkpoint(cs);
        }
    }
    assert_eq!(world.survival_state().unwrap().wave_number, 1);
    assert_eq!(world.survival_state().unwrap().difficulty, 1);

    let live_cs = world.checksums();
    let save = MatchSave::capture("survival_mid_wave", &rec, &world);
    let save_bytes = save.to_bytes().expect("serialize survival MatchSave");
    let decoded_save = MatchSave::from_bytes(&save_bytes).expect("decode survival MatchSave");
    let mut restored = decoded_save
        .restore_world(Some(map.clone()), Some(std::sync::Arc::clone(&reg)))
        .expect("restore survival MatchSave bit-identically");
    assert_eq!(restored.checksums(), live_cs);
    assert_eq!(
        restored.survival_state().unwrap().wave_number,
        world.survival_state().unwrap().wave_number
    );
    assert_eq!(
        restored.survival_state().unwrap().timer_ticks,
        world.survival_state().unwrap().timer_ticks
    );

    // Continue both live and restored worlds through Wave 2 (1620 ticks after Wave 1 = tick 2820).
    let live_after = world.step_ticks(1_400);
    let restored_after = restored.step_ticks(1_400);
    assert_eq!(live_after, restored_after);
    assert_eq!(world.survival_state().unwrap().wave_number, 2);
    assert_eq!(restored.survival_state().unwrap().wave_number, 2);

    // Verify full ReplayFile round-trip.
    let replay = rec.snapshot_replay(live_cs);
    let replay_bytes = replay.to_bytes().expect("serialize survival ReplayFile");
    let decoded_replay = ReplayFile::from_bytes(&replay_bytes).expect("decode survival ReplayFile");
    let report = verify_replay_with_assets(&decoded_replay, Some(map), Some(reg))
        .expect("verify survival replay");
    assert!(report.passed);
}

fn seal_envelope(magic: [u8; 4], body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + body.len() + 32);
    out.extend_from_slice(&magic);
    out.extend_from_slice(body);
    let digest = blake3::hash(&out);
    out.extend_from_slice(digest.as_bytes());
    out
}

#[allow(clippy::unwrap_used)]
fn recompute_registry_digest(reg: &mut rw_types::BakedRegistry) {
    let payload = (
        reg.schema_version,
        reg.sim_tick_hz,
        &reg.mods,
        &reg.units,
        &reg.weapons,
        &reg.abilities,
    );
    let bytes = postcard::to_stdvec(&payload).unwrap();
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"rw-baked-registry-v1");
    hasher.update(&bytes);
    reg.content_hash = *hasher.finalize().as_bytes();
}

#[allow(clippy::unwrap_used)]
fn make_minimal_v1_world_and_save(
    seed: u64,
    ticks: u64,
) -> (rw_sim::SimWorld, ReplayFile, MatchSave) {
    use rw_net::ReplayRecorder;
    use rw_sim::SimWorld;
    use rw_types::MatchConfig;

    let cfg = MatchConfig::default_skirmish(seed, "v1_unit");
    let mut world = SimWorld::new(cfg.clone()).unwrap();
    let mut rec = ReplayRecorder::with_defaults(
        cfg,
        world.map().content_hash(),
        world.registry().content_hash,
    );
    rec.record_checkpoint(world.checksums());
    for t in 0..ticks {
        let _ = world.step(&[]);
        rec.record_tick(Tick(t), &[], Some(world.checksums()));
    }
    let save = MatchSave::capture("v1_save", &rec, &world);
    let replay = save.replay.clone();
    (world, replay, save)
}

#[test]
#[allow(clippy::too_many_lines)]
fn only_current_versions_are_accepted() {
    use rw_net::replay::{
        REPLAY_FORMAT_VERSION, REPLAY_MAGIC, ReplayPlayer, SAVE_FORMAT_VERSION, SAVE_MAGIC,
        verify_replay,
    };

    assert_eq!(REPLAY_FORMAT_VERSION, 1);
    assert_eq!(SAVE_FORMAT_VERSION, 1);

    let (_world, replay, save) = make_minimal_v1_world_and_save(101, 4);
    let replay_bytes = replay.to_bytes().expect("encode v1 replay");
    let save_bytes = save.to_bytes().expect("encode v1 save");
    let decoded_replay = ReplayFile::from_bytes(&replay_bytes).expect("decode v1 replay");
    let decoded_save = MatchSave::from_bytes(&save_bytes).expect("decode v1 save");
    assert!(verify_replay(&decoded_replay).expect("verify v1").passed);
    assert!(ReplayPlayer::new(decoded_replay.clone()).is_ok());
    assert!(decoded_save.restore_world(None, None).is_ok());

    let replay_body = &replay_bytes[4..replay_bytes.len() - 32];
    let save_body = &save_bytes[4..save_bytes.len() - 32];

    // 1. Reject every non-current version on write, direct API, and wire decode (with valid footer).
    for bad_ver in [0_u16, 2, 3, u16::MAX] {
        let mut bad_r = replay.clone();
        bad_r.header.version = bad_ver;
        assert!(matches!(bad_r.to_bytes(), Err(NetError::InvalidFrame(_))));
        assert!(matches!(
            ReplayPlayer::new(bad_r.clone()),
            Err(NetError::InvalidFrame(_))
        ));
        assert!(matches!(
            verify_replay(&bad_r),
            Err(NetError::InvalidFrame(_))
        ));
        let raw_r = seal_envelope(REPLAY_MAGIC, &postcard::to_stdvec(&bad_r).unwrap());
        assert!(matches!(
            ReplayFile::from_bytes(&raw_r),
            Err(NetError::InvalidFrame(_))
        ));

        let mut bad_s = save.clone();
        bad_s.version = bad_ver;
        assert!(matches!(bad_s.to_bytes(), Err(NetError::InvalidFrame(_))));
        assert!(matches!(
            bad_s.restore_world(None, None),
            Err(NetError::InvalidFrame(_))
        ));
        let raw_s = seal_envelope(SAVE_MAGIC, &postcard::to_stdvec(&bad_s).unwrap());
        assert!(matches!(
            MatchSave::from_bytes(&raw_s),
            Err(NetError::InvalidFrame(_))
        ));
    }

    // 2. Non-canonical varint encoding of version 1 ([0x81, 0x00]), malformed varints, and truncated version.
    let bad_prefixes: &[&[u8]] = &[
        &[],                 // empty body (truncated version)
        &[0x81],             // truncated multi-byte varint
        &[0x81, 0x00],       // non-canonical encoding of 1
        &[0x80, 0x80, 0x80], // malformed / unterminated varint
    ];
    for prefix in bad_prefixes {
        let mut r_body = prefix.to_vec();
        if !prefix.is_empty() {
            r_body.extend_from_slice(&replay_body[1..]);
        }
        let raw_r = seal_envelope(REPLAY_MAGIC, &r_body);
        assert!(
            matches!(
                ReplayFile::from_bytes(&raw_r),
                Err(NetError::InvalidFrame(_))
            ),
            "replay must reject prefix {prefix:?}"
        );

        let mut s_body = prefix.to_vec();
        if !prefix.is_empty() {
            s_body.extend_from_slice(&save_body[1..]);
        }
        let raw_s = seal_envelope(SAVE_MAGIC, &s_body);
        assert!(
            matches!(
                MatchSave::from_bytes(&raw_s),
                Err(NetError::InvalidFrame(_))
            ),
            "save must reject prefix {prefix:?}"
        );
    }

    // 3. Wrong magic bytes (including swapped RWR1/RWS1) with valid recomputed footer.
    for wrong_magic in [*b"RWR2", *b"RWS0", *b"XXXX", SAVE_MAGIC] {
        let raw = seal_envelope(wrong_magic, replay_body);
        assert!(matches!(
            ReplayFile::from_bytes(&raw),
            Err(NetError::InvalidFrame(_))
        ));
    }
    for wrong_magic in [*b"RWS2", *b"RWR0", *b"XXXX", REPLAY_MAGIC] {
        let raw = seal_envelope(wrong_magic, save_body);
        assert!(matches!(
            MatchSave::from_bytes(&raw),
            Err(NetError::InvalidFrame(_))
        ));
    }
}

#[test]
fn save_rejects_noncurrent_nested_replay() {
    use rw_net::replay::{SAVE_FORMAT_VERSION, SAVE_MAGIC};

    let (world, _replay, save) = make_minimal_v1_world_and_save(102, 3);
    for bad_nested_ver in [0_u16, 2, 3, u16::MAX] {
        let mut bad_save = save.clone();
        bad_save.version = SAVE_FORMAT_VERSION;
        bad_save.replay.header.version = bad_nested_ver;

        // Direct API rejections before world creation.
        assert!(matches!(
            bad_save.to_bytes(),
            Err(NetError::InvalidFrame(_))
        ));
        assert!(matches!(
            bad_save.restore_world(None, None),
            Err(NetError::InvalidFrame(_))
        ));
        assert!(matches!(
            bad_save.resume_recorder(&world),
            Err(NetError::InvalidFrame(_))
        ));

        // Wire rejection with valid outer version and valid BLAKE3 footer.
        let raw = seal_envelope(SAVE_MAGIC, &postcard::to_stdvec(&bad_save).unwrap());
        assert!(
            matches!(MatchSave::from_bytes(&raw), Err(NetError::InvalidFrame(_))),
            "wire decode must reject non-current nested replay version {bad_nested_ver} via InvalidFrame"
        );
    }

    // Crafted truncated wire payload with valid outer save version=1, nested replay version=2,
    // and garbage/huge lengths after header: must reject via deserialize_exact_replay_version
    // (InvalidFrame) BEFORE reaching EOF/Codec or allocating frames!
    let mut crafted_body = Vec::new();
    crafted_body.extend_from_slice(&postcard::to_stdvec(&SAVE_FORMAT_VERSION).unwrap());
    crafted_body.extend_from_slice(&postcard::to_stdvec("crafted").unwrap());
    crafted_body.extend_from_slice(&postcard::to_stdvec(&1_700_000_000_u64).unwrap());
    crafted_body.extend_from_slice(&postcard::to_stdvec(&2_u16).unwrap()); // nested ReplayHeader.version = 2
    // Append an enormous fake varint length that would fail with Codec EOF or OOM if deserialization continued.
    crafted_body.extend_from_slice(&[0xFF, 0xFF, 0xFF, 0xFF, 0x0F]);
    let crafted = seal_envelope(SAVE_MAGIC, &crafted_body);
    assert!(
        matches!(
            MatchSave::from_bytes(&crafted),
            Err(NetError::InvalidFrame(_))
        ),
        "crafted nested non-current version must fail with InvalidFrame before frame allocation"
    );
}

#[test]
fn envelope_rejects_corruption_and_trailing_bytes() {
    let (_world, replay, save) = make_minimal_v1_world_and_save(103, 5);
    let r_bytes = replay.to_bytes().expect("encode replay");
    let s_bytes = save.to_bytes().expect("encode save");

    // Helper checks for both .rwr and .rws envelopes.
    let check_envelope = |bytes: &[u8], decode: fn(&[u8]) -> Result<(), NetError>| {
        assert!(decode(bytes).is_ok());

        // 1. Bit flip in magic, version byte (index 4 -> footer must catch first!), metadata, body, footer.
        for &idx in &[
            0_usize,
            3,
            4,
            5,
            bytes.len() / 2,
            bytes.len() - 33,
            bytes.len() - 32,
            bytes.len() - 1,
        ] {
            let mut flipped = bytes.to_vec();
            flipped[idx] ^= 0x01;
            let err = decode(&flipped).expect_err("bit flip must be rejected");
            if idx == 4 {
                assert!(
                    err.to_string().contains("integrity") || err.to_string().contains("corrupt"),
                    "version-byte bit flip must be caught by BLAKE3 footer first, got: {err}"
                );
            }
        }

        // 2. Truncation at every critical boundary (including missing footer).
        for &cut in &[
            0_usize,
            1,
            3,
            4,
            5,
            bytes.len() / 2,
            bytes.len() - 33,
            bytes.len() - 32,
            bytes.len() - 1,
        ] {
            assert!(
                decode(&bytes[..cut]).is_err(),
                "truncation at {cut} must fail"
            );
        }

        // 3. Wrong 32-byte footer.
        let mut wrong_footer = bytes[..bytes.len() - 32].to_vec();
        wrong_footer.extend_from_slice(&[0xAA_u8; 32]);
        assert!(decode(&wrong_footer).is_err());

        // 4. Appended garbage outside footer.
        let mut appended = bytes.to_vec();
        appended.push(0x00);
        assert!(decode(&appended).is_err());

        // 5. Concatenated two valid files.
        let mut concat = Vec::with_capacity(bytes.len() * 2);
        concat.extend_from_slice(bytes);
        concat.extend_from_slice(bytes);
        assert!(decode(&concat).is_err());

        // 6. Trailing byte INSIDE recomputed valid BLAKE3 footer.
        let mut inner_trailing = bytes[..bytes.len() - 32].to_vec();
        inner_trailing.push(0x42);
        let digest = blake3::hash(&inner_trailing);
        inner_trailing.extend_from_slice(digest.as_bytes());
        let err =
            decode(&inner_trailing).expect_err("trailing byte inside recomputed footer must fail");
        assert!(
            err.to_string().contains("trailing"),
            "expected trailing-byte diagnostic, got: {err}"
        );
    };

    check_envelope(&r_bytes, |b| ReplayFile::from_bytes(b).map(|_| ()));
    check_envelope(&s_bytes, |b| MatchSave::from_bytes(b).map(|_| ()));
}

#[test]
#[allow(clippy::too_many_lines)]
fn current_serde_shape_is_exact() {
    use rw_net::replay::{
        PendingAreaOrder, REPLAY_MAGIC, ReplayCommand, ReplayRecorder, SAVE_MAGIC, SavedView,
        SavedWorldRules,
    };
    use rw_sim::{SimWorld, default_cyberpunk_registry};
    use rw_types::{
        FogMode, MatchConfig, ModeRules, PlayerCommand, PlayerId, StampedCommand,
        StartingUnitsPreset, TeamId, UnitId, Vec2Fx,
    };
    use std::collections::BTreeMap;

    // 1. Minimal empty round-trip: canonical bytes and complete consumption.
    let (_w0, empty_replay, empty_save) = make_minimal_v1_world_and_save(104, 0);
    assert_eq!(empty_replay.header.world_rules, None);
    assert_eq!(empty_replay.tree_edits.len(), 0);
    assert!(empty_save.view.is_none());
    assert!(!empty_save.random_starts);
    assert!(!empty_save.sandbox_instant_build);
    assert_eq!(empty_save.world_pending_commands.len(), 0);
    assert_eq!(empty_save.pending_respect_fog.len(), 0);

    let empty_replay_bytes = empty_replay.to_bytes().unwrap();
    let dec_empty_r = ReplayFile::from_bytes(&empty_replay_bytes).unwrap();
    assert_eq!(dec_empty_r, empty_replay);
    assert_eq!(dec_empty_r.to_bytes().unwrap(), empty_replay_bytes);
    let (_, rem_r) = postcard::take_from_bytes::<ReplayFile>(
        &empty_replay_bytes[4..empty_replay_bytes.len() - 32],
    )
    .unwrap();
    assert_eq!(rem_r.len(), 0);

    let empty_save_bytes = empty_save.to_bytes().unwrap();
    let dec_empty_s = MatchSave::from_bytes(&empty_save_bytes).unwrap();
    assert_eq!(dec_empty_s, empty_save);
    assert_eq!(dec_empty_s.to_bytes().unwrap(), empty_save_bytes);
    let (_, rem_s) =
        postcard::take_from_bytes::<MatchSave>(&empty_save_bytes[4..empty_save_bytes.len() - 32])
            .unwrap();
    assert_eq!(rem_s.len(), 0);

    // 2. Truncated struct (missing trailing field, with valid BLAKE3 footer) MUST be rejected (no serde defaults).
    let truncated_r = seal_envelope(
        REPLAY_MAGIC,
        &empty_replay_bytes[4..empty_replay_bytes.len() - 33],
    );
    assert!(ReplayFile::from_bytes(&truncated_r).is_err());
    let truncated_s = seal_envelope(
        SAVE_MAGIC,
        &empty_save_bytes[4..empty_save_bytes.len() - 33],
    );
    assert!(MatchSave::from_bytes(&truncated_s).is_err());

    // 3. Fully populated sandbox + view + rules + trees + pending + fog + transitions + AI blobs.
    let mut cfg = MatchConfig::default_skirmish(105, "full_shape");
    cfg.set_fog_mode(FogMode::Los);
    cfg.starting_units = StartingUnitsPreset::SmallArmy;
    cfg.revealed_map = true;
    cfg.shared_control = true;
    cfg.mode_rules = Some(ModeRules {
        tech_level_cap: 3,
        allow_nukes: false,
        experimental_wars: true,
        is_sandbox: true,
        is_survival: false,
        survival_classic_waves: false,
        survival_difficulty: 1,
        reveal_on_fire: true,
        passive_requires_sight: true,
        allow_no_hq_start: true,
    });
    let reg = default_cyberpunk_registry();
    let mut reg_v2_units = reg.units.clone();
    reg_v2_units[0].max_hp += 10;
    let reg_v2 = rw_types::BakedRegistry::bake(
        reg.mods.clone(),
        reg_v2_units,
        reg.weapons.clone(),
        reg.abilities.clone(),
    )
    .expect("bake modified registry");
    let mut world = SimWorld::new(cfg.clone()).unwrap();
    world.set_max_tech_level(2); // differs from mode_rules.tech_level_cap=3 so header.world_rules is Some
    world.spawn_destructible_tree(Vec2Fx::from_ints(12, 12), 1, None);
    let mut rec = ReplayRecorder::with_defaults(cfg, world.map().content_hash(), reg.content_hash);
    rec.record_checkpoint(world.checksums());
    rec.record_registry_transition(Tick(1), &reg, &reg_v2);
    rec.record_income_multiplier_transition(Tick(1), TeamId(0), 150);
    rec.record_player_income_multiplier_transition(Tick(1), PlayerId(1), 180);
    let due_cmd = StampedCommand {
        player: PlayerId(0),
        sequence: 5,
        tick: Tick(3),
        command: PlayerCommand::Stop { units: Vec::new() },
    };
    world.queue_command(due_cmd.clone()).unwrap();
    rec.record_tick(Tick(0), &[ReplayCommand::EnqueuePending(due_cmd)], None);
    let _ = world.step(&[]);
    let _ = world.step(&[]);
    rec.record_checkpoint(world.checksums());

    let mut groups: [Vec<UnitId>; 10] = std::array::from_fn(|_| Vec::new());
    groups[0].push(UnitId::new(1, 1));
    let mut area_orders = BTreeMap::new();
    area_orders.insert(
        UnitId::new(1, 1),
        vec![
            PendingAreaOrder::Repair(UnitId::new(2, 1)),
            PendingAreaOrder::Reclaim(Vec2Fx::from_ints(8, 9)),
        ],
    );
    let view = SavedView {
        player: PlayerId(0),
        team: TeamId(0),
        center: [24.5, 31.25],
        zoom: 1.5,
        groups,
        area_orders,
        outcome_dismissed: true,
    };

    let mut full_save = MatchSave::capture("full_shape", &rec, &world)
        .with_ai_difficulties(vec![2, 4])
        .with_shared_control(true)
        .with_sandbox(true)
        .with_starting_units(StartingUnitsPreset::SmallArmy)
        .with_revealed_map(true)
        .with_random_starts(true)
        .with_sandbox_instant_build(true)
        .with_pending_commands_and_fog(
            vec![(
                Tick(4),
                vec![
                    ReplayCommand::SandboxGrantCredits {
                        team: TeamId(0),
                        delta: 50,
                    },
                    ReplayCommand::SandboxGrantCredits {
                        team: TeamId(1),
                        delta: 75,
                    },
                ],
            )],
            vec![(Tick(4), vec![true, false])],
        )
        .with_next_sequence(42)
        .with_ai_commander_states(vec![(PlayerId(1), b"{}".to_vec())]);
    full_save.view = Some(view.clone());
    // Captured save already synced `header.config.mode_rules` (so `world_rules` is canonical `None`),
    // and setting an explicit `header.world_rules` override also round-trips losslessly.
    assert_eq!(full_save.replay.header.world_rules, None);
    assert_eq!(
        full_save
            .replay
            .header
            .config
            .mode_rules
            .map(|m| m.tech_level_cap),
        Some(2)
    );
    full_save.replay.header.world_rules = Some(SavedWorldRules {
        max_tech_level: 2,
        reveal_on_fire: true,
        passive_requires_sight: true,
    });
    assert_eq!(full_save.replay.tree_edits.len(), 1);
    assert_eq!(full_save.world_pending_commands.len(), 1);

    let full_bytes = full_save.to_bytes().expect("encode full save");
    let decoded_full = MatchSave::from_bytes(&full_bytes).expect("decode full save");
    assert_eq!(decoded_full, full_save);
    assert_eq!(decoded_full.to_bytes().unwrap(), full_bytes);
    assert_eq!(decoded_full.view, Some(view));
    assert!(decoded_full.random_starts);
    assert!(decoded_full.sandbox_instant_build);
    assert_eq!(
        decoded_full.pending_respect_fog,
        vec![(Tick(4), vec![true, false])]
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn registry_requires_supported_schema_and_rate() {
    use rw_modding::ModLoader;
    use rw_net::replay::{
        REPLAY_MAGIC, ReplayPlayer, ReplayRecorder, verify_replay_file_with_assets_dir,
        verify_replay_with_assets,
    };
    use rw_sim::{MapData, SimWorld, default_cyberpunk_registry};
    use rw_types::{
        BakedRegistry, MatchConfig, REGISTRY_SCHEMA_VERSION, RegistryError, SIM_TICK_HZ,
    };
    use std::sync::Arc;

    assert_eq!(REGISTRY_SCHEMA_VERSION, 1);

    let base_reg = default_cyberpunk_registry();
    assert!(base_reg.validate().is_ok());

    // 1. Recompute internally consistent BLAKE3 digest for wrong schema_version or wrong sim_tick_hz.
    let mut bad_schema = base_reg.clone();
    bad_schema.schema_version = REGISTRY_SCHEMA_VERSION + 1;
    recompute_registry_digest(&mut bad_schema);
    assert!(
        bad_schema.verify_hash(),
        "test setup must have internally consistent digest"
    );
    let bad_schema_bytes = postcard::to_stdvec(&bad_schema).unwrap();
    assert!(matches!(
        BakedRegistry::from_postcard_bytes(&bad_schema_bytes),
        Err(RegistryError::UnsupportedSchemaVersion {
            found: 2,
            expected: 1
        })
    ));

    let mut bad_rate = base_reg.clone();
    bad_rate.sim_tick_hz = 30;
    recompute_registry_digest(&mut bad_rate);
    assert!(
        bad_rate.verify_hash(),
        "test setup must have internally consistent digest"
    );
    let bad_rate_bytes = postcard::to_stdvec(&bad_rate).unwrap();
    assert!(matches!(
        BakedRegistry::from_postcard_bytes(&bad_rate_bytes),
        Err(RegistryError::UnsupportedTickRate {
            found: 30,
            expected: SIM_TICK_HZ
        })
    ));

    // 2. Reject wrong schema / tick rate in installed override, initial_registry, and registry_transitions.
    let (_world, replay, save) = make_minimal_v1_world_and_save(106, 2);
    for bad_reg in [&bad_schema, &bad_rate] {
        // Installed override (even if header hash matches the bad registry!).
        let mut r_installed = replay.clone();
        r_installed.header.mod_registry_hash = bad_reg.content_hash;
        assert!(!r_installed.matches_registry_hash(bad_reg));
        assert!(
            ReplayPlayer::with_world_assets(
                r_installed.clone(),
                None,
                Some(Arc::new(bad_reg.clone()))
            )
            .is_err()
        );
        assert!(
            verify_replay_with_assets(&r_installed, None, Some(Arc::new(bad_reg.clone()))).is_err()
        );
        let mut s_installed = save.clone();
        s_installed.replay.header.mod_registry_hash = bad_reg.content_hash;
        assert!(
            s_installed
                .restore_world(None, Some(Arc::new(bad_reg.clone())))
                .is_err()
        );

        // Embedded initial_registry (write & wire decode with valid BLAKE3 footer).
        let mut r_init = replay.clone();
        r_init.initial_registry = Some(bad_reg.clone());
        assert!(r_init.to_bytes().is_err());
        let raw_init = seal_envelope(REPLAY_MAGIC, &postcard::to_stdvec(&r_init).unwrap());
        assert!(ReplayFile::from_bytes(&raw_init).is_err());

        // Embedded registry_transitions (write & wire decode with valid BLAKE3 footer).
        let mut r_trans = replay.clone();
        r_trans.registry_transitions = vec![(Tick(1), bad_reg.clone())];
        assert!(r_trans.to_bytes().is_err());
        let raw_trans = seal_envelope(REPLAY_MAGIC, &postcard::to_stdvec(&r_trans).unwrap());
        assert!(ReplayFile::from_bytes(&raw_trans).is_err());
    }

    // 3. Real mod pack: independently tamper final mod hash, ordered mod identities, AND mod TOML bytes
    //    (verifying "content bytes differ" diagnostic).
    let tmp_guard = crate::TestTempDir::new("rw_v1_reg_check");
    let tmp = tmp_guard.path();
    let mods_a = tmp.join("mods_a");
    std::fs::create_dir_all(mods_a.join("core/data/units")).unwrap();
    std::fs::create_dir_all(mods_a.join("extra/data/units")).unwrap();
    std::fs::write(
        mods_a.join("core/mod.toml"),
        "id = \"core\"\nname = \"Core\"\nversion = \"0.1.0\"\nauthor = \"test\"\n",
    )
    .unwrap();
    std::fs::write(
        mods_a.join("core/data/units/tank.toml"),
        "code_name = \"tank\"\nhp = 300\n",
    )
    .unwrap();
    std::fs::write(
        mods_a.join("extra/mod.toml"),
        "id = \"extra\"\nname = \"Extra\"\nversion = \"0.1.0\"\nauthor = \"test\"\n",
    )
    .unwrap();
    std::fs::write(
        mods_a.join("extra/data/units/scout.toml"),
        "code_name = \"scout\"\nhp = 120\n",
    )
    .unwrap();

    let pack = ModLoader::new().load_directory(&mods_a).unwrap();
    let reg = Arc::new(pack.registry.clone());
    assert_eq!(reg.mods.len(), 2);
    let mod_hashes: Vec<(String, [u8; 32])> = reg
        .mods
        .iter()
        .map(|m| (m.mod_id.clone(), m.content_hash))
        .collect();
    let map = MapData::flat_industrial(32, 32).with_name("mod_check_flat");
    let cfg = MatchConfig::default_skirmish(107, "mod_check_flat");
    let mut world = SimWorld::with_world(map.clone(), Arc::clone(&reg), cfg.seed, 2, cfg.clone());
    let mut rec = ReplayRecorder::new(cfg, map.content_hash(), reg.content_hash, mod_hashes, 60);
    rec.record_checkpoint(world.checksums());
    let _ = world.step(&[]);
    let mod_replay = rec.finish(world.checksums());
    assert!(mod_replay.matches_registry_hash(&reg));

    // Independently flip 1 bit in final mod hash while keeping mod_registry_hash identical.
    let mut tampered_mod_hash = mod_replay.clone();
    tampered_mod_hash.header.mod_hashes[1].1[0] ^= 0x01;
    assert!(!tampered_mod_hash.matches_registry_hash(&reg));
    assert!(matches!(
        verify_replay_with_assets(
            &tampered_mod_hash,
            Some(map.clone()),
            Some(Arc::clone(&reg))
        ),
        Err(NetError::ModRegistryMismatch { .. })
    ));

    // Independently reorder mod identities in header.mod_hashes.
    let mut reordered_mods = mod_replay.clone();
    reordered_mods.header.mod_hashes.swap(0, 1);
    assert!(!reordered_mods.matches_registry_hash(&reg));
    assert!(matches!(
        verify_replay_with_assets(&reordered_mods, Some(map.clone()), Some(Arc::clone(&reg))),
        Err(NetError::ModRegistryMismatch { .. })
    ));

    // Edit mod TOML bytes (`hp = 301`) -> verify_replay_file_with_assets_dir reports "content bytes differ".
    let rwr_path = tmp.join("mod_check.rwr");
    mod_replay.save_to_path(&rwr_path).unwrap();
    let mods_edited = tmp.join("mods_edited");
    std::fs::create_dir_all(mods_edited.join("core/data/units")).unwrap();
    std::fs::create_dir_all(mods_edited.join("extra/data/units")).unwrap();
    std::fs::write(
        mods_edited.join("core/mod.toml"),
        std::fs::read(mods_a.join("core/mod.toml")).unwrap(),
    )
    .unwrap();
    std::fs::write(
        mods_edited.join("core/data/units/tank.toml"),
        "code_name = \"tank\"\nhp = 301\n",
    )
    .unwrap();
    std::fs::write(
        mods_edited.join("extra/mod.toml"),
        std::fs::read(mods_a.join("extra/mod.toml")).unwrap(),
    )
    .unwrap();
    std::fs::write(
        mods_edited.join("extra/data/units/scout.toml"),
        std::fs::read(mods_a.join("extra/data/units/scout.toml")).unwrap(),
    )
    .unwrap();

    let err = verify_replay_file_with_assets_dir(&rwr_path, None, Some(&mods_edited))
        .expect_err("edited mod TOML must fail replay verification");
    match err {
        NetError::ModRegistryMismatch { diff } => {
            assert!(
                diff.contains("content bytes differ"),
                "expected 'content bytes differ' in mismatch diff, got: {diff}"
            );
        }
        other => panic!("expected ModRegistryMismatch, got: {other:?}"),
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn bounded_typed_fields_and_preflight() {
    use rw_net::replay::{
        MAX_AI_STATE_BLOBS, MAX_PENDING_COMMAND_TICKS, MAX_PENDING_COMMANDS_TOTAL,
        MAX_REGISTRY_TRANSITIONS, MAX_REPLAY_PLAYERS, MAX_SAVED_VIEW_AREA_ORDER_BUILDERS,
        MAX_SAVED_VIEW_GROUP_UNITS, MAX_TEAMS, MAX_TREE_EDITS, MAX_WORLD_PENDING_COMMANDS,
        PendingAreaOrder, REPLAY_FORMAT_VERSION, REPLAY_MAGIC, ReplayCommand, SAVE_FORMAT_VERSION,
        SAVE_MAGIC, SavedView,
    };
    use rw_sim::{default_cyberpunk_registry, map::MapTreePlacement, world::TreeEdit};
    use rw_types::{
        PlayerCommand, PlayerControl, PlayerId, PlayerSlot, StampedCommand, TeamId, UnitId, Vec2Fx,
    };
    use std::collections::BTreeMap;

    let (_world, replay, save) = make_minimal_v1_world_and_save(108, 4);

    // 1. Players cap: exact MAX_REPLAY_PLAYERS (32) passes player-count check (within MAX_TEAMS),
    //    while MAX_REPLAY_PLAYERS + 1 (33) and TeamId >= MAX_TEAMS (16 / 255) are rejected on write & read.
    let mut bad_players = replay.clone();
    bad_players.header.config.players = (0..=MAX_REPLAY_PLAYERS)
        .map(|i| PlayerSlot {
            id: PlayerId(u8::try_from(i).unwrap()),
            team: TeamId(u8::try_from(i % usize::from(MAX_TEAMS)).unwrap()),
            name: format!("P{i}"),
            control: PlayerControl::Human,
            color_index: 0,
        })
        .collect();
    assert!(bad_players.to_bytes().is_err());
    let raw_bad_players = seal_envelope(REPLAY_MAGIC, &postcard::to_stdvec(&bad_players).unwrap());
    assert!(ReplayFile::from_bytes(&raw_bad_players).is_err());

    let mut bad_team = replay.clone();
    bad_team.header.config.players[0].team = TeamId(MAX_TEAMS);
    assert!(bad_team.to_bytes().is_err());
    bad_team.header.config.players[0].team = TeamId(255);
    assert!(bad_team.to_bytes().is_err());

    // 2. MatchConfig bounded map/set caps on raw deserialize.
    let mut bad_income_map = replay.clone();
    for k in 0..=MAX_REPLAY_PLAYERS {
        bad_income_map
            .header
            .config
            .player_income_multiplier_pct
            .insert(u8::try_from(k).unwrap(), 100);
    }
    assert!(bad_income_map.to_bytes().is_err());
    let raw_bad_map = seal_envelope(REPLAY_MAGIC, &postcard::to_stdvec(&bad_income_map).unwrap());
    assert!(ReplayFile::from_bytes(&raw_bad_map).is_err());

    // 3. Tree edits: cap + 1 and unsorted/out-of-range ticks.
    let mut bad_trees = replay.clone();
    bad_trees.tree_edits = vec![
        (
            Tick(0),
            TreeEdit::Spawn(MapTreePlacement {
                pos: Vec2Fx::from_ints(5, 5),
                tree_type: 1,
                sub_type: None,
            }),
        );
        MAX_TREE_EDITS + 1
    ];
    assert!(bad_trees.to_bytes().is_err());
    let mut unsorted_trees = replay.clone();
    unsorted_trees.tree_edits = vec![
        (
            Tick(2),
            TreeEdit::Spawn(MapTreePlacement {
                pos: Vec2Fx::from_ints(5, 5),
                tree_type: 1,
                sub_type: None,
            }),
        ),
        (
            Tick(1),
            TreeEdit::Spawn(MapTreePlacement {
                pos: Vec2Fx::from_ints(6, 6),
                tree_type: 1,
                sub_type: None,
            }),
        ),
    ];
    assert!(unsorted_trees.to_bytes().is_err());

    // 4. world_pending_commands cap + 1 and past-tick rejection.
    let sample_sc = StampedCommand {
        player: PlayerId(0),
        sequence: 1,
        tick: Tick(4),
        command: PlayerCommand::Stop { units: Vec::new() },
    };
    let mut bad_wpc = save.clone();
    bad_wpc.world_pending_commands = vec![sample_sc.clone(); MAX_WORLD_PENDING_COMMANDS + 1];
    assert!(bad_wpc.to_bytes().is_err());
    let raw_wpc = seal_envelope(SAVE_MAGIC, &postcard::to_stdvec(&bad_wpc).unwrap());
    assert!(MatchSave::from_bytes(&raw_wpc).is_err());
    let mut past_wpc = save.clone();
    let mut past_sc = sample_sc;
    past_sc.tick = Tick(1);
    past_wpc.world_pending_commands = vec![past_sc];
    assert!(past_wpc.to_bytes().is_err());

    // 5. pending_commands tick cap + 1 and total aggregate cap + 1.
    let cmd = ReplayCommand::SandboxGrantCredits {
        team: TeamId(0),
        delta: 1,
    };
    let mut bad_pticks = save.clone();
    let over_ticks: Vec<_> = (5..=(5 + MAX_PENDING_COMMAND_TICKS as u64))
        .map(|t| (Tick(t), vec![cmd.clone()]))
        .collect();
    bad_pticks = bad_pticks.with_pending_commands(over_ticks);
    assert!(bad_pticks.to_bytes().is_err());

    let mut bad_ptotal = save.clone();
    let per_tick = 1_024;
    let tick_count = (MAX_PENDING_COMMANDS_TOTAL / per_tick) + 1;
    let over_total: Vec<_> = (5..(5 + tick_count as u64))
        .map(|t| (Tick(t), vec![cmd.clone(); per_tick]))
        .collect();
    bad_ptotal = bad_ptotal.with_pending_commands(over_total);
    assert!(bad_ptotal.to_bytes().is_err());

    // 5b. pending_respect_fog wire mismatches (tick count, tick value, extra inner flag) with valid BLAKE3 footer.
    let valid_pending = save.clone().with_pending_commands_and_fog(
        vec![(Tick(5), vec![cmd.clone()]), (Tick(6), vec![cmd])],
        vec![(Tick(5), vec![true]), (Tick(6), vec![false])],
    );
    assert!(valid_pending.to_bytes().is_ok());

    let mut fog_bad_count = valid_pending.clone();
    fog_bad_count.pending_respect_fog.pop();
    assert!(fog_bad_count.to_bytes().is_err());
    assert!(
        MatchSave::from_bytes(&seal_envelope(
            SAVE_MAGIC,
            &postcard::to_stdvec(&fog_bad_count).unwrap()
        ))
        .is_err()
    );

    let mut fog_bad_tick = valid_pending.clone();
    fog_bad_tick.pending_respect_fog[0].0 = Tick(99);
    assert!(fog_bad_tick.to_bytes().is_err());
    assert!(
        MatchSave::from_bytes(&seal_envelope(
            SAVE_MAGIC,
            &postcard::to_stdvec(&fog_bad_tick).unwrap()
        ))
        .is_err()
    );

    let mut fog_extra_flag = valid_pending;
    fog_extra_flag.pending_respect_fog[0].1.push(false);
    assert!(fog_extra_flag.to_bytes().is_err());
    assert!(
        MatchSave::from_bytes(&seal_envelope(
            SAVE_MAGIC,
            &postcard::to_stdvec(&fog_extra_flag).unwrap()
        ))
        .is_err()
    );

    // 6. ai_difficulties length mismatch & out-of-range code (> 5).
    let bad_ai_len = save.clone().with_ai_difficulties(vec![2]);
    assert!(bad_ai_len.to_bytes().is_err());
    let bad_ai_code = save.clone().with_ai_difficulties(vec![2, 6]);
    assert!(bad_ai_code.to_bytes().is_err());
    let raw_ai_code = seal_envelope(SAVE_MAGIC, &postcard::to_stdvec(&bad_ai_code).unwrap());
    assert!(MatchSave::from_bytes(&raw_ai_code).is_err());

    // 7. ai_commander_states count > MAX_AI_STATE_BLOBS.
    let bad_ai_blobs = save.clone().with_ai_commander_states(
        (0..=MAX_AI_STATE_BLOBS)
            .map(|i| (PlayerId(u8::try_from(i).unwrap()), vec![b'{', b'}']))
            .collect(),
    );
    assert!(bad_ai_blobs.to_bytes().is_err());
    let raw_ai_blobs = seal_envelope(SAVE_MAGIC, &postcard::to_stdvec(&bad_ai_blobs).unwrap());
    assert!(MatchSave::from_bytes(&raw_ai_blobs).is_err());

    // 8. SavedView bounds: group units cap + 1, area builders cap + 1, non-finite center/zoom.
    let base_view = SavedView {
        player: PlayerId(0),
        team: TeamId(0),
        center: [10.0, 10.0],
        zoom: 1.0,
        groups: std::array::from_fn(|_| Vec::new()),
        area_orders: BTreeMap::new(),
        outcome_dismissed: false,
    };
    let mut bad_group_view = base_view.clone();
    bad_group_view.groups[0] = vec![UnitId::new(1, 1); MAX_SAVED_VIEW_GROUP_UNITS + 1];
    let mut s_bad_group = save.clone();
    s_bad_group.view = Some(bad_group_view);
    assert!(s_bad_group.to_bytes().is_err());

    let mut bad_area_view = base_view.clone();
    for i in 0..=MAX_SAVED_VIEW_AREA_ORDER_BUILDERS {
        bad_area_view.area_orders.insert(
            UnitId::new(u32::try_from(i + 1).unwrap(), 1),
            vec![PendingAreaOrder::Repair(UnitId::new(1, 1))],
        );
    }
    let mut s_bad_area = save.clone();
    s_bad_area.view = Some(bad_area_view);
    assert!(s_bad_area.to_bytes().is_err());

    let mut nan_view = base_view.clone();
    nan_view.zoom = f32::NAN;
    let mut s_nan = save.clone();
    s_nan.view = Some(nan_view);
    assert!(s_nan.to_bytes().is_err());
    let mut zero_zoom_view = base_view;
    zero_zoom_view.zoom = 0.0;
    let mut s_zero = save.clone();
    s_zero.view = Some(zero_zoom_view);
    assert!(s_zero.to_bytes().is_err());

    // 9. registry_transitions count > MAX_REGISTRY_TRANSITIONS.
    let mut bad_reg_t = replay.clone();
    let reg = default_cyberpunk_registry();
    bad_reg_t.registry_transitions = vec![(Tick(0), reg); MAX_REGISTRY_TRANSITIONS + 1];
    assert!(bad_reg_t.to_bytes().is_err());

    // 10. Preflight DoS: tiny payloads advertising huge declared varint counts with valid BLAKE3 footer.
    let mut huge_players_body = Vec::new();
    huge_players_body.extend_from_slice(&postcard::to_stdvec(&REPLAY_FORMAT_VERSION).unwrap());
    huge_players_body.extend_from_slice(&postcard::to_stdvec(&0_u64).unwrap());
    huge_players_body.extend_from_slice(&[0_u8; 64]); // map_hash + mod_registry_hash
    huge_players_body.extend_from_slice(&[0xFF, 0xFF, 0xFF, 0xFF, 0x0F]); // mod_hashes len = u32::MAX
    let huge_r = seal_envelope(REPLAY_MAGIC, &huge_players_body);
    assert!(ReplayFile::from_bytes(&huge_r).is_err());

    let mut huge_save_name = Vec::new();
    huge_save_name.extend_from_slice(&postcard::to_stdvec(&SAVE_FORMAT_VERSION).unwrap());
    huge_save_name.extend_from_slice(&[0xFF, 0xFF, 0xFF, 0xFF, 0x0F]); // save_name len = u32::MAX
    let huge_s = seal_envelope(SAVE_MAGIC, &huge_save_name);
    assert!(MatchSave::from_bytes(&huge_s).is_err());

    // 11. Writer refusal leaves an existing valid destination file intact on disk.
    let dir_guard = crate::TestTempDir::new("rw_v1_bounds_preserve");
    let rwr_path = dir_guard.path().join("valid.rwr");
    let rws_path = dir_guard.path().join("valid.rws");
    replay.save_to_path(&rwr_path).unwrap();
    save.save_to_path(&rws_path).unwrap();
    let orig_replay_bytes = std::fs::read(&rwr_path).unwrap();
    let orig_save_bytes = std::fs::read(&rws_path).unwrap();
    assert!(bad_players.save_to_path(&rwr_path).is_err());
    assert!(bad_ai_code.save_to_path(&rws_path).is_err());
    assert_eq!(std::fs::read(&rwr_path).unwrap(), orig_replay_bytes);
    assert_eq!(std::fs::read(&rws_path).unwrap(), orig_save_bytes);
}

#[test]
#[allow(clippy::too_many_lines)]
fn typed_rules_precede_opening_and_seek() {
    use rw_modding::GameModeProto;
    use rw_net::replay::{
        ReplayPlayer, ReplayRecorder, SAVE_MAGIC, SavedWorldRules,
        verify_replay_with_assets_mode_and_hooks,
    };
    use rw_sim::{MapData, MapScenario, SimWorld, default_cyberpunk_registry};
    use rw_types::{
        MatchConfig, ModeRules, PlayerControl, PlayerId, PlayerSlot, StartingUnitsPreset, TeamId,
    };
    use std::collections::BTreeMap;
    use std::sync::Arc;

    let reg = Arc::new(default_cyberpunk_registry());

    // 1. Custom survival rosters + non-default world rules on BOTH zero-length and nonzero replays.
    let mut extra_rules = BTreeMap::new();
    extra_rules.insert(String::from("is_survival"), String::from("true"));
    extra_rules.insert(
        String::from("survival_normal_roster"),
        String::from("tank,light_tank"),
    );
    extra_rules.insert(String::from("survival_boss_roster"), String::from("tank"));
    let custom_mode = GameModeProto {
        schedule: rw_modding::schema::ModeSchedule::default(),
        code_name: String::from("custom:survival_custom"),
        display_name: String::from("Custom Survival"),
        description: String::new(),
        starting_credits: 2_000,
        income_multiplier_pct: 100,
        fog_of_war: true,
        fog_mode: None,
        nukes_enabled: false,
        max_players: 2,
        tech_level_cap: 3,
        win_condition: String::from("annihilation"),
        extra_rules,
        is_sandbox: Some(false),
        allow_nukes: Some(false),
        experimental_wars: Some(false),
        allow_no_hq_start: true,
    };

    let mut map = MapData::flat_industrial(32, 32).with_name("rules_seek_flat");
    map.scenario = Some(MapScenario {
        map_type: Some(String::from("survival")),
        attack_points: vec![[500.0, 200.0]],
        ..MapScenario::default()
    });

    for total_ticks in [0_u64, 15] {
        let mut cfg = MatchConfig::default_skirmish(109 + total_ticks, "rules_seek_flat");
        cfg.game_mode = String::from("custom:survival_custom");
        cfg.mode_rules = Some(custom_mode.rules());
        cfg.players = vec![PlayerSlot {
            id: PlayerId(0),
            team: TeamId(0),
            name: String::from("Solo"),
            control: PlayerControl::Human,
            color_index: 0,
        }];

        let mut world =
            SimWorld::with_world(map.clone(), Arc::clone(&reg), cfg.seed, 2, cfg.clone());
        world.configure_survival_rosters(
            custom_mode.survival_normal_roster(),
            custom_mode.survival_boss_roster(),
        );
        // Apply non-default runtime rule overrides BEFORE tick 0.
        world.set_max_tech_level(2);
        world.set_reveal_on_fire(true);
        world.set_passive_requires_sight(true);

        let mut rec =
            ReplayRecorder::with_defaults(cfg.clone(), map.content_hash(), reg.content_hash);
        rec.sync_world_state(&world);
        rec.record_checkpoint(world.checksums());
        let tick0_cs = world.checksums();
        for t in 0..total_ticks {
            let _ = world.step(&[]);
            rec.record_tick(Tick(t), &[], Some(world.checksums()));
        }
        let end_cs = world.checksums();

        let save = MatchSave::capture("rules_save", &rec, &world);
        // Setters on SimWorld synchronize `config.mode_rules`, so capture emits canonical `None`
        // for `header.world_rules` while preserving all 3 effective rules in `header.config.mode_rules`.
        assert_eq!(save.replay.header.world_rules, None);
        let synced_mr = save
            .replay
            .header
            .config
            .mode_rules
            .expect("synced mode_rules");
        assert_eq!(synced_mr.tech_level_cap, 2);
        assert!(synced_mr.reveal_on_fire);
        assert!(synced_mr.passive_requires_sight);

        // Exercise BOTH canonical synced `mode_rules` AND explicit `header.world_rules` override
        // (with original `mode_rules` restored to tech_level_cap=3, reveal_on_fire=false, passive=false).
        let mut explicit_override_save = save.clone();
        explicit_override_save.replay.header.config.mode_rules = Some(custom_mode.rules());
        explicit_override_save.replay.header.world_rules = Some(SavedWorldRules {
            max_tech_level: 2,
            reveal_on_fire: true,
            passive_requires_sight: true,
        });

        for candidate in [save, explicit_override_save] {
            let decoded_save = MatchSave::from_bytes(&candidate.to_bytes().unwrap()).unwrap();
            let restored = decoded_save
                .restore_world_with_mode_and_hooks(
                    Some(map.clone()),
                    Some(Arc::clone(&reg)),
                    Some(custom_mode.clone()),
                    None,
                )
                .expect("restore with typed header rules and custom mode");
            assert_eq!(restored.checksums(), end_cs);
            assert_eq!(restored.max_tech_level(), 2);
            assert!(restored.reveal_on_fire());
            assert!(restored.passive_requires_sight());

            let rep = verify_replay_with_assets_mode_and_hooks(
                &decoded_save.replay,
                Some(map.clone()),
                Some(Arc::clone(&reg)),
                Some(custom_mode.clone()),
                None,
            )
            .expect("verify replay with mode & world_rules");
            assert!(rep.passed, "desync on total_ticks={total_ticks}: {rep:?}");

            let mut player = ReplayPlayer::with_assets_and_mode(
                decoded_save.replay,
                Some(map.clone()),
                Some(Arc::clone(&reg)),
                Some(custom_mode.clone()),
            )
            .expect("ReplayPlayer with mode & world_rules");
            assert_eq!(player.world().checksums(), tick0_cs);
            player.seek(Tick(total_ticks)).unwrap();
            assert_eq!(player.world().checksums(), end_cs);
            player.restart().unwrap();
            assert_eq!(player.world().checksums(), tick0_cs);
            player.seek(Tick(total_ticks)).unwrap();
            assert_eq!(player.world().checksums(), end_cs);
        }
    }

    // 2. When runtime world rules match resolved `config.mode_rules`, `header.world_rules` is emitted as `None`.
    let mut default_rules_cfg = MatchConfig::default_skirmish(110, "default_rules");
    default_rules_cfg.mode_rules = Some(ModeRules {
        tech_level_cap: 2,
        reveal_on_fire: true,
        passive_requires_sight: true,
        ..ModeRules::default()
    });
    let default_world = SimWorld::new(default_rules_cfg.clone()).unwrap();
    let default_rec = ReplayRecorder::with_defaults(
        default_rules_cfg,
        default_world.map().content_hash(),
        default_world.registry().content_hash,
    );
    let default_save = MatchSave::capture("matching_rules", &default_rec, &default_world);
    assert_eq!(default_save.replay.header.world_rules, None);

    // 3. Duplicate save mirror conflicts must be rejected on both write and raw decode.
    let (_w, _r, base_save) = make_minimal_v1_world_and_save(111, 2);
    let mut conflict_shared = base_save.clone();
    conflict_shared.shared_control = !conflict_shared.replay.header.config.shared_control;
    assert!(conflict_shared.to_bytes().is_err());
    assert!(
        MatchSave::from_bytes(&seal_envelope(
            SAVE_MAGIC,
            &postcard::to_stdvec(&conflict_shared).unwrap()
        ))
        .is_err()
    );

    let mut conflict_start = base_save.clone();
    conflict_start.starting_units = StartingUnitsPreset::SmallArmy;
    assert!(conflict_start.to_bytes().is_err());

    let mut conflict_revealed = base_save.clone();
    conflict_revealed.revealed_map = !conflict_revealed.replay.header.config.revealed_map;
    assert!(conflict_revealed.to_bytes().is_err());

    // mode_rules.is_sandbox == true && save.is_sandbox == false is rejected,
    // while mode_rules.is_sandbox == false && save.is_sandbox == true (edit_sandbox_copy) is allowed.
    let mut sandbox_conflict = base_save.clone();
    sandbox_conflict.replay.header.config.mode_rules = Some(ModeRules {
        is_sandbox: true,
        ..ModeRules::default()
    });
    sandbox_conflict.is_sandbox = false;
    assert!(sandbox_conflict.to_bytes().is_err());

    let mut sandbox_copy = base_save;
    sandbox_copy.replay.header.config.mode_rules = Some(ModeRules {
        is_sandbox: false,
        ..ModeRules::default()
    });
    sandbox_copy.is_sandbox = true;
    assert!(sandbox_copy.to_bytes().is_ok());
}

#[test]
#[allow(clippy::too_many_lines)]
fn hot_reload_current_only() {
    use rw_net::replay::{REPLAY_MAGIC, ReplayRecorder, verify_replay_with_assets};
    use rw_sim::{MapData, SimWorld, default_cyberpunk_registry};
    use rw_types::{BakedRegistry, MatchConfig, ModManifestMeta, UnitTypeId};
    use std::sync::Arc;

    // Build a 121-unit registry with mixed explicit `Some(...)` and `None` optional fields on a normal test thread.
    let base = default_cyberpunk_registry();
    let template = base.units[0].clone();
    let make_121_reg = |mod_hash_byte: u8, hp_offset: i32| -> BakedRegistry {
        let mut units = Vec::with_capacity(121);
        for i in 0_u16..121 {
            let mut u = template.clone();
            u.id = UnitTypeId(i + 1);
            u.code_name = format!("core:unit_{i:03}");
            u.display_name = format!("Unit {i}");
            u.max_hp = 200 + hp_offset + i32::from(i);
            u.weapons.clear();
            u.traits.turrets.clear();
            u.abilities.clear();
            u.traits.turn_rate_deg_per_tick = if i % 2 == 0 { None } else { Some(4.5) };
            u.traits.speed_scale_pct = if i % 3 == 0 { None } else { Some(110) };
            units.push(u);
        }
        BakedRegistry::bake(
            vec![ModManifestMeta {
                mod_id: String::from("core"),
                version: String::from("0.1.0"),
                content_hash: [mod_hash_byte; 32],
            }],
            units,
            Vec::new(),
            Vec::new(),
        )
        .expect("bake 121-unit registry")
    };

    let reg0 = make_121_reg(0x10, 0);
    let reg1 = make_121_reg(0x20, 50);
    let reg2 = make_121_reg(0x30, 100);
    let reg3 = make_121_reg(0x40, 150);

    let map = MapData::flat_industrial(32, 32).with_name("hot_reload_121");
    let cfg = MatchConfig::default_skirmish(112, "hot_reload_121");
    let mut world = SimWorld::with_world(
        map.clone(),
        Arc::new(reg0.clone()),
        cfg.seed,
        2,
        cfg.clone(),
    );
    let mut rec = ReplayRecorder::new(
        cfg,
        map.content_hash(),
        reg0.content_hash,
        vec![(String::from("core"), [0x10; 32])],
        60,
    );
    rec.record_checkpoint(world.checksums());

    let _ = world.step(&[]);
    rec.record_tick(Tick(0), &[], None);

    // Same-tick double swap on Tick(1): reg1 -> reg2, then another swap on Tick(3): reg3.
    world.swap_registry(Arc::new(reg1.clone()));
    rec.record_registry_transition(Tick(1), &reg0, &reg1);
    world.swap_registry(Arc::new(reg2.clone()));
    rec.record_registry_transition(Tick(1), &reg1, &reg2);
    let _ = world.step(&[]);
    rec.record_tick(Tick(1), &[], Some(world.checksums()));
    let _ = world.step(&[]);
    rec.record_tick(Tick(2), &[], None);

    world.swap_registry(Arc::new(reg3.clone()));
    rec.record_registry_transition(Tick(3), &reg2, &reg3);
    let _ = world.step(&[]);
    rec.record_tick(Tick(3), &[], Some(world.checksums()));

    let save = MatchSave::capture("hot_reload_121", &rec, &world);
    assert_eq!(save.replay.registry_transitions.len(), 3);
    assert!(save.replay.initial_registry.is_some());
    assert_eq!(save.replay.header.mod_registry_hash, reg3.content_hash);
    assert_eq!(
        save.replay.header.mod_hashes,
        vec![(String::from("core"), [0x40; 32])]
    );

    // Round-trip, verify, restore, continue, and resave cleanly.
    let decoded_r = ReplayFile::from_bytes(&save.replay.to_bytes().unwrap()).unwrap();
    let report =
        verify_replay_with_assets(&decoded_r, Some(map.clone()), Some(Arc::new(reg3.clone())))
            .expect("verify 121-unit hot-reload replay");
    assert!(report.passed, "{report:?}");

    let decoded_s = MatchSave::from_bytes(&save.to_bytes().unwrap()).unwrap();
    let mut restored = decoded_s
        .restore_world(Some(map.clone()), Some(Arc::new(reg3.clone())))
        .expect("restore 121-unit hot-reload save");
    assert_eq!(restored.checksums(), world.checksums());
    assert_eq!(restored.registry().units.len(), 121);
    assert_eq!(restored.registry().units[0].max_hp, 350);

    let mut resumed_rec = decoded_s.resume_recorder(&restored).unwrap();
    let _ = restored.step(&[]);
    resumed_rec.record_tick(Tick(4), &[], Some(restored.checksums()));
    let resaved = MatchSave::capture("hot_reload_resaved", &resumed_rec, &restored);
    let resaved_dec = MatchSave::from_bytes(&resaved.to_bytes().unwrap()).unwrap();
    let restored2 = resaved_dec
        .restore_world(Some(map.clone()), Some(Arc::new(reg3)))
        .unwrap();
    assert_eq!(restored2.checksums(), restored.checksums());

    // Tamper independently with initial, middle, and final registries/hashes (with valid BLAKE3 footer).
    let mut bad_initial = decoded_r.clone();
    bad_initial.initial_registry.as_mut().unwrap().content_hash[0] ^= 0xFF;
    assert!(bad_initial.to_bytes().is_err());
    assert!(
        ReplayFile::from_bytes(&seal_envelope(
            REPLAY_MAGIC,
            &postcard::to_stdvec(&bad_initial).unwrap()
        ))
        .is_err()
    );

    let mut bad_middle = decoded_r.clone();
    bad_middle.registry_transitions[1].1.sim_tick_hz = 30;
    recompute_registry_digest(&mut bad_middle.registry_transitions[1].1);
    assert!(bad_middle.to_bytes().is_err());
    assert!(
        ReplayFile::from_bytes(&seal_envelope(
            REPLAY_MAGIC,
            &postcard::to_stdvec(&bad_middle).unwrap()
        ))
        .is_err()
    );

    let mut bad_final_hash = decoded_r.clone();
    bad_final_hash.header.mod_registry_hash[0] ^= 0x01;
    assert!(bad_final_hash.to_bytes().is_err());
    assert!(
        ReplayFile::from_bytes(&seal_envelope(
            REPLAY_MAGIC,
            &postcard::to_stdvec(&bad_final_hash).unwrap()
        ))
        .is_err()
    );

    let mut bad_final_mods = decoded_r;
    bad_final_mods.header.mod_hashes[0].1[0] ^= 0x01;
    assert!(bad_final_mods.to_bytes().is_err());
    assert!(
        ReplayFile::from_bytes(&seal_envelope(
            REPLAY_MAGIC,
            &postcard::to_stdvec(&bad_final_mods).unwrap()
        ))
        .is_err()
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn phase3_high2_hot_reload_requires_initial_registry() {
    use rw_net::replay::{REPLAY_MAGIC, ReplayRecorder, SAVE_MAGIC, verify_replay_with_assets};
    use rw_sim::{MapData, SimWorld, default_cyberpunk_registry};
    use rw_types::{BakedRegistry, MatchConfig};
    use std::sync::Arc;

    let reg1 = default_cyberpunk_registry();
    let mut reg2_units = reg1.units.clone();
    reg2_units[0].traits.turn_rate_deg_per_tick = Some(3.25);
    let reg2 = BakedRegistry::bake(
        reg1.mods.clone(),
        reg2_units,
        reg1.weapons.clone(),
        reg1.abilities.clone(),
    )
    .expect("bake reg2");

    let map = MapData::flat_industrial(32, 32).with_name("phase3_high2_map");
    let cfg = MatchConfig::default_skirmish(702, "phase3_high2_map");
    let mut world = SimWorld::with_world(
        map.clone(),
        Arc::new(reg1.clone()),
        cfg.seed,
        2,
        cfg.clone(),
    );
    let mut rec = ReplayRecorder::with_defaults(cfg.clone(), map.content_hash(), reg1.content_hash);
    rec.record_checkpoint(world.checksums());
    for t in 0_u64..4 {
        if t == 2 {
            world.swap_registry(Arc::new(reg2.clone()));
            rec.record_registry_transition(Tick(2), &reg1, &reg2);
        }
        let _ = world.step(&[]);
        rec.record_tick(Tick(t), &[], Some(world.checksums()));
    }
    let valid_save = MatchSave::capture("high2_valid", &rec, &world);
    let valid_replay = valid_save.replay.clone();
    assert!(valid_replay.initial_registry.is_some());
    assert!(
        verify_replay_with_assets(
            &valid_replay,
            Some(map.clone()),
            Some(Arc::new(reg2.clone()))
        )
        .unwrap()
        .passed
    );

    // Clearing `initial_registry` while keeping a tick-2 transition must fail write, read, and verify.
    let mut unspecified_opening = valid_replay;
    unspecified_opening.initial_registry = None;
    assert!(matches!(
        unspecified_opening.to_bytes(),
        Err(NetError::InvalidFrame(_))
    ));
    let raw_replay = seal_envelope(
        REPLAY_MAGIC,
        &postcard::to_stdvec(&unspecified_opening).unwrap(),
    );
    assert!(matches!(
        ReplayFile::from_bytes(&raw_replay),
        Err(NetError::InvalidFrame(_))
    ));
    assert!(matches!(
        verify_replay_with_assets(
            &unspecified_opening,
            Some(map.clone()),
            Some(Arc::new(reg1.clone()))
        ),
        Err(NetError::InvalidFrame(_))
    ));

    let mut bad_save = valid_save;
    bad_save.replay.initial_registry = None;
    assert!(matches!(
        bad_save.to_bytes(),
        Err(NetError::InvalidFrame(_))
    ));
    let raw_save = seal_envelope(SAVE_MAGIC, &postcard::to_stdvec(&bad_save).unwrap());
    assert!(matches!(
        MatchSave::from_bytes(&raw_save),
        Err(NetError::InvalidFrame(_))
    ));

    // Valid tick-0 transition with explicit `initial_registry: Some(...)` remains accepted.
    let mut world0 = SimWorld::with_world(
        map.clone(),
        Arc::new(reg1.clone()),
        cfg.seed,
        2,
        cfg.clone(),
    );
    let mut tick0_recorder =
        ReplayRecorder::with_defaults(cfg, map.content_hash(), reg1.content_hash);
    world0.swap_registry(Arc::new(reg2.clone()));
    tick0_recorder.record_registry_transition(Tick(0), &reg1, &reg2);
    tick0_recorder.record_checkpoint(world0.checksums());
    let _ = world0.step(&[]);
    tick0_recorder.record_tick(Tick(0), &[], Some(world0.checksums()));
    let tick0_replay = tick0_recorder.finish(world0.checksums());
    let decoded_tick0 = ReplayFile::from_bytes(&tick0_replay.to_bytes().unwrap()).unwrap();
    assert!(
        verify_replay_with_assets(&decoded_tick0, Some(map), Some(Arc::new(reg2)))
            .unwrap()
            .passed
    );
}

#[test]
fn phase3_medium4_save_rejects_duplicate_ai_commander_player_id() {
    use rw_net::replay::SAVE_MAGIC;
    use rw_types::PlayerId;

    let (_world, _replay, base_save) = make_minimal_v1_world_and_save(704, 2);
    let dup_save = base_save.with_ai_commander_states(vec![
        (PlayerId(1), b"{}".to_vec()),
        (PlayerId(1), b"{}".to_vec()),
    ]);
    assert!(matches!(
        dup_save.to_bytes(),
        Err(NetError::InvalidFrame(_))
    ));
    let raw_dup = seal_envelope(SAVE_MAGIC, &postcard::to_stdvec(&dup_save).unwrap());
    assert!(matches!(
        MatchSave::from_bytes(&raw_dup),
        Err(NetError::InvalidFrame(_))
    ));
}

#[test]
fn phase3_medium6_save_rejects_expired_pending_commands_and_keeps_current_tick() {
    use rw_net::replay::{ReplayCommand, SAVE_MAGIC};
    use rw_types::TeamId;

    let (_world, _replay, save_tick4) = make_minimal_v1_world_and_save(706, 4);
    assert_eq!(save_tick4.replay.header.total_ticks, 4);
    assert_eq!(save_tick4.expected_checksum.tick, Tick(4));

    let order = ReplayCommand::SandboxGrantCredits {
        team: TeamId(0),
        delta: 50,
    };

    // Expired tick-2 order in a tick-4 save must fail both `to_bytes` and `from_bytes`.
    let expired = save_tick4.clone().with_pending_commands_and_fog(
        vec![(Tick(2), vec![order.clone()])],
        vec![(Tick(2), vec![false])],
    );
    assert!(matches!(expired.to_bytes(), Err(NetError::InvalidFrame(_))));
    let raw_expired = seal_envelope(SAVE_MAGIC, &postcard::to_stdvec(&expired).unwrap());
    assert!(matches!(
        MatchSave::from_bytes(&raw_expired),
        Err(NetError::InvalidFrame(_))
    ));

    // Order due exactly at the save tick (tick 4) succeeds and resumes cleanly with fog flag.
    let current = save_tick4.with_pending_commands_and_fog(
        vec![(Tick(4), vec![order.clone()])],
        vec![(Tick(4), vec![true])],
    );
    let bytes = current
        .to_bytes()
        .expect("tick-4 pending order must encode");
    let decoded = MatchSave::from_bytes(&bytes).expect("tick-4 pending order must decode");
    let (resumed, _) = decoded.resume_commands_with_fog();
    assert_eq!(resumed.get(&Tick(4)), Some(&vec![(order, true)]));
}

#[test]
fn phase3_low8_save_rejects_overlong_nested_replay_version_varint() {
    use rw_net::replay::SAVE_MAGIC;

    let (_world, _replay, save) = make_minimal_v1_world_and_save(708, 2);
    let valid_bytes = save.to_bytes().expect("encode valid save");
    let body = &valid_bytes[SAVE_MAGIC.len()..valid_bytes.len() - 32];

    // Advance past outer `version: u16` (1 byte), `save_name: String`, and `saved_at_unix_s: u64`.
    assert_eq!(body[0], 0x01);
    let (_, after_name) = postcard::take_from_bytes::<&str>(&body[1..]).unwrap();
    let (_, after_ts) = postcard::take_from_bytes::<u64>(after_name).unwrap();
    let nested_ver_offset = body.len() - after_ts.len();
    assert_eq!(
        body[nested_ver_offset], 0x01,
        "nested replay.header.version must start as canonical 0x01"
    );

    // Replace nested `0x01` with overlong LEB128 `[0x81, 0x00]` (still decodes as 1_u16) and reseal.
    let mut tampered_body = Vec::with_capacity(body.len() + 1);
    tampered_body.extend_from_slice(&body[..nested_ver_offset]);
    tampered_body.extend_from_slice(&[0x81, 0x00]);
    tampered_body.extend_from_slice(&body[nested_ver_offset + 1..]);
    let sealed = seal_envelope(SAVE_MAGIC, &tampered_body);

    assert!(
        matches!(
            MatchSave::from_bytes(&sealed),
            Err(NetError::InvalidFrame(_))
        ),
        "overlong varint encoding of nested ReplayHeader.version must be rejected"
    );
}

#[test]
fn phase3_low10_replay_rejects_empty_and_duplicate_tick_frames() {
    use rw_net::replay::{REPLAY_MAGIC, ReplayCommand, ReplayTickFrame, verify_replay};
    use rw_types::TeamId;

    let (_world, base_replay, _save) = make_minimal_v1_world_and_save(710, 4);
    let grant = ReplayCommand::SandboxGrantCredits {
        team: TeamId(0),
        delta: 25,
    };

    // 1. Two non-empty frames sharing Tick(1) violate strictly ascending sparse format.
    let mut dup_tick = base_replay.clone();
    dup_tick.frames = vec![
        ReplayTickFrame {
            tick: Tick(1),
            commands: vec![grant.clone()],
        },
        ReplayTickFrame {
            tick: Tick(1),
            commands: vec![grant],
        },
    ];
    assert!(matches!(
        dup_tick.to_bytes(),
        Err(NetError::InvalidFrame(_))
    ));
    let raw_dup = seal_envelope(REPLAY_MAGIC, &postcard::to_stdvec(&dup_tick).unwrap());
    assert!(matches!(
        ReplayFile::from_bytes(&raw_dup),
        Err(NetError::InvalidFrame(_))
    ));
    assert!(matches!(
        verify_replay(&dup_tick),
        Err(NetError::InvalidFrame(_))
    ));

    // 2. Empty frame within `total_ticks` is rejected.
    let mut empty_in_range = base_replay.clone();
    empty_in_range.frames = vec![ReplayTickFrame {
        tick: Tick(1),
        commands: Vec::new(),
    }];
    assert!(matches!(
        empty_in_range.to_bytes(),
        Err(NetError::InvalidFrame(_))
    ));
    let raw_empty_in = seal_envelope(REPLAY_MAGIC, &postcard::to_stdvec(&empty_in_range).unwrap());
    assert!(matches!(
        ReplayFile::from_bytes(&raw_empty_in),
        Err(NetError::InvalidFrame(_))
    ));
    assert!(matches!(
        verify_replay(&empty_in_range),
        Err(NetError::InvalidFrame(_))
    ));

    // 3. Empty frame past `total_ticks` (tick 500 in a 4-tick replay) is also rejected.
    let mut empty_past_end = base_replay;
    empty_past_end.frames = vec![ReplayTickFrame {
        tick: Tick(500),
        commands: Vec::new(),
    }];
    assert!(matches!(
        empty_past_end.to_bytes(),
        Err(NetError::InvalidFrame(_))
    ));
    let raw_empty_past =
        seal_envelope(REPLAY_MAGIC, &postcard::to_stdvec(&empty_past_end).unwrap());
    assert!(matches!(
        ReplayFile::from_bytes(&raw_empty_past),
        Err(NetError::InvalidFrame(_))
    ));
    assert!(matches!(
        verify_replay(&empty_past_end),
        Err(NetError::InvalidFrame(_))
    ));
}

#[test]
fn phase3_recheck_medium_d_split_pending_entries_enforce_aggregate_per_tick_limit() {
    use rw_net::replay::{MAX_REPLAY_COMMANDS_PER_FRAME, ReplayCommand, SAVE_MAGIC};
    use rw_types::TeamId;

    let (world, _replay, base_save) = make_minimal_v1_world_and_save(740, 4);
    assert_eq!(base_save.replay.header.total_ticks, 4);
    assert_eq!(base_save.expected_checksum.tick, Tick(4));

    let cmd = ReplayCommand::SandboxGrantCredits {
        team: TeamId(0),
        delta: 1,
    };

    // Split tick-4 entries summing to MAX_REPLAY_COMMANDS_PER_FRAME + 1 (16,384 + 1 = 16,385)
    // must fail to_bytes, independently sealed from_bytes, and resume_recorder.
    let over_save = base_save.clone().with_pending_commands_and_fog(
        vec![
            (Tick(4), vec![cmd.clone(); MAX_REPLAY_COMMANDS_PER_FRAME]),
            (Tick(4), vec![cmd.clone()]),
        ],
        vec![
            (Tick(4), vec![false; MAX_REPLAY_COMMANDS_PER_FRAME]),
            (Tick(4), vec![true]),
        ],
    );
    assert!(
        matches!(over_save.to_bytes(), Err(NetError::InvalidFrame(_))),
        "split tick-4 entries totaling 16,385 must fail to_bytes"
    );
    let raw_over = seal_envelope(SAVE_MAGIC, &postcard::to_stdvec(&over_save).unwrap());
    assert!(
        matches!(
            MatchSave::from_bytes(&raw_over),
            Err(NetError::InvalidFrame(_))
        ),
        "independently sealed split tick-4 entries totaling 16,385 must fail from_bytes"
    );
    assert!(
        matches!(
            over_save.resume_recorder(&world),
            Err(NetError::InvalidFrame(_))
        ),
        "split tick-4 entries totaling 16,385 must fail resume_recorder"
    );

    // Control: split tick-4 entries summing to exactly MAX_REPLAY_COMMANDS_PER_FRAME (16,383 + 1)
    // must pass to_bytes, from_bytes, and merge cleanly in resume_commands_with_fog.
    let exact_save = base_save.with_pending_commands_and_fog(
        vec![
            (
                Tick(4),
                vec![cmd.clone(); MAX_REPLAY_COMMANDS_PER_FRAME - 1],
            ),
            (Tick(4), vec![cmd]),
        ],
        vec![
            (Tick(4), vec![false; MAX_REPLAY_COMMANDS_PER_FRAME - 1]),
            (Tick(4), vec![true]),
        ],
    );
    let bytes = exact_save
        .to_bytes()
        .expect("split tick-4 entries totaling 16,384 must encode");
    let decoded =
        MatchSave::from_bytes(&bytes).expect("split tick-4 entries totaling 16,384 must decode");
    let (resumed, _) = decoded.resume_commands_with_fog();
    let merged = resumed.get(&Tick(4)).expect("merged tick-4 commands");
    assert_eq!(merged.len(), MAX_REPLAY_COMMANDS_PER_FRAME);
    assert!(
        merged[..MAX_REPLAY_COMMANDS_PER_FRAME - 1]
            .iter()
            .all(|(_, f)| !*f)
    );
    assert!(merged[MAX_REPLAY_COMMANDS_PER_FRAME - 1].1);
}

#[test]
#[allow(clippy::too_many_lines)]
fn phase3_final_high2_fog_admission_state_surrender_eligibility_and_spawns() {
    use rw_net::replay::{CommandAuthority, FogAdmissionState, ReplayCommand};
    use rw_sim::{SimCommand, SimWorld};
    use rw_types::{
        FogMode, MatchConfig, PlayerCommand, PlayerId, SandboxBrush, StampedCommand, TeamId, Tick,
        Vec2Fx,
    };

    let mut cfg = MatchConfig::default_skirmish(4242, "surrender_eligibility");
    cfg.game_mode = String::from("sandbox");
    cfg.mode_rules = Some(rw_types::ModeRules {
        is_sandbox: true,
        ..rw_types::ModeRules::default()
    });
    cfg.set_fog_mode(FogMode::Los);
    let mut world = SimWorld::new(cfg).expect("world");
    let tank = rw_sim::unit_ids::TANK;
    let _ = world.step(&[
        SimCommand::SandboxSpawnUnit {
            team: TeamId(0),
            owner: None,
            unit_type: tank,
            pos: Vec2Fx::from_ints(10, 10),
            count: 1,
        },
        SimCommand::SandboxSpawnUnit {
            team: TeamId(1),
            owner: None,
            unit_type: tank,
            pos: Vec2Fx::from_ints(55, 55),
            count: 1,
        },
    ]);
    let p1_tank = world
        .units()
        .dense_slice()
        .iter()
        .find(|u| u.owner == PlayerId(1))
        .expect("p1 tank")
        .id;

    let surrender_entry = ReplayCommand::Stamped(StampedCommand {
        tick: world.tick(),
        player: PlayerId(1),
        sequence: 10,
        command: PlayerCommand::Surrender,
    });
    let transfer_entry = ReplayCommand::SandboxSetTeam {
        unit: p1_tank,
        new_team: TeamId(0),
    };
    let destroy_entry = ReplayCommand::SandboxDestroyUnit { unit: p1_tank };

    // 1. Transfer or destroy of last unit makes P1 ineligible to surrender (both respect_fog=true & false),
    //    and MUST NOT mutate `CommandAuthority::conceded`!
    for (removal_entry, respect_fog) in [
        (&transfer_entry, true),
        (&transfer_entry, false),
        (&destroy_entry, true),
    ] {
        let mut auth = CommandAuthority::default();
        let mut fog = FogAdmissionState::new();
        let mut rem_cmd = removal_entry.to_sim_command();
        assert!(auth.admit_with_fog_state(&world, &mut fog, removal_entry, &mut rem_cmd, false));
        assert!(!fog.player_can_surrender(&world, PlayerId(1)));
        let mut surr_cmd = surrender_entry.to_sim_command();
        assert!(
            !auth.admit_with_fog_state(
                &world,
                &mut fog,
                &surrender_entry,
                &mut surr_cmd,
                respect_fog,
            ),
            "surrender after removing last unit must be rejected (respect_fog={respect_fog})"
        );
        assert!(
            !auth.conceded(PlayerId(1)),
            "rejected surrender must not mark player conceded"
        );
    }

    // 2. Transfer of last unit + same-tick spawn (`SandboxSpawnUnit` or `SandboxSpawnUnitOwned`)
    //    restores surrender eligibility!
    for spawn_entry in [
        ReplayCommand::SandboxSpawnUnit {
            team: TeamId(1),
            unit_type: tank,
            pos: Vec2Fx::from_ints(50, 55),
            count: 1,
        },
        ReplayCommand::SandboxSpawnUnitOwned {
            team: TeamId(1),
            owner: PlayerId(1),
            unit_type: tank,
            pos: Vec2Fx::from_ints(50, 55),
            count: 1,
        },
    ] {
        let mut auth = CommandAuthority::default();
        let mut fog = FogAdmissionState::new();
        let mut tr_cmd = transfer_entry.to_sim_command();
        assert!(auth.admit_with_fog_state(&world, &mut fog, &transfer_entry, &mut tr_cmd, false));
        assert!(!fog.player_can_surrender(&world, PlayerId(1)));
        let mut sp_cmd = spawn_entry.to_sim_command();
        assert!(auth.admit_with_fog_state(&world, &mut fog, &spawn_entry, &mut sp_cmd, false));
        assert!(fog.player_can_surrender(&world, PlayerId(1)));
        let mut surr_cmd = surrender_entry.to_sim_command();
        assert!(
            auth.admit_with_fog_state(&world, &mut fog, &surrender_entry, &mut surr_cmd, true,)
        );
        assert!(auth.conceded(PlayerId(1)));
        // Second same-tick surrender must be rejected.
        let mut surr_cmd2 = surrender_entry.to_sim_command();
        assert!(!auth.admit_with_fog_state(
            &world,
            &mut fog,
            &surrender_entry,
            &mut surr_cmd2,
            true,
        ));
    }

    // 3. Same-tick `SandboxBrush::Clone` before removing the original unit keeps P1 eligible.
    {
        let mut auth = CommandAuthority::default();
        let mut fog = FogAdmissionState::new();
        let clone_entry = ReplayCommand::SandboxBrush {
            pos: Vec2Fx::from_ints(55, 55),
            tool: SandboxBrush::Clone,
        };
        let mut cl_cmd = clone_entry.to_sim_command();
        assert!(auth.admit_with_fog_state(&world, &mut fog, &clone_entry, &mut cl_cmd, false));
        let mut tr_cmd = transfer_entry.to_sim_command();
        assert!(auth.admit_with_fog_state(&world, &mut fog, &transfer_entry, &mut tr_cmd, false));
        assert!(fog.player_can_surrender(&world, PlayerId(1)));
        let mut surr_cmd = surrender_entry.to_sim_command();
        assert!(
            auth.admit_with_fog_state(&world, &mut fog, &surrender_entry, &mut surr_cmd, true,)
        );
        assert!(auth.conceded(PlayerId(1)));
    }

    // 4. Transfer of one unit when a second unit remains keeps P1 eligible.
    let _ = world.step(&[SimCommand::SandboxSpawnUnit {
        team: TeamId(1),
        owner: None,
        unit_type: tank,
        pos: Vec2Fx::from_ints(55, 50),
        count: 1,
    }]);
    let mut auth = CommandAuthority::default();
    let mut fog = FogAdmissionState::new();
    let mut tr_cmd = transfer_entry.to_sim_command();
    assert!(auth.admit_with_fog_state(&world, &mut fog, &transfer_entry, &mut tr_cmd, false));
    assert!(fog.player_can_surrender(&world, PlayerId(1)));
    let surrender_entry2 = ReplayCommand::Stamped(StampedCommand {
        tick: Tick(world.tick().0),
        player: PlayerId(1),
        sequence: 11,
        command: PlayerCommand::Surrender,
    });
    let mut surr_cmd = surrender_entry2.to_sim_command();
    assert!(auth.admit_with_fog_state(&world, &mut fog, &surrender_entry2, &mut surr_cmd, true,));
    assert!(auth.conceded(PlayerId(1)));
}

#[test]
#[allow(clippy::too_many_lines)]
fn phase3_final_medium3_revoked_reveal_fog_tile_wreck_and_footprint_visibility() {
    use rw_net::replay::{FogAdmissionState, ReplayCommand};
    use rw_sim::fog::FogState;
    use rw_sim::{SimCommand, SimWorld};
    use rw_types::{FogMode, MatchConfig, TeamId, TilePos};

    // 1. Exact sign-off LOS check on an empty world: unexplored tile, enable reveal,
    //    project `SandboxRevealFog(false)`, assert `(reveal_all, explored, wreck_visible,
    //    footprint_explored)` matches applying `SandboxRevealFog(false)` (all `false`).
    {
        let mut cfg = MatchConfig::default_skirmish(4242, "v1_unit");
        cfg.set_fog_mode(FogMode::Los);
        let mut world = SimWorld::new(cfg).expect("world");
        let team = TeamId(0);
        let factory = rw_sim::unit_ids::LAND_FACTORY;
        let tile = TilePos::new(1, 1);
        let pos = world.map().tile_to_world_center(tile);
        let cmd = |enabled| ReplayCommand::SandboxRevealFog { team, enabled };
        let query = |fs: &FogAdmissionState, w: &SimWorld| {
            (
                fs.is_reveal_all(w, team),
                fs.tile_state(w, team, tile),
                fs.is_tile_explored(w, team, tile),
                fs.is_wreck_visible(w, team, pos),
                fs.is_placement_explored(w, team, factory, tile),
                fs.placement_fog(w, team, factory, tile),
            )
        };
        let fresh = FogAdmissionState::new();
        assert_eq!(
            query(&fresh, &world),
            (
                false,
                FogState::Unexplored,
                false,
                false,
                false,
                FogState::Unexplored,
            )
        );
        let _ = world.step(&[cmd(true).to_sim_command()]);
        assert_eq!(
            query(&fresh, &world),
            (true, FogState::Visible, true, true, true, FogState::Visible,)
        );

        let mut overlay = FogAdmissionState::new();
        overlay.record_admitted_command(&world, &cmd(false));
        let projected = query(&overlay, &world);
        let _ = world.step(&[cmd(false).to_sim_command()]);
        let actual = query(&fresh, &world);
        assert_eq!(
            actual,
            (
                false,
                FogState::Unexplored,
                false,
                false,
                false,
                FogState::Unexplored,
            )
        );
        assert_eq!(projected, actual);
    }

    // 2. LOS world with genuinely visible tile, genuinely explored-only tile (unit destroyed and
    //    LOS reset), unexplored tile, and straddling multi-tile footprint: revoking reveal must
    //    preserve true visibility/exploration while hiding unexplored/shrouded tiles, AND
    //    re-enabling reveal later on the same tick restores full visibility.
    {
        let mut cfg = MatchConfig::default_skirmish(4243, "v1_los_mixed");
        cfg.game_mode = String::from("sandbox");
        cfg.set_fog_mode(FogMode::Los);
        let mut world = SimWorld::new(cfg).expect("world");
        let team = TeamId(0);
        let tank = rw_sim::unit_ids::TANK;
        let factory = rw_sim::unit_ids::LAND_FACTORY;
        let visible_tile = TilePos::new(10, 10);
        let explored_tile = TilePos::new(40, 40);
        let unexplored_tile = TilePos::new(58, 58);

        let _ = world.step(&[
            SimCommand::SandboxSpawnUnit {
                team,
                owner: None,
                unit_type: tank,
                pos: world.map().tile_to_world_center(visible_tile),
                count: 1,
            },
            SimCommand::SandboxSpawnUnit {
                team,
                owner: None,
                unit_type: tank,
                pos: world.map().tile_to_world_center(explored_tile),
                count: 1,
            },
        ]);
        let temp_tank = world
            .units()
            .dense_slice()
            .iter()
            .find(|u| world.map().world_to_tile(u.pos) == explored_tile)
            .expect("temp tank")
            .id;
        let _ = world.step(&[SimCommand::SandboxDestroyUnit { unit: temp_tank }]);
        // Step past the first LOS refresh reset (`FIRST_LOS_RESET = 110`) so `explored_tile`
        // settles from `Visible` to `Explored`.
        for _ in 0..120 {
            world.step_tick();
        }
        assert_eq!(
            world.fog().tile_state(team, visible_tile),
            FogState::Visible
        );
        assert_eq!(
            world.fog().tile_state(team, explored_tile),
            FogState::Explored
        );
        assert_eq!(
            world.fog().tile_state(team, unexplored_tile),
            FogState::Unexplored
        );

        // Locate a multi-tile footprint straddling the vision boundary (anchor explored,
        // at least one footprint cell unexplored).
        let boundary_tile = (2_i32..60)
            .flat_map(|y| (2_i32..60).map(move |x| TilePos::new(x, y)))
            .find(|&t| {
                world.fog().tile_state(team, t) != FogState::Unexplored
                    && world.placement_fog(team, factory, t) == FogState::Unexplored
            })
            .expect("footprint boundary tile");

        // Enable full reveal, then project revocation on the next tick.
        let _ = world.step(&[SimCommand::SandboxRevealFog {
            team,
            enabled: true,
        }]);
        let mut overlay = FogAdmissionState::new();
        overlay.record_admitted_command(
            &world,
            &ReplayCommand::SandboxRevealFog {
                team,
                enabled: false,
            },
        );
        let probe = |fs: &FogAdmissionState, w: &SimWorld, tile: TilePos| {
            let pos = w.map().tile_to_world_center(tile);
            (
                fs.is_reveal_all(w, team),
                fs.tile_state(w, team, tile),
                fs.is_tile_explored(w, team, tile),
                fs.is_wreck_visible(w, team, pos),
                fs.is_placement_explored(w, team, factory, tile),
                fs.placement_fog(w, team, factory, tile),
            )
        };
        let proj_visible = probe(&overlay, &world, visible_tile);
        let proj_explored = probe(&overlay, &world, explored_tile);
        let proj_unexplored = probe(&overlay, &world, unexplored_tile);
        let proj_boundary = probe(&overlay, &world, boundary_tile);

        // Re-enabling reveal later on the same tick restores full visibility.
        let mut re_enabled = overlay.clone();
        re_enabled.record_admitted_command(
            &world,
            &ReplayCommand::SandboxRevealFog {
                team,
                enabled: true,
            },
        );
        assert_eq!(
            probe(&re_enabled, &world, unexplored_tile),
            (true, FogState::Visible, true, true, true, FogState::Visible,)
        );

        let _ = world.step(&[SimCommand::SandboxRevealFog {
            team,
            enabled: false,
        }]);
        let fresh = FogAdmissionState::new();
        assert_eq!(proj_visible, probe(&fresh, &world, visible_tile));
        assert_eq!(
            proj_visible,
            (
                false,
                FogState::Visible,
                true,
                true,
                true,
                FogState::Visible,
            )
        );
        assert_eq!(proj_explored, probe(&fresh, &world, explored_tile));
        assert_eq!(
            proj_explored,
            (
                false,
                FogState::Explored,
                true,
                false,
                true,
                FogState::Explored,
            )
        );
        assert_eq!(proj_unexplored, probe(&fresh, &world, unexplored_tile));
        assert_eq!(
            proj_unexplored,
            (
                false,
                FogState::Unexplored,
                false,
                false,
                false,
                FogState::Unexplored,
            )
        );
        assert_eq!(proj_boundary, probe(&fresh, &world, boundary_tile));
        assert!(!proj_boundary.4);
        assert_eq!(proj_boundary.5, FogState::Unexplored);
    }

    // 3. `FogMode::Regular` revocation retains visibility on explored tiles while hiding unexplored tiles.
    {
        let mut cfg = MatchConfig::default_skirmish(4244, "v1_regular_revoke");
        cfg.game_mode = String::from("sandbox");
        cfg.set_fog_mode(FogMode::Regular);
        let mut world = SimWorld::new(cfg).expect("world");
        let team = TeamId(0);
        let tank = rw_sim::unit_ids::TANK;
        let factory = rw_sim::unit_ids::LAND_FACTORY;
        let explored_tile = TilePos::new(20, 20);
        let unexplored_tile = TilePos::new(58, 58);

        let _ = world.step(&[SimCommand::SandboxSpawnUnit {
            team,
            owner: None,
            unit_type: tank,
            pos: world.map().tile_to_world_center(explored_tile),
            count: 1,
        }]);
        let unit_id = world.units().dense_slice()[0].id;
        let _ = world.step(&[SimCommand::SandboxDestroyUnit { unit: unit_id }]);
        let _ = world.step(&[SimCommand::SandboxRevealFog {
            team,
            enabled: true,
        }]);

        let mut overlay = FogAdmissionState::new();
        overlay.record_admitted_command(
            &world,
            &ReplayCommand::SandboxRevealFog {
                team,
                enabled: false,
            },
        );
        let proj_exp = (
            overlay.tile_state(&world, team, explored_tile),
            overlay.is_wreck_visible(
                &world,
                team,
                world.map().tile_to_world_center(explored_tile),
            ),
            overlay.is_placement_explored(&world, team, factory, explored_tile),
        );
        let proj_unexp = (
            overlay.tile_state(&world, team, unexplored_tile),
            overlay.is_wreck_visible(
                &world,
                team,
                world.map().tile_to_world_center(unexplored_tile),
            ),
            overlay.is_placement_explored(&world, team, factory, unexplored_tile),
        );
        let _ = world.step(&[SimCommand::SandboxRevealFog {
            team,
            enabled: false,
        }]);
        let fresh = FogAdmissionState::new();
        assert_eq!(proj_exp, (FogState::Visible, true, true));
        assert_eq!(
            proj_exp,
            (
                fresh.tile_state(&world, team, explored_tile),
                fresh.is_wreck_visible(
                    &world,
                    team,
                    world.map().tile_to_world_center(explored_tile)
                ),
                fresh.is_placement_explored(&world, team, factory, explored_tile),
            )
        );
        assert_eq!(proj_unexp, (FogState::Unexplored, false, false));
        assert_eq!(
            proj_unexp,
            (
                fresh.tile_state(&world, team, unexplored_tile),
                fresh.is_wreck_visible(
                    &world,
                    team,
                    world.map().tile_to_world_center(unexplored_tile)
                ),
                fresh.is_placement_explored(&world, team, factory, unexplored_tile),
            )
        );
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn phase3_r2_medium2_projected_spawns_tracked_through_removals_and_transfers() {
    use rw_net::replay::{CommandAuthority, FogAdmissionState, ReplayCommand};
    use rw_sim::{SimCommand, SimWorld};
    use rw_types::{
        Fixed, FogMode, MatchConfig, PlayerCommand, PlayerId, SandboxBrush, StampedCommand, TeamId,
        Vec2Fx,
    };

    let mut cfg = MatchConfig::default_skirmish(4242, "projected_spawns_r2");
    cfg.game_mode = String::from("sandbox");
    cfg.mode_rules = Some(rw_types::ModeRules {
        is_sandbox: true,
        ..rw_types::ModeRules::default()
    });
    cfg.set_fog_mode(FogMode::Los);
    let mut world = SimWorld::new(cfg).expect("world");
    let tank = rw_sim::unit_ids::TANK;
    let _ = world.step(&[
        SimCommand::SandboxSpawnUnit {
            team: TeamId(0),
            owner: None,
            unit_type: tank,
            pos: Vec2Fx::from_ints(10, 10),
            count: 1,
        },
        SimCommand::SandboxSpawnUnit {
            team: TeamId(1),
            owner: None,
            unit_type: tank,
            pos: Vec2Fx::from_ints(55, 55),
            count: 1,
        },
    ]);
    let p1_tank = world
        .units()
        .dense_slice()
        .iter()
        .find(|u| u.owner == PlayerId(1))
        .expect("p1 tank")
        .id;
    let surrender_p1 = ReplayCommand::Stamped(StampedCommand {
        tick: world.tick(),
        player: PlayerId(1),
        sequence: 20,
        command: PlayerCommand::Surrender,
    });

    // 1. Clone P1 tank at (55,55), then delete/kill/transfer area radius 6 at (55,55):
    //    both the original tank and the projected clone at (56,55) are removed/transferred,
    //    so P1 surrender MUST be rejected!
    for area_cmd in [
        ReplayCommand::SandboxDeleteAt {
            pos: Vec2Fx::from_ints(55, 55),
            radius: Fixed::from_int(6),
        },
        ReplayCommand::SandboxKillAt {
            pos: Vec2Fx::from_ints(55, 55),
            radius: Fixed::from_int(6),
        },
        ReplayCommand::SandboxSetUnitTeamAt {
            pos: Vec2Fx::from_ints(55, 55),
            radius: Fixed::from_int(6),
            new_team: TeamId(0),
        },
    ] {
        let mut auth = CommandAuthority::default();
        let mut fog = FogAdmissionState::new();
        let clone_cmd = ReplayCommand::SandboxCloneAt {
            pos: Vec2Fx::from_ints(55, 55),
            count: 1,
        };
        let mut sc1 = clone_cmd.to_sim_command();
        assert!(auth.admit_with_fog_state(&world, &mut fog, &clone_cmd, &mut sc1, false));
        let mut sc2 = area_cmd.to_sim_command();
        assert!(auth.admit_with_fog_state(&world, &mut fog, &area_cmd, &mut sc2, false));
        assert!(
            !fog.player_can_surrender(&world, PlayerId(1)),
            "P1 must be ineligible after clone + {area_cmd:?}"
        );
        let mut surr_sc = surrender_p1.to_sim_command();
        assert!(
            !auth.admit_with_fog_state(&world, &mut fog, &surrender_p1, &mut surr_sc, true),
            "fog-checked P1 surrender must be rejected after clone + {area_cmd:?}"
        );
        assert!(!auth.conceded(PlayerId(1)));
    }

    // 2. Positive control: clone P1 tank at (55,55), transfer ONLY the original tank to team 0 ->
    //    the projected clone at (56,55) survives, so fog-checked P1 surrender MUST be accepted!
    {
        let mut auth = CommandAuthority::default();
        let mut fog = FogAdmissionState::new();
        let clone_cmd = ReplayCommand::SandboxCloneAt {
            pos: Vec2Fx::from_ints(55, 55),
            count: 1,
        };
        let transfer_orig = ReplayCommand::SandboxSetTeam {
            unit: p1_tank,
            new_team: TeamId(0),
        };
        let mut sc1 = clone_cmd.to_sim_command();
        assert!(auth.admit_with_fog_state(&world, &mut fog, &clone_cmd, &mut sc1, false));
        let mut sc2 = transfer_orig.to_sim_command();
        assert!(auth.admit_with_fog_state(&world, &mut fog, &transfer_orig, &mut sc2, false));
        assert!(fog.player_can_surrender(&world, PlayerId(1)));
        let mut surr_sc = surrender_p1.to_sim_command();
        assert!(auth.admit_with_fog_state(&world, &mut fog, &surrender_p1, &mut surr_sc, true));
        assert!(auth.conceded(PlayerId(1)));
    }

    // 3. `SandboxBrush::Clone` followed by `SandboxBrush::Delete` / `SandboxBrush::Kill` at the
    //    same center removes all 50 brush clones and the original tank -> P1 ineligible!
    for brush_remove in [SandboxBrush::Delete, SandboxBrush::Kill] {
        let mut auth = CommandAuthority::default();
        let mut fog = FogAdmissionState::new();
        let brush_clone = ReplayCommand::SandboxBrush {
            pos: Vec2Fx::from_ints(55, 55),
            tool: SandboxBrush::Clone,
        };
        let brush_del = ReplayCommand::SandboxBrush {
            pos: Vec2Fx::from_ints(55, 55),
            tool: brush_remove,
        };
        let mut sc1 = brush_clone.to_sim_command();
        assert!(auth.admit_with_fog_state(&world, &mut fog, &brush_clone, &mut sc1, false));
        let mut sc2 = brush_del.to_sim_command();
        assert!(auth.admit_with_fog_state(&world, &mut fog, &brush_del, &mut sc2, false));
        assert!(!fog.player_can_surrender(&world, PlayerId(1)));
    }

    // 4. Cloning an earlier projected spawn (`SandboxSpawnUnit` -> `SandboxCloneAt`) tracks the
    //    cloned spawn at its offset position: deleting only the first spawn leaves the clone
    //    eligible, and deleting the clone too makes P1 ineligible!
    {
        let mut auth = CommandAuthority::default();
        let mut fog = FogAdmissionState::new();
        let del_orig = ReplayCommand::SandboxDestroyUnit { unit: p1_tank };
        let spawn = ReplayCommand::SandboxSpawnUnit {
            team: TeamId(1),
            unit_type: tank,
            pos: Vec2Fx::from_ints(40, 40),
            count: 1,
        };
        let clone_spawn = ReplayCommand::SandboxCloneAt {
            pos: Vec2Fx::from_ints(40, 40),
            count: 1,
        };
        let del_first_only = ReplayCommand::SandboxDeleteAt {
            pos: Vec2Fx::from_ints(40, 40),
            radius: Fixed::from_ratio(1, 2),
        };
        let del_clone_too = ReplayCommand::SandboxDeleteAt {
            pos: Vec2Fx::from_ints(41, 40),
            radius: Fixed::from_ratio(1, 2),
        };
        for cmd in [&del_orig, &spawn, &clone_spawn, &del_first_only] {
            let mut sc = cmd.to_sim_command();
            assert!(auth.admit_with_fog_state(&world, &mut fog, cmd, &mut sc, false));
        }
        assert!(
            fog.player_can_surrender(&world, PlayerId(1)),
            "clone of projected spawn at (41,40) must survive deletion of radius 0.5 at (40,40)"
        );
        let mut sc = del_clone_too.to_sim_command();
        assert!(auth.admit_with_fog_state(&world, &mut fog, &del_clone_too, &mut sc, false));
        assert!(
            !fog.player_can_surrender(&world, PlayerId(1)),
            "deleting the cloned projected spawn at (41,40) must revoke surrender eligibility"
        );
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn phase3_r2_high3_enqueue_tick_save_continuation_and_second_enqueue_boundary() {
    use rw_net::replay::{MatchSave, ReplayCommand, ReplayRecorder, verify_replay_with_assets};
    use rw_sim::{MapData, SimCommand, SimWorld, default_cyberpunk_registry};
    use rw_types::{MatchConfig, PlayerCommand, PlayerId, StampedCommand, TeamId, Tick, Vec2Fx};
    use std::sync::Arc;

    let reg = Arc::new(default_cyberpunk_registry());
    let map = MapData::flat_industrial(64, 64).with_name("r2_high3_unit");
    let cfg = MatchConfig::default_skirmish(4242, "r2_high3_unit");

    // Case 1: Save at tick 1 right after queueing tick-5 command, reload, add a direct tick-1
    // command AND step to tick 9 -> tick-1 interior checkpoint MUST still verify strictly!
    //
    // Case 2: Save at tick 1 right after queueing tick-5 command A, reload, queue a SECOND
    // tick-1 command B before stepping to tick 9 -> Gen-2 save must still verify cleanly!
    for add_second_enqueue_at_tick1 in [false, true] {
        let mut w = SimWorld::with_world(map.clone(), Arc::clone(&reg), cfg.seed, 2, cfg.clone());
        let mut rec =
            ReplayRecorder::with_defaults(cfg.clone(), map.content_hash(), reg.content_hash);
        rec.record_checkpoint(w.checksums());

        let spawn0 = ReplayCommand::SandboxSpawnUnit {
            team: TeamId(0),
            unit_type: rw_sim::unit_ids::TANK,
            pos: Vec2Fx::from_ints(10, 10),
            count: 1,
        };
        let spawn1 = ReplayCommand::SandboxSpawnUnit {
            team: TeamId(1),
            unit_type: rw_sim::unit_ids::LAND_FACTORY,
            pos: Vec2Fx::from_ints(55, 55),
            count: 1,
        };
        let _ = w.step(&[spawn0.to_sim_command(), spawn1.to_sim_command()]);
        rec.record_tick(Tick(0), &[spawn0, spawn1], None);
        assert_eq!(w.tick(), Tick(1));

        let factory = w
            .units()
            .dense_slice()
            .iter()
            .find(|u| u.owner == PlayerId(1))
            .expect("p1 factory")
            .id;

        w.queue_command(StampedCommand {
            tick: Tick(5),
            player: PlayerId(1),
            sequence: 0,
            command: PlayerCommand::SellStructure { structure: factory },
        })
        .expect("queue sell at tick 1");

        let gen1 = MatchSave::capture("gen1_t1", &rec, &w);
        let gen1_decoded = MatchSave::from_bytes(&gen1.to_bytes().unwrap()).unwrap();
        let mut restored = gen1_decoded
            .restore_world(Some(map.clone()), Some(Arc::clone(&reg)))
            .expect("restore gen1");
        let mut rec2 = gen1_decoded
            .resume_recorder(&restored)
            .expect("resume_recorder");

        if add_second_enqueue_at_tick1 {
            let cmd_b = StampedCommand {
                tick: Tick(6),
                player: PlayerId(0),
                sequence: 1,
                command: PlayerCommand::SetShareOptOut { opt_out: true },
            };
            w.queue_command(cmd_b.clone()).unwrap();
            restored.queue_command(cmd_b).unwrap();
        }

        // Also include a direct command on tick 1 to verify direct commands are never dropped
        // when interior tick-1 EnqueuePending entries are projected during checkpoint verification.
        let direct_t1 = ReplayCommand::SandboxGrantCredits {
            team: TeamId(0),
            delta: 333,
        };
        for t in 1_u64..9 {
            let cmds: Vec<ReplayCommand> = if t == 1 {
                vec![direct_t1.clone()]
            } else {
                Vec::new()
            };
            let sim_cmds: Vec<SimCommand> =
                cmds.iter().map(ReplayCommand::to_sim_command).collect();
            let _ = w.step(&sim_cmds);
            let _ = restored.step(&sim_cmds);
            rec2.record_tick(Tick(t), &cmds, None);
            assert_eq!(w.checksums(), restored.checksums());
        }

        let gen2 = MatchSave::capture("gen2_t9", &rec2, &restored);
        let gen2_decoded = MatchSave::from_bytes(&gen2.to_bytes().unwrap()).unwrap();
        let report = verify_replay_with_assets(
            &gen2_decoded.replay,
            Some(map.clone()),
            Some(Arc::clone(&reg)),
        )
        .expect("verify gen2 replay");
        assert!(
            report.passed,
            "add_second={add_second_enqueue_at_tick1}: gen2 verify_replay failed: {report:?}"
        );
        assert_eq!(report.final_checksum, w.checksums());
        let restored2 = gen2_decoded
            .restore_world(Some(map.clone()), Some(Arc::clone(&reg)))
            .expect("restore gen2");
        assert_eq!(restored2.checksums(), w.checksums());
        assert_eq!(
            restored2.is_player_share_opt_out(PlayerId(0)),
            add_second_enqueue_at_tick1
        );
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn phase3_r3_high1_merge_queued_commands_preserves_tied_key_order_and_multiplicity() {
    use rw_net::replay::{MatchSave, ReplayCommand, ReplayRecorder, verify_replay_with_assets};
    use rw_sim::{MapData, SimWorld, default_cyberpunk_registry};
    use rw_types::{MatchConfig, PlayerCommand, PlayerId, StampedCommand, TeamId, Tick, Vec2Fx};
    use std::sync::Arc;

    let reg = Arc::new(default_cyberpunk_registry());
    let map = MapData::flat_industrial(64, 64).with_name("r3_high1_tied_enqueues");
    let cfg = MatchConfig::default_skirmish(4242, "r3_high1_tied_enqueues");

    let mut w = SimWorld::with_world(map.clone(), Arc::clone(&reg), cfg.seed, 2, cfg.clone());
    let mut rec = ReplayRecorder::with_defaults(cfg, map.content_hash(), reg.content_hash);
    rec.record_checkpoint(w.checksums());

    let spawn0 = ReplayCommand::SandboxSpawnUnit {
        team: TeamId(0),
        unit_type: rw_sim::unit_ids::TANK,
        pos: Vec2Fx::from_ints(10, 10),
        count: 1,
    };
    let spawn1 = ReplayCommand::SandboxSpawnUnit {
        team: TeamId(1),
        unit_type: rw_sim::unit_ids::LAND_FACTORY,
        pos: Vec2Fx::from_ints(55, 55),
        count: 1,
    };
    let _ = w.step(&[spawn0.to_sim_command(), spawn1.to_sim_command()]);
    rec.record_tick(Tick(0), &[spawn0, spawn1], None);
    assert_eq!(w.tick(), Tick(1));

    // Pre-queue `SetShareOptOut(true)` at tick 1 seq 0 directly in the world, then record a
    // scheduled `EnqueuePending` with the exact same `(tick=1, player=0, seq=0)` key (`false`)
    // plus a direct command on tick 1. Live execution applies `true` first, then `false`!
    let pre_queued = StampedCommand {
        tick: Tick(1),
        player: PlayerId(0),
        sequence: 0,
        command: PlayerCommand::SetShareOptOut { opt_out: true },
    };
    let scheduled = StampedCommand {
        tick: Tick(1),
        player: PlayerId(0),
        sequence: 0,
        command: PlayerCommand::SetShareOptOut { opt_out: false },
    };
    let direct_t1 = ReplayCommand::SandboxGrantCredits {
        team: TeamId(0),
        delta: 125,
    };

    w.queue_command(pre_queued.clone()).unwrap();
    // Simulate stepping tick 1 when the scheduled entry is admitted and recorded via `record_tick`.
    w.queue_command(scheduled.clone()).unwrap();
    let _ = w.step(&[direct_t1.to_sim_command()]);
    rec.record_tick(
        Tick(1),
        &[ReplayCommand::EnqueuePending(scheduled.clone()), direct_t1],
        None,
    );
    assert!(
        !w.is_player_share_opt_out(PlayerId(0)),
        "live world must apply pre-queued true first and scheduled false second"
    );

    // Also test duplicate identical tied enqueues on tick 2 (multiplicity = 2).
    let dup = StampedCommand {
        tick: Tick(2),
        player: PlayerId(0),
        sequence: 0,
        command: PlayerCommand::SetShareOptOut { opt_out: true },
    };
    w.queue_command(dup.clone()).unwrap();
    w.queue_command(dup.clone()).unwrap();
    let _ = w.step(&[]);
    rec.record_tick(Tick(2), &[ReplayCommand::EnqueuePending(dup)], None);

    for _ in 3..9 {
        let _ = w.step(&[]);
    }

    let save = MatchSave::capture("tied_enqueues", &rec, &w);
    let t1_cmds = &save
        .replay
        .frames
        .iter()
        .find(|f| f.tick == Tick(1))
        .expect("tick-1 frame")
        .commands;
    assert_eq!(
        &t1_cmds[..2],
        &[
            ReplayCommand::EnqueuePending(pre_queued),
            ReplayCommand::EnqueuePending(scheduled),
        ],
        "merged tick-1 frame must preserve exact world queued_command_log insertion order"
    );
    let t2_cmds = &save
        .replay
        .frames
        .iter()
        .find(|f| f.tick == Tick(2))
        .expect("tick-2 frame")
        .commands;
    assert_eq!(
        t2_cmds.len(),
        2,
        "merged tick-2 frame must preserve multiplicity 2 for duplicate enqueues"
    );

    let decoded = MatchSave::from_bytes(&save.to_bytes().unwrap()).unwrap();
    let report =
        verify_replay_with_assets(&decoded.replay, Some(map.clone()), Some(Arc::clone(&reg)))
            .expect("verify replay");
    assert!(report.passed, "tied enqueue replay must verify: {report:?}");
    assert_eq!(report.final_checksum, w.checksums());
    let restored = decoded
        .restore_world(Some(map), Some(reg))
        .expect("restore world");
    assert_eq!(restored.checksums(), w.checksums());
}

#[test]
#[allow(clippy::too_many_lines)]
fn phase3_r3_medium2_projected_spawn_handles_removal_transfer_aba_and_slot_reuse_tie_breaker() {
    use rw_net::replay::{CommandAuthority, FogAdmissionState, ReplayCommand};
    use rw_sim::{MapData, SimCommand, SimWorld, default_cyberpunk_registry};
    use rw_types::{
        Fixed, FogMode, MatchConfig, PlayerCommand, PlayerId, StampedCommand, TeamId, Tick, UnitId,
        Vec2Fx,
    };
    use std::sync::Arc;

    let reg = Arc::new(default_cyberpunk_registry());
    let map = MapData::flat_industrial(64, 64).with_name("r3_medium2_handles");
    let mut cfg = MatchConfig::default_skirmish(4242, "r3_medium2_handles");
    cfg.game_mode = String::from("sandbox");
    cfg.mode_rules = Some(rw_types::ModeRules {
        is_sandbox: true,
        ..rw_types::ModeRules::default()
    });
    cfg.set_fog_mode(FogMode::Los);

    let mut world = SimWorld::with_world(map, reg, cfg.seed, 2, cfg);
    let tank = rw_sim::unit_ids::TANK;
    let factory = rw_sim::unit_ids::LAND_FACTORY;
    let _ = world.step(&[
        SimCommand::SandboxSpawnUnit {
            team: TeamId(0),
            owner: None,
            unit_type: tank,
            pos: Vec2Fx::from_ints(10, 10),
            count: 1,
        },
        SimCommand::SandboxSpawnUnit {
            team: TeamId(1),
            owner: None,
            unit_type: tank,
            pos: Vec2Fx::from_ints(55, 55),
            count: 1,
        },
    ]);
    let p0_tank = world
        .units()
        .dense_slice()
        .iter()
        .find(|u| u.owner == PlayerId(0))
        .expect("p0 tank")
        .id;
    let p1_tank = world
        .units()
        .dense_slice()
        .iter()
        .find(|u| u.owner == PlayerId(1))
        .expect("p1 tank")
        .id;
    assert_eq!(p0_tank, UnitId::new(0, 1));
    assert_eq!(p1_tank, UnitId::new(1, 1));
    let expected_clone_id = UnitId::new(2, 1);

    let surrender_p1 = ReplayCommand::Stamped(StampedCommand {
        tick: world.tick(),
        player: PlayerId(1),
        sequence: 0,
        command: PlayerCommand::Surrender,
    });

    // 1. Clone P1 tank -> (2,1), transfer original (1,1) to P0, transfer clone (2,1) to P0 ->
    //    P1 has 0 units and fog-checked surrender MUST be rejected!
    {
        let mut auth = CommandAuthority::default();
        let mut fog = FogAdmissionState::new();
        for cmd in [
            ReplayCommand::SandboxCloneAt {
                pos: Vec2Fx::from_ints(55, 55),
                count: 1,
            },
            ReplayCommand::SandboxSetTeam {
                unit: p1_tank,
                new_team: TeamId(0),
            },
            ReplayCommand::SandboxSetTeam {
                unit: expected_clone_id,
                new_team: TeamId(0),
            },
        ] {
            let mut sc = cmd.to_sim_command();
            assert!(auth.admit_with_fog_state(&world, &mut fog, &cmd, &mut sc, false));
        }
        assert!(!fog.player_can_surrender(&world, PlayerId(1)));
        let mut surr_sc = surrender_p1.to_sim_command();
        assert!(!auth.admit_with_fog_state(&world, &mut fog, &surrender_p1, &mut surr_sc, true));
        assert!(!auth.conceded(PlayerId(1)));
    }

    // 2. Clone P1 tank -> (2,1), transfer original (1,1) to P0, destroy clone (2,1) by ID ->
    //    P1 has 0 units and fog-checked surrender MUST be rejected!
    {
        let mut auth = CommandAuthority::default();
        let mut fog = FogAdmissionState::new();
        for cmd in [
            ReplayCommand::SandboxCloneAt {
                pos: Vec2Fx::from_ints(55, 55),
                count: 1,
            },
            ReplayCommand::SandboxSetTeam {
                unit: p1_tank,
                new_team: TeamId(0),
            },
            ReplayCommand::SandboxDestroyUnit {
                unit: expected_clone_id,
            },
        ] {
            let mut sc = cmd.to_sim_command();
            assert!(auth.admit_with_fog_state(&world, &mut fog, &cmd, &mut sc, false));
        }
        assert!(!fog.player_can_surrender(&world, PlayerId(1)));
        let mut surr_sc = surrender_p1.to_sim_command();
        assert!(!auth.admit_with_fog_state(&world, &mut fog, &surrender_p1, &mut surr_sc, true));
        assert!(!auth.conceded(PlayerId(1)));
    }

    // 3. Slot-reuse nearest-unit tie-breaker: delete P0's tank (0,1) at (10,10), spawn P0 tank
    //    on top of P1's tank (1,1) at (55,55) (reuses slot 0 as (0,2)!), clone once at (55,55)
    //    ((0,2) < (1,1) wins the tie and clones a P0 tank to (56,55)!), delete radius 0.5 at
    //    (55,55) -> only P0's clone survives -> P1 has 0 units and surrender MUST be rejected!
    {
        let mut auth = CommandAuthority::default();
        let mut fog = FogAdmissionState::new();
        for cmd in [
            ReplayCommand::SandboxDeleteAt {
                pos: Vec2Fx::from_ints(10, 10),
                radius: Fixed::from_int(2),
            },
            ReplayCommand::SandboxSpawnUnit {
                team: TeamId(0),
                unit_type: tank,
                pos: Vec2Fx::from_ints(55, 55),
                count: 1,
            },
            ReplayCommand::SandboxCloneAt {
                pos: Vec2Fx::from_ints(55, 55),
                count: 1,
            },
            ReplayCommand::SandboxDeleteAt {
                pos: Vec2Fx::from_ints(55, 55),
                radius: Fixed::from_ratio(1, 2),
            },
        ] {
            let mut sc = cmd.to_sim_command();
            assert!(auth.admit_with_fog_state(&world, &mut fog, &cmd, &mut sc, false));
        }
        assert!(
            !fog.player_can_surrender(&world, PlayerId(1)),
            "reused slot (0,2) must win the equal-distance clone tie over (1,1)"
        );
        let mut surr_sc = surrender_p1.to_sim_command();
        assert!(!auth.admit_with_fog_state(&world, &mut fog, &surrender_p1, &mut surr_sc, true));
        assert!(!auth.conceded(PlayerId(1)));
        // Verify P0 still owns the surviving clone!
        assert!(fog.player_can_surrender(&world, PlayerId(0)));
    }

    // 4. Generational ABA protection on recycled slot + same-tick SellStructure by predicted ID:
    //    delete P0 (0,1) & P1 (1,1) -> free_slots = [0, 1] -> spawn P1 factory pops slot 1 as
    //    (1,2) -> stale `SandboxDestroyUnit(1,1)` must NOT remove (1,2) -> `SellStructure(1,2)`
    //    DOES remove (1,2) -> P1 loses surrender eligibility!
    {
        let mut auth = CommandAuthority::default();
        let mut fog = FogAdmissionState::new();
        for cmd in [
            ReplayCommand::SandboxDestroyUnit { unit: p0_tank },
            ReplayCommand::SandboxDestroyUnit { unit: p1_tank },
            ReplayCommand::SandboxSpawnUnit {
                team: TeamId(1),
                unit_type: factory,
                pos: Vec2Fx::from_ints(30, 30),
                count: 1,
            },
            ReplayCommand::SandboxDestroyUnit { unit: p1_tank },
        ] {
            let mut sc = cmd.to_sim_command();
            assert!(auth.admit_with_fog_state(&world, &mut fog, &cmd, &mut sc, false));
        }
        assert!(
            fog.player_can_surrender(&world, PlayerId(1)),
            "stale generation (1,1) must not destroy recycled handle (1,2)"
        );
        let sell_recycled = ReplayCommand::Stamped(StampedCommand {
            tick: Tick(1),
            player: PlayerId(1),
            sequence: 1,
            command: PlayerCommand::SellStructure {
                structure: UnitId::new(1, 2),
            },
        });
        let mut sc = sell_recycled.to_sim_command();
        assert!(auth.admit_with_fog_state(&world, &mut fog, &sell_recycled, &mut sc, true));
        assert!(
            !fog.player_can_surrender(&world, PlayerId(1)),
            "selling recycled projected structure (1,2) must revoke P1 surrender eligibility"
        );
    }
}
