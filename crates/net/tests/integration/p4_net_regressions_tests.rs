//! Pass 4 Wave 4.2A regression tests for `rw-net` (`P4NR-001`, `P4NR-002`, `P4NR-003`,
//! `P4NR-006`, `P4NR-008`, `P4NR-010`).

#![forbid(unsafe_code)]
#![allow(clippy::expect_used, clippy::unwrap_used, clippy::too_many_lines)]

use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use rw_net::NetError;
use rw_net::lan::{LobbyAnnouncement, decode_beacon, encode_beacon};
use rw_net::lockstep::{MAX_COMMAND_UNITS, MAX_COMMAND_WAYPOINTS};
use rw_net::nostr::{
    NostrKeypair, parse_lobby_announcement, parse_nat_signal, sign_lobby_announcement,
    sign_nat_signal,
};
use rw_net::replay::{
    CommandAuthority, FogAdmissionState, MAX_REPLAY_SANDBOX_SPAWN_COUNT, MAX_REPLAY_SANDBOX_SPAWNS,
    MatchSave, REPLAY_MAGIC, ReplayCommand, ReplayFile, ReplayPlayer, ReplayRecorder,
    ReplayTickFrame, SAVE_MAGIC, validate_replay_command_bounds, verify_replay,
};
use rw_sim::{MapData, SimCommand, SimWorld, default_cyberpunk_registry, unit_ids};
use rw_types::{
    BiomeKind, FogMode, Formation, MatchConfig, ModeRules, NatSignalEnvelope, NatSignalKind,
    OrderId, P2pMode, PlayerCommand, PlayerControl, PlayerId, PlayerSlot, ROOM_TICKET_VERSION,
    RoomTicket, RoutePolicy, SandboxBrush, StampedCommand, TeamId, Tick, UnitId, Vec2Fx,
};

fn seal_envelope(magic: [u8; 4], body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(magic.len() + body.len() + 32);
    out.extend_from_slice(&magic);
    out.extend_from_slice(body);
    out.extend_from_slice(blake3::hash(&out).as_bytes());
    out
}

fn encode_varint(mut value: usize, out: &mut Vec<u8>) {
    loop {
        let byte = u8::try_from(value & 0x7F).unwrap();
        value >>= 7;
        if value == 0 {
            out.push(byte);
            break;
        }
        out.push(byte | 0x80);
    }
}

fn make_sandbox_replay_and_save(seed: u64) -> (SimWorld, ReplayFile, MatchSave) {
    let mut cfg = MatchConfig::default_skirmish(seed, "p4nr_sandbox");
    cfg.mode_rules = Some(ModeRules {
        is_sandbox: true,
        ..ModeRules::default()
    });
    let mut world = SimWorld::new(cfg.clone()).unwrap();
    let mut rec = ReplayRecorder::with_defaults(
        cfg,
        world.map().content_hash(),
        world.registry().content_hash,
    );
    rec.record_checkpoint(world.checksums());
    for t in 0_u64..4 {
        let _ = world.step(&[]);
        rec.record_tick(Tick(t), &[], None);
    }
    let replay = rec.snapshot_replay(world.checksums());
    let save = MatchSave::capture("p4nr_save", &rec, &world);
    (world, replay, save)
}

/// `P4NR-001`: Sandbox entity-spawn amplification (`count > 256` or cumulative `> 16_384`,
/// including `SandboxBrush::Clone`) and oversized inner command `Vec`s (`> MAX_COMMAND_UNITS` /
/// `> MAX_COMMAND_WAYPOINTS`) must be rejected consistently by `validate_replay_command_bounds`,
/// structural validators, AND streaming postcard deserializers BEFORE allocating oversized `Vec`s.
#[test]
fn p4nr001_sandbox_spawn_amplification_and_inner_command_vec_bounds() {
    let (_world, base_replay, base_save) = make_sandbox_replay_and_save(40_001);

    // 1. Direct helper checks on per-command sandbox spawn cap (256) and cumulative budget (16_384).
    let mut budget = 0_usize;
    let max_ok = ReplayCommand::SandboxSpawnUnit {
        team: TeamId(0),
        unit_type: unit_ids::TANK,
        pos: Vec2Fx::from_ints(10, 10),
        count: MAX_REPLAY_SANDBOX_SPAWN_COUNT,
    };
    assert!(validate_replay_command_bounds(&max_ok, &mut budget).is_ok());
    assert_eq!(budget, usize::from(MAX_REPLAY_SANDBOX_SPAWN_COUNT));

    for oversized_spawn in [
        ReplayCommand::SandboxSpawnUnit {
            team: TeamId(0),
            unit_type: unit_ids::TANK,
            pos: Vec2Fx::from_ints(10, 10),
            count: MAX_REPLAY_SANDBOX_SPAWN_COUNT + 1,
        },
        ReplayCommand::SandboxSpawnUnitOwned {
            team: TeamId(0),
            owner: PlayerId(0),
            unit_type: unit_ids::TANK,
            pos: Vec2Fx::from_ints(10, 10),
            count: MAX_REPLAY_SANDBOX_SPAWN_COUNT + 1,
        },
        ReplayCommand::SandboxCloneAt {
            pos: Vec2Fx::from_ints(10, 10),
            count: MAX_REPLAY_SANDBOX_SPAWN_COUNT + 1,
        },
    ] {
        let mut b = 0_usize;
        assert!(
            matches!(
                validate_replay_command_bounds(&oversized_spawn, &mut b),
                Err(NetError::InvalidFrame(_))
            ),
            "per-command count > 256 must fail: {oversized_spawn:?}"
        );
    }

    // 2. Single massive spawn bomb (count = 65_535) rejected by to_bytes, from_bytes, verify_replay,
    //    ReplayPlayer::new, and MatchSave::restore_world.
    let mut bomb_replay = base_replay.clone();
    bomb_replay.frames = vec![ReplayTickFrame {
        tick: Tick(0),
        commands: vec![ReplayCommand::SandboxSpawnUnit {
            team: TeamId(0),
            unit_type: unit_ids::TANK,
            pos: Vec2Fx::from_ints(12, 12),
            count: u16::MAX,
        }],
    }];
    assert!(matches!(
        bomb_replay.to_bytes(),
        Err(NetError::InvalidFrame(_))
    ));
    let raw_bomb_rwr = seal_envelope(REPLAY_MAGIC, &postcard::to_stdvec(&bomb_replay).unwrap());
    assert!(matches!(
        ReplayFile::from_bytes(&raw_bomb_rwr),
        Err(NetError::InvalidFrame(_))
    ));
    assert!(matches!(
        verify_replay(&bomb_replay),
        Err(NetError::InvalidFrame(_))
    ));
    assert!(matches!(
        ReplayPlayer::new(bomb_replay),
        Err(NetError::InvalidFrame(_))
    ));

    // 3. Cumulative sandbox spawn amplification across frames (`65 * 256 = 16_640 > 16_384`)
    //    and `SandboxBrush::Clone` (`66 * 250 = 16_500 > 16_384`) rejected on write and read!
    let mut cum_replay = base_replay.clone();
    cum_replay.frames = (0_u64..4)
        .map(|t| ReplayTickFrame {
            tick: Tick(t),
            commands: vec![
                ReplayCommand::SandboxSpawnUnit {
                    team: TeamId(0),
                    unit_type: unit_ids::TANK,
                    pos: Vec2Fx::from_ints(10, 10),
                    count: MAX_REPLAY_SANDBOX_SPAWN_COUNT,
                };
                17 // 4 * 17 * 256 = 17_408 > MAX_REPLAY_SANDBOX_SPAWNS (16_384)
            ],
        })
        .collect();
    assert!(matches!(
        cum_replay.to_bytes(),
        Err(NetError::InvalidFrame(_))
    ));
    let raw_cum = seal_envelope(REPLAY_MAGIC, &postcard::to_stdvec(&cum_replay).unwrap());
    assert!(matches!(
        ReplayFile::from_bytes(&raw_cum),
        Err(NetError::InvalidFrame(_))
    ));

    let mut brush_bomb = base_replay.clone();
    brush_bomb.frames = vec![ReplayTickFrame {
        tick: Tick(0),
        commands: vec![
            ReplayCommand::SandboxBrush {
                pos: Vec2Fx::from_ints(10, 10),
                tool: SandboxBrush::Clone,
            };
            (MAX_REPLAY_SANDBOX_SPAWNS / 250) + 1 // 66 * 250 = 16_500 > 16_384
        ],
    }];
    assert!(matches!(
        brush_bomb.to_bytes(),
        Err(NetError::InvalidFrame(_))
    ));
    let raw_brush = seal_envelope(REPLAY_MAGIC, &postcard::to_stdvec(&brush_bomb).unwrap());
    assert!(matches!(
        ReplayFile::from_bytes(&raw_brush),
        Err(NetError::InvalidFrame(_))
    ));

    // 4. MatchSave split budget across `replay.frames` + `pending_commands` (> MAX_REPLAY_SANDBOX_SPAWNS)
    //    must be rejected on write, read, and restore_world!
    let mut split_save = base_save.clone();
    split_save.replay.frames = vec![ReplayTickFrame {
        tick: Tick(0),
        commands: vec![
            ReplayCommand::SandboxSpawnUnit {
                team: TeamId(0),
                unit_type: unit_ids::TANK,
                pos: Vec2Fx::from_ints(10, 10),
                count: MAX_REPLAY_SANDBOX_SPAWN_COUNT,
            };
            32 // 8_192 spawns in replay
        ],
    }];
    split_save = split_save.with_pending_commands(vec![(
        Tick(4),
        vec![
            ReplayCommand::SandboxSpawnUnit {
                team: TeamId(0),
                unit_type: unit_ids::TANK,
                pos: Vec2Fx::from_ints(10, 10),
                count: MAX_REPLAY_SANDBOX_SPAWN_COUNT,
            };
            33 // 8_448 spawns in pending -> combined 16_640 > 16_384
        ],
    )]);
    assert!(matches!(
        split_save.to_bytes(),
        Err(NetError::InvalidFrame(_))
    ));
    let raw_split_save = seal_envelope(SAVE_MAGIC, &postcard::to_stdvec(&split_save).unwrap());
    assert!(matches!(
        MatchSave::from_bytes(&raw_split_save),
        Err(NetError::InvalidFrame(_))
    ));
    assert!(matches!(
        split_save.restore_world(None, None),
        Err(NetError::InvalidFrame(_))
    ));

    // 5. Inner command Vec bounds enforced across ReplayCommand, Stamped, EnqueuePending,
    //    MatchSave::pending_commands, and MatchSave::world_pending_commands.
    let too_many_units = vec![UnitId::new(0, 1); MAX_COMMAND_UNITS + 1];
    let too_many_waypoints = vec![Vec2Fx::from_ints(5, 5); MAX_COMMAND_WAYPOINTS + 1];
    let oversized_cmds = [
        ReplayCommand::Stamped(StampedCommand {
            tick: Tick(0),
            player: PlayerId(0),
            sequence: 1,
            command: PlayerCommand::Move {
                order_id: OrderId(1),
                units: too_many_units.clone(),
                destination: Vec2Fx::from_ints(10, 10),
                policy: RoutePolicy::Direct,
                queued: false,
            },
        }),
        ReplayCommand::EnqueuePending(StampedCommand {
            tick: Tick(4),
            player: PlayerId(0),
            sequence: 2,
            command: PlayerCommand::RefineRoute {
                order_id: OrderId(1),
                units: vec![UnitId::new(0, 1)],
                waypoints: too_many_waypoints.clone(),
                policy: RoutePolicy::Direct,
            },
        }),
        ReplayCommand::MoveSquad {
            team: TeamId(0),
            order_id: OrderId(1),
            squad_id: None,
            units: too_many_units.clone(),
            destination: Vec2Fx::from_ints(10, 10),
            policy: RoutePolicy::Direct,
            formation: Formation::default(),
            queued: false,
        },
        ReplayCommand::RefineRoute {
            team: TeamId(0),
            order_id: OrderId(1),
            units: vec![UnitId::new(0, 1)],
            waypoints: too_many_waypoints,
            policy: RoutePolicy::Direct,
        },
        ReplayCommand::SetSubmerged {
            team: TeamId(0),
            units: too_many_units.clone(),
            submerged: true,
        },
    ];
    for bad_cmd in oversized_cmds {
        let mut r = base_replay.clone();
        r.frames = vec![ReplayTickFrame {
            tick: Tick(0),
            commands: vec![bad_cmd.clone()],
        }];
        assert!(matches!(r.to_bytes(), Err(NetError::InvalidFrame(_))));
        let raw = seal_envelope(REPLAY_MAGIC, &postcard::to_stdvec(&r).unwrap());
        assert!(matches!(
            ReplayFile::from_bytes(&raw),
            Err(NetError::InvalidFrame(_))
        ));

        let s = base_save
            .clone()
            .with_pending_commands(vec![(Tick(4), vec![bad_cmd])]);
        assert!(matches!(s.to_bytes(), Err(NetError::InvalidFrame(_))));
        let raw_s = seal_envelope(SAVE_MAGIC, &postcard::to_stdvec(&s).unwrap());
        assert!(matches!(
            MatchSave::from_bytes(&raw_s),
            Err(NetError::InvalidFrame(_))
        ));
    }

    let bad_world_pending = base_save
        .clone()
        .with_world_pending_commands(vec![StampedCommand {
            tick: Tick(4),
            player: PlayerId(0),
            sequence: 1,
            command: PlayerCommand::Stop {
                units: too_many_units,
            },
        }]);
    assert!(matches!(
        bad_world_pending.to_bytes(),
        Err(NetError::InvalidFrame(_))
    ));
    let raw_wp = seal_envelope(
        SAVE_MAGIC,
        &postcard::to_stdvec(&bad_world_pending).unwrap(),
    );
    assert!(matches!(
        MatchSave::from_bytes(&raw_wp),
        Err(NetError::InvalidFrame(_))
    ));

    // 6. Exact boundary values round-trip cleanly!
    let mut ok_replay = base_replay.clone();
    ok_replay.frames = vec![ReplayTickFrame {
        tick: Tick(0),
        commands: vec![
            ReplayCommand::SandboxSpawnUnit {
                team: TeamId(0),
                unit_type: unit_ids::TANK,
                pos: Vec2Fx::from_ints(10, 10),
                count: MAX_REPLAY_SANDBOX_SPAWN_COUNT,
            },
            ReplayCommand::Stamped(StampedCommand {
                tick: Tick(0),
                player: PlayerId(0),
                sequence: 1,
                command: PlayerCommand::RefineRoute {
                    order_id: OrderId(1),
                    units: vec![UnitId::new(0, 1); MAX_COMMAND_UNITS],
                    waypoints: vec![Vec2Fx::from_ints(4, 4); MAX_COMMAND_WAYPOINTS],
                    policy: RoutePolicy::Direct,
                },
            }),
        ],
    }];
    let ok_bytes = ok_replay.to_bytes().unwrap();
    assert_eq!(ReplayFile::from_bytes(&ok_bytes).unwrap(), ok_replay);

    // 7. Pre-allocation DoS guard proof:
    //    (a) When declared length `len > MAX_COMMAND_UNITS` fits within remaining bytes, postcard
    //        supplies `size_hint() == Some(len)` and `CheckingSeqVisitor` rejects IMMEDIATELY with
    //        `NetError::InvalidFrame` BEFORE allocating or deserializing even 1 element (even when
    //        the trailing bytes are invalid/truncated for the full element width!).
    //    (b) When `len` exceeds remaining bytes (`postcard` returns `size_hint() == None`),
    //        `CountingSeqAccess` still rejects with `NetError::InvalidFrame` immediately upon
    //        reaching element `MAX_COMMAND_UNITS + 1` BEFORE reading the rest of the payload!
    {
        // (a) `Stamped(Move { units: len = MAX_COMMAND_UNITS + 64 })` with only `len` dummy bytes
        //     (half of what 2-byte `UnitId`s would need): rejects via `size_hint()` BEFORE reading!
        let declared = MAX_COMMAND_UNITS + 64;
        let mut body = postcard::to_stdvec(&base_replay.header).unwrap();
        body.push(0); // tree_edits len = 0
        body.push(1); // frames len = 1
        body.push(0); // frame.tick = 0
        body.push(1); // frame.commands len = 1
        body.push(0); // ReplayCommand::Stamped discriminant = 0
        body.push(0); // StampedCommand.tick = 0
        body.push(0); // StampedCommand.player = 0
        body.push(1); // StampedCommand.sequence = 1
        body.push(0); // PlayerCommand::Move discriminant = 0
        body.push(1); // Move.order_id = 1
        encode_varint(declared, &mut body);
        body.resize(body.len() + declared, 0xFF); // invalid varint bytes; never even read!
        let sealed = seal_envelope(REPLAY_MAGIC, &body);
        assert!(
            matches!(
                ReplayFile::from_bytes(&sealed),
                Err(NetError::InvalidFrame(_))
            ),
            "oversized Stamped PlayerCommand::Move.units must reject on size_hint() BEFORE reading"
        );

        // (b) Huge declared length `10_000_000` with only `(MAX_COMMAND_UNITS + 4) * 2` valid
        //     2-byte UnitId(0, 0) elements (far short of 10M): `CountingSeqAccess` rejects with
        //     `NetError::InvalidFrame` at element `MAX_COMMAND_UNITS + 1`, never reaching EOF!
        let mut body_stream = postcard::to_stdvec(&base_replay.header).unwrap();
        body_stream.push(0); // tree_edits len = 0
        body_stream.push(1); // frames len = 1
        body_stream.push(0); // frame.tick = 0
        body_stream.push(1); // frame.commands len = 1
        body_stream.push(0); // ReplayCommand::Stamped
        body_stream.push(0); // tick = 0
        body_stream.push(0); // player = 0
        body_stream.push(1); // sequence = 1
        body_stream.push(0); // PlayerCommand::Move
        body_stream.push(1); // order_id = 1
        encode_varint(10_000_000, &mut body_stream);
        body_stream.resize(body_stream.len() + (MAX_COMMAND_UNITS + 4) * 2, 0x00);
        let sealed_stream = seal_envelope(REPLAY_MAGIC, &body_stream);
        assert!(
            matches!(
                ReplayFile::from_bytes(&sealed_stream),
                Err(NetError::InvalidFrame(_))
            ),
            "streaming CountingSeqAccess must reject at MAX_COMMAND_UNITS + 1 before EOF"
        );
    }
    {
        // Same pre-allocation proof for `MatchSave::world_pending_commands`:
        let mut template_save = base_save.clone();
        template_save.world_pending_commands = vec![StampedCommand {
            tick: Tick(4),
            player: PlayerId(0),
            sequence: 7,
            command: PlayerCommand::Stop {
                units: vec![UnitId::new(99, 77)],
            },
        }];
        let full_body = postcard::to_stdvec(&template_save).unwrap();
        let needle = postcard::to_stdvec(&template_save.world_pending_commands[0]).unwrap();
        let pos = full_body
            .windows(needle.len())
            .position(|w| w == needle.as_slice())
            .expect("locate world_pending_command bytes");
        // Prefix of Stop { units: [UnitId(99, 77)] }: tick(4), player(0), seq(7), variant Stop(3), units_len(1)
        let stop_units_len_offset = pos + 4;
        assert_eq!(full_body[stop_units_len_offset], 1);
        let declared = MAX_COMMAND_UNITS + 64;
        let mut truncated_body = full_body[..stop_units_len_offset].to_vec();
        encode_varint(declared, &mut truncated_body);
        truncated_body.resize(truncated_body.len() + declared, 0xFF);
        let sealed = seal_envelope(SAVE_MAGIC, &truncated_body);
        assert!(
            matches!(
                MatchSave::from_bytes(&sealed),
                Err(NetError::InvalidFrame(_))
            ),
            "oversized MatchSave::world_pending_commands inner vec must reject on size_hint() BEFORE reading"
        );
    }
}

/// `P4NR-002`: `FogAdmissionState::SandboxCycleAlliance` matches `SimWorld::cycle_alliance` by
/// ignoring unregistered AI actors / observers and disembarking cross-owner embarked cargo when
/// carrier and passenger teams diverge (`P3SC-014`).
#[test]
fn p4nr002_fog_admission_sandbox_cycle_alliance_parity_unregistered_ai_and_cargo_disembark() {
    let reg = Arc::new(default_cyberpunk_registry());
    let map = MapData::flat_industrial(64, 64);
    let mut cfg = MatchConfig::default_skirmish(40_002, "p4nr002");
    cfg.set_fog_mode(FogMode::Los);
    cfg.shared_control = true;
    cfg.mode_rules = Some(ModeRules {
        is_sandbox: true,
        ..ModeRules::default()
    });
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
            name: String::from("P1Ally"),
            control: PlayerControl::Human,
            color_index: 1,
        },
        PlayerSlot {
            id: PlayerId(2),
            team: TeamId(1),
            name: String::from("P2Hostile"),
            control: PlayerControl::Human,
            color_index: 2,
        },
        PlayerSlot {
            id: PlayerId(3),
            team: TeamId(0),
            name: String::from("P3Observer"),
            control: PlayerControl::Observer,
            color_index: 3,
        },
    ];

    let mut world = SimWorld::with_world(map, Arc::clone(&reg), cfg.seed, 2, cfg);

    // Spawn:
    // - P0 Dropship carrying P1 Tank (carrier owned by P0, passenger owned by ally P1)
    // - P1 Dropship carrying P0 Tank (carrier owned by ally P1, passenger owned by P0)
    // - Unregistered AI actor (PlayerId(9), TeamId(2)) unit to verify unregistered-actor no-op!
    let _ = world.step(&[
        SimCommand::SandboxSpawnUnit {
            team: TeamId(0),
            owner: Some(PlayerId(0)),
            unit_type: unit_ids::DROPSHIP,
            pos: Vec2Fx::from_ints(20, 20),
            count: 1,
        },
        SimCommand::SandboxSpawnUnit {
            team: TeamId(0),
            owner: Some(PlayerId(1)),
            unit_type: unit_ids::TANK,
            pos: Vec2Fx::from_ints(20, 20),
            count: 1,
        },
        SimCommand::SandboxSpawnUnit {
            team: TeamId(0),
            owner: Some(PlayerId(1)),
            unit_type: unit_ids::DROPSHIP,
            pos: Vec2Fx::from_ints(26, 20),
            count: 1,
        },
        SimCommand::SandboxSpawnUnit {
            team: TeamId(0),
            owner: Some(PlayerId(0)),
            unit_type: unit_ids::TANK,
            pos: Vec2Fx::from_ints(26, 20),
            count: 1,
        },
        SimCommand::SandboxSpawnUnit {
            team: TeamId(2),
            owner: Some(PlayerId(9)),
            unit_type: unit_ids::TANK,
            pos: Vec2Fx::from_ints(40, 40),
            count: 1,
        },
    ]);

    let mut p0_ship = None;
    let mut p1_pass = None;
    let mut p1_ship = None;
    let mut p0_pass = None;
    let mut unreg_unit = None;
    for u in world.units().dense_slice() {
        match (u.owner, u.unit_type) {
            (PlayerId(0), t) if t == unit_ids::DROPSHIP => p0_ship = Some(u.id),
            (PlayerId(1), t) if t == unit_ids::TANK => p1_pass = Some(u.id),
            (PlayerId(1), t) if t == unit_ids::DROPSHIP => p1_ship = Some(u.id),
            (PlayerId(0), t) if t == unit_ids::TANK => p0_pass = Some(u.id),
            (PlayerId(9), _) => unreg_unit = Some(u.id),
            _ => {}
        }
    }
    let p0_ship = p0_ship.expect("p0 dropship");
    let p1_pass = p1_pass.expect("p1 tank");
    let p1_ship = p1_ship.expect("p1 dropship");
    let p0_pass = p0_pass.expect("p0 tank");
    let unreg_unit = unreg_unit.expect("unregistered actor unit");

    // Embark both cross-owner passengers cleanly via LoadTransport.
    let _ = world.step(&[
        SimCommand::Player {
            player: PlayerId(1),
            command: PlayerCommand::LoadTransport {
                transport: p0_ship,
                passengers: vec![p1_pass],
            },
        },
        SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::LoadTransport {
                transport: p1_ship,
                passengers: vec![p0_pass],
            },
        },
    ]);
    for _ in 0..30 {
        let _ = world.step(&[]);
        if world
            .unit(p1_pass)
            .is_some_and(rw_sim::UnitState::is_embarked)
            && world
                .unit(p0_pass)
                .is_some_and(rw_sim::UnitState::is_embarked)
        {
            break;
        }
    }
    assert!(world.unit(p1_pass).unwrap().is_embarked());
    assert!(world.unit(p0_pass).unwrap().is_embarked());

    // 1. Unregistered AI actor (`PlayerId(9)`) and Observer (`PlayerId(3)`) must be a no-op in BOTH
    //    `FogAdmissionState` and `SimWorld::cycle_alliance`.
    let mut fog = FogAdmissionState::new();
    let mut auth = CommandAuthority::default();
    for ignored_player in [PlayerId(9), PlayerId(3)] {
        let cycle = ReplayCommand::SandboxCycleAlliance {
            player: ignored_player,
        };
        fog.record_admitted_command(&world, &cycle);
        assert_eq!(
            fog.unit_team(&world, unreg_unit),
            Some(TeamId(2)),
            "unregistered/observer SandboxCycleAlliance must not mutate unit_ownership"
        );
    }
    assert_eq!(
        fog.resolve_player_team(&world, PlayerId(3)),
        Some(TeamId(0))
    );
    assert!(fog.is_unit_embarked(&world, p1_pass));
    assert!(fog.is_unit_embarked(&world, p0_pass));

    // 2. Cycling P0 from TeamId(0) -> TeamId(1) must disembark BOTH cross-owner passengers in
    //    `FogAdmissionState`, allowing subsequent same-tick `respect_fog = true` commands to
    //    see and target them (matching `SimWorld::cycle_alliance`!).
    let cycle_p0 = ReplayCommand::SandboxCycleAlliance {
        player: PlayerId(0),
    };
    let mut cycle_sc = cycle_p0.to_sim_command();
    assert!(auth.admit_with_fog_state(&world, &mut fog, &cycle_p0, &mut cycle_sc, false));
    assert_eq!(
        fog.resolve_player_team(&world, PlayerId(0)),
        Some(TeamId(1))
    );
    assert_eq!(fog.unit_team(&world, p0_ship), Some(TeamId(1)));
    assert_eq!(fog.unit_team(&world, p0_pass), Some(TeamId(1)));
    assert_eq!(fog.unit_team(&world, p1_ship), Some(TeamId(0)));
    assert_eq!(fog.unit_team(&world, p1_pass), Some(TeamId(0)));
    assert!(
        !fog.is_unit_embarked(&world, p1_pass),
        "P1 passenger inside P0 carrier must be disembarked in FogAdmissionState"
    );
    assert!(
        !fog.is_unit_embarked(&world, p0_pass),
        "P0 passenger inside P1 carrier must be disembarked in FogAdmissionState"
    );
    assert!(
        fog.is_unit_visible(&world, TeamId(0), p0_pass, true),
        "newly disembarked hostile P0 tank next to P1 carrier must be visible to Team 0"
    );

    // P1 (Team 0) orders its newly disembarked tank to attack P0's newly disembarked tank under fog!
    let attack_cmd = ReplayCommand::Stamped(StampedCommand {
        tick: world.tick(),
        player: PlayerId(1),
        sequence: 1,
        command: PlayerCommand::AttackTarget {
            units: vec![p1_pass],
            target: p0_pass,
            queued: false,
        },
    });
    let mut attack_sc = attack_cmd.to_sim_command();
    assert!(
        auth.admit_with_fog_state(&world, &mut fog, &attack_cmd, &mut attack_sc, true),
        "same-tick respect_fog=true AttackTarget against disembarked ex-ally cargo must be admitted"
    );

    // 3. Cross-verify against live `SimWorld::step`: unregistered P9 is a no-op, P0 cycle disembarks both!
    let _ = world.step(&[
        SimCommand::SandboxCycleAlliance {
            player: PlayerId(9),
        },
        SimCommand::SandboxCycleAlliance {
            player: PlayerId(3),
        },
    ]);
    assert_eq!(world.unit(unreg_unit).unwrap().team, TeamId(2));
    assert!(world.unit(p1_pass).unwrap().is_embarked());
    assert!(world.unit(p0_pass).unwrap().is_embarked());

    let _ = world.step(&[SimCommand::SandboxCycleAlliance {
        player: PlayerId(0),
    }]);
    assert!(!world.unit(p1_pass).unwrap().is_embarked());
    assert!(!world.unit(p0_pass).unwrap().is_embarked());
}

/// `P4NR-003`: `FogAdmissionState::unit_ownership` and `is_unit_visible` include same-tick
/// `projected_spawns`, admitting valid same-tick `respect_fog = true` commands on newly spawned
/// friendly units & visible enemies while still rejecting fogged or stealth enemy projected spawns.
#[test]
fn p4nr003_fog_admission_queries_include_projected_spawns_under_respect_fog() {
    let reg = Arc::new(default_cyberpunk_registry());
    let map = MapData::flat_industrial(64, 64);
    let mut cfg = MatchConfig::default_skirmish(40_003, "p4nr003");
    cfg.set_fog_mode(FogMode::Los);
    cfg.mode_rules = Some(ModeRules {
        is_sandbox: true,
        ..ModeRules::default()
    });
    let mut world = SimWorld::with_world(map, Arc::clone(&reg), cfg.seed, 2, cfg);

    // Seed P0 sight around (10, 10) and P1 sight far away at (54, 54).
    let _ = world.step(&[
        SimCommand::SandboxSpawnUnit {
            team: TeamId(0),
            owner: Some(PlayerId(0)),
            unit_type: unit_ids::TANK,
            pos: Vec2Fx::from_ints(10, 10),
            count: 1,
        },
        SimCommand::SandboxSpawnUnit {
            team: TeamId(1),
            owner: Some(PlayerId(1)),
            unit_type: unit_ids::TANK,
            pos: Vec2Fx::from_ints(54, 54),
            count: 1,
        },
    ]);
    // Step once to ensure fog is refreshed around (10, 10) and (54, 54) is unexplored for Team 0.
    let _ = world.step(&[]);
    assert_eq!(world.units().len(), 2);

    // Next allocated UnitIds follow `SimWorld` slot order starting at index 2, gen 1.
    let id_p0_tank = UnitId::new(2, 1);
    let id_p0_factory = UnitId::new(3, 1);
    let id_p1_visible = UnitId::new(4, 1);
    let id_p1_fogged = UnitId::new(5, 1);
    let id_p1_stealth = UnitId::new(6, 1);

    let mut fog = FogAdmissionState::new();
    let mut auth = CommandAuthority::default();

    for spawn_cmd in [
        ReplayCommand::SandboxSpawnUnit {
            team: TeamId(0),
            unit_type: unit_ids::TANK,
            pos: Vec2Fx::from_ints(12, 10),
            count: 1,
        },
        ReplayCommand::SandboxSpawnUnit {
            team: TeamId(0),
            unit_type: unit_ids::LAND_FACTORY,
            pos: Vec2Fx::from_ints(8, 10),
            count: 1,
        },
        ReplayCommand::SandboxSpawnUnitOwned {
            team: TeamId(1),
            owner: PlayerId(1),
            unit_type: unit_ids::TANK,
            pos: Vec2Fx::from_ints(13, 10), // inside P0 LOS!
            count: 1,
        },
        ReplayCommand::SandboxSpawnUnitOwned {
            team: TeamId(1),
            owner: PlayerId(1),
            unit_type: unit_ids::TANK,
            pos: Vec2Fx::from_ints(52, 54), // deep in P0 shroud!
            count: 1,
        },
        ReplayCommand::SandboxSpawnUnitOwned {
            team: TeamId(1),
            owner: PlayerId(1),
            unit_type: unit_ids::STEALTH_STRIKER,
            pos: Vec2Fx::from_ints(11, 12), // inside P0 LOS, but cloaked stealth!
            count: 1,
        },
    ] {
        let mut sc = spawn_cmd.to_sim_command();
        assert!(auth.admit_with_fog_state(&world, &mut fog, &spawn_cmd, &mut sc, false));
    }

    // 1. Direct query parity on projected spawns.
    assert_eq!(
        fog.unit_ownership(&world, id_p0_tank),
        Some((TeamId(0), PlayerId(0)))
    );
    assert_eq!(fog.unit_team(&world, id_p0_tank), Some(TeamId(0)));
    assert!(fog.is_unit_on_team(&world, TeamId(0), id_p0_tank));
    assert!(fog.is_unit_visible(&world, TeamId(0), id_p0_tank, true));

    assert!(
        fog.is_unit_visible(&world, TeamId(0), id_p1_visible, true),
        "enemy projected spawn inside viewer LOS must be visible"
    );
    assert!(
        !fog.is_unit_visible(&world, TeamId(0), id_p1_fogged, true),
        "enemy projected spawn inside unexplored shroud must NOT be visible under respect_fog=true"
    );
    assert!(
        fog.is_unit_visible(&world, TeamId(0), id_p1_fogged, false),
        "respect_fog=false must treat existing projected spawn as visible"
    );
    assert!(
        !fog.is_unit_visible(&world, TeamId(0), id_p1_stealth, true),
        "cloaked stealth enemy projected spawn without detector must NOT be visible under fog"
    );

    // 2. Same-tick `respect_fog = true` PlayerCommands referencing projected spawns!
    let move_cmd = ReplayCommand::Stamped(StampedCommand {
        tick: world.tick(),
        player: PlayerId(0),
        sequence: 1,
        command: PlayerCommand::Move {
            order_id: OrderId(1),
            units: vec![id_p0_tank],
            destination: Vec2Fx::from_ints(16, 10),
            policy: RoutePolicy::Direct,
            queued: false,
        },
    });
    let mut sc = move_cmd.to_sim_command();
    assert!(
        auth.admit_with_fog_state(&world, &mut fog, &move_cmd, &mut sc, true),
        "same-tick respect_fog=true Move on projected friendly spawn must succeed"
    );

    let atk_vis = ReplayCommand::Stamped(StampedCommand {
        tick: world.tick(),
        player: PlayerId(0),
        sequence: 2,
        command: PlayerCommand::AttackTarget {
            units: vec![id_p0_tank],
            target: id_p1_visible,
            queued: false,
        },
    });
    let mut sc = atk_vis.to_sim_command();
    assert!(
        auth.admit_with_fog_state(&world, &mut fog, &atk_vis, &mut sc, true),
        "same-tick respect_fog=true AttackTarget on visible enemy projected spawn must succeed"
    );

    let atk_fog = ReplayCommand::Stamped(StampedCommand {
        tick: world.tick(),
        player: PlayerId(0),
        sequence: 3,
        command: PlayerCommand::AttackTarget {
            units: vec![id_p0_tank],
            target: id_p1_fogged,
            queued: false,
        },
    });
    let mut sc = atk_fog.to_sim_command();
    assert!(
        !auth.admit_with_fog_state(&world, &mut fog, &atk_fog, &mut sc, true),
        "same-tick respect_fog=true AttackTarget on shrouded enemy projected spawn must be rejected"
    );

    let atk_stealth = ReplayCommand::Stamped(StampedCommand {
        tick: world.tick(),
        player: PlayerId(0),
        sequence: 4,
        command: PlayerCommand::AttackTarget {
            units: vec![id_p0_tank],
            target: id_p1_stealth,
            queued: false,
        },
    });
    let mut sc = atk_stealth.to_sim_command();
    assert!(
        !auth.admit_with_fog_state(&world, &mut fog, &atk_stealth, &mut sc, true),
        "same-tick respect_fog=true AttackTarget on cloaked stealth enemy projected spawn must be rejected"
    );

    let sell_fac = ReplayCommand::Stamped(StampedCommand {
        tick: world.tick(),
        player: PlayerId(0),
        sequence: 5,
        command: PlayerCommand::SellStructure {
            structure: id_p0_factory,
        },
    });
    let mut sc = sell_fac.to_sim_command();
    assert!(
        auth.admit_with_fog_state(&world, &mut fog, &sell_fac, &mut sc, true),
        "same-tick respect_fog=true SellStructure on projected friendly structure must succeed"
    );
    assert_eq!(fog.unit_ownership(&world, id_p0_factory), None);
    assert!(!fog.is_unit_visible(&world, TeamId(0), id_p0_factory, false));
}

/// `P4NR-006`: `validate_peer_endpoint_addr` rejects `0.0.0.0/8` & `240.0.0.0/4` (including
/// IPv4-mapped IPv6), `parse_lobby_announcement` rejects `P2pMode::LanDiscovery` tickets, and
/// `validate_lobby_announcement` rejects control characters in `room_name`, `host_name`, `map_id`.
#[test]
fn p4nr006_endpoint_0_slash_8_240_slash_4_nostr_lan_ticket_and_control_char_guards() {
    let host_kp = NostrKeypair::from_secret_bytes([0x46; 32]).unwrap();
    let guest_kp = NostrKeypair::from_secret_bytes([0x47; 32]).unwrap();
    let now_s = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs();

    let make_ann = |mode: P2pMode,
                    quic_addr: &str,
                    direct_addr: &str,
                    name: &str,
                    host: &str,
                    map_id: &str| {
        let ticket = RoomTicket {
            version: ROOM_TICKET_VERSION,
            room_code: String::from("P4NR-006"),
            host_peer: host_kp.peer_id(),
            mode,
            direct_addrs: vec![direct_addr.to_owned()],
            nostr_relays: if mode == P2pMode::NostrP2p {
                vec![String::from("wss://relay.damus.io")]
            } else {
                Vec::new()
            },
            cert_fingerprint: [0x11; 32],
            map_hash: [0x22; 32],
            mod_registry_hash: [0x33; 32],
        };
        LobbyAnnouncement {
            room_code: String::from("P4NR-006"),
            room_name: name.to_owned(),
            host_name: host.to_owned(),
            host_peer: host_kp.peer_id(),
            map_id: map_id.to_owned(),
            biome: BiomeKind::NeonRidge,
            fog_mode: FogMode::Los,
            player_count: 1,
            max_players: 4,
            map_hash: [0x22; 32],
            mod_bundle_hash: [0x33; 32],
            quic_addr: quic_addr.to_owned(),
            ticket_rw1: ticket.encode_rw1().unwrap(),
            timestamp_unix_s: now_s,
        }
    };

    // Baseline valid LAN and Nostr announcements pass cleanly.
    let valid_lan = make_ann(
        P2pMode::LanDiscovery,
        "192.168.1.25:37780",
        "192.168.1.25:37780",
        "Neon Arena",
        "Commander",
        "dual_ridge",
    );
    assert_eq!(
        decode_beacon(&encode_beacon(&valid_lan).unwrap()).unwrap(),
        valid_lan
    );
    let valid_nostr = make_ann(
        P2pMode::NostrP2p,
        "203.0.113.25:37780",
        "203.0.113.25:37780",
        "Neon Arena",
        "Commander",
        "dual_ridge",
    );
    let valid_nostr_ev = sign_lobby_announcement(&host_kp, &valid_nostr, now_s).unwrap();
    assert_eq!(
        parse_lobby_announcement(&valid_nostr_ev).unwrap(),
        valid_nostr
    );

    // 1. Forbidden 0.0.0.0/8 and 240.0.0.0/4 endpoints (direct + IPv4-mapped IPv6) rejected across
    //    LAN beacons, Nostr kind-30720 lobby announcements, and Nostr kind-30721 NAT signals!
    let forbidden_endpoints = [
        "0.0.0.0:40000",
        "0.1.2.3:40000",
        "0.255.255.254:40000",
        "240.0.0.1:40000",
        "254.1.2.3:40000",
        "[::ffff:0.1.2.3]:40000",
        "[::ffff:240.0.0.1]:40000",
    ];
    for bad_addr in forbidden_endpoints {
        let lan_bad = make_ann(
            P2pMode::LanDiscovery,
            bad_addr,
            "192.168.1.25:37780",
            "Neon Arena",
            "Commander",
            "dual_ridge",
        );
        assert!(
            matches!(
                decode_beacon(&encode_beacon(&lan_bad).unwrap()),
                Err(NetError::InvalidFrame(_))
            ),
            "LAN decode_beacon must reject forbidden quic_addr '{bad_addr}'"
        );

        let lan_bad_ticket = make_ann(
            P2pMode::LanDiscovery,
            "192.168.1.25:37780",
            bad_addr,
            "Neon Arena",
            "Commander",
            "dual_ridge",
        );
        assert!(
            matches!(
                decode_beacon(&encode_beacon(&lan_bad_ticket).unwrap()),
                Err(NetError::InvalidFrame(_))
            ),
            "LAN decode_beacon must reject forbidden ticket direct_addr '{bad_addr}'"
        );

        let nostr_bad = make_ann(
            P2pMode::NostrP2p,
            bad_addr,
            "203.0.113.25:37780",
            "Neon Arena",
            "Commander",
            "dual_ridge",
        );
        let ev = sign_lobby_announcement(&host_kp, &nostr_bad, now_s).unwrap();
        assert!(
            matches!(
                parse_lobby_announcement(&ev),
                Err(NetError::InvalidFrame(_))
            ),
            "Nostr parse_lobby_announcement must reject forbidden endpoint '{bad_addr}'"
        );

        let nat_sig = NatSignalEnvelope {
            room_code: String::from("P4NR-006"),
            from_peer: host_kp.peer_id(),
            to_peer: guest_kp.peer_id(),
            nonce: 1,
            kind: NatSignalKind::PunchOffer,
            endpoints: vec![bad_addr.to_owned()],
            cert_fingerprint: [0x11; 32],
            timestamp_unix_s: now_s,
        };
        let nat_ev = sign_nat_signal(&host_kp, &nat_sig).unwrap();
        assert!(
            matches!(parse_nat_signal(&nat_ev), Err(NetError::InvalidFrame(_))),
            "Nostr parse_nat_signal must reject forbidden endpoint '{bad_addr}'"
        );
    }

    // 2. Nostr kind-30720 lobby announcement carrying a `P2pMode::LanDiscovery` ticket MUST fail!
    let smuggled_lan = make_ann(
        P2pMode::LanDiscovery,
        "203.0.113.25:37780",
        "203.0.113.25:37780",
        "Smuggled LAN",
        "Commander",
        "dual_ridge",
    );
    let smuggled_ev = sign_lobby_announcement(&host_kp, &smuggled_lan, now_s).unwrap();
    assert!(
        matches!(
            parse_lobby_announcement(&smuggled_ev),
            Err(NetError::InvalidFrame(_))
        ),
        "Nostr parse_lobby_announcement must reject P2pMode::LanDiscovery tickets"
    );

    // 3. Control characters (`\x1b`, `\n`, `\r`, `\0`) in `room_name`, `host_name`, or `map_id`
    //    must be rejected in both LAN beacons and Nostr lobby announcements!
    let evil_strings = ["\x1b[31mRed", "Line1\nLine2", "Spoof\rHost", "nul\0byte"];
    for evil in evil_strings {
        for (rname, hname, mid) in [
            (evil, "Commander", "dual_ridge"),
            ("Neon Arena", evil, "dual_ridge"),
            ("Neon Arena", "Commander", evil),
        ] {
            let bad_lan = make_ann(
                P2pMode::LanDiscovery,
                "192.168.1.25:37780",
                "192.168.1.25:37780",
                rname,
                hname,
                mid,
            );
            assert!(
                matches!(
                    decode_beacon(&encode_beacon(&bad_lan).unwrap()),
                    Err(NetError::InvalidFrame(_))
                ),
                "LAN beacon must reject control char in ({rname:?}, {hname:?}, {mid:?})"
            );

            let bad_nostr = make_ann(
                P2pMode::NostrP2p,
                "203.0.113.25:37780",
                "203.0.113.25:37780",
                rname,
                hname,
                mid,
            );
            let ev = sign_lobby_announcement(&host_kp, &bad_nostr, now_s).unwrap();
            assert!(
                matches!(
                    parse_lobby_announcement(&ev),
                    Err(NetError::InvalidFrame(_))
                ),
                "Nostr lobby must reject control char in ({rname:?}, {hname:?}, {mid:?})"
            );
        }
    }
}

/// `P4NR-008`: `MatchSave::resume_commands_with_fog` fallback `next_sequence` must account for
/// `ReplayCommand::EnqueuePending(sc)` in frames & pending commands AND `world_pending_commands`.
#[test]
fn p4nr008_match_save_resume_commands_next_sequence_includes_enqueue_and_world_pending() {
    let (_world, _replay, base_save) = make_sandbox_replay_and_save(40_008);

    let stamped = |tick: u64, seq: u32| StampedCommand {
        tick: Tick(tick),
        player: PlayerId(0),
        sequence: seq,
        command: PlayerCommand::Stop { units: Vec::new() },
    };

    // 1. Frame `EnqueuePending(seq = 41)` with `next_sequence == 0` -> returns 42.
    let mut save_frame_enq = base_save.clone();
    save_frame_enq.next_sequence = 0;
    save_frame_enq.replay.frames = vec![ReplayTickFrame {
        tick: Tick(2),
        commands: vec![ReplayCommand::EnqueuePending(stamped(4, 41))],
    }];
    let (_, next_seq) = save_frame_enq.resume_commands_with_fog();
    assert_eq!(next_seq, 42);

    // 2. Pending `EnqueuePending(seq = 77)` overrides frame seq -> returns 78.
    let save_pending_enq = save_frame_enq.clone().with_pending_commands(vec![(
        Tick(5),
        vec![ReplayCommand::EnqueuePending(stamped(6, 77))],
    )]);
    let (_, next_seq) = save_pending_enq.resume_commands_with_fog();
    assert_eq!(next_seq, 78);

    // 3. `world_pending_commands` with `seq = 123` overrides both -> returns 124.
    let save_world_pending = save_pending_enq.with_world_pending_commands(vec![stamped(6, 123)]);
    let (_, next_seq) = save_world_pending.resume_commands_with_fog();
    assert_eq!(next_seq, 124);

    // 4. Explicit higher `next_sequence = 500` is preserved.
    let save_explicit = save_world_pending.with_next_sequence(500);
    let (_, next_seq) = save_explicit.resume_commands_with_fog();
    assert_eq!(next_seq, 500);
}
