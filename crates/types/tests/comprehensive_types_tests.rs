//! Exhaustive unit and serialization contract tests for `rw-types`.
//!
//! Covers fixed-point math edge cases, all 48 `PlayerCommand` variants and exact
//! postcard discriminants, all 17 `ModularSlotKind` helpers, `RegistryError`
//! validation contracts (23 variants), all 6 `TicketCodecError` variants, all 6
//! `ChecksumSubsystem` variants, `BakedRegistry` / `UnitProto` / `UnitTraitsProto`
//! postcard round-trips, `ids.rs`, `domain.rs`, and `theme.rs`.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::float_cmp
)]

use rw_types::{
    AbilityId, AbilityProto, AiDirective, AiPosture, AngleFx, BakedRegistry, BiomeKind,
    CYBERPUNK_HUD, ChassisSilhouette, ChecksumSubsystem, DEFAULT_NOSTR_RELAYS, Fixed, FogMode,
    Formation, LockstepTurn, MatchConfig, ModManifestMeta, ModularSlotAction, ModularSlotKind,
    MoveDomain, NatSignalEnvelope, NatSignalKind, NostrLobbyEvent, OrderId, P2pMode,
    P2pTransportConfig, PERF_BUDGETS, PeerId, PingKind, PlacementIntent, PlayerCommand,
    PlayerControl, PlayerId, PlayerSlot, ProjectileId, ProjectileKind, ROOM_TICKET_PREFIX,
    ROOM_TICKET_VERSION, RallyMode, RectFx, RegistryError, Rgba8, RoomTicket, RoutePolicy,
    SimChecksums, StampedCommand, Stance, StartingUnitsPreset, StrategicIcon, TargetPriority,
    TeamId, TerrainKind, Tick, TicketCodecError, TilePos, TrailStyle, UnitId, UnitProto,
    UnitTraitsProto, UnitTypeId, UnitVisualProto, Vec2Fx, WeaponId, WeaponProto, WeaponTraitsProto,
    WeaponVisualProto, WeaponVisualStyle, WinCondition,
};

fn sample_weapon(id: WeaponId, code_name: &str) -> WeaponProto {
    WeaponProto {
        id,
        code_name: code_name.to_owned(),
        kind: ProjectileKind::Ballistic,
        damage: 40,
        splash_radius: Fixed::ZERO,
        range: Fixed::from_int(12),
        reload_ticks: 60,
        projectile_speed: Fixed::from_int(24),
        can_target_domains: vec![MoveDomain::Land],
        visual: WeaponVisualProto {
            style: WeaponVisualStyle::KineticTracer,
            neon_glow: CYBERPUNK_HUD.accent_cyan,
            core_color: Rgba8::from_rgb(255, 255, 255),
            muzzle_flash: CYBERPUNK_HUD.accent_amber,
            impact_ring: CYBERPUNK_HUD.accent_magenta,
            trail_width: Fixed::from_ratio(1, 4),
            emissive_intensity: Fixed::ONE,
            sfx: None,
        },
        traits: WeaponTraitsProto::default(),
    }
}

fn sample_unit(
    id: UnitTypeId,
    code_name: &str,
    weapons: Vec<WeaponId>,
    abilities: Vec<AbilityId>,
) -> UnitProto {
    UnitProto {
        id,
        code_name: code_name.to_owned(),
        display_name: code_name.to_owned(),
        move_domain: MoveDomain::Land,
        max_hp: 250,
        max_shield: 0,
        cost_credits: 300,
        build_time_ticks: 180,
        move_speed: Fixed::from_int(3),
        turn_rate_per_tick: 512,
        radius: Fixed::from_ratio(3, 4),
        sight_range: Fixed::from_int(14),
        weapons,
        abilities,
        visual: UnitVisualProto {
            silhouette: ChassisSilhouette::TrackedHull,
            primary_gunmetal: Rgba8::from_rgb(20, 24, 32),
            secondary_plate: Rgba8::from_rgb(40, 48, 60),
            neon_accent: CYBERPUNK_HUD.accent_cyan,
            emissive_intensity: Fixed::ONE,
            trail_style: TrailStyle::IonWake,
            strategic_icon: StrategicIcon::Tank,
            scale: Fixed::ONE,
            sprite: None,
        },
        traits: UnitTraitsProto::default(),
    }
}

fn sample_ability(id: AbilityId, code_name: &str) -> AbilityProto {
    AbilityProto {
        id,
        code_name: code_name.to_owned(),
        cooldown_ticks: 300,
        energy_cost: 0,
        range: Fixed::from_int(10),
        ..AbilityProto::default()
    }
}

#[test]
fn fixed_angle_vec2_rect_complete_math_coverage() {
    // from_i32_saturating
    assert_eq!(Fixed::from_i32_saturating(0), Fixed::ZERO);
    assert_eq!(Fixed::from_i32_saturating(123), Fixed::from_int(123));
    assert_eq!(Fixed::from_i32_saturating(-32_768), Fixed::MIN);
    assert_eq!(Fixed::from_i32_saturating(32_767), Fixed::from_int(32_767));
    assert_eq!(Fixed::from_i32_saturating(100_000), Fixed::MAX);
    assert_eq!(Fixed::from_i32_saturating(-100_000), Fixed::MIN);

    // from_raw_clamped_{i64,i128,u128}
    assert_eq!(Fixed::from_raw_clamped_i64(i64::MAX), Fixed::MAX);
    assert_eq!(Fixed::from_raw_clamped_i64(i64::MIN), Fixed::MIN);
    assert_eq!(Fixed::from_raw_clamped_i64(65_536), Fixed::ONE);

    assert_eq!(Fixed::from_raw_clamped_i128(i128::MAX), Fixed::MAX);
    assert_eq!(Fixed::from_raw_clamped_i128(i128::MIN), Fixed::MIN);
    assert_eq!(Fixed::from_raw_clamped_i128(-65_536), Fixed::NEG_ONE);

    assert_eq!(Fixed::from_raw_clamped_u128(u128::MAX), Fixed::MAX);
    assert_eq!(Fixed::from_raw_clamped_u128(0), Fixed::ZERO);
    assert_eq!(Fixed::from_raw_clamped_u128(131_072), Fixed::TWO);

    // from_ratio edge cases
    assert_eq!(Fixed::from_ratio(5, 0), Fixed::ZERO);
    assert_eq!(Fixed::from_ratio(-7, 2), Fixed::from_raw(-(7 * 32_768)));

    // to_int_floor, to_int_trunc, to_int_round
    let pos_frac = Fixed::from_ratio(7, 4); // 1.75
    let neg_frac = Fixed::from_ratio(-7, 4); // -1.75
    let neg_small = Fixed::from_ratio(-1, 4); // -0.25
    assert_eq!(pos_frac.to_int_floor(), 1);
    assert_eq!(pos_frac.to_int_trunc(), 1);
    assert_eq!(pos_frac.to_int_round(), 2);
    assert_eq!(neg_frac.to_int_floor(), -2);
    assert_eq!(neg_frac.to_int_trunc(), -1);
    assert_eq!(neg_frac.to_int_round(), -2);
    assert_eq!(neg_small.to_int_floor(), -1);
    assert_eq!(neg_small.to_int_trunc(), 0);
    assert_eq!(neg_small.to_int_round(), 0);

    // checked_add / checked_sub / checked_mul / checked_div
    assert_eq!(Fixed::ONE.checked_add(Fixed::TWO), Some(Fixed::from_int(3)));
    assert_eq!(Fixed::MAX.checked_add(Fixed::EPSILON), None);
    assert_eq!(Fixed::MIN.checked_add(Fixed::from_raw(-1)), None);

    assert_eq!(Fixed::TWO.checked_sub(Fixed::ONE), Some(Fixed::ONE));
    assert_eq!(Fixed::MIN.checked_sub(Fixed::EPSILON), None);
    assert_eq!(Fixed::MAX.checked_sub(Fixed::NEG_ONE), None);

    assert_eq!(
        Fixed::from_int(6).checked_mul(Fixed::from_int(7)),
        Some(Fixed::from_int(42))
    );
    assert_eq!(
        Fixed::from_int(1_000).checked_mul(Fixed::from_int(1_000)),
        None
    );
    assert_eq!(Fixed::MIN.checked_mul(Fixed::TWO), None);

    assert_eq!(
        Fixed::from_int(9).checked_div(Fixed::from_int(2)),
        Some(Fixed::from_ratio(9, 2))
    );
    assert_eq!(Fixed::ONE.checked_div(Fixed::ZERO), None);
    assert_eq!(Fixed::MAX.checked_div(Fixed::EPSILON), None);
    assert_eq!(Fixed::MIN.checked_div(Fixed::EPSILON), None);

    // saturating_div by zero
    assert_eq!(Fixed::ONE.saturating_div(Fixed::ZERO), Fixed::MAX);
    assert_eq!(Fixed::NEG_ONE.saturating_div(Fixed::ZERO), Fixed::MIN);
    assert_eq!(Fixed::ZERO.saturating_div(Fixed::ZERO), Fixed::ZERO);

    // saturating_neg and saturating_abs on Fixed::MIN
    assert_eq!(Fixed::MIN.saturating_neg(), Fixed::MAX);
    assert_eq!(Fixed::MIN.saturating_abs(), Fixed::MAX);
    assert_eq!(Fixed::ONE.saturating_neg(), Fixed::NEG_ONE);

    // mul_div normal, overflow, div-by-zero
    assert_eq!(
        Fixed::from_int(10).mul_div(Fixed::from_int(3), Fixed::from_int(5)),
        Fixed::from_int(6)
    );
    assert_eq!(
        Fixed::from_int(10).mul_div(Fixed::from_int(3), Fixed::ZERO),
        Fixed::ZERO
    );
    assert_eq!(Fixed::MAX.mul_div(Fixed::MAX, Fixed::EPSILON), Fixed::MAX);
    assert_eq!(Fixed::MIN.mul_div(Fixed::MAX, Fixed::EPSILON), Fixed::MIN);

    // signum & clamp
    assert_eq!(Fixed::EPSILON.signum(), Fixed::ONE);
    assert_eq!(Fixed::from_raw(-1).signum(), Fixed::NEG_ONE);
    assert_eq!(Fixed::ZERO.signum(), Fixed::ZERO);
    assert_eq!(Fixed::from_int(5).clamp(Fixed::ONE, Fixed::TWO), Fixed::TWO);
    assert_eq!(Fixed::NEG_ONE.clamp(Fixed::ONE, Fixed::TWO), Fixed::ONE);
    assert_eq!(Fixed::HALF.clamp(Fixed::ZERO, Fixed::ONE), Fixed::HALF);

    // sqrt on negative, zero, Fixed::MIN, Fixed::MAX
    assert_eq!(Fixed::ZERO.sqrt(), Fixed::ZERO);
    assert_eq!(Fixed::NEG_ONE.sqrt(), Fixed::ZERO);
    assert_eq!(Fixed::MIN.sqrt(), Fixed::ZERO);
    let sqrt_max = Fixed::MAX.sqrt();
    // sqrt(32767.99998) ~= 181.01933
    assert!((sqrt_max.to_f64() - 32_767.999_98_f64.sqrt()).abs() < 0.001);

    // Assign operators + Display/Debug
    let mut acc = Fixed::ONE;
    acc += Fixed::TWO;
    acc -= Fixed::HALF;
    acc *= Fixed::TWO;
    acc /= Fixed::from_int(5);
    assert_eq!(acc, Fixed::ONE);
    assert_eq!(-Fixed::MIN, Fixed::MAX);
    assert_ne!(format!("{acc}"), "");
    assert!(format!("{acc:?}").contains("raw="));

    // AngleFx: step_toward, to_unit_vec, wrapping_add, wrapping_sub, to_radians_f32
    assert_eq!(
        AngleFx::ZERO.step_toward(AngleFx::QUARTER_TURN, 1_000),
        AngleFx::from_raw(1_000)
    );
    assert_eq!(
        AngleFx::ZERO.step_toward(AngleFx::THREE_QUARTER_TURN, 1_000),
        AngleFx::from_raw(64_536)
    );
    assert_eq!(
        AngleFx::ZERO.step_toward(AngleFx::from_raw(500), 1_000),
        AngleFx::from_raw(500)
    );
    assert_eq!(AngleFx::ZERO.to_unit_vec(), Vec2Fx::UNIT_X);
    assert_eq!(AngleFx::QUARTER_TURN.to_unit_vec(), Vec2Fx::UNIT_Y);
    assert_eq!(
        AngleFx::from_raw(10).wrapping_sub(20),
        AngleFx::from_raw(65_526)
    );
    assert_eq!(
        AngleFx::from_raw(65_530).wrapping_add(10),
        AngleFx::from_raw(4)
    );
    assert!((AngleFx::HALF_TURN.to_radians_f32() - core::f32::consts::PI).abs() < 1e-4);
    assert_eq!(AngleFx::atan2(Fixed::ZERO, Fixed::ZERO), AngleFx::ZERO);
    assert_eq!(
        AngleFx::atan2(Fixed::ZERO, Fixed::NEG_ONE),
        AngleFx::HALF_TURN
    );
    assert_eq!(
        AngleFx::atan2(Fixed::ONE, Fixed::ZERO),
        AngleFx::QUARTER_TURN
    );
    assert_eq!(
        AngleFx::atan2(Fixed::NEG_ONE, Fixed::ZERO),
        AngleFx::THREE_QUARTER_TURN
    );

    // Vec2Fx: from_angle, distance_sq_raw, perp, angle, to_f32_array, ops
    assert_eq!(Vec2Fx::from_angle(AngleFx::QUARTER_TURN), Vec2Fx::UNIT_Y);
    let a = Vec2Fx::from_ints(1, 2);
    let b = Vec2Fx::from_ints(4, 6);
    assert_eq!(a.distance(b), Fixed::from_int(5));
    let expected_sq = (3_u128 * 65_536).pow(2) + (4_u128 * 65_536).pow(2);
    assert_eq!(a.distance_sq_raw(b), expected_sq);
    assert_eq!(Vec2Fx::from_ints(3, 4).perp(), Vec2Fx::from_ints(-4, 3));
    assert_eq!(
        Vec2Fx::new(Fixed::ONE, Fixed::MIN).perp(),
        Vec2Fx::new(Fixed::MAX, Fixed::ONE)
    );
    assert_eq!(Vec2Fx::UNIT_Y.angle(), AngleFx::QUARTER_TURN);
    assert_eq!(Vec2Fx::from_ints(2, -3).to_f32_array(), [2.0_f32, -3.0_f32]);
    let mut v = Vec2Fx::from_ints(1, 2);
    v += Vec2Fx::from_ints(2, 3);
    v -= Vec2Fx::from_ints(1, 1);
    assert_eq!(v, Vec2Fx::from_ints(2, 4));
    assert_eq!(-v, Vec2Fx::from_ints(-2, -4));
    assert_eq!(v * Fixed::HALF, Vec2Fx::from_ints(1, 2));
    assert_eq!(v.lerp(Vec2Fx::ZERO, Fixed::HALF), Vec2Fx::from_ints(1, 2));

    // TilePos & RectFx edge cases
    assert_eq!(
        TilePos::from_world(Vec2Fx::from_ints(5, 5), Fixed::ZERO),
        TilePos::ZERO
    );
    let r = RectFx::from_corners(Vec2Fx::from_ints(10, 20), Vec2Fx::from_ints(2, 4));
    assert_eq!(r.min, Vec2Fx::from_ints(2, 4));
    assert_eq!(r.max, Vec2Fx::from_ints(10, 20));
}

#[test]
fn all_player_commands_round_trip_and_preserve_exact_discriminants() {
    let u0 = UnitId::new(1, 0);
    let u1 = UnitId::new(2, 1);
    let p0 = Vec2Fx::from_ints(12, 34);
    let p1 = Vec2Fx::from_ints(56, 78);
    let commands: Vec<PlayerCommand> = vec![
        PlayerCommand::Move {
            order_id: OrderId(1),
            units: vec![u0],
            destination: p0,
            policy: RoutePolicy::Direct,
            queued: false,
        },
        PlayerCommand::AttackMove {
            order_id: OrderId(2),
            units: vec![u0, u1],
            destination: p1,
            policy: RoutePolicy::SafeFlank,
            queued: true,
        },
        PlayerCommand::Patrol {
            units: vec![u0],
            destination: p0,
            queued: true,
        },
        PlayerCommand::Stop { units: vec![u0] },
        PlayerCommand::AttackTarget {
            units: vec![u0],
            target: u1,
            queued: false,
        },
        PlayerCommand::Guard {
            units: vec![u0],
            target: u1,
        },
        PlayerCommand::BuildStructure {
            builders: vec![u0],
            structure_type: UnitTypeId(10),
            tile: TilePos::new(5, 6),
            queued: true,
        },
        PlayerCommand::QueueProduction {
            factory: u0,
            unit_type: UnitTypeId(11),
            count: 3,
        },
        PlayerCommand::CancelProduction {
            factory: u0,
            slot_index: 1,
        },
        PlayerCommand::SetRally {
            factory: u0,
            destination: p0,
        },
        PlayerCommand::SetFormation {
            units: vec![u0],
            formation: Formation::TightColumn,
        },
        PlayerCommand::SetStance {
            units: vec![u0],
            stance: Stance::Scout,
        },
        PlayerCommand::UseAbility {
            units: vec![u0],
            ability: AbilityId(4),
            target_point: Some(p0),
            target_unit: Some(u1),
        },
        PlayerCommand::Repair {
            builders: vec![u0],
            target: u1,
        },
        PlayerCommand::Reclaim {
            builders: vec![u0],
            point: p0,
        },
        PlayerCommand::LoadTransport {
            transport: u0,
            passengers: vec![u1],
        },
        PlayerCommand::UnloadTransport {
            transport: u0,
            destination: p1,
        },
        PlayerCommand::LaunchNuke {
            silo: u0,
            target: p1,
        },
        PlayerCommand::RefineRoute {
            order_id: OrderId(9),
            units: vec![u0],
            waypoints: vec![p0, p1],
            policy: RoutePolicy::SafeFlank,
        },
        PlayerCommand::MoveSquad {
            order_id: OrderId(10),
            units: vec![u0, u1],
            destination: p1,
            policy: RoutePolicy::StageEscort,
            formation: Formation::TanksFront,
            queued: false,
        },
        PlayerCommand::UpgradeStructure {
            structure: u0,
            target_type: UnitTypeId(22),
        },
        PlayerCommand::RevertStructure { structure: u0 },
        PlayerCommand::SellStructure { structure: u0 },
        PlayerCommand::CancelUpgrade { structure: u0 },
        PlayerCommand::CancelConstruction { structure: u0 },
        PlayerCommand::QueueNukeMissile { silo: u0, count: 2 },
        PlayerCommand::QueueAntiNuke {
            launcher: u0,
            count: 4,
        },
        PlayerCommand::SetSubmerged {
            units: vec![u0],
            submerged: true,
        },
        PlayerCommand::Surrender,
        PlayerCommand::RepairQueued {
            builders: vec![u0],
            target: u1,
            queued: true,
        },
        PlayerCommand::ReclaimQueued {
            builders: vec![u0],
            point: p0,
            queued: true,
        },
        PlayerCommand::SetRallyMode {
            factory: u0,
            destination: p1,
            mode: RallyMode::Patrol,
        },
        PlayerCommand::SetRallyTarget {
            factory: u0,
            target: u1,
        },
        PlayerCommand::TeamPing {
            point: p0,
            kind: PingKind::Nuke,
        },
        PlayerCommand::GuardQueued {
            units: vec![u0],
            target: u1,
            queued: true,
        },
        PlayerCommand::LoadTransportQueued {
            transport: u0,
            passengers: vec![u1],
            queued: true,
        },
        PlayerCommand::UnloadTransportQueued {
            transport: u0,
            destination: p1,
            queued: true,
        },
        PlayerCommand::ModularSlotAction {
            unit: u0,
            slot_index: 3,
            action: ModularSlotAction::Upgrade(ModularSlotKind::AaFlak),
        },
        PlayerCommand::AiDirectiveUpdate {
            directive: AiDirective {
                posture: AiPosture::CounterNaval,
                target_priority: TargetPriority::Experimental,
                attack_sector: Some(TilePos::new(40, 50)),
                defend_sector: Some(TilePos::new(10, 12)),
                preferred_domain: Some(MoveDomain::Naval),
                updated_tick: Tick(180),
            },
        },
        PlayerCommand::SetShareOptOut { opt_out: true },
        PlayerCommand::DesktopMove {
            order_id: OrderId(7),
            units: vec![u0],
            destination: p1,
            policy: RoutePolicy::Direct,
            formation: Formation::Default,
            attack_move: false,
            queued: true,
            replace_near_tail: true,
        },
        PlayerCommand::PickupPassenger {
            transports: vec![u0],
            passenger: u1,
            queued: false,
        },
        PlayerCommand::ReclaimTarget {
            builders: vec![u0],
            target_wreck: None,
            target_unit: Some(u1),
            queued: false,
        },
        PlayerCommand::CancelWorkAction {
            factory: u0,
            action: rw_types::CancelWorkTarget::BuildNuke,
        },
        PlayerCommand::UnloadTransportNow {
            transports: vec![u0, u1],
        },
        PlayerCommand::CancelUnloadTransport {
            transports: vec![u0, u1],
        },
        PlayerCommand::AttackAttachment {
            units: vec![u0],
            target: u1,
            slot: 2,
            generation: 5,
            queued: true,
        },
        PlayerCommand::BlinkFromSlot {
            spider: u0,
            slot: 1,
            destination: p1,
        },
    ];

    // Compile-time exhaustiveness guard: adding a new `PlayerCommand` variant MUST fail to compile
    // here until it is added to `commands` above with its exact wire discriminant.
    let expected_discriminant = |cmd: &PlayerCommand| -> usize {
        match cmd {
            PlayerCommand::Move { .. } => 0,
            PlayerCommand::AttackMove { .. } => 1,
            PlayerCommand::Patrol { .. } => 2,
            PlayerCommand::Stop { .. } => 3,
            PlayerCommand::AttackTarget { .. } => 4,
            PlayerCommand::Guard { .. } => 5,
            PlayerCommand::BuildStructure { .. } => 6,
            PlayerCommand::QueueProduction { .. } => 7,
            PlayerCommand::CancelProduction { .. } => 8,
            PlayerCommand::SetRally { .. } => 9,
            PlayerCommand::SetFormation { .. } => 10,
            PlayerCommand::SetStance { .. } => 11,
            PlayerCommand::UseAbility { .. } => 12,
            PlayerCommand::Repair { .. } => 13,
            PlayerCommand::Reclaim { .. } => 14,
            PlayerCommand::LoadTransport { .. } => 15,
            PlayerCommand::UnloadTransport { .. } => 16,
            PlayerCommand::LaunchNuke { .. } => 17,
            PlayerCommand::RefineRoute { .. } => 18,
            PlayerCommand::MoveSquad { .. } => 19,
            PlayerCommand::UpgradeStructure { .. } => 20,
            PlayerCommand::RevertStructure { .. } => 21,
            PlayerCommand::SellStructure { .. } => 22,
            PlayerCommand::CancelUpgrade { .. } => 23,
            PlayerCommand::CancelConstruction { .. } => 24,
            PlayerCommand::QueueNukeMissile { .. } => 25,
            PlayerCommand::QueueAntiNuke { .. } => 26,
            PlayerCommand::SetSubmerged { .. } => 27,
            PlayerCommand::Surrender => 28,
            PlayerCommand::RepairQueued { .. } => 29,
            PlayerCommand::ReclaimQueued { .. } => 30,
            PlayerCommand::SetRallyMode { .. } => 31,
            PlayerCommand::SetRallyTarget { .. } => 32,
            PlayerCommand::TeamPing { .. } => 33,
            PlayerCommand::GuardQueued { .. } => 34,
            PlayerCommand::LoadTransportQueued { .. } => 35,
            PlayerCommand::UnloadTransportQueued { .. } => 36,
            PlayerCommand::ModularSlotAction { .. } => 37,
            PlayerCommand::AiDirectiveUpdate { .. } => 38,
            PlayerCommand::SetShareOptOut { .. } => 39,
            PlayerCommand::DesktopMove { .. } => 40,
            PlayerCommand::PickupPassenger { .. } => 41,
            PlayerCommand::ReclaimTarget { .. } => 42,
            PlayerCommand::CancelWorkAction { .. } => 43,
            PlayerCommand::UnloadTransportNow { .. } => 44,
            PlayerCommand::CancelUnloadTransport { .. } => 45,
            PlayerCommand::AttackAttachment { .. } => 46,
            PlayerCommand::BlinkFromSlot { .. } => 47,
        }
    };

    assert_eq!(commands.len(), 48);
    for (idx, cmd) in commands.iter().enumerate() {
        assert_eq!(expected_discriminant(cmd), idx);
        let pc_bytes = postcard::to_allocvec(cmd).unwrap();
        assert_eq!(
            usize::from(pc_bytes[0]),
            idx,
            "PlayerCommand variant {idx} postcard discriminant drifted!"
        );
        let pc_decoded: PlayerCommand = postcard::from_bytes(&pc_bytes).unwrap();
        assert_eq!(&pc_decoded, cmd);

        let json_str = serde_json::to_string(cmd).unwrap();
        let json_decoded: PlayerCommand = serde_json::from_str(&json_str).unwrap();
        assert_eq!(&json_decoded, cmd);

        // StampedCommand envelope round-trip
        let stamped = StampedCommand {
            tick: Tick(idx as u64 + 1),
            player: PlayerId(0),
            sequence: u32::try_from(idx).unwrap(),
            command: cmd.clone(),
        };
        let s_bytes = postcard::to_allocvec(&stamped).unwrap();
        let s_dec: StampedCommand = postcard::from_bytes(&s_bytes).unwrap();
        assert_eq!(s_dec, stamped);
    }
}

#[test]
fn all_17_modular_slots_3_actions_and_match_config_contracts() {
    let all_17 = [
        ModularSlotKind::Empty,
        ModularSlotKind::SmallGun,
        ModularSlotKind::SmallGunT2,
        ModularSlotKind::GunTurret,
        ModularSlotKind::GunTurretT2,
        ModularSlotKind::Artillery,
        ModularSlotKind::Lightning,
        ModularSlotKind::AaTurret,
        ModularSlotKind::AaTurretT2,
        ModularSlotKind::AaFlak,
        ModularSlotKind::Fabricator,
        ModularSlotKind::FabricatorT2,
        ModularSlotKind::ShieldGen,
        ModularSlotKind::LaserDefense,
        ModularSlotKind::AntiNuke,
        ModularSlotKind::Speed,
        ModularSlotKind::Blink,
    ];
    assert_eq!(all_17.len(), 17);
    assert_eq!(ModularSlotKind::default(), ModularSlotKind::Empty);

    for (idx, &slot) in all_17.iter().enumerate() {
        let bytes = postcard::to_allocvec(&slot).unwrap();
        assert_eq!(bytes, vec![u8::try_from(idx).unwrap()]);
        let back: ModularSlotKind = postcard::from_bytes(&bytes).unwrap();
        assert_eq!(back, slot);

        // Every weapon slot has a weapon code name; non-weapon slots do not.
        assert_eq!(slot.is_weapon(), slot.weapon_slot_key().is_some());
        if slot.is_aa_weapon() {
            assert!(slot.is_weapon());
        }
        if slot == ModularSlotKind::Empty {
            assert_eq!(slot.cost(), 0);
        } else {
            assert!(slot.cost() > 0);
        }
        assert!(slot.max_hp() >= 1_000);
    }

    // Exact helper expectations
    assert!(ModularSlotKind::AaTurret.is_aa_weapon());
    assert!(ModularSlotKind::AaTurretT2.is_aa_weapon());
    assert!(ModularSlotKind::AaFlak.is_aa_weapon());
    assert!(!ModularSlotKind::SmallGun.is_aa_weapon());
    assert!(!ModularSlotKind::Fabricator.is_weapon());

    assert_eq!(
        ModularSlotKind::SmallGunT2.required_base_slot(),
        Some(ModularSlotKind::SmallGun)
    );
    assert_eq!(
        ModularSlotKind::GunTurretT2.required_base_slot(),
        Some(ModularSlotKind::GunTurret)
    );
    assert_eq!(
        ModularSlotKind::AaTurretT2.required_base_slot(),
        Some(ModularSlotKind::AaTurret)
    );
    assert_eq!(
        ModularSlotKind::AaFlak.required_base_slot(),
        Some(ModularSlotKind::AaTurret)
    );
    assert_eq!(
        ModularSlotKind::FabricatorT2.required_base_slot(),
        Some(ModularSlotKind::Fabricator)
    );
    assert_eq!(ModularSlotKind::Artillery.required_base_slot(), None);
    assert_eq!(ModularSlotKind::Lightning.required_base_slot(), None);
    assert_eq!(ModularSlotKind::Blink.required_base_slot(), None);

    assert_eq!(ModularSlotKind::Fabricator.income_per_cycle(), 5);
    assert_eq!(ModularSlotKind::FabricatorT2.income_per_cycle(), 10);
    assert_eq!(ModularSlotKind::SmallGun.income_per_cycle(), 0);
    assert_eq!(
        ModularSlotKind::Artillery.weapon_slot_key(),
        Some("artillery")
    );
    assert_eq!(
        ModularSlotKind::Lightning.weapon_slot_key(),
        Some("lightning")
    );
    assert_eq!(ModularSlotKind::ShieldGen.shield_pulse_amount(), 30);
    assert_eq!(ModularSlotKind::ShieldGen.shield_pulse_interval_ticks(), 60);
    assert_eq!(
        ModularSlotKind::ShieldGen.effective_shield_regen_per_sec(),
        Fixed::from_int(30)
    );
    assert_eq!(
        ModularSlotKind::ShieldGen.shield_regen_bonus_per_sec(),
        Fixed::ZERO
    );
    assert_eq!(ModularSlotKind::Speed.shield_pulse_amount(), 0);
    assert_eq!(ModularSlotKind::Speed.shield_pulse_interval_ticks(), 0);
    assert_eq!(
        ModularSlotKind::Speed.effective_shield_regen_per_sec(),
        Fixed::ZERO
    );
    assert_eq!(
        ModularSlotKind::Speed.shield_regen_bonus_per_sec(),
        Fixed::ZERO
    );

    // All 3 ModularSlotAction variants
    let actions = [
        ModularSlotAction::Install(ModularSlotKind::Artillery),
        ModularSlotAction::Upgrade(ModularSlotKind::FabricatorT2),
        ModularSlotAction::Reclaim,
    ];
    for act in actions {
        let pc = postcard::to_allocvec(&act).unwrap();
        assert_eq!(postcard::from_bytes::<ModularSlotAction>(&pc).unwrap(), act);
        let js = serde_json::to_string(&act).unwrap();
        assert_eq!(serde_json::from_str::<ModularSlotAction>(&js).unwrap(), act);
    }

    // MatchConfig defaults, bounds, shared_control, team_color_index, RallyMode
    let mut cfg = MatchConfig::default();
    assert_eq!(cfg.tick_hz, 60);
    assert_eq!(cfg.starting_credits, 4_000);
    assert_eq!(cfg.unit_cap_per_team, 1_000);
    assert!(cfg.nukes_enabled);
    assert!(!cfg.revealed_map);
    assert!(!cfg.shared_control);
    assert_eq!(cfg.game_mode, "standard_skirmish");
    assert_eq!(cfg.team_color_index(TeamId(0)), 0);
    assert_eq!(cfg.team_color_index(TeamId(1)), 1);
    assert_eq!(cfg.team_color_index(TeamId(7)), 7);
    cfg.shared_control = true;
    let json_cfg = serde_json::to_string(&cfg).unwrap();
    let dec_cfg: MatchConfig = serde_json::from_str(&json_cfg).unwrap();
    assert!(dec_cfg.shared_control);
    assert_eq!(dec_cfg, cfg);

    // All RallyMode & StartingUnitsPreset aliases
    for rm in [RallyMode::Move, RallyMode::AttackMove, RallyMode::Patrol] {
        let j = serde_json::to_string(&rm).unwrap();
        assert_eq!(serde_json::from_str::<RallyMode>(&j).unwrap(), rm);
    }
    for (s, expected) in [
        ("default", StartingUnitsPreset::Default),
        ("normal", StartingUnitsPreset::Default),
        ("1", StartingUnitsPreset::Default),
        ("2", StartingUnitsPreset::SmallArmy),
        ("3", StartingUnitsPreset::ThreeEngineers),
        ("4", StartingUnitsPreset::ThreeEngineersNoCc),
        ("5", StartingUnitsPreset::ExperimentalSpider),
        ("no_cc", StartingUnitsPreset::ThreeEngineersNoCc),
        ("spider", StartingUnitsPreset::ExperimentalSpider),
    ] {
        assert_eq!(StartingUnitsPreset::from_preset_str(s), Some(expected));
        assert_eq!(
            StartingUnitsPreset::from_preset_str(expected.as_str()),
            Some(expected)
        );
    }
    // PlayerSlot / PlayerControl
    let slot = PlayerSlot {
        id: PlayerId(2),
        team: TeamId(0),
        name: String::from("Observer"),
        control: PlayerControl::Observer,
        color_index: 2,
    };
    let s_json = serde_json::to_string(&slot).unwrap();
    assert_eq!(serde_json::from_str::<PlayerSlot>(&s_json).unwrap(), slot);
}

#[test]
fn all_6_registry_errors_and_weapon_traits_friendly_fire() {
    let w1 = sample_weapon(WeaponId(1), "core:cannon");
    let a1 = sample_ability(AbilityId(1), "core:blink");
    let u1 = sample_unit(
        UnitTypeId(1),
        "core:tank",
        vec![WeaponId(1)],
        vec![AbilityId(1)],
    );

    // 1. DuplicateUnitId
    let err = BakedRegistry::bake(
        vec![],
        vec![u1.clone(), u1.clone()],
        vec![w1.clone()],
        vec![a1.clone()],
    )
    .unwrap_err();
    assert_eq!(err, RegistryError::DuplicateUnitId(UnitTypeId(1)));
    assert!(err.to_string().contains("duplicate unit"));

    // 2. DuplicateWeaponId
    let err = BakedRegistry::bake(
        vec![],
        vec![u1.clone()],
        vec![w1.clone(), w1.clone()],
        vec![a1.clone()],
    )
    .unwrap_err();
    assert_eq!(err, RegistryError::DuplicateWeaponId(WeaponId(1)));
    assert!(err.to_string().contains("duplicate weapon"));

    // 3. DuplicateAbilityId
    let err = BakedRegistry::bake(
        vec![],
        vec![u1.clone()],
        vec![w1.clone()],
        vec![a1.clone(), a1.clone()],
    )
    .unwrap_err();
    assert_eq!(err, RegistryError::DuplicateAbilityId(AbilityId(1)));
    assert!(err.to_string().contains("duplicate ability"));

    // 4. UnknownWeaponRef
    let bad_w = sample_unit(UnitTypeId(2), "core:bad_w", vec![WeaponId(99)], vec![]);
    let err =
        BakedRegistry::bake(vec![], vec![bad_w], vec![w1.clone()], vec![a1.clone()]).unwrap_err();
    assert_eq!(
        err,
        RegistryError::UnknownWeaponRef {
            unit: UnitTypeId(2),
            weapon: WeaponId(99),
        }
    );
    assert!(err.to_string().contains("unknown weapon"));

    // 5. UnknownAbilityRef
    let bad_a = sample_unit(UnitTypeId(3), "core:bad_a", vec![], vec![AbilityId(77)]);
    let err =
        BakedRegistry::bake(vec![], vec![bad_a], vec![w1.clone()], vec![a1.clone()]).unwrap_err();
    assert_eq!(
        err,
        RegistryError::UnknownAbilityRef {
            unit: UnitTypeId(3),
            ability: AbilityId(77),
        }
    );
    assert!(err.to_string().contains("unknown ability"));

    // 6. DuplicateCodeName, UnknownUnitRef, and InvalidTurretWeaponIndex
    let dup_u = sample_unit(UnitTypeId(2), "core:tank", vec![WeaponId(1)], vec![]);
    let err = BakedRegistry::bake(
        vec![],
        vec![u1.clone(), dup_u],
        vec![w1.clone()],
        vec![a1.clone()],
    )
    .unwrap_err();
    assert_eq!(
        err,
        RegistryError::DuplicateCodeName {
            kind: "unit",
            code_name: String::from("core:tank"),
        }
    );

    let mut bad_build = sample_unit(UnitTypeId(4), "core:bad_build", vec![], vec![]);
    bad_build.traits.can_build = vec![UnitTypeId(404)];
    let err = BakedRegistry::bake(vec![], vec![bad_build], vec![w1.clone()], vec![a1.clone()])
        .unwrap_err();
    assert_eq!(
        err,
        RegistryError::UnknownUnitRef {
            unit: UnitTypeId(4),
            field: "can_build",
            target: UnitTypeId(404),
        }
    );

    let mut bad_revert = sample_unit(UnitTypeId(5), "core:bad_revert", vec![], vec![]);
    bad_revert.traits.revert_to = Some(UnitTypeId(405));
    let err = BakedRegistry::bake(vec![], vec![bad_revert], vec![w1.clone()], vec![a1.clone()])
        .unwrap_err();
    assert_eq!(
        err,
        RegistryError::UnknownUnitRef {
            unit: UnitTypeId(5),
            field: "revert_to",
            target: UnitTypeId(405),
        }
    );

    let mut bad_turret = sample_unit(UnitTypeId(6), "core:bad_turret", vec![WeaponId(1)], vec![]);
    bad_turret.traits.turrets.push(rw_types::TurretProto {
        name: String::from("oob"),
        weapon_index: 2,
        ..rw_types::TurretProto::default()
    });
    let err = BakedRegistry::bake(vec![], vec![bad_turret], vec![w1.clone()], vec![a1.clone()])
        .unwrap_err();
    assert_eq!(
        err,
        RegistryError::InvalidTurretWeaponIndex {
            unit: UnitTypeId(6),
            turret: String::from("oob"),
            weapon_index: 2,
            weapon_count: 1,
        }
    );

    // 7. Serialization variant formatting & equality
    let ser_err = RegistryError::Serialization(String::from("wire limit"));
    assert_eq!(
        ser_err,
        RegistryError::Serialization(String::from("wire limit"))
    );
    assert!(ser_err.to_string().contains("wire limit"));

    // Scoped & unscoped lookups + WeaponTraitsProto::friendly_fire
    let mut w_ff = w1;
    w_ff.traits.friendly_fire = Some(true);
    let reg = BakedRegistry::bake(
        vec![ModManifestMeta {
            mod_id: String::from("core"),
            version: String::from("1.0.0"),
            content_hash: [0xAB; 32],
        }],
        vec![u1],
        vec![w_ff.clone()],
        vec![a1],
    )
    .unwrap();
    assert!(reg.unit_by_code_name("core:tank").is_some());
    assert!(reg.unit_by_code_name("addon:tank").is_none());
    assert!(reg.weapon_by_code_name("addon:cannon").is_none());
    assert!(reg.ability_by_code_name("addon:blink").is_none());
    assert!(reg.unit_by_code_name("tank").is_some());
    assert!(reg.weapon_by_code_name("cannon").is_some());
    assert_eq!(
        reg.weapon(WeaponId(1)).unwrap().traits.friendly_fire,
        Some(true)
    );
    assert!(reg.ability_by_code_name("blink").is_some());
    assert!(reg.ability(AbilityId(1)).is_some());

    // JSON default for friendly_fire when omitted
    let traits_default: WeaponTraitsProto = serde_json::from_str("{}").unwrap();
    assert_eq!(traits_default.friendly_fire, None);
    let w_json = serde_json::to_string(&w_ff).unwrap();
    let w_dec: WeaponProto = serde_json::from_str(&w_json).unwrap();
    assert_eq!(w_dec.traits.friendly_fire, Some(true));
}

#[test]
fn all_5_ticket_codec_errors_6_checksum_subsystems_and_nat_signal_kinds() {
    // 1. MissingPrefix
    assert_eq!(
        RoomTicket::decode_rw1("invalid"),
        Err(TicketCodecError::MissingPrefix)
    );
    // 2. InvalidBase64
    assert_eq!(
        RoomTicket::decode_rw1(&format!("{ROOM_TICKET_PREFIX}!!!not_base64!!!")),
        Err(TicketCodecError::InvalidBase64)
    );
    // 3. Postcard (valid base64url, truncated/corrupt postcard payload)
    let postcard_err = RoomTicket::decode_rw1(&format!("{ROOM_TICKET_PREFIX}AA")).unwrap_err();
    assert!(matches!(postcard_err, TicketCodecError::Postcard(_)));
    // 4. UnsupportedVersion
    let bad_ver_ticket = RoomTicket {
        version: ROOM_TICKET_VERSION.wrapping_add(7),
        room_code: String::from("VER-9999"),
        host_peer: PeerId([0x44; 32]),
        mode: P2pMode::DirectTicket,
        direct_addrs: vec![String::from("127.0.0.1:9000")],
        nostr_relays: vec![],
        cert_fingerprint: [0x11; 32],
        map_hash: [0x22; 32],
        mod_registry_hash: [0x33; 32],
    };
    let encoded_bad_ver = bad_ver_ticket.encode_rw1().unwrap();
    assert_eq!(
        RoomTicket::decode_rw1(&encoded_bad_ver),
        Err(TicketCodecError::UnsupportedVersion {
            found: ROOM_TICKET_VERSION.wrapping_add(7)
        })
    );
    // 5. InvalidHex (wrong length + non-hex chars)
    assert_eq!(PeerId::from_hex("abcd"), Err(TicketCodecError::InvalidHex));
    assert_eq!(
        PeerId::from_hex(&"z".repeat(64)),
        Err(TicketCodecError::InvalidHex)
    );
    // Uppercase hex also accepted
    let peer_upper = PeerId::from_hex(&"AB".repeat(32)).unwrap();
    assert_eq!(peer_upper, PeerId([0xAB; 32]));
    assert!(format!("{peer_upper:?}").starts_with("PeerId("));

    // All 6 ChecksumSubsystem variants in first_divergence
    let base = SimChecksums::compute(Tick(60), [1; 32], [2; 32], [3; 32], [4; 32], [5; 32]);
    assert_eq!(base.first_divergence(&base), None);

    let d_units = SimChecksums::compute(Tick(60), [9; 32], [2; 32], [3; 32], [4; 32], [5; 32]);
    assert_eq!(
        base.first_divergence(&d_units),
        Some(ChecksumSubsystem::Units)
    );

    let d_econ = SimChecksums::compute(Tick(60), [1; 32], [9; 32], [3; 32], [4; 32], [5; 32]);
    assert_eq!(
        base.first_divergence(&d_econ),
        Some(ChecksumSubsystem::Economy)
    );

    let d_proj = SimChecksums::compute(Tick(60), [1; 32], [2; 32], [9; 32], [4; 32], [5; 32]);
    assert_eq!(
        base.first_divergence(&d_proj),
        Some(ChecksumSubsystem::Projectiles)
    );

    let d_rng = SimChecksums::compute(Tick(60), [1; 32], [2; 32], [3; 32], [9; 32], [5; 32]);
    assert_eq!(base.first_divergence(&d_rng), Some(ChecksumSubsystem::Rng));

    let d_mod = SimChecksums::compute(Tick(60), [1; 32], [2; 32], [3; 32], [4; 32], [9; 32]);
    assert_eq!(
        base.first_divergence(&d_mod),
        Some(ChecksumSubsystem::ModState)
    );

    // Overall mismatch while all 5 subsystem digests match (e.g. different tick)
    let d_overall = SimChecksums::compute(Tick(61), [1; 32], [2; 32], [3; 32], [4; 32], [5; 32]);
    assert_eq!(
        base.first_divergence(&d_overall),
        Some(ChecksumSubsystem::Overall)
    );

    // All 5 NatSignalKind variants including DirectTicketFallbackHint
    let nat_kinds = [
        NatSignalKind::PunchOffer,
        NatSignalKind::PunchAnswer,
        NatSignalKind::ReflexiveCandidate,
        NatSignalKind::DirectTicketFallbackHint,
        NatSignalKind::KeepAlive,
    ];
    for kind in nat_kinds {
        let env = NatSignalEnvelope {
            room_code: String::from("ROOM-1234"),
            from_peer: PeerId([1; 32]),
            to_peer: PeerId([2; 32]),
            nonce: 42,
            kind,
            endpoints: vec![String::from("192.168.1.5:40000")],
            cert_fingerprint: [3; 32],
            timestamp_unix_s: 1_700_000_000,
        };
        let bytes = postcard::to_allocvec(&env).unwrap();
        assert_eq!(
            postcard::from_bytes::<NatSignalEnvelope>(&bytes).unwrap(),
            env
        );
    }

    // P2pTransportConfig, NostrLobbyEvent, LockstepTurn
    let p2p_cfg = P2pTransportConfig::default();
    assert_eq!(p2p_cfg.mode, P2pMode::NostrP2p);
    assert_eq!(p2p_cfg.nostr_relays.len(), DEFAULT_NOSTR_RELAYS.len());
    let lobby = NostrLobbyEvent {
        id: [7; 32],
        pubkey: PeerId([8; 32]),
        created_at: 1_700_000_123,
        kind: rw_types::NOSTR_KIND_LOBBY_BEACON,
        room_code: String::from("NEON-01"),
        host_name: String::from("Host"),
        map_id: String::from("twin_bridges"),
        mod_registry_hash: [9; 32],
        player_count: 1,
        max_players: 2,
        ticket_rw1: String::from("rw1:test"),
        sig: vec![0xAA; 64],
    };
    let turn = LockstepTurn {
        tick: Tick(12),
        input_delay_ticks: 6,
        player: PlayerId(0),
        commands: vec![],
        checksum: Some(base),
    };
    assert_eq!(
        postcard::from_bytes::<NostrLobbyEvent>(&postcard::to_allocvec(&lobby).unwrap()).unwrap(),
        lobby
    );
    assert_eq!(
        postcard::from_bytes::<LockstepTurn>(&postcard::to_allocvec(&turn).unwrap()).unwrap(),
        turn
    );
}

#[test]
fn ids_domain_and_theme_complete_coverage() {
    // ids.rs: Tick::advancing, checked_sub, next, ProjectileId::new
    assert_eq!(Tick::ZERO.next(), Tick(1));
    assert_eq!(Tick(10).advancing(50), Tick(60));
    assert_eq!(Tick(u64::MAX).advancing(10), Tick(u64::MAX));
    assert_eq!(Tick(100).checked_sub(Tick(40)), Some(60));
    assert_eq!(Tick(10).checked_sub(Tick(40)), None);
    assert_eq!(
        ProjectileId::new(7, 3),
        ProjectileId {
            index: 7,
            generation: 3
        }
    );

    // domain.rs: all PlacementIntent (9), TargetPriority (7), AiPosture (8), TerrainKind (9)
    let intents = [
        PlacementIntent::Extractor,
        PlacementIntent::PowerPlant,
        PlacementIntent::Factory,
        PlacementIntent::TurretFrontline,
        PlacementIntent::AntiAirNet,
        PlacementIntent::AntiNukeSilo,
        PlacementIntent::Radar,
        PlacementIntent::RepairBay,
        PlacementIntent::StagingRally,
    ];
    assert_eq!(intents.len(), 9);
    for intent in intents {
        let b = postcard::to_allocvec(&intent).unwrap();
        assert_eq!(postcard::from_bytes::<PlacementIntent>(&b).unwrap(), intent);
    }

    let priorities = [
        TargetPriority::Nearest,
        TargetPriority::HighestThreat,
        TargetPriority::LowestHealth,
        TargetPriority::AntiAir,
        TargetPriority::AntiArmor,
        TargetPriority::Structure,
        TargetPriority::Experimental,
    ];
    assert_eq!(priorities.len(), 7);
    for prio in priorities {
        let b = postcard::to_allocvec(&prio).unwrap();
        assert_eq!(postcard::from_bytes::<TargetPriority>(&b).unwrap(), prio);
    }

    let postures = [
        AiPosture::Boom,
        AiPosture::Harass,
        AiPosture::Turtle,
        AiPosture::TimingPush,
        AiPosture::AllIn,
        AiPosture::TechRush,
        AiPosture::CounterAir,
        AiPosture::CounterNaval,
    ];
    assert_eq!(postures.len(), 8);
    for posture in postures {
        let b = postcard::to_allocvec(&posture).unwrap();
        assert_eq!(postcard::from_bytes::<AiPosture>(&b).unwrap(), posture);
    }

    let terrains = [
        TerrainKind::IndustrialFloor,
        TerrainKind::AshSand,
        TerrainKind::DeepWater,
        TerrainKind::ShallowWater,
        TerrainKind::MegastructureCliff,
        TerrainKind::MoltenSlag,
        TerrainKind::AcidSwamp,
        TerrainKind::Bridge,
        TerrainKind::ResourceNode,
    ];
    assert_eq!(terrains.len(), 9);
    assert_eq!(PERF_BUDGETS.max_game_ram_mb, 250);
    assert_eq!(PERF_BUDGETS.max_vram_mb, 150);
    assert_eq!(PERF_BUDGETS.max_draw_calls_per_frame, 20);
    assert_eq!(PERF_BUDGETS.p99_sim_tick_ms, 8);
    assert_eq!(PERF_BUDGETS.stress_unit_count, 5_000);

    // theme.rs: Rgba8::from_rgba / to_f32_array & BiomeKind
    let col = Rgba8::from_rgba(0xFF, 0x80, 0x00, 0x40);
    assert_eq!(
        (col.r(), col.g(), col.b(), col.a()),
        (0xFF, 0x80, 0x00, 0x40)
    );
    let arr = col.to_f32_array();
    assert!((arr[0] - 1.0).abs() < 1e-6);
    assert!((arr[1] - (128.0 / 255.0)).abs() < 1e-6);
    assert_eq!(arr[2], 0.0);
    assert!((arr[3] - (64.0 / 255.0)).abs() < 1e-6);

    assert_eq!(BiomeKind::default(), BiomeKind::NeonRidge);
    assert_eq!(
        WinCondition::default(),
        WinCondition::AllFactoriesAndBuilders
    );
    assert_eq!(FogMode::default(), FogMode::Los);
}

#[test]
fn stock_start_ids_keep_lobby_order_separate_from_wire_discriminants() {
    use StartingUnitsPreset as Preset;
    let menu = [
        Preset::Default,
        Preset::SmallArmy,
        Preset::ThreeEngineers,
        Preset::ThreeEngineersNoCc,
        Preset::FlyingFortress,
        Preset::SupportHovertank,
        Preset::ExperimentalSpider,
        Preset::ModularSpider,
    ];
    assert_eq!(Preset::STOCK_MENU_ORDER, menu);
    assert_eq!(
        [1, 2, 3, 4, 100, 101, 102, 103].map(Preset::from_stock_id),
        menu
    );
    assert_eq!(Preset::from_stock_id(5), Preset::ExperimentalSpider);
    for id in [i32::MIN, -99, -1, 0, 1, 6, 7, 8, 10] {
        assert_eq!(Preset::from_stock_id(id), Preset::Default);
    }
    for id in [9, 11, 104, i32::MAX] {
        assert_eq!(Preset::from_stock_id(id), Preset::CustomNone);
    }
    assert_eq!(
        Preset::from_preset_str(Preset::CustomNone.as_str()),
        Some(Preset::CustomNone)
    );
    for (preset, index) in menu.into_iter().zip([0, 1, 2, 3, 6, 7, 4, 5]) {
        assert_eq!(postcard::to_stdvec(&preset).unwrap(), [index]);
    }
}

#[test]
fn config_requires_explicit_fields_and_normalizes_cap_without_mutation() {
    let mut cfg = MatchConfig::default();
    assert!(!cfg.elevation_tactics);
    let mut incomplete = serde_json::to_value(&cfg).unwrap();
    incomplete
        .as_object_mut()
        .unwrap()
        .remove("elevation_tactics");
    assert!(
        serde_json::from_value::<MatchConfig>(incomplete).is_err(),
        "MatchConfig must reject missing required wire fields"
    );
    let mut incomplete_rules = serde_json::to_value(rw_types::ModeRules::default()).unwrap();
    incomplete_rules
        .as_object_mut()
        .unwrap()
        .remove("tech_level_cap");
    assert!(
        serde_json::from_value::<rw_types::ModeRules>(incomplete_rules).is_err(),
        "ModeRules must reject missing required wire fields"
    );
    cfg.elevation_tactics = true;
    let bytes = postcard::to_stdvec(&cfg).unwrap();
    assert_eq!(postcard::from_bytes::<MatchConfig>(&bytes).unwrap(), cfg);
    for (raw, expected) in [(0, 1), (1, 1), (250, 250), (u32::MAX, u32::MAX)] {
        cfg.unit_cap_per_team = raw;
        assert_eq!(cfg.effective_unit_cap(), expected);
        assert_eq!(cfg.unit_cap_per_team, raw);
    }
}

#[test]
fn sparse_authored_registry_records_leave_optional_overrides_unset() {
    use rw_types::registry::{ProjectileFlightProto, TurretProto, UnitDefaults};
    assert_eq!(
        serde_json::from_str::<UnitTraitsProto>("{}").unwrap(),
        UnitTraitsProto::default()
    );
    assert_eq!(
        serde_json::from_str::<WeaponTraitsProto>("{}").unwrap(),
        WeaponTraitsProto::default()
    );
    assert_eq!(
        serde_json::from_str::<UnitDefaults>("{}").unwrap(),
        UnitDefaults::default()
    );
    assert_eq!(
        serde_json::from_str::<ProjectileFlightProto>("{}").unwrap(),
        ProjectileFlightProto::default()
    );
    assert_eq!(
        serde_json::from_str::<TurretProto>(r#"{"name":"main"}"#).unwrap(),
        TurretProto {
            name: "main".into(),
            ..TurretProto::default()
        }
    );
    assert_eq!(
        serde_json::from_str::<AbilityProto>(
            r#"{"id":1,"code_name":"legacy","cooldown_ticks":300,"energy_cost":0,"range":655360}"#
        )
        .unwrap(),
        sample_ability(AbilityId(1), "legacy")
    );
}

#[test]
fn p2dm005_bake_canonicalizes_negative_zero_rejects_non_finite_and_validates_links() {
    use rw_types::registry::TurretProto;

    // 1. -0.0_f32 and +0.0_f32 MUST produce identical content_hash digests.
    let mut unit_pos = sample_unit(UnitTypeId(1), "core:tank", vec![WeaponId(1)], vec![]);
    unit_pos.traits.target_height = Some(0.0_f32);
    unit_pos.traits.turrets = vec![TurretProto {
        name: "main".into(),
        weapon_index: 0,
        aim_offset_spread: Some(0.0_f32),
        ..TurretProto::default()
    }];
    let mut unit_neg = unit_pos.clone();
    unit_neg.traits.target_height = Some(-0.0_f32);
    unit_neg.traits.turrets[0].aim_offset_spread = Some(-0.0_f32);

    let weapon = sample_weapon(WeaponId(1), "core:cannon");
    let reg_pos =
        BakedRegistry::bake(vec![], vec![unit_pos], vec![weapon.clone()], vec![]).unwrap();
    let reg_neg =
        BakedRegistry::bake(vec![], vec![unit_neg], vec![weapon.clone()], vec![]).unwrap();
    assert_eq!(reg_pos.content_hash, reg_neg.content_hash);
    assert_eq!(
        reg_neg.units[0].traits.target_height.map(f32::to_bits),
        Some(0.0_f32.to_bits())
    );
    assert_eq!(
        reg_neg.units[0].traits.turrets[0]
            .aim_offset_spread
            .map(f32::to_bits),
        Some(0.0_f32.to_bits())
    );

    // 2. NaN and Infinity MUST be rejected with RegistryError::NonFiniteFloat.
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut u_bad = sample_unit(UnitTypeId(1), "core:bad_f32", vec![WeaponId(1)], vec![]);
        u_bad.traits.move_acceleration = Some(bad);
        assert!(matches!(
            BakedRegistry::bake(vec![], vec![u_bad], vec![weapon.clone()], vec![]),
            Err(RegistryError::NonFiniteFloat {
                kind: "unit",
                field: "move_acceleration",
                ..
            })
        ));
    }

    // 3. Unknown turret parent & cyclic parent links MUST be rejected.
    let mut u_bad_parent = sample_unit(UnitTypeId(1), "core:u", vec![WeaponId(1)], vec![]);
    u_bad_parent.traits.turrets = vec![TurretProto {
        name: "child".into(),
        parent: Some("ghost".into()),
        weapon_index: 0,
        ..TurretProto::default()
    }];
    assert!(matches!(
        BakedRegistry::bake(vec![], vec![u_bad_parent], vec![weapon.clone()], vec![]),
        Err(RegistryError::InvalidTurretParent { .. })
    ));

    let mut u_cycle = sample_unit(UnitTypeId(1), "core:u", vec![WeaponId(1)], vec![]);
    u_cycle.traits.turrets = vec![
        TurretProto {
            name: "a".into(),
            parent: Some("b".into()),
            weapon_index: 0,
            ..TurretProto::default()
        },
        TurretProto {
            name: "b".into(),
            parent: Some("a".into()),
            weapon_index: 0,
            ..TurretProto::default()
        },
    ];
    assert!(matches!(
        BakedRegistry::bake(vec![], vec![u_cycle], vec![weapon.clone()], vec![]),
        Err(RegistryError::CyclicTurretLink {
            field: "parent",
            ..
        })
    ));

    // 4. Out-of-bounds link_reload_with and cyclic link_delay_master MUST be rejected.
    let mut u_oob_link = sample_unit(UnitTypeId(1), "core:u", vec![WeaponId(1)], vec![]);
    u_oob_link.traits.turrets = vec![TurretProto {
        name: "a".into(),
        weapon_index: 0,
        link_reload_with: Some(5),
        ..TurretProto::default()
    }];
    assert!(matches!(
        BakedRegistry::bake(vec![], vec![u_oob_link], vec![weapon.clone()], vec![]),
        Err(RegistryError::InvalidTurretLinkIndex {
            field: "link_reload_with",
            ..
        })
    ));

    let mut u_delay_cycle = sample_unit(UnitTypeId(1), "core:u", vec![WeaponId(1)], vec![]);
    u_delay_cycle.traits.turrets = vec![
        TurretProto {
            name: "a".into(),
            weapon_index: 0,
            link_delay_master: Some(1),
            ..TurretProto::default()
        },
        TurretProto {
            name: "b".into(),
            weapon_index: 0,
            link_delay_master: Some(0),
            ..TurretProto::default()
        },
    ];
    assert!(matches!(
        BakedRegistry::bake(vec![], vec![u_delay_cycle], vec![weapon.clone()], vec![]),
        Err(RegistryError::CyclicTurretLink {
            field: "link_delay_master",
            ..
        })
    ));

    // 5. Dangling string cross-references MUST be rejected.
    let mut w_bad_child = weapon.clone();
    w_bad_child.traits.spawn_on_expiry_weapon = Some("core:missing_child".into());
    assert!(matches!(
        BakedRegistry::bake(vec![], vec![], vec![w_bad_child], vec![]),
        Err(RegistryError::UnknownWeaponCodeRef {
            field: "spawn_on_expiry_weapon",
            ..
        })
    ));

    let mut a_bad_transform = sample_ability(AbilityId(1), "core:morph");
    a_bad_transform.transform_target = Some("core:missing_unit".into());
    assert!(matches!(
        BakedRegistry::bake(vec![], vec![], vec![weapon.clone()], vec![a_bad_transform]),
        Err(RegistryError::UnknownUnitCodeRef {
            field: "transform_target",
            ..
        })
    ));

    let mut a_bad_spawn = sample_ability(AbilityId(1), "core:drop");
    a_bad_spawn.spawn_unit = Some("core:missing_pod".into());
    assert!(matches!(
        BakedRegistry::bake(vec![], vec![], vec![weapon], vec![a_bad_spawn]),
        Err(RegistryError::UnknownUnitCodeRef {
            field: "spawn_unit",
            ..
        })
    ));
}

#[test]
fn p2dm011_room_ticket_decode_rejects_oversized_payload_before_base64() {
    use rw_types::MAX_ROOM_TICKET_ENCODED_BYTES;
    let oversized = format!(
        "{}{}",
        ROOM_TICKET_PREFIX,
        "A".repeat(MAX_ROOM_TICKET_ENCODED_BYTES + 1)
    );
    assert_eq!(
        RoomTicket::decode_rw1(&oversized),
        Err(TicketCodecError::PayloadTooLarge {
            len: oversized.len(),
            max: MAX_ROOM_TICKET_ENCODED_BYTES,
        })
    );
}

#[test]
fn p3dm001_unit_traits_proto_and_baked_registry_postcard_round_trip() {
    // 1. Default UnitTraitsProto has `turn_rate_deg_per_tick == None` and MUST round-trip
    //    cleanly through non-self-describing `postcard` (as well as `serde_json`).
    let default_traits = UnitTraitsProto::default();
    assert_eq!(default_traits.turn_rate_deg_per_tick, None);
    let default_bytes = postcard::to_allocvec(&default_traits).unwrap();
    let (decoded_default, rem): (UnitTraitsProto, &[u8]) =
        postcard::take_from_bytes(&default_bytes).unwrap();
    assert_eq!(rem, b"");
    assert_eq!(decoded_default, default_traits);
    let default_json = serde_json::to_string(&default_traits).unwrap();
    assert_eq!(
        serde_json::from_str::<UnitTraitsProto>(&default_json).unwrap(),
        default_traits
    );

    // 2. UnitProto with `turn_rate_deg_per_tick: None` and `Some(3.0)` round-trip identically.
    let weapon = sample_weapon(WeaponId(1), "core:cannon");
    let ability = sample_ability(AbilityId(1), "core:blink");

    let mut unit_none = sample_unit(
        UnitTypeId(1),
        "mod:turn_none",
        vec![WeaponId(1)],
        vec![AbilityId(1)],
    );
    unit_none.traits.turn_rate_deg_per_tick = None;
    unit_none.traits.max_attack_range_px = Some(240.0);
    unit_none.traits.cargo_tags = vec![String::from("light")];

    let mut unit_some = sample_unit(UnitTypeId(2), "core:turn_some", vec![WeaponId(1)], vec![]);
    unit_some.traits.turn_rate_deg_per_tick = Some(3.0);
    unit_some.traits.max_attack_range_px = Some(320.0);

    for unit in [&unit_none, &unit_some] {
        let bytes = postcard::to_allocvec(unit).unwrap();
        let (decoded, remainder): (UnitProto, &[u8]) = postcard::take_from_bytes(&bytes).unwrap();
        assert_eq!(remainder, b"");
        assert_eq!(&decoded, unit);

        let json = serde_json::to_string(unit).unwrap();
        let decoded_json: UnitProto = serde_json::from_str(&json).unwrap();
        assert_eq!(&decoded_json, unit);
    }

    // 3. Full BakedRegistry containing BOTH `None` and `Some(...)` units round-trips cleanly
    //    through both `postcard` and `serde_json` while keeping `verify_hash()` intact.
    let reg = BakedRegistry::bake(
        vec![ModManifestMeta {
            mod_id: String::from("core"),
            version: String::from("0.1.0"),
            content_hash: [0x11; 32],
        }],
        vec![unit_none.clone(), unit_some.clone()],
        vec![weapon.clone()],
        vec![ability.clone()],
    )
    .unwrap();
    let reg_bytes = reg.to_postcard_bytes().unwrap();
    let (decoded_reg, rem): (BakedRegistry, &[u8]) = postcard::take_from_bytes(&reg_bytes).unwrap();
    assert_eq!(rem, b"");
    assert_eq!(decoded_reg, reg);
    assert!(decoded_reg.verify_hash());
    assert_eq!(BakedRegistry::from_postcard_bytes(&reg_bytes).unwrap(), reg);
    let mut with_trailing = reg_bytes;
    with_trailing.push(0xFF);
    assert!(matches!(
        BakedRegistry::from_postcard_bytes(&with_trailing),
        Err(RegistryError::Serialization(ref msg)) if msg.contains("trailing")
    ));

    let reg_json = serde_json::to_string(&reg).unwrap();
    let decoded_reg_json: BakedRegistry = serde_json::from_str(&reg_json).unwrap();
    assert_eq!(decoded_reg_json, reg);
    assert!(decoded_reg_json.verify_hash());

    // 4. Canonical hash injectivity: `turn_rate_deg_per_tick: None` vs `Some(0.0)` must differ.
    let mut unit_zero = unit_none;
    unit_zero.traits.turn_rate_deg_per_tick = Some(0.0);
    let reg_zero = BakedRegistry::bake(
        vec![ModManifestMeta {
            mod_id: String::from("core"),
            version: String::from("0.1.0"),
            content_hash: [0x11; 32],
        }],
        vec![unit_zero, unit_some],
        vec![weapon],
        vec![ability],
    )
    .unwrap();
    assert_ne!(reg.content_hash, reg_zero.content_hash);
}

#[test]
fn p3dm004_room_ticket_rejects_trailing_bytes_and_enforces_encode_limit() {
    use base64::Engine as _;
    use base64::engine::general_purpose::URL_SAFE_NO_PAD;
    use rw_types::MAX_ROOM_TICKET_ENCODED_BYTES;

    let base_ticket = RoomTicket {
        version: ROOM_TICKET_VERSION,
        room_code: String::from("NEON-7X4K"),
        host_peer: PeerId([0x44; 32]),
        mode: P2pMode::DirectTicket,
        direct_addrs: vec![String::from("127.0.0.1:9000")],
        nostr_relays: vec![],
        cert_fingerprint: [0x11; 32],
        map_hash: [0x22; 32],
        mod_registry_hash: [0x33; 32],
    };
    let valid_encoded = base_ticket.encode_rw1().unwrap();
    assert_eq!(RoomTicket::decode_rw1(&valid_encoded).unwrap(), base_ticket);

    // Appending 1 byte or 30 arbitrary bytes to the postcard payload must be rejected.
    let raw = URL_SAFE_NO_PAD
        .decode(valid_encoded.strip_prefix(ROOM_TICKET_PREFIX).unwrap())
        .unwrap();
    for suffix in [
        b"X".as_slice(),
        b"TRAILING_GARBAGE_BYTES_1234567".as_slice(),
    ] {
        let mut tampered = raw.clone();
        tampered.extend_from_slice(suffix);
        let mut reencoded = String::from(ROOM_TICKET_PREFIX);
        URL_SAFE_NO_PAD.encode_string(&tampered, &mut reencoded);
        let err = RoomTicket::decode_rw1(&reencoded).unwrap_err();
        assert!(
            matches!(err, TicketCodecError::Postcard(ref msg) if msg.contains("trailing")),
            "expected trailing-byte Postcard error for suffix len {}, got {err:?}",
            suffix.len()
        );
    }

    // Encoding a ticket exceeding MAX_ROOM_TICKET_ENCODED_BYTES must fail with PayloadTooLarge.
    let mut oversized_ticket = base_ticket.clone();
    oversized_ticket.room_code = "R".repeat(9_000);
    let err = oversized_ticket.encode_rw1().unwrap_err();
    assert!(
        matches!(
            err,
            TicketCodecError::PayloadTooLarge {
                len,
                max: MAX_ROOM_TICKET_ENCODED_BYTES
            } if len > MAX_ROOM_TICKET_ENCODED_BYTES
        ),
        "expected PayloadTooLarge from encode_rw1, got {err:?}"
    );

    // A ticket right near the limit (<= MAX_ROOM_TICKET_ENCODED_BYTES) still encodes & decodes.
    let mut large_valid = base_ticket;
    large_valid.room_code = "R".repeat(5_000);
    let large_encoded = large_valid.encode_rw1().unwrap();
    assert!(large_encoded.len() <= MAX_ROOM_TICKET_ENCODED_BYTES);
    assert_eq!(RoomTicket::decode_rw1(&large_encoded).unwrap(), large_valid);
}

#[test]
fn phase3_low9_baked_registry_rejects_duplicate_mod_ids() {
    #[derive(serde::Serialize)]
    struct CanonicalHashPayload<'a> {
        schema_version: u32,
        sim_tick_hz: u32,
        mods: &'a [ModManifestMeta],
        units: &'a [UnitProto],
        weapons: &'a [WeaponProto],
        abilities: &'a [AbilityProto],
    }

    let foo = ModManifestMeta {
        mod_id: String::from("foo"),
        version: String::from("1.0.0"),
        content_hash: [0xAB; 32],
    };

    // 1. `BakedRegistry::bake` rejects duplicate `mod_id` entries directly.
    assert_eq!(
        BakedRegistry::bake(
            vec![foo.clone(), foo.clone()],
            Vec::new(),
            Vec::new(),
            Vec::new(),
        ),
        Err(RegistryError::DuplicateModId(String::from("foo")))
    );

    // 2. Topological load order (non-alphabetical distinct mod_ids) remains valid.
    let distinct = BakedRegistry::bake(
        vec![
            ModManifestMeta {
                mod_id: String::from("zeta"),
                version: String::from("1.0.0"),
                content_hash: [0x01; 32],
            },
            ModManifestMeta {
                mod_id: String::from("alpha"),
                version: String::from("1.0.0"),
                content_hash: [0x02; 32],
            },
        ],
        Vec::new(),
        Vec::new(),
        Vec::new(),
    )
    .expect("distinct mods in topological order must bake");
    assert!(distinct.validate().is_ok());

    // 3. Hand-crafted registry with duplicate `foo v1.0.0` AND recomputed valid digest
    //    must still fail both `validate()` and `from_postcard_bytes()`.
    let mut tampered =
        BakedRegistry::bake(vec![foo.clone()], Vec::new(), Vec::new(), Vec::new()).unwrap();
    tampered.mods.push(foo);
    let canonical = postcard::to_stdvec(&CanonicalHashPayload {
        schema_version: tampered.schema_version,
        sim_tick_hz: tampered.sim_tick_hz,
        mods: &tampered.mods,
        units: &tampered.units,
        weapons: &tampered.weapons,
        abilities: &tampered.abilities,
    })
    .unwrap();
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"rw-baked-registry-v1");
    hasher.update(&canonical);
    tampered.content_hash = *hasher.finalize().as_bytes();
    assert!(
        tampered.verify_hash(),
        "test fixture must have a valid recomputed BLAKE3 digest"
    );

    assert_eq!(
        tampered.validate(),
        Err(RegistryError::DuplicateModId(String::from("foo")))
    );
    let raw = tampered.to_postcard_bytes().unwrap();
    assert_eq!(
        BakedRegistry::from_postcard_bytes(&raw),
        Err(RegistryError::DuplicateModId(String::from("foo")))
    );
}

#[test]
fn p4dm003_baked_registry_rejects_duplicate_non_empty_turret_names() {
    #[derive(serde::Serialize)]
    struct CanonicalHashPayload<'a> {
        schema_version: u32,
        sim_tick_hz: u32,
        mods: &'a [ModManifestMeta],
        units: &'a [UnitProto],
        weapons: &'a [WeaponProto],
        abilities: &'a [AbilityProto],
    }

    let weapon = sample_weapon(WeaponId(0), "core:cannon");
    let make_turret = |name: &str| rw_types::TurretProto {
        name: String::from(name),
        weapon_index: 0,
        ..rw_types::TurretProto::default()
    };

    // 1. Distinct non-empty turret names bake and validate cleanly.
    let mut ok_unit = sample_unit(UnitTypeId(0), "core:twin", vec![WeaponId(0)], Vec::new());
    ok_unit.traits.turrets = vec![make_turret("main"), make_turret("secondary")];
    let ok_reg = BakedRegistry::bake(Vec::new(), vec![ok_unit], vec![weapon.clone()], Vec::new())
        .expect("distinct turret names must bake");
    assert!(ok_reg.validate().is_ok());

    // 2. Duplicate non-empty turret names fail `BakedRegistry::bake`.
    let mut dup_unit = sample_unit(UnitTypeId(0), "core:dup", vec![WeaponId(0)], Vec::new());
    dup_unit.traits.turrets = vec![make_turret("main"), make_turret("main")];
    assert_eq!(
        BakedRegistry::bake(Vec::new(), vec![dup_unit], vec![weapon], Vec::new(),),
        Err(RegistryError::DuplicateTurretName {
            unit: UnitTypeId(0),
            turret: String::from("main"),
        })
    );

    // 3. Tampered / deserialized registry with duplicate turret names and a valid
    //    recomputed digest must fail both `validate()` and `from_postcard_bytes()`.
    let mut tampered = ok_reg;
    tampered.units[0].traits.turrets[1].name = String::from("main");
    let canonical = postcard::to_stdvec(&CanonicalHashPayload {
        schema_version: tampered.schema_version,
        sim_tick_hz: tampered.sim_tick_hz,
        mods: &tampered.mods,
        units: &tampered.units,
        weapons: &tampered.weapons,
        abilities: &tampered.abilities,
    })
    .unwrap();
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"rw-baked-registry-v1");
    hasher.update(&canonical);
    tampered.content_hash = *hasher.finalize().as_bytes();
    assert!(
        tampered.verify_hash(),
        "tampered fixture must carry a valid recomputed BLAKE3 digest"
    );

    assert_eq!(
        tampered.validate(),
        Err(RegistryError::DuplicateTurretName {
            unit: UnitTypeId(0),
            turret: String::from("main"),
        })
    );
    let raw = tampered.to_postcard_bytes().unwrap();
    assert_eq!(
        BakedRegistry::from_postcard_bytes(&raw),
        Err(RegistryError::DuplicateTurretName {
            unit: UnitTypeId(0),
            turret: String::from("main"),
        })
    );
}
