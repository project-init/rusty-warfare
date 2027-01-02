//! Frozen Wave 0 domain contracts for **Rusty Warfare**.
//!
//! This crate defines the single source of truth shared across the deterministic
//! `60 Hz` simulation (`rw-sim`), TOML/Luau modding (`rw-modding`), cyberpunk `wgpu`
//! renderer (`rw-render`), native skirmish AI (`rw-ai`), serverless
//! Nostr+QUIC P2P networking (`rw-net`), pure-Rust stdio MCP server (`rw-headless`),
//! and desktop client (`rw-client`).

#![forbid(unsafe_code)]

pub mod commands;
pub mod domain;
pub mod ids;
pub mod lut;
pub mod math;
pub mod net;
pub mod registry;
pub mod theme;

pub use commands::{
    AI_INCOME_PCT_EASY, AI_INCOME_PCT_HARD, AI_INCOME_PCT_IMPOSSIBLE, AI_INCOME_PCT_MEDIUM,
    AI_INCOME_PCT_VERY_EASY, AI_INCOME_PCT_VERY_HARD, AiDirective, CancelWorkTarget, FogMode,
    MAX_MATCH_PLAYERS, MAX_MATCH_TEAMS, MatchConfig, ModeRules, ModularSlotAction,
    ModularSlotCancelKind, ModularSlotKind, PingKind, PlayerCommand, PlayerControl, PlayerSlot,
    RallyMode, StampedCommand, StartingUnitsPreset, WinCondition,
};
pub use domain::{
    AiPosture, Formation, MoveDomain, PERF_BUDGETS, PerfBudgets, PlacementIntent, ProjectileKind,
    RoutePolicy, Stance, TargetPriority, TerrainKind, TerrainVisualMaterial,
};
pub use ids::{
    AbilityId, OrderId, PlayerId, ProjectileId, SquadId, TeamId, Tick, UnitId, UnitTypeId,
    WeaponId, WreckId,
};
pub use lut::{ATAN_LUT, SIN_LUT};
pub use math::{AngleFx, Fixed, RectFx, SIM_DT_FX, SIM_TICK_HZ, SIM_TICK_US, TilePos, Vec2Fx};
pub use net::{
    ChecksumSubsystem, DEFAULT_INPUT_DELAY_TICKS, DEFAULT_NOSTR_RELAYS, LockstepTurn,
    MAX_ROOM_TICKET_ENCODED_BYTES, NOSTR_KIND_LOBBY_BEACON, NOSTR_KIND_NAT_SIGNAL,
    NatSignalEnvelope, NatSignalKind, NostrLobbyEvent, P2pMode, P2pTransportConfig, PeerId,
    ROOM_TICKET_PREFIX, ROOM_TICKET_VERSION, RoomTicket, SimChecksums, TicketCodecError,
};
pub use registry::{
    AbilityEffect, AbilityParameters, AbilityProto, AntiNukeSpecProto, AreaDamageDomain,
    BakedRegistry, CargoMovement, CargoPolicyProto, LaserDefenseProto, ModManifestMeta,
    NukeSpecProto, REGISTRY_SCHEMA_VERSION, RegistryError, SteeringModel, TurretProto,
    UnitBehavior, UnitProto, UnitTraitsProto, WeaponBattery, WeaponOrigin, WeaponProto,
    WeaponTraitsProto,
};
pub use theme::{
    BiomeKind, BiomePalette, CYBERPUNK_HUD, ChassisSilhouette, HudThemeTokens,
    MAX_MOD_PNG_DECODED_BYTES, MAX_MOD_PNG_DIM, MAX_MOD_PNG_FILE_BYTES, Rgba8, StrategicIcon,
    TrailStyle, UnitVisualProto, WeaponVisualProto, WeaponVisualStyle,
};

/// Stock editor operations sharing a strict 50-pixel radius.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum SandboxBrush {
    /// Make fifty fresh copies per eligible source.
    Clone,
    /// Trigger ordinary destruction.
    Kill,
    /// Remove without death effects.
    Delete,
    /// Mark active queue heads ready for ordinary completion.
    FinishQueue,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sim_tick_hz_is_locked_at_60() {
        assert_eq!(SIM_TICK_HZ, 60);
        assert_eq!(SIM_TICK_US, 16_666);
        assert_eq!(SIM_DT_FX.to_raw(), 65_536 / 60);
        assert_eq!(Tick::from_secs(1), Tick(60));
        assert_eq!(Tick(60).elapsed_ms(), 1_000);
        assert_eq!(DEFAULT_INPUT_DELAY_TICKS, 6);
    }

    #[test]
    fn fixed_basic_arithmetic_and_sqrt() {
        let a = Fixed::from_int(3);
        let b = Fixed::from_int(4);
        assert_eq!(a + b, Fixed::from_int(7));
        assert_eq!(b - a, Fixed::ONE);
        assert_eq!(a * b, Fixed::from_int(12));
        assert_eq!(
            Fixed::from_int(10) / Fixed::from_int(4),
            Fixed::from_ratio(5, 2)
        );
        assert_eq!(Fixed::from_int(9).sqrt(), Fixed::from_int(3));
        assert_eq!(
            Fixed::from_int(2)
                .sqrt()
                .to_raw()
                .abs_diff(Fixed::SQRT_2.to_raw()),
            1
        );
        assert_eq!(Fixed::NEG_ONE.sqrt(), Fixed::ZERO);
    }

    #[test]
    fn fixed_min_lerp_dot_cross_never_overflow() {
        // Fixed::lerp at extreme endpoints would overflow i64 if diff * t used i64.
        let half = Fixed::HALF;
        let mid = Fixed::MIN.lerp(Fixed::MAX, half);
        assert!(
            mid.to_raw().abs() <= 1,
            "midpoint of [MIN, MAX] should be near 0, got {mid:?}"
        );
        assert_eq!(Fixed::MIN.lerp(Fixed::MAX, Fixed::ZERO), Fixed::MIN);
        assert_eq!(Fixed::MIN.lerp(Fixed::MAX, Fixed::ONE), Fixed::MAX);
        assert_eq!(Fixed::MIN.lerp(Fixed::MAX, Fixed::MIN), Fixed::MIN);
        assert_eq!(Fixed::MIN.lerp(Fixed::MAX, Fixed::MAX), Fixed::MAX);
        assert_eq!(Fixed::MAX.lerp(Fixed::MIN, Fixed::MIN), Fixed::MAX);
        assert_eq!(Fixed::MAX.lerp(Fixed::MIN, Fixed::MAX), Fixed::MIN);

        // Vec2Fx::dot at (MIN, MIN) . (MIN, MIN) = 2 * 2^62 = 2^63, which overflows i64!
        let vmin = Vec2Fx::new(Fixed::MIN, Fixed::MIN);
        assert_eq!(vmin.dot(vmin), Fixed::MAX);
        assert_eq!(vmin.dot(Vec2Fx::new(Fixed::MAX, Fixed::MAX)), Fixed::MIN);

        // Vec2Fx::cross at extreme MIN/MAX corners
        let v_a = Vec2Fx::new(Fixed::MIN, Fixed::MAX);
        let v_b = Vec2Fx::new(Fixed::MIN, Fixed::MIN);
        assert_eq!(v_a.cross(v_b), Fixed::MAX);
        assert_eq!(v_b.cross(v_a), Fixed::MIN);
    }

    #[test]
    fn vec2_clamp_length_and_normalize_exceeding_fixed_max() {
        // (30_000, 30_000) has true magnitude ~42_426.4 > Fixed::MAX (32_767.99998).
        let huge = Vec2Fx::from_ints(30_000, 30_000);
        assert_eq!(huge.length(), Fixed::MAX);
        assert!(huge.length_raw_u128() > u128::from(i32::MAX.unsigned_abs()));

        let clamped = huge.clamp_length(Fixed::from_int(10));
        let expected_comp = Fixed::from_int(10).saturating_div(Fixed::SQRT_2);
        assert!(
            clamped.x.to_raw().abs_diff(expected_comp.to_raw()) <= 4,
            "clamped.x={:?}, expected={:?}",
            clamped.x,
            expected_comp
        );
        assert!(
            clamped.y.to_raw().abs_diff(expected_comp.to_raw()) <= 4,
            "clamped.y={:?}, expected={:?}",
            clamped.y,
            expected_comp
        );
        assert!(
            clamped
                .length()
                .to_raw()
                .abs_diff(Fixed::from_int(10).to_raw())
                <= 4,
            "clamped length should be ~10.0, got {:?}",
            clamped.length()
        );

        // Normalize (Fixed::MIN, Fixed::MIN) without overflow
        let norm_min = Vec2Fx::new(Fixed::MIN, Fixed::MIN).normalized_or_zero();
        let expected_neg = -Fixed::ONE.saturating_div(Fixed::SQRT_2);
        assert!(norm_min.x.to_raw().abs_diff(expected_neg.to_raw()) <= 4);
        assert!(norm_min.y.to_raw().abs_diff(expected_neg.to_raw()) <= 4);
        assert_eq!(Vec2Fx::ZERO.normalized_or_zero(), Vec2Fx::ZERO);
    }

    #[test]
    fn lut_sin_cos_and_atan2_accuracy() {
        assert_eq!(SIN_LUT.len(), 1024);
        assert_eq!(ATAN_LUT.len(), 257);

        // Cardinal angles are exact
        assert_eq!(AngleFx::ZERO.sin(), Fixed::ZERO);
        assert_eq!(AngleFx::ZERO.cos(), Fixed::ONE);
        assert_eq!(AngleFx::QUARTER_TURN.sin(), Fixed::ONE);
        assert_eq!(AngleFx::QUARTER_TURN.cos(), Fixed::ZERO);
        assert_eq!(AngleFx::HALF_TURN.sin(), Fixed::ZERO);
        assert_eq!(AngleFx::HALF_TURN.cos(), Fixed::NEG_ONE);
        assert_eq!(AngleFx::THREE_QUARTER_TURN.sin(), Fixed::NEG_ONE);
        assert_eq!(AngleFx::THREE_QUARTER_TURN.cos(), Fixed::ZERO);

        // Sweep 360 degrees: verify sin/cos accuracy against f64 reference (< 0.001)
        // and verify atan2 round-trip across all 8 octants (< 0.15 degrees = ~27 units).
        for deg in 0_i32..360 {
            let angle = AngleFx::from_degrees_int(deg);
            let rad = f64::from(angle.to_raw()) * core::f64::consts::TAU / 65_536.0;
            let sin_err = (angle.sin().to_f64() - rad.sin()).abs();
            let cos_err = (angle.cos().to_f64() - rad.cos()).abs();
            assert!(sin_err < 0.001, "sin error {sin_err} at {deg} deg");
            assert!(cos_err < 0.001, "cos error {cos_err} at {deg} deg");

            let recovered = AngleFx::atan2(angle.sin(), angle.cos());
            let delta = angle.shortest_delta(recovered).unsigned_abs();
            assert!(delta <= 20, "atan2 round-trip error {delta} at {deg} deg");
        }

        // Fixed::MIN quadrant edge case for atan2
        let diag_min = AngleFx::atan2(Fixed::MIN, Fixed::MIN);
        assert!(
            diag_min
                .shortest_delta(AngleFx::from_raw(32_768 + 8_192))
                .unsigned_abs()
                <= 4
        );
    }

    #[test]
    fn tile_pos_and_rect_fx_operations() {
        let tile_size = Fixed::from_int(32);
        let tile = TilePos::new(3, 5);
        let center = tile.to_world_center(tile_size);
        assert_eq!(center, Vec2Fx::from_ints(112, 176));
        assert_eq!(TilePos::from_world(center, tile_size), tile);
        assert_eq!(tile.manhattan_distance(TilePos::new(1, 2)), 5);
        assert_eq!(tile.chebyshev_distance(TilePos::new(1, 2)), 3);

        let rect =
            RectFx::from_center_half_extents(Vec2Fx::from_ints(10, 20), Vec2Fx::from_ints(5, 4));
        assert_eq!(rect.width(), Fixed::from_int(10));
        assert_eq!(rect.height(), Fixed::from_int(8));
        assert_eq!(rect.center(), Vec2Fx::from_ints(10, 20));
        assert!(rect.contains(Vec2Fx::from_ints(15, 24)));
        assert!(!rect.contains(Vec2Fx::from_ints(16, 20)));
        assert!(rect.intersects(rect.expand(Fixed::ONE)));
    }

    #[test]
    fn cyberpunk_biomes_and_hud_tokens_are_valid() {
        let biomes = [
            BiomeKind::NeonRidge,
            BiomeKind::AshDesert,
            BiomeKind::SlagCaldera,
            BiomeKind::AcidWetlands,
            BiomeKind::DarkArchipelago,
            BiomeKind::ToxicHighlands,
        ];
        for biome in biomes {
            let pal = biome.palette();
            assert_eq!(pal.biome, biome);
            // Dark dystopian surfaces keep luminance low so neon accents pop
            assert!(pal.surface_base.r() < 0x40);
            assert!(pal.surface_base.g() < 0x40);
            assert!(pal.surface_base.b() < 0x40);
            assert_eq!(pal.hazard_accent.a(), 0xFF);
        }
        assert_eq!(CYBERPUNK_HUD.team_palette.len(), 10);
        assert_eq!(CYBERPUNK_HUD.team_color(8), CYBERPUNK_HUD.team_palette[8]);
        assert_eq!(CYBERPUNK_HUD.team_color(9), CYBERPUNK_HUD.team_palette[9]);
        assert_eq!(CYBERPUNK_HUD.team_color(10), CYBERPUNK_HUD.team_palette[0]);
        assert_eq!(CYBERPUNK_HUD.accent_cyan, Rgba8::from_rgb(0x00, 0xE5, 0xFF));
    }

    #[test]
    fn room_ticket_rw1_round_trip_and_peer_id_hex() {
        let peer = PeerId([0xAB; 32]);
        let hex = peer.to_hex();
        assert_eq!(hex.len(), 64);
        assert_eq!(PeerId::from_hex(&hex).unwrap(), peer);

        let ticket = RoomTicket {
            version: ROOM_TICKET_VERSION,
            room_code: String::from("NEON-7X4K"),
            host_peer: peer,
            mode: P2pMode::NostrP2p,
            direct_addrs: vec![String::from("192.168.1.42:37777")],
            nostr_relays: DEFAULT_NOSTR_RELAYS
                .iter()
                .map(|s| (*s).to_owned())
                .collect(),
            cert_fingerprint: [0x11; 32],
            map_hash: [0x22; 32],
            mod_registry_hash: [0x33; 32],
        };

        let encoded = ticket.encode_rw1().unwrap();
        assert!(encoded.starts_with(ROOM_TICKET_PREFIX));
        let decoded = RoomTicket::decode_rw1(&encoded).unwrap();
        assert_eq!(decoded, ticket);

        assert_eq!(
            RoomTicket::decode_rw1("bad-prefix"),
            Err(TicketCodecError::MissingPrefix)
        );
    }

    #[test]
    fn sim_checksums_pinpoint_divergence() {
        let base = SimChecksums::compute(Tick(120), [1; 32], [2; 32], [3; 32], [4; 32], [5; 32]);
        assert_eq!(base.first_divergence(&base), None);

        let econ_diff =
            SimChecksums::compute(Tick(120), [1; 32], [9; 32], [3; 32], [4; 32], [5; 32]);
        assert_eq!(
            base.first_divergence(&econ_diff),
            Some(ChecksumSubsystem::Economy)
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn baked_registry_blake3_hash_is_order_independent_and_validated() {
        let weapon = WeaponProto {
            id: WeaponId(1),
            code_name: String::from("railgun_mk1"),
            kind: ProjectileKind::Ballistic,
            damage: 45,
            splash_radius: Fixed::ZERO,
            range: Fixed::from_int(14),
            reload_ticks: 90,
            projectile_speed: Fixed::from_int(36),
            can_target_domains: vec![MoveDomain::Land, MoveDomain::Hover],
            visual: WeaponVisualProto {
                style: WeaponVisualStyle::RailgunSlug,
                neon_glow: CYBERPUNK_HUD.accent_cyan,
                core_color: Rgba8::from_rgb(0xFF, 0xFF, 0xFF),
                muzzle_flash: CYBERPUNK_HUD.accent_cyan,
                impact_ring: CYBERPUNK_HUD.accent_magenta,
                trail_width: Fixed::from_ratio(1, 4),
                emissive_intensity: Fixed::TWO,
                sfx: None,
            },
            traits: WeaponTraitsProto::default(),
        };
        let ability = AbilityProto {
            id: AbilityId(1),
            code_name: String::from("emp_pulse"),
            cooldown_ticks: 600,
            energy_cost: 100,
            range: Fixed::from_int(8),
            ..AbilityProto::default()
        };
        let unit_a = UnitProto {
            id: UnitTypeId(1),
            code_name: String::from("vanguard_tank"),
            display_name: String::from("Vanguard Rail-Tank"),
            move_domain: MoveDomain::Land,
            max_hp: 420,
            max_shield: 80,
            cost_credits: 500,
            build_time_ticks: 360,
            move_speed: Fixed::from_int(4),
            turn_rate_per_tick: 512,
            radius: Fixed::from_ratio(3, 4),
            sight_range: Fixed::from_int(16),
            weapons: vec![WeaponId(1)],
            abilities: vec![AbilityId(1)],
            visual: UnitVisualProto {
                silhouette: ChassisSilhouette::TrackedHull,
                primary_gunmetal: Rgba8::from_rgb(0x1E, 0x24, 0x30),
                secondary_plate: Rgba8::from_rgb(0x2F, 0x38, 0x4A),
                neon_accent: CYBERPUNK_HUD.accent_cyan,
                emissive_intensity: Fixed::ONE,
                trail_style: TrailStyle::SlagSpark,
                strategic_icon: StrategicIcon::Tank,
                scale: Fixed::ONE,
                sprite: None,
            },
            traits: UnitTraitsProto::default(),
        };
        let unit_b = UnitProto {
            id: UnitTypeId(2),
            code_name: String::from("wraith_gunship"),
            display_name: String::from("Wraith VTOL"),
            move_domain: MoveDomain::Air,
            max_hp: 260,
            max_shield: 40,
            cost_credits: 650,
            build_time_ticks: 420,
            move_speed: Fixed::from_int(7),
            turn_rate_per_tick: 768,
            radius: Fixed::from_ratio(3, 4),
            sight_range: Fixed::from_int(18),
            weapons: vec![WeaponId(1)],
            abilities: vec![],
            visual: UnitVisualProto {
                silhouette: ChassisSilhouette::GunshipRotor,
                primary_gunmetal: Rgba8::from_rgb(0x19, 0x1E, 0x2B),
                secondary_plate: Rgba8::from_rgb(0x2B, 0x33, 0x45),
                neon_accent: CYBERPUNK_HUD.accent_magenta,
                emissive_intensity: Fixed::ONE,
                trail_style: TrailStyle::ContrailCyan,
                strategic_icon: StrategicIcon::AirFighter,
                scale: Fixed::ONE,
                sprite: None,
            },
            traits: UnitTraitsProto::default(),
        };

        let reg_ab = BakedRegistry::bake(
            vec![],
            vec![unit_a.clone(), unit_b.clone()],
            vec![weapon.clone()],
            vec![ability.clone()],
        )
        .unwrap();
        let reg_ba = BakedRegistry::bake(
            vec![],
            vec![unit_b, unit_a.clone()],
            vec![weapon],
            vec![ability],
        )
        .unwrap();

        assert_eq!(reg_ab.content_hash, reg_ba.content_hash);
        assert!(reg_ab.verify_hash());
        assert_eq!(reg_ab.unit(UnitTypeId(1)), Some(&unit_a));
        assert_eq!(reg_ab.sim_tick_hz, SIM_TICK_HZ);

        // Tampering invalidates BLAKE3 verification
        let mut tampered = reg_ab;
        tampered.units[0].max_hp += 1;
        assert!(!tampered.verify_hash());
    }
}
