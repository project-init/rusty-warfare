//! Deterministic combat: hierarchical multi-turrets, target acquisition, projectiles,
//! `AoE` splash falloff, Laser Defense interception, shields, nukes, anti-nukes, and wrecks.

use std::collections::VecDeque;

use rw_types::{
    AngleFx, CYBERPUNK_HUD, Fixed, MoveDomain, ProjectileId, ProjectileKind, SIM_DT_FX, Stance,
    TargetPriority, TeamId, UnitId, Vec2Fx, WeaponBattery as Battery, WeaponId, WeaponVisualStyle,
};

use crate::events::{DamageEvent, InterceptEvent, TickEvents, UnitDeathEvent, WeaponFiredEvent};
use crate::fast_math::{
    fixed_div, vec_angle, vec_clamp_length, vec_distance, vec_distance_le, vec_length,
    vec_normalized_or_zero,
};
use crate::fog::UnitVisibility;
use crate::projectile::{GroundFlight, ProjectileState, sampled_axis, sight_bearing};
use crate::snapshot::{ExplosionTier, VisualEffectKind};
use crate::unit::{PendingNukeLaunch, PendingRelease, UnitOrder, precision::Single};
use crate::world::{NEUTRAL_TEAM, SimWorld};
use crate::wreck::WreckState;

/// Natural decay lifetime for wrecks (`180` seconds = `10_800` ticks).
const WRECK_DECAY_TICKS: u32 = 10_800;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ScatterTarget {
    Unit,
    Ground,
}

/// Samples a unit's deterministic weapon stream in the half-open interval `[min, max)`.
/// Position terms round through single precision individually, in pixel coordinates.
#[must_use]
#[expect(
    clippy::too_many_arguments,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "each intermediate integer wrap and single-precision rounding is part of the stream"
)]
pub fn unit_scatter_rand(
    seed: i32,
    tick: i32,
    unit_id: i64,
    pixel_x: f32,
    pixel_y: f32,
    rng_counter: i32,
    min: i32,
    max: i32,
    salt: i32,
) -> i32 {
    if min >= max {
        return min;
    }
    let frame = tick.wrapping_add(1);
    // Only the low word survives the integer mixing, even for 64-bit unit IDs.
    let id = unit_id as i32;
    let mut hash = seed.wrapping_add(id.wrapping_mul(1313));
    for term in [
        pixel_x * 13.0,
        pixel_y * 13.0,
        pixel_x * 130.0,
        pixel_y * 130.0,
    ] {
        hash = (hash as f32 + term) as i32;
    }
    hash = hash
        .wrapping_add(rng_counter.wrapping_mul(13131))
        .wrapping_add(rng_counter.wrapping_mul(frame))
        .wrapping_add(salt.wrapping_mul(133).wrapping_mul(max))
        .wrapping_add(salt.wrapping_mul(id).wrapping_add(salt))
        .wrapping_add(salt.wrapping_mul(frame.wrapping_mul(1313)))
        .wrapping_add(frame.wrapping_mul(13))
        .wrapping_add(frame % 10);
    hash.wrapping_rem(max.wrapping_sub(min))
        .wrapping_abs()
        .wrapping_add(min)
}

/// Last live source shared by all outstanding splits of a scout launch.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub(crate) struct PodSource {
    identity: u64,
    pos: Vec2Fx,
    counter: i32,
}

impl From<&crate::UnitState> for PodSource {
    fn from(u: &crate::UnitState) -> Self {
        Self {
            identity: u.creation_seq,
            pos: u.pos,
            counter: u.rng_counter,
        }
    }
}

/// Physical mounts use one-based object numbers and the frame being simulated.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(crate) struct WeaponDraw {
    seed: i32,
    frame: i32,
    id: i64,
    pos: Vec2Fx,
    counter: i32,
    aim_spread: Option<u32>,
}

impl WeaponDraw {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "the weapon stream wraps each tick and match seed at 32 bits"
    )]
    pub(crate) fn new(world: &SimWorld, unit: &crate::unit::UnitState) -> Self {
        Self {
            seed: world.seed as i32,
            frame: (world.tick.0 as i32).wrapping_add(1),
            id: unit.creation_seq.cast_signed(),
            pos: unit.pos,
            counter: unit.rng_counter,
            aim_spread: None,
        }
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "weapon draws use single-precision pixel coordinates"
    )]
    pub(crate) fn draw(self, min: i32, max: i32, salt: i32) -> i32 {
        let px = |v: Fixed| v.to_raw() as f32 * (20.0 / Fixed::SCALE as f32);
        unit_scatter_rand(
            self.seed,
            self.frame,
            self.id,
            px(self.pos.x),
            px(self.pos.y),
            self.counter,
            min,
            max,
            salt,
        )
    }

    fn mounted(world: &SimWorld, unit: &crate::UnitState, index: usize) -> Self {
        let mut draw = Self::new(world, unit);
        draw.aim_spread = unit.turrets[index].aim_spread;
        if let Some(slot) = unit.turrets[index].attachment {
            let child = unit.attachments[usize::from(slot)];
            draw.id = child.creation_seq.cast_signed();
            draw.counter = child.rng_counter;
            draw.pos = unit.target_position(Some(slot)).unwrap_or(unit.pos);
        }
        draw
    }

    pub(crate) fn hash_into(self, hash: &mut blake3::Hasher) {
        hash.update(&self.seed.to_le_bytes());
        hash.update(&self.frame.to_le_bytes());
        hash.update(&self.id.to_le_bytes());
        hash.update(&self.pos.x.to_raw().to_le_bytes());
        hash.update(&self.pos.y.to_raw().to_le_bytes());
        hash.update(&self.counter.to_le_bytes());
        if let Some(bits) = self.aim_spread {
            hash.update(&bits.to_le_bytes());
        }
    }

    fn phase(self) -> u16 {
        u16::try_from(self.draw(0, 1000, self.counter)).unwrap_or_default()
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "draw bounds truncate to whole pixels"
    )]
    fn aim(self, radius: Fixed, slot: i32) -> Vec2Fx {
        let spread = (wave_pixels(radius) * self.aim_spread.map_or(0.6, f32::from_bits)) as i32;
        let axis = |salt| Fixed::from_ratio(i64::from(self.draw(-spread, spread, salt)), 20);
        Vec2Fx::new(axis(slot + 1), axis(slot + 2))
    }
}

fn direct_round(battery: Battery, flight: Option<crate::specs::ProjectileFlightSpec>) -> bool {
    matches!(battery, Battery::Accelerating { .. }) && flight.is_none()
}

fn mount_position(center: Vec2Fx, axis: Vec2Fx, forward: i64, lateral: i64) -> Vec2Fx {
    center
        + axis.scale(Fixed::from_ratio(forward, 20))
        + Vec2Fx::new(-axis.y, axis.x).scale(Fixed::from_ratio(lateral, 20))
}

fn broadside_pivot(
    pos: Vec2Fx,
    heading: AngleFx,
    offset: Vec2Fx,
    index: usize,
    mirrored: u8,
) -> Vec2Fx {
    let axis = sampled_axis(heading);
    let lateral = if index < usize::from(mirrored) {
        -offset.y
    } else {
        offset.y
    };
    pos + axis.scale(offset.x) + Vec2Fx::new(-axis.y, axis.x).scale(lateral)
}

/// An unsuccessful search waits 20 ticks plus each pixel coordinate modulo five.
/// Round up once, since a fractional countdown expires on the next whole update.
fn target_scan_interval(pos: Vec2Fx) -> u8 {
    let phase = |v: Fixed| v.to_raw().unsigned_abs() % (Fixed::SCALE as u32 / 4);
    let pixels = (phase(pos.x) + phase(pos.y)) * 20;
    20 + u8::try_from(pixels.div_ceil(Fixed::SCALE as u32)).unwrap_or_default()
}

/// G52: Rotates a defensive mount offset `(lat_px, fwd_px, barrel_px)`
/// into world space using `(cos*y - sin*x, sin*y + cos*x)` where `(x, y) = (lateral, forward)`.
#[must_use]
pub fn defensive_mount_origin(
    pos: Vec2Fx,
    heading_deg: f32,
    lat_px: f32,
    fwd_px: f32,
    barrel_px: f32,
) -> Vec2Fx {
    if lat_px == 0.0 && fwd_px == 0.0 && barrel_px == 0.0 {
        return pos;
    }
    let [cos, sin] = crate::pixel::direction_deg(heading_deg);
    let fwd = fwd_px + barrel_px;
    let dx = cos * fwd - sin * lat_px;
    let dy = sin * fwd + cos * lat_px;
    Vec2Fx::new(
        pos.x.saturating_add(crate::pixel::tiles(dx)),
        pos.y.saturating_add(crate::pixel::tiles(dy)),
    )
}

/// G17: Signed live vertical height in pixels (negative underwater depth or positive altitude),
/// preserving binary32 precision when synchronized with quantized fields.
#[inline]
pub(crate) fn unit_vertical_height_px(u: &crate::unit::UnitState) -> f32 {
    u.live_height_px()
}

/// Derives the live vertical combat layer from signed binary32 height, active movement domain,
/// and the profile's explicit [`crate::specs::CombatLayerModel`].
#[inline]
pub(crate) fn classify_unit_live_layer(
    u: &crate::unit::UnitState,
    profile: &crate::specs::UnitSimProfile,
    rules: Option<&crate::work::WorkRules>,
) -> crate::specs::CombatLayer {
    use crate::specs::{CombatLayer, CombatLayerModel};
    let z = unit_vertical_height_px(u);
    let model = if rules.is_some_and(|r| r.lift.is_some_and(|l| l.always_airborne)) {
        CombatLayerModel::AlwaysAirborne
    } else {
        profile.combat_layer_model
    };
    let unheighted_submerged_fallback = u.is_submerged
        && u.submerge_depth == Fixed::ZERO
        && u.exact_height_px_bits.is_none()
        && u.vertical_flight.is_none();
    match model {
        CombatLayerModel::Custom => {
            if u.move_domain == MoveDomain::Air && z >= 4.0_f32 {
                CombatLayer::Air
            } else if z <= -1.0_f32 || unheighted_submerged_fallback {
                CombatLayer::Underwater
            } else {
                CombatLayer::Surface
            }
        }
        CombatLayerModel::NativeSubmarine => {
            if z < -1.0_f32 || unheighted_submerged_fallback {
                CombatLayer::Underwater
            } else {
                CombatLayer::Surface
            }
        }
        CombatLayerModel::NativeAmphibiousJet => {
            if z < -1.0_f32 || unheighted_submerged_fallback {
                CombatLayer::Underwater
            } else if !u.submerge_target && z >= 0.0_f32 {
                CombatLayer::Air
            } else {
                CombatLayer::Surface
            }
        }
        CombatLayerModel::AlwaysAirborne => {
            if u.move_domain == MoveDomain::Air && z > -1.0_f32 && !unheighted_submerged_fallback {
                CombatLayer::Air
            } else if z <= -1.0_f32 || unheighted_submerged_fallback {
                CombatLayer::Underwater
            } else {
                CombatLayer::Surface
            }
        }
    }
}

/// Projects a unit's live combat layer into `(spatial_combat_domain, spatial_is_underwater)` for
/// spatial grid cell masks and node metadata.
#[inline]
pub(crate) fn classify_unit_for_spatial(
    u: &crate::unit::UnitState,
    profile: &crate::specs::UnitSimProfile,
    rules: Option<&crate::work::WorkRules>,
) -> (MoveDomain, bool) {
    match classify_unit_live_layer(u, profile, rules) {
        crate::specs::CombatLayer::Air => (MoveDomain::Air, false),
        crate::specs::CombatLayer::Underwater => (MoveDomain::Naval, true),
        crate::specs::CombatLayer::Surface => (
            if u.move_domain == MoveDomain::Air {
                MoveDomain::Land
            } else {
                u.move_domain
            },
            false,
        ),
    }
}

/// G12: Evaluates whether an area explosion at `impact_height_px` can hit a victim with `victim_is_air`.
#[inline]
fn area_domain_allows(
    domain: rw_types::AreaDamageDomain,
    impact_height_px: f32,
    victim_is_air: bool,
) -> bool {
    match domain {
        rw_types::AreaDamageDomain::MatchHeight => victim_is_air == (impact_height_px >= 5.0_f32),
        rw_types::AreaDamageDomain::Surface => !victim_is_air,
        rw_types::AreaDamageDomain::Both => true,
    }
}

/// G17: Excludes a victim iff `victim_z_px < -5 && impact_z_px >= -2 && !hits_underwater_always`.
#[inline]
fn area_depth_allows(
    victim_z_px: f32,
    impact_height_px: f32,
    hits_underwater_always: bool,
) -> bool {
    !(victim_z_px < -5.0_f32 && impact_height_px >= -2.0_f32 && !hits_underwater_always)
}

/// G14: Unified projectile contact radius in pixels.
/// Built-in buildings (`builtin_building_contact`) use `max(6, 0.8 * radius)`; all other units start at `6`.
/// Any unslotted unit whose full shield exceeds `10 + direct_damage` overrides to `1.1 * radius`.
#[inline]
fn projectile_contact_radius_px(
    target: &crate::unit::UnitState,
    profile: &crate::specs::UnitSimProfile,
    target_slot: Option<u8>,
    direct_damage: i32,
) -> f32 {
    let radius_px = crate::pixel::pixels(target.target_radius(target_slot));
    let mut r = if target_slot.is_none() && profile.builtin_building_contact {
        6.0_f32.max(0.8_f32 * radius_px)
    } else {
        6.0_f32
    };
    if target_slot.is_none()
        && target.shield_balance() > 10.0_f32 + f32::from_bits(Single::from_int(direct_damage))
    {
        r = 1.1_f32 * radius_px;
    }
    r
}

const DEGREES_PER_BIN: f32 = 360.0 / 65_536.0;

pub(crate) fn degrees(angle: AngleFx) -> f32 {
    f32::from(angle.to_raw().cast_signed()) * DEGREES_PER_BIN
}

#[inline]
#[expect(
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    reason = "two's-complement wrap modulo 65536 equals rem_euclid(65536) for all i32"
)]
pub(crate) fn angle_bin(degrees: f32) -> AngleFx {
    let raw = crate::pixel::round_to_i32(degrees / DEGREES_PER_BIN);
    AngleFx::from_raw(raw as u16)
}

/// Resolves a turret's effective weapon ID for the shooter's live submerged form,
/// preserving custom test-injected weapon overrides when surfaced (`P4CM-001`).
#[inline]
pub(crate) fn effective_turret_weapon_id(
    profile: &crate::specs::UnitSimProfile,
    turret: &crate::unit::TurretState,
    slot_idx: usize,
    is_submerged: bool,
) -> WeaponId {
    if turret.attachment.is_none()
        && let Some(spec) = profile.turrets.get(turret.socket(slot_idx))
        && let Some(sub_w) = spec.submerged_weapon_id
    {
        if is_submerged {
            return sub_w;
        }
        if turret.weapon_id == sub_w {
            return spec.weapon_id;
        }
    }
    turret.weapon_id
}

/// Synchronizes `turret.weapon_id` immediately across submerge/surface transitions so
/// same-tick queries observe consistent weapon IDs regardless of entity order (`P4CM-001`).
#[inline]
pub(crate) fn sync_submerged_turret_weapons(
    profile: &crate::specs::UnitSimProfile,
    turrets: &mut [crate::unit::TurretState],
    is_submerged: bool,
) {
    for (i, t) in turrets.iter_mut().enumerate() {
        t.weapon_id = effective_turret_weapon_id(profile, t, i, is_submerged);
    }
}

fn signed_angle(delta: f32) -> f32 {
    if delta > 180.0 {
        delta - 360.0
    } else if delta < -180.0 {
        delta + 360.0
    } else {
        delta
    }
}

/// Binary32 countdown toward zero by `step`.
#[inline]
fn countdown_f32(v: f32, step: f32) -> f32 {
    if v > step {
        v - step
    } else if v < -step {
        v + step
    } else {
        0.0_f32
    }
}

/// Binary32 approach toward `target` by `step`.
#[inline]
fn approach_f32(v: f32, target: f32, step: f32) -> f32 {
    if v > target + step {
        v - step
    } else if v < target - step {
        v + step
    } else {
        target
    }
}

/// Inline IEEE-754 bit-exact ceiling of a non-negative `f32` to `u32`, avoiding out-of-line
/// `ceilf` calls on hot turret reload countdowns.
#[inline(always)]
#[expect(
    clippy::inline_always,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "values in [0, 2^23) convert losslessly between u32 and binary32"
)]
fn ceil_nonneg_to_u32(v: f32) -> u32 {
    if v <= 0.0_f32 {
        0
    } else if v < 8_388_608.0_f32 {
        let t = v as u32;
        if (t as f32) < v { t + 1 } else { t }
    } else {
        v.ceil() as u32
    }
}

/// Reads the lossless binary32 reload countdown on `t`, falling back to whole ticks
/// whenever an external caller directly mutated `t.reload_remaining`.
#[inline]
fn turret_reload_f32(t: &crate::TurretState) -> f32 {
    if t.reload_remaining_f32_bits != 0 {
        let v = f32::from_bits(t.reload_remaining_f32_bits);
        if ceil_nonneg_to_u32(v.max(0.0_f32)) == t.reload_remaining {
            return v;
        }
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "reload tick counts are well within binary32 exact integer range"
    )]
    {
        t.reload_remaining as f32
    }
}

/// Writes the binary32 reload countdown and keeps the whole-tick projection synced.
#[inline]
fn set_turret_reload_f32(t: &mut crate::TurretState, v: f32) {
    let clamped = v.max(0.0_f32);
    t.reload_remaining_f32_bits = clamped.to_bits();
    t.reload_remaining = ceil_nonneg_to_u32(clamped);
}

/// Convert the surviving pivot without transferring old queued projectiles.
pub(crate) fn convert_modular_mount(t: &mut crate::TurretState, spec: &crate::TurretSpec) {
    t.weapon_id = spec.weapon_id;
    t.pending_releases.clear();
    if let Some(delay) = spec.reload_delay_ticks_f32_bits.map(f32::from_bits) {
        set_turret_reload_f32(t, turret_reload_f32(t).min(delay));
        t.recoil_delay_f32_bits = f32::from_bits(t.recoil_delay_f32_bits).min(delay).to_bits();
    }
    set_turret_warmup_f32(t, turret_warmup_f32(t).min(f32::from(spec.warmup_ticks)));
}

/// Reads the lossless binary32 warmup / retained charge on `t`, falling back to `warmup_progress`
/// whenever an external caller directly mutated the integer projection.
#[inline]
fn turret_warmup_f32(t: &crate::TurretState) -> f32 {
    if t.warmup_f32_bits != 0 {
        let v = f32::from_bits(t.warmup_f32_bits);
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "clamped nonnegative warmup charge fits in u16"
        )]
        if v.max(0.0_f32) as u16 == t.warmup_progress {
            return v;
        }
    }
    f32::from(t.warmup_progress)
}

/// Writes the binary32 warmup / retained charge and syncs whole-tick projections.
#[inline]
fn set_turret_warmup_f32(t: &mut crate::TurretState, v: f32) {
    let clamped = v.max(0.0_f32);
    t.warmup_f32_bits = clamped.to_bits();
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "clamped nonnegative warmup charge fits in u16"
    )]
    {
        t.warmup_progress = clamped as u16;
    }
}

/// Evaluates mount recoil displacement in pixels along the live turret axis.
#[inline]
fn mount_recoil_px(t: &crate::TurretState, spec: &crate::TurretSpec) -> f32 {
    let offset = f32::from_bits(spec.recoil_offset_px_bits);
    if offset == 0.0_f32 {
        return 0.0_f32;
    }
    let rem = turret_reload_f32(t);
    if rem <= 0.0_f32 {
        return 0.0_f32;
    }
    let delay = f32::from_bits(t.recoil_delay_f32_bits);
    if delay <= 0.0_f32 {
        return 0.0_f32;
    }
    let age = (delay - rem).max(0.0_f32);
    let out = f32::from_bits(spec.recoil_out_ticks_bits);
    let ret = f32::from_bits(spec.recoil_return_ticks_bits);
    if out > 0.0_f32 && age < out {
        (age / out) * offset
    } else if ret > 0.0_f32 && age < out + ret {
        offset - ((age - out) / ret) * offset
    } else {
        0.0_f32
    }
}

/// Resolves the [`crate::TurretSpec`] for `unit`'s turret `slot`, returning the exact
/// per-module specification for mounted Modular Spider child weapons (`I10`).
fn resolve_unit_turret_spec(
    unit: &crate::UnitState,
    profile: &crate::UnitSimProfile,
    slot: usize,
) -> Option<crate::TurretSpec> {
    let t = unit.turrets.get(slot)?;
    if let Some(att_idx) = t.attachment {
        let s_idx = usize::from(att_idx);
        if s_idx < unit.modular_slots.len() && unit.modular_slots[s_idx].is_occupied() {
            return Some(crate::specs::modular_slot_turret_spec(
                s_idx,
                unit.modular_slots[s_idx].kind,
                t.weapon_id,
            ));
        }
    }
    profile.turret_spec_for(t.socket(slot), t.weapon_id)
}

/// Resolves exact hierarchical mount pivot position in world pixels `(x_px, y_px, z_px)`,
/// including parent chain, inherited vertical pivot height, live recoil along each mount's
/// world angle, and Y-axis scaling (`P1-17`).
pub(crate) fn resolve_mount_pivot_xyz_px(
    unit: &crate::UnitState,
    profile: &crate::UnitSimProfile,
    slot: usize,
    depth: u8,
) -> (f32, f32, f32) {
    let (mut px, mut py, mut pz, parent_deg) = if depth < 8
        && let Some(spec) = resolve_unit_turret_spec(unit, profile, slot)
        && let Some(p_idx) = spec.parent_turret
        && p_idx != slot
        && let Some(pt) = unit.turrets.get(p_idx)
    {
        let (p_x, p_y, p_z) = resolve_mount_pivot_xyz_px(unit, profile, p_idx, depth + 1);
        let p_deg = if pt.has_precise_angle {
            f32::from_bits(pt.world_angle_f32_bits)
        } else {
            degrees(pt.world_angle)
        };
        (p_x, p_y, p_z, p_deg)
    } else {
        (
            crate::pixel::pixels(unit.pos.x),
            crate::pixel::pixels(unit.pos.y),
            unit_vertical_height_px(unit),
            unit.signed_heading_deg(),
        )
    };
    if let Some(t) = unit.turrets.get(slot)
        && let Some(spec) = resolve_unit_turret_spec(unit, profile, slot)
    {
        let fwd_px = crate::pixel::pixels(spec.offset.x);
        let lat_px = crate::pixel::pixels(spec.offset.y);
        let y_scale = f32::from_bits(spec.y_axis_scaling_bits);
        if fwd_px != 0.0_f32 || lat_px != 0.0_f32 {
            let [cos_p, sin_p] = crate::pixel::direction_deg(parent_deg);
            px += cos_p * fwd_px - sin_p * lat_px;
            py += (sin_p * fwd_px + cos_p * lat_px) * y_scale;
        }
        pz += f32::from_bits(spec.pivot_height_px_bits);
        let recoil = mount_recoil_px(t, &spec);
        if recoil != 0.0_f32 {
            let live_deg = if t.has_precise_angle {
                f32::from_bits(t.world_angle_f32_bits)
            } else {
                degrees(t.world_angle)
            };
            let [cos_t, sin_t] = crate::pixel::direction_deg(live_deg);
            px += cos_t * recoil;
            py += sin_t * recoil;
        }
    }
    (px, py, pz)
}

/// Computes exact muzzle world position in binary32 pixels `(x_px, y_px, z_px)` for `slot`,
/// resolving the recursive XYZ pivot once, then selecting hull or gun bearing independently,
/// applying forward + lateral + odd increment, and adding barrel height (`P1-17`).
pub(crate) fn compute_mount_muzzle_xyz_px(
    unit: &crate::UnitState,
    profile: &crate::UnitSimProfile,
    slot: usize,
    spec: &crate::TurretSpec,
    origin_mode: rw_types::WeaponOrigin,
    latched_barrel_odd: bool,
) -> (f32, f32, f32) {
    if origin_mode == rw_types::WeaponOrigin::Center {
        return (
            crate::pixel::pixels(unit.pos.x),
            crate::pixel::pixels(unit.pos.y),
            unit_vertical_height_px(unit),
        );
    }
    let (mut px, mut py, mut pz) = resolve_mount_pivot_xyz_px(unit, profile, slot, 0);
    let barrel_len = spec.barrel_y_px_bits.map_or(0.0_f32, f32::from_bits);
    let mut barrel_x = f32::from_bits(spec.barrel_x_px_bits);
    if latched_barrel_odd {
        barrel_x += f32::from_bits(spec.barrel_odd_dx_px_bits);
    }
    let bearing_deg = match origin_mode {
        rw_types::WeaponOrigin::HullForward => unit.signed_heading_deg(),
        rw_types::WeaponOrigin::Turret => unit.turrets.get(slot).map_or_else(
            || unit.signed_heading_deg(),
            |t| {
                if t.has_precise_angle {
                    f32::from_bits(t.world_angle_f32_bits)
                } else {
                    degrees(t.world_angle)
                }
            },
        ),
        rw_types::WeaponOrigin::Center => 0.0_f32,
    };
    if barrel_len != 0.0_f32 || barrel_x != 0.0_f32 {
        let [cos_b, sin_b] = crate::pixel::direction_deg(bearing_deg);
        px += cos_b * barrel_len - sin_b * barrel_x;
        py += sin_b * barrel_len + cos_b * barrel_x;
    }
    pz += f32::from_bits(spec.barrel_height_px_bits);
    (px, py, pz)
}

/// Steps an accelerating or constant-rate turret mount toward a binary32 degree world target
/// (`P2CM-002`: uses turret `turn_accel_deg`/`turn_decel_deg` yaw stepping) and returns
/// `(applied_delta_deg, remaining_err_deg)`.
fn step_turret_yaw_deg(
    t: &mut crate::TurretState,
    parent: AngleFx,
    target_deg: f32,
    speed_deg: f32,
    accel_deg: Option<f32>,
    decel_deg: Option<f32>,
) -> (f32, f32) {
    let local_world = AngleFx::from_raw(parent.to_raw().wrapping_add(t.local_angle.to_raw()));
    let previous = f32::from_bits(t.world_angle_f32_bits);
    let projected = angle_bin(previous);
    let from = if !t.has_precise_angle || local_world != projected {
        degrees(local_world)
    } else if t.world_angle != projected {
        degrees(t.world_angle)
    } else {
        previous
    };
    let target = signed_angle(target_deg);
    let err = signed_angle(target - from);
    if err == 0.0_f32 {
        t.has_precise_angle = true;
        t.world_angle_f32_bits = target.to_bits();
        t.world_angle = angle_bin(target);
        t.local_angle = AngleFx::from_raw(t.world_angle.to_raw().wrapping_sub(parent.to_raw()));
        t.yaw_vel_f32_bits = 0;
        return (0.0_f32, 0.0_f32);
    }
    let Some(accel) = accel_deg.filter(|&a| a > 0.0_f32) else {
        let step = err.clamp(-speed_deg, speed_deg);
        let next = signed_angle(from + step);
        let rem = signed_angle(target - next);
        t.has_precise_angle = true;
        t.world_angle_f32_bits = next.to_bits();
        t.world_angle = angle_bin(next);
        t.local_angle = AngleFx::from_raw(t.world_angle.to_raw().wrapping_sub(parent.to_raw()));
        t.yaw_vel_f32_bits = 0;
        return (step, rem);
    };
    let decel = decel_deg.filter(|&d| d > 0.0_f32).unwrap_or(accel);
    let mut omega = f32::from_bits(t.yaw_vel_f32_bits);
    let slowing = err.abs() < omega.abs() / decel && ((err > 0.0_f32) == (omega > 0.0_f32));
    omega = if slowing {
        approach_f32(omega, err.signum() * decel, decel)
    } else {
        approach_f32(omega, err.signum() * speed_deg, accel)
    };
    let mut step = omega;
    if step.abs() > err.abs() {
        omega = 0.0_f32;
        step = err;
    }
    let next = signed_angle(from + step);
    let rem = signed_angle(target - next);
    t.yaw_vel_f32_bits = omega.to_bits();
    t.has_precise_angle = true;
    t.world_angle_f32_bits = next.to_bits();
    t.world_angle = angle_bin(next);
    t.local_angle = AngleFx::from_raw(t.world_angle.to_raw().wrapping_sub(parent.to_raw()));
    (step, rem)
}

/// Returns `true` when `w_prof` can be fired in `shooter_submerged` state (`P2CM-009`),
/// allowing submerged-only surface/air weapons (`requires_shooter_submerged && !hits_submerged`).
#[inline]
pub(crate) const fn weapon_usable_in_submerge_state(
    shooter_submerged: bool,
    w_prof: crate::specs::WeaponSimProfile,
) -> bool {
    if shooter_submerged && !w_prof.hits_submerged && !w_prof.requires_shooter_submerged {
        return false;
    }
    if w_prof.requires_shooter_submerged && !shooter_submerged {
        return false;
    }
    if w_prof.requires_shooter_surfaced && shooter_submerged {
        return false;
    }
    true
}

/// Steps an accelerating or constant-rate turret mount in binary32 degrees and returns the
/// signed angular delta applied to its world orientation (`P1-16`).
fn step_turret_yaw(
    t: &mut crate::TurretState,
    parent: AngleFx,
    goal_local: AngleFx,
    speed_deg: f32,
    accel_deg: Option<f32>,
    decel_deg: Option<f32>,
) -> f32 {
    let Some(accel) = accel_deg.filter(|&a| a > 0.0_f32) else {
        let delta = turn_mount(t, parent, goal_local, speed_deg);
        t.yaw_vel_f32_bits = 0;
        return delta;
    };
    let decel = decel_deg.filter(|&d| d > 0.0_f32).unwrap_or(accel);
    let local_world = AngleFx::from_raw(parent.to_raw().wrapping_add(t.local_angle.to_raw()));
    let previous = f32::from_bits(t.world_angle_f32_bits);
    let projected = angle_bin(previous);
    let from = if !t.has_precise_angle || local_world != projected {
        degrees(local_world)
    } else if t.world_angle != projected {
        degrees(t.world_angle)
    } else {
        previous
    };
    let target = degrees(AngleFx::from_raw(
        parent.to_raw().wrapping_add(goal_local.to_raw()),
    ));
    let err = signed_angle(target - from);
    if err == 0.0_f32 {
        t.has_precise_angle = true;
        t.world_angle_f32_bits = target.to_bits();
        t.world_angle = angle_bin(target);
        t.local_angle = AngleFx::from_raw(t.world_angle.to_raw().wrapping_sub(parent.to_raw()));
        t.yaw_vel_f32_bits = 0;
        return 0.0_f32;
    }
    let mut omega = f32::from_bits(t.yaw_vel_f32_bits);
    let slowing = err.abs() < omega.abs() / decel && ((err > 0.0_f32) == (omega > 0.0_f32));
    omega = if slowing {
        approach_f32(omega, err.signum() * decel, decel)
    } else {
        approach_f32(omega, err.signum() * speed_deg, accel)
    };
    let mut step = omega;
    if step.abs() > err.abs() {
        omega = 0.0_f32;
        step = err;
    }
    let next = signed_angle(from + step);
    t.yaw_vel_f32_bits = omega.to_bits();
    t.has_precise_angle = true;
    t.world_angle_f32_bits = next.to_bits();
    t.world_angle = angle_bin(next);
    t.local_angle = AngleFx::from_raw(t.world_angle.to_raw().wrapping_sub(parent.to_raw()));
    step
}

/// Integrate in degrees and return the applied signed world-angle delta.
/// The packed angles are projections for transforms, so an edit to either
/// projection supersedes the old sub-bin remainder.
fn turn_mount(t: &mut crate::TurretState, parent: AngleFx, goal: AngleFx, step: f32) -> f32 {
    let local_world = AngleFx::from_raw(parent.to_raw().wrapping_add(t.local_angle.to_raw()));
    let previous = f32::from_bits(t.world_angle_f32_bits);
    let projected = angle_bin(previous);
    let from = if !t.has_precise_angle || local_world != projected {
        degrees(local_world)
    } else if t.world_angle != projected {
        degrees(t.world_angle)
    } else {
        previous
    };
    let target = degrees(AngleFx::from_raw(
        parent.to_raw().wrapping_add(goal.to_raw()),
    ));
    let delta = signed_angle(target - from);
    let applied = if delta.abs() <= step {
        delta
    } else {
        step.copysign(delta)
    };
    let next = if delta.abs() <= step {
        target
    } else {
        signed_angle(from + applied)
    };
    t.has_precise_angle = true;
    t.world_angle_f32_bits = next.to_bits();
    t.world_angle = angle_bin(next);
    t.local_angle = AngleFx::from_raw(t.world_angle.to_raw().wrapping_sub(parent.to_raw()));
    applied
}

/// Returns the mutually reload-linked partner slot when two mounts represent alternate
/// ammunition modes of the same physical turret (same parent mount, neither slaved,
/// mutual `linked_reload_turret` references).
fn shared_physical_turret_partner(
    profile: &crate::specs::UnitSimProfile,
    slot: usize,
) -> Option<usize> {
    let spec = profile.turrets.get(slot)?;
    let partner = spec.linked_reload_turret?;
    if partner == slot || spec.slave {
        return None;
    }
    let partner_spec = profile.turrets.get(partner)?;
    if partner_spec.linked_reload_turret == Some(slot)
        && !partner_spec.slave
        && partner_spec.parent_turret == spec.parent_turret
    {
        Some(partner)
    } else {
        None
    }
}

/// Applies a direct parent's precise angular increment once to all independently rotating
/// (non-slave) direct children and sets their idle-recenter hold to at least 2 updates (`P1-16`).
pub(crate) fn apply_parent_yaw_carry(
    turrets: &mut [crate::TurretState],
    profile: &crate::UnitSimProfile,
    parent_idx: usize,
    delta_deg: f32,
) {
    if delta_deg == 0.0_f32 {
        return;
    }
    let parent_world = turrets
        .get(parent_idx)
        .map_or(AngleFx::ZERO, |pt| pt.world_angle);
    for (child_idx, child) in turrets.iter_mut().enumerate() {
        if child_idx == parent_idx {
            continue;
        }
        let socket = child.socket(child_idx);
        let Some(c_spec) = profile.turret_spec_for(socket, child.weapon_id) else {
            continue;
        };
        if c_spec.parent_turret != Some(parent_idx) || c_spec.slave {
            continue;
        }
        let cur_deg = if child.has_precise_angle {
            f32::from_bits(child.world_angle_f32_bits)
        } else {
            degrees(child.world_angle)
        };
        let next_deg = signed_angle(cur_deg + delta_deg);
        child.has_precise_angle = true;
        child.world_angle_f32_bits = next_deg.to_bits();
        child.world_angle = angle_bin(next_deg);
        child.local_angle = AngleFx::from_raw(
            child
                .world_angle
                .to_raw()
                .wrapping_sub(parent_world.to_raw()),
        );
        child.idle_recenter_ticks = child.idle_recenter_ticks.max(2);
    }
}

/// Resolves a mount's own base reload delay in binary32 ticks from its own spec, weapon,
/// and deployed state (`P1-19`).
#[must_use]
pub fn resolve_mount_base_delay_f32(
    spec: &crate::TurretSpec,
    w_prof: crate::specs::WeaponSimProfile,
    weapon_reload_ticks: u32,
    is_deployed: bool,
    deployed_reload_mult_pct: u16,
) -> f32 {
    (if is_deployed {
        spec.deployed_delay_ticks_f32_bits.map(f32::from_bits)
    } else {
        None
    })
    .or_else(|| spec.reload_delay_ticks_f32_bits.map(f32::from_bits))
    .or_else(|| w_prof.reload_delay_ticks_f32_bits.map(f32::from_bits))
    .unwrap_or_else(|| {
        let base = weapon_reload_ticks;
        let scaled = if deployed_reload_mult_pct == 100 {
            base.max(1)
        } else {
            u32::try_from(u64::from(base).saturating_mul(u64::from(deployed_reload_mult_pct)) / 100)
                .unwrap_or(base)
                .max(1)
        };
        #[expect(
            clippy::cast_precision_loss,
            reason = "reload ticks fit cleanly in binary32"
        )]
        {
            scaled as f32
        }
    })
}

/// Resolves a mount's own warmup delay transfer from its own spec, current warmup progress,
/// and base delay (`P1-19`).
fn resolve_mount_warmup_transfer_f32(
    t: &crate::TurretState,
    spec: &crate::TurretSpec,
    w_prof: crate::specs::WeaponSimProfile,
    warmup_ticks: u16,
    base_delay_f32: f32,
) -> f32 {
    let authored_x = f32::from_bits(spec.warmup_shoot_delay_transfer_bits);
    if authored_x != 0.0_f32 {
        let max_w = f32::from(warmup_ticks);
        if max_w > 0.0_f32 {
            return -(authored_x * (turret_warmup_f32(t) / max_w));
        }
        return 0.0_f32;
    }
    if spec.warmup_no_reset
        && let Some(min_r) = w_prof.ramped_reload_ticks
    {
        #[expect(
            clippy::cast_precision_loss,
            reason = "min reload ticks fit cleanly in f32"
        )]
        let amt = (base_delay_f32 - min_r as f32).max(0.0_f32);
        let max_w = f32::from(warmup_ticks);
        if amt != 0.0_f32 && max_w > 0.0_f32 {
            return -(amt * (turret_warmup_f32(t) / max_w));
        }
        return 0.0_f32;
    }
    if let Some(min_r) = w_prof.ramped_reload_ticks {
        #[expect(
            clippy::cast_precision_loss,
            reason = "ramped reload bounds fit cleanly in f32"
        )]
        let amt = (base_delay_f32 - min_r as f32).max(0.0_f32);
        return -(amt * (f32::from(t.ramp_warmup_ticks) / 200.0_f32));
    }
    0.0_f32
}

fn firing_limit(half_arc: u16, authored_degrees: Option<f32>) -> f32 {
    // Preserve sub-bin precision unless the runtime profile changed the packed arc.
    let (packed, limit) = authored_degrees.map_or((crate::specs::DEFAULT_HALF_ARC, 5.0), |arc| {
        let arc = arc.clamp(0.0, 360.0);
        (crate::specs::binary_angle(arc, 720.0), arc * 0.5)
    });
    if half_arc == packed {
        limit
    } else {
        f32::from(half_arc) * DEGREES_PER_BIN
    }
}

fn within_firing_arc(t: &crate::TurretState, desired: f32, limit: f32) -> bool {
    let error = signed_angle(desired - f32::from_bits(t.world_angle_f32_bits));
    limit >= 180.0 || error.abs() < limit
}

/// Each cannon waits for its own base to enter the five-degree firing arc.
/// Acceleration is in tenths of a degree per update, capped at two degrees.
fn cannon_aim_delay(heading: AngleFx, bearing: f32, accel: u16) -> u16 {
    let acceleration = f32::from(accel) / 10.0;
    let mut angle = degrees(heading);
    let mut rate = 0.0_f32;
    for delay in 0..200 {
        let error = signed_angle(bearing - angle).abs();
        rate = if acceleration == 0.0 {
            2.0
        } else if error < rate / acceleration {
            (rate - acceleration).max(acceleration)
        } else {
            (rate + acceleration).min(2.0)
        };
        if error - rate < 5.0 {
            return delay;
        }
        angle = signed_angle(angle + rate.copysign(signed_angle(bearing - angle)));
    }
    200
}

/// The chassis owns the team and shield. Each occupied mount has its own
/// hit point pool, aim position and entry in a wave's hit history.
#[derive(
    Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, serde::Serialize, serde::Deserialize,
)]
pub(crate) struct CombatTarget {
    pub(crate) unit: UnitId,
    pub(crate) slot: Option<u8>,
}

impl From<UnitId> for CombatTarget {
    fn from(unit: UnitId) -> Self {
        Self { unit, slot: None }
    }
}

/// Stack-backed scratch buffer for the common `<= N` mount path with a heap fallback for
/// custom units carrying more than `N` turrets.
enum SlotBuf<T, const N: usize> {
    Inline([T; N], usize),
    Heap(Vec<T>),
}

impl<T: Copy, const N: usize> SlotBuf<T, N> {
    #[inline]
    fn filled(value: T, len: usize) -> Self {
        if len <= N {
            Self::Inline([value; N], len)
        } else {
            Self::Heap(vec![value; len])
        }
    }

    #[inline]
    fn reset(&mut self, value: T, len: usize) {
        if len <= N {
            match self {
                Self::Inline(arr, cur) => {
                    arr[..len].fill(value);
                    *cur = len;
                }
                Self::Heap(_) => *self = Self::Inline([value; N], len),
            }
        } else {
            match self {
                Self::Heap(vec) => {
                    vec.clear();
                    vec.resize(len, value);
                }
                Self::Inline(_, _) => *self = Self::Heap(vec![value; len]),
            }
        }
    }
}

impl<T, const N: usize> core::ops::Deref for SlotBuf<T, N> {
    type Target = [T];

    #[inline]
    fn deref(&self) -> &[T] {
        match self {
            Self::Inline(arr, len) => &arr[..*len],
            Self::Heap(vec) => vec.as_slice(),
        }
    }
}

impl<T, const N: usize> core::ops::DerefMut for SlotBuf<T, N> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [T] {
        match self {
            Self::Inline(arr, len) => &mut arr[..*len],
            Self::Heap(vec) => vec.as_mut_slice(),
        }
    }
}

/// Computes parent-before-child topological turret traversal order into `out`.
fn compute_topological_turret_order(
    unit: Option<&crate::unit::UnitState>,
    profile: &crate::specs::UnitSimProfile,
    turret_count: usize,
    out: &mut SlotBuf<usize, 16>,
) {
    out.reset(0, turret_count);
    let mut visited = SlotBuf::<bool, 16>::filled(false, turret_count);
    let mut out_len = 0_usize;
    for _ in 0..turret_count {
        let mut progressed = false;
        for slot in 0..turret_count {
            if visited[slot] {
                continue;
            }
            let parent_ready = unit
                .and_then(|u| u.turrets.get(slot))
                .and_then(|t| profile.turret_spec_for(t.socket(slot), t.weapon_id))
                .and_then(|ts| ts.parent_turret)
                .is_none_or(|p| p >= turret_count || visited[p]);
            if parent_ready {
                visited[slot] = true;
                out[out_len] = slot;
                out_len += 1;
                progressed = true;
            }
        }
        if !progressed {
            for slot in 0..turret_count {
                if !visited[slot] {
                    out[out_len] = slot;
                    out_len += 1;
                }
            }
            break;
        }
    }
}

struct TurretAimRefresh {
    offsets: [Vec2Fx; 16],
    extra_offsets: Vec<Vec2Fx>,
    has_locks: bool,
    locks: Vec<Option<(UnitId, Option<u8>, WeaponDraw)>>,
}

#[derive(Copy, Clone, Debug)]
pub(crate) struct PendingDetonation {
    id: ProjectileId,
    pos: Vec2Fx,
    impact_px: Option<(f32, f32)>,
}

struct ShotRequest {
    turret_index: usize,
    ground_flight: Option<GroundFlight>,
    battery: Battery,
    emitter: u8,
    attachment: Option<u8>,
    shooter: UnitId,
    team: TeamId,
    weapon_id: WeaponId,
    origin: Vec2Fx,
    origin_px: Option<(f32, f32)>,
    origin_z_px: f32,
    aim_offset: Vec2Fx,
    barrel_deg: f32,
    target_unit: UnitId,
    target_slot: Option<u8>,
    target_pos: Vec2Fx,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum DamageAmount {
    Whole(i32),
    Precise(f32),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LaserDefensePass {
    #[cfg(test)]
    All,
    Towers,
    Custom,
}

impl From<i32> for DamageAmount {
    fn from(value: i32) -> Self {
        Self::Whole(value)
    }
}

#[derive(Debug)]
pub(crate) struct PendingInstantSplash {
    proj: ProjectileState,
    area_dmg: i32,
    center: Vec2Fx,
    impact_px: Option<(f32, f32)>,
}

/// Deferred damage packet for instant-hit/beam discharges resolved after `ready` loop.
#[derive(Debug)]
pub(crate) struct PendingDamage {
    target: CombatTarget,
    attacker: Option<UnitId>,
    attacker_team: Option<TeamId>,
    weapon: Option<WeaponId>,
    amount: DamageAmount,
    shield_pierce_pct: u16,
    building_damage_mult_pct: u16,
    shield_damage_mult_pct: u16,
    shield_defection_mult_pct: u16,
    armour_ignore_amount: i32,
}

impl PendingDamage {
    /// Keep fractions through all modifier stages. Only event counters
    /// project to whole hit points.
    #[expect(
        clippy::cast_precision_loss,
        reason = "damage inputs are rounded to binary32"
    )]
    fn precise_hit(
        &self,
        target: &mut crate::UnitState,
        mut damage: f32,
        armour: i32,
        armour_min_keep: i32,
        max_damage_per_hit: Option<i32>,
        hull_damage_mult_pct: u16,
    ) -> (i32, i32) {
        let pct = |v| f32::from(v) / 100.0;
        let slot = self.target.slot.map(usize::from);
        if let Some(idx) = slot {
            // Attachment sockets redirect shield-only damage through the parent first
            // (parent armor, single-hit cap, parent under-construction 1.75x multiplier,
            // and parent shield absorption) unconditionally even when parent shield is 0
            // or the socket is empty/cancelled. Empty sockets take no hull damage; occupied
            // mobile sockets apply incomplete 1.75x and hull multiplier to the residual.
            let before = target.shield;
            let mut parent_in = damage;
            if armour > 0 && parent_in > armour_min_keep as f32 {
                let effective = armour.saturating_sub(self.armour_ignore_amount).max(0);
                parent_in = (parent_in - effective as f32).max(armour_min_keep as f32);
            }
            if let Some(cap) = max_damage_per_hit {
                parent_in = parent_in.min(cap as f32);
            }
            if target.under_construction {
                parent_in *= 1.75;
            }
            let shield = target.shield_balance();
            if shield > 0.0 {
                let normal = parent_in * (1.0 - pct(self.shield_pierce_pct.min(100)));
                let cost = normal * pct(self.shield_damage_mult_pct);
                let deflected = if shield < cost { shield } else { normal };
                damage = (parent_in - deflected * pct(self.shield_defection_mult_pct)).max(0.0);
                target.set_shield_balance((shield - cost).max(0.0));
            } else {
                damage = parent_in;
            }
            if !target
                .modular_slots
                .get(idx)
                .is_some_and(crate::unit::ModularSlotState::is_occupied)
            {
                return (before - target.shield, 0);
            }
            if damage > 0.0 && !target.modular_slot_work[idx].completed {
                damage *= 1.75;
            }
            if hull_damage_mult_pct != 100 {
                damage *= pct(hull_damage_mult_pct);
            }
            let previous = target.module_health(idx);
            let remaining = previous - damage;
            target.set_module_health(idx, remaining);
            #[expect(clippy::cast_possible_truncation, reason = "whole event points")]
            let hull = (previous as i32).saturating_sub(remaining.floor() as i32);
            return (before - target.shield, hull);
        }
        if target.is_structure {
            damage *= pct(self.building_damage_mult_pct);
        }
        if armour > 0 && damage > armour_min_keep as f32 {
            let effective = armour.saturating_sub(self.armour_ignore_amount).max(0);
            damage = (damage - effective as f32).max(armour_min_keep as f32);
        }
        // CB-008: Single-hit damage cap (`max_damage_per_hit`) runs BEFORE the `1.75x`
        // under-construction multiplier so an under-construction Command Center dies to a nuke.
        if let Some(cap) = max_damage_per_hit {
            damage = damage.min(cap as f32);
        }
        if target.under_construction {
            damage *= 1.75;
        }
        let before = target.shield;
        let shield = target.shield_balance();
        if shield > 0.0 {
            let normal = damage * (1.0 - pct(self.shield_pierce_pct.min(100)));
            let cost = normal * pct(self.shield_damage_mult_pct);
            // A break deflects the full balance. A covered hit, including
            // equality and zero cost, deflects the non-piercing input.
            let deflected = if shield < cost { shield } else { normal };
            damage = (damage - deflected * pct(self.shield_defection_mult_pct)).max(0.0);
            target.set_shield_balance((shield - cost).max(0.0));
        }
        if hull_damage_mult_pct != 100 {
            damage *= pct(hull_damage_mult_pct);
        }
        let previous = f32::from_bits(target.hp_f32_bits());
        let remaining = previous - damage;
        target.set_hp_f32_bits(remaining.to_bits());
        // Events count crossed whole-point boundaries including overkill.
        // Only the stored health saturates at zero.
        #[expect(clippy::cast_possible_truncation, reason = "whole event points")]
        let hull = (previous as i32).saturating_sub(remaining.floor() as i32);
        (before - target.shield, hull)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DamageOutcome {
    Survived,
    Killed(Option<TeamId>),
}

/// Recover whole-pixel separations truncated during Q16.16 tile conversion so integer-pixel
/// distances match binary32 wave falloff bit-for-bit (`f23`).
#[inline]
fn wave_pixels(delta: Fixed) -> f32 {
    let px = crate::pixel::pixels(delta);
    let rounded = crate::pixel::round_f32(px);
    if (px - rounded).abs() < 20.0 / 65536.0 {
        rounded
    } else {
        px
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "round to binary32 after adding the double-precision bias"
)]
fn splash_factor(distance: f32, radius: f32) -> f32 {
    if radius <= 0.0_f32 {
        return 0.0_f32;
    }
    let remaining = 1.0_f32 - distance / radius;
    ((f64::from(remaining) + 0.1) as f32).min(1.0)
}

#[derive(Clone, Copy)]
struct AreaHit {
    radius: Fixed,
    min_radius_px: f32,
    damage: i32,
    no_falloff: bool,
    from_edge: bool,
}

impl AreaHit {
    fn search_radius(self, max_target_radius: Fixed) -> Fixed {
        if self.from_edge {
            self.radius + max_target_radius
        } else {
            self.radius
        }
    }

    fn radial_damage(self, delta: Vec2Fx, hull_radius: Fixed) -> Option<DamageAmount> {
        let dx = wave_pixels(delta.x);
        let dy = wave_pixels(delta.y);
        self.damage_at((dx * dx + dy * dy).sqrt(), hull_radius)
    }

    fn damage_at(self, distance_px: f32, hull_radius: Fixed) -> Option<DamageAmount> {
        let radius = wave_pixels(self.radius);
        if radius <= 0.0 {
            return None;
        }
        let distance = if self.from_edge {
            (distance_px - wave_pixels(hull_radius)).max(0.0)
        } else {
            distance_px
        };
        if distance > radius || (self.min_radius_px > 0.0 && distance < self.min_radius_px) {
            return None;
        }
        if self.no_falloff {
            return Some(DamageAmount::Whole(self.damage));
        }
        let factor = splash_factor(distance, radius);
        Some(DamageAmount::Precise(
            f32::from_bits(Single::from_int(self.damage)) * factor,
        ))
    }
}

/// Computes reusable beam sweep offsets `(K, L)` in binary32 pixels from phase, age,
/// constant offset, target-radius multiplier, and current target radius (`P1-15`).
#[must_use]
pub fn compute_beam_sweep_kl_px(
    phase: f32,
    age: f32,
    sweep_offset_px: f32,
    sweep_offset_from_target_radius: f32,
    target_radius_px: f32,
) -> (f32, f32) {
    let amp = sweep_offset_px + target_radius_px * sweep_offset_from_target_radius;
    let k = crate::pixel::direction_deg((360.0_f32 * phase + age * 1.0_f32) % 360.0_f32)[1] * amp;
    let l = crate::pixel::direction_deg((360.0_f32 * phase + age * 1.5_f32) % 360.0_f32)[1] * amp;
    (k, l)
}

impl SimWorld {
    /// Returns the effective binary32 pixel aim offset for turret `slot`, adding any live
    /// reusable-beam K/L sweep feedback ONCE to the immutable `base_offset` (`P1-15`).
    #[must_use]
    pub fn effective_turret_aim_offset_px(
        &self,
        shooter: &crate::UnitState,
        slot: usize,
        base_offset: Vec2Fx,
        w_prof: crate::specs::WeaponSimProfile,
    ) -> (f32, f32) {
        let base_x = crate::pixel::pixels(base_offset.x);
        let base_y = crate::pixel::pixels(base_offset.y);
        if !(w_prof.instant_reuse_last_change_aim || w_prof.continuous_ramping_beam) {
            return (base_x, base_y);
        }
        let Some(t) = shooter.turrets.get(slot) else {
            return (base_x, base_y);
        };
        let Some(pid) = t.last_beam_proj else {
            return (base_x, base_y);
        };
        let Some(proj) = self.projectiles.get(pid) else {
            return (base_x, base_y);
        };
        let Some(beam) = proj.beam else {
            return (base_x, base_y);
        };
        if proj.source != shooter.id || !beam.attached {
            return (base_x, base_y);
        }
        if !w_prof.continuous_ramping_beam && !beam.aim_feedback {
            return (base_x, base_y);
        }
        (
            base_x + f32::from_bits(beam.sweep_offset_x_bits),
            base_y + f32::from_bits(beam.sweep_offset_y_bits),
        )
    }

    fn advance_weapon_stream(&mut self, source: UnitId, attachment: Option<u8>, discharge: bool) {
        let Some(unit) = self.units.get_mut(source) else {
            return;
        };
        let (seq, counter) = if let Some(slot) = attachment {
            let child = &mut unit.attachments[usize::from(slot)];
            (child.creation_seq, &mut child.rng_counter)
        } else {
            (unit.creation_seq, &mut unit.rng_counter)
        };
        // A discharge consumes one plus the low word of the firing object's
        // number. Constructing the projectile consumes another draw.
        if discharge {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "the stream wraps at 32 bits"
            )]
            let low = seq as i32;
            *counter = counter.wrapping_add(low);
        }
        *counter = counter.wrapping_add(1);
    }

    /// Computes fresh aim offset for a single turret slot `slot` from the unit's
    /// current primary target (`G25`). Preserves attachment-specific RNG ID and counter.
    fn compute_turret_aim_offset(
        &self,
        u: &crate::UnitState,
        profile: &crate::UnitSimProfile,
        slot: usize,
    ) -> Vec2Fx {
        let Some(t) = u.turrets.get(slot) else {
            return Vec2Fx::ZERO;
        };
        let target = if t.attachment.is_some() {
            let Some(tu) = t.target else {
                return Vec2Fx::ZERO;
            };
            CombatTarget {
                unit: tu,
                slot: t.target_slot,
            }
        } else {
            let Some(primary_unit) = u.primary_target else {
                return Vec2Fx::ZERO;
            };
            CombatTarget {
                unit: primary_unit,
                slot: u.primary_target_slot,
            }
        };
        self.compute_turret_aim_offset_for(u, profile, slot, target)
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "aim draw bounds truncate to whole pixels matching WeaponDraw::aim"
    )]
    fn compute_turret_aim_offset_for(
        &self,
        u: &crate::UnitState,
        profile: &crate::UnitSimProfile,
        slot: usize,
        target: CombatTarget,
    ) -> Vec2Fx {
        let Some(t) = u.turrets.get(slot) else {
            return Vec2Fx::ZERO;
        };
        let canon_slot = if t.attachment.is_none() {
            shared_physical_turret_partner(profile, slot).map_or(slot, |partner| slot.min(partner))
        } else {
            slot
        };
        let slot_i32 = if t.attachment.is_some() {
            0_i32
        } else {
            i32::try_from(canon_slot).unwrap_or_default()
        };
        let Some(victim) = self.units.get(target.unit) else {
            return Vec2Fx::ZERO;
        };
        let spec_spread =
            resolve_unit_turret_spec(u, profile, slot).and_then(|s| s.aim_offset_spread_bits);
        let spread_bits = t.aim_spread.or(spec_spread);
        let spread_f = spread_bits.map_or(0.6_f32, f32::from_bits);
        if spread_f == 0.0_f32 {
            return Vec2Fx::ZERO;
        }
        let mut draw = WeaponDraw::mounted(self, u, canon_slot);
        draw.aim_spread = spread_bits;
        let bound = (wave_pixels(victim.target_radius(target.slot)) * spread_f) as i32;
        let hx = draw.draw(-bound, bound, 1 + slot_i32);
        let hy = draw.draw(-bound, bound, 2 + slot_i32);
        Vec2Fx::new(
            Fixed::from_ratio(i64::from(hx), 20),
            Fixed::from_ratio(i64::from(hy), 20),
        )
    }

    /// Computes fresh aim offsets and optional linked/attached locks across all turret slots
    /// whenever primary target `R` changes (`G25`).
    fn compute_all_turret_aim_offsets(
        &self,
        dense_idx: usize,
        profile: &crate::UnitSimProfile,
        lock_target: Option<CombatTarget>,
    ) -> TurretAimRefresh {
        let u_ref = &self.units.dense_slice()[dense_idx];
        let draw_count = u_ref.turrets.len();
        let mut offsets = [Vec2Fx::ZERO; 16];
        let mut extra_offsets: Vec<Vec2Fx> = Vec::new();
        let mut has_locks = false;
        let mut locks: Vec<Option<(UnitId, Option<u8>, WeaponDraw)>> = Vec::new();
        for (slot, t) in u_ref.turrets.iter().enumerate() {
            let off = self.compute_turret_aim_offset(u_ref, profile, slot);
            if slot < offsets.len() {
                offsets[slot] = off;
            } else {
                extra_offsets.push(off);
            }
            if let Some(exp) = lock_target
                && let Some(w) = self.weapon_proto(t.weapon_id)
            {
                let b = Self::battery(w);
                let w_prof = self.weapon_profile_for(t.weapon_id);
                let slot_not_water = profile
                    .turrets
                    .get(t.socket(slot))
                    .and_then(|ts| ts.can_attack_not_touching_water)
                    .unwrap_or(profile.can_attack_not_touching_water);
                let can_engage = self.units.get(exp.unit).is_some_and(|cand| {
                    self.can_weapon_engage_unit(
                        self.submerged_form(u_ref),
                        slot_not_water,
                        cand,
                        cand.target_position(exp.slot).unwrap_or(cand.pos),
                        w,
                        w_prof,
                    )
                });
                if (b.linked() || matches!(b, Battery::Attached { .. })) && can_engage {
                    if !has_locks {
                        has_locks = true;
                        locks.resize(draw_count, None);
                    }
                    locks[slot] =
                        Some((exp.unit, exp.slot, WeaponDraw::mounted(self, u_ref, slot)));
                }
            }
        }
        TurretAimRefresh {
            offsets,
            extra_offsets,
            has_locks,
            locks,
        }
    }

    /// Redraws the stored aim offset for `slot` after a successful discharge (`G25`).
    fn redraw_turret_aim_offset(&mut self, shooter: UnitId, slot: usize) {
        let Some((offset, partner)) = self.units.get(shooter).map(|u| {
            let profile = self
                .unit_profiles
                .get(u.unit_type.0)
                .unwrap_or(&self.default_unit_profile);
            let partner = shared_physical_turret_partner(profile, slot);
            (self.compute_turret_aim_offset(u, profile, slot), partner)
        }) else {
            return;
        };
        if let Some(u) = self.units.get_mut(shooter) {
            if let Some(t) = u.turrets.get_mut(slot) {
                t.aim_offset = offset;
            }
            if let Some(partner_idx) = partner
                && let Some(pt) = u.turrets.get_mut(partner_idx)
            {
                pt.aim_offset = offset;
            }
        }
    }

    pub(crate) fn begin_weapon_fire(&mut self, source: UnitId) {
        self.advance_weapon_stream(source, None, true);
    }

    /// Hold one aim point on the target until the turret fires. Acquiring a
    /// new target samples its radius without advancing the discharge stream.
    pub(crate) fn ground_aim_offset(
        &self,
        shooter: &crate::UnitState,
        index: usize,
        victim: &crate::UnitState,
        slot: Option<u8>,
    ) -> Vec2Fx {
        let turret = &shooter.turrets[index];
        if turret.target == Some(victim.id) && turret.target_slot == slot {
            turret.aim_offset
        } else {
            WeaponDraw::mounted(self, shooter, index).aim(
                victim.target_radius(slot),
                i32::try_from(index).unwrap_or_default(),
            )
        }
    }

    /// Projectile construction advances the stream once, before any speed or aim draws.
    pub(crate) fn prepare_projectile(&mut self, source: UnitId) -> u64 {
        self.prepare_mount_projectile(source, None)
    }

    fn prepare_mount_projectile(&mut self, source: UnitId, attachment: Option<u8>) -> u64 {
        let advance = attachment.is_some()
            || self
                .units
                .get(source)
                .is_none_or(|u| self.profile_for(u.unit_type).advance_rng_on_projectile);
        if advance {
            self.advance_weapon_stream(source, attachment, false);
        }
        self.allocate_object()
    }

    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        reason = "weapon draws use the low 32 bits and single-precision pixel feedback"
    )]
    pub(crate) fn scatter_projectile(
        &mut self,
        source: UnitId,
        mount: Option<usize>,
        target: Vec2Fx,
        target_kind: ScatterTarget,
        spread_px: Fixed,
        speed_spread: Fixed,
    ) -> (Vec2Fx, Fixed) {
        if spread_px <= Fixed::ZERO && speed_spread <= Fixed::ZERO {
            return (target, Fixed::ZERO);
        }
        let Some(unit) = self.units.get(source) else {
            return (target, Fixed::ZERO);
        };
        let attachment_slot = mount.and_then(|idx| {
            unit.turrets
                .get(idx)
                .and_then(|t| t.attachment)
                .map(usize::from)
        });
        let mut stream = mount.map_or_else(
            || WeaponDraw::new(self, unit),
            |index| WeaponDraw::mounted(self, unit, index),
        );
        let draw = |spread: Fixed, stream: WeaponDraw, salt| {
            let bound = (spread.to_raw() as f32 * (100.0 / Fixed::SCALE as f32)) as i32;
            stream.draw(-bound, bound, salt)
        };
        // A pixel per tick is three tiles per second.
        let speed_delta = if speed_spread > Fixed::ZERO {
            Fixed::from_ratio(i64::from(draw(speed_spread, stream, 1)) * 3, 100)
        } else {
            Fixed::ZERO
        };
        if spread_px <= Fixed::ZERO {
            return (target, speed_delta);
        }
        let ground = target_kind == ScatterTarget::Ground;
        let mut scatter_axis = |axis: Fixed, salt| {
            let offset = draw(spread_px, stream, salt);
            if ground {
                let impact_px =
                    axis.to_raw() as f32 * (20.0 / Fixed::SCALE as f32) + offset as f32 / 100.0;
                stream.counter = (stream.counter as f32 + impact_px) as i32;
            }
            axis.saturating_add(Fixed::from_ratio(i64::from(offset), 2000))
        };
        let x = scatter_axis(target.x, 2);
        let y = scatter_axis(target.y, if ground { 3 } else { 7 });
        if ground && let Some(unit) = self.units.get_mut(source) {
            if let Some(slot) = attachment_slot
                && let Some(child) = unit.attachments.get_mut(slot)
            {
                child.rng_counter = stream.counter;
            } else {
                unit.rng_counter = stream.counter;
            }
        }
        (Vec2Fx::new(x, y), speed_delta)
    }

    /// Compute the pivot, barrel and independent aim point of one linked mount.
    fn battery_muzzle(
        u: &crate::unit::UnitState,
        victim: &crate::unit::UnitState,
        target_slot: Option<u8>,
        lock: WeaponDraw,
        battery: Battery,
        index: u16,
    ) -> (Vec2Fx, Vec2Fx, u16) {
        let target_pos = victim.target_position(target_slot).unwrap_or(victim.pos);
        let radius = victim.target_radius(target_slot);
        let forward = sampled_axis(u.heading);
        let slot = i32::from(index);
        match battery {
            Battery::Twin {
                pivot_px,
                barrel_px,
                lateral_px,
            } => {
                let lateral = i64::from(lateral_px);
                let pivot = mount_position(u.pos, forward, i64::from(pivot_px), 0);
                let axis = sampled_axis(sight_bearing(target_pos + lock.aim(radius, 0) - pivot));
                let muzzle = mount_position(
                    pivot,
                    axis,
                    i64::from(barrel_px),
                    if index == 0 { lateral } else { -lateral },
                );
                (muzzle, target_pos + lock.aim(radius, slot + 1), 0)
            }
            Battery::Vertical => (u.pos, target_pos + lock.aim(radius, 9 - slot), 0),
            Battery::Independent {
                pivot_px,
                rear_pivot_px,
                lateral_px,
                barrel_px,
                aim_accel_tenths,
            } => {
                let lateral = i64::from(lateral_px);
                let pivot = mount_position(
                    u.pos,
                    forward,
                    i64::from(if index < 2 { pivot_px } else { rear_pivot_px }),
                    if index.is_multiple_of(2) {
                        -lateral
                    } else {
                        lateral
                    },
                );
                let desired =
                    crate::pixel::heading_degrees(target_pos + lock.aim(radius, slot + 4) - pivot);
                let wait = cannon_aim_delay(u.heading, desired, aim_accel_tenths);
                let bearing = crate::pixel::heading_bin(desired);
                let axis = if index == 0 {
                    u.heading.step_toward(
                        bearing,
                        crate::specs::binary_angle(f32::from(aim_accel_tenths), 3600.0),
                    )
                } else {
                    bearing
                };
                let muzzle = mount_position(pivot, sampled_axis(axis), i64::from(barrel_px), 0);
                (muzzle, target_pos + lock.aim(radius, slot), wait)
            }
            _ => (u.pos, target_pos, 0),
        }
    }

    /// Emitter offsets rotate with the mount and precede any barrel travel.
    #[expect(
        clippy::too_many_arguments,
        reason = "resolves emitter offset, exact muzzle pixel coordinates, and ground flight launch together"
    )]
    fn emitter_origin(
        &self,
        weapon: &rw_types::WeaponProto,
        flight: Option<crate::specs::ProjectileFlightSpec>,
        mut origin: Vec2Fx,
        origin_px: Option<(f32, f32)>,
        had_barrel_y: bool,
        angle: AngleFx,
        release: PendingRelease,
    ) -> (Vec2Fx, Option<GroundFlight>) {
        let had_emitters = !weapon.traits.emitters.is_empty();
        if let Some(offset) = weapon.traits.emitters.get(usize::from(release.emitter)) {
            origin = self.map.clamp_world_pos(mount_position(
                origin,
                Vec2Fx::from_angle(angle),
                i64::from(offset.forward_px),
                i64::from(offset.lateral_px),
            ));
        }
        if let Some(spec) = flight.filter(|f| {
            weapon.kind == ProjectileKind::Ballistic
                && f.vertical_speed_px > Fixed::ZERO
                && !f.target_ground
        }) {
            let shell = if had_barrel_y
                && !had_emitters
                && let Some((px, py)) = origin_px
            {
                GroundFlight::launch_px([px, py], release.aim_offset)
            } else {
                let muzzle_len = if had_barrel_y {
                    Fixed::ZERO
                } else {
                    spec.muzzle_offset
                };
                GroundFlight::launch(origin, angle, muzzle_len, release.aim_offset)
            };
            return (shell.position(), Some(shell));
        }
        (origin, None)
    }

    /// G10: Validates shooter and target eligibility at actual release time before any debit,
    /// projectile allocation, event emission, or reveal.
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "validates all shooter, mount, terrain, visibility, and reach invariants at release"
    )]
    fn can_release_mount_shot(
        &self,
        unit: &crate::UnitState,
        turret: &crate::TurretState,
        victim: &crate::UnitState,
        target: Vec2Fx,
        release: PendingRelease,
        profile: crate::specs::WeaponSimProfile,
        unit_profile: &crate::UnitSimProfile,
        turret_spec: Option<&crate::TurretSpec>,
    ) -> bool {
        if unit.is_embarked()
            || unit.under_construction
            || matches!(unit.stance, Stance::HoldFire | Stance::ReturnFire)
            || !Self::are_teams_hostile(unit.team, victim.team)
        {
            return false;
        }
        let victim_layer = self.live_combat_layer(victim);
        let victim_domain = self.combat_domain(victim);
        let victim_sub = victim_layer == crate::specs::CombatLayer::Underwater;
        let visible_ok = if victim.is_stealth {
            let tile = self.map.world_to_tile(target);
            self.fog.is_explicit_reveal_all(unit.team)
                || self.fog.is_tile_stealth_detected(unit.team, tile)
        } else if self.passive_requires_sight() {
            self.fog.unit_visibility_with_id(
                unit.team,
                victim.id,
                victim.team,
                target,
                victim.is_stealth,
                victim_sub,
            ) == UnitVisibility::Visible
        } else {
            true
        };
        if !visible_ok {
            return false;
        }
        if (profile.requires_shooter_submerged && !self.submerged_form(unit))
            || (profile.requires_shooter_surfaced && self.submerged_form(unit))
            || (profile.requires_shooter_in_water && !self.is_water_or_under_bridge_at(unit.pos))
        {
            return false;
        }
        let can_attack_land = unit_profile.can_attack_land_while_flying
            || unit.is_deployed
            || if unit.vertical_flight.is_some() {
                unit.altitude <= Fixed::from_ratio(1, 4)
            } else {
                unit.altitude <= Fixed::ONE
            };
        if !can_attack_land && victim_layer == crate::specs::CombatLayer::Surface {
            return false;
        }
        let shooter_elev = if !self.config.elevation_tactics
            || self.elevation_span == 0
            || unit.move_domain == MoveDomain::Air
        {
            0
        } else {
            let st = self.map.clamp_tile(self.map.world_to_tile(unit.pos));
            self.map.elevation_at(st).unwrap_or(1)
        };
        let dx = crate::pixel::pixels(target.x) - crate::pixel::pixels(unit.pos.x);
        let dy = crate::pixel::pixels(target.y) - crate::pixel::pixels(unit.pos.y);
        let d_sq = dx * dx + dy * dy;
        let melee_pad = if unit_profile.is_melee {
            crate::pixel::pixels(unit.radius)
                + crate::pixel::pixels(victim.target_radius(release.target_slot))
        } else {
            0.0_f32
        };
        let dep_bonus_px =
            if unit.is_deployed && turret_spec.is_none_or(|ts| ts.applies_deployed_range_bonus) {
                crate::pixel::pixels(unit_profile.deployed_range_bonus)
            } else {
                0.0_f32
            };
        if turret.attachment.is_none()
            && let Some(base_g) = self
                .live_range_override(unit)
                .map(crate::pixel::pixels)
                .or_else(|| unit_profile.max_attack_range_px_bits.map(f32::from_bits))
        {
            let g_tiles = self.effective_range_with_elevation(
                crate::pixel::tiles(base_g + dep_bonus_px),
                shooter_elev,
                target,
                victim_domain,
                victim.target_radius(release.target_slot),
            );
            let max_g = crate::pixel::pixels(g_tiles) + melee_pad;
            if d_sq >= max_g * max_g {
                return false;
            }
        }
        if let Some(ts) = turret_spec {
            if let Some(limit_bits) = ts.limiting_range_px_bits {
                let lim_tiles = self.effective_range_with_elevation(
                    crate::pixel::tiles(f32::from_bits(limit_bits) + dep_bonus_px),
                    shooter_elev,
                    target,
                    victim_domain,
                    victim.target_radius(release.target_slot),
                );
                let lim = crate::pixel::pixels(lim_tiles) + melee_pad;
                if d_sq > lim * lim {
                    return false;
                }
            }
            if let Some(min_bits) = ts.limiting_min_range_px_bits {
                let min_r = f32::from_bits(min_bits);
                if min_r > 0.0_f32 && d_sq < min_r * min_r {
                    return false;
                }
            }
        }
        true
    }

    /// Resolve one emitter against the live pivot and target. No projectile or
    /// discharge draw exists before this point, including during preparation.
    #[expect(
        clippy::too_many_lines,
        reason = "resolves release eligibility, hierarchical muzzle transform, and battery lead-aim"
    )]
    fn mount_shot(
        &self,
        shooter: UnitId,
        turret_index: usize,
        release: PendingRelease,
    ) -> Option<ShotRequest> {
        let unit = self.units.get(shooter)?;
        let turret = unit.turrets.get(turret_index)?;
        let victim = self.units.get(release.target)?;
        let target = victim.target_position(release.target_slot)?;
        let weapon = self.weapon_proto(turret.weapon_id)?;
        let profile = self.modular_weapon_profile_for(unit, turret.attachment, weapon.id);
        let battery = Self::battery(weapon);
        let unit_profile = self.profile_for(unit.unit_type);
        let turret_spec = resolve_unit_turret_spec(unit, unit_profile, turret_index);
        let slot_not_water = turret_spec
            .and_then(|ts| ts.can_attack_not_touching_water)
            .unwrap_or(unit_profile.can_attack_not_touching_water);
        if !self.can_release_mount_shot(
            unit,
            turret,
            victim,
            target,
            release,
            profile,
            unit_profile,
            turret_spec.as_ref(),
        ) {
            return None;
        }
        if victim.is_embarked()
            || !self.can_weapon_engage_unit(
                self.submerged_form(unit),
                slot_not_water,
                victim,
                target,
                weapon,
                profile,
            )
        {
            return None;
        }
        let (mut origin, mut origin_px, origin_z_px) = if let Some(mut ts) = turret_spec {
            if let Battery::Accelerating { barrel_px, .. } = battery
                && barrel_px > 0
            {
                ts.barrel_y_px_bits = Some(f32::from(barrel_px).to_bits());
            }
            let (px, py, pz) = compute_mount_muzzle_xyz_px(
                unit,
                unit_profile,
                turret_index,
                &ts,
                profile.origin,
                release.latched_barrel_odd,
            );
            let use_muzzle_xy = profile.origin != rw_types::WeaponOrigin::Turret
                || ts.parent_turret.is_some()
                || f32::from_bits(ts.recoil_offset_px_bits) != 0.0_f32
                || f32::from_bits(ts.barrel_x_px_bits) != 0.0_f32
                || ts.barrel_y_px_bits.is_some()
                || f32::from_bits(ts.barrel_odd_dx_px_bits) != 0.0_f32;
            if use_muzzle_xy {
                (
                    Vec2Fx::new(crate::pixel::tiles(px), crate::pixel::tiles(py)),
                    Some((px, py)),
                    pz,
                )
            } else {
                (turret.world_pos, None, pz)
            }
        } else {
            (turret.world_pos, None, unit_vertical_height_px(unit))
        };
        let barrel_deg = if turret.has_precise_angle {
            f32::from_bits(turret.world_angle_f32_bits)
        } else {
            degrees(turret.world_angle)
        };
        let mut target_pos = target;
        let angle = turret.world_angle;
        match battery {
            Battery::Twin { .. } | Battery::Independent { .. } | Battery::Vertical => {
                (origin, target_pos, _) = Self::battery_muzzle(
                    unit,
                    victim,
                    release.target_slot,
                    release.lock?,
                    battery,
                    u16::from(release.emitter),
                );
                origin_px = None;
            }
            Battery::Broadside {
                barrel_px,
                mirrored_mounts,
            } => {
                let offset = self
                    .profile_for(unit.unit_type)
                    .turret_spec_for(turret.socket(turret_index), weapon.id)?
                    .offset;
                origin = broadside_pivot(
                    unit.pos,
                    unit.heading,
                    offset,
                    turret_index,
                    mirrored_mounts,
                ) + sampled_axis(angle).scale(Fixed::from_ratio(i64::from(barrel_px), 20));
                origin_px = None;
                target_pos += release.aim_offset;
            }
            _ => {
                let is_target_ground = profile.flight_spec.is_some_and(|f| f.target_ground);
                if is_target_ground {
                    let lead_speed = profile.flight_spec.map_or(weapon.projectile_speed, |f| {
                        f.target_speed.max(f.initial_speed)
                    });
                    target_pos = self.map.clamp_world_pos(compute_ballistic_lead_pos(
                        origin,
                        target,
                        victim.vel,
                        lead_speed,
                        profile.effective_range,
                    ));
                } else if let Some(copy_aim) = profile.copy_aim_offset {
                    if copy_aim {
                        target_pos += release.aim_offset;
                    }
                } else {
                    let direct = matches!(battery, Battery::Attached { .. })
                        || direct_round(battery, profile.flight_spec);
                    if direct {
                        target_pos += release.aim_offset;
                    } else if weapon.kind == ProjectileKind::Ballistic {
                        target_pos = self.map.clamp_world_pos(compute_ballistic_lead_pos(
                            origin,
                            target,
                            victim.vel,
                            weapon.projectile_speed,
                            profile.effective_range,
                        ));
                    }
                }
                if let Battery::Accelerating { barrel_px, .. } = battery
                    && profile.flight_spec.is_none()
                    && turret_spec.is_none()
                {
                    origin +=
                        sampled_axis(angle).scale(Fixed::from_ratio(i64::from(barrel_px), 20));
                    origin_px = None;
                }
            }
        }
        let had_emitters = !weapon.traits.emitters.is_empty();
        let had_barrel_y = turret_spec.is_some_and(|ts| ts.barrel_y_px_bits.is_some());
        let (origin, ground_flight) = self.emitter_origin(
            weapon,
            profile.flight_spec,
            origin,
            origin_px,
            had_barrel_y,
            angle,
            release,
        );
        if had_emitters || ground_flight.is_some() {
            origin_px = None;
        }
        Some(ShotRequest {
            shooter,
            turret_index,
            attachment: turret.attachment,
            emitter: release.emitter,
            team: unit.team,
            weapon_id: weapon.id,
            battery,
            ground_flight,
            origin,
            origin_px,
            origin_z_px,
            aim_offset: release.aim_offset,
            barrel_deg,
            target_unit: release.target,
            target_slot: release.target_slot,
            target_pos,
        })
    }

    #[cfg(test)]
    #[expect(
        clippy::too_many_arguments,
        reason = "capture the complete launch state for each split pod"
    )]
    fn insert_scout_pod(
        &mut self,
        source: UnitId,
        spawn_seq: u64,
        spawn_pos: Vec2Fx,
        altitude: Fixed,
        target_pos: Vec2Fx,
        launch_angle: AngleFx,
        spawn_unit: rw_types::UnitTypeId,
        phase: Option<u16>,
    ) -> Option<ProjectileId> {
        let u = self.units.get(source)?;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "32-bit wrapped creation sequence matches scatter stream"
        )]
        let (team, owner, stealth, src_seq, src_rng) = (
            u.team,
            Some(u.owner),
            u.is_stealth,
            u.creation_seq as u32,
            u.rng_counter,
        );
        let init_speed = Fixed::from_ratio(9, 10);
        self.projectiles.insert_with(|id| ProjectileState {
            id,
            strategic_flight: None,
            ground_flight: None,
            tracking_offset: Vec2Fx::ZERO,
            beam: None,
            spawn_seq,
            weapon_id: WeaponId(0),
            kind: ProjectileKind::Ballistic,
            team,
            source,
            source_owner: owner,
            source_stealth: stealth,
            source_submerged: false,
            source_pos: u.pos,
            target_unit: None,
            target_slot: None,
            target_nuke: None,
            pos: spawn_pos,
            prev_pos: spawn_pos,
            origin_pos: spawn_pos,
            vel: Vec2Fx::from_angle(launch_angle).scale(init_speed),
            target_pos,
            speed: init_speed,
            damage: 123,
            splash_radius: Fixed::ZERO,
            shield_pierce_pct: 0,
            building_damage_mult_pct: 100,
            shield_damage_mult_pct: 100,
            deflectable: false,
            elapsed_ticks: 0,
            deflection_hp_centi: 0,
            shield_defection_mult_pct: 100,
            armour_ignore_amount: 0,
            area_damage_no_falloff: false,
            splash_damage: None,
            spawn_unit_on_impact: Some(spawn_unit),
            apex_reached: false,
            drift_phase: phase,
            pod_stage: Some(crate::projectile::PodStage::Launch),
            hits_submerged: false,
            splash_hits_all_domains: false,
            is_flame: false,
            homing_turn_rate: 728, // 4 deg/tick
            remaining_ticks: 90,
            is_air_target_only: false,
            altitude,
            friendly_fire: false,
            source_creation_seq: src_seq,
            source_rng_counter: src_rng,
            expiry_depth: 0,
            weapon_authored: false,
        })
    }

    /// The split and its successor each scatter around their parent's aim.
    /// Consume both position draws in sequence, including pixel feedback.
    fn pod_target(
        &mut self,
        source: UnitId,
        target: Vec2Fx,
        spread: Fixed,
    ) -> (Vec2Fx, Option<u16>) {
        let Some(unit) = self.units.get(source) else {
            return (target, None);
        };
        let mut draw = WeaponDraw::new(self, unit);
        let phase = Some(draw.phase());
        let limit = (spread * Fixed::from_int(100)).to_int_round();
        draw.counter = draw.counter.wrapping_add(1);
        let mut axis = |value: Fixed, salt| {
            let px100 = (value * Fixed::from_int(20)).to_raw();
            let centi = (i64::from(px100) * 100 + 32768) / 65536
                + i64::from(draw.draw(-limit, limit, salt));
            draw.counter = draw
                .counter
                .wrapping_add(i32::try_from(centi / 100).unwrap_or_default());
            Fixed::from_ratio(centi, 2000)
        };
        let result = Vec2Fx::new(axis(target.x, 2), axis(target.y, 3));
        if let Some(u) = self.units.get_mut(source) {
            u.rng_counter = draw.counter;
        }
        (self.map.clamp_world_pos(result), phase)
    }

    fn pod_spread(&self, source: UnitId) -> Fixed {
        self.units
            .get(source)
            .and_then(|u| {
                u.turrets
                    .iter()
                    .map(|t| {
                        self.weapon_profile_for(t.weapon_id)
                            .split_target_ground_spread_px
                    })
                    .find(|&s| s > Fixed::ZERO)
            })
            .unwrap_or(Fixed::ZERO)
    }

    fn pod_source(&self, id: UnitId) -> Option<PodSource> {
        self.units
            .get(id)
            .map(PodSource::from)
            .or_else(|| self.retired_pod_sources.get(&id).copied())
    }

    fn update_pod_counter(&mut self, id: UnitId, update: impl FnOnce(i32) -> i32) {
        if let Some(u) = self.units.get_mut(id) {
            u.rng_counter = update(u.rng_counter);
        } else if let Some(source) = self.retired_pod_sources.get_mut(&id) {
            source.counter = update(source.counter);
        }
    }

    /// Exact binary32 scatter/phase draw for multi-stage scout pods (`T12`).
    #[expect(
        clippy::cast_possible_truncation,
        reason = "signed 32-bit wrap matches deterministic scatter stream"
    )]
    fn pod_rand(&self, source: UnitId, min: i32, max: i32, salt: i32) -> i32 {
        let Some(u) = self.pod_source(source) else {
            return min;
        };
        unit_scatter_rand(
            self.seed as i32,
            (self.tick.0 as i32).wrapping_add(1),
            u.identity.cast_signed(),
            crate::pixel::pixels(u.pos.x),
            crate::pixel::pixels(u.pos.y),
            u.counter,
            min,
            max,
            salt,
        )
    }

    /// Consumes a fresh wobble phase `I` in `[0.0, 1.0)` using the live source unit when
    /// available, or the projectile's retained source identity/counter after source death (`RC1474`).
    #[expect(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        reason = "phase draw in 0..1000 fits in binary32 and 32-bit wrap matches scatter stream"
    )]
    fn draw_pod_wobble_phase_with_fallback(
        &mut self,
        source: UnitId,
        fallback_seq: u32,
        fallback_rng: &mut i32,
        fallback_pos: Vec2Fx,
    ) -> f32 {
        if self.units.get(source).is_some() {
            return self.draw_pod_wobble_phase(source);
        }
        let bc = *fallback_rng;
        let raw = unit_scatter_rand(
            self.seed as i32,
            (self.tick.0 as i32).wrapping_add(1),
            i64::from(fallback_seq),
            crate::pixel::pixels(fallback_pos.x),
            crate::pixel::pixels(fallback_pos.y),
            bc,
            0,
            1_000,
            bc,
        );
        *fallback_rng = fallback_rng.wrapping_add(1);
        (raw as f32) * 0.001_f32
    }

    /// Consumes a fresh wobble phase `I` in `[0.0, 1.0)` and increments `source.rng_counter` (`T12`).
    #[expect(
        clippy::cast_precision_loss,
        reason = "phase draw in 0..1000 fits exactly in binary32"
    )]
    fn draw_pod_wobble_phase(&mut self, source: UnitId) -> f32 {
        let bc = self.pod_source(source).map_or(0, |u| u.counter);
        let raw = self.pod_rand(source, 0, 1_000, bc);
        self.update_pod_counter(source, |v| v.wrapping_add(1));
        (raw as f32) * 0.001_f32
    }

    /// Applies `T12` ground spread around `(parent_aim_x, parent_aim_y)` and updates `source.rng_counter`.
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        reason = "exact binary32 truncation feedback into rng_counter"
    )]
    fn draw_pod_spread_aim(
        &mut self,
        source: UnitId,
        parent_aim_x: f32,
        parent_aim_y: f32,
        spread_px: f32,
    ) -> (f32, f32) {
        if spread_px == 0.0_f32 {
            return (parent_aim_x, parent_aim_y);
        }
        let lo = (-spread_px * 100.0_f32) as i32;
        let hi = (spread_px * 100.0_f32) as i32;
        let dx = (self.pod_rand(source, lo, hi, 2) as f32) / 100.0_f32;
        let aim_x = parent_aim_x + dx;
        self.update_pod_counter(source, |n| (n as f32 + aim_x) as i32);
        let dy = (self.pod_rand(source, lo, hi, 3) as f32) / 100.0_f32;
        let aim_y = parent_aim_y + dy;
        self.update_pod_counter(source, |n| (n as f32 + aim_y) as i32);
        (aim_x, aim_y)
    }

    /// Inserts a binary32 multi-stage scout pod projectile (`T10`–`T12`).
    #[expect(
        clippy::too_many_arguments,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "inserts complete binary32 pod stage state cleanly"
    )]
    fn insert_pod_stage_projectile(
        &mut self,
        source: UnitId,
        team: TeamId,
        owner: Option<rw_types::PlayerId>,
        stealth: bool,
        source_pos: Vec2Fx,
        spawn_unit: rw_types::UnitTypeId,
        stage: crate::projectile::PodStage,
        pf: crate::projectile::PodFlightState,
    ) -> Option<ProjectileId> {
        let spawn_seq = self.allocate_object();
        let x = f32::from_bits(pf.x_bits);
        let y = f32::from_bits(pf.y_bits);
        let h = f32::from_bits(pf.height_bits);
        let az = f32::from_bits(pf.az_bits);
        let speed_px = f32::from_bits(pf.speed_bits);
        let ax = f32::from_bits(pf.aim_x_bits);
        let ay = f32::from_bits(pf.aim_y_bits);
        let pos = Vec2Fx::new(crate::pixel::tiles(x), crate::pixel::tiles(y));
        let target_pos = Vec2Fx::new(crate::pixel::tiles(ax), crate::pixel::tiles(ay));
        let [ux, uy] = crate::pixel::direction_deg(az);
        let speed_tiles_per_sec = crate::pixel::fixed(speed_px * 3.0_f32);
        let vel = Vec2Fx::new(
            crate::pixel::fixed(ux * speed_px * 3.0_f32),
            crate::pixel::fixed(uy * speed_px * 3.0_f32),
        );
        let turn_deg = f32::from_bits(pf.turn_rate_bits);
        let turn_raw = ((turn_deg * (65_536.0_f32 / 360.0_f32)).round().max(0.0_f32)) as u16;
        let phase_milli = ((f32::from_bits(pf.wobble_phase_bits) * 1_000.0_f32)
            .round()
            .clamp(0.0_f32, 999.0_f32)) as u16;
        let retained = self.pod_source(source)?;
        let (src_seq, src_rng) = (retained.identity as u32, retained.counter);
        let id = self.projectiles.insert_with(|id| ProjectileState {
            id,
            strategic_flight: None,
            ground_flight: None,
            tracking_offset: Vec2Fx::ZERO,
            beam: None,
            spawn_seq,
            weapon_id: WeaponId(0),
            kind: ProjectileKind::Ballistic,
            team,
            source,
            source_owner: owner,
            source_stealth: stealth,
            source_submerged: false,
            source_pos,
            target_unit: None,
            target_slot: None,
            target_nuke: None,
            pos,
            prev_pos: pos,
            origin_pos: pos,
            vel,
            target_pos,
            speed: speed_tiles_per_sec,
            damage: 0,
            splash_radius: Fixed::ZERO,
            shield_pierce_pct: 0,
            building_damage_mult_pct: 100,
            shield_damage_mult_pct: 100,
            deflectable: false,
            elapsed_ticks: f32::from_bits(pf.age_bits).max(0.0_f32) as u32,
            deflection_hp_centi: 0,
            shield_defection_mult_pct: 100,
            armour_ignore_amount: 0,
            area_damage_no_falloff: false,
            splash_damage: None,
            spawn_unit_on_impact: Some(spawn_unit),
            apex_reached: pf.apex_reached,
            drift_phase: Some(phase_milli),
            pod_stage: Some(stage),
            hits_submerged: false,
            splash_hits_all_domains: false,
            is_flame: false,
            homing_turn_rate: turn_raw,
            remaining_ticks: f32::from_bits(pf.life_bits).max(0.0_f32) as u32,
            is_air_target_only: false,
            altitude: crate::pixel::tiles(h),
            friendly_fire: false,
            source_creation_seq: src_seq,
            source_rng_counter: src_rng,
            expiry_depth: 0,
            weapon_authored: false,
        });
        if let Some(pid) = id {
            self.insert_pod_flight(pid, pf);
        }
        id
    }

    /// Releases Nautilus scout pods from an explicit completed work entry (`T03`, `T10`–`T12`).
    /// Preserves paid work across dive/surface conversions (no `is_submerged` veto).
    #[expect(
        clippy::too_many_lines,
        reason = "T10 carrier stage split and multi-pod scatter launch in one cohesive routine"
    )]
    pub(crate) fn release_scout_pods_explicit(
        &mut self,
        source: UnitId,
        target: Vec2Fx,
        payload: rw_types::UnitTypeId,
        count: u16,
    ) {
        let Some((center, hull_deg, team, owner, stealth, dive_model, sub_depth, alt)) =
            self.units.get_mut(source).and_then(|u| {
                if u.is_embarked() || u.under_construction {
                    return None;
                }
                u.scout_bot_cast_ticks = 0;
                u.scout_bot_target = None;
                u.scout_bot_payload = None;
                u.vel = Vec2Fx::ZERO;
                Some((
                    u.pos,
                    u.signed_heading_deg(),
                    u.team,
                    Some(u.owner),
                    u.is_stealth,
                    u.unit_type,
                    u.submerge_depth,
                    u.altitude,
                ))
            })
        else {
            return;
        };

        // T10/T12: Exact carrier stage + firing-tick short-step + expiry split at +15° / -180°.
        let [h_cos, h_sin] = crate::pixel::direction_deg(hull_deg);
        let sx = crate::pixel::pixels(center.x);
        let sy = crate::pixel::pixels(center.y);
        // Rotate local (forward 22 px, right 10 px) by hull, then add 1 px barrel along turret angle
        // (`idleDir = 0`, aligned with hull), then compute carrier bearing from muzzle to target.
        let muzzle_x = sx + h_cos * 23.0_f32 - h_sin * 10.0_f32;
        let muzzle_y = sy + h_sin * 23.0_f32 + h_cos * 10.0_f32;
        let tx = crate::pixel::pixels(target.x);
        let ty = crate::pixel::pixels(target.y);
        let bearing = crate::pixel::bearing_degrees(tx - muzzle_x, ty - muzzle_y);
        let is_nautilus =
            self.profile_for(dive_model).dive_model == crate::specs::DiveModel::Nautilus;
        let init_height = if is_nautilus {
            if self.is_water_or_under_bridge_at(center) {
                crate::pixel::scalar(sub_depth)
            } else {
                2.0_f32
            }
        } else {
            crate::pixel::pixels(alt)
        };

        // Original shot advances shooter counter by `1 + (creation_seq as i32)`.
        self.begin_weapon_fire(source);
        // Carrier projectile consumes object seq and one wobble phase `I` draw.
        let _carrier_seq = self.allocate_object();
        let carrier_phase = self.draw_pod_wobble_phase(source);

        let mut carrier = crate::projectile::PodFlightState {
            x_bits: muzzle_x.to_bits(),
            y_bits: muzzle_y.to_bits(),
            height_bits: init_height.to_bits(),
            az_bits: bearing.to_bits(),
            speed_bits: 5.0_f32.to_bits(),
            life_bits: 0.0_f32.to_bits(),
            age_bits: 0.0_f32.to_bits(),
            aim_x_bits: tx.to_bits(),
            aim_y_bits: ty.to_bits(),
            wobble_phase_bits: carrier_phase.to_bits(),
            turn_rate_bits: 0.0_f32.to_bits(),
            near_turn_rate_bits: (-1.0_f32).to_bits(),
            max_speed_bits: 5.0_f32.to_bits(),
            accel_bits: 0.0_f32.to_bits(),
            ballistic_delay_bits: 0.0_f32.to_bits(),
            ballistic_apex_bits: 0.0_f32.to_bits(),
            spread_px_bits: 0.0_f32.to_bits(),
            apex_reached: false,
        };
        carrier.step_carrier();

        let spread_px = self
            .units
            .get(source)
            .and_then(|u| {
                u.turrets.iter().find_map(|mount| {
                    let profile = self.weapon_profile_for(mount.weapon_id);
                    let spread = profile.split_target_ground_spread_px;
                    (spread > Fixed::ZERO
                        || self
                            .weapon_proto(mount.weapon_id)
                            .is_some_and(|p| p.traits.split_target_ground_spread_px.is_some()))
                    .then(|| crate::pixel::scalar(spread))
                })
            })
            .unwrap_or(5.0);
        for offset_deg in [15.0_f32, -180.0_f32]
            .into_iter()
            .cycle()
            .take(usize::from(count))
        {
            let phase = self.draw_pod_wobble_phase(source);
            let (aim_x, aim_y) = self.draw_pod_spread_aim(source, tx, ty, spread_px);
            let split_az = bearing + offset_deg;
            let pf = crate::projectile::PodFlightState {
                x_bits: carrier.x_bits,
                y_bits: carrier.y_bits,
                height_bits: carrier.height_bits,
                az_bits: split_az.to_bits(),
                speed_bits: 0.3_f32.to_bits(),
                life_bits: 90.0_f32.to_bits(),
                age_bits: 0.0_f32.to_bits(),
                aim_x_bits: aim_x.to_bits(),
                aim_y_bits: aim_y.to_bits(),
                wobble_phase_bits: phase.to_bits(),
                turn_rate_bits: 4.0_f32.to_bits(),
                near_turn_rate_bits: (-1.0_f32).to_bits(),
                max_speed_bits: 6.0_f32.to_bits(),
                accel_bits: 0.05_f32.to_bits(),
                ballistic_delay_bits: 20.0_f32.to_bits(),
                ballistic_apex_bits: 50.0_f32.to_bits(),
                spread_px_bits: spread_px.to_bits(),
                apex_reached: false,
            };
            let _ = self.insert_pod_stage_projectile(
                source,
                team,
                owner,
                stealth,
                center,
                payload,
                crate::projectile::PodStage::Launch,
                pf,
            );
        }
    }

    /// Steps shields, self-repair, Laser Defense, Anti-Nuke auto-intercept, multi-turret
    /// tracking/firing, projectile flight/impacts, expanding nuke waves, damage resolution, and wreck decay.
    pub(crate) fn tick_combat(&mut self, events: &mut TickEvents) {
        let (any_laser, any_energy, modules_team_mask, any_modular_children) =
            self.tick_shields_and_self_repair();
        if any_laser {
            // CB-014: Native Laser Defense towers run before weapons; custom laser defense
            // mounts run after weapons and before shared unit energy recharge.
            self.tick_laser_defense(events, LaserDefensePass::Towers);
        }
        self.tick_anti_nuke_launchers();
        self.tick_turrets_and_fire(events, modules_team_mask);
        if any_laser {
            self.tick_laser_defense(events, LaserDefensePass::Custom);
        }
        if any_energy {
            // G26: Weapons and custom laser defenses debit energy before per-update recharge runs.
            self.tick_unit_energy_recharge(events);
        }
        self.tick_projectiles(events);
        let scout_releases = core::mem::take(&mut self.pending_scout_releases);
        for (source, target, payload, count) in scout_releases {
            self.release_scout_pods_explicit(source, target, payload, count);
        }
        self.tick_nuke_shockwaves(events);
        if any_modular_children || self.has_pending_modular_damage {
            self.flush_modular_damage_events();
        }
        self.tick_wrecks();
    }

    /// G26: Advances unit energy pools strictly AFTER weapons and modules debit energy.
    fn tick_unit_energy_recharge(&mut self, events: &mut TickEvents) {
        let mut expired_energy_units = core::mem::take(&mut self.tick_scratch.expired_energy_units);
        expired_energy_units.clear();
        let len = self.units.len();
        for idx in 0..len {
            let Some((uid, unit_type)) = self.units.get_dense(idx).and_then(|u| {
                (!u.under_construction && !u.is_embarked() && u.max_energy > Fixed::ZERO)
                    .then_some((u.id, u.unit_type))
            }) else {
                continue;
            };
            let (energy_regen, energy_regen_recharging, energy_decay_kills, laser_spec, is_tower) = {
                let p = self.profile_for(unit_type);
                (
                    p.energy_regen_per_sec,
                    p.energy_regen_when_recharging_per_sec,
                    p.energy_decay_kills_unit,
                    p.laser_defense,
                    p.role == crate::UnitRole::LaserDefense,
                )
            };
            if let Some(u) = self.units.get_dense_mut(idx) {
                let rate = if u.energy_recharging {
                    energy_regen_recharging.unwrap_or(energy_regen)
                } else {
                    energy_regen
                };
                if rate < Fixed::ZERO || u.afterburner_ticks == 0 {
                    u.recharge(rate);
                }
                if !is_tower && let Some(spec) = laser_spec {
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "unit energy in micro-units fits cleanly in i64"
                    )]
                    let micros = (f64::from(u.energy_balance()) * 1_000_000.0).round() as i64;
                    u.laser_energy_micros = micros.clamp(0, spec.max_energy_micros.max(micros));
                    u.laser_recharging_to_full = u.energy_recharging;
                    u.laser_charges = spec.remaining_shots(u.laser_energy_micros);
                }
                if energy_decay_kills && u.energy_balance() <= 0.0 {
                    expired_energy_units.push(uid);
                }
            }
        }
        let any_expired = !expired_energy_units.is_empty();
        for &uid in &expired_energy_units {
            self.consume_unit(uid, events);
        }
        self.tick_scratch.expired_energy_units = expired_energy_units;
        if any_expired {
            self.rebuild_spatial_grid_combat();
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "single-pass shield regen, self-repair, vertical flight, afterburner, and passenger healing"
    )]
    fn tick_shields_and_self_repair(&mut self) -> (bool, bool, u64, bool) {
        let mut passenger_heals: Vec<(UnitId, Fixed)> = Vec::new();
        let mut any_layer_changed = false;
        let mut any_laser = false;
        let mut any_energy = false;
        let mut modules_team_mask = 0_u64;
        let mut any_modular_children = false;
        let len = self.units.len();
        for idx in 0..len {
            let Some((
                unit_type,
                team,
                under_construction,
                is_embarked,
                has_energy,
                has_mod_laser,
                laser_active,
                mod_used,
                mod_children_alloc,
            )) = self.units.get_dense(idx).map(|u| {
                (
                    u.unit_type,
                    u.team,
                    u.under_construction,
                    u.is_embarked(),
                    u.max_energy > Fixed::ZERO,
                    u.modular_has_laser,
                    u.laser_active_ticks > 0 || u.laser_cooldown > 0,
                    u.modular_slots_used > 0,
                    u.modular_slot_children.is_allocated(),
                )
            })
            else {
                continue;
            };
            if mod_used {
                modules_team_mask |= 1_u64 << team.0.min(63);
            }
            any_modular_children |= mod_children_alloc;
            if under_construction || is_embarked {
                continue;
            }
            any_energy |= has_energy;
            // O(1) fast skip for ordinary non-shielded, non-vertical, non-laser units
            // (~80-90% of all units on 5,000-unit battles).
            if !has_mod_laser
                && !laser_active
                && !mod_used
                && !mod_children_alloc
                && let Some(u) = self.units.get_dense(idx)
                && u.shield_flash_accum_bits == 0
                && u.shield_hit_flash_pct == 0
                && u.afterburner_ticks == 0
                && u.vertical_flight.is_none()
                && u.max_shield == 0
                && u.passengers.is_empty()
                && self
                    .unit_hot_cache
                    .get(unit_type.0)
                    .is_some_and(|hot| !hot.needs_shield_repair_tick)
            {
                continue;
            }
            let (
                shield_regen,
                deployed_shield_regen,
                regen_delay,
                self_repair,
                passenger_heal,
                max_module_slots,
                land_on_ground,
                cruise_altitude,
                has_chassis_laser,
            ) = {
                let profile = self.profile_for(unit_type);
                (
                    profile.shield_regen_per_sec,
                    profile.deployed_shield_regen_per_sec,
                    u64::from(profile.shield_regen_delay_ticks),
                    profile.self_repair_per_sec,
                    profile.passenger_heal_per_sec,
                    profile.max_module_slots,
                    profile.land_on_ground,
                    profile.cruise_altitude,
                    profile.laser_defense.is_some(),
                )
            };
            if has_chassis_laser || max_module_slots > 0 || has_mod_laser || laser_active {
                any_laser = true;
            }

            if passenger_heal > Fixed::ZERO
                && let Some(u) = self.units.get_dense(idx)
            {
                for &pid in &u.passengers {
                    passenger_heals.push((pid, passenger_heal));
                }
            }

            let effective_lift = self.effective_lift(unit_type);
            let wr = self.work_rules.get(unit_type.0);
            let hover_bob = wr.and_then(|r| r.hover_bob);
            let submerge_bob = wr.and_then(|r| r.submerge_bob);
            let mut submerge_flipped = false;
            let prev_layer = self.units.get_dense(idx).and_then(|u| {
                (hover_bob.is_some()
                    || submerge_bob.is_some()
                    || effective_lift.is_some()
                    || u.vertical_flight.is_some()
                    || u.transform_ticks > 0)
                    .then(|| self.live_combat_layer(u))
            });
            if let Some(u) = self.units.get_dense_mut(idx) {
                let effective_lift = (u.move_domain == MoveDomain::Air)
                    .then_some(effective_lift)
                    .flatten();
                if u.shield_flash_accum_bits != 0 || u.shield_hit_flash_pct != 0 {
                    let is_native_ramping_hover = self
                        .unit_hot_cache
                        .get(unit_type.0)
                        .is_some_and(|hot| hot.is_native_ramping_hover);
                    // CB-035: Custom shielded units include the 2% exponential shield-flash term.
                    u.decay_shield_flash_with(!is_native_ramping_hover);
                }
                if u.afterburner_ticks > 0 {
                    if u.max_energy > Fixed::ZERO && u.boost_energy_drain_per_tick > Fixed::ZERO {
                        // End the boost one tick after the final energy draw.
                        if u.energy <= Fixed::ZERO {
                            u.afterburner_ticks = 0;
                        } else {
                            u.set_energy_balance(
                                u.energy_balance() - u.boost_energy_drain_per_tick.to_f32(),
                            );
                            u.afterburner_ticks = u.afterburner_ticks.saturating_sub(1).max(1);
                        }
                    } else {
                        u.afterburner_ticks = u.afterburner_ticks.saturating_sub(1);
                    }
                    if u.afterburner_ticks == 0 {
                        // Afterburner exit: restore full energy and base movement/turn rates
                        // so weapons and normal flight handling resume immediately.
                        if u.max_energy > Fixed::ZERO {
                            u.set_energy_balance(u.max_energy.to_f32());
                            u.energy_recharging = false;
                        }
                        if let Some(turn_rate) = self
                            .unit_hot_cache
                            .get(unit_type.0)
                            .map(|hot| hot.default_turn_rate_per_tick)
                            .or_else(|| self.registry.unit(unit_type).map(|p| p.turn_rate_per_tick))
                        {
                            u.turn_rate_per_tick = turn_rate;
                        }
                        if !u.is_deployed && u.deploy_transition_ticks == 0 {
                            u.move_speed = u.base_move_speed;
                        }
                    }
                }
                if let Some(flight) = &mut u.vertical_flight {
                    if let Some(sub_bob) = submerge_bob {
                        // G35: Custom submerged-only birth (`z = 0 -> target -8`, drift, falling
                        // accel `0.03`, submerged at `z <= -1.0`), updated on the birth tick and every
                        // subsequent update in the vertical height pass.
                        let (next_d, derived_sub) = flight.advance_submerge_bob(sub_bob);
                        u.submerge_depth = next_d;
                        u.submerge_target = true;
                        if u.is_submerged != derived_sub {
                            u.is_submerged = derived_sub;
                            submerge_flipped = true;
                        }
                    } else {
                        let lift = effective_lift;
                        let stationary = if matches!(u.order, UnitOrder::BuildBlueprint { .. }) {
                            !flight.approach.moving
                        } else {
                            u.vel == Vec2Fx::ZERO
                        };
                        let over_liquid = self
                            .map
                            .tile_at(self.map.world_to_tile(u.pos))
                            .is_some_and(|terrain| {
                                matches!(
                                    terrain,
                                    rw_types::TerrainKind::DeepWater
                                        | rw_types::TerrainKind::ShallowWater
                                        | rw_types::TerrainKind::MoltenSlag
                                )
                            });
                        if let Some(bob) = hover_bob {
                            u.altitude = flight.advance_hover_bob(bob, u.unloading_active);
                        } else if let Some(lift) = lift {
                            // G01/G06: Drive idle clock `s` from movement intent (`had_prev_move_req`)
                            // independent of terrain; land iff `enabled && !move_req && !overLiquid
                            // && s > 3 && (!onlyIdle || idle)`.
                            let move_req = if matches!(u.order, UnitOrder::BuildBlueprint { .. }) {
                                flight.approach.moving
                            } else {
                                u.had_prev_move_req
                            };
                            let land_allowed = land_on_ground
                                && !over_liquid
                                && (!lift.only_idle || matches!(u.order, UnitOrder::Idle));
                            u.altitude = flight.lift(lift, cruise_altitude, move_req, land_allowed);
                        } else if u.move_domain != MoveDomain::Naval {
                            let settle = land_on_ground
                                && stationary
                                && matches!(
                                    u.order,
                                    UnitOrder::Idle
                                        | UnitOrder::AttackTarget { .. }
                                        | UnitOrder::UnloadAt { .. }
                                        | UnitOrder::BuildBlueprint { .. }
                                        | UnitOrder::Build { .. }
                                )
                                && !over_liquid;
                            u.altitude = flight.advance(
                                u.move_domain,
                                cruise_altitude,
                                settle,
                                u.is_deployed,
                            );
                        }
                    }
                }
            }
            if submerge_flipped {
                self.fog_dirty = true;
            }
            if let Some(prev) = prev_layer
                && let Some(u) = self.units.get_dense(idx)
                && (self.live_combat_layer(u) != prev || submerge_flipped)
            {
                any_layer_changed = true;
            }
            if let Some(u) = self.units.get_dense_mut(idx) {
                // Fractional shield regeneration:
                // - Base/deployed shield regen respects `shield_regen_delay_ticks`.
                // - Completed Modular Spider `ShieldGen` slots pulse `+30` parent shield every
                //   `60` ticks (even while taking damage / inside `shield_regen_delay_ticks`).
                if u.max_shield > 0 {
                    let base_sh_regen = if u
                        .last_damaged_tick
                        .is_none_or(|hit| self.tick.0.saturating_sub(hit) >= regen_delay)
                    {
                        if u.is_deployed {
                            deployed_shield_regen.unwrap_or(shield_regen)
                        } else {
                            shield_regen
                        }
                    } else {
                        Fixed::ZERO
                    };
                    // DA-008: Modular Spider ShieldGen uses discrete 60-tick +30 pulses below;
                    // continuous regen applies strictly to base/deployed chassis shield regen.
                    if base_sh_regen != Fixed::ZERO {
                        u.apply_fractional_shield_regen(base_sh_regen);
                    }
                }
                if max_module_slots > 0 && u.max_shield > 0 {
                    for s_idx in 0..u.modular_slots.len() {
                        if u.modular_slots[s_idx].kind != rw_types::ModularSlotKind::ShieldGen {
                            continue;
                        }
                        // A01: ShieldGen triggers +30 on its install update when its
                        // persistent 60-tick auto-trigger cooldown is 0, freezes that
                        // cooldown while incomplete, then counts down upon completion
                        // (tick 1002: 60->59, next pulses on 1061, 1121, ...). Keeping
                        // `auto_trigger_cooldown` across cancel/reinstall prevents
                        // repeated install/cancel free-shield farming.
                        let completed = u.modular_slot_work[s_idx].completed;
                        let (pulse, cd_after) = {
                            let child = &mut u.modular_slot_children[s_idx];
                            let fired = if child.install_auto_trigger_pending {
                                child.install_auto_trigger_pending = false;
                                if child.auto_trigger_cooldown == 0 {
                                    child.auto_trigger_cooldown = 60;
                                    true
                                } else {
                                    child.auto_trigger_cooldown =
                                        child.auto_trigger_cooldown.saturating_sub(1);
                                    false
                                }
                            } else if completed {
                                if child.auto_trigger_cooldown > 0 {
                                    child.auto_trigger_cooldown =
                                        child.auto_trigger_cooldown.saturating_sub(1);
                                }
                                if child.auto_trigger_cooldown == 0 {
                                    child.auto_trigger_cooldown = 60;
                                    true
                                } else {
                                    false
                                }
                            } else {
                                false
                            };
                            (fired, child.auto_trigger_cooldown)
                        };
                        u.modular_slot_income_timers[s_idx] = cd_after.saturating_sub(1);
                        if pulse {
                            u.set_shield_balance(u.shield_balance() + 30.0);
                        }
                    }
                }
                // Fractional self-repair on chassis (S11: active Modular Spider slot regen runs
                // inside `tick_modular_slots` strictly after self-build completion).
                if self_repair > Fixed::ZERO && u.hp < u.max_hp {
                    let _ = u.apply_fractional_hp_heal(self_repair);
                }
            }
        }

        if any_layer_changed {
            self.rebuild_spatial_grid_combat();
        }

        for (pid, rate) in passenger_heals {
            // `transportUnitsHealBy`: heals hull HP only, never shields.
            if let Some(p) = self.units.get_mut(pid)
                && p.hp < p.max_hp
            {
                let _ = p.apply_fractional_hp_heal(rate);
            }
        }
        (
            any_laser,
            any_energy,
            modules_team_mask,
            any_modular_children,
        )
    }

    /// Returns the active [`crate::specs::LaserDefenseSpec`] for a unit (honoring deployed-only
    /// laser defense on `support_hovertank` and dynamically installed Modular Spider modules).
    pub(crate) fn effective_laser_defense_spec(
        &self,
        unit_type: rw_types::UnitTypeId,
        is_deployed: bool,
        modular_has_laser: bool,
    ) -> Option<crate::specs::LaserDefenseSpec> {
        let profile = self.profile_for(unit_type);
        if let Some(spec) = profile.laser_defense {
            if profile.laser_defense_only_when_deployed && !is_deployed {
                return None;
            }
            return Some(spec);
        }
        if profile.max_module_slots > 0 && modular_has_laser {
            return Some(crate::specs::MODULAR_SPIDER_LASER_SPEC);
        }
        None
    }

    /// Returns the active [`crate::specs::AntiNukeSpec`] for a unit (honoring `Modular Spider`
    /// dynamically installed Anti-Nuke module).
    pub(crate) fn effective_anti_nuke_spec(
        &self,
        unit_type: rw_types::UnitTypeId,
        modular_has_anti_nuke: bool,
    ) -> Option<crate::specs::AntiNukeSpec> {
        let profile = self.profile_for(unit_type);
        if let Some(spec) = profile.anti_nuke_spec {
            return Some(spec);
        }
        if profile.max_module_slots > 0 && modular_has_anti_nuke {
            return Some(crate::specs::MODULAR_SPIDER_ANTI_NUKE_SPEC);
        }
        None
    }

    #[expect(
        clippy::too_many_lines,
        reason = "laser defense ticks continuous micro-unit capacitor recharge, lockout, age-gated strict-radius first-eligible deflection"
    )]
    fn tick_laser_defense(&mut self, events: &mut TickEvents, pass: LaserDefensePass) {
        let mut intercept_hits = core::mem::take(&mut self.scratch_laser_hits);
        intercept_hits.clear();
        let mut pending_proj_hp = core::mem::take(&mut self.scratch_laser_pending_hp);
        pending_proj_hp.clear();
        let pending_hp_for = |table: &[(ProjectileId, i32)], pid: ProjectileId, base: i32| -> i32 {
            table
                .iter()
                .rev()
                .find(|&&(id, _)| id == pid)
                .map_or(base, |&(_, hp)| hp)
        };
        let fast_speed_threshold = Fixed::from_int(24); // 8.0 px/tick = 24.0 tiles/s
        let unit_len = self.units.len();

        for idx in 0..unit_len {
            let Some((
                uid,
                unit_type,
                team,
                is_stealth,
                pos,
                under_construction,
                is_embarked,
                is_deployed,
                mod_laser,
            )) = self.units.get_dense(idx).and_then(|u| {
                if u.under_construction || u.is_embarked() {
                    return None;
                }
                let prof = self.profile_for(u.unit_type);
                if prof.laser_defense.is_none()
                    && (prof.max_module_slots == 0 || !u.modular_has_laser)
                    && u.laser_active_ticks == 0
                    && u.laser_cooldown == 0
                {
                    return None;
                }
                Some((
                    u.id,
                    u.unit_type,
                    u.team,
                    u.is_stealth,
                    u.pos,
                    u.under_construction,
                    u.is_embarked(),
                    u.is_deployed,
                    u.modular_has_laser,
                ))
            })
            else {
                continue;
            };
            if under_construction || is_embarked {
                continue;
            }
            let max_module_slots = usize::from(self.profile_for(unit_type).max_module_slots).min(6);
            if max_module_slots > 0 {
                if pass == LaserDefensePass::Towers {
                    continue;
                }
                // S02/S06/G52/G53: Each completed Modular Spider Laser Defense slot runs its own
                // independent capacitor (`max 1.0`, `regen 0.0003`, `shot 0.05`, `range 160 px`)
                // centered at its live rotated attachment position + 1 px barrel, scanning BEFORE
                // recharge (locking only when energy drops strictly below zero).
                let spec = crate::specs::MODULAR_SPIDER_LASER_SPEC;
                let r_raw = u128::from(spec.range.to_raw().unsigned_abs());
                let r_sq = r_raw.saturating_mul(r_raw);
                for s_idx in 0..max_module_slots {
                    let (can_fire_slot, scan_origin) = match self.units.get_dense_mut(idx) {
                        Some(u)
                            if u.modular_slots[s_idx].kind
                                == rw_types::ModularSlotKind::LaserDefense
                                && u.modular_slot_work[s_idx].completed =>
                        {
                            let child = &mut u.modular_slot_children[s_idx];
                            child.laser_active_ticks = child.laser_active_ticks.saturating_sub(1);
                            child.laser_cooldown = child.laser_cooldown.saturating_sub(1);
                            let ok = child.laser_cooldown == 0
                                && !child.laser_recharging_to_full
                                && spec.can_fire(child.laser_energy_micros);
                            let base_origin = u.modular_slot_world_pos(s_idx);
                            let origin = defensive_mount_origin(
                                base_origin,
                                u.signed_heading_deg(),
                                f32::from_bits(spec.offset_x_px_bits),
                                f32::from_bits(spec.offset_y_px_bits),
                                f32::from_bits(spec.barrel_px_bits),
                            );
                            (ok, origin)
                        }
                        _ => continue,
                    };
                    if can_fire_slot && !self.projectiles.is_empty() {
                        let chosen = self
                            .projectiles
                            .dense_slice()
                            .iter()
                            .filter_map(|proj| {
                                if !proj.deflectable
                                    || !matches!(
                                        proj.kind,
                                        ProjectileKind::Ballistic | ProjectileKind::Homing
                                    )
                                    || proj.altitude < Fixed::from_ratio(-1, 20)
                                    || (proj.pos.x - scan_origin.x).saturating_abs() >= spec.range
                                    || (proj.pos.y - scan_origin.y).saturating_abs() >= spec.range
                                {
                                    return None;
                                }
                                let live_proj_team =
                                    self.units.get(proj.source).map_or(proj.team, |s| s.team);
                                let hostile_proj = Self::are_teams_hostile(team, live_proj_team);
                                if !hostile_proj
                                    && proj
                                        .target_unit
                                        .and_then(|target| self.units.get(target))
                                        .is_none_or(|unit| unit.team != team)
                                {
                                    return None;
                                }
                                let age = proj.age_ticks();
                                if age <= 7 && !(age > 2 && proj.speed > fast_speed_threshold) {
                                    return None;
                                }
                                let rem_hp = pending_hp_for(
                                    &pending_proj_hp,
                                    proj.id,
                                    proj.deflection_hp_centi,
                                );
                                (rem_hp > 0 && scan_origin.distance_sq_raw(proj.pos) < r_sq)
                                    .then_some((proj, rem_hp))
                            })
                            .min_by_key(|(proj, _)| proj.spawn_seq);
                        if let Some((proj, rem_hp)) = chosen {
                            let (pid, kind, impact_pos) = (proj.id, proj.kind, proj.pos);
                            if let Some(u) = self.units.get_dense_mut(idx) {
                                let child = &mut u.modular_slot_children[s_idx];
                                let after = child.laser_energy_micros - spec.energy_per_shot_micros;
                                if after < 0 {
                                    child.laser_energy_micros = 0;
                                    child.laser_recharging_to_full = true;
                                } else {
                                    child.laser_energy_micros = after;
                                }
                                child.laser_cooldown = spec.cooldown_ticks;
                                child.laser_active_ticks = 3;
                            }
                            pending_proj_hp.push((pid, rem_hp.saturating_sub(101)));
                            intercept_hits.push((
                                uid,
                                team,
                                is_stealth,
                                scan_origin,
                                pid,
                                kind,
                                impact_pos,
                            ));
                        }
                    }
                    if let Some(u) = self.units.get_dense_mut(idx) {
                        let child = &mut u.modular_slot_children[s_idx];
                        if child.laser_energy_micros < spec.max_energy_micros {
                            child.laser_energy_micros = child
                                .laser_energy_micros
                                .saturating_add(spec.recharge_per_tick_micros)
                                .min(spec.max_energy_micros);
                        }
                        if child.laser_energy_micros >= spec.max_energy_micros {
                            child.laser_recharging_to_full = false;
                        }
                    }
                }
                if let Some(u) = self.units.get_dense_mut(idx) {
                    u.sync_modular_slot_summary();
                    if !u.modular_has_laser {
                        u.laser_active_ticks = u.laser_active_ticks.saturating_sub(1);
                        u.laser_cooldown = u.laser_cooldown.saturating_sub(1);
                    }
                }
                continue;
            }
            let tower = self.profile_for(unit_type).role == crate::UnitRole::LaserDefense;
            if (pass == LaserDefensePass::Towers && !tower)
                || (pass == LaserDefensePass::Custom && tower)
            {
                continue;
            }
            let Some(spec) = self.effective_laser_defense_spec(unit_type, is_deployed, mod_laser)
            else {
                if let Some(u) = self.units.get_dense_mut(idx) {
                    u.laser_active_ticks = u.laser_active_ticks.saturating_sub(1);
                    u.laser_cooldown = u.laser_cooldown.saturating_sub(1);
                }
                continue;
            };
            let recharge_before_scan = tower;
            let uses_shared_energy = !tower
                && self
                    .units
                    .get_dense(idx)
                    .is_some_and(|u| u.max_energy > Fixed::ZERO);

            let (can_fire, heading_deg) = if let Some(u) = self.units.get_dense_mut(idx) {
                u.laser_active_ticks = u.laser_active_ticks.saturating_sub(1);
                u.laser_cooldown = u.laser_cooldown.saturating_sub(1);
                if recharge_before_scan {
                    if u.laser_energy_micros < spec.max_energy_micros {
                        u.laser_energy_micros = u
                            .laser_energy_micros
                            .saturating_add(spec.recharge_per_tick_micros)
                            .min(spec.max_energy_micros);
                    }
                    if u.laser_energy_micros >= spec.max_energy_micros {
                        u.laser_recharging_to_full = false;
                    }
                    u.laser_charges = spec.remaining_shots(u.laser_energy_micros);
                }
                let ok = if uses_shared_energy {
                    u.laser_cooldown == 0 && !u.energy_recharging && u.energy_balance() > 0.0_f32
                } else {
                    u.laser_cooldown == 0
                        && !u.laser_recharging_to_full
                        && spec.can_fire(u.laser_energy_micros)
                };
                (ok, u.signed_heading_deg())
            } else {
                (false, 0.0_f32)
            };

            if can_fire && !self.projectiles.is_empty() {
                let r_raw = u128::from(spec.range.to_raw().unsigned_abs());
                let r_sq = r_raw.saturating_mul(r_raw);
                let scan_origin = if tower {
                    pos - Vec2Fx::new(Fixed::ZERO, Fixed::from_ratio(13, 20))
                } else {
                    defensive_mount_origin(
                        pos,
                        heading_deg,
                        f32::from_bits(spec.offset_x_px_bits),
                        f32::from_bits(spec.offset_y_px_bits),
                        f32::from_bits(spec.barrel_px_bits),
                    )
                };
                // Packed removals can move the newest shot ahead of an older one.
                let chosen = self
                    .projectiles
                    .dense_slice()
                    .iter()
                    .filter_map(|proj| {
                        if !proj.deflectable
                            || !matches!(
                                proj.kind,
                                ProjectileKind::Ballistic | ProjectileKind::Homing
                            )
                            || proj.altitude < Fixed::from_ratio(-1, 20)
                            || (proj.pos.x - scan_origin.x).saturating_abs() >= spec.range
                            || (proj.pos.y - scan_origin.y).saturating_abs() >= spec.range
                        {
                            return None;
                        }
                        let live_proj_team =
                            self.units.get(proj.source).map_or(proj.team, |s| s.team);
                        let hostile_proj = Self::are_teams_hostile(team, live_proj_team);
                        if !hostile_proj
                            && proj
                                .target_unit
                                .and_then(|target| self.units.get(target))
                                .is_none_or(|unit| unit.team != team)
                        {
                            return None;
                        }
                        let age = proj.age_ticks();
                        if age <= 7 && !(age > 2 && proj.speed > fast_speed_threshold) {
                            return None;
                        }
                        let rem_hp =
                            pending_hp_for(&pending_proj_hp, proj.id, proj.deflection_hp_centi);
                        (rem_hp > 0 && scan_origin.distance_sq_raw(proj.pos) < r_sq)
                            .then_some((proj, rem_hp))
                    })
                    .min_by_key(|(proj, _)| proj.spawn_seq);

                if let Some((proj, rem_hp)) = chosen {
                    let (pid, kind, impact_pos) = (proj.id, proj.kind, proj.pos);
                    if let Some(u) = self.units.get_dense_mut(idx) {
                        if uses_shared_energy {
                            #[expect(
                                clippy::cast_precision_loss,
                                reason = "laser energy cost in micro-units converts cleanly to binary32"
                            )]
                            let cost_f32 = (spec.energy_per_shot_micros as f32) / 1_000_000.0_f32;
                            let after = u.energy_balance() - cost_f32;
                            let depleted = after < 0.0_f32;
                            u.set_energy_balance(after.max(0.0_f32));
                            if depleted {
                                u.energy_recharging = true;
                            }
                            #[expect(
                                clippy::cast_possible_truncation,
                                reason = "unit energy in micro-units fits cleanly in i64"
                            )]
                            let micros =
                                (f64::from(u.energy_balance()) * 1_000_000.0).round() as i64;
                            u.laser_energy_micros =
                                micros.clamp(0, spec.max_energy_micros.max(micros));
                            u.laser_recharging_to_full = u.energy_recharging;
                        } else {
                            // Exact zero can recharge and fire again on the next tick; strictly
                            // negative overdraft locks and clamps to zero.
                            let after = u.laser_energy_micros - spec.energy_per_shot_micros;
                            let depleted = after < 0;
                            u.laser_energy_micros = after.max(0);
                            if depleted {
                                u.laser_recharging_to_full = true;
                            }
                        }
                        u.laser_cooldown = spec.cooldown_ticks;
                        u.laser_active_ticks = 3;
                        u.laser_charges = spec.remaining_shots(u.laser_energy_micros);
                    }
                    pending_proj_hp.push((pid, rem_hp.saturating_sub(101)));
                    intercept_hits.push((
                        uid,
                        team,
                        is_stealth,
                        scan_origin,
                        pid,
                        kind,
                        impact_pos,
                    ));
                }
            }
            if !recharge_before_scan
                && !uses_shared_energy
                && let Some(u) = self.units.get_dense_mut(idx)
            {
                if u.laser_energy_micros < spec.max_energy_micros {
                    u.laser_energy_micros = u
                        .laser_energy_micros
                        .saturating_add(spec.recharge_per_tick_micros)
                        .min(spec.max_energy_micros);
                }
                if u.laser_energy_micros >= spec.max_energy_micros {
                    u.laser_recharging_to_full = false;
                }
                u.laser_charges = spec.remaining_shots(u.laser_energy_micros);
            }
        }

        for &(
            interceptor,
            interceptor_team,
            interceptor_stealth,
            interceptor_pos,
            pid,
            kind,
            pos,
        ) in &intercept_hits
        {
            let Some(p) = self.projectiles.get_mut(pid) else {
                continue;
            };
            p.deflection_hp_centi = p.deflection_hp_centi.saturating_sub(101);
            events.intercepts.push(InterceptEvent {
                interceptor,
                projectile: pid,
                projectile_kind: kind,
                pos,
            });
            self.emit_visual_effect(
                VisualEffectKind::BeamFlash {
                    from: interceptor_pos,
                    to: pos,
                    color: CYBERPUNK_HUD.accent_cyan,
                    width: Fixed::from_ratio(1, 4),
                },
                8,
                Some(interceptor_team),
                interceptor_stealth,
                events,
            );
            self.emit_visual_effect(
                VisualEffectKind::Explosion {
                    pos,
                    radius: Fixed::from_ratio(6, 5),
                    tier: ExplosionTier::LaserDeflect,
                },
                10,
                Some(interceptor_team),
                interceptor_stealth,
                events,
            );
            // CB-009: Deflected projectiles stay alive through `tick_projectiles` so their
            // final-step contact check executes before non-hitting deflected shots are removed.
        }
        self.scratch_laser_hits = intercept_hits;
        self.scratch_laser_pending_hp = pending_proj_hp;
    }

    #[expect(
        clippy::too_many_lines,
        reason = "evaluates global claim ordering across modular and standalone anti-nuke launchers"
    )]
    fn tick_anti_nuke_launchers(&mut self) {
        if !self.projectiles.dense_slice().iter().any(|p| {
            p.kind == ProjectileKind::Nuke && p.remaining_ticks > 0 && !p.is_expanding_warhead()
        }) {
            return;
        }
        let mut incoming: Vec<_> = self
            .projectiles
            .dense_slice()
            .iter()
            .filter(|p| {
                p.kind == ProjectileKind::Nuke && p.remaining_ticks > 0 && !p.is_expanding_warhead()
            })
            .collect();
        if incoming.is_empty() {
            return;
        }
        // Packed removal can reorder both lists. Each launcher claims the
        // newest eligible warhead before the next launcher gets a turn.
        incoming.sort_unstable_by_key(|p| std::cmp::Reverse(p.spawn_seq));
        let mut claimed: Vec<_> = self
            .projectiles
            .dense_slice()
            .iter()
            .filter(|p| p.kind == ProjectileKind::AntiNuke && p.remaining_ticks > 0)
            .filter_map(|p| p.target_nuke)
            .collect();
        let mut launchers: Vec<_> = self
            .units
            .dense_slice()
            .iter()
            .filter(|u| !u.under_construction && !u.is_embarked() && u.stored_anti_nukes > 0)
            .collect();
        launchers.sort_unstable_by_key(|u| u.creation_seq);
        let can_claim = |origin: Vec2Fx,
                         launcher_team: TeamId,
                         spec: crate::AntiNukeSpec,
                         p: &ProjectileState,
                         claimed: &[ProjectileId]| {
            // P2CM-011 / P4CM-007: Sourceless sandbox warheads (`source.index == u32::MAX`)
            // are interceptable by any Anti-Nuke in range; real silo launches check live source
            // team (falling back to `p.team` if the launching silo was destroyed mid-flight).
            if p.source.index != u32::MAX {
                let proj_team = self.units.get(p.source).map_or(p.team, |s| s.team);
                if !Self::are_teams_hostile(launcher_team, proj_team) {
                    return false;
                }
            }
            if claimed.contains(&p.id) {
                return false;
            }
            // G18: Evaluate height and both squared range gates in binary32 pixels.
            let (nx, ny, nz) = p.strategic_position_px();
            let ox = crate::pixel::pixels(origin.x);
            let oy = crate::pixel::pixels(origin.y);
            let min_h = crate::pixel::pixels(spec.min_height);
            let ir = crate::pixel::pixels(spec.intercept_radius);
            let tr = crate::pixel::pixels(spec.target_intercept_radius);
            let dx = nx - ox;
            let dy = ny - oy;
            let tx = crate::pixel::pixels(p.target_pos.x) - ox;
            let ty = crate::pixel::pixels(p.target_pos.y) - oy;
            nz > min_h
                && (dx * dx + dy * dy) < ir * ir
                && (tr < 0.0_f32 || (tx * tx + ty * ty) < tr * tr)
        };
        let mut assignments: Vec<(
            UnitId,
            Option<usize>,
            Vec2Fx,
            ProjectileId,
            Vec2Fx,
            crate::AntiNukeSpec,
        )> = Vec::new();
        for launcher in launchers {
            let max_slots =
                usize::from(self.profile_for(launcher.unit_type).max_module_slots).min(6);
            if max_slots > 0 {
                // S02/S08: Evaluate each enabled, charged Anti-Nuke child independently from its
                // rotated attachment world origin (`height > 50`, `flight d² < 1500²`, `ground d² < 1000²`).
                let spec = crate::specs::MODULAR_SPIDER_ANTI_NUKE_SPEC;
                for s_idx in 0..max_slots {
                    if launcher.modular_slots[s_idx].kind != rw_types::ModularSlotKind::AntiNuke
                        || !launcher.modular_slot_work[s_idx].completed
                    {
                        continue;
                    }
                    let child = &launcher.modular_slot_children[s_idx];
                    if child.anti_nuke_disabled || child.stored_interceptors == 0 {
                        continue;
                    }
                    let origin = launcher.modular_slot_world_pos(s_idx);
                    let Some(nuke) = incoming
                        .iter()
                        .find(|p| can_claim(origin, launcher.team, spec, p, &claimed))
                    else {
                        continue;
                    };
                    claimed.push(nuke.id);
                    assignments.push((launcher.id, Some(s_idx), origin, nuke.id, nuke.pos, spec));
                }
                continue;
            }
            let Some(spec) =
                self.effective_anti_nuke_spec(launcher.unit_type, launcher.modular_has_anti_nuke)
            else {
                continue;
            };
            let Some(nuke) = incoming
                .iter()
                .find(|p| can_claim(launcher.pos, launcher.team, spec, p, &claimed))
            else {
                continue;
            };
            claimed.push(nuke.id);
            assignments.push((launcher.id, None, launcher.pos, nuke.id, nuke.pos, spec));
        }
        for (launcher_id, slot_idx, origin, nuke_id, nuke_pos, spec) in assignments {
            self.fire_interceptor(launcher_id, slot_idx, origin, nuke_id, nuke_pos, spec);
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "consumes interceptor stock, resolves authored weapon ID, and constructs strategic flight state"
    )]
    fn fire_interceptor(
        &mut self,
        launcher_id: UnitId,
        slot_idx: Option<usize>,
        origin: Vec2Fx,
        nuke_id: ProjectileId,
        nuke_pos: Vec2Fx,
        spec: crate::AntiNukeSpec,
    ) {
        // P2CM-004: Resolve the launcher or module's own authored AntiNuke weapon first
        // instead of hardcoding `"anti_nuke_interceptor"`.
        let authored_weapon = self
            .units
            .get(launcher_id)
            .and_then(|u| self.unit_proto(u.unit_type))
            .and_then(|proto| {
                if slot_idx.is_some() {
                    proto
                        .traits
                        .module_weapon_ids
                        .get(&crate::unit::ModularSlotKind::AntiNuke)
                        .copied()
                        .filter(|&id| {
                            self.registry
                                .weapon(id)
                                .is_some_and(|w| w.kind == ProjectileKind::AntiNuke)
                        })
                } else {
                    proto.weapons.iter().copied().find(|&id| {
                        self.registry
                            .weapon(id)
                            .is_some_and(|w| w.kind == ProjectileKind::AntiNuke)
                    })
                }
            })
            .and_then(|id| self.registry.weapon(id))
            .or_else(|| {
                self.registry
                    .weapons
                    .iter()
                    .find(|w| w.kind == ProjectileKind::AntiNuke)
            });
        let Some(w) = authored_weapon else {
            return;
        };
        let (weapon_id, damage, splash_damage, splash_radius, weapon_authored) = (
            w.id,
            w.damage,
            w.traits.splash_damage,
            w.splash_radius,
            true,
        );
        let w_prof = self.weapon_profile_for(weapon_id);
        let Some(launcher) = self.units.get_mut(launcher_id) else {
            return;
        };
        if let Some(s_idx) = slot_idx {
            let child = &mut launcher.modular_slot_children[s_idx];
            if child.stored_interceptors == 0 {
                return;
            }
            child.stored_interceptors -= 1;
            launcher.sync_modular_slot_summary();
        } else {
            launcher.stored_anti_nukes -= 1;
        }
        let (team, unit_type) = (launcher.team, launcher.unit_type);
        let (launcher_owner, launcher_stealth, launcher_submerged) = (
            Some(launcher.owner),
            launcher.is_stealth,
            launcher.is_submerged,
        );
        let altitude = crate::pixel::tiles(launcher.live_height_px());
        let heading = launcher.signed_heading_deg();
        let origin = if let Some([lat, fwd, barrel]) = spec.mount_px {
            let bearing = heading
                + slot_idx.map_or(0.0, |i| {
                    degrees(crate::specs::modular_spider_attachment_idle_dir(i))
                });
            defensive_mount_origin(
                origin,
                bearing,
                f32::from(lat),
                f32::from(fwd),
                f32::from(barrel),
            )
        } else if slot_idx.is_none()
            && self.profile_for(unit_type).role == crate::UnitRole::AntiNuke
        {
            origin - Vec2Fx::new(Fixed::ZERO, Fixed::from_ratio(11, 20))
        } else {
            origin
        };
        let attachment = slot_idx.and_then(|s| u8::try_from(s).ok());
        let (src_seq, src_rng) = self.units.get(launcher_id).map_or((0, 0), |u| {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "32-bit wrapped creation sequence matches scatter stream"
            )]
            if let Some(slot) = attachment
                && let Some(child) = u.attachments.get(usize::from(slot))
            {
                (child.creation_seq as u32, child.rng_counter)
            } else {
                (u.creation_seq as u32, u.rng_counter)
            }
        });
        // CB-023: Modular Spider anti-nuke slots advance their own attachment RNG stream
        // rather than perturbing the parent hull's `rng_counter`.
        self.advance_weapon_stream(launcher_id, attachment, true);
        let spawn_seq = self.prepare_mount_projectile(launcher_id, attachment);
        let _ = self.projectiles.insert_with(|id| ProjectileState {
            id,
            strategic_flight: Some(crate::projectile::StrategicFlight {
                acceleration: spec.acceleration,
                max_speed: spec.interceptor_speed,
                move_height: spec.move_height,
                apex: spec.apex,
                ..Default::default()
            }),
            ground_flight: None,
            tracking_offset: Vec2Fx::ZERO,
            beam: None,
            spawn_seq,
            weapon_id,
            kind: ProjectileKind::AntiNuke,
            team,
            source: launcher_id,
            source_owner: launcher_owner,
            source_stealth: launcher_stealth,
            source_submerged: launcher_submerged,
            source_pos: origin,
            target_unit: None,
            target_slot: None,
            target_nuke: Some(nuke_id),
            pos: origin,
            prev_pos: origin,
            origin_pos: origin,
            vel: Vec2Fx::ZERO,
            target_pos: nuke_pos,
            speed: spec.launch_speed,
            damage,
            splash_radius,
            shield_pierce_pct: w_prof.shield_pierce_pct,
            building_damage_mult_pct: w_prof.building_damage_mult_pct,
            shield_damage_mult_pct: w_prof.shield_damage_mult_pct,
            deflectable: false,
            elapsed_ticks: 0,
            deflection_hp_centi: 0,
            shield_defection_mult_pct: w_prof.shield_defection_mult_pct,
            armour_ignore_amount: w_prof.armour_ignore_amount,
            area_damage_no_falloff: w_prof.area_damage_no_falloff,
            splash_damage,
            spawn_unit_on_impact: None,
            apex_reached: false,
            drift_phase: None,
            pod_stage: None,
            hits_submerged: w_prof.hits_submerged,
            splash_hits_all_domains: w_prof.splash_hits_all_domains,
            is_flame: false,
            homing_turn_rate: 8_192,
            remaining_ticks: 99_999,
            is_air_target_only: false,
            altitude,
            friendly_fire: w_prof.friendly_fire,
            source_creation_seq: src_seq,
            source_rng_counter: src_rng,
            expiry_depth: 0,
            weapon_authored,
        });
    }

    /// Interception removes both missiles after the first update of the expanding blast.
    #[expect(
        clippy::too_many_lines,
        reason = "evaluates expanding front radius, domain/depth filters, edge falloff, modifiers, and tree blast"
    )]
    fn apply_interceptor_contact(
        &mut self,
        anti_proj: &ProjectileState,
        pos: Vec2Fx,
        (x, y, intercept_z_px): (f32, f32, f32),
        events: &mut TickEvents,
    ) {
        let radius_px = crate::pixel::pixels(anti_proj.splash_radius);
        let contact_damage = anti_proj.splash_damage.unwrap_or_default();
        // P2CM-005: Guard zero radius / zero damage (prevents `0.0/0.0 -> NaN.min(1.0) == 1.0`).
        if radius_px <= 0.0_f32 || contact_damage <= 0 {
            return;
        }
        let expand_ticks = crate::AntiNukeSpec::EXPAND_TICKS;
        let front_px = if expand_ticks > 0 {
            let dur = f32::from(expand_ticks);
            radius_px * (1.0_f32 - (dur - 1.0_f32) / dur)
        } else {
            radius_px
        };
        if front_px <= 0.0_f32 {
            return;
        }
        let base_dmg = f32::from_bits(Single::from_int(contact_damage));
        let (live_team, live_owner) = self
            .units
            .get(anti_proj.source)
            .map_or((anti_proj.team, anti_proj.source_owner), |u| {
                (u.team, Some(u.owner))
            });
        let w_prof = self.weapon_profile_for(anti_proj.weapon_id);
        let from_edge = self
            .weapon_proto(anti_proj.weapon_id)
            .is_some_and(|w| w.traits.area_radius_from_edge);
        let min_radius_px = f32::from_bits(w_prof.area_min_radius_px_bits);
        let area_domain = if anti_proj.splash_hits_all_domains {
            rw_types::AreaDamageDomain::Both
        } else {
            w_prof.area_domain
        };
        let hits_underwater_always = w_prof.area_hit_underwater_always;
        let mut contact_hits = Vec::new();
        let search_r = crate::pixel::tiles(front_px + 20.0_f32).saturating_add(if from_edge {
            self.max_target_radius
        } else {
            Fixed::ZERO
        });
        self.for_each_combat_target(pos, search_r, |node, hit| {
            let Some(u) = self.units.get(node.unit_id) else {
                return;
            };
            if u.is_embarked() {
                return;
            }
            if !anti_proj.friendly_fire {
                if !Self::are_teams_hostile(live_team, node.team) {
                    return;
                }
            } else if node.team == live_team && live_owner.is_some_and(|owner| u.owner != owner) {
                return;
            }
            let victim_is_air = self.combat_domain(u) == MoveDomain::Air;
            if !area_domain_allows(area_domain, intercept_z_px, victim_is_air) {
                return;
            }
            if !area_depth_allows(
                unit_vertical_height_px(u),
                intercept_z_px,
                hits_underwater_always,
            ) {
                return;
            }
            let dx = crate::pixel::pixels(node.pos.x) - x;
            let dy = crate::pixel::pixels(node.pos.y) - y;
            let sq = dx * dx + dy * dy;
            let edge_px = if from_edge {
                crate::pixel::pixels(node.radius)
            } else {
                0.0_f32
            };
            let outer = front_px + edge_px;
            if sq > outer * outer {
                return;
            }
            let dist = (sq.sqrt() - edge_px).max(0.0_f32);
            if dist <= front_px && dist >= min_radius_px {
                let factor = if anti_proj.area_damage_no_falloff {
                    1.0_f32
                } else {
                    splash_factor(dist, radius_px)
                };
                contact_hits.push((hit, DamageAmount::Precise(base_dmg * factor)));
            }
        });
        contact_hits.sort_by_key(|&(h, _)| h);
        for (hit, amount) in contact_hits {
            self.apply_damage_full_with_team(
                hit,
                Some(anti_proj.source),
                Some(live_team),
                anti_proj.weapon_authored.then_some(anti_proj.weapon_id),
                amount,
                anti_proj.shield_pierce_pct,
                anti_proj.building_damage_mult_pct,
                anti_proj.shield_damage_mult_pct,
                anti_proj.shield_defection_mult_pct,
                anti_proj.armour_ignore_amount,
                events,
            );
        }
        if anti_proj.friendly_fire && area_domain_allows(area_domain, intercept_z_px, false) {
            self.apply_area_damage_to_trees(
                pos,
                Some((x, y)),
                front_px,
                radius_px,
                base_dmg,
                anti_proj.area_damage_no_falloff,
                from_edge,
                None,
            );
        }
    }

    /// Triggers a Bug Bee's timed ground detonation from the unified work queue (`T23`).
    pub(crate) fn detonate_bee_ground(&mut self, id: UnitId, events: &mut TickEvents) {
        self.detonate_bee(id, None, None, events);
    }

    /// The sting and the timed ground shot use the same mount. Each discharges
    /// one area hit, with no additional direct hit or explosion on death.
    #[expect(
        clippy::too_many_lines,
        reason = "resolves detonator target, blast geometry, self-consumption, and area damage in one atomic step"
    )]
    fn detonate_bee(
        &mut self,
        id: UnitId,
        target: Option<CombatTarget>,
        explicit_weapon: Option<WeaponId>,
        events: &mut TickEvents,
    ) {
        let Some(bee) = self.units.get(id) else {
            return;
        };
        let Some(weapon) = explicit_weapon
            .or_else(|| bee.turrets.first().map(|t| t.weapon_id))
            .and_then(|wid| self.weapon_proto(wid))
        else {
            return;
        };
        let (origin, team, bee_owner, weapon_id, bee_z_px) = (
            bee.pos,
            bee.team,
            bee.owner,
            weapon.id,
            unit_vertical_height_px(bee),
        );
        let (center, radius, impact_height_px) = if let Some(hit) = target {
            if let Some(victim) = self.units.get(hit.unit) {
                (
                    victim.target_position(hit.slot).unwrap_or(victim.pos),
                    weapon.splash_radius,
                    unit_vertical_height_px(victim),
                )
            } else {
                // BE006: A committing Bee still dies even if an earlier Bee already killed the victim.
                self.begin_weapon_fire(id);
                self.prepare_projectile(id);
                self.consume_unit(id, events);
                return;
            }
        } else {
            (
                origin,
                weapon
                    .traits
                    .secondary_splash_radius
                    .unwrap_or(weapon.splash_radius),
                bee_z_px.min(0.0_f32),
            )
        };
        let profile = self.weapon_profile_for(weapon_id);
        let area = AreaHit {
            damage: profile.splash_damage.unwrap_or(weapon.damage),
            radius,
            min_radius_px: f32::from_bits(profile.area_min_radius_px_bits),
            no_falloff: profile.area_damage_no_falloff,
            from_edge: weapon.traits.area_radius_from_edge,
        };
        let area_domain = profile.area_domain;
        let hits_underwater_always = profile.area_hit_underwater_always;
        let friendly_fire = profile.friendly_fire;
        events.shots.push(WeaponFiredEvent {
            shooter: id,
            actor_team: team,
            actor_stealth: bee.is_stealth,
            weapon: weapon_id,
            kind: ProjectileKind::InstantHit,
            origin,
            shooter_pos: origin,
            target_unit: target.map(|hit| hit.unit),
            target_pos: center,
            projectile: None,
        });
        self.begin_weapon_fire(id);
        self.prepare_projectile(id);
        self.emit_visual_effect(
            VisualEffectKind::Explosion {
                pos: center,
                radius,
                tier: ExplosionTier::Medium,
            },
            16,
            Some(team),
            false,
            events,
        );
        let hits = self.collect_bee_area_hits(
            id,
            team,
            bee_owner,
            center,
            impact_height_px,
            area,
            area_domain,
            hits_underwater_always,
            friendly_fire,
        );
        // Consume before applying hits so a chained death effect cannot kill
        // the Bee a second time. The shot retains its team for attribution.
        if target.is_none()
            && let Some(bee) = self.units.get_mut(id)
        {
            bee.add_hp_f32_bits((-1_000.0_f32).to_bits());
        }
        self.consume_unit(id, events);
        for (hit, damage) in hits {
            self.apply_damage_full_with_team(
                hit,
                Some(id),
                Some(team),
                Some(weapon_id),
                damage,
                profile.shield_pierce_pct,
                profile.building_damage_mult_pct,
                profile.shield_damage_mult_pct,
                profile.shield_defection_mult_pct,
                profile.armour_ignore_amount,
                events,
            );
        }
        if friendly_fire && area_domain_allows(area_domain, impact_height_px, false) {
            let radius_px = crate::pixel::pixels(area.radius);
            self.apply_area_damage_to_trees(
                center,
                None,
                radius_px,
                radius_px,
                f32::from_bits(Single::from_int(area.damage)),
                area.no_falloff,
                area.from_edge,
                None,
            );
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "evaluates detonator area splash across domain, depth, and friendly-fire flags"
    )]
    fn collect_bee_area_hits(
        &self,
        source_id: UnitId,
        team: TeamId,
        source_owner: rw_types::PlayerId,
        center: Vec2Fx,
        impact_height_px: f32,
        area: AreaHit,
        area_domain: rw_types::AreaDamageDomain,
        hits_underwater_always: bool,
        friendly_fire: bool,
    ) -> Vec<(CombatTarget, DamageAmount)> {
        let mut hits = Vec::new();
        self.for_each_combat_target(
            center,
            area.search_radius(self.max_target_radius),
            |node, hit| {
                if node.unit_id == source_id {
                    return;
                }
                if !friendly_fire && !Self::are_teams_hostile(team, node.team) {
                    return;
                }
                let Some(u) = self.units.get(node.unit_id) else {
                    return;
                };
                if u.is_embarked() {
                    return;
                }
                if friendly_fire && node.team == team && u.owner != source_owner {
                    return;
                }
                let victim_is_air = self.combat_domain(u) == MoveDomain::Air;
                if !area_domain_allows(area_domain, impact_height_px, victim_is_air) {
                    return;
                }
                if !area_depth_allows(
                    unit_vertical_height_px(u),
                    impact_height_px,
                    hits_underwater_always,
                ) {
                    return;
                }
                if let Some(amount) = area.radial_damage(node.pos - center, node.radius) {
                    hits.push((hit, amount));
                }
            },
        );
        hits.sort_unstable_by_key(|&(hit, _)| hit);
        hits
    }

    #[expect(
        clippy::too_many_lines,
        reason = "per-turret tracking, warmup, recoil, staggered salvos, and continuous beam firing loop"
    )]
    fn tick_turrets_and_fire(&mut self, events: &mut TickEvents, modules_team_mask: u64) {
        let mut ready = core::mem::take(&mut self.tick_scratch.ready_releases);
        ready.clear();
        let mut bee_shots = Vec::new();
        let mut pivot_aligned = SlotBuf::<bool, 32>::filled(false, 0);
        let mut pivot_target = SlotBuf::<Option<CombatTarget>, 32>::filled(None, 0);
        let mut ordered_slots_buf = SlotBuf::<usize, 16>::filled(0, 0);
        let mut prev_turret_targets = SlotBuf::<Option<CombatTarget>, 16>::filled(None, 0);
        let mut spun_parents: [(usize, f32); 8] = [(0, 0.0); 8];
        let mut live_turret_angles: [AngleFx; 16] = [AngleFx::ZERO; 16];
        let mut live_turret_degs: [f32; 16] = [0.0_f32; 16];
        // Precompute compact 128-byte 4x4 fog+detector+shooter visibility masks and
        // pre-intersected visible-enemy masks once per tick.
        let mut vis_4x4_masks: [[u64; 16]; 2] = [[0; 16]; 2];
        let mut vis_4x4_valid = [false; 2];
        let mut vis_enemy_masks: [Option<crate::spatial::VisibleEnemyMask>; 2] = [None, None];
        if self.passive_requires_sight() {
            for t in 0..2_usize {
                if t < self.team_credits.len() {
                    #[expect(clippy::cast_possible_truncation, reason = "t is 0 or 1")]
                    let tid = TeamId(t as u8);
                    vis_4x4_valid[t] =
                        self.fog
                            .build_visible_4x4_mask(tid, &self.units, &mut vis_4x4_masks[t]);
                    if vis_4x4_valid[t] {
                        vis_enemy_masks[t] = self
                            .spatial
                            .build_visible_enemy_mask(tid, &vis_4x4_masks[t]);
                    }
                }
            }
        }
        let unit_len = self.units.len();

        for idx in 0..unit_len {
            let Some((
                uid,
                unit_type,
                team,
                shooter_pos,
                shooter_domain,
                heading,
                altitude,
                under_construction,
                is_embarked,
                is_submerged,
                is_deployed,
                deploy_transition_ticks,
                afterburner_ticks,
                stance,
                priority,
                turret_count,
                explicit_target,
            )) = self.units.get_dense(idx).map(|u| {
                let explicit = match u.order {
                    UnitOrder::AttackAttachment { target, slot, .. } => Some(CombatTarget {
                        unit: target,
                        slot: Some(slot),
                    }),
                    UnitOrder::AttackTarget { target } => Some(CombatTarget::from(target)),
                    _ => None,
                };
                (
                    u.id,
                    u.unit_type,
                    u.team,
                    u.pos,
                    u.move_domain,
                    u.heading,
                    u.altitude,
                    u.under_construction,
                    u.is_embarked(),
                    self.submerged_form(u),
                    u.is_deployed,
                    u.deploy_transition_ticks,
                    u.afterburner_ticks,
                    u.stance,
                    u.target_priority,
                    u.turrets.len(),
                    explicit,
                )
            })
            else {
                continue;
            };

            if let UnitOrder::AttackAttachment {
                target,
                slot,
                generation,
            } = self.units.dense_slice()[idx].order
                && self
                    .attachment_target(team, target, slot, generation)
                    .is_none()
            {
                self.advance_unit_order_queue(uid);
                continue;
            }
            // SA024: Clear dead/embarked/non-hostile explicit AttackTarget orders on stationary
            // turrets so dead targets never pin their order queue indefinitely.
            if let Some(exp_id) = explicit_target
                && self.units.dense_slice()[idx].is_structure
                && !self
                    .units
                    .get(exp_id.unit)
                    .is_some_and(|t| !t.is_embarked() && Self::are_teams_hostile(team, t.team))
            {
                self.advance_unit_order_queue(uid);
            }
            let is_modular_spider = !under_construction
                && !is_embarked
                && self
                    .unit_profiles
                    .get(unit_type.0)
                    .unwrap_or(&self.default_unit_profile)
                    .max_module_slots
                    > 0;
            if is_modular_spider {
                let cease_fire = matches!(stance, Stance::HoldFire | Stance::ReturnFire);
                // CB-047: Afterburner blocks weapon discharge while still allowing turrets to
                // track enemies.
                if cease_fire || deploy_transition_ticks > 0 {
                    if cease_fire && let Some(u) = self.units.get_dense_mut(idx) {
                        u.primary_target = None;
                        u.primary_target_slot = None;
                        u.target_scan_ticks = u.target_scan_ticks.saturating_sub(1);
                        u.target_assign_ticks = u.target_assign_ticks.saturating_sub(1);
                        for child in &mut u.modular_slot_children {
                            child.target = None;
                            child.target_slot = None;
                            child.scan_ticks = child.scan_ticks.saturating_sub(1);
                            child.assign_ticks = child.assign_ticks.saturating_sub(1);
                        }
                    }
                } else {
                    let mod_elev = if !self.config.elevation_tactics
                        || self.elevation_span == 0
                        || shooter_domain == MoveDomain::Air
                    {
                        0
                    } else {
                        let st = self.map.clamp_tile(self.map.world_to_tile(shooter_pos));
                        self.map.elevation_at(st).unwrap_or(1)
                    };
                    let mod_idle = matches!(self.units.dense_slice()[idx].order, UnitOrder::Idle);
                    let enemy_has_modules = if team.0 < 63 {
                        (modules_team_mask & !(1_u64 << team.0)) != 0
                    } else {
                        modules_team_mask != 0
                    };
                    self.tick_modular_spider_targeting_and_idle(
                        idx,
                        unit_type,
                        team,
                        mod_elev,
                        shooter_pos,
                        heading,
                        priority,
                        mod_idle,
                        explicit_target,
                        enemy_has_modules,
                    );
                }
            }
            if under_construction || is_embarked || turret_count == 0 {
                if is_embarked {
                    for mount in &mut self.units.dense_slice_mut()[idx].turrets {
                        mount.pending_releases.clear();
                    }
                }
                continue;
            }
            let profile = self
                .unit_profiles
                .get(unit_type.0)
                .unwrap_or(&self.default_unit_profile);
            let has_sub_swap = self.unit_hot_cache.get(unit_type.0).map_or_else(
                || {
                    profile
                        .turrets
                        .iter()
                        .any(|ts| ts.submerged_weapon_id.is_some())
                },
                |hot| hot.has_submerged_weapon_swap,
            );
            if has_sub_swap && let Some(u) = self.units.get_dense_mut(idx) {
                let profile = self
                    .unit_profiles
                    .get(unit_type.0)
                    .unwrap_or(&self.default_unit_profile);
                sync_submerged_turret_weapons(profile, &mut u.turrets, is_submerged);
            }
            let profile = self
                .unit_profiles
                .get(unit_type.0)
                .unwrap_or(&self.default_unit_profile);
            // Advance all clocks before firing, so resetting a later mount retains its full delay.
            // Both cease-fire stances clear even an explicit attack, including on disabled mounts.
            let cease_fire = matches!(stance, Stance::HoldFire | Stance::ReturnFire);
            let mut any_warmup_active = false;
            let mut all_turrets_quiet = true;
            let has_modules = if team.0 < 63 {
                (modules_team_mask & !(1_u64 << team.0)) != 0
            } else {
                modules_team_mask != 0
            };
            let sweep_seed = self.seed;
            let sweep_tick = self.tick.0;
            let mut spun_len = 0_usize;
            let unit_has_multi_turrets = turret_count > 1;
            let mut parent_has_target_mask = 0_u16;
            let mut turret_kin_loaded = false;
            let mut turret_kin = None;
            if let Some(u) = self.units.get_dense_mut(idx) {
                if unit_has_multi_turrets
                    && u.turrets.iter().any(|mt| {
                        mt.idle_recenter_ticks == 0
                            && mt.attachment.is_none()
                            && mt.target.is_none()
                    })
                {
                    for (i, mt) in u.turrets.iter().enumerate().take(16) {
                        live_turret_angles[i] = mt.world_angle;
                        live_turret_degs[i] = mt.resolve_live_deg(heading);
                        if !cease_fire && mt.target.is_some() {
                            parent_has_target_mask |= 1_u16 << i;
                        }
                    }
                }
                for (slot, t) in u.turrets.iter_mut().enumerate() {
                    if t.warmup_progress != 0 || t.warmup_f32_bits != 0 || t.ramp_warmup_ticks != 0
                    {
                        any_warmup_active = true;
                        all_turrets_quiet = false;
                    }
                    // Reload starts at the first discharge, after preparation.
                    if (t.reload_remaining != 0 || t.reload_remaining_f32_bits != 0)
                        && !t.preparing()
                    {
                        let rem = turret_reload_f32(t);
                        if rem > 0.0_f32 {
                            set_turret_reload_f32(t, countdown_f32(rem, 1.0_f32));
                        }
                    }
                    if !t.pending_releases.is_empty() {
                        if cease_fire {
                            t.pending_releases.clear();
                        } else {
                            // Only releases present at update start count down. Newly
                            // scheduled zero-delay shots enter the ready list directly.
                            t.pending_releases.retain_mut(|release| {
                                release.remaining_ticks -= 1;
                                if release.remaining_ticks == 0 {
                                    ready.push((
                                        uid,
                                        slot,
                                        *release,
                                        release.energy_already_debited,
                                    ));
                                    false
                                } else {
                                    true
                                }
                            });
                        }
                    }
                    if t.recoil_pct != 0 {
                        t.recoil_pct = t.recoil_pct.saturating_sub(12);
                    }
                    if t.target.is_some()
                        || t.attachment.is_some()
                        || t.recoil_offset != Fixed::ZERO
                    {
                        all_turrets_quiet = false;
                    }
                    if t.idle_recenter_ticks != 0 {
                        t.idle_recenter_ticks = t.idle_recenter_ticks.saturating_sub(1);
                    } else if t.attachment.is_none() && t.target.is_none() {
                        // Lazily fetch turret kinematics only when a mount actually enters idle
                        // sweep/spin/recenter (`1/20` ticks for quiet units).
                        if !turret_kin_loaded {
                            turret_kin = self.turret_kinematics.get(unit_type.0);
                            turret_kin_loaded = true;
                        }
                        // P2CM-002: Idle sweep, spin, and turret recenter rules:
                        // run idle sweep/spin/recenter even under cease-fire, evaluate idle sweep
                        // BEFORE idle spin, support child/secondary turret recentering via live
                        // parent angle, route sweeps/recenter through `step_turret_yaw_deg`, and
                        // test `< 0.5 deg` pre-step without snapping.
                        let socket_idx = t.socket(slot);
                        let idle = turret_kin.and_then(|k| k.mounts.get(socket_idx));
                        let spin_deg = idle.map_or(0.0_f32, |m| m.idle_spin_deg);
                        let spec_fallback;
                        let spec = if let Some(s) = profile.turret_spec_ref(socket_idx) {
                            Some(s)
                        } else {
                            spec_fallback = profile.turret_spec_for(socket_idx, t.weapon_id);
                            spec_fallback.as_ref()
                        };
                        let parent_slot = spec.and_then(|s| s.parent_turret);
                        let parent_aiming = parent_slot.is_some_and(|p| {
                            p < 16 && (parent_has_target_mask & (1_u16 << p)) != 0
                        });
                        let parent_angle = parent_slot
                            .filter(|&p| unit_has_multi_turrets && p < 16)
                            .map_or(heading, |p| live_turret_angles[p]);
                        let parent_deg = parent_slot
                            .filter(|&p| unit_has_multi_turrets && p < 16)
                            .map_or(degrees(heading), |p| live_turret_degs[p]);
                        let mut handled_by_sweep = false;
                        if !parent_aiming
                            && let Some(spec) = spec
                            && !spec.slave
                            && spec.turn_rate_per_tick > 0
                        {
                            let base_off = if is_deployed
                                && let Some(dep_deg) = spec.deployed_idle_angle_deg
                            {
                                AngleFx::from_degrees_int(i32::from(dep_deg))
                            } else {
                                spec.base_angle_offset
                            };
                            let turn_deg =
                                idle.and_then(|m| m.turn_speed_deg).unwrap_or_else(|| {
                                    f32::from(spec.turn_rate_per_tick) * DEGREES_PER_BIN
                                });
                            let accel_deg = spec.turn_accel_deg_bits.map(f32::from_bits);
                            let decel_deg = spec.turn_decel_deg_bits.map(f32::from_bits);
                            let reset = idle
                                .and_then(|m| m.deployed_reset.filter(|_| is_deployed))
                                .unwrap_or(spec.should_reset_turret);
                            let rest_deg = signed_angle(parent_deg + degrees(base_off));
                            if let Some(sw) = spec.idle_sweep
                                && !idle.is_some_and(|m| {
                                    (m.stationary_only && u.vel != Vec2Fx::ZERO)
                                        || (m.disable_sweep_on_boost && afterburner_ticks > 0)
                                })
                            {
                                handled_by_sweep = true;
                                let angle_deg = f32::from_bits(sw.angle_deg_bits);
                                let delay_ticks = f32::from_bits(sw.delay_ticks_bits);
                                let speed_scale = f32::from_bits(sw.speed_scale_bits);
                                let cur_deg = t.resolve_live_deg(parent_angle);
                                let anchor_last_aimed = spin_deg == 0.0_f32 && !reset;
                                let anchor_deg = if spin_deg == 0.0_f32 && reset {
                                    rest_deg
                                } else {
                                    cur_deg
                                };
                                let mut timer = f32::from_bits(t.idle_sweep_timer_bits);
                                let mut sw_off = f32::from_bits(t.idle_sweep_offset_bits);
                                timer += 1.0_f32;
                                let step_speed = turn_deg * speed_scale;
                                let step_accel = accel_deg.map(|a| a * speed_scale);
                                let step_decel = decel_deg.map(|d| d * speed_scale);
                                if anchor_last_aimed {
                                    // When `should_reset_turret == false`, pack `(phase, anchor_deg)`
                                    // into `idle_sweep_offset_bits` (4-bit phase in bits 28..31,
                                    // 28-bit quantized world anchor angle in bits 0..27) so inertia
                                    // overshoot never drifts the anchor or flips sweep polarity.
                                    const PHASE_SWEEP_POS: u32 = 1;
                                    const PHASE_DONE_POS: u32 = 2;
                                    const PHASE_SWEEP_NEG: u32 = 3;
                                    const PHASE_DONE_NEG: u32 = 4;
                                    const PHASE_HOLD_ANCHOR: u32 = 5;
                                    #[expect(
                                        clippy::cast_precision_loss,
                                        reason = "28-bit angle quantization scale fits in f32 mantissa"
                                    )]
                                    const ANCHOR_SCALE: f32 = (1_u32 << 28) as f32 / 360.0_f32;
                                    #[expect(
                                        clippy::cast_precision_loss,
                                        reason = "28-bit angle dequantization scale fits in f32"
                                    )]
                                    const ANCHOR_INV_SCALE: f32 = 360.0_f32 / (1_u32 << 28) as f32;
                                    #[expect(
                                        clippy::cast_possible_truncation,
                                        clippy::cast_sign_loss,
                                        reason = "normalized angle in [0, 360] fits in 28-bit unsigned bucket"
                                    )]
                                    let pack_anchor = |phase: u32, deg: f32| -> u32 {
                                        let norm =
                                            (signed_angle(deg) + 180.0_f32).clamp(0.0, 360.0);
                                        let q =
                                            ((norm * ANCHOR_SCALE).round() as u32) & 0x0FFF_FFFF;
                                        (phase << 28) | q
                                    };
                                    let raw_bits = t.idle_sweep_offset_bits;
                                    let (mut phase, saved_anchor) = if raw_bits == 0 {
                                        (PHASE_HOLD_ANCHOR, cur_deg)
                                    } else {
                                        let p = raw_bits >> 28;
                                        let q = raw_bits & 0x0FFF_FFFF;
                                        #[expect(
                                            clippy::cast_precision_loss,
                                            reason = "28-bit quantized angle projects cleanly to f32 degrees"
                                        )]
                                        let deg =
                                            signed_angle((q as f32) * ANCHOR_INV_SCALE - 180.0_f32);
                                        if matches!(
                                            p,
                                            PHASE_SWEEP_POS
                                                | PHASE_DONE_POS
                                                | PHASE_SWEEP_NEG
                                                | PHASE_DONE_NEG
                                                | PHASE_HOLD_ANCHOR
                                        ) {
                                            (p, deg)
                                        } else {
                                            (PHASE_HOLD_ANCHOR, cur_deg)
                                        }
                                    };
                                    if phase == PHASE_SWEEP_POS {
                                        let goal = signed_angle(saved_anchor + angle_deg);
                                        let (delta, rem) = step_turret_yaw_deg(
                                            t,
                                            parent_angle,
                                            goal,
                                            step_speed,
                                            step_accel,
                                            step_decel,
                                        );
                                        if rem == 0.0_f32 {
                                            phase = PHASE_DONE_POS;
                                        }
                                        if delta != 0.0_f32 && spun_len < spun_parents.len() {
                                            spun_parents[spun_len] = (slot, delta);
                                            spun_len += 1;
                                        }
                                    } else if phase == PHASE_SWEEP_NEG {
                                        let goal = signed_angle(saved_anchor - angle_deg);
                                        let (delta, rem) = step_turret_yaw_deg(
                                            t,
                                            parent_angle,
                                            goal,
                                            step_speed,
                                            step_accel,
                                            step_decel,
                                        );
                                        if rem == 0.0_f32 {
                                            phase = PHASE_DONE_NEG;
                                        }
                                        if delta != 0.0_f32 && spun_len < spun_parents.len() {
                                            spun_parents[spun_len] = (slot, delta);
                                            spun_len += 1;
                                        }
                                    }
                                    if timer > delay_ticks {
                                        #[expect(
                                            clippy::cast_possible_truncation,
                                            reason = "the weapon stream wraps each tick and match seed at 32 bits"
                                        )]
                                        let sweep_draw = WeaponDraw {
                                            seed: sweep_seed as i32,
                                            frame: (sweep_tick as i32).wrapping_add(1),
                                            id: u.creation_seq.cast_signed(),
                                            pos: u.pos,
                                            counter: u.rng_counter,
                                            aim_spread: None,
                                        };
                                        let jitter = sweep_draw.draw(0, sw.random_delay_max, 0);
                                        timer =
                                            -f32::from(i16::try_from(jitter).unwrap_or_default());
                                        phase = if phase == PHASE_SWEEP_POS
                                            || phase == PHASE_DONE_POS
                                        {
                                            PHASE_SWEEP_NEG
                                        } else {
                                            PHASE_SWEEP_POS
                                        };
                                    }
                                    t.idle_sweep_timer_bits = timer.to_bits();
                                    t.idle_sweep_offset_bits = pack_anchor(phase, saved_anchor);
                                } else {
                                    if sw_off > 0.0_f32 {
                                        if sw_off < f32::INFINITY {
                                            let goal = signed_angle(anchor_deg + sw_off);
                                            let (delta, rem) = step_turret_yaw_deg(
                                                t,
                                                parent_angle,
                                                goal,
                                                step_speed,
                                                step_accel,
                                                step_decel,
                                            );
                                            if rem == 0.0_f32 {
                                                sw_off = f32::INFINITY;
                                            }
                                            if delta != 0.0_f32 && spun_len < spun_parents.len() {
                                                spun_parents[spun_len] = (slot, delta);
                                                spun_len += 1;
                                            }
                                        }
                                    } else if sw_off > f32::NEG_INFINITY {
                                        let goal = signed_angle(anchor_deg + sw_off);
                                        let (delta, rem) = step_turret_yaw_deg(
                                            t,
                                            parent_angle,
                                            goal,
                                            step_speed,
                                            step_accel,
                                            step_decel,
                                        );
                                        if rem == 0.0_f32 {
                                            sw_off = f32::NEG_INFINITY;
                                        }
                                        if delta != 0.0_f32 && spun_len < spun_parents.len() {
                                            spun_parents[spun_len] = (slot, delta);
                                            spun_len += 1;
                                        }
                                    }
                                    if timer > delay_ticks {
                                        #[expect(
                                            clippy::cast_possible_truncation,
                                            reason = "the weapon stream wraps each tick and match seed at 32 bits"
                                        )]
                                        let sweep_draw = WeaponDraw {
                                            seed: sweep_seed as i32,
                                            frame: (sweep_tick as i32).wrapping_add(1),
                                            id: u.creation_seq.cast_signed(),
                                            pos: u.pos,
                                            counter: u.rng_counter,
                                            aim_spread: None,
                                        };
                                        let jitter = sweep_draw.draw(0, sw.random_delay_max, 0);
                                        timer =
                                            -f32::from(i16::try_from(jitter).unwrap_or_default());
                                        sw_off = if sw_off > 0.0_f32 {
                                            -angle_deg
                                        } else {
                                            angle_deg
                                        };
                                    }
                                    t.idle_sweep_timer_bits = timer.to_bits();
                                    t.idle_sweep_offset_bits = sw_off.to_bits();
                                }
                            } else if spin_deg == 0.0_f32 && reset {
                                let cur_deg = t.resolve_live_deg(parent_angle);
                                let err = signed_angle(rest_deg - cur_deg);
                                if err.abs() < 0.5_f32 {
                                    t.idle_recenter_ticks = 20;
                                    t.yaw_vel_f32_bits = 0;
                                } else {
                                    let (delta, _) = step_turret_yaw_deg(
                                        t,
                                        parent_angle,
                                        rest_deg,
                                        turn_deg,
                                        accel_deg,
                                        decel_deg,
                                    );
                                    if delta != 0.0_f32 && spun_len < spun_parents.len() {
                                        spun_parents[spun_len] = (slot, delta);
                                        spun_len += 1;
                                    }
                                }
                            }
                        }
                        if !handled_by_sweep && spin_deg != 0.0_f32 {
                            let cur_deg = if t.has_precise_angle {
                                f32::from_bits(t.world_angle_f32_bits)
                            } else {
                                degrees(t.world_angle)
                            };
                            let next_deg = signed_angle(cur_deg + spin_deg);
                            t.has_precise_angle = true;
                            t.world_angle_f32_bits = next_deg.to_bits();
                            t.world_angle = angle_bin(next_deg);
                            t.local_angle = AngleFx::from_raw(
                                t.world_angle.to_raw().wrapping_sub(parent_angle.to_raw()),
                            );
                            if spun_len < spun_parents.len() {
                                spun_parents[spun_len] = (slot, spin_deg);
                                spun_len += 1;
                            }
                        }
                        if unit_has_multi_turrets && slot < 16 {
                            live_turret_angles[slot] = t.world_angle;
                            live_turret_degs[slot] = t.resolve_live_deg(parent_angle);
                        }
                    }
                    // Cease-fire cancels pending linked releases immediately; explicit Stop
                    // handles its own cancellation in world command processing.
                    if cease_fire
                        && t.warmup_progress > 0
                        && t.reload_remaining == 0
                        && profile
                            .turrets
                            .get(slot)
                            .is_some_and(|mount| mount.link_delay_master.is_some())
                    {
                        set_turret_reload_f32(t, 9_000.0_f32);
                    }
                    if cease_fire {
                        let cf_fallback;
                        let spec = if let Some(s) = profile.turret_spec_ref(t.socket(slot)) {
                            Some(s)
                        } else {
                            cf_fallback = profile.turret_spec_for(t.socket(slot), t.weapon_id);
                            cf_fallback.as_ref()
                        };
                        if let Some(mount) = spec {
                            t.recoil_offset = t
                                .recoil_offset
                                .saturating_sub(mount.recoil_recovery_per_tick)
                                .max(Fixed::ZERO);
                        }
                        if let Some(mount) = spec
                            && let Some(rate_bits) = mount.warmup_calldown_rate_bits
                        {
                            t.target = None;
                            t.target_slot = None;
                            t.aim_lock = None;
                            t.assignment_ticks = 0;
                            let next =
                                countdown_f32(turret_warmup_f32(t), f32::from_bits(rate_bits));
                            set_turret_warmup_f32(t, next);
                            t.ramp_warmup_ticks = t.warmup_progress;
                        } else {
                            clear_turret_target(
                                t,
                                spec.map_or(400, |mount| mount.warmup_calldown_pct),
                            );
                        }
                    }
                }
                if spun_len > 0 {
                    let hull_heading = u.heading;
                    for &(p_idx, delta_deg) in &spun_parents[..spun_len] {
                        let p_parent_angle = profile
                            .turrets
                            .get(u.turrets[p_idx].socket(p_idx))
                            .and_then(|s| s.parent_turret)
                            .and_then(|gp| u.turrets.get(gp))
                            .map_or(hull_heading, |gp| gp.world_angle);
                        let p_world = u.turrets[p_idx].world_angle;
                        let p_bits = u.turrets[p_idx].world_angle_f32_bits;
                        u.turrets[p_idx].local_angle = AngleFx::from_raw(
                            p_world.to_raw().wrapping_sub(p_parent_angle.to_raw()),
                        );
                        for child_idx in 0..u.turrets.len() {
                            if child_idx == p_idx {
                                continue;
                            }
                            let c_socket = u.turrets[child_idx].socket(child_idx);
                            let c_fallback;
                            let Some(c_spec) = (if let Some(s) = profile.turret_spec_ref(c_socket) {
                                Some(s)
                            } else {
                                c_fallback = profile
                                    .turret_spec_for(c_socket, u.turrets[child_idx].weapon_id);
                                c_fallback.as_ref()
                            }) else {
                                continue;
                            };
                            if c_spec.parent_turret == Some(p_idx) && c_spec.slave {
                                let child = &mut u.turrets[child_idx];
                                child.world_angle = p_world;
                                child.world_angle_f32_bits = p_bits;
                                child.has_precise_angle = true;
                                child.local_angle = AngleFx::ZERO;
                            }
                        }
                        apply_parent_yaw_carry(&mut u.turrets, profile, p_idx, delta_deg);
                    }
                }
            }
            // CB-047: Afterburner blocks weapon discharge while still allowing turrets to
            // track enemies.
            if cease_fire || deploy_transition_ticks > 0 {
                if cease_fire && let Some(u) = self.units.get_dense_mut(idx) {
                    u.primary_target = None;
                    u.primary_target_slot = None;
                    u.target_scan_ticks = u.target_scan_ticks.saturating_sub(1);
                    u.target_assign_ticks = u.target_assign_ticks.saturating_sub(1);
                }
                continue;
            }
            // Fast path for units between primary scan intervals with no active target
            // (`P2CM-010`: exclude `is_fixed_firing` so hull-locked mounts keep live heading sync;
            // `P2CM-025`: check per-unit `modular_slots_used == 0` rather than global `has_modules`).
            if explicit_target.is_none() && !profile.is_fixed_firing && all_turrets_quiet {
                let u = &mut self.units.dense_slice_mut()[idx];
                if u.modular_slots_used == 0
                    && u.primary_target.is_none()
                    && u.target_scan_ticks > 1
                {
                    u.target_scan_ticks = u.target_scan_ticks.saturating_sub(1);
                    u.target_assign_ticks = u.target_assign_ticks.saturating_sub(1);
                    continue;
                }
            }

            let shooter_elev = if !self.config.elevation_tactics
                || self.elevation_span == 0
                || shooter_domain == MoveDomain::Air
            {
                0
            } else {
                let st = self.map.clamp_tile(self.map.world_to_tile(shooter_pos));
                self.map.elevation_at(st).unwrap_or(1)
            };

            let deployed_range_bonus = if is_deployed {
                profile.deployed_range_bonus
            } else {
                Fixed::ZERO
            };
            let deployed_reload_mult_pct = if is_deployed {
                profile.deployed_reload_mult_pct
            } else {
                100
            };
            let submerged_range_override = self.live_range_override(&self.units.dense_slice()[idx]);
            let can_attack_land = profile.can_attack_land_while_flying
                || is_deployed
                || if self.units.dense_slice()[idx].vertical_flight.is_some() {
                    altitude <= Fixed::from_ratio(1, 4)
                } else {
                    altitude <= Fixed::ONE
                };

            let is_melee = profile.is_melee;
            let unit_can_attack_not_touching_water = profile.can_attack_not_touching_water;
            let global_max_range_px = profile.max_attack_range_px_bits.map(f32::from_bits);
            let shooter_radius = self.units.dense_slice()[idx].radius;

            let idle_scan = matches!(self.units.dense_slice()[idx].order, UnitOrder::Idle);

            // G20: Unit-level primary target R and independent search (S) / assign (T) countdowns.
            // Modular Spider parent/child scan, share, and assign already ran above (`I10`/`A06`).
            let mut primary_target_r =
                self.units.dense_slice()[idx]
                    .primary_target
                    .map(|unit| CombatTarget {
                        unit,
                        slot: self.units.dense_slice()[idx].primary_target_slot,
                    });
            let mut assign_due = false;
            let mut primary_already_validated = false;
            let mut global_r_px_resolved = 0.0_f32;
            if !is_modular_spider {
                let need_global = {
                    let u = &self.units.dense_slice()[idx];
                    let next_s = u.target_scan_ticks.saturating_sub(1);
                    explicit_target.is_some() || primary_target_r.is_some() || next_s == 0
                };
                let global_r_px = if need_global {
                    self.unit_global_attack_range_px(
                        idx,
                        is_submerged,
                        is_deployed,
                        deployed_range_bonus,
                        submerged_range_override,
                        global_max_range_px,
                    )
                } else {
                    0.0_f32
                };
                global_r_px_resolved = global_r_px;
                if let Some(exp_id) = explicit_target {
                    let exp = exp_id;
                    if self.is_valid_primary_target(
                        idx,
                        team,
                        is_submerged,
                        can_attack_land,
                        is_melee,
                        unit_can_attack_not_touching_water,
                        shooter_elev,
                        shooter_pos,
                        shooter_radius,
                        global_r_px,
                        exp,
                    ) {
                        let changed = primary_target_r != Some(exp);
                        primary_target_r = Some(exp);
                        primary_already_validated = true;
                        let u = &mut self.units.dense_slice_mut()[idx];
                        u.primary_target = Some(exp.unit);
                        u.primary_target_slot = exp.slot;
                        u.target_scan_ticks = 10;
                        if changed {
                            let refresh =
                                self.compute_all_turret_aim_offsets(idx, profile, Some(exp));
                            let u_mut = &mut self.units.dense_slice_mut()[idx];
                            for (slot, t) in u_mut.turrets.iter_mut().enumerate() {
                                t.aim_offset = if slot < refresh.offsets.len() {
                                    refresh.offsets[slot]
                                } else {
                                    refresh.extra_offsets[slot - refresh.offsets.len()]
                                };
                                t.aim_lock = if refresh.has_locks {
                                    refresh.locks[slot]
                                } else {
                                    None
                                };
                            }
                        }
                    } else if self.units.dense_slice()[idx].base_move_speed == Fixed::ZERO
                        && self.units.get(exp_id.unit).is_some_and(|t| {
                            Self::are_teams_hostile(team, t.team) && !t.is_embarked()
                        })
                        && !self.unit_can_engage_target(uid, exp_id.unit)
                    {
                        // Stationary turrets skip `movement.rs` order processing, so drop an
                        // explicit `AttackTarget` order when the target cannot be engaged
                        // (e.g. AA-only turret ordered onto a ground or pre-liftoff unit < 4 px),
                        // letting autonomous scan cadence re-acquire once the target becomes valid.
                        let u = &mut self.units.dense_slice_mut()[idx];
                        u.order = if u.order_queue.is_empty() {
                            UnitOrder::Idle
                        } else {
                            u.order_queue.remove(0)
                        };
                    }
                }
                if !primary_already_validated && let Some(cur_r) = primary_target_r {
                    if self.is_valid_primary_target(
                        idx,
                        team,
                        is_submerged,
                        can_attack_land,
                        is_melee,
                        unit_can_attack_not_touching_water,
                        shooter_elev,
                        shooter_pos,
                        shooter_radius,
                        global_r_px,
                        cur_r,
                    ) {
                        primary_already_validated = true;
                    } else {
                        primary_target_r = None;
                        let u = &mut self.units.dense_slice_mut()[idx];
                        u.primary_target = None;
                        u.primary_target_slot = None;
                    }
                }
                let (s_zero, t_zero) = {
                    let u = &mut self.units.dense_slice_mut()[idx];
                    u.target_scan_ticks = u.target_scan_ticks.saturating_sub(1);
                    u.target_assign_ticks = u.target_assign_ticks.saturating_sub(1);
                    (u.target_scan_ticks == 0, u.target_assign_ticks == 0)
                };
                if primary_target_r.is_none() && s_zero {
                    let interval = target_scan_interval(shooter_pos);
                    self.units.dense_slice_mut()[idx].target_scan_ticks = interval;
                    // TG011: Idle fixed-wing bombers do not passively acquire targets unless Aggressive.
                    let bomber_idle_suppressed = profile.is_bomber_overflight
                        && matches!(self.units.dense_slice()[idx].order, UnitOrder::Idle)
                        && stance != Stance::Aggressive;
                    let vis_mask = (usize::from(team.0) < 2 && vis_4x4_valid[usize::from(team.0)])
                        .then(|| &vis_4x4_masks[usize::from(team.0)]);
                    let vis_enemy_mask = (usize::from(team.0) < 2)
                        .then(|| vis_enemy_masks[usize::from(team.0)].as_ref())
                        .flatten();
                    if !bomber_idle_suppressed
                        && let Some(found) = self.scan_primary_target(
                            idx,
                            team,
                            is_submerged,
                            can_attack_land,
                            is_melee,
                            unit_can_attack_not_touching_water,
                            shooter_elev,
                            shooter_pos,
                            shooter_radius,
                            global_r_px,
                            priority,
                            idle_scan,
                            has_modules,
                            vis_mask,
                            vis_enemy_mask,
                        )
                    {
                        primary_target_r = Some(found);
                        primary_already_validated = true;
                        let u = &mut self.units.dense_slice_mut()[idx];
                        u.primary_target = Some(found.unit);
                        u.primary_target_slot = found.slot;
                        u.target_assign_ticks = 0;
                        let refresh = self.compute_all_turret_aim_offsets(idx, profile, None);
                        let u_mut = &mut self.units.dense_slice_mut()[idx];
                        for (slot, t) in u_mut.turrets.iter_mut().enumerate() {
                            t.aim_offset = if slot < refresh.offsets.len() {
                                refresh.offsets[slot]
                            } else {
                                refresh.extra_offsets[slot - refresh.offsets.len()]
                            };
                            t.aim_lock = if refresh.has_locks {
                                refresh.locks[slot]
                            } else {
                                None
                            };
                        }
                    }
                }
                let t_now_zero = self.units.dense_slice()[idx].target_assign_ticks == 0;
                if primary_target_r.is_some() && (t_zero || t_now_zero) {
                    self.units.dense_slice_mut()[idx].target_assign_ticks =
                        target_scan_interval(shooter_pos);
                    assign_due = true;
                }
            }

            let mut any_eligible_zero_reload = false;
            let has_any_parent =
                turret_count > 1 && profile.turrets.iter().any(|ts| ts.parent_turret.is_some());
            let mut ordered_slots_len = 0_usize;
            if has_any_parent {
                // Topological parent-before-child traversal preserving public slot indices for
                // both forward parents and shooting/non-shooting masters (`P1-16`/`P1-18`).
                compute_topological_turret_order(
                    self.units.dense_slice().get(idx),
                    profile,
                    turret_count,
                    &mut ordered_slots_buf,
                );
                ordered_slots_len = turret_count;
            }
            if assign_due {
                let u = &self.units.dense_slice()[idx];
                prev_turret_targets.reset(None, turret_count);
                for (slot, t) in u.turrets.iter().take(turret_count).enumerate() {
                    prev_turret_targets[slot] = t.target.map(|unit| CombatTarget {
                        unit,
                        slot: t.target_slot,
                    });
                }
                self.assign_mount_targets_at_expiry(
                    idx,
                    primary_target_r,
                    team,
                    is_submerged,
                    can_attack_land,
                    is_melee,
                    unit_can_attack_not_touching_water,
                    shooter_elev,
                    shooter_pos,
                    shooter_radius,
                    heading,
                    deployed_range_bonus,
                    submerged_range_override,
                    global_max_range_px,
                    global_r_px_resolved,
                    idle_scan,
                    has_modules,
                    &ordered_slots_buf[..ordered_slots_len],
                );
            }
            if !is_modular_spider && turret_count >= 2 {
                self.handoff_shared_turret_targets(
                    idx,
                    team,
                    is_submerged,
                    can_attack_land,
                    is_melee,
                    unit_can_attack_not_touching_water,
                    shooter_elev,
                    shooter_pos,
                    shooter_radius,
                    heading,
                    deployed_range_bonus,
                    submerged_range_override,
                    global_max_range_px,
                );
            }
            let profile = self
                .unit_profiles
                .get(unit_type.0)
                .unwrap_or(&self.default_unit_profile);
            let has_hierarchy = turret_count > 1
                && profile
                    .turrets
                    .iter()
                    .any(|ts| !ts.can_shoot || ts.slave || ts.parent_turret.is_some());
            if has_hierarchy {
                pivot_aligned.reset(false, turret_count);
                pivot_target.reset(None, turret_count);
            }
            let has_restricted_hull_arc = profile
                .turrets
                .iter()
                .any(|ts| ts.max_traverse_half < 16_384);
            let (fixed_hull_form, fixed_firing_suppressed) =
                if profile.is_fixed_firing && !has_restricted_hull_arc {
                    let u_ro = &self.units.dense_slice()[idx];
                    let blocked_by_order = matches!(
                        u_ro.order,
                        UnitOrder::Build { .. }
                            | UnitOrder::BuildBlueprint { .. }
                            | UnitOrder::Repair { .. }
                            | UnitOrder::Reclaim { .. }
                    );
                    let tile = self.map.clamp_tile(self.map.world_to_tile(u_ro.pos));
                    let cur_terrain = self
                        .map
                        .tile_index(tile)
                        .and_then(|ti| self.map.tiles.get(ti).copied())
                        .unwrap_or(rw_types::TerrainKind::IndustrialFloor);
                    let nautilus_sub_form = profile.dive_model == crate::specs::DiveModel::Nautilus
                        && self.submerged_form(u_ro);
                    let form = self.active_motion_form(u_ro, cur_terrain, nautilus_sub_form);
                    let reached_explicit_target = !profile.is_bomber_overflight
                        && primary_already_validated
                        && explicit_target.is_some()
                        && primary_target_r == explicit_target;
                    if blocked_by_order
                        || (u_ro.had_prev_move_req && !form.gliding && !reached_explicit_target)
                    {
                        (None, true)
                    } else {
                        (Some(form), false)
                    }
                } else {
                    (None, false)
                };
            let mut fixed_hull_turned_this_tick = false;

            for order_pos in 0..turret_count {
                let t_idx = ordered_slots_buf[..ordered_slots_len]
                    .get(order_pos)
                    .copied()
                    .unwrap_or(order_pos);
                let Some(mounted) = self.units.get_dense(idx).and_then(|u| u.turrets.get(t_idx))
                else {
                    continue;
                };
                // Fast skip on quiet ticks when this mount has no current target,
                // no assignment pass is due, no explicit target needs capturing, and no recoil
                // or warmup needs decay. Fixed-firing units keep their hull-locked mount angle
                // synchronized every tick so pre-turn firing arc checks stay exact.
                if !profile.is_fixed_firing
                    && !assign_due
                    && explicit_target.is_none()
                    && mounted.target.is_none()
                    && mounted.attachment.is_none()
                    && mounted.warmup_progress == 0
                    && mounted.warmup_f32_bits == 0
                    && mounted.ramp_warmup_ticks == 0
                    && mounted.recoil_offset == Fixed::ZERO
                {
                    continue;
                }
                let socket = mounted.socket(t_idx);
                let fallback_spec;
                let turret_spec_ref = if let Some(spec) = profile.turrets.get(socket) {
                    spec
                } else if let Some(spec) =
                    resolve_unit_turret_spec(&self.units.dense_slice()[idx], profile, t_idx)
                {
                    fallback_spec = spec;
                    &fallback_spec
                } else {
                    continue;
                };
                let &crate::TurretSpec {
                    offset,
                    weapon_id: base_weapon_id,
                    submerged_weapon_id,
                    parent_turret,
                    turn_rate_per_tick,
                    firing_arc_half,
                    max_traverse_half,
                    base_angle_offset,
                    linked_reload_turret,
                    link_delay_master,
                    applies_deployed_range_bonus,
                    warmup_ticks,
                    warmup_no_reset,
                    recoil_recovery_per_tick,
                    recoil_offset_px_bits,
                    limiting_range_px_bits,
                    limiting_min_range_px_bits,
                    can_attack_not_touching_water: turret_not_water_opt,
                    can_shoot,
                    slave,
                    turn_accel_deg_bits,
                    turn_decel_deg_bits,
                    aim_offset_spread_bits,
                    should_reset_turret,
                    idle_sweep,
                    ..
                } = turret_spec_ref;
                let reset_sweep_on_aim = idle_sweep.is_some()
                    && !self
                        .turret_kinematics
                        .get(unit_type.0)
                        .and_then(|k| k.mounts.get(socket))
                        .and_then(|m| m.deployed_reset.filter(|_| is_deployed))
                        .unwrap_or(should_reset_turret);
                let weapon_id = if is_submerged {
                    submerged_weapon_id.unwrap_or(base_weapon_id)
                } else {
                    base_weapon_id
                };
                let Some(&weapon_proto_idx) = self.weapon_proto_indices.get(weapon_id.0) else {
                    continue;
                };
                let Some(weapon) = self.registry.weapons.get(weapon_proto_idx) else {
                    continue;
                };
                let (reload_ticks, weapon_kind, proj_speed) =
                    (weapon.reload_ticks, weapon.kind, weapon.projectile_speed);
                let battery = Self::battery(weapon);
                let mut w_prof = self.modular_weapon_profile_for(
                    &self.units.dense_slice()[idx],
                    mounted.attachment,
                    weapon_id,
                );
                let turn_rate_per_tick = w_prof.mount_turn_rate.unwrap_or(turn_rate_per_tick);
                // Strategic ordnance (`Nuke`, `AntiNuke`) is fired exclusively by silo launch /
                // anti-nuke interception systems — never by automatic turret target scans!
                if matches!(weapon_kind, ProjectileKind::Nuke | ProjectileKind::AntiNuke) {
                    continue;
                }
                let (mount_has_explicit_warmup, mount_firing_arc_deg) = self
                    .unit_proto(unit_type)
                    .and_then(|proto| proto.traits.turrets.get(mounted.socket(t_idx)))
                    .map_or((false, None), |m| {
                        (m.warmup_ticks.is_some(), m.firing_arc_deg)
                    });
                let warmup_ticks = if warmup_ticks == 0 && !mount_has_explicit_warmup {
                    w_prof.default_warmup_ticks
                } else {
                    warmup_ticks
                };
                let launch_delay =
                    u32::from(w_prof.flight_spec.map_or(0, |f| f.launch_delay_ticks));
                let shot_energy_cost_f32 = w_prof.effective_trigger_energy_f32();
                // CB-047: Afterburner suppresses weapon firing while allowing turret tracking.
                let can_shoot = can_shoot && afterburner_ticks == 0;
                // CB-027: Only veto submerged shooting when the weapon neither hits submerged
                // targets nor explicitly requires a submerged shooter.
                if is_submerged && !w_prof.hits_submerged && !w_prof.requires_shooter_submerged {
                    continue;
                }
                if w_prof.requires_shooter_submerged && !is_submerged {
                    continue;
                }
                if w_prof.requires_shooter_surfaced && is_submerged {
                    continue;
                }
                if w_prof.requires_shooter_in_water
                    && !self.is_water_or_under_bridge_at(shooter_pos)
                {
                    continue;
                }
                if let Some(sub_r) = submerged_range_override {
                    w_prof.effective_range = sub_r;
                }
                if deployed_range_bonus > Fixed::ZERO && applies_deployed_range_bonus {
                    w_prof.effective_range =
                        w_prof.effective_range.saturating_add(deployed_range_bonus);
                }

                // Recover recoil and read the current target.
                let (mut origin, is_modular_attachment, cur_target, parent_angle) = {
                    let parent_ang = if let Some(p_idx) = parent_turret
                        && let Some(u) = self.units.get_dense(idx)
                        && let Some(pt) = u.turrets.get(p_idx)
                    {
                        pt.world_angle
                    } else {
                        heading
                    };
                    let Some(u) = self.units.get_dense_mut(idx) else {
                        continue;
                    };
                    let Some(t) = u.turrets.get_mut(t_idx) else {
                        continue;
                    };
                    t.recoil_offset = t
                        .recoil_offset
                        .saturating_sub(recoil_recovery_per_tick)
                        .max(Fixed::ZERO);
                    (
                        t.world_pos,
                        t.attachment.is_some(),
                        t.target.map(|unit| CombatTarget {
                            unit,
                            slot: t.target_slot,
                        }),
                        parent_ang,
                    )
                };
                let effective_base_offset =
                    if is_deployed && let Some(dep_deg) = turret_spec_ref.deployed_idle_angle_deg {
                        AngleFx::from_degrees_int(i32::from(dep_deg))
                    } else {
                        base_angle_offset
                    };
                let rest_world_angle = AngleFx::from_raw(
                    parent_angle
                        .to_raw()
                        .wrapping_add(effective_base_offset.to_raw()),
                );
                // CB-011: Enforce `limitingAngle` (`max_traverse_half < 32_768`) uniformly for
                // both forward-facing (`idleDir == 0`) root and child mounts,
                // excluding `is_fixed_firing` hulls whose chassis itself rotates to aim.
                let enforce_strict_arc = !profile.is_fixed_firing && max_traverse_half < 32_768;

                // The torso rotates at the chassis center. The rifle is
                // attached to that rotating frame and has no extra barrel.
                if matches!(battery, Battery::Attached { .. }) {
                    origin = shooter_pos;
                } else if parent_turret.is_some()
                    || offset != Vec2Fx::ZERO
                    || f32::from_bits(recoil_offset_px_bits) != 0.0_f32
                {
                    let (px, py, _pz) = resolve_mount_pivot_xyz_px(
                        &self.units.dense_slice()[idx],
                        profile,
                        t_idx,
                        0,
                    );
                    origin = Vec2Fx::new(crate::pixel::tiles(px), crate::pixel::tiles(py));
                }
                // S06: Modular Spider weapons measure scan and range strictly from their
                // live rotated child attachment origin (`t.world_pos`), not hull center.
                let range_origin = if is_modular_attachment {
                    origin
                } else {
                    shooter_pos
                };
                let slot_not_water =
                    turret_not_water_opt.unwrap_or(unit_can_attack_not_touching_water);
                let slot_limit_max_px = limiting_range_px_bits.map(|b| {
                    let base = f32::from_bits(b);
                    if deployed_range_bonus > Fixed::ZERO && applies_deployed_range_bonus {
                        base + crate::pixel::pixels(deployed_range_bonus)
                    } else {
                        base
                    }
                });
                let slot_limit_min_px = limiting_min_range_px_bits.map(f32::from_bits);
                let outer_global_px = if is_modular_attachment {
                    None
                } else {
                    global_max_range_px.map(|base| {
                        let b = if let Some(sr) = submerged_range_override {
                            crate::pixel::pixels(sr)
                        } else {
                            base
                        };
                        if deployed_range_bonus > Fixed::ZERO && applies_deployed_range_bonus {
                            b + crate::pixel::pixels(deployed_range_bonus)
                        } else {
                            b
                        }
                    })
                };

                // Validate explicit target or staged mount target independently (`P1-18`).
                let (chosen, chosen_engaged_validated) = {
                    let weapon = &self.registry.weapons[weapon_proto_idx];
                    if is_melee {
                        w_prof.effective_range =
                            w_prof.effective_range.saturating_add(shooter_radius);
                    }
                    let valid_for_slot = |cand: CombatTarget| {
                        self.is_valid_weapon_target(
                            team,
                            is_submerged,
                            can_attack_land,
                            is_melee,
                            slot_not_water,
                            shooter_elev,
                            range_origin,
                            shooter_radius,
                            rest_world_angle,
                            max_traverse_half,
                            firing_arc_half,
                            enforce_strict_arc,
                            outer_global_px,
                            slot_limit_max_px,
                            slot_limit_min_px,
                            cand,
                            weapon,
                            w_prof,
                        )
                    };
                    if let Some(prev) = cur_target {
                        let primary_fast_ok = primary_already_validated
                            && Some(prev) == primary_target_r
                            && turret_count == 1
                            && !is_modular_attachment
                            && !is_submerged
                            && !is_melee
                            && !enforce_strict_arc
                            && outer_global_px.is_none()
                            && slot_limit_max_px.is_none()
                            && slot_limit_min_px.is_none()
                            && w_prof.min_range == Fixed::ZERO
                            && !w_prof.submerged_target_only
                            && slot_not_water == unit_can_attack_not_touching_water;
                        if primary_fast_ok || valid_for_slot(prev) {
                            (Some(prev), true)
                        } else {
                            (None, false)
                        }
                    } else {
                        (None, false)
                    }
                };

                // An independent battery rechecks an incompatible ordered target
                // on its acquisition clock. A landing can change its domain.
                if matches!(battery, Battery::Independent { .. })
                    && cur_target.is_none()
                    && (chosen.is_none() || chosen == explicit_target)
                    && let Some(id) = explicit_target.map(|ct| ct.unit)
                    && let Some(victim) = self.units.get(id)
                    && victim.move_domain == MoveDomain::Air
                {
                    let unit = &self.units.dense_slice()[idx];
                    if unit.turrets[t_idx]
                        .aim_lock
                        .is_none_or(|(target, _, _)| target != id)
                    {
                        let draw = WeaponDraw::mounted(self, unit, t_idx);
                        let t = &mut self.units.dense_slice_mut()[idx].turrets[t_idx];
                        t.aim_lock = Some((id, None, draw));
                        t.assignment_ticks = 0;
                    }
                    let t = &mut self.units.dense_slice_mut()[idx].turrets[t_idx];
                    t.assignment_ticks = t.assignment_ticks.saturating_sub(1);
                    if t.assignment_ticks > 0 {
                        continue;
                    }
                    if chosen.is_none() {
                        t.assignment_ticks = target_scan_interval(shooter_pos);
                        continue;
                    }
                }
                let Some(target) = chosen else {
                    if let Some(u) = self.units.get_dense_mut(idx) {
                        let hull_deg = u.signed_heading_deg();
                        if let Some(t) = u.turrets.get_mut(t_idx) {
                            t.target = None;
                            t.target_slot = None;
                            t.aim_lock = None;
                            t.assignment_ticks = 0;
                            if profile.is_fixed_firing && parent_turret.is_none() {
                                let sync_deg = signed_angle(hull_deg + degrees(base_angle_offset));
                                t.has_precise_angle = true;
                                t.world_angle_f32_bits = sync_deg.to_bits();
                                t.world_angle = angle_bin(sync_deg);
                                t.local_angle = base_angle_offset;
                            }
                            if battery.linked() {
                                t.ramp_warmup_ticks = 0;
                            }
                        }
                    }
                    continue;
                };

                let target_id = target.unit;
                let Some((target_pos, target_vel)) = self
                    .units
                    .get(target_id)
                    .and_then(|t| Some((t.target_position(target.slot)?, t.vel)))
                else {
                    continue;
                };

                let mut lock = None;
                let mut preserve_r_lock = false;
                let pre_assign_target = if assign_due {
                    prev_turret_targets.get(t_idx).copied().flatten()
                } else {
                    cur_target
                };
                if battery.linked() || matches!(battery, Battery::Attached { .. }) {
                    let unit = &self.units.dense_slice()[idx];
                    lock = unit.turrets[t_idx]
                        .aim_lock
                        .filter(|(id, slot, _)| (*id, *slot) == (target_id, target.slot))
                        .map(|(_, _, draw)| draw)
                        .or_else(|| {
                            preserve_r_lock = primary_target_r.is_some()
                                && primary_target_r != chosen
                                && unit.turrets[t_idx].aim_lock.is_some_and(|(id, slot, _)| {
                                    Some(CombatTarget { unit: id, slot }) == primary_target_r
                                });
                            Some(WeaponDraw::mounted(self, unit, t_idx))
                        });
                    if matches!(battery, Battery::Attached { .. }) {
                        let t = &mut self.units.dense_slice_mut()[idx].turrets[t_idx];
                        if pre_assign_target != chosen {
                            t.ramp_warmup_ticks = 0;
                        }
                        t.ramp_warmup_ticks = t.ramp_warmup_ticks.saturating_add(1);
                    }
                    if let Battery::Broadside {
                        mirrored_mounts, ..
                    } = battery
                    {
                        origin =
                            broadside_pivot(shooter_pos, heading, offset, t_idx, mirrored_mounts);
                    } else if battery == Battery::Vertical {
                        origin = shooter_pos;
                    }
                }
                let target_pos = if matches!(battery, Battery::Broadside { .. })
                    && let Some(draw) = lock
                {
                    target_pos
                        + draw.aim(
                            self.units
                                .get(target_id)
                                .map_or(Fixed::ZERO, |t| t.target_radius(target.slot)),
                            i32::try_from(t_idx + 1).unwrap_or_default(),
                        )
                } else {
                    target_pos
                };
                let Some(victim) = self.units.get(target_id) else {
                    continue;
                };
                let direct_round = direct_round(battery, w_prof.flight_spec);
                let direct = direct_round || matches!(battery, Battery::Attached { .. });
                let aim_pos = if weapon_kind == ProjectileKind::Ballistic && !direct {
                    let lead = compute_ballistic_lead_pos(
                        origin,
                        target_pos,
                        target_vel,
                        proj_speed,
                        w_prof.effective_range,
                    );
                    self.map.clamp_world_pos(lead)
                } else {
                    target_pos
                };

                let ground_arc = w_prof.flight_spec.filter(|f| {
                    weapon_kind == ProjectileKind::Ballistic && f.vertical_speed_px > Fixed::ZERO
                });
                let shooter = &self.units.dense_slice()[idx];
                let aim_offset =
                    if !battery.linked() && !matches!(battery, Battery::Attached { .. }) {
                        shooter.turrets[t_idx].aim_offset
                    } else if direct_round || (ground_arc.is_some() && !battery.linked()) {
                        self.ground_aim_offset(shooter, t_idx, victim, target.slot)
                    } else if direct && pre_assign_target == chosen {
                        shooter.turrets[t_idx].aim_offset
                    } else if matches!(battery, Battery::Attached { .. })
                        && let Some(draw) = lock
                    {
                        draw.aim(victim.target_radius(target.slot), 1)
                    } else {
                        Vec2Fx::ZERO
                    };
                let desired_degrees = if matches!(battery, Battery::Attached { .. })
                    && let Some(draw) = lock
                {
                    crate::pixel::heading_degrees(
                        target_pos + draw.aim(victim.target_radius(target.slot), 0) - origin,
                    )
                } else {
                    let (aim_off_x, aim_off_y) =
                        self.effective_turret_aim_offset_px(shooter, t_idx, aim_offset, w_prof);
                    let dx = crate::pixel::pixels(aim_pos.x) + aim_off_x
                        - crate::pixel::pixels(origin.x);
                    let dy = crate::pixel::pixels(aim_pos.y) + aim_off_y
                        - crate::pixel::pixels(origin.y);
                    crate::pixel::heading_degrees(Vec2Fx::new(
                        crate::pixel::tiles(dx),
                        crate::pixel::tiles(dy),
                    ))
                };
                let desired_world_angle = crate::pixel::heading_bin(desired_degrees);
                let desired_local = AngleFx::from_raw(
                    desired_world_angle
                        .to_raw()
                        .wrapping_sub(parent_angle.to_raw()),
                );

                // Clamp desired local angle to turret `max_traverse_half` centered at `base_angle_offset`.
                let clamped_local = if max_traverse_half < 32_768 {
                    let delta_from_rest =
                        i32::from(base_angle_offset.shortest_delta(desired_local));
                    let max_i32 = i32::from(max_traverse_half);
                    let clamped_delta = delta_from_rest.clamp(-max_i32, max_i32);
                    #[expect(
                        clippy::cast_sign_loss,
                        clippy::cast_possible_truncation,
                        reason = "wrapping two's complement angle representation in u16"
                    )]
                    AngleFx::from_raw(
                        base_angle_offset
                            .to_raw()
                            .wrapping_add(clamped_delta as u16),
                    )
                } else {
                    desired_local
                };

                let limit = firing_limit(firing_arc_half, mount_firing_arc_deg);
                let mut beam_life = 0;
                let mut mount_aligned = false;
                let mut trigger_parent_recoil: Option<usize> = None;
                let mut debited_inline = false;
                let mut latched_barrel_odd = false;
                // P1-14: Immutable preflight validation before mutating any clocks or resources.
                // When the mount cannot advance warmup or ramp and is still reloading
                // (`turret_reload_f32 > 0`), `preflight_ok` has no observable effect.
                let preflight_ok = if !can_shoot {
                    true
                } else if let (Some(u_ro), Some(v_ro)) =
                    (self.units.get_dense(idx), self.units.get(target_id))
                {
                    let w_proto = &self.registry.weapons[weapon_proto_idx];
                    if let Some(t_ro) = u_ro.turrets.get(t_idx)
                        && let Some(v_pos) = v_ro.target_position(target.slot)
                        && !v_ro.is_embarked()
                        && v_ro.is_alive_hp()
                    {
                        if !warmup_no_reset
                            && w_prof.ramped_reload_ticks.is_none()
                            && turret_reload_f32(t_ro) > 0.0_f32
                        {
                            false
                        } else {
                            let check_release = PendingRelease {
                                beam_life: 0,
                                remaining_ticks: launch_delay,
                                emitter: 0,
                                target: target_id,
                                target_slot: target.slot,
                                aim_offset,
                                lock,
                                energy_already_debited: false,
                                latched_barrel_odd: t_ro.barrel_odd,
                            };
                            (chosen_engaged_validated
                                || self.can_weapon_engage_unit(
                                    is_submerged,
                                    slot_not_water,
                                    v_ro,
                                    v_pos,
                                    w_proto,
                                    w_prof,
                                ))
                                && self.can_release_mount_shot(
                                    u_ro,
                                    t_ro,
                                    v_ro,
                                    v_pos,
                                    check_release,
                                    w_prof,
                                    profile,
                                    Some(turret_spec_ref),
                                )
                        }
                    } else {
                        false
                    }
                } else {
                    false
                };
                // Pre-resolve non-shooting parent's own base delay inputs (`P1-19`) before taking
                // mutable borrow of `self.units`.
                let parent_recoil_info = if let Some(p_idx) = parent_turret
                    && let Some(u_ro) = self.units.get_dense(idx)
                    && let Some(pt_ro) = u_ro.turrets.get(p_idx)
                    && let Some(p_spec) = profile.turret_spec_ref(pt_ro.socket(p_idx))
                    && !p_spec.can_shoot
                    && f32::from_bits(p_spec.recoil_offset_px_bits) != 0.0_f32
                {
                    let pw_prof = self.weapon_profile_for(p_spec.weapon_id);
                    let pw_reload = self
                        .weapon_proto(p_spec.weapon_id)
                        .map_or(0, |w| w.reload_ticks);
                    let p_mount_proto = self
                        .unit_proto(unit_type)
                        .and_then(|proto| proto.traits.turrets.get(pt_ro.socket(p_idx)));
                    let p_warmup_ticks = if p_spec.warmup_ticks == 0
                        && p_mount_proto.is_none_or(|m| m.warmup_ticks.is_none())
                    {
                        pw_prof.default_warmup_ticks
                    } else {
                        p_spec.warmup_ticks
                    };
                    Some((p_idx, p_spec, pw_prof, pw_reload, p_warmup_ticks))
                } else {
                    None
                };
                let is_non_attachment = self
                    .units
                    .get_dense(idx)
                    .and_then(|u| u.turrets.get(t_idx))
                    .is_some_and(|t| t.attachment.is_none());
                let exact_turn_speed_deg = is_non_attachment
                    .then(|| {
                        self.turret_kinematics
                            .get(unit_type.0)
                            .and_then(|k| k.mounts.get(socket))
                            .and_then(|m| m.turn_speed_deg)
                    })
                    .flatten();
                let should_fire = if let Some(u) = self.units.get_dense_mut(idx) {
                    let energy_ok = if shot_energy_cost_f32 > 0.0_f32 {
                        !u.energy_recharging && u.energy_balance() >= shot_energy_cost_f32
                    } else {
                        true
                    };
                    let parent_slave_state = if slave
                        && let Some(p_idx) = parent_turret
                        && let Some(pt) = u.turrets.get(p_idx)
                    {
                        Some((
                            pt.world_angle,
                            pt.world_angle_f32_bits,
                            pt.has_precise_angle,
                            pivot_aligned.get(p_idx).copied().unwrap_or(false),
                        ))
                    } else {
                        None
                    };
                    let hull_signed_deg = u.signed_heading_deg();
                    let is_fixed_firing = parent_turret.is_none()
                        && (profile.is_fixed_firing
                            || (ground_arc.is_some() && max_traverse_half < 16_384));
                    let has_slave_child = !can_shoot
                        && profile
                            .turrets
                            .iter()
                            .any(|ts| ts.slave && ts.parent_turret == Some(t_idx));
                    let fixed_hull_step = if is_fixed_firing
                        && (can_shoot || has_slave_child)
                        && !fixed_hull_turned_this_tick
                        && let Some(form) = fixed_hull_form
                    {
                        let (next_cg, pre_err, _) = crate::kinematics::step_yaw_m05(
                            hull_signed_deg,
                            &mut u.motion,
                            form,
                            desired_degrees,
                            false,
                            false,
                            false,
                        );
                        u.motion.signed_heading_bits = Some(next_cg.to_bits());
                        u.heading = crate::pixel::heading_bin(next_cg);
                        fixed_hull_turned_this_tick = true;
                        Some((next_cg, pre_err))
                    } else {
                        None
                    };
                    let mut linked_reload_to_sync: Option<f32> = None;
                    let mut linked_partner_reload_to_sync: Option<f32> = None;
                    let mut applied_yaw_delta_deg = 0.0_f32;
                    let fired = if let Some(t) = u.turrets.get_mut(t_idx) {
                        if let Some(spread_bits) = aim_offset_spread_bits {
                            t.aim_spread = Some(spread_bits);
                        }
                        let mut step = exact_turn_speed_deg
                            .unwrap_or_else(|| f32::from(turn_rate_per_tick) * DEGREES_PER_BIN);
                        if let Battery::Accelerating {
                            aim_accel_tenths, ..
                        } = battery
                            && w_prof.ramped_reload_ticks.is_none()
                        {
                            if pre_assign_target != chosen || t.local_angle == clamped_local {
                                t.ramp_warmup_ticks = 0;
                            }
                            let accel =
                                crate::specs::binary_angle(f32::from(aim_accel_tenths), 3600.0)
                                    .max(1);
                            t.ramp_warmup_ticks = t
                                .ramp_warmup_ticks
                                .saturating_add(accel)
                                .min(turn_rate_per_tick);
                            step = if t.ramp_warmup_ticks.is_multiple_of(accel) {
                                f32::from(t.ramp_warmup_ticks / accel) * f32::from(aim_accel_tenths)
                                    / 10.0
                            } else {
                                f32::from(t.ramp_warmup_ticks) * DEGREES_PER_BIN
                            };
                        }
                        if let Battery::Attached { aim_accel_tenths } = battery {
                            step = step.min(
                                (f32::from(aim_accel_tenths) / 10.0)
                                    * f32::from(t.ramp_warmup_ticks),
                            );
                        }
                        t.target = Some(target_id);
                        t.target_slot = target.slot;
                        t.aim_offset = aim_offset;
                        if let Some(att_slot) = t.attachment {
                            let s_idx = usize::from(att_slot);
                            if s_idx < u.modular_slot_children.len() {
                                u.modular_slot_children[s_idx].turret_lock_ticks = 70;
                            }
                        }
                        if let Some(draw) = lock
                            && !preserve_r_lock
                        {
                            t.aim_lock = Some((target_id, target.slot, draw));
                        }
                        let aligned = if let Some((p_ang, p_bits, p_prec, p_ok)) =
                            parent_slave_state
                        {
                            t.world_angle = p_ang;
                            t.world_angle_f32_bits = p_bits;
                            t.has_precise_angle = p_prec;
                            t.local_angle = AngleFx::ZERO;
                            p_ok
                        } else if is_fixed_firing {
                            // Fixed-firing hulls evaluate firing-arc alignment against the
                            // pre-turn hull heading while orienting the hull and mount along
                            // the post-turn heading for projectile spawn.
                            if let Some((next_cg, pre_err)) = fixed_hull_step {
                                let prev_deg = if t.has_precise_angle {
                                    f32::from_bits(t.world_angle_f32_bits)
                                } else {
                                    degrees(t.world_angle)
                                };
                                let post_deg = signed_angle(next_cg + degrees(base_angle_offset));
                                t.has_precise_angle = true;
                                t.world_angle_f32_bits = post_deg.to_bits();
                                t.world_angle = angle_bin(post_deg);
                                t.local_angle = base_angle_offset;
                                applied_yaw_delta_deg = signed_angle(post_deg - prev_deg);
                                limit >= 180.0 || pre_err.abs() < limit
                            } else {
                                let pre_turn_deg = if t.has_precise_angle {
                                    f32::from_bits(t.world_angle_f32_bits)
                                } else {
                                    degrees(t.world_angle)
                                };
                                let pre_aligned = !fixed_firing_suppressed
                                    && (limit >= 180.0
                                        || signed_angle(desired_degrees - pre_turn_deg).abs()
                                            < limit);
                                let post_deg =
                                    signed_angle(hull_signed_deg + degrees(base_angle_offset));
                                t.has_precise_angle = true;
                                t.world_angle_f32_bits = post_deg.to_bits();
                                t.world_angle = angle_bin(post_deg);
                                t.local_angle = base_angle_offset;
                                applied_yaw_delta_deg = signed_angle(post_deg - pre_turn_deg);
                                pre_aligned
                            }
                        } else {
                            t.idle_recenter_ticks = t.idle_recenter_ticks.max(70);
                            if reset_sweep_on_aim {
                                t.idle_sweep_offset_bits = 0;
                            }
                            applied_yaw_delta_deg =
                                if !matches!(battery, Battery::Accelerating { .. })
                                    && turn_accel_deg_bits.is_some()
                                {
                                    step_turret_yaw(
                                        t,
                                        parent_angle,
                                        clamped_local,
                                        step,
                                        turn_accel_deg_bits.map(f32::from_bits),
                                        turn_decel_deg_bits.map(f32::from_bits),
                                    )
                                } else {
                                    turn_mount(t, parent_angle, clamped_local, step)
                                };
                            if matches!(battery, Battery::Attached { .. }) {
                                origin = shooter_pos
                                    + GroundFlight::attached_offset(t.world_angle, offset);
                                t.world_pos = origin;
                            }
                            within_firing_arc(t, desired_degrees, limit)
                        };
                        mount_aligned = aligned;
                        // CB-013: Warmup decay is suppressed only when aligned, reload is 0, AND
                        // energy is actually available (`energy_ok`).
                        if aligned && energy_ok && turret_reload_f32(t) == 0.0_f32 {
                            any_eligible_zero_reload = true;
                        }
                        if !can_shoot {
                            false
                        } else if aligned && energy_ok && preflight_ok {
                            if warmup_no_reset {
                                let max_w = f32::from(warmup_ticks);
                                let next_w = if max_w > 0.0_f32 {
                                    (turret_warmup_f32(t) + 1.0_f32).min(max_w)
                                } else {
                                    0.0_f32
                                };
                                set_turret_warmup_f32(t, next_w);
                                t.ramp_warmup_ticks = t.warmup_progress;
                                if warmup_ticks > 0 {
                                    t.ramp_stage = u8::try_from(
                                        (u32::from(t.warmup_progress) * 3)
                                            / u32::from(warmup_ticks),
                                    )
                                    .unwrap_or(3);
                                }
                            } else if w_prof.ramped_reload_ticks.is_some() {
                                t.ramp_warmup_ticks =
                                    t.ramp_warmup_ticks.saturating_add(1).min(200);
                                t.ramp_stage =
                                    u8::try_from((u32::from(t.ramp_warmup_ticks) * 3) / 200)
                                        .unwrap_or(3);
                            }
                            let reload_ready = turret_reload_f32(t) == 0.0_f32;
                            let warmup_ready =
                                warmup_no_reset || turret_warmup_f32(t) >= f32::from(warmup_ticks);
                            if t.preparing() {
                                false
                            } else if reload_ready && !warmup_ready {
                                set_turret_warmup_f32(t, turret_warmup_f32(t) + 1.0_f32);
                                t.ramp_decay_ticks = 0;
                                false
                            } else if reload_ready && warmup_ready {
                                let base_delay_f32 = resolve_mount_base_delay_f32(
                                    turret_spec_ref,
                                    w_prof,
                                    reload_ticks,
                                    is_deployed,
                                    deployed_reload_mult_pct,
                                );
                                let transfer_f32 = resolve_mount_warmup_transfer_f32(
                                    t,
                                    turret_spec_ref,
                                    w_prof,
                                    warmup_ticks,
                                    base_delay_f32,
                                );
                                let effective_delay_f32 =
                                    (base_delay_f32 + transfer_f32).max(0.0_f32);
                                #[expect(
                                    clippy::cast_possible_truncation,
                                    clippy::cast_sign_loss,
                                    reason = "nonnegative reload ticks"
                                )]
                                let effective_reload_u32 = effective_delay_f32.ceil() as u32;
                                if w_prof.continuous_ramping_beam {
                                    beam_life = effective_reload_u32
                                        .saturating_add(u32::from(warmup_ticks))
                                        .saturating_add(5);
                                }
                                let installed_delay = if link_delay_master.is_some() {
                                    (9_000.0_f32 + transfer_f32).max(0.0_f32)
                                } else {
                                    effective_delay_f32
                                };
                                set_turret_reload_f32(t, installed_delay);
                                t.recoil_delay_f32_bits = installed_delay.to_bits();
                                if !warmup_no_reset {
                                    set_turret_warmup_f32(t, 0.0_f32);
                                }
                                t.ramp_decay_ticks = 0;
                                linked_reload_to_sync = Some(base_delay_f32);
                                linked_partner_reload_to_sync = Some(effective_delay_f32);
                                if let Some(p_idx) = parent_turret {
                                    trigger_parent_recoil = Some(p_idx);
                                }
                                latched_barrel_odd = t.barrel_odd;
                                t.barrel_odd = !t.barrel_odd;
                                true
                            } else {
                                false
                            }
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    // P1-16: Carry this mount's precise angular increment once to direct non-slave
                    // children with the 2-update hold.
                    let has_turret_hier = self.unit_hot_cache.get(unit_type.0).map_or_else(
                        || {
                            profile
                                .turrets
                                .iter()
                                .any(|ts| ts.parent_turret.is_some() || ts.slave)
                        },
                        |hot| hot.has_turret_hierarchy,
                    );
                    if turret_count > 1 && has_turret_hier && applied_yaw_delta_deg != 0.0_f32 {
                        apply_parent_yaw_carry(
                            &mut u.turrets,
                            profile,
                            t_idx,
                            applied_yaw_delta_deg,
                        );
                    }
                    // Keep mutually reload-linked dual-ammo mounts sharing one physical turret
                    // synchronized in yaw and angular velocity across target domain transitions.
                    if turret_count > 1
                        && let Some(partner_idx) = shared_physical_turret_partner(profile, socket)
                        && let Some((ang, bits, precise, local, yaw_vel)) =
                            u.turrets.get(t_idx).map(|t| {
                                (
                                    t.world_angle,
                                    t.world_angle_f32_bits,
                                    t.has_precise_angle,
                                    t.local_angle,
                                    t.yaw_vel_f32_bits,
                                )
                            })
                        && let Some(pt) = u.turrets.get_mut(partner_idx)
                    {
                        pt.world_angle = ang;
                        pt.world_angle_f32_bits = bits;
                        pt.has_precise_angle = precise;
                        pt.local_angle = local;
                        pt.yaw_vel_f32_bits = yaw_vel;
                    }
                    // P1-19: Non-shooting parent recoil uses parent's OWN base + parent's OWN
                    // transfer (evaluated on parent warmup, never borrowing child timing) and
                    // tests numerical recoil `!= 0.0` (so `-0.0` never triggers).
                    if trigger_parent_recoil.is_some()
                        && let Some((p_idx, p_spec, pw_prof, pw_reload, p_warmup_ticks)) =
                            parent_recoil_info
                        && let Some(pt) = u.turrets.get_mut(p_idx)
                    {
                        let p_base = resolve_mount_base_delay_f32(
                            p_spec,
                            pw_prof,
                            pw_reload,
                            is_deployed,
                            deployed_reload_mult_pct,
                        );
                        let p_transfer = resolve_mount_warmup_transfer_f32(
                            pt,
                            p_spec,
                            pw_prof,
                            p_warmup_ticks,
                            p_base,
                        );
                        let p_delay = (p_base + p_transfer).max(0.0_f32);
                        set_turret_reload_f32(pt, p_delay);
                        pt.recoil_delay_f32_bits = p_delay.to_bits();
                    }
                    if let (Some(partner_idx), Some(sync_reload)) =
                        (linked_reload_turret, linked_partner_reload_to_sync)
                        && let Some(pt) = u.turrets.get_mut(partner_idx)
                    {
                        let cur = turret_reload_f32(pt);
                        if sync_reload > cur {
                            set_turret_reload_f32(pt, sync_reload);
                            pt.recoil_delay_f32_bits = sync_reload.to_bits();
                        }
                    }
                    if let Some(master_reload) = linked_reload_to_sync {
                        // P1-19: Resolve distinct linked mounts by stable socket rather than `.zip`.
                        for (linked_idx, linked) in u.turrets.iter_mut().enumerate() {
                            if linked_idx == t_idx {
                                continue;
                            }
                            let Some(spec) = profile
                                .turret_spec_for(linked.socket(linked_idx), linked.weapon_id)
                            else {
                                continue;
                            };
                            if spec.link_delay_master == Some(socket) {
                                let guard = master_reload * 0.5_f32 - f32::from(spec.warmup_ticks);
                                if turret_reload_f32(linked) < 9_000.0_f32 - guard {
                                    set_turret_reload_f32(linked, 0.0_f32);
                                }
                            }
                        }
                    }
                    let pay_on_commit = w_prof.salvo_count > 0
                        && (launch_delay == 0 || w_prof.energy_per_salvo_shot.is_none());
                    if fired && pay_on_commit && shot_energy_cost_f32 > 0.0_f32 {
                        let after = u.energy_balance() - shot_energy_cost_f32;
                        u.set_energy_balance(after);
                        if u.energy_balance() < shot_energy_cost_f32 {
                            u.energy_recharging = profile.energy_needs_full_recharge;
                        }
                        debited_inline = true;
                    }
                    fired
                } else {
                    false
                };
                if has_hierarchy && t_idx < pivot_aligned.len() {
                    pivot_aligned[t_idx] = mount_aligned;
                    pivot_target[t_idx] = Some(target);
                }
                if !can_shoot {
                    continue;
                }

                if should_fire {
                    let unit = &self.units.dense_slice()[idx];
                    let Some(victim) = self.units.get(target_id) else {
                        continue;
                    };
                    let aim_offset = if matches!(battery, Battery::Broadside { .. }) {
                        target_pos - victim.target_position(target.slot).unwrap_or(victim.pos)
                    } else {
                        aim_offset
                    };
                    let mut pending_buf: [Option<PendingRelease>; 8] = [None; 8];
                    let mut pending_len = 0_usize;
                    let mut pending_extra: Vec<PendingRelease> = Vec::new();
                    for emitter in 0..w_prof.salvo_count {
                        let stagger = w_prof
                            .salvo_stagger()
                            .get(usize::from(emitter))
                            .copied()
                            .unwrap_or_default();
                        let traverse = if emitter > 0
                            && matches!(battery, Battery::Independent { .. })
                            && let Some(draw) = lock
                        {
                            Self::battery_muzzle(
                                unit,
                                victim,
                                target.slot,
                                draw,
                                battery,
                                u16::from(emitter),
                            )
                            .2
                        } else {
                            0
                        };
                        let release = PendingRelease {
                            beam_life,
                            remaining_ticks: launch_delay
                                + u32::from(stagger)
                                + u32::from(traverse),
                            emitter,
                            target: target_id,
                            target_slot: target.slot,
                            aim_offset,
                            lock,
                            energy_already_debited: emitter == 0 && debited_inline,
                            latched_barrel_odd,
                        };
                        if release.remaining_ticks == 0 {
                            ready.push((uid, t_idx, release, release.energy_already_debited));
                        } else if pending_len < pending_buf.len() {
                            pending_buf[pending_len] = Some(release);
                            pending_len += 1;
                        } else {
                            pending_extra.push(release);
                        }
                    }
                    if pending_len > 0 {
                        let rels =
                            &mut self.units.dense_slice_mut()[idx].turrets[t_idx].pending_releases;
                        for r in pending_buf.into_iter().take(pending_len).flatten() {
                            rels.push(r);
                        }
                        if !pending_extra.is_empty() {
                            rels.extend(pending_extra);
                        }
                    }
                }
            }
            if any_warmup_active
                && !any_eligible_zero_reload
                && let Some(u) = self.units.get_dense_mut(idx)
            {
                for (slot, t) in u.turrets.iter_mut().enumerate() {
                    if t.warmup_progress == 0 && t.warmup_f32_bits == 0 && t.ramp_warmup_ticks == 0
                    {
                        continue;
                    }
                    let Some(spec) = (if let Some(att_idx) = t.attachment {
                        let s_idx = usize::from(att_idx);
                        if s_idx < u.modular_slots.len() && u.modular_slots[s_idx].is_occupied() {
                            Some(crate::specs::modular_slot_turret_spec(
                                s_idx,
                                u.modular_slots[s_idx].kind,
                                t.weapon_id,
                            ))
                        } else {
                            profile.turret_spec_for(t.socket(slot), t.weapon_id)
                        }
                    } else {
                        profile.turret_spec_for(t.socket(slot), t.weapon_id)
                    }) else {
                        continue;
                    };
                    if turret_warmup_f32(t) > 0.0_f32 {
                        if let Some(rate_bits) = spec.warmup_calldown_rate_bits {
                            let next =
                                countdown_f32(turret_warmup_f32(t), f32::from_bits(rate_bits));
                            set_turret_warmup_f32(t, next);
                            t.ramp_warmup_ticks = t.warmup_progress;
                        } else {
                            decay_turret_warmup(t, spec.warmup_calldown_pct);
                            t.warmup_f32_bits = f32::from(t.warmup_progress).to_bits();
                        }
                    } else if t.warmup_f32_bits != 0 {
                        t.warmup_f32_bits = 0;
                    }
                    if t.ramp_warmup_ticks > 0
                        && !spec.warmup_no_reset
                        && spec.warmup_calldown_rate_bits.is_none()
                        && t.target.is_none()
                        && self
                            .weapon_profiles
                            .get(t.weapon_id.0)
                            .is_some_and(|wp| wp.ramped_reload_ticks.is_some())
                    {
                        t.ramp_warmup_ticks = t.ramp_warmup_ticks.saturating_sub(1);
                        t.ramp_stage =
                            u8::try_from((u32::from(t.ramp_warmup_ticks) * 3) / 200).unwrap_or(3);
                    }
                }
            }
        }

        let mut immediate_damages = core::mem::take(&mut self.tick_scratch.immediate_damages);
        immediate_damages.clear();
        // CB-012: Defer InstantHit/Beam splashes so they resolve strictly AFTER all shooters in
        // `ready` fire and AFTER direct hits (preserving shield-overflow order and sibling shots).
        let mut pending_instant_splashes = core::mem::take(&mut self.tick_scratch.instant_splashes);
        pending_instant_splashes.clear();
        for &(source, mount, release, already_debited) in &ready {
            let Some(shot) = self.mount_shot(source, mount, release) else {
                continue;
            };
            let Some((
                weapon_damage,
                weapon_kind,
                weapon_proj_speed,
                weapon_splash_radius,
                weapon_style,
                weapon_neon_glow,
                weapon_trail_width,
                can_hit_air,
                can_hit_surface,
            )) = self.weapon_proto(shot.weapon_id).map(|w| {
                let hit_air = w.can_target_domains.contains(&MoveDomain::Air);
                let hit_surf = w.can_target_domains.iter().any(|d| *d != MoveDomain::Air);
                (
                    w.damage,
                    w.kind,
                    w.projectile_speed,
                    w.splash_radius,
                    w.visual.style,
                    w.visual.neon_glow,
                    w.visual.trail_width,
                    hit_air,
                    hit_surf,
                )
            })
            else {
                continue;
            };
            let Some(shooter) = self.units.get(shot.shooter) else {
                continue;
            };
            let w_prof = self.modular_weapon_profile_for(shooter, shot.attachment, shot.weapon_id);
            let (shooter_stealth, shooter_pos) = (shooter.is_stealth, shooter.pos);
            let unit_type = shooter.unit_type;
            let cost_f32 = w_prof.effective_emitter_energy_f32(shot.emitter);
            let profile = self.profile_for(unit_type);
            let full = profile.energy_needs_full_recharge;
            let recoil = resolve_unit_turret_spec(shooter, profile, mount)
                .map_or(Fixed::ZERO, |spec| spec.recoil_distance);
            let Some(unit) = self.units.get_mut(shot.shooter) else {
                continue;
            };
            if !already_debited && cost_f32 > 0.0_f32 {
                if unit.energy_recharging || unit.energy_balance() < cost_f32 {
                    continue;
                }
                unit.set_energy_balance(unit.energy_balance() - cost_f32);
                if unit.energy_balance() < cost_f32 {
                    unit.energy_recharging = full;
                }
            }
            unit.turrets[mount].recoil_offset = recoil;
            unit.turrets[mount].recoil_pct = 100;
            if weapon_kind == ProjectileKind::InstantHit
                && self.unit_behavior(unit_type) == rw_types::UnitBehavior::Detonator
            {
                bee_shots.push((
                    source,
                    Some(CombatTarget {
                        unit: release.target,
                        slot: release.target_slot,
                    }),
                    Some(shot.weapon_id),
                ));
                continue;
            }
            let victim_team = self.units.get(shot.target_unit).map(|t| t.team);
            if self.reveal_on_fire()
                && !shooter_stealth
                && let Some(vt) = victim_team
                && vt != shot.team
            {
                let shooter_tile = self.map.clamp_tile(self.map.world_to_tile(shooter_pos));
                if self.fog.is_tile_visible(vt, shooter_tile) {
                    self.fog
                        .record_shooter_reveal_timer(vt, shot.shooter, self.tick);
                } else {
                    self.fog
                        .record_shooter_reveal(vt, shot.shooter, shooter_pos, self.tick);
                }
            }
            let is_air_only = can_hit_air && !can_hit_surface;
            let shot_damage = weapon_damage;
            let target_is_air = self
                .units
                .get(shot.target_unit)
                .is_some_and(|t| self.combat_domain(t) == MoveDomain::Air);
            // Only splash across air+surface layers when explicitly enabled on the weapon profile!
            let splash_hits_all = w_prof.splash_hits_all_domains;
            let proj_air_layer = is_air_only || (can_hit_air && target_is_air);

            let shooter_advances_rng = shot.attachment.is_some()
                || self
                    .units
                    .get(shot.shooter)
                    .is_none_or(|u| self.profile_for(u.unit_type).advance_rng_on_discharge);
            if shooter_advances_rng {
                self.advance_weapon_stream(shot.shooter, shot.attachment, true);
            }
            let flash_origin = shot.origin;
            let shot_angle = vec_angle(shot.target_pos - flash_origin);
            self.emit_visual_effect_from_actor(
                VisualEffectKind::MuzzleFlash {
                    pos: flash_origin,
                    angle: shot_angle,
                    style: weapon_style,
                },
                6,
                Some(shot.team),
                shooter_stealth,
                Some(shooter_pos),
                events,
            );
            if w_prof.is_lightning {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "deterministic low-32-bit mixing seed for visual lightning jitter"
                )]
                let seed = (self.tick.0 as u32).wrapping_mul(2_654_435_761)
                    ^ shot.shooter.index.wrapping_mul(40_503)
                    ^ u32::from(shot.weapon_id.0);
                self.emit_visual_effect_from_actor(
                    VisualEffectKind::LightningArc {
                        from: shot.origin,
                        to: shot.target_pos,
                        seed,
                    },
                    10,
                    Some(shot.team),
                    shooter_stealth,
                    Some(shooter_pos),
                    events,
                );
            } else if w_prof.is_flame && !w_prof.deflectable {
                self.emit_visual_effect_from_actor(
                    VisualEffectKind::FlameStream {
                        from: shot.origin,
                        to: shot.target_pos,
                    },
                    12,
                    Some(shot.team),
                    shooter_stealth,
                    Some(shooter_pos),
                    events,
                );
            } else if weapon_kind == ProjectileKind::Beam
                || weapon_style == WeaponVisualStyle::LaserBeam
            {
                self.emit_visual_effect_from_actor(
                    VisualEffectKind::BeamFlash {
                        from: shot.origin,
                        to: shot.target_pos,
                        color: weapon_neon_glow,
                        width: weapon_trail_width.max(Fixed::from_ratio(1, 5)),
                    },
                    8,
                    Some(shot.team),
                    shooter_stealth,
                    Some(shooter_pos),
                    events,
                );
            }

            match weapon_kind {
                ProjectileKind::Beam | ProjectileKind::InstantHit => {
                    let (shooter_owner, shooter_submerged) = self
                        .units
                        .get(shot.shooter)
                        .map_or((None, false), |u| (Some(u.owner), u.is_submerged));
                    let proj_hits_submerged = w_prof.hits_submerged
                        && (!w_prof.hits_submerged_only_when_submerged || shooter_submerged);

                    if w_prof.continuous_ramping_beam {
                        let Some(source) = self.units.get(shot.shooter) else {
                            continue;
                        };
                        let turret = &source.turrets[mount];
                        let (start_age, ramp_ticks) = turret.beam_ramp.unwrap_or((70, 230));
                        let origin_z_px = shot.origin_z_px;
                        let cached_id = turret.last_beam_proj;
                        let beam = crate::projectile::BeamState {
                            attached: true,
                            mount: u32::try_from(turret.socket(mount)).unwrap_or_default(),
                            emitter: shot.emitter,
                            attachment: source.attachment_identity(shot.attachment),
                            target_attachment: self
                                .units
                                .get(shot.target_unit)
                                .map_or(0, |t| t.attachment_identity(shot.target_slot)),
                            ramp_ticks,
                            is_instant_reusable: false,
                            move_with_parent: true,
                            aim_feedback: true,
                            sweep_phase_bits: 0.0_f32.to_bits(),
                            #[expect(
                                clippy::cast_precision_loss,
                                reason = "beam start age fits losslessly in f32"
                            )]
                            sweep_age_bits: (start_age as f32).to_bits(),
                            sweep_offset_x_bits: 0.0_f32.to_bits(),
                            sweep_offset_y_bits: 0.0_f32.to_bits(),
                            sweep_offset_px_bits: 0.0_f32.to_bits(),
                            sweep_offset_from_target_radius_bits: 0.4_f32.to_bits(),
                            sweep_speed_bits: 1.0_f32.to_bits(),
                            origin_z_px_bits: origin_z_px.to_bits(),
                        };
                        let existing = cached_id
                            .and_then(|pid| self.projectiles.get(pid))
                            .filter(|p| {
                                p.source == shot.shooter
                                    && p.beam.is_some_and(|other| {
                                        other.attached
                                            && !other.is_instant_reusable
                                            && other.mount == beam.mount
                                            && other.attachment == beam.attachment
                                            && other.emitter == beam.emitter
                                    })
                            })
                            .or_else(|| {
                                self.projectiles.dense_slice().iter().find(|p| {
                                    p.source == shot.shooter
                                        && p.beam.is_some_and(|other| {
                                            other.attached
                                                && !other.is_instant_reusable
                                                && other.mount == beam.mount
                                                && other.attachment == beam.attachment
                                                && other.emitter == beam.emitter
                                        })
                                })
                            })
                            .map(|p| {
                                let same_identity = p.beam.is_some_and(|other| {
                                    other.attached
                                        && other.mount == beam.mount
                                        && other.attachment == beam.attachment
                                        && other.emitter == beam.emitter
                                        && other.target_attachment == beam.target_attachment
                                        && other.ramp_ticks == beam.ramp_ticks
                                });
                                (
                                    p.id,
                                    p.weapon_id == shot.weapon_id
                                        && p.target_unit == Some(shot.target_unit)
                                        && p.target_slot == shot.target_slot
                                        && same_identity,
                                )
                            });
                        let beam_id = if let Some((bid, true)) = existing {
                            if let Some(p) = self.projectiles.get_mut(bid) {
                                p.remaining_ticks = release.beam_life;
                                p.damage = shot_damage;
                                p.pos = shot.origin;
                                p.origin_pos = shot.origin;
                                p.altitude = crate::pixel::tiles(origin_z_px);
                                p.target_pos = shot.target_pos;
                                if let Some(b) = &mut p.beam {
                                    b.origin_z_px_bits = origin_z_px.to_bits();
                                }
                            }
                            if let Some(u) = self.units.get_mut(shot.shooter)
                                && let Some(t) = u.turrets.get_mut(mount)
                            {
                                t.last_beam_proj = Some(bid);
                            }
                            Some(bid)
                        } else {
                            // Changing targets drops the emitter's reference. The old
                            // beam finishes its own lifetime at the previous target.
                            if let Some((stale, _)) = existing
                                && let Some(prior) = self.projectiles.get_mut(stale)
                                && let Some(state) = &mut prior.beam
                            {
                                state.attached = false;
                            }
                            let spawn_seq =
                                self.prepare_mount_projectile(shot.shooter, shot.attachment);
                            let created = self.projectiles.insert_with(|id| ProjectileState {
                                id,
                                strategic_flight: None,
                                ground_flight: None,
                                tracking_offset: Vec2Fx::ZERO,
                                beam: Some(beam),
                                spawn_seq,
                                weapon_id: shot.weapon_id,
                                kind: ProjectileKind::Beam,
                                team: shot.team,
                                source: shot.shooter,
                                source_owner: shooter_owner,
                                source_stealth: shooter_stealth,
                                source_submerged: shooter_submerged,
                                source_pos: shooter_pos,
                                target_unit: Some(shot.target_unit),
                                target_slot: shot.target_slot,
                                target_nuke: None,
                                pos: shot.origin,
                                prev_pos: shot.origin,
                                origin_pos: shot.origin,
                                vel: Vec2Fx::ZERO,
                                target_pos: shot.target_pos,
                                speed: Fixed::ZERO,
                                damage: shot_damage,
                                splash_radius: Fixed::ZERO,
                                shield_pierce_pct: w_prof.shield_pierce_pct,
                                building_damage_mult_pct: w_prof.building_damage_mult_pct,
                                shield_damage_mult_pct: w_prof.shield_damage_mult_pct,
                                deflectable: false,
                                elapsed_ticks: start_age,
                                deflection_hp_centi: 0,
                                shield_defection_mult_pct: w_prof.shield_defection_mult_pct,
                                armour_ignore_amount: w_prof.armour_ignore_amount,
                                area_damage_no_falloff: w_prof.area_damage_no_falloff,
                                splash_damage: None,
                                spawn_unit_on_impact: None,
                                apex_reached: false,
                                drift_phase: None,
                                pod_stage: None,
                                hits_submerged: proj_hits_submerged,
                                splash_hits_all_domains: splash_hits_all,
                                is_flame: false,
                                homing_turn_rate: 0,
                                remaining_ticks: release.beam_life,
                                is_air_target_only: proj_air_layer,
                                altitude: crate::pixel::tiles(origin_z_px),
                                friendly_fire: w_prof.friendly_fire,
                                source_creation_seq: 0,
                                source_rng_counter: 0,
                                expiry_depth: 0,
                                weapon_authored: true,
                            });
                            if let Some(u) = self.units.get_mut(shot.shooter)
                                && let Some(t) = u.turrets.get_mut(mount)
                            {
                                t.last_beam_proj = created;
                            }
                            created
                        };
                        events.shots.push(WeaponFiredEvent {
                            shooter: shot.shooter,
                            actor_team: shot.team,
                            actor_stealth: shooter_stealth,
                            weapon: shot.weapon_id,
                            kind: weapon_kind,
                            origin: shot.origin,
                            shooter_pos,
                            target_pos: shot.target_pos,
                            target_unit: Some(shot.target_unit),
                            projectile: beam_id,
                        });
                        continue;
                    }

                    immediate_damages.push(PendingDamage {
                        target: CombatTarget {
                            unit: shot.target_unit,
                            slot: shot.target_slot,
                        },
                        attacker: Some(shot.shooter),
                        attacker_team: Some(shot.team),
                        weapon: Some(shot.weapon_id),
                        amount: shot_damage.into(),
                        shield_pierce_pct: w_prof.shield_pierce_pct,
                        building_damage_mult_pct: w_prof.building_damage_mult_pct,
                        shield_damage_mult_pct: w_prof.shield_damage_mult_pct,
                        shield_defection_mult_pct: w_prof.shield_defection_mult_pct,
                        armour_ignore_amount: w_prof.armour_ignore_amount,
                    });
                    {
                        let custom_reuse = w_prof.instant_reuse_last;
                        let life_ticks = w_prof
                            .flight_spec
                            .map_or(if custom_reuse { 15 } else { 4 }, |f| f.life_ticks.max(1));
                        let (mount_socket, attachment_id, cached_pid, origin_z_px) = self
                            .units
                            .get(shot.shooter)
                            .map_or((0_u32, 0_u64, None, shot.origin_z_px), |u| {
                                let t = &u.turrets[mount];
                                (
                                    u32::try_from(t.socket(mount)).unwrap_or_default(),
                                    u.attachment_identity(shot.attachment),
                                    t.last_beam_proj,
                                    shot.origin_z_px,
                                )
                            });
                        let target_attachment = self
                            .units
                            .get(shot.target_unit)
                            .map_or(0, |t| t.attachment_identity(shot.target_slot));
                        let reused_id = if custom_reuse
                            && let Some(pid) = cached_pid
                            && let Some(existing_proj) = self.projectiles.get_mut(pid)
                            && existing_proj.source == shot.shooter
                            && existing_proj.beam.is_some_and(|b| {
                                b.attached
                                    && b.is_instant_reusable
                                    && b.mount == mount_socket
                                    && b.attachment == attachment_id
                            }) {
                            existing_proj.weapon_id = shot.weapon_id;
                            existing_proj.pos = shot.origin;
                            existing_proj.origin_pos = shot.origin;
                            existing_proj.altitude = crate::pixel::tiles(origin_z_px);
                            existing_proj.target_unit = Some(shot.target_unit);
                            existing_proj.target_slot = shot.target_slot;
                            existing_proj.target_pos = shot.target_pos;
                            existing_proj.remaining_ticks = life_ticks;
                            if let Some(b) = &mut existing_proj.beam {
                                b.target_attachment = target_attachment;
                                b.move_with_parent = w_prof.move_with_parent;
                                b.aim_feedback = w_prof.instant_reuse_last_change_aim;
                                b.sweep_offset_px_bits = w_prof.sweep_offset_px_bits;
                                b.sweep_offset_from_target_radius_bits =
                                    w_prof.sweep_offset_from_target_radius_bits;
                                b.sweep_speed_bits = w_prof.sweep_speed_bits;
                                b.origin_z_px_bits = origin_z_px.to_bits();
                            }
                            Some(pid)
                        } else {
                            None
                        };
                        let beam_id = if let Some(pid) = reused_id {
                            Some(pid)
                        } else {
                            // CB-004: Custom reusable beams draw initial sweep phase `I` in
                            // `[0.0, 1.0]` from the mount stream rather than hardcoding `0.0`.
                            let sweep_phase_f32 = if custom_reuse {
                                self.units.get(shot.shooter).map_or(0.0_f32, |u| {
                                    f32::from(WeaponDraw::mounted(self, u, mount).phase())
                                        / 1_000.0_f32
                                })
                            } else {
                                0.0_f32
                            };
                            let spawn_seq =
                                self.prepare_mount_projectile(shot.shooter, shot.attachment);
                            let beam_state = custom_reuse.then(|| {
                                let has_sweep = w_prof.sweep_offset_px() != 0.0_f32
                                    || w_prof.sweep_offset_from_target_radius() != 0.0_f32;
                                let (init_k, init_l) = if has_sweep {
                                    (0.0_f32, 0.0_f32)
                                } else {
                                    (
                                        crate::pixel::pixels(shot.aim_offset.x),
                                        crate::pixel::pixels(shot.aim_offset.y),
                                    )
                                };
                                crate::projectile::BeamState {
                                    attached: true,
                                    mount: mount_socket,
                                    emitter: shot.emitter,
                                    attachment: attachment_id,
                                    target_attachment,
                                    ramp_ticks: 0,
                                    is_instant_reusable: true,
                                    move_with_parent: w_prof.move_with_parent,
                                    aim_feedback: w_prof.instant_reuse_last_change_aim,
                                    sweep_phase_bits: sweep_phase_f32.to_bits(),
                                    sweep_age_bits: 0.0_f32.to_bits(),
                                    sweep_offset_x_bits: init_k.to_bits(),
                                    sweep_offset_y_bits: init_l.to_bits(),
                                    sweep_offset_px_bits: w_prof.sweep_offset_px_bits,
                                    sweep_offset_from_target_radius_bits: w_prof
                                        .sweep_offset_from_target_radius_bits,
                                    sweep_speed_bits: w_prof.sweep_speed_bits,
                                    origin_z_px_bits: origin_z_px.to_bits(),
                                }
                            });
                            let created = self.projectiles.insert_with(|id| ProjectileState {
                                id,
                                strategic_flight: None,
                                ground_flight: None,
                                tracking_offset: Vec2Fx::ZERO,
                                beam: beam_state,
                                spawn_seq,
                                weapon_id: shot.weapon_id,
                                kind: weapon_kind,
                                team: shot.team,
                                source: shot.shooter,
                                source_owner: shooter_owner,
                                source_stealth: shooter_stealth,
                                source_submerged: shooter_submerged,
                                source_pos: shooter_pos,
                                target_unit: Some(shot.target_unit),
                                target_slot: shot.target_slot,
                                target_nuke: None,
                                pos: shot.origin,
                                prev_pos: shot.origin,
                                origin_pos: shot.origin,
                                vel: Vec2Fx::ZERO,
                                target_pos: shot.target_pos,
                                speed: Fixed::ZERO,
                                damage: 0,
                                splash_radius: Fixed::ZERO,
                                shield_pierce_pct: w_prof.shield_pierce_pct,
                                building_damage_mult_pct: w_prof.building_damage_mult_pct,
                                shield_damage_mult_pct: w_prof.shield_damage_mult_pct,
                                deflectable: false,
                                elapsed_ticks: 0,
                                deflection_hp_centi: 0,
                                shield_defection_mult_pct: w_prof.shield_defection_mult_pct,
                                armour_ignore_amount: w_prof.armour_ignore_amount,
                                area_damage_no_falloff: w_prof.area_damage_no_falloff,
                                splash_damage: w_prof.splash_damage,
                                spawn_unit_on_impact: None,
                                apex_reached: false,
                                drift_phase: None,
                                pod_stage: None,
                                hits_submerged: proj_hits_submerged,
                                splash_hits_all_domains: splash_hits_all,
                                is_flame: w_prof.is_flame,
                                homing_turn_rate: 0,
                                remaining_ticks: life_ticks,
                                is_air_target_only: proj_air_layer,
                                altitude: if custom_reuse {
                                    crate::pixel::tiles(origin_z_px)
                                } else {
                                    Fixed::ZERO
                                },
                                friendly_fire: w_prof.friendly_fire,
                                source_creation_seq: 0,
                                source_rng_counter: 0,
                                expiry_depth: 0,
                                weapon_authored: true,
                            });
                            if custom_reuse
                                && let Some(u) = self.units.get_mut(shot.shooter)
                                && let Some(t) = u.turrets.get_mut(mount)
                            {
                                t.last_beam_proj = created;
                            }
                            created
                        };
                        // PR009: InstantHit/Beam weapons with configured splash radius apply area
                        // damage at the impact point in addition to direct hit.
                        if weapon_splash_radius > Fixed::ZERO
                            && let Some(area_dmg) = w_prof
                                .splash_damage
                                .or((shot_damage > 0).then_some(shot_damage))
                            && area_dmg > 0
                            && let Some(mut splash_proj) =
                                beam_id.and_then(|id| self.projectiles.get(id).cloned())
                        {
                            let target_z_px = self
                                .units
                                .get(shot.target_unit)
                                .map_or(0.0_f32, unit_vertical_height_px);
                            splash_proj.splash_radius = weapon_splash_radius;
                            splash_proj.altitude = crate::pixel::tiles(target_z_px);
                            pending_instant_splashes.push(PendingInstantSplash {
                                proj: splash_proj,
                                area_dmg,
                                center: shot.target_pos,
                                impact_px: None,
                            });
                        }
                        events.shots.push(WeaponFiredEvent {
                            shooter: shot.shooter,
                            actor_team: shot.team,
                            actor_stealth: shooter_stealth,
                            weapon: shot.weapon_id,
                            kind: weapon_kind,
                            origin: shot.origin,
                            shooter_pos,
                            target_pos: shot.target_pos,
                            target_unit: Some(shot.target_unit),
                            projectile: beam_id,
                        });
                        self.redraw_turret_aim_offset(shot.shooter, shot.turret_index);
                    }
                }
                ProjectileKind::Ballistic | ProjectileKind::Homing => {
                    let (shooter_owner, shooter_submerged) = self
                        .units
                        .get(shot.shooter)
                        .map_or((None, false), |u| (Some(u.owner), u.is_submerged));
                    // Surfaced `attack_submarine` fires a faster deflectable
                    // surface/air missile (`2.0 px/f = 6.0 t/s`), whereas submerged shots fire a
                    // slower undeflectable underwater torpedo (`1.3 px/f = 3.9 t/s`).
                    let is_surfaced_dual_sub = w_prof.hits_submerged_only_when_submerged
                        && !w_prof.requires_shooter_submerged
                        && !shooter_submerged;
                    let flight_spec = w_prof.flight_spec;
                    let raw_speed = if is_surfaced_dual_sub {
                        Fixed::from_int(6)
                    } else if let Some(fs) = flight_spec {
                        fs.initial_speed
                    } else {
                        weapon_proj_speed
                    };
                    let speed = if flight_spec.is_some() {
                        raw_speed.max(Fixed::ZERO)
                    } else {
                        raw_speed.max(Fixed::ONE)
                    };
                    let lifetime = if is_surfaced_dual_sub {
                        190
                    } else {
                        flight_spec.map_or(240, |spec| spec.life_ticks)
                    };

                    let proj_hits_submerged = w_prof.hits_submerged
                        && (!w_prof.hits_submerged_only_when_submerged || shooter_submerged);
                    let proj_deflectable = w_prof.deflectable && w_prof.deflection_cost > 0;
                    let (spawn_pos, aim) = (shot.origin, shot.target_pos);
                    let use_binary_flight = shot.ground_flight.is_none()
                        && !shot.battery.linked()
                        && !matches!(shot.battery, Battery::Attached { .. })
                        && (flight_spec.is_some()
                            || is_surfaced_dual_sub
                            || w_prof.copy_aim_offset.is_some()
                            || w_prof.origin != rw_types::WeaponOrigin::Turret);
                    let needs_wobble_phase = matches!(
                        shot.battery,
                        Battery::Twin { .. } | Battery::Broadside { .. }
                    ) || (use_binary_flight
                        && flight_spec.is_some_and(|fs| fs.wobble_amplitude_px_bits != 0));
                    let phase = if needs_wobble_phase {
                        self.units
                            .get(shot.shooter)
                            .map(|u| WeaponDraw::mounted(self, u, shot.turret_index).phase())
                    } else {
                        None
                    };
                    let spawn_seq = self.prepare_mount_projectile(shot.shooter, shot.attachment);
                    let (scattered_target, speed_delta) = self.scatter_projectile(
                        shot.shooter,
                        Some(shot.turret_index),
                        aim,
                        ScatterTarget::Unit,
                        w_prof.target_ground_spread_px,
                        w_prof.speed_spread,
                    );
                    let speed = speed.saturating_add(speed_delta).max(Fixed::ZERO);
                    let is_target_ground =
                        use_binary_flight && flight_spec.is_some_and(|fs| fs.target_ground);
                    let init_z_px = if use_binary_flight
                        || matches!(shot.battery, Battery::Attached { .. })
                        || shooter_submerged
                        || shot.origin_z_px != 0.0_f32
                    {
                        shot.origin_z_px
                    } else {
                        0.0_f32
                    };
                    let altitude = crate::pixel::tiles(init_z_px);
                    let init_vel = if is_surfaced_dual_sub
                        || flight_spec.is_some_and(|fs| fs.delaymove_height > Fixed::ZERO)
                    {
                        Vec2Fx::ZERO
                    } else {
                        vec_normalized_or_zero(scattered_target - spawn_pos).scale(speed)
                    };
                    let ground_flight = shot.ground_flight.map(|f| f.aim(aim, scattered_target));
                    let (victim_center_opt, victim_z_px) =
                        self.units
                            .get(shot.target_unit)
                            .map_or((None, 0.0_f32), |victim| {
                                (
                                    victim.target_position(shot.target_slot),
                                    unit_vertical_height_px(victim),
                                )
                            });
                    let tracking_offset =
                        victim_center_opt.map_or(Vec2Fx::ZERO, |center| scattered_target - center);
                    let final_target_pos =
                        if is_target_ground && w_prof.copy_aim_offset != Some(false) {
                            scattered_target + shot.aim_offset
                        } else {
                            scattered_target
                        };
                    let (src_seq, src_rng) = self.units.get(shot.shooter).map_or((0, 0), |u| {
                        #[expect(
                            clippy::cast_possible_truncation,
                            reason = "32-bit wrapped creation sequence matches scatter stream"
                        )]
                        (u.creation_seq as u32, u.rng_counter)
                    });
                    let proj_id = self.projectiles.insert_with(|id| ProjectileState {
                        id,
                        strategic_flight: None,
                        ground_flight,
                        tracking_offset,
                        beam: None,
                        spawn_seq,
                        weapon_id: shot.weapon_id,
                        kind: weapon_kind,
                        team: shot.team,
                        source: shot.shooter,
                        source_owner: shooter_owner,
                        source_stealth: shooter_stealth,
                        source_submerged: shooter_submerged,
                        source_pos: shooter_pos,
                        target_unit: (ground_flight.is_none() && !is_target_ground)
                            .then_some(shot.target_unit),
                        target_slot: shot.target_slot,
                        target_nuke: None,
                        pos: spawn_pos,
                        prev_pos: spawn_pos,
                        origin_pos: spawn_pos,
                        vel: init_vel,
                        target_pos: final_target_pos,
                        speed,
                        damage: shot_damage,
                        splash_radius: weapon_splash_radius,
                        shield_pierce_pct: w_prof.shield_pierce_pct,
                        building_damage_mult_pct: w_prof.building_damage_mult_pct,
                        shield_damage_mult_pct: w_prof.shield_damage_mult_pct,
                        deflectable: proj_deflectable,
                        elapsed_ticks: 0,
                        deflection_hp_centi: i32::from(w_prof.deflection_cost).saturating_mul(100),
                        shield_defection_mult_pct: w_prof.shield_defection_mult_pct,
                        armour_ignore_amount: w_prof.armour_ignore_amount,
                        area_damage_no_falloff: w_prof.area_damage_no_falloff,
                        splash_damage: w_prof.splash_damage,
                        spawn_unit_on_impact: None,
                        apex_reached: false,
                        drift_phase: phase,
                        pod_stage: None,
                        hits_submerged: proj_hits_submerged,
                        splash_hits_all_domains: splash_hits_all,
                        is_flame: w_prof.is_flame,
                        homing_turn_rate: flight_spec
                            .and_then(|fs| fs.turn_rate_per_tick)
                            .unwrap_or(w_prof.homing_turn_rate),
                        remaining_ticks: lifetime,
                        is_air_target_only: proj_air_layer,
                        altitude,
                        friendly_fire: w_prof.friendly_fire,
                        source_creation_seq: src_seq,
                        source_rng_counter: src_rng,
                        expiry_depth: 0,
                        weapon_authored: true,
                    });
                    if use_binary_flight && let Some(pid) = proj_id {
                        let origin_px = shot.origin_px.unwrap_or_else(|| {
                            (
                                crate::pixel::pixels(spawn_pos.x),
                                crate::pixel::pixels(spawn_pos.y),
                            )
                        });
                        let scatter_delta = scattered_target - aim;
                        let aim_base = [
                            crate::pixel::pixels(aim.x)
                                + (crate::pixel::pixels(scatter_delta.x) * 100.0_f32).round()
                                    / 100.0_f32,
                            crate::pixel::pixels(aim.y)
                                + (crate::pixel::pixels(scatter_delta.y) * 100.0_f32).round()
                                    / 100.0_f32,
                        ];
                        let aim_px = if is_target_ground {
                            let (kx, ky) = if w_prof.copy_aim_offset == Some(false) {
                                (0.0_f32, 0.0_f32)
                            } else {
                                (
                                    crate::pixel::pixels(shot.aim_offset.x).round(),
                                    crate::pixel::pixels(shot.aim_offset.y).round(),
                                )
                            };
                            [aim_base[0] + kx, aim_base[1] + ky, 0.0_f32]
                        } else {
                            [aim_base[0], aim_base[1], victim_z_px]
                        };
                        let speed_px = crate::pixel::pixels(speed) / 60.0_f32;
                        let (
                            max_speed_px,
                            accel_px,
                            delay_h_px,
                            apex_px,
                            descent_r_sq,
                            fixed_arc_rate,
                            w_px,
                            gravity_px,
                            true_gravity_px,
                            turn_rate_deg,
                            near_turn_rate_deg,
                            wobble_amp,
                            wobble_period,
                        ) = if is_surfaced_dual_sub {
                            (
                                2.0_f32, 0.0_f32, 40.0_f32, 60.0_f32, 400.0_f32, 2.0_f32, 0.0_f32,
                                0.0_f32, 0.0_f32, -1.0_f32, -1.0_f32, 0.0_f32, 0.0_f32,
                            )
                        } else if let Some(fs) = flight_spec {
                            let d_r = fs.descent_radius.map_or(20.0_f32, crate::pixel::pixels);
                            (
                                crate::pixel::pixels(fs.target_speed) / 60.0_f32,
                                crate::pixel::pixels(fs.accel_per_tick) / 60.0_f32,
                                crate::pixel::pixels(fs.delaymove_height),
                                crate::pixel::pixels(fs.ballistic_height),
                                d_r * d_r,
                                fs.fixed_arc_rate_px_bits.map_or(-1.0_f32, f32::from_bits),
                                crate::pixel::scalar(fs.vertical_speed_px),
                                crate::pixel::scalar(fs.gravity_px),
                                f32::from_bits(fs.true_gravity_px_bits),
                                fs.turn_rate_deg_bits.map_or(-1.0_f32, f32::from_bits),
                                fs.turn_when_near_deg_bits.map_or(-1.0_f32, f32::from_bits),
                                f32::from_bits(fs.wobble_amplitude_px_bits),
                                f32::from_bits(fs.wobble_period_ticks_bits),
                            )
                        } else {
                            (
                                speed_px, 0.0_f32, 0.0_f32, 0.0_f32, 400.0_f32, -1.0_f32, 0.0_f32,
                                0.0_f32, 0.0_f32, -1.0_f32, -1.0_f32, 0.0_f32, 0.0_f32,
                            )
                        };
                        let init_az = if turn_rate_deg >= 0.0_f32 {
                            shot.barrel_deg
                        } else {
                            crate::pixel::bearing_degrees(
                                aim_px[0] - origin_px.0,
                                aim_px[1] - origin_px.1,
                            )
                        };
                        let wobble_phase_f = phase.map_or(0.0_f32, |p| f32::from(p) * 0.001_f32);
                        #[expect(
                            clippy::cast_precision_loss,
                            reason = "projectile lifetime ticks fit exactly in binary32"
                        )]
                        let life_f32 = lifetime as f32;
                        self.insert_binary_flight(
                            pid,
                            crate::projectile::BinaryFlightState {
                                x_bits: origin_px.0.to_bits(),
                                y_bits: origin_px.1.to_bits(),
                                z_bits: init_z_px.to_bits(),
                                w_bits: w_px.to_bits(),
                                az_bits: init_az.to_bits(),
                                speed_bits: speed_px.to_bits(),
                                max_speed_bits: max_speed_px.to_bits(),
                                accel_bits: accel_px.to_bits(),
                                aim_x_bits: aim_px[0].to_bits(),
                                aim_y_bits: aim_px[1].to_bits(),
                                aim_z_bits: aim_px[2].to_bits(),
                                life_bits: life_f32.to_bits(),
                                age_bits: 0.0_f32.to_bits(),
                                turn_rate_bits: turn_rate_deg.to_bits(),
                                near_turn_rate_bits: near_turn_rate_deg.to_bits(),
                                delay_height_bits: delay_h_px.to_bits(),
                                apex_bits: apex_px.to_bits(),
                                has_arc: is_surfaced_dual_sub
                                    || flight_spec
                                        .is_some_and(|fs| fs.ballistic_height != Fixed::ZERO),
                                descent_radius_sq_bits: descent_r_sq.to_bits(),
                                fixed_arc_rate_bits: fixed_arc_rate.to_bits(),
                                gravity_bits: gravity_px.to_bits(),
                                true_gravity_bits: true_gravity_px.to_bits(),
                                wobble_amp_bits: wobble_amp.to_bits(),
                                wobble_period_bits: wobble_period.to_bits(),
                                wobble_phase_bits: wobble_phase_f.to_bits(),
                                apex_reached: false,
                                target_ground: is_target_ground,
                            },
                        );
                    }
                    events.shots.push(WeaponFiredEvent {
                        shooter: shot.shooter,
                        actor_team: shot.team,
                        actor_stealth: shooter_stealth,
                        weapon: shot.weapon_id,
                        kind: weapon_kind,
                        origin: spawn_pos,
                        shooter_pos,
                        target_pos: final_target_pos,
                        target_unit: Some(shot.target_unit),
                        projectile: proj_id,
                    });
                    if !shot.battery.linked() && !matches!(shot.battery, Battery::Attached { .. }) {
                        self.redraw_turret_aim_offset(shot.shooter, shot.turret_index);
                    } else if let (Some(unit), Some(victim)) = (
                        self.units.get(shot.shooter),
                        self.units.get(shot.target_unit),
                    ) {
                        let radius = victim.target_radius(shot.target_slot);
                        let next = if direct_round(shot.battery, flight_spec)
                            || (shot.ground_flight.is_some() && !shot.battery.linked())
                        {
                            WeaponDraw::mounted(self, unit, shot.turret_index)
                                .aim(radius, i32::try_from(shot.turret_index).unwrap_or_default())
                        } else if matches!(shot.battery, Battery::Attached { .. }) {
                            WeaponDraw::mounted(self, unit, shot.turret_index).aim(radius, 1)
                        } else {
                            continue;
                        };
                        if let Some(unit) = self.units.get_mut(shot.shooter) {
                            let turret = &mut unit.turrets[shot.turret_index];
                            if turret.target == Some(shot.target_unit)
                                && turret.target_slot == shot.target_slot
                            {
                                turret.aim_offset = next;
                            }
                        }
                    }
                }
                ProjectileKind::Nuke | ProjectileKind::AntiNuke => {}
            }
        }

        self.in_instant_shot_pass = true;
        for (bee, target, weapon_id) in bee_shots {
            self.detonate_bee(bee, target, weapon_id, events);
        }
        for dmg in &immediate_damages {
            self.apply_pending_damage(dmg, events);
        }
        let mut splash_hits = core::mem::take(&mut self.tick_scratch.splash_hits);
        splash_hits.clear();
        for splash in &pending_instant_splashes {
            self.apply_splash_damage_px(
                &splash.proj,
                splash.area_dmg,
                splash.center,
                splash.impact_px,
                &mut splash_hits,
                events,
            );
        }
        self.tick_scratch.splash_hits = splash_hits;
        self.tick_scratch.instant_splashes = pending_instant_splashes;
        self.tick_scratch.immediate_damages = immediate_damages;
        self.tick_scratch.ready_releases = ready;
        self.in_instant_shot_pass = false;
    }

    #[expect(
        clippy::too_many_lines,
        reason = "handles ballistic climb, acceleration, continuous beams, interception, impact, and AoE splash falloff rules"
    )]
    fn tick_projectiles(&mut self, events: &mut TickEvents) {
        struct PendingPodSuccessor {
            source: UnitId,
            team: TeamId,
            owner: Option<rw_types::PlayerId>,
            stealth: bool,
            spawn_unit: rw_types::UnitTypeId,
            x_bits: u32,
            y_bits: u32,
            height_bits: u32,
            az_bits: u32,
            parent_aim_x: f32,
            parent_aim_y: f32,
            spread_px: f32,
        }

        struct PendingExpiryChild {
            source: UnitId,
            team: TeamId,
            owner: Option<rw_types::PlayerId>,
            stealth: bool,
            submerged: bool,
            source_pos: Vec2Fx,
            weapon_id: WeaponId,
            target_unit: Option<UnitId>,
            target_slot: Option<u8>,
            target_pos: Vec2Fx,
            x_bits: u32,
            y_bits: u32,
            z_bits: u32,
            az_bits: u32,
            is_air_target_only: bool,
            spawn_unit_on_impact: Option<rw_types::UnitTypeId>,
            source_creation_seq: u32,
            source_rng_counter: i32,
            expiry_depth: u8,
        }

        struct AntiNukeHit {
            anti_id: ProjectileId,
            launcher_id: UnitId,
            nuke_id: ProjectileId,
            pos: Vec2Fx,
            anti_px: (f32, f32, f32),
        }

        let mut to_remove = core::mem::take(&mut self.tick_scratch.proj_to_remove);
        to_remove.clear();
        let mut detonations = core::mem::take(&mut self.tick_scratch.proj_detonations);
        detonations.clear();
        let mut anti_nuke_hits: Vec<AntiNukeHit> = Vec::new();
        let mut descent_fog_reveals: Vec<(TeamId, Option<rw_types::PlayerId>, Vec2Fx)> = Vec::new();
        let mut deferred_damages = core::mem::take(&mut self.tick_scratch.proj_deferred_damages);
        deferred_damages.clear();
        let mut pending_pod_successors: Vec<PendingPodSuccessor> = Vec::new();
        let mut pending_expiry_children: Vec<PendingExpiryChild> = Vec::new();
        let mut splash_hits = core::mem::take(&mut self.tick_scratch.splash_hits);
        splash_hits.clear();

        // CB-003: Iterate projectiles in deterministic `spawn_seq` creation order
        // (invariant to prior arena `swap_remove` history) using a reusable scratch buffer.
        let mut proj_order = core::mem::take(&mut self.scratch_proj_order);
        proj_order.clear();
        let len = self.projectiles.len();
        if len > 1 {
            let mut prev_seq = 0_u64;
            let mut sorted = true;
            for p in self.projectiles.dense_slice() {
                if p.spawn_seq < prev_seq {
                    sorted = false;
                }
                prev_seq = p.spawn_seq;
                proj_order.push((p.spawn_seq, p.id));
            }
            if !sorted {
                proj_order.sort_unstable_by_key(|&(seq, _)| seq);
            }
        }
        let use_ordered = len > 1;
        for step_i in 0..len {
            let idx = if use_ordered {
                let Some(&(_, pid)) = proj_order.get(step_i) else {
                    continue;
                };
                let Some(dense_idx) = self.projectiles.dense_index_of(pid) else {
                    continue;
                };
                dense_idx
            } else {
                step_i
            };
            let Some(mut p_snap) = self.projectiles.get_dense(idx).cloned() else {
                continue;
            };

            if matches!(
                p_snap.kind,
                ProjectileKind::Beam | ProjectileKind::InstantHit
            ) {
                if let Some(mut beam) = p_snap.beam {
                    // A fired beam owns the rest of its life. The firing mount
                    // can move its origin or refresh it, even on the expiry tick.
                    let w_prof = self.weapon_profile_for(p_snap.weapon_id);
                    let mount = self
                        .units
                        .get(p_snap.source)
                        .filter(|_| beam.attached)
                        .and_then(|u| {
                            let (t_index, mount_t) =
                                u.turrets.iter().enumerate().find(|(index, t)| {
                                    u32::try_from(t.socket(*index)).ok() == Some(beam.mount)
                                        && (beam.is_instant_reusable
                                            || t.weapon_id == p_snap.weapon_id)
                                        && u.attachment_identity(t.attachment) == beam.attachment
                                })?;
                            let (m_pos, m_z_px) = if beam.move_with_parent {
                                let u_prof = self.profile_for(u.unit_type);
                                if let Some(ts) = u_prof
                                    .turret_spec_for(mount_t.socket(t_index), mount_t.weapon_id)
                                {
                                    let (mx, my, mz) = compute_mount_muzzle_xyz_px(
                                        u,
                                        u_prof,
                                        t_index,
                                        &ts,
                                        w_prof.origin,
                                        mount_t.barrel_odd,
                                    );
                                    (
                                        Vec2Fx::new(
                                            crate::pixel::tiles(mx),
                                            crate::pixel::tiles(my),
                                        ),
                                        mz,
                                    )
                                } else {
                                    (mount_t.world_pos, unit_vertical_height_px(u))
                                }
                            } else {
                                (mount_t.world_pos, unit_vertical_height_px(u))
                            };
                            Some((m_pos, m_z_px, u.is_stealth))
                        });
                    beam.attached = mount.is_some();
                    let (shooter_pos, shooter_z_px, shooter_stealth) = mount.unwrap_or((
                        p_snap.pos,
                        f32::from_bits(beam.origin_z_px_bits),
                        p_snap.source_stealth,
                    ));
                    beam.origin_z_px_bits = shooter_z_px.to_bits();

                    // Advance K/L sweep offsets from phase, age, and live target radius (`P1-15`).
                    let target_info = p_snap.target_unit.and_then(|tid| {
                        self.units
                            .get(tid)
                            .filter(|u| {
                                !u.is_embarked()
                                    && u.attachment_identity(p_snap.target_slot)
                                        == beam.target_attachment
                            })
                            .and_then(|u| {
                                u.target_position(p_snap.target_slot).map(|tp| {
                                    (
                                        tid,
                                        tp,
                                        crate::pixel::pixels(u.target_radius(p_snap.target_slot)),
                                    )
                                })
                            })
                    });
                    let sweep_r = f32::from_bits(beam.sweep_offset_px_bits);
                    let sweep_s = f32::from_bits(beam.sweep_offset_from_target_radius_bits);
                    if sweep_r != 0.0_f32 || sweep_s != 0.0_f32 {
                        let target_r_px = target_info.map_or(0.0_f32, |(_, _, r)| r);
                        let phase = f32::from_bits(beam.sweep_phase_bits);
                        let age = f32::from_bits(beam.sweep_age_bits);
                        let (k, l) =
                            compute_beam_sweep_kl_px(phase, age, sweep_r, sweep_s, target_r_px);
                        beam.sweep_offset_x_bits = k.to_bits();
                        beam.sweep_offset_y_bits = l.to_bits();
                        // CB-004: Reusable beam sweep age always advances by `1.0` per tick.
                        beam.sweep_age_bits = (age + 1.0_f32).to_bits();
                    }

                    if beam.is_instant_reusable {
                        let target_pos = target_info.map_or(p_snap.target_pos, |(_, tp, _)| tp);
                        if let Some(p) = self.projectiles.get_dense_mut(idx) {
                            p.beam = Some(beam);
                            p.prev_pos = p.pos;
                            if beam.move_with_parent && beam.attached {
                                p.pos = shooter_pos;
                                p.origin_pos = shooter_pos;
                                p.altitude = crate::pixel::tiles(shooter_z_px);
                            }
                            p.target_pos = target_pos;
                            p.elapsed_ticks = p.elapsed_ticks.saturating_add(1);
                            p.remaining_ticks = p.remaining_ticks.saturating_sub(1);
                            if p.remaining_ticks == 0 {
                                to_remove.push(p.id);
                            }
                        }
                        continue;
                    }

                    let Some((tid, target_pos, _)) = target_info else {
                        to_remove.push(p_snap.id);
                        continue;
                    };
                    // Both divisions round independently before multiplication.
                    // The target retains partial damage even if this lock ends.
                    let per_tick = Single::divide_by_int(Single::from_int(p_snap.damage), 60);
                    let ramp = if p_snap.elapsed_ticks < beam.ramp_ticks {
                        Single::ratio(p_snap.elapsed_ticks, beam.ramp_ticks)
                    } else {
                        1.0_f32.to_bits()
                    };
                    let amount = f32::from_bits(Single::multiply(per_tick, ramp));
                    deferred_damages.push(PendingDamage {
                        target: CombatTarget {
                            unit: tid,
                            slot: p_snap.target_slot,
                        },
                        attacker: Some(p_snap.source),
                        attacker_team: Some(p_snap.team),
                        weapon: Some(p_snap.weapon_id),
                        amount: DamageAmount::Precise(amount),
                        shield_pierce_pct: p_snap.shield_pierce_pct,
                        building_damage_mult_pct: p_snap.building_damage_mult_pct,
                        shield_damage_mult_pct: p_snap.shield_damage_mult_pct,
                        shield_defection_mult_pct: p_snap.shield_defection_mult_pct,
                        armour_ignore_amount: p_snap.armour_ignore_amount,
                    });

                    if let Some((neon_glow, trail_width)) = self
                        .weapon_proto(p_snap.weapon_id)
                        .map(|w| (w.visual.neon_glow, w.visual.trail_width))
                    {
                        let actor_pos = self
                            .units
                            .get(p_snap.source)
                            .map_or(p_snap.source_pos, |u| u.pos);
                        self.emit_visual_effect_from_actor(
                            VisualEffectKind::BeamFlash {
                                from: shooter_pos,
                                to: target_pos,
                                color: neon_glow,
                                width: trail_width.max(Fixed::from_ratio(1, 5)),
                            },
                            2,
                            Some(p_snap.team),
                            shooter_stealth,
                            Some(actor_pos),
                            events,
                        );
                    }
                    if let Some(p) = self.projectiles.get_dense_mut(idx) {
                        p.beam = Some(beam);
                        p.prev_pos = p.pos;
                        p.pos = shooter_pos;
                        p.origin_pos = shooter_pos;
                        p.altitude = crate::pixel::tiles(shooter_z_px);
                        p.target_pos = target_pos;
                        p.elapsed_ticks = p.elapsed_ticks.saturating_add(1);
                        p.remaining_ticks = p.remaining_ticks.saturating_sub(1);
                        if p.remaining_ticks == 0 {
                            to_remove.push(p.id);
                        }
                    }
                    continue;
                }

                if let Some(p) = self.projectiles.get_dense_mut(idx) {
                    p.remaining_ticks = p.remaining_ticks.saturating_sub(1);
                    if p.remaining_ticks == 0 {
                        to_remove.push(p.id);
                    }
                }
                continue;
            }

            if matches!(p_snap.kind, ProjectileKind::AntiNuke | ProjectileKind::Nuke) {
                if p_snap.is_expanding_warhead() {
                    let p = &mut self.projectiles.dense_slice_mut()[idx];
                    p.advance_age();
                    p.remaining_ticks = p.remaining_ticks.saturating_sub(1);
                    if let Some(flight) = &mut p.strategic_flight {
                        flight.expansion_ticks -= 1;
                    }
                    if !p.is_expanding_warhead() {
                        to_remove.push(p.id);
                    }
                    continue;
                }
                let intercept = p_snap.kind == ProjectileKind::AntiNuke;
                let (target, target_px) = if intercept {
                    let Some(nuke) = p_snap
                        .target_nuke
                        .and_then(|id| self.projectiles.get(id))
                        .filter(|p| !p.is_expanding_warhead())
                    else {
                        to_remove.push(p_snap.id);
                        continue;
                    };
                    (nuke.pos, nuke.strategic_position_px())
                } else {
                    (
                        p_snap.target_pos,
                        (
                            crate::pixel::pixels(p_snap.target_pos.x),
                            crate::pixel::pixels(p_snap.target_pos.y),
                            0.0_f32,
                        ),
                    )
                };
                // Use the live state so a warhead climbs on its lift-off tick, too.
                if let Some(p) = self.projectiles.get_dense_mut(idx) {
                    let (hit, pre_travel_reveal) = p.advance_strategic_flight_px(
                        target,
                        [target_px.0, target_px.1, target_px.2],
                    );
                    if let Some(nuke_id) = p.target_nuke {
                        if hit {
                            // CB-030: Record interceptor's post-step coordinates for the ST029 blast.
                            let anti_px = p.strategic_position_px();
                            anti_nuke_hits.push(AntiNukeHit {
                                anti_id: p.id,
                                launcher_id: p.source,
                                nuke_id,
                                pos: p.pos,
                                anti_px,
                            });
                        } else if p.remaining_ticks == 0 {
                            to_remove.push(p.id);
                        }
                    } else if hit {
                        detonations.push(PendingDetonation {
                            id: p.id,
                            pos: p.pos,
                            impact_px: None,
                        });
                    } else if p.remaining_ticks == 0 {
                        // Pure expiry without contact does not detonate or reveal fog (`V10`).
                        to_remove.push(p.id);
                    } else if pre_travel_reveal
                        && let Some(sf) = &mut p.strategic_flight
                        && !sf.fog_reveal_triggered
                    {
                        // CB-050: Test pre-travel horizontal gate paired with post-descent altitude.
                        sf.fog_reveal_triggered = true;
                        descent_fog_reveals.push((p.team, p.source_owner, p.pos));
                    }
                }
                continue;
            }

            // The second stage inherits heading and altitude. Its first
            // flight step is on the last tick of the slow-turn stage.
            if let Some(stage) = p_snap.pod_stage {
                if let Some(pf) = self.get_pod_flight_mut(p_snap.id) {
                    let (hit_ground, expired) = pf.step_pod();
                    let x = f32::from_bits(pf.x_bits);
                    let y = f32::from_bits(pf.y_bits);
                    let h = f32::from_bits(pf.height_bits);
                    let az = f32::from_bits(pf.az_bits);
                    let speed_px = f32::from_bits(pf.speed_bits);
                    let apex_reached = pf.apex_reached;
                    let age_bits = pf.age_bits;
                    let life_bits = pf.life_bits;
                    let x_bits = pf.x_bits;
                    let y_bits = pf.y_bits;
                    let height_bits = pf.height_bits;
                    let az_bits = pf.az_bits;
                    let parent_aim_x = f32::from_bits(pf.aim_x_bits);
                    let parent_aim_y = f32::from_bits(pf.aim_y_bits);
                    let spread_px = f32::from_bits(pf.spread_px_bits);
                    let [ux, uy] = crate::pixel::direction_deg(az);
                    p_snap.prev_pos = p_snap.pos;
                    p_snap.pos = Vec2Fx::new(crate::pixel::tiles(x), crate::pixel::tiles(y));
                    p_snap.altitude = crate::pixel::tiles(h);
                    p_snap.speed = crate::pixel::fixed(speed_px * 3.0_f32);
                    p_snap.vel = Vec2Fx::new(
                        crate::pixel::fixed(ux * speed_px * 3.0_f32),
                        crate::pixel::fixed(uy * speed_px * 3.0_f32),
                    );
                    p_snap.apex_reached = apex_reached;
                    #[expect(
                        clippy::cast_possible_truncation,
                        clippy::cast_sign_loss,
                        reason = "non-negative age and remaining life ticks fit in u32"
                    )]
                    {
                        p_snap.elapsed_ticks = f32::from_bits(age_bits).max(0.0_f32) as u32;
                        p_snap.remaining_ticks = f32::from_bits(life_bits).max(0.0_f32) as u32;
                    }
                    if hit_ground {
                        detonations.push(PendingDetonation {
                            id: p_snap.id,
                            pos: p_snap.pos,
                            impact_px: None,
                        });
                    }
                    // T13: Expiry runs independently of ground contact; collect Stage-2 successor
                    // before retirement and step it during the same frame's new-object pass (T11).
                    if expired {
                        if stage == crate::projectile::PodStage::Launch
                            && let Some(spawn_utype) = p_snap.spawn_unit_on_impact
                        {
                            pending_pod_successors.push(PendingPodSuccessor {
                                source: p_snap.source,
                                team: p_snap.team,
                                owner: p_snap.source_owner,
                                stealth: p_snap.source_stealth,
                                spawn_unit: spawn_utype,
                                x_bits,
                                y_bits,
                                height_bits,
                                az_bits,
                                parent_aim_x,
                                parent_aim_y,
                                spread_px,
                            });
                        }
                        if !hit_ground {
                            to_remove.push(p_snap.id);
                        }
                    }
                    self.projectiles.dense_slice_mut()[idx] = p_snap;
                    continue;
                }
                let mut hit = p_snap.advance_scout_pod();
                if !hit
                    && p_snap.remaining_ticks == 0
                    && stage == crate::projectile::PodStage::Launch
                {
                    p_snap.pod_stage = Some(crate::projectile::PodStage::Terminal);
                    p_snap.spawn_seq = self.allocate_object();
                    if self.units.get(p_snap.source).is_some() {
                        let spread = self.pod_spread(p_snap.source);
                        if spread > Fixed::ZERO {
                            let (aim, phase) =
                                self.pod_target(p_snap.source, p_snap.target_pos, spread);
                            p_snap.target_pos = aim;
                            p_snap.drift_phase = phase;
                        }
                    }
                    p_snap.speed = Fixed::from_int(6);
                    p_snap.homing_turn_rate = 1638;
                    p_snap.remaining_ticks = 150;
                    p_snap.elapsed_ticks = 0;
                    hit = p_snap.advance_scout_pod();
                }
                if hit || p_snap.remaining_ticks == 0 {
                    detonations.push(PendingDetonation {
                        id: p_snap.id,
                        pos: p_snap.pos,
                        impact_px: None,
                    });
                }
                self.projectiles.dense_slice_mut()[idx] = p_snap;
                continue;
            }

            // Homing missiles steer with `homing_turn_rate` toward live
            // `target_unit`, while non-ground-targeted direct-hit ballistic shots (`splash_radius == 0`,
            // non-flame, non-pod) AND non-ground-targeted AoE flak shells (`tracks_live_target == true`)
            // pursue their live target unit directly. True ground-targeted AoE shells (artillery,
            // bomber, flame, scout-bot pod) fly ballistically to their predicted ground coordinate.
            let crate::WeaponSimProfile {
                tracks_live_target,
                auto_retarget_on_dead,
                flight_spec,
                spawn_on_expiry_weapon,
                ..
            } = self.weapon_profile_for(p_snap.weapon_id);
            if let Some((is_tg, bf_az_bits)) = self
                .get_binary_flight(p_snap.id)
                .map(|bf| (bf.target_ground, bf.az_bits))
            {
                let mut active_target_unit = p_snap.target_unit;
                let (live_target_px, contact_r_px) = if is_tg {
                    (None, 6.0_f32)
                } else {
                    let live_unit = active_target_unit.and_then(|tid| {
                        self.units
                            .get(tid)
                            .filter(|u| !u.is_embarked())
                            .and_then(|u| {
                                let pos = u.socket_world_position(
                                    p_snap.target_slot,
                                    self.profile_for(u.unit_type).max_module_slots,
                                )?;
                                Some((tid, pos))
                            })
                    });
                    let resolved = if let Some((tid, pos)) = live_unit {
                        Some((tid, pos))
                    } else if auto_retarget_on_dead && active_target_unit.is_some() {
                        if let Some((new_target, new_pos)) =
                            self.retarget_dead_projectile(&p_snap, Some(bf_az_bits))
                        {
                            active_target_unit = Some(new_target.unit);
                            p_snap.target_slot = new_target.slot;
                            Some((new_target.unit, new_pos))
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    if let Some((tid, pos)) = resolved
                        && let Some(t) = self.units.get(tid)
                    {
                        let t_prof = self.profile_for(t.unit_type);
                        let r_px = projectile_contact_radius_px(
                            t,
                            t_prof,
                            p_snap.target_slot,
                            p_snap.damage,
                        );
                        let lx = crate::pixel::pixels(pos.x)
                            + crate::pixel::pixels(p_snap.tracking_offset.x);
                        let ly = crate::pixel::pixels(pos.y)
                            + crate::pixel::pixels(p_snap.tracking_offset.y);
                        let lz = unit_vertical_height_px(t);
                        p_snap.target_unit = active_target_unit;
                        p_snap.target_pos =
                            Vec2Fx::new(crate::pixel::tiles(lx), crate::pixel::tiles(ly));
                        (Some((lx, ly, lz)), r_px)
                    } else {
                        (None, 6.0_f32)
                    }
                };
                let (
                    hit,
                    expired,
                    moved_horiz,
                    x,
                    y,
                    z,
                    az,
                    speed_px,
                    apex_reached,
                    age_bits,
                    life_bits,
                    x_bits,
                    y_bits,
                    z_bits,
                    az_bits,
                ) = {
                    let Some(bf) = self.get_binary_flight_mut(p_snap.id) else {
                        continue;
                    };
                    let prev_pos_bits = (bf.x_bits, bf.y_bits);
                    let (hit, expired) = bf.step_flight(live_target_px, contact_r_px);
                    (
                        hit,
                        expired,
                        (bf.x_bits, bf.y_bits) != prev_pos_bits,
                        f32::from_bits(bf.x_bits),
                        f32::from_bits(bf.y_bits),
                        f32::from_bits(bf.z_bits),
                        f32::from_bits(bf.az_bits),
                        f32::from_bits(bf.speed_bits),
                        bf.apex_reached,
                        bf.age_bits,
                        bf.life_bits,
                        bf.x_bits,
                        bf.y_bits,
                        bf.z_bits,
                        bf.az_bits,
                    )
                };
                let [ux, uy] = crate::pixel::direction_deg(az);
                p_snap.prev_pos = p_snap.pos;
                p_snap.pos = Vec2Fx::new(crate::pixel::tiles(x), crate::pixel::tiles(y));
                p_snap.altitude = crate::pixel::tiles(z);
                p_snap.speed = crate::pixel::fixed(speed_px * 3.0_f32);
                p_snap.vel = if moved_horiz {
                    Vec2Fx::new(
                        crate::pixel::fixed(ux * speed_px * 3.0_f32),
                        crate::pixel::fixed(uy * speed_px * 3.0_f32),
                    )
                } else {
                    Vec2Fx::ZERO
                };
                p_snap.apex_reached = apex_reached;
                #[expect(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "non-negative age and remaining life ticks fit in u32"
                )]
                {
                    p_snap.elapsed_ticks = f32::from_bits(age_bits).max(0.0_f32) as u32;
                    p_snap.remaining_ticks = f32::from_bits(life_bits).max(0.0_f32) as u32;
                }
                if hit {
                    detonations.push(PendingDetonation {
                        id: p_snap.id,
                        pos: p_snap.pos,
                        impact_px: Some((x, y)),
                    });
                }
                if expired {
                    if let Some(child_wid) = spawn_on_expiry_weapon
                        && p_snap.expiry_depth < 3
                    {
                        pending_expiry_children.push(PendingExpiryChild {
                            source: p_snap.source,
                            team: p_snap.team,
                            owner: p_snap.source_owner,
                            stealth: p_snap.source_stealth,
                            submerged: p_snap.source_submerged,
                            source_pos: p_snap.source_pos,
                            weapon_id: child_wid,
                            target_unit: p_snap.target_unit,
                            target_slot: p_snap.target_slot,
                            target_pos: p_snap.target_pos,
                            x_bits,
                            y_bits,
                            z_bits,
                            az_bits,
                            is_air_target_only: p_snap.is_air_target_only,
                            spawn_unit_on_impact: p_snap.spawn_unit_on_impact,
                            source_creation_seq: p_snap.source_creation_seq,
                            source_rng_counter: p_snap.source_rng_counter,
                            expiry_depth: p_snap.expiry_depth.saturating_add(1),
                        });
                    }
                    if !hit {
                        to_remove.push(p_snap.id);
                    }
                } else if !hit && p_snap.deflectable && p_snap.deflection_hp_centi <= 0 {
                    // IM002/LS006: Deflected projectile still ran its final contact check above.
                    to_remove.push(p_snap.id);
                }
                self.projectiles.dense_slice_mut()[idx] = p_snap;
                continue;
            }
            if let (Some(ground), Some(spec)) = (p_snap.ground_flight, flight_spec) {
                if p_snap.advance_ground(ground, spec) {
                    detonations.push(PendingDetonation {
                        id: p_snap.id,
                        pos: p_snap.pos,
                        impact_px: None,
                    });
                } else if p_snap.remaining_ticks == 0 {
                    if let Some(child_wid) = spawn_on_expiry_weapon
                        && p_snap.expiry_depth < 3
                    {
                        let az_deg = if p_snap.vel == Vec2Fx::ZERO {
                            0.0_f32
                        } else {
                            crate::pixel::bearing_degrees(
                                crate::pixel::pixels(p_snap.vel.x),
                                crate::pixel::pixels(p_snap.vel.y),
                            )
                        };
                        pending_expiry_children.push(PendingExpiryChild {
                            source: p_snap.source,
                            team: p_snap.team,
                            owner: p_snap.source_owner,
                            stealth: p_snap.source_stealth,
                            submerged: p_snap.source_submerged,
                            source_pos: p_snap.source_pos,
                            weapon_id: child_wid,
                            target_unit: p_snap.target_unit,
                            target_slot: p_snap.target_slot,
                            target_pos: p_snap.target_pos,
                            x_bits: crate::pixel::pixels(p_snap.pos.x).to_bits(),
                            y_bits: crate::pixel::pixels(p_snap.pos.y).to_bits(),
                            z_bits: crate::pixel::pixels(p_snap.altitude).to_bits(),
                            az_bits: az_deg.to_bits(),
                            is_air_target_only: p_snap.is_air_target_only,
                            spawn_unit_on_impact: p_snap.spawn_unit_on_impact,
                            source_creation_seq: p_snap.source_creation_seq,
                            source_rng_counter: p_snap.source_rng_counter,
                            expiry_depth: p_snap.expiry_depth.saturating_add(1),
                        });
                    }
                    to_remove.push(p_snap.id);
                } else if p_snap.deflectable && p_snap.deflection_hp_centi <= 0 {
                    to_remove.push(p_snap.id);
                }
                self.projectiles.dense_slice_mut()[idx] = p_snap;
                continue;
            }
            let mut desired_target_pos = p_snap.target_pos;
            let mut next_vel = p_snap.vel;
            let mut active_target_unit = p_snap.target_unit;
            let target_live = active_target_unit.and_then(|tid| {
                self.units
                    .get(tid)
                    .filter(|u| !u.is_embarked())
                    .and_then(|u| {
                        let pos = u.socket_world_position(
                            p_snap.target_slot,
                            self.profile_for(u.unit_type).max_module_slots,
                        )?;
                        Some((tid, pos))
                    })
            });
            // `autoTargetingOnDeadTarget: true` (`120 px = 6.0 t` search radius,
            // `15 px = 0.75 t` ahead): if tracked target dies mid-flight, re-acquire nearest
            // valid hostile within 6.0 tiles ahead of the projectile!
            let live_target_pos = if let Some((_, pos)) = target_live {
                Some(pos)
            } else if auto_retarget_on_dead
                && active_target_unit.is_some()
                && (p_snap.kind == ProjectileKind::Homing || tracks_live_target)
            {
                if let Some((new_target, new_pos)) = self.retarget_dead_projectile(&p_snap, None) {
                    active_target_unit = Some(new_target.unit);
                    p_snap.target_slot = new_target.slot;
                    Some(new_pos)
                } else {
                    None
                }
            } else {
                None
            };

            let battery = self
                .weapon_proto(p_snap.weapon_id)
                .map_or(Battery::Standard, Self::battery);
            if battery.linked()
                || matches!(battery, Battery::Attached { .. })
                || (matches!(battery, Battery::Accelerating { .. }) && flight_spec.is_none())
            {
                let mut target_alt = Fixed::ZERO;
                let mut contact = Fixed::from_ratio(3, 10);
                if !matches!(battery, Battery::Independent { .. })
                    && live_target_pos.is_some()
                    && let Some(t) = active_target_unit.and_then(|id| self.units.get(id))
                {
                    p_snap.target_pos = live_target_pos.unwrap_or(t.pos) + p_snap.tracking_offset;
                    p_snap.target_unit = active_target_unit;
                    target_alt = t.altitude;
                    let t_prof = self.profile_for(t.unit_type);
                    contact = crate::pixel::tiles(projectile_contact_radius_px(
                        t,
                        t_prof,
                        p_snap.target_slot,
                        p_snap.damage,
                    ));
                }
                let oscillation = if let Some(fs) = flight_spec
                    && fs.wobble_amplitude_px_bits != 0
                    && fs.wobble_period_ticks_bits != 0
                {
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "authored wobble period ticks fit cleanly in i64"
                    )]
                    let period = f32::from_bits(fs.wobble_period_ticks_bits).round() as i64;
                    let amp = crate::pixel::tiles(f32::from_bits(fs.wobble_amplitude_px_bits));
                    (period > 0).then_some((period, amp))
                } else {
                    match battery {
                        Battery::Broadside { .. } => Some((48, Fixed::from_ratio(1, 50))),
                        Battery::Twin { .. } => Some((42, Fixed::from_ratio(1, 20))),
                        _ => None,
                    }
                };
                if p_snap.advance_round(flight_spec, target_alt, contact, oscillation) {
                    detonations.push(PendingDetonation {
                        id: p_snap.id,
                        pos: p_snap.pos,
                        impact_px: None,
                    });
                } else if p_snap.remaining_ticks == 0 {
                    if let Some(child_wid) = spawn_on_expiry_weapon
                        && p_snap.expiry_depth < 3
                    {
                        let az_deg = if p_snap.vel == Vec2Fx::ZERO {
                            0.0_f32
                        } else {
                            crate::pixel::bearing_degrees(
                                crate::pixel::pixels(p_snap.vel.x),
                                crate::pixel::pixels(p_snap.vel.y),
                            )
                        };
                        pending_expiry_children.push(PendingExpiryChild {
                            source: p_snap.source,
                            team: p_snap.team,
                            owner: p_snap.source_owner,
                            stealth: p_snap.source_stealth,
                            submerged: p_snap.source_submerged,
                            source_pos: p_snap.source_pos,
                            weapon_id: child_wid,
                            target_unit: p_snap.target_unit,
                            target_slot: p_snap.target_slot,
                            target_pos: p_snap.target_pos,
                            x_bits: crate::pixel::pixels(p_snap.pos.x).to_bits(),
                            y_bits: crate::pixel::pixels(p_snap.pos.y).to_bits(),
                            z_bits: crate::pixel::pixels(p_snap.altitude).to_bits(),
                            az_bits: az_deg.to_bits(),
                            is_air_target_only: p_snap.is_air_target_only,
                            spawn_unit_on_impact: p_snap.spawn_unit_on_impact,
                            source_creation_seq: p_snap.source_creation_seq,
                            source_rng_counter: p_snap.source_rng_counter,
                            expiry_depth: p_snap.expiry_depth.saturating_add(1),
                        });
                    }
                    to_remove.push(p_snap.id);
                } else if p_snap.deflectable && p_snap.deflection_hp_centi <= 0 {
                    to_remove.push(p_snap.id);
                }
                self.projectiles.dense_slice_mut()[idx] = p_snap;
                continue;
            }

            let arc = flight_spec.filter(|spec| spec.ballistic_height != Fixed::ZERO);
            let can_move_horiz = arc.is_none_or(|spec| p_snap.can_travel(spec.delaymove_height));
            let cur_speed = p_snap.speed;

            if can_move_horiz {
                if p_snap.kind == ProjectileKind::Homing
                    && let Some(t_pos) = live_target_pos
                {
                    desired_target_pos = t_pos + p_snap.tracking_offset;
                    let desired_angle = sight_bearing(desired_target_pos - p_snap.pos);
                    let cur_angle = if next_vel == Vec2Fx::ZERO {
                        desired_angle
                    } else {
                        sight_bearing(next_vel)
                    };
                    let steered = cur_angle.step_toward(desired_angle, p_snap.homing_turn_rate);
                    next_vel = Vec2Fx::from_angle(steered).scale(cur_speed);
                } else if p_snap.kind == ProjectileKind::Ballistic
                    && (p_snap.splash_radius == Fixed::ZERO || tracks_live_target)
                    && !p_snap.is_flame
                    && p_snap.spawn_unit_on_impact.is_none()
                    && let Some(t_pos) = live_target_pos
                {
                    desired_target_pos = t_pos + p_snap.tracking_offset;
                    let dir = vec_normalized_or_zero(desired_target_pos - p_snap.pos);
                    if dir != Vec2Fx::ZERO {
                        next_vel = dir.scale(cur_speed);
                    }
                } else if flight_spec.is_some() {
                    let dir = if next_vel == Vec2Fx::ZERO {
                        vec_normalized_or_zero(desired_target_pos - p_snap.pos)
                    } else {
                        vec_normalized_or_zero(next_vel)
                    };
                    if dir != Vec2Fx::ZERO {
                        next_vel = dir.scale(cur_speed);
                    }
                }
            } else {
                if let Some(t_pos) = live_target_pos
                    && (p_snap.kind == ProjectileKind::Homing || tracks_live_target)
                {
                    desired_target_pos = t_pos + p_snap.tracking_offset;
                }
                next_vel = Vec2Fx::ZERO;
            }

            let direct_ballistic_track = p_snap.kind == ProjectileKind::Ballistic
                && (p_snap.splash_radius == Fixed::ZERO || tracks_live_target)
                && !p_snap.is_flame
                && p_snap.spawn_unit_on_impact.is_none();
            let contact_r_px = if (p_snap.kind == ProjectileKind::Homing
                || tracks_live_target
                || direct_ballistic_track)
                && live_target_pos.is_some()
                && let Some(t) = active_target_unit.and_then(|id| self.units.get(id))
            {
                let t_prof = self.profile_for(t.unit_type);
                projectile_contact_radius_px(t, t_prof, p_snap.target_slot, p_snap.damage)
            } else {
                6.0_f32
            };
            let dx =
                crate::pixel::pixels(desired_target_pos.x) - crate::pixel::pixels(p_snap.pos.x);
            let dy =
                crate::pixel::pixels(desired_target_pos.y) - crate::pixel::pixels(p_snap.pos.y);
            let pre_d_sq_px = dx * dx + dy * dy;
            let mut reached_goal_this_step = false;
            let next_pos = if can_move_horiz {
                let step_vec = next_vel.scale(SIM_DT_FX);
                let step_len = vec_length(step_vec);
                let step_px = crate::pixel::pixels(step_len);
                if pre_d_sq_px <= step_px * step_px {
                    reached_goal_this_step = true;
                    if p_snap.kind == ProjectileKind::Homing && step_px > 0.0_f32 {
                        // P2CM-036: Advance along steered heading rather than teleporting
                        // onto the target when a homing missile is still turning.
                        let clamped_len = crate::pixel::tiles(pre_d_sq_px.sqrt());
                        p_snap.pos + vec_normalized_or_zero(step_vec).scale(clamped_len)
                    } else {
                        desired_target_pos
                    }
                } else {
                    p_snap.pos + step_vec
                }
            } else {
                p_snap.pos
            };

            let vertical_contact = if let Some(spec) = arc {
                let target_height = active_target_unit
                    .and_then(|id| self.units.get(id))
                    .filter(|_| live_target_pos.is_some())
                    .map_or(Fixed::ZERO, |unit| unit.altitude);
                let distance = if next_pos == desired_target_pos {
                    Fixed::ZERO
                } else {
                    vec_distance(p_snap.pos, desired_target_pos)
                };
                let gap = target_height - p_snap.altitude;
                p_snap.advance_arc(spec, distance, target_height);
                gap.saturating_abs() < Fixed::from_ratio(3, 20)
            } else {
                let target_z_px = active_target_unit
                    .and_then(|id| self.units.get(id))
                    .filter(|_| live_target_pos.is_some())
                    .map_or(0.0_f32, unit_vertical_height_px);
                let cur_z_px = crate::pixel::pixels(p_snap.altitude);
                let z_err = target_z_px - cur_z_px;
                if z_err.abs() > 0.0_f32 {
                    let step_px = crate::pixel::pixels(cur_speed) / 60.0_f32;
                    let v_cap = if pre_d_sq_px > 0.1_f32 {
                        (z_err.abs() / pre_d_sq_px.sqrt() * step_px).min(step_px)
                    } else {
                        step_px
                    };
                    let new_z = cur_z_px + z_err.clamp(-v_cap, v_cap);
                    p_snap.altitude = crate::pixel::tiles(new_z);
                    (target_z_px - new_z).abs() < 3.0_f32
                } else {
                    true
                }
            };
            let next_speed = if let Some(fs) = flight_spec
                && fs.target_speed > Fixed::ZERO
            {
                match cur_speed.cmp(&fs.target_speed) {
                    std::cmp::Ordering::Less => cur_speed
                        .saturating_add(fs.accel_per_tick)
                        .min(fs.target_speed),
                    std::cmp::Ordering::Greater => cur_speed
                        .saturating_sub(fs.accel_per_tick)
                        .max(fs.target_speed),
                    std::cmp::Ordering::Equal => cur_speed,
                }
            } else {
                cur_speed
            };

            // CB-031: Fallback contact tests pre-travel distance (or zero when the step
            // reaches the aim point) together with vertical contact.
            let eff_d_sq_px = if reached_goal_this_step {
                0.0_f32
            } else {
                pre_d_sq_px
            };
            let hit_goal =
                can_move_horiz && vertical_contact && eff_d_sq_px < contact_r_px * contact_r_px;
            let expired = p_snap.remaining_ticks <= 1;

            if let Some(p) = self.projectiles.get_dense_mut(idx) {
                p.prev_pos = p.pos;
                p.pos = next_pos;
                p.vel = next_vel;
                p.target_pos = desired_target_pos;
                p.target_unit = active_target_unit;
                p.target_slot = p_snap.target_slot;
                p.altitude = p_snap.altitude;
                p.apex_reached = p_snap.apex_reached;
                p.speed = next_speed;
                p.advance_age();
                p.remaining_ticks = p.remaining_ticks.saturating_sub(1);
            }

            if hit_goal {
                detonations.push(PendingDetonation {
                    id: p_snap.id,
                    pos: next_pos,
                    impact_px: None,
                });
            } else if expired {
                if let Some(child_wid) = spawn_on_expiry_weapon
                    && p_snap.expiry_depth < 3
                {
                    let az_deg = if next_vel == Vec2Fx::ZERO {
                        0.0_f32
                    } else {
                        crate::pixel::bearing_degrees(
                            crate::pixel::pixels(next_vel.x),
                            crate::pixel::pixels(next_vel.y),
                        )
                    };
                    pending_expiry_children.push(PendingExpiryChild {
                        source: p_snap.source,
                        team: p_snap.team,
                        owner: p_snap.source_owner,
                        stealth: p_snap.source_stealth,
                        submerged: p_snap.source_submerged,
                        source_pos: p_snap.source_pos,
                        weapon_id: child_wid,
                        target_unit: active_target_unit,
                        target_slot: p_snap.target_slot,
                        target_pos: desired_target_pos,
                        x_bits: crate::pixel::pixels(next_pos.x).to_bits(),
                        y_bits: crate::pixel::pixels(next_pos.y).to_bits(),
                        z_bits: crate::pixel::pixels(p_snap.altitude).to_bits(),
                        az_bits: az_deg.to_bits(),
                        is_air_target_only: p_snap.is_air_target_only,
                        spawn_unit_on_impact: p_snap.spawn_unit_on_impact,
                        source_creation_seq: p_snap.source_creation_seq,
                        source_rng_counter: p_snap.source_rng_counter,
                        expiry_depth: p_snap.expiry_depth.saturating_add(1),
                    });
                }
                // `explodeOnEndOfLife` defaults to `false`, so expired
                // projectiles vanish cleanly without splashing unless they are drop pods.
                if p_snap.spawn_unit_on_impact.is_some() {
                    detonations.push(PendingDetonation {
                        id: p_snap.id,
                        pos: next_pos,
                        impact_px: None,
                    });
                } else {
                    to_remove.push(p_snap.id);
                }
            } else if p_snap.deflectable && p_snap.deflection_hp_centi <= 0 {
                to_remove.push(p_snap.id);
            }
        }

        self.scratch_proj_order = proj_order;

        // Apply continuous beam damage.
        for dmg in &deferred_damages {
            self.apply_pending_damage(dmg, events);
        }

        // Resolve strategic contacts (interceptions and nuke detonations).
        // Under ST028, resolve simultaneous nuke ground contact and anti-nuke interception
        // in `spawn_seq` order; on contact, run the interceptor's initial blast pass
        // centered on the interceptor's post-step coordinates (`CB-030`).
        if !anti_nuke_hits.is_empty() {
            let mut intercept_pairs: Vec<(u64, AntiNukeHit)> = anti_nuke_hits
                .into_iter()
                .map(|hit| {
                    let seq = self
                        .projectiles
                        .get(hit.anti_id)
                        .map_or(u64::MAX, |p| p.spawn_seq);
                    (seq, hit)
                })
                .collect();
            intercept_pairs.sort_by_key(|(seq, _)| *seq);
            let earlier_detonated_nukes: Vec<(ProjectileId, u64)> = detonations
                .iter()
                .filter_map(|d| {
                    let p = self.projectiles.get(d.id)?;
                    (p.kind == ProjectileKind::Nuke).then_some((d.id, p.spawn_seq))
                })
                .collect();
            for (
                anti_seq,
                AntiNukeHit {
                    anti_id,
                    launcher_id,
                    nuke_id,
                    pos,
                    anti_px: (ax_px, ay_px, az_px),
                },
            ) in intercept_pairs
            {
                let nuke_already_detonated = earlier_detonated_nukes
                    .iter()
                    .any(|&(nid, nseq)| nid == nuke_id && nseq < anti_seq);
                let anti_snap = self.projectiles.remove(anti_id);
                if nuke_already_detonated {
                    continue;
                }
                let launcher_team = self.units.get(launcher_id).map(|u| u.team);
                if self.projectiles.remove(nuke_id).is_some() {
                    events.intercepts.push(InterceptEvent {
                        interceptor: launcher_id,
                        projectile: nuke_id,
                        projectile_kind: ProjectileKind::Nuke,
                        pos,
                    });
                    self.emit_visual_effect(
                        VisualEffectKind::Explosion {
                            pos,
                            radius: Fixed::from_ratio(9, 2),
                            tier: ExplosionTier::AntiNukeIntercept,
                        },
                        24,
                        launcher_team,
                        false,
                        events,
                    );
                    if let Some(anti_proj) = anti_snap {
                        self.apply_interceptor_contact(
                            &anti_proj,
                            pos,
                            (ax_px, ay_px, az_px),
                            events,
                        );
                    }
                }
            }
        }

        for (team, viewer_player, rev_pos) in descent_fog_reveals {
            self.fog.add_temp_area_reveal_for_viewer(
                team,
                viewer_player,
                rev_pos,
                15,
                360,
                self.tick,
            );
            self.fog_dirty = true;
        }

        for &pid in &to_remove {
            let _ = self.projectiles.remove(pid);
        }

        // Resolve impacts & AoE splash falloff.
        for &PendingDetonation {
            id: pid,
            pos: impact_pos,
            impact_px,
        } in &detonations
        {
            let Some(proj) = self.projectiles.get_mut(pid) else {
                continue;
            };
            // Keep the spent warhead at ground zero for the expanding wave.
            if proj.kind == ProjectileKind::Nuke {
                proj.vel = Vec2Fx::ZERO;
                proj.altitude = Fixed::ZERO;
                proj.prev_pos = impact_pos;
                let reveal_fog = proj.strategic_flight.as_mut().is_none_or(|sf| {
                    let need = !sf.fog_reveal_triggered;
                    sf.fog_reveal_triggered = true;
                    need
                });
                let (team, source, owner, radius, damage) = (
                    proj.team,
                    proj.source,
                    proj.source_owner,
                    proj.splash_radius,
                    proj.splash_damage.unwrap_or(proj.damage),
                );
                self.trigger_nuke_detonation(
                    team,
                    Some(source),
                    owner,
                    impact_pos,
                    radius,
                    damage,
                    reveal_fog,
                    events,
                );
                if let (Some(wave), Some(spent)) =
                    (self.active_nuke_waves.last(), self.projectiles.get_mut(pid))
                    && let Some(flight) = &mut spent.strategic_flight
                {
                    flight.expansion_ticks = wave.duration_ticks.saturating_sub(1);
                }
                continue;
            }
            let Some(proj) = self.projectiles.remove(pid) else {
                continue;
            };
            // Spawn-on-impact pods (e.g. Nautilus ballistic pod spawning playable `robot_crab`).
            // T18: Resolve live source owner (never alliance total) and enforce per-entry excess caps
            // `w <= cap + 300 && s <= cap + 25000`, updating owner counts after each spawn.
            if let Some(spawn_utype) = proj.spawn_unit_on_impact {
                self.spawn_pod_impact_unit(&proj, spawn_utype, impact_pos, events);
            }
            if proj.damage <= 0 && proj.splash_damage.is_none_or(|s| s <= 0) {
                continue;
            }

            // G23: Flame weapons use ordinary center-based area splash at actual impact.
            if proj.splash_radius > Fixed::ZERO {
                self.emit_visual_effect(
                    VisualEffectKind::Explosion {
                        pos: impact_pos,
                        radius: proj.splash_radius,
                        tier: ExplosionTier::Medium,
                    },
                    16,
                    Some(proj.team),
                    false,
                    events,
                );
                if let Some(area_dmg) = proj.splash_damage {
                    // Hybrid direct + area weapon: direct hit applies `proj.damage` to target,
                    // then splash applies RW falloff with `area_dmg`!
                    if proj.damage > 0
                        && let Some(tid) = proj.target_unit
                        && self.units.get(tid).is_some_and(|u| {
                            !u.is_embarked()
                                // CB-006: Once contact triggers, direct damage applies without
                                // a secondary center-distance whiff guard on large shielded units.
                                && u.socket_world_position(
                                    proj.target_slot,
                                    self.profile_for(u.unit_type).max_module_slots,
                                )
                                .is_some()
                        })
                    {
                        self.apply_damage_full_with_team(
                            CombatTarget {
                                unit: tid,
                                slot: proj.target_slot,
                            },
                            Some(proj.source),
                            Some(proj.team),
                            Some(proj.weapon_id),
                            proj.damage,
                            proj.shield_pierce_pct,
                            proj.building_damage_mult_pct,
                            proj.shield_damage_mult_pct,
                            proj.shield_defection_mult_pct,
                            proj.armour_ignore_amount,
                            events,
                        );
                    }
                    if area_dmg > 0 {
                        self.apply_splash_damage_px(
                            &proj,
                            area_dmg,
                            impact_pos,
                            impact_px,
                            &mut splash_hits,
                            events,
                        );
                    }
                } else {
                    self.apply_splash_damage_px(
                        &proj,
                        proj.damage,
                        impact_pos,
                        impact_px,
                        &mut splash_hits,
                        events,
                    );
                }
            } else if let Some(tid) = proj.target_unit
                && self.units.get(tid).is_some_and(|u| {
                    !u.is_embarked()
                        // CB-006: Apply direct hit cleanly without secondary whiff guard.
                        && u.socket_world_position(
                            proj.target_slot,
                            self.profile_for(u.unit_type).max_module_slots,
                        )
                        .is_some()
                })
            {
                self.emit_visual_effect(
                    VisualEffectKind::Explosion {
                        pos: impact_pos,
                        radius: Fixed::ONE,
                        tier: ExplosionTier::Small,
                    },
                    10,
                    Some(proj.team),
                    false,
                    events,
                );
                self.apply_damage_full_with_team(
                    CombatTarget {
                        unit: tid,
                        slot: proj.target_slot,
                    },
                    Some(proj.source),
                    Some(proj.team),
                    Some(proj.weapon_id),
                    proj.damage,
                    proj.shield_pierce_pct,
                    proj.building_damage_mult_pct,
                    proj.shield_damage_mult_pct,
                    proj.shield_defection_mult_pct,
                    proj.armour_ignore_amount,
                    events,
                );
            }
        }

        // T11/T13: Spawn fresh Stage-2 successors emitted by expiring Stage-1 pods and run their
        // first update immediately in the same frame's new-object pass.
        for succ in pending_pod_successors {
            let Some(parent) = self.pod_source(succ.source) else {
                continue;
            };
            let phase = self.draw_pod_wobble_phase(succ.source);
            let (aim_x, aim_y) = self.draw_pod_spread_aim(
                succ.source,
                succ.parent_aim_x,
                succ.parent_aim_y,
                succ.spread_px,
            );
            let pf = crate::projectile::PodFlightState {
                x_bits: succ.x_bits,
                y_bits: succ.y_bits,
                height_bits: succ.height_bits,
                az_bits: succ.az_bits,
                speed_bits: 2.0_f32.to_bits(),
                life_bits: 150.0_f32.to_bits(),
                age_bits: 0.0_f32.to_bits(),
                aim_x_bits: aim_x.to_bits(),
                aim_y_bits: aim_y.to_bits(),
                wobble_phase_bits: phase.to_bits(),
                turn_rate_bits: 9.0_f32.to_bits(),
                near_turn_rate_bits: (-1.0_f32).to_bits(),
                max_speed_bits: 6.0_f32.to_bits(),
                accel_bits: 0.05_f32.to_bits(),
                ballistic_delay_bits: 20.0_f32.to_bits(),
                ballistic_apex_bits: 50.0_f32.to_bits(),
                spread_px_bits: succ.spread_px.to_bits(),
                apex_reached: false,
            };
            let Some(new_id) = self.insert_pod_stage_projectile(
                succ.source,
                succ.team,
                succ.owner,
                succ.stealth,
                parent.pos,
                succ.spawn_unit,
                crate::projectile::PodStage::Terminal,
                pf,
            ) else {
                continue;
            };
            // First update in the same frame's new-object pass (`T11`).
            let step_outcome = self
                .pod_flights
                .get_mut(new_id.index as usize)
                .and_then(|slot| slot.as_mut())
                .filter(|(stored, _)| *stored == new_id)
                .and_then(|(_, pf_now)| {
                    let p = self.projectiles.get_mut(new_id)?;
                    let (hit_ground, expired) = pf_now.step_pod();
                    let x = f32::from_bits(pf_now.x_bits);
                    let y = f32::from_bits(pf_now.y_bits);
                    let h = f32::from_bits(pf_now.height_bits);
                    let az = f32::from_bits(pf_now.az_bits);
                    let speed_px = f32::from_bits(pf_now.speed_bits);
                    let apex_reached = pf_now.apex_reached;
                    let age_bits = pf_now.age_bits;
                    let life_bits = pf_now.life_bits;
                    let [ux, uy] = crate::pixel::direction_deg(az);
                    p.prev_pos = p.pos;
                    p.pos = Vec2Fx::new(crate::pixel::tiles(x), crate::pixel::tiles(y));
                    p.altitude = crate::pixel::tiles(h);
                    p.speed = crate::pixel::fixed(speed_px * 3.0_f32);
                    p.vel = Vec2Fx::new(
                        crate::pixel::fixed(ux * speed_px * 3.0_f32),
                        crate::pixel::fixed(uy * speed_px * 3.0_f32),
                    );
                    p.apex_reached = apex_reached;
                    #[expect(
                        clippy::cast_possible_truncation,
                        clippy::cast_sign_loss,
                        reason = "non-negative age and remaining life ticks fit in u32"
                    )]
                    {
                        p.elapsed_ticks = f32::from_bits(age_bits).max(0.0_f32) as u32;
                        p.remaining_ticks = f32::from_bits(life_bits).max(0.0_f32) as u32;
                    }
                    Some((hit_ground, expired, p.pos))
                });
            if let Some((hit_ground, expired, impact_pos)) = step_outcome {
                if hit_ground {
                    if let Some(proj) = self.projectiles.remove(new_id) {
                        self.spawn_pod_impact_unit(&proj, succ.spawn_unit, impact_pos, events);
                    }
                } else if expired {
                    let _ = self.projectiles.remove(new_id);
                }
            }
        }
        // G36/CB-028: Spawn stage-2 expiry children from parent current XYZ/az with fresh speed,
        // wobble phase, life and age, inheriting target without drawing new mount aim offset, and
        // execute their first flight step with full retargeting, splash, pod-spawn, and chained
        // expiry parity.
        let mut expiry_queue = std::collections::VecDeque::from(pending_expiry_children);
        while let Some(child) = expiry_queue.pop_front() {
            let Some((c_damage, c_kind, c_speed, c_splash)) = self
                .weapon_proto(child.weapon_id)
                .map(|w| (w.damage, w.kind, w.projectile_speed, w.splash_radius))
            else {
                continue;
            };
            let cw = self.weapon_profile_for(child.weapon_id);
            let fs = cw.flight_spec.unwrap_or_default();
            let init_speed = if cw.flight_spec.is_some() {
                fs.initial_speed.max(Fixed::ZERO)
            } else {
                c_speed.max(Fixed::ONE)
            };
            let life = if cw.flight_spec.is_some() {
                fs.life_ticks
            } else {
                300
            };
            let mut child_rng_counter = child.source_rng_counter;
            let wobble_phase = self.draw_pod_wobble_phase_with_fallback(
                child.source,
                child.source_creation_seq,
                &mut child_rng_counter,
                child.source_pos,
            );
            let mut stream = if let Some(u) = self.units.get(child.source) {
                WeaponDraw::new(self, u)
            } else {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "the weapon stream wraps each tick and match seed at 32 bits"
                )]
                WeaponDraw {
                    seed: self.seed as i32,
                    frame: (self.tick.0 as i32).wrapping_add(1),
                    id: i64::from(child.source_creation_seq),
                    pos: child.source_pos,
                    counter: child_rng_counter,
                    aim_spread: None,
                }
            };
            let spawn_seq = self.allocate_object();
            let cx = f32::from_bits(child.x_bits);
            let cy = f32::from_bits(child.y_bits);
            let cz = f32::from_bits(child.z_bits);
            let c_pos = Vec2Fx::new(crate::pixel::tiles(cx), crate::pixel::tiles(cy));
            let c_alt = crate::pixel::tiles(cz);
            let mut speed_px = crate::pixel::pixels(init_speed) / 60.0_f32;
            if cw.speed_spread > Fixed::ZERO {
                #[expect(
                    clippy::cast_possible_truncation,
                    clippy::cast_precision_loss,
                    reason = "bounded centi-pixel speed spread matches scatter stream"
                )]
                let delta = {
                    let bound =
                        (cw.speed_spread.to_raw() as f32 * (100.0 / Fixed::SCALE as f32)) as i32;
                    stream.draw(-bound, bound, 1) as f32 / 100.0_f32
                };
                speed_px = (speed_px + delta).max(0.0_f32);
            }
            let max_speed_px = crate::pixel::pixels(fs.target_speed) / 60.0_f32;
            let accel_px = crate::pixel::pixels(fs.accel_per_tick) / 60.0_f32;
            let delay_h_px = crate::pixel::pixels(fs.delaymove_height);
            let apex_px = crate::pixel::pixels(fs.ballistic_height);
            let d_r = fs.descent_radius.map_or(20.0_f32, crate::pixel::pixels);
            let fixed_arc = fs.fixed_arc_rate_px_bits.map_or(-1.0_f32, f32::from_bits);
            let turn_deg = fs.turn_rate_deg_bits.map_or(-1.0_f32, f32::from_bits);
            let near_deg = fs.turn_when_near_deg_bits.map_or(-1.0_f32, f32::from_bits);
            let [ux0, uy0] = crate::pixel::direction_deg(f32::from_bits(child.az_bits));
            let init_vel = Vec2Fx::new(
                crate::pixel::fixed(ux0 * speed_px * 3.0_f32),
                crate::pixel::fixed(uy0 * speed_px * 3.0_f32),
            );
            // Ground-targeted expiry children clear `target_unit`/`target_slot` so they use
            // `6.0 px` ground contact and never deal spurious direct damage to the parent's
            // target, while applying `target_ground_spread_px` scatter with counter feedback.
            let mut child_target_unit = if fs.target_ground {
                None
            } else {
                child.target_unit
            };
            let mut child_target_slot = if fs.target_ground {
                None
            } else {
                child.target_slot
            };
            let mut child_target_pos = child.target_pos;
            if fs.target_ground && cw.target_ground_spread_px > Fixed::ZERO {
                #[expect(
                    clippy::cast_possible_truncation,
                    clippy::cast_precision_loss,
                    reason = "bounded centi-pixel ground spread and single-precision pixel feedback match scatter stream"
                )]
                let mut scatter_axis = |axis: Fixed, salt: i32| {
                    let bound = (cw.target_ground_spread_px.to_raw() as f32
                        * (100.0 / Fixed::SCALE as f32)) as i32;
                    let offset = stream.draw(-bound, bound, salt);
                    let impact_px =
                        axis.to_raw() as f32 * (20.0 / Fixed::SCALE as f32) + offset as f32 / 100.0;
                    stream.counter = (stream.counter as f32 + impact_px) as i32;
                    axis.saturating_add(Fixed::from_ratio(i64::from(offset), 2000))
                };
                let x = scatter_axis(child_target_pos.x, 2);
                let y = scatter_axis(child_target_pos.y, 3);
                child_target_pos = Vec2Fx::new(x, y);
                if let Some(u) = self.units.get_mut(child.source) {
                    u.rng_counter = stream.counter;
                }
            }
            child_rng_counter = stream.counter;
            let Some(new_id) = self.projectiles.insert_with(|id| ProjectileState {
                id,
                strategic_flight: None,
                ground_flight: None,
                tracking_offset: Vec2Fx::ZERO,
                beam: None,
                spawn_seq,
                weapon_id: child.weapon_id,
                kind: c_kind,
                team: child.team,
                source: child.source,
                source_owner: child.owner,
                source_stealth: child.stealth,
                source_submerged: child.submerged,
                source_pos: child.source_pos,
                target_unit: child_target_unit,
                target_slot: child_target_slot,
                target_nuke: None,
                pos: c_pos,
                prev_pos: c_pos,
                origin_pos: c_pos,
                vel: init_vel,
                target_pos: child_target_pos,
                speed: crate::pixel::fixed(speed_px * 3.0_f32),
                damage: c_damage,
                splash_radius: c_splash,
                shield_pierce_pct: cw.shield_pierce_pct,
                building_damage_mult_pct: cw.building_damage_mult_pct,
                shield_damage_mult_pct: cw.shield_damage_mult_pct,
                deflectable: cw.deflectable && cw.deflection_cost > 0,
                elapsed_ticks: 0,
                deflection_hp_centi: i32::from(cw.deflection_cost).saturating_mul(100),
                shield_defection_mult_pct: cw.shield_defection_mult_pct,
                armour_ignore_amount: cw.armour_ignore_amount,
                area_damage_no_falloff: cw.area_damage_no_falloff,
                splash_damage: cw.splash_damage,
                spawn_unit_on_impact: child.spawn_unit_on_impact,
                apex_reached: false,
                drift_phase: None,
                pod_stage: None,
                hits_submerged: cw.hits_submerged,
                splash_hits_all_domains: cw.splash_hits_all_domains,
                is_flame: cw.is_flame,
                homing_turn_rate: fs.turn_rate_per_tick.unwrap_or(cw.homing_turn_rate),
                remaining_ticks: life,
                is_air_target_only: child.is_air_target_only,
                altitude: c_alt,
                friendly_fire: cw.friendly_fire,
                source_creation_seq: child.source_creation_seq,
                source_rng_counter: child_rng_counter,
                expiry_depth: child.expiry_depth,
                weapon_authored: true,
            }) else {
                continue;
            };
            #[expect(
                clippy::cast_precision_loss,
                reason = "projectile lifetime ticks fit exactly in binary32"
            )]
            let life_f32 = life as f32;
            let (mut live_px, mut contact_r_px) = if let Some(tid) = child_target_unit
                && let Some(t) = self.units.get(tid)
                && !t.is_embarked()
                && let Some(tpos) = t.socket_world_position(
                    child_target_slot,
                    self.profile_for(t.unit_type).max_module_slots,
                ) {
                let t_prof = self.profile_for(t.unit_type);
                (
                    Some((
                        crate::pixel::pixels(tpos.x),
                        crate::pixel::pixels(tpos.y),
                        unit_vertical_height_px(t),
                    )),
                    projectile_contact_radius_px(t, t_prof, child_target_slot, c_damage),
                )
            } else {
                (None, 6.0_f32)
            };
            if live_px.is_none()
                && cw.auto_retarget_on_dead
                && child_target_unit.is_some()
                && !fs.target_ground
                && let Some(p_snap) = self.projectiles.get(new_id).cloned()
                && let Some((new_target, new_pos)) =
                    self.retarget_dead_projectile(&p_snap, Some(child.az_bits))
                && let Some(t) = self.units.get(new_target.unit)
            {
                let t_prof = self.profile_for(t.unit_type);
                child_target_unit = Some(new_target.unit);
                child_target_slot = new_target.slot;
                child_target_pos = new_pos;
                live_px = Some((
                    crate::pixel::pixels(new_pos.x),
                    crate::pixel::pixels(new_pos.y),
                    unit_vertical_height_px(t),
                ));
                contact_r_px = projectile_contact_radius_px(t, t_prof, new_target.slot, c_damage);
                if let Some(p) = self.projectiles.get_mut(new_id) {
                    p.target_unit = Some(new_target.unit);
                    p.target_slot = new_target.slot;
                    p.target_pos = new_pos;
                }
            }
            let init_aim_z = live_px.map_or(0.0_f32, |(_, _, lz)| lz);
            let mut bf = crate::projectile::BinaryFlightState {
                x_bits: child.x_bits,
                y_bits: child.y_bits,
                z_bits: child.z_bits,
                w_bits: crate::pixel::scalar(fs.vertical_speed_px).to_bits(),
                az_bits: child.az_bits,
                speed_bits: speed_px.to_bits(),
                max_speed_bits: max_speed_px.to_bits(),
                accel_bits: accel_px.to_bits(),
                aim_x_bits: crate::pixel::pixels(child_target_pos.x).to_bits(),
                aim_y_bits: crate::pixel::pixels(child_target_pos.y).to_bits(),
                aim_z_bits: init_aim_z.to_bits(),
                life_bits: life_f32.to_bits(),
                age_bits: 0.0_f32.to_bits(),
                turn_rate_bits: turn_deg.to_bits(),
                near_turn_rate_bits: near_deg.to_bits(),
                delay_height_bits: delay_h_px.to_bits(),
                apex_bits: apex_px.to_bits(),
                has_arc: fs.ballistic_height != Fixed::ZERO,
                descent_radius_sq_bits: (d_r * d_r).to_bits(),
                fixed_arc_rate_bits: fixed_arc.to_bits(),
                gravity_bits: crate::pixel::scalar(fs.gravity_px).to_bits(),
                true_gravity_bits: fs.true_gravity_px_bits,
                wobble_amp_bits: fs.wobble_amplitude_px_bits,
                wobble_period_bits: fs.wobble_period_ticks_bits,
                wobble_phase_bits: wobble_phase.to_bits(),
                apex_reached: false,
                target_ground: fs.target_ground,
            };
            let (hit, expired) = bf.step_flight(live_px, contact_r_px);
            let nx = f32::from_bits(bf.x_bits);
            let ny = f32::from_bits(bf.y_bits);
            let nz = f32::from_bits(bf.z_bits);
            let naz = f32::from_bits(bf.az_bits);
            let nsp = f32::from_bits(bf.speed_bits);
            let [ux, uy] = crate::pixel::direction_deg(naz);
            let impact_pos = Vec2Fx::new(crate::pixel::tiles(nx), crate::pixel::tiles(ny));
            if let Some(p) = self.projectiles.get_mut(new_id) {
                p.prev_pos = p.pos;
                p.pos = impact_pos;
                p.altitude = crate::pixel::tiles(nz);
                p.speed = crate::pixel::fixed(nsp * 3.0_f32);
                p.vel = Vec2Fx::new(
                    crate::pixel::fixed(ux * nsp * 3.0_f32),
                    crate::pixel::fixed(uy * nsp * 3.0_f32),
                );
                p.apex_reached = bf.apex_reached;
                #[expect(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "non-negative age and remaining life ticks fit in u32"
                )]
                {
                    p.elapsed_ticks = f32::from_bits(bf.age_bits).max(0.0_f32) as u32;
                    p.remaining_ticks = f32::from_bits(bf.life_bits).max(0.0_f32) as u32;
                }
            }
            if expired
                && child.expiry_depth < 3
                && let Some(next_wid) = cw.spawn_on_expiry_weapon
            {
                expiry_queue.push_back(PendingExpiryChild {
                    source: child.source,
                    team: child.team,
                    owner: child.owner,
                    stealth: child.stealth,
                    submerged: child.submerged,
                    source_pos: child.source_pos,
                    weapon_id: next_wid,
                    target_unit: child_target_unit,
                    target_slot: child_target_slot,
                    target_pos: child_target_pos,
                    x_bits: bf.x_bits,
                    y_bits: bf.y_bits,
                    z_bits: bf.z_bits,
                    az_bits: bf.az_bits,
                    is_air_target_only: child.is_air_target_only,
                    spawn_unit_on_impact: child.spawn_unit_on_impact,
                    source_creation_seq: child.source_creation_seq,
                    source_rng_counter: child_rng_counter,
                    expiry_depth: child.expiry_depth.saturating_add(1),
                });
            }
            if hit {
                if let Some(proj) = self.projectiles.remove(new_id) {
                    if let Some(spawn_utype) = proj.spawn_unit_on_impact {
                        self.spawn_pod_impact_unit(&proj, spawn_utype, impact_pos, events);
                    }
                    if proj.splash_radius > Fixed::ZERO {
                        self.emit_visual_effect(
                            VisualEffectKind::Explosion {
                                pos: impact_pos,
                                radius: proj.splash_radius,
                                tier: if proj.splash_radius >= Fixed::from_int(3) {
                                    ExplosionTier::Large
                                } else {
                                    ExplosionTier::Medium
                                },
                            },
                            16,
                            Some(proj.team),
                            false,
                            events,
                        );
                    }
                    if proj.splash_radius > Fixed::ZERO {
                        if let Some(area_dmg) = proj.splash_damage {
                            if let Some(tid) = proj.target_unit
                                && proj.damage > 0
                                && self.units.get(tid).is_some_and(|u| {
                                    !u.is_embarked()
                                        && u.socket_world_position(
                                            proj.target_slot,
                                            self.profile_for(u.unit_type).max_module_slots,
                                        )
                                        .is_some()
                                })
                            {
                                self.apply_damage_full_with_team(
                                    CombatTarget {
                                        unit: tid,
                                        slot: proj.target_slot,
                                    },
                                    Some(proj.source),
                                    Some(proj.team),
                                    Some(proj.weapon_id),
                                    proj.damage,
                                    proj.shield_pierce_pct,
                                    proj.building_damage_mult_pct,
                                    proj.shield_damage_mult_pct,
                                    proj.shield_defection_mult_pct,
                                    proj.armour_ignore_amount,
                                    events,
                                );
                            }
                            if area_dmg > 0 {
                                self.apply_splash_damage_px(
                                    &proj,
                                    area_dmg,
                                    impact_pos,
                                    Some((nx, ny)),
                                    &mut splash_hits,
                                    events,
                                );
                            }
                        } else {
                            self.apply_splash_damage_px(
                                &proj,
                                proj.damage,
                                impact_pos,
                                Some((nx, ny)),
                                &mut splash_hits,
                                events,
                            );
                        }
                    } else if let Some(tid) = proj.target_unit
                        && self.units.get(tid).is_some_and(|u| {
                            !u.is_embarked()
                                && u.socket_world_position(
                                    proj.target_slot,
                                    self.profile_for(u.unit_type).max_module_slots,
                                )
                                .is_some()
                        })
                    {
                        self.apply_damage_full_with_team(
                            CombatTarget {
                                unit: tid,
                                slot: proj.target_slot,
                            },
                            Some(proj.source),
                            Some(proj.team),
                            Some(proj.weapon_id),
                            proj.damage,
                            proj.shield_pierce_pct,
                            proj.building_damage_mult_pct,
                            proj.shield_damage_mult_pct,
                            proj.shield_defection_mult_pct,
                            proj.armour_ignore_amount,
                            events,
                        );
                    }
                }
            } else if expired {
                let _ = self.projectiles.remove(new_id);
            } else {
                self.insert_binary_flight(new_id, bf);
            }
        }
        if !self.pod_flights.is_empty() {
            self.prune_dead_pod_flights();
        }
        self.retired_pod_sources.retain(|source, _| {
            self.pod_flights.iter().flatten().any(|(id, _)| {
                self.projectiles.get(*id).is_some_and(|p| {
                    p.source == *source && p.pod_stage == Some(crate::projectile::PodStage::Launch)
                })
            })
        });
        if !self.binary_flights.is_empty() {
            self.prune_dead_binary_flights();
        }
        self.tick_scratch.splash_hits = splash_hits;
        self.tick_scratch.proj_deferred_damages = deferred_damages;
        self.tick_scratch.proj_detonations = detonations;
        self.tick_scratch.proj_to_remove = to_remove;
    }

    /// Spawns a pod's impact payload unit on its owner player, enforcing `T18` per-owner
    /// excess caps (`w <= cap + 300 && s <= cap + 25000`) independently of allied unit counts.
    fn spawn_pod_impact_unit(
        &mut self,
        proj: &ProjectileState,
        spawn_utype: rw_types::UnitTypeId,
        impact_pos: Vec2Fx,
        events: &mut TickEvents,
    ) {
        let (pod_team, pod_owner) = if let Some(src) = self.units.get(proj.source) {
            (src.team, src.owner)
        } else {
            (
                proj.team,
                proj.source_owner
                    .unwrap_or_else(|| self.default_owner_for_team(proj.team)),
            )
        };
        if self.has_surrendered(pod_owner) {
            return;
        }
        let unit_cap = self.config.unit_cap_per_team;
        let within_cap = unit_cap == 0 || {
            let mut w_count = 0_u32;
            let mut s_count = 0_u32;
            for u in self.units.dense_slice() {
                if u.owner == pod_owner {
                    s_count = s_count.saturating_add(1);
                    if self.unit_counts_toward_cap(u) {
                        w_count = w_count.saturating_add(1);
                    }
                    for q in &u.production_queue {
                        if !q.is_upgrade {
                            s_count = s_count.saturating_add(1);
                            let q_struct = self.profile_for(q.unit_type).is_structure;
                            if !q_struct {
                                w_count = w_count.saturating_add(1);
                            }
                        }
                    }
                }
            }
            w_count <= unit_cap.saturating_add(300) && s_count <= unit_cap.saturating_add(25_000)
        };
        if !within_cap {
            return;
        }
        let dom = self
            .registry
            .unit(spawn_utype)
            .map_or(MoveDomain::Amphibious, |u| u.move_domain);
        let over_cliff = self.profile_for(spawn_utype).over_cliff;
        let land_pos = if self.is_pos_passable_ext(impact_pos, dom, over_cliff) {
            impact_pos
        } else {
            self.find_nearest_passable_pos_near_ext(impact_pos, impact_pos, dom, over_cliff, 6)
                .unwrap_or(impact_pos)
        };
        let pod_az_bits = self.get_pod_flight(proj.id).map(|pf| pf.az_bits);
        if let Some(spawned_id) = self.spawn_unit_internal_owned(
            pod_team,
            pod_owner,
            spawn_utype,
            land_pos,
            false,
            events,
        ) && let Some(az_bits) = pod_az_bits
            && let Some(u) = self.units.get_mut(spawned_id)
        {
            u.heading = crate::pixel::heading_bin(f32::from_bits(az_bits));
        }
    }

    /// Unified dead-target projectile retargeting (`RT004`–`RT006`, `CB-029`): projects authored
    /// lead (default `15 px`) along live bearing `az`, respects shooter stance and water-contact
    /// rules, enumerates Modular Spider mounts, and prefers `primary_target` before `AttackTarget`.
    #[expect(
        clippy::too_many_lines,
        reason = "unified dead-target retargeting checks stance, water-contact, fog, and modular mounts in one pass"
    )]
    fn retarget_dead_projectile(
        &self,
        p_snap: &ProjectileState,
        az_bits: Option<u32>,
    ) -> Option<(CombatTarget, Vec2Fx)> {
        let w_prof = self.weapon_profile_for(p_snap.weapon_id);
        let w_proto = self.weapon_proto(p_snap.weapon_id);
        let lead_px = if w_prof.retarget_lead_px_bits == 0 {
            15.0_f32
        } else {
            f32::from_bits(w_prof.retarget_lead_px_bits)
        };
        let search_r_px = if w_prof.retarget_radius_px_bits == 0 {
            120.0_f32
        } else {
            f32::from_bits(w_prof.retarget_radius_px_bits)
        };
        let forward = if let Some(bits) = az_bits {
            let [ux, uy] = crate::pixel::direction_deg(f32::from_bits(bits));
            Vec2Fx::new(crate::pixel::fixed(ux), crate::pixel::fixed(uy))
        } else {
            vec_normalized_or_zero(p_snap.vel)
        };
        let search_center = p_snap.pos + forward.scale(crate::pixel::tiles(lead_px));
        let search_r = crate::pixel::tiles(search_r_px);
        let search_r_sq_px = search_r_px * search_r_px;
        let center_px = (
            crate::pixel::pixels(search_center.x),
            crate::pixel::pixels(search_center.y),
        );
        let source_unit = self.units.get(p_snap.source);
        if source_unit.is_some_and(|u| !Self::stance_allows_combat(u.stance)) {
            return None;
        }
        let live_team = source_unit.map_or(p_snap.team, |u| u.team);
        // CB-029/P2CM-007: Prefer active `primary_target` (+ slot) before `AttackTarget`/`AttackAttachment`.
        let preferred_target = source_unit.and_then(|u| {
            u.primary_target
                .map(|id| CombatTarget {
                    unit: id,
                    slot: u.primary_target_slot,
                })
                .or(match u.order {
                    UnitOrder::AttackTarget { target } => Some(CombatTarget::from(target)),
                    UnitOrder::AttackAttachment { target, slot, .. } => Some(CombatTarget {
                        unit: target,
                        slot: Some(slot),
                    }),
                    _ => None,
                })
        });
        let source_not_water = source_unit.is_none_or(|u| {
            let u_prof = self.profile_for(u.unit_type);
            u_prof
                .turrets
                .iter()
                .find(|ts| ts.weapon_id == p_snap.weapon_id)
                .and_then(|ts| ts.can_attack_not_touching_water)
                .unwrap_or(u_prof.can_attack_not_touching_water)
        });
        let weapon_domains = w_proto.map(|w| w.can_target_domains.as_slice());
        let mut best_retarget: Option<(bool, u128, CombatTarget, Vec2Fx)> = None;
        let mut consider_retarget =
            |cand_u: &crate::UnitState, cand_target: CombatTarget, cand_pos: Vec2Fx| {
                if !Self::are_teams_hostile(live_team, cand_u.team) || cand_u.is_embarked() {
                    return;
                }
                if let Some(wp) = w_proto {
                    if !self.can_weapon_engage_unit(
                        p_snap.source_submerged,
                        source_not_water,
                        cand_u,
                        cand_pos,
                        wp,
                        w_prof,
                    ) {
                        return;
                    }
                } else {
                    let cand_sub =
                        self.live_combat_layer(cand_u) == crate::specs::CombatLayer::Underwater;
                    if cand_sub && !p_snap.hits_submerged {
                        return;
                    }
                    if !cand_sub {
                        let cand_domain = self.combat_domain(cand_u);
                        if let Some(domains) = weapon_domains
                            && !domains.contains(&cand_domain)
                        {
                            return;
                        }
                    }
                }
                let dx = crate::pixel::pixels(cand_pos.x) - center_px.0;
                let dy = crate::pixel::pixels(cand_pos.y) - center_px.1;
                if dx * dx + dy * dy >= search_r_sq_px {
                    return;
                }
                if cand_u.is_stealth {
                    let tile = self.map.world_to_tile(cand_pos);
                    if !self.fog.is_explicit_reveal_all(live_team)
                        && !self.fog.is_tile_stealth_detected(live_team, tile)
                    {
                        return;
                    }
                }
                let is_preferred = preferred_target == Some(cand_target);
                let d_sq = search_center.distance_sq_raw(cand_pos);
                let rank = (!is_preferred, d_sq, cand_target);
                if best_retarget.is_none_or(|(bp, bd, bid, _)| rank < (!bp, bd, bid)) {
                    best_retarget = Some((is_preferred, d_sq, cand_target, cand_pos));
                }
            };
        let query_r = search_r.saturating_add(Fixed::TWO);
        self.spatial
            .for_each_in_radius(search_center, query_r, |node| {
                let Some(cand_u) = self.units.get(node.unit_id) else {
                    return;
                };
                consider_retarget(cand_u, CombatTarget::from(cand_u.id), node.pos);
                self.for_each_occupied_mount(node, |child, target| {
                    consider_retarget(cand_u, target, child.pos);
                });
            });
        best_retarget.map(|(_, _, target, pos)| (target, pos))
    }

    /// Search far enough to catch an attachment even when the hull center lies
    /// outside the query. The furthest mount is less than two tiles away.
    fn for_each_combat_target(
        &self,
        center: Vec2Fx,
        radius: Fixed,
        mut visit: impl FnMut(&crate::spatial::SpatialNode, CombatTarget),
    ) {
        // P2CM-057: Pad pre-filter by 1 LSB so Q16.16 tile quantization never clips
        // edge-exact binary32 impact checks (`<= 0.0003 px`).
        let prefilter_r = radius.saturating_add(Fixed::from_raw(1));
        self.spatial
            .for_each_in_radius(center, prefilter_r.saturating_add(Fixed::TWO), |node| {
                if vec_distance_le(center, node.pos, prefilter_r) {
                    visit(node, node.unit_id.into());
                }
                self.for_each_mount(node, |child, target| {
                    if vec_distance_le(center, child.pos, prefilter_r) {
                        visit(child, target);
                    }
                });
            });
    }

    /// Enumerates all persistent attachment sockets (`0..max_module_slots`) for area blasts
    /// (`BM008`/`SA057`), where empty sockets still redirect shield damage to the parent.
    fn for_each_mount(
        &self,
        node: &crate::spatial::SpatialNode,
        mut visit: impl FnMut(&crate::spatial::SpatialNode, CombatTarget),
    ) {
        let Some(parent) = self.units.get(node.unit_id) else {
            return;
        };
        let max_slots = self.profile_for(parent.unit_type).max_module_slots.min(6);
        if max_slots == 0 {
            return;
        }
        for slot in 0..max_slots {
            let Some(pos) = parent.socket_world_position(Some(slot), max_slots) else {
                continue;
            };
            let mut child = *node;
            child.pos = pos;
            child.radius = parent.target_radius(Some(slot));
            visit(
                &child,
                CombatTarget {
                    unit: node.unit_id,
                    slot: Some(slot),
                },
            );
        }
    }

    /// Enumerates only occupied attachment modules for new target lock acquisition.
    fn for_each_occupied_mount(
        &self,
        node: &crate::spatial::SpatialNode,
        mut visit: impl FnMut(&crate::spatial::SpatialNode, CombatTarget),
    ) {
        let Some(parent) = self
            .units
            .get(node.unit_id)
            .filter(|u| u.modular_slots_used > 0)
        else {
            return;
        };
        for slot in 0..6_u8 {
            let Some(pos) = parent.target_position(Some(slot)) else {
                continue;
            };
            let mut child = *node;
            child.pos = pos;
            child.radius = parent.target_radius(Some(slot));
            visit(
                &child,
                CombatTarget {
                    unit: node.unit_id,
                    slot: Some(slot),
                },
            );
        }
    }

    /// G16/CB-051: Applies area splash / shockwave damage to live destructible trees within
    /// `live_radius_px`, supporting binary32 center coordinates, `from_edge` (`3.0 px` tree radius),
    /// and `O(log H)` sorted `already_hit_trees` deduplication for expanding waves.
    #[expect(
        clippy::too_many_arguments,
        reason = "tree area blast needs center, optional binary32 impact_px, radii, falloff, from_edge, and wave seen list"
    )]
    fn apply_area_damage_to_trees(
        &mut self,
        center: Vec2Fx,
        impact_px: Option<(f32, f32)>,
        live_radius_px: f32,
        full_radius_px: f32,
        base_damage_f32: f32,
        no_falloff: bool,
        from_edge: bool,
        mut already_hit_trees: Option<&mut Vec<u32>>,
    ) {
        if self.trees().is_empty()
            || live_radius_px <= 0.0_f32
            || full_radius_px <= 0.0_f32
            || base_damage_f32 <= 0.0_f32
        {
            return;
        }
        let (origin_x, origin_y) = impact_px.unwrap_or_else(|| {
            (
                crate::pixel::pixels(center.x),
                crate::pixel::pixels(center.y),
            )
        });
        let tree_edge_px = if from_edge { 3.0_f32 } else { 0.0_f32 };
        let outer_px = live_radius_px + tree_edge_px;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "blast radius in tiles fits cleanly in i32"
        )]
        let r_tiles = (outer_px / 20.0_f32).ceil() as i32 + 1;
        let center_tile = self.map.world_to_tile(center);
        let min_x = (center_tile.x - r_tiles).max(0);
        let max_x = (center_tile.x + r_tiles).min(i32::from(self.map.width) - 1);
        let min_y = (center_tile.y - r_tiles).max(0);
        let max_y = (center_tile.y + r_tiles).min(i32::from(self.map.height) - 1);
        let outer_sq = outer_px * outer_px;
        let mut tree_hits: Vec<(usize, u32, f32)> = Vec::new();
        for ty in min_y..=max_y {
            for tx in min_x..=max_x {
                for &tree_idx in self.tree_indices_in_tile(tx, ty) {
                    let tree = &self.trees()[tree_idx];
                    if tree.felled {
                        continue;
                    }
                    if already_hit_trees
                        .as_ref()
                        .is_some_and(|seen| seen.binary_search(&tree.id).is_ok())
                    {
                        continue;
                    }
                    let dx = crate::pixel::pixels(tree.pos.x) - origin_x;
                    let dy = crate::pixel::pixels(tree.pos.y) - origin_y;
                    let d_sq = dx * dx + dy * dy;
                    if d_sq > outer_sq {
                        continue;
                    }
                    let dist = (d_sq.sqrt() - tree_edge_px).max(0.0_f32);
                    if dist > live_radius_px {
                        continue;
                    }
                    let factor = if no_falloff {
                        1.0_f32
                    } else {
                        splash_factor(dist, full_radius_px)
                    };
                    tree_hits.push((tree_idx, tree.id, base_damage_f32 * factor));
                }
            }
        }
        tree_hits.sort_unstable_by_key(|&(idx, _, _)| idx);
        if let Some(seen) = already_hit_trees.as_mut()
            && !tree_hits.is_empty()
        {
            seen.extend(tree_hits.iter().map(|&(_, tree_id, _)| tree_id));
            seen.sort_unstable();
            seen.dedup();
        }
        for (tree_idx, _, dmg) in tree_hits {
            let _ = self.damage_tree_from_blast(tree_idx, dmg, center);
        }
    }

    /// Advances all expanding area shockwaves (`75`-tick nuclear blasts and `35`-tick Fabricator
    /// death waves, `G11`/`G12`/`G16`/`G17`/`G19`), applying RW splash falloff once per victim.
    #[expect(
        clippy::too_many_lines,
        reason = "evaluates expanding wave front against units, domain/depth filters, and trees in one pass"
    )]
    pub(crate) fn tick_nuke_shockwaves(&mut self, events: &mut TickEvents) {
        if self.active_nuke_waves.is_empty() {
            return;
        }
        let mut idx = 0_usize;
        while idx < self.active_nuke_waves.len() {
            // NU003: Shockwaves spawned by instant-kill gun shots wait one tick before advancing
            // their first front; traveling-projectile deaths and nuke impacts advance immediately.
            if self.active_nuke_waves[idx].defer_first_tick
                && self.active_nuke_waves[idx].born_tick == self.tick
            {
                idx += 1;
                continue;
            }
            let (
                wave_team,
                source_owner,
                pos,
                blast_radius,
                core_damage,
                source,
                front_radius,
                impact_height_px,
                area_domain,
                friendly_fire,
                hits_underwater_always,
                finished,
            ) = {
                let wave = &mut self.active_nuke_waves[idx];
                wave.age_ticks = wave.age_ticks.saturating_add(1);
                let remaining = wave.duration_ticks.saturating_sub(wave.age_ticks);
                let fraction = 1.0 - f32::from(remaining) / f32::from(wave.duration_ticks.max(1));
                let front = crate::pixel::pixels(wave.blast_radius) * fraction;
                (
                    wave.team,
                    wave.source_owner,
                    wave.pos,
                    wave.blast_radius,
                    wave.core_damage,
                    wave.source,
                    front,
                    wave.impact_height_px,
                    wave.area_domain,
                    wave.friendly_fire,
                    wave.hits_underwater_always,
                    wave.age_ticks >= wave.duration_ticks,
                )
            };

            let mut hits = core::mem::take(&mut self.scratch_nuke_hits);
            hits.clear();
            let already_hit = &self.active_nuke_waves[idx].already_hit;
            let radius_px = crate::pixel::pixels(blast_radius);
            let damage = f32::from_bits(Single::from_int(core_damage));
            let query_r = crate::pixel::tiles(front_radius + 1.0_f32).min(blast_radius);
            if radius_px > 0.0_f32 && front_radius > 0.0_f32 {
                self.for_each_combat_target(pos, query_r, |node, hit| {
                    if already_hit.binary_search(&hit).is_ok() {
                        return;
                    }
                    if let Some(u) = self.units.get(node.unit_id) {
                        if u.is_embarked() {
                            return;
                        }
                        let victim_is_air = self.combat_domain(u) == MoveDomain::Air;
                        if !area_domain_allows(area_domain, impact_height_px, victim_is_air) {
                            return;
                        }
                        let victim_z_px = unit_vertical_height_px(u);
                        if !area_depth_allows(victim_z_px, impact_height_px, hits_underwater_always)
                        {
                            return;
                        }
                        // CB-005: When friendly_fire is false, exclude both allied and neutral teams.
                        if !friendly_fire {
                            if !Self::are_teams_hostile(wave_team, node.team) {
                                return;
                            }
                        } else if node.team == wave_team
                            && source_owner.is_some_and(|owner_id| u.owner != owner_id)
                        {
                            return;
                        }
                    } else {
                        return;
                    }
                    let delta = node.pos - pos;
                    let (dx, dy) = (wave_pixels(delta.x), wave_pixels(delta.y));
                    let squared = dx * dx + dy * dy;
                    if squared > front_radius * front_radius {
                        return;
                    }
                    let dist = squared.sqrt();
                    if dist > front_radius {
                        return;
                    }
                    let factor = splash_factor(dist, radius_px);
                    hits.push((hit, DamageAmount::Precise(damage * factor)));
                });
            }
            hits.sort_by_key(|&(uid, _)| uid);

            if !hits.is_empty() {
                let seen_list = &mut self.active_nuke_waves[idx].already_hit;
                seen_list.extend(hits.iter().map(|&(uid, _)| uid));
                seen_list.sort_unstable();
                seen_list.dedup();
            }
            for &(uid, dmg) in &hits {
                self.apply_damage_full_with_team(
                    uid,
                    source,
                    Some(wave_team),
                    None,
                    dmg,
                    0,
                    100,
                    100,
                    100,
                    0,
                    events,
                );
            }
            self.scratch_nuke_hits = hits;
            if friendly_fire && area_domain_allows(area_domain, impact_height_px, false) {
                let mut seen_trees =
                    core::mem::take(&mut self.active_nuke_waves[idx].already_hit_trees);
                self.apply_area_damage_to_trees(
                    pos,
                    None,
                    front_radius,
                    radius_px,
                    damage,
                    false,
                    false,
                    Some(&mut seen_trees),
                );
                self.active_nuke_waves[idx].already_hit_trees = seen_trees;
            }

            if finished {
                let _ = self.active_nuke_waves.remove(idx);
            } else {
                idx += 1;
            }
        }
    }

    fn splash_can_hit(&self, proj: &ProjectileState, node: &crate::spatial::SpatialNode) -> bool {
        let (live_team, live_owner) = self
            .units
            .get(proj.source)
            .map_or((proj.team, proj.source_owner), |s| (s.team, Some(s.owner)));
        // CB-005: When friendly_fire is false, exclude both allied and neutral units.
        if !proj.friendly_fire && !Self::are_teams_hostile(live_team, node.team) {
            return false;
        }
        // Friendly fire includes the firing player's units (including self) but excludes allies.
        if node.team == live_team
            && (!proj.friendly_fire
                || live_owner.is_some_and(|owner| {
                    self.units
                        .get(node.unit_id)
                        .is_some_and(|u| u.owner != owner)
                }))
        {
            return false;
        }
        let w_prof = self.weapon_profile_for(proj.weapon_id);
        let impact_z_px = self.projectile_impact_height_px(proj);
        let Some(u) = self.units.get(node.unit_id) else {
            return false;
        };
        if !area_depth_allows(
            unit_vertical_height_px(u),
            impact_z_px,
            w_prof.area_hit_underwater_always,
        ) {
            return false;
        }
        let domain = if proj.splash_hits_all_domains {
            rw_types::AreaDamageDomain::Both
        } else {
            w_prof.area_domain
        };
        area_domain_allows(
            domain,
            impact_z_px,
            self.combat_domain(u) == MoveDomain::Air,
        )
    }

    #[inline]
    fn projectile_impact_height_px(&self, proj: &ProjectileState) -> f32 {
        // Instant/beam shots inherit live target height, falling back to the height captured
        // on `proj.altitude` before direct damage removed the target; traveling projectiles
        // use their own live binary32 altitude.
        if matches!(proj.kind, ProjectileKind::Beam | ProjectileKind::InstantHit) {
            if let Some(tid) = proj.target_unit
                && let Some(t) = self.units.get(tid)
            {
                return unit_vertical_height_px(t);
            }
            return crate::pixel::pixels(proj.altitude);
        }
        crate::pixel::pixels(proj.altitude)
    }

    #[cfg(test)]
    fn apply_splash_damage(
        &mut self,
        proj: &ProjectileState,
        splash_base_damage: i32,
        center: Vec2Fx,
        events: &mut TickEvents,
    ) {
        let mut hits = Vec::new();
        self.apply_splash_damage_px(proj, splash_base_damage, center, None, &mut hits, events);
    }

    fn apply_splash_damage_px(
        &mut self,
        proj: &ProjectileState,
        splash_base_damage: i32,
        center: Vec2Fx,
        impact_px: Option<(f32, f32)>,
        hits: &mut Vec<(CombatTarget, DamageAmount)>,
        events: &mut TickEvents,
    ) {
        hits.clear();
        let w_prof = self.weapon_profile_for(proj.weapon_id);
        let radius = proj.splash_radius;
        let area = AreaHit {
            radius,
            min_radius_px: f32::from_bits(w_prof.area_min_radius_px_bits),
            damage: splash_base_damage,
            no_falloff: proj.area_damage_no_falloff,
            from_edge: self
                .weapon_proto(proj.weapon_id)
                .is_some_and(|weapon| weapon.traits.area_radius_from_edge),
        };
        let (center_x, center_y) = impact_px.unwrap_or_else(|| {
            (
                crate::pixel::pixels(center.x),
                crate::pixel::pixels(center.y),
            )
        });
        self.for_each_combat_target(
            center,
            area.search_radius(self.max_target_radius),
            |node, hit| {
                if !self.splash_can_hit(proj, node) {
                    return;
                }

                let pixels = proj.ground_flight.map_or_else(
                    || {
                        let dx = crate::pixel::pixels(node.pos.x) - center_x;
                        let dy = crate::pixel::pixels(node.pos.y) - center_y;
                        (dx * dx + dy * dy).sqrt()
                    },
                    |flight| flight.distance_px(node.pos),
                );
                let Some(amount) = area.damage_at(pixels, node.radius) else {
                    return;
                };
                hits.push((hit, amount));
            },
        );

        hits.sort_by_key(|&(uid, _)| uid);
        for &(uid, dmg) in hits.iter() {
            self.apply_damage_full_with_team(
                uid,
                Some(proj.source),
                Some(proj.team),
                Some(proj.weapon_id),
                dmg,
                proj.shield_pierce_pct,
                proj.building_damage_mult_pct,
                proj.shield_damage_mult_pct,
                proj.shield_defection_mult_pct,
                proj.armour_ignore_amount,
                events,
            );
        }
        let impact_z_px = self.projectile_impact_height_px(proj);
        let w_prof = self.weapon_profile_for(proj.weapon_id);
        let domain = if proj.splash_hits_all_domains {
            rw_types::AreaDamageDomain::Both
        } else {
            w_prof.area_domain
        };
        if proj.friendly_fire && area_domain_allows(domain, impact_z_px, false) {
            let r_px = crate::pixel::pixels(radius);
            let dmg_f32 = f32::from_bits(Single::from_int(splash_base_damage));
            self.apply_area_damage_to_trees(
                center,
                impact_px,
                r_px,
                r_px,
                dmg_f32,
                proj.area_damage_no_falloff,
                area.from_edge,
                None,
            );
        }
    }

    /// Applies deterministic damage with default building & shield multipliers (`100%`).
    pub(crate) fn apply_damage(
        &mut self,
        target_id: UnitId,
        attacker: Option<UnitId>,
        raw_damage: i32,
        shield_pierce_pct: u16,
        events: &mut TickEvents,
    ) {
        self.apply_damage_with_modifiers(
            target_id,
            attacker,
            None,
            raw_damage,
            shield_pierce_pct,
            100,
            100,
            events,
        );
    }

    /// Applies deterministic damage with default shield defection (`100%`) and armor ignore (`0`).
    #[expect(
        clippy::too_many_arguments,
        reason = "damage pipeline wrapper preserving existing call sites"
    )]
    pub(crate) fn apply_damage_with_modifiers(
        &mut self,
        target_id: UnitId,
        attacker: Option<UnitId>,
        weapon: Option<WeaponId>,
        raw_damage: i32,
        shield_pierce_pct: u16,
        building_damage_mult_pct: u16,
        shield_damage_mult_pct: u16,
        events: &mut TickEvents,
    ) {
        self.apply_damage_full(
            target_id,
            attacker,
            weapon,
            raw_damage,
            shield_pierce_pct,
            building_damage_mult_pct,
            shield_damage_mult_pct,
            100,
            0,
            events,
        );
    }

    /// Applies full deterministic combat damage pipeline:
    /// invincibility check, `1.75x` incomplete-building multiplier, building/shield multipliers,
    /// exact RW shield overflow (`dmg - shield * shieldDefectionMultiplier`), flat armor formula
    /// (`max(min_keep, dmg - max(0, armour - ignore))`), destructible Modular Spider slots,
    /// `last_attacker` tracking, kills, death explosions, and per-unit death-nukes.
    #[expect(
        clippy::too_many_arguments,
        reason = "full combat damage pipeline with shield overflow, armor, and modular slot hits"
    )]
    pub(crate) fn apply_damage_full(
        &mut self,
        target_id: UnitId,
        attacker: Option<UnitId>,
        weapon: Option<WeaponId>,
        raw_damage: i32,
        shield_pierce_pct: u16,
        building_damage_mult_pct: u16,
        shield_damage_mult_pct: u16,
        shield_defection_mult_pct: u16,
        armour_ignore_amount: i32,
        events: &mut TickEvents,
    ) {
        self.apply_damage_full_with_team(
            target_id.into(),
            attacker,
            None,
            weapon,
            raw_damage,
            shield_pierce_pct,
            building_damage_mult_pct,
            shield_damage_mult_pct,
            shield_defection_mult_pct,
            armour_ignore_amount,
            events,
        );
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "full combat damage pipeline with single-hit cap, shield overflow, armor, and modular slot hits"
    )]
    fn apply_damage_full_with_team(
        &mut self,
        target_id: CombatTarget,
        attacker: Option<UnitId>,
        attacker_team_hint: Option<TeamId>,
        weapon: Option<WeaponId>,
        raw_damage: impl Into<DamageAmount>,
        shield_pierce_pct: u16,
        building_damage_mult_pct: u16,
        shield_damage_mult_pct: u16,
        shield_defection_mult_pct: u16,
        armour_ignore_amount: i32,
        events: &mut TickEvents,
    ) {
        self.apply_pending_damage(
            &PendingDamage {
                target: target_id,
                attacker,
                attacker_team: attacker_team_hint,
                weapon,
                amount: raw_damage.into(),
                shield_pierce_pct,
                building_damage_mult_pct,
                shield_damage_mult_pct,
                shield_defection_mult_pct,
                armour_ignore_amount,
            },
            events,
        );
    }

    fn apply_pending_damage(&mut self, dmg: &PendingDamage, events: &mut TickEvents) {
        if let DamageOutcome::Killed(killer_team) = self.apply_damage_no_death(dmg, events) {
            self.destroy_unit_inner_with_team(
                dmg.target.unit,
                dmg.attacker,
                killer_team,
                true,
                events,
            );
        }
    }

    /// Defer destruction so death explosions can process chains iteratively.
    fn apply_damage_no_death(
        &mut self,
        dmg: &PendingDamage,
        events: &mut TickEvents,
    ) -> DamageOutcome {
        let hit = dmg.target;
        let attacker = dmg.attacker;
        let target_id = hit.unit;
        let slot = hit.slot.map(usize::from);
        if matches!(dmg.amount, DamageAmount::Whole(n) if n <= 0)
            || matches!(dmg.amount, DamageAmount::Precise(n) if n <= 0.0)
        {
            return DamageOutcome::Survived;
        }
        let Some((target_team, target_unit_type)) =
            self.units.get(target_id).map(|u| (u.team, u.unit_type))
        else {
            return DamageOutcome::Survived;
        };
        if self.is_team_invincible(target_team) {
            return DamageOutcome::Survived;
        }
        let (armour, armour_min_keep, max_damage_per_hit, max_module_slots) = {
            let p = self.profile_for(target_unit_type);
            (
                p.armour,
                p.armour_min_damage_to_keep,
                p.max_damage_per_hit,
                usize::from(p.max_module_slots).min(6),
            )
        };
        let attacker_info = attacker.and_then(|aid| self.units.get(aid).map(|a| (a.pos, a.team)));
        let resolved_attacker_team = attacker_info.map(|(_, t)| t).or(dmg.attacker_team);
        let (shield_dmg, hull_dmg, died) = {
            let Some(target) = self.units.get_mut(target_id) else {
                return DamageOutcome::Survived;
            };
            if target.is_embarked()
                || (target.hp <= 0 && f32::from_bits(target.hp_f32_bits()) <= 0.0_f32)
                || slot
                    .is_some_and(|idx| idx >= max_module_slots || idx >= target.modular_slots.len())
            {
                return DamageOutcome::Survived;
            }
            let before_shield_f32 = target.shield_balance();
            let hull_damage_mult_pct = dmg.weapon.map_or(100, |wid| {
                self.weapon_profiles
                    .get(wid.0)
                    .map_or(self.default_weapon_profile.hull_damage_mult_pct, |wp| {
                        wp.hull_damage_mult_pct
                    })
            });
            let raw = match dmg.amount {
                DamageAmount::Precise(v) => v,
                DamageAmount::Whole(v) => f32::from_bits(Single::from_int(v)),
            };
            let (absorbed, to_hull) = dmg.precise_hit(
                target,
                raw,
                armour,
                armour_min_keep,
                max_damage_per_hit,
                hull_damage_mult_pct,
            );
            if let Some(idx) = slot
                && target.modular_slots[idx].is_occupied()
            {
                // S12: Defer slot removal to post-damage event dispatch with strict `< 1.0` HP
                // cutoff so same-step hits and upgrades keep the child addressable cleanly.
                target.modular_slot_children[idx].took_damage_kind =
                    Some(target.modular_slots[idx].kind);
                self.has_pending_modular_damage = true;
            }
            // Only hostile damage triggers `last_damaged_tick` / `last_attacker` (prevents friendly
            // splash from blocking peaceful structure reclaim/sell).
            let hostile_hit = resolved_attacker_team
                .is_none_or(|a_team| Self::are_teams_hostile(a_team, target.team));
            if hostile_hit {
                target.last_damaged_tick = Some(self.tick.0);
                target.last_damaged_ms = Some(self.sim_clock_ms);
                if resolved_attacker_team.is_some() {
                    target.last_attacker = attacker;
                }
            }
            let absorbed_f32 = (before_shield_f32 - target.shield_balance()).max(0.0_f32);
            if absorbed_f32 > 0.0_f32 {
                target.add_shield_flash_absorbed(absorbed_f32);
                if let Some((a_pos, _)) = attacker_info {
                    target.shield_hit_angle = (a_pos - target.pos).angle();
                }
            }

            (
                absorbed,
                to_hull,
                slot.is_none() && target.hp_f32_bits() == 0,
            )
        };

        events.damages.push(DamageEvent {
            target: target_id,
            attacker,
            weapon: dmg.weapon,
            shield_damage: shield_dmg,
            hull_damage: hull_dmg,
        });

        if died {
            DamageOutcome::Killed(resolved_attacker_team)
        } else {
            DamageOutcome::Survived
        }
    }

    /// Dispatches deferred Modular Spider `tookDamage` events (`S12`): removes modules whose
    /// current binary32 HP is strictly `< 1.0` and whose active type still matches the hit event,
    /// refunding any paid queued work on the destroyed child slot and refreshing the Spider once.
    pub(crate) fn flush_modular_damage_events(&mut self) {
        self.has_pending_modular_damage = false;
        let mut to_sync = Vec::new();
        let mut refunds: Vec<(rw_types::PlayerId, i32)> = Vec::new();
        let len = self.units.len();
        for idx in 0..len {
            let Some(u) = self.units.get_dense_mut(idx) else {
                continue;
            };
            if !u.modular_slot_children.is_allocated() {
                continue;
            }
            let owner = u.owner;
            let mut changed = false;
            for s_idx in 0..6 {
                let Some(recorded_kind) = u.modular_slot_children[s_idx].took_damage_kind.take()
                else {
                    continue;
                };
                if !u.modular_slots[s_idx].is_occupied()
                    || u.modular_slots[s_idx].kind != recorded_kind
                {
                    continue;
                }
                if u.module_health(s_idx) < 1.0_f32 {
                    let queued_refund = u.modular_slot_children[s_idx]
                        .work_queue
                        .iter()
                        .fold(0_i32, |acc, item| acc.saturating_add(item.paid_credits));
                    if queued_refund > 0 {
                        refunds.push((owner, queued_refund));
                    }
                    u.modular_slots[s_idx] = crate::unit::ModularSlotState::empty();
                    u.module_hp_bits[s_idx] = 0;
                    u.modular_slot_work[s_idx] = crate::unit::ModularSlotWork::idle();
                    u.modular_slot_income_timers[s_idx] = 0;
                    let child = &mut u.modular_slot_children[s_idx];
                    child.reset_module_runtime_state();
                    changed = true;
                }
            }
            if changed {
                to_sync.push(u.id);
            }
        }
        for (owner, amount) in refunds {
            self.add_player_credits(owner, amount);
        }
        for uid in to_sync {
            self.sync_modular_spider_state(uid);
        }
    }

    /// Resolves the effective [`crate::specs::WeaponSimProfile`] for `weapon_id` on `u`,
    /// applying Modular Spider per-module projectile defaults strictly by `ModularSlotKind` (`I10`).
    fn modular_weapon_profile_for(
        &self,
        u: &crate::UnitState,
        attachment: Option<u8>,
        weapon_id: rw_types::WeaponId,
    ) -> crate::specs::WeaponSimProfile {
        let base = self.weapon_profile_for(weapon_id);
        if let Some(att_idx) = attachment {
            let s_idx = usize::from(att_idx);
            if s_idx < u.modular_slots.len()
                && u.modular_slots[s_idx].is_occupied()
                && let Some(proto) = self.weapon_proto(weapon_id)
            {
                return crate::specs::modular_slot_weapon_profile(
                    u.modular_slots[s_idx].kind,
                    proto,
                    base,
                );
            }
        }
        base
    }

    /// Computes a Modular Spider child attachment's exact binary32 world pixel coordinates
    /// using the hull's signed heading and the 8192-bin direction table (`S06`/`I10`).
    fn modular_child_world_pos_px(u: &crate::UnitState, s_idx: usize) -> (f32, f32) {
        let off = crate::specs::modular_spider_attachment_offset(s_idx);
        let fwd_px = crate::pixel::pixels(off.x);
        let lat_px = crate::pixel::pixels(off.y);
        let [cos_h, sin_h] = crate::pixel::direction_deg(u.signed_heading_deg());
        let px = crate::pixel::pixels(u.pos.x) + cos_h * fwd_px - sin_h * lat_px;
        let py = crate::pixel::pixels(u.pos.y) + sin_h * fwd_px + cos_h * lat_px;
        (px, py)
    }

    /// Binary32 target search interval `ceil(20 + x%5 + y%5)` (`I10`/`A06`).
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "scan interval 20 + x%5 + y%5 is nonnegative and fits in u8"
    )]
    fn modular_scan_interval_px(px: f32, py: f32) -> u8 {
        let rem = (px.abs() % 5.0_f32) + (py.abs() % 5.0_f32);
        (20.0_f32 + rem).ceil().clamp(1.0_f32, 255.0_f32) as u8
    }

    /// Maps a world pixel position to its 32x32 spatial-grid traversal cell `(cell_x, cell_y)`
    /// (X-major, Y-minor) so equal-distance ties depend strictly on map geometry rather than
    /// entity creation order (`A06`).
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "32x32 spatial grid cell indices are clamped to 0..=31"
    )]
    fn modular_spatial_cell_key(&self, px: f32, py: f32) -> (u8, u8) {
        let width_px = (f32::from(self.map.width) * 20.0_f32).max(32.0_f32);
        let height_px = (f32::from(self.map.height) * 20.0_f32).max(32.0_f32);
        let cell_w = (width_px / 32.0_f32).trunc().max(1.0_f32);
        let cell_h = (height_px / 32.0_f32).trunc().max(1.0_f32);
        let cx = ((px / cell_w).floor() as i32).clamp(0, 31) as u8;
        let cy = ((py / cell_h).floor() as i32).clamp(0, 31) as u8;
        (cx, cy)
    }

    /// Returns `true` when `cand` is an armed hostile unit capable of engaging `spider`.
    fn can_candidate_threaten_modular_spider(
        &self,
        cand: &crate::UnitState,
        spider: &crate::UnitState,
    ) -> bool {
        if cand.is_embarked() || cand.turrets.is_empty() {
            return false;
        }
        let c_prof = self.profile_for(cand.unit_type);
        let c_not_water = c_prof.can_attack_not_touching_water;
        let cand_sub = self.submerged_form(cand);
        for (s_idx, turret) in cand.turrets.iter().enumerate() {
            let sock = turret.socket(s_idx);
            if turret.attachment.is_none()
                && c_prof.turret_spec_ref(sock).is_some_and(|s| !s.can_shoot)
            {
                continue;
            }
            let wid = effective_turret_weapon_id(c_prof, turret, s_idx, cand_sub);
            let Some(w) = self.weapon_proto(wid) else {
                continue;
            };
            if matches!(w.kind, ProjectileKind::Nuke | ProjectileKind::AntiNuke) {
                continue;
            }
            let wp = self.weapon_profile_for(wid);
            if !weapon_usable_in_submerge_state(cand_sub, wp) {
                continue;
            }
            let slot_not_water = c_prof
                .turret_spec_for(sock, wid)
                .and_then(|ts| ts.can_attack_not_touching_water)
                .unwrap_or(c_not_water);
            if self.can_weapon_engage_unit(cand_sub, slot_not_water, spider, spider.pos, w, wp) {
                return true;
            }
        }
        false
    }

    /// Checks whether `target` is valid and within strict attack range for the Modular Spider
    /// chassis (`canAttackLand + canAttackAir`, `!canAttackUnderwater`).
    fn is_valid_modular_parent_target(
        &self,
        team: TeamId,
        origin_px: (f32, f32),
        shooter_elev: u8,
        range_px: f32,
        target: CombatTarget,
    ) -> bool {
        let Some(t) = self.units.get(target.unit) else {
            return false;
        };
        let Some(pos) = t.target_position(target.slot) else {
            return false;
        };
        if !Self::are_teams_hostile(team, t.team) || t.is_embarked() {
            return false;
        }
        let layer = self.live_combat_layer(t);
        if layer == crate::specs::CombatLayer::Underwater {
            return false;
        }
        if t.is_stealth {
            let tile = self.map.world_to_tile(pos);
            if !self.fog.is_explicit_reveal_all(team)
                && !self.fog.is_tile_stealth_detected(team, tile)
            {
                return false;
            }
        } else if self.passive_requires_sight()
            && self
                .fog
                .unit_visibility_with_id(team, t.id, t.team, pos, t.is_stealth, false)
                != UnitVisibility::Visible
        {
            return false;
        }
        let domain = self.combat_domain(t);
        let r_tiles = self.effective_range_with_elevation(
            crate::pixel::tiles(range_px),
            shooter_elev,
            pos,
            domain,
            t.target_radius(target.slot),
        );
        let eff_r_px = crate::pixel::pixels(r_tiles);
        let dx = crate::pixel::pixels(pos.x) - origin_px.0;
        let dy = crate::pixel::pixels(pos.y) - origin_px.1;
        dx * dx + dy * dy < eff_r_px * eff_r_px
    }

    /// Checks whether `target` is valid and within strict attack range for one Modular Spider
    /// child weapon slot measured from that child's live rotated socket origin (`I10`/`A06`).
    #[expect(
        clippy::too_many_arguments,
        reason = "validates modular child weapon target against socket origin, domain, and range"
    )]
    fn is_valid_modular_child_target(
        &self,
        team: TeamId,
        origin_px: (f32, f32),
        shooter_elev: u8,
        range_px: f32,
        weapon_id: rw_types::WeaponId,
        w_prof: crate::specs::WeaponSimProfile,
        target: CombatTarget,
    ) -> bool {
        let Some(weapon) = self.weapon_proto(weapon_id) else {
            return false;
        };
        let Some(t) = self.units.get(target.unit) else {
            return false;
        };
        let Some(pos) = t.target_position(target.slot) else {
            return false;
        };
        if !Self::are_teams_hostile(team, t.team) || t.is_embarked() {
            return false;
        }
        let layer = self.live_combat_layer(t);
        if !self.can_weapon_engage_unit(false, true, t, pos, weapon, w_prof) {
            return false;
        }
        let t_sub = layer == crate::specs::CombatLayer::Underwater;
        if t.is_stealth {
            let tile = self.map.world_to_tile(pos);
            if !self.fog.is_explicit_reveal_all(team)
                && !self.fog.is_tile_stealth_detected(team, tile)
            {
                return false;
            }
        } else if self.passive_requires_sight()
            && self
                .fog
                .unit_visibility_with_id(team, t.id, t.team, pos, t.is_stealth, t_sub)
                != UnitVisibility::Visible
        {
            return false;
        }
        let domain = self.combat_domain(t);
        let r_tiles = self.effective_range_with_elevation(
            crate::pixel::tiles(range_px),
            shooter_elev,
            pos,
            domain,
            t.target_radius(target.slot),
        );
        let eff_r_px = crate::pixel::pixels(r_tiles);
        let dx = crate::pixel::pixels(pos.x) - origin_px.0;
        let dy = crate::pixel::pixels(pos.y) - origin_px.1;
        let d_sq_px = dx * dx + dy * dy;
        if w_prof.min_range > Fixed::ZERO {
            let min_px = crate::pixel::pixels(w_prof.min_range);
            if d_sq_px < min_px * min_px {
                return false;
            }
        }
        d_sq_px < eff_r_px * eff_r_px
    }

    /// Scans for the best target from `(origin_px.0, origin_px.1)` within `range_px` using
    /// classic two-pass threat preference and creation-order-independent 32x32 spatial-cell
    /// tie-breaking (`A06`/`I10`).
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "two-pass threat-first modular spatial scan matching 32x32 cell traversal"
    )]
    fn modular_scan_target(
        &self,
        spider_idx: usize,
        team: TeamId,
        origin_px: (f32, f32),
        shooter_elev: u8,
        range_px: f32,
        weapon_filter: Option<(rw_types::WeaponId, crate::specs::WeaponSimProfile)>,
        priority: TargetPriority,
        idle_scan: bool,
        has_modules: bool,
    ) -> Option<CombatTarget> {
        let weapon_filter = match weapon_filter {
            Some((wid, wp)) => Some((self.weapon_proto(wid)?, wp)),
            None => None,
        };
        let spider = &self.units.dense_slice()[spider_idx];
        let origin_tiles = Vec2Fx::new(
            crate::pixel::tiles(origin_px.0),
            crate::pixel::tiles(origin_px.1),
        );
        let mut query_r = crate::pixel::tiles(range_px);
        if self.config.elevation_tactics && self.elevation_span > 0 && shooter_elev > 0 {
            query_r = query_r
                .saturating_mul(Fixed::from_ratio(108, 100))
                .saturating_add(self.max_target_radius);
        }
        if has_modules {
            query_r = query_r.saturating_add(Fixed::TWO);
        }
        let mut cell_domain_mask = 0_u8;
        if let Some((weapon, w_prof)) = weapon_filter {
            for &d in &weapon.can_target_domains {
                cell_domain_mask |= 1_u8 << (d as u8);
            }
            if w_prof.hits_submerged {
                cell_domain_mask |= crate::spatial::SUBMERGED_MASK_BIT;
            }
            if cell_domain_mask & (1_u8 << (MoveDomain::Land as u8)) != 0 {
                cell_domain_mask |= 1_u8 << (MoveDomain::Air as u8);
            }
        } else {
            cell_domain_mask = (1_u8 << (MoveDomain::Land as u8))
                | (1_u8 << (MoveDomain::Hover as u8))
                | (1_u8 << (MoveDomain::Amphibious as u8))
                | (1_u8 << (MoveDomain::Naval as u8))
                | (1_u8 << (MoveDomain::Air as u8));
        }
        if cell_domain_mask == 0 {
            return None;
        }
        let prefer_threat = priority == TargetPriority::Nearest;
        let mut best_threat: Option<(CombatTarget, u64, u32, u8, u8, i32, i32)> = None;
        let mut best_any: Option<(CombatTarget, u64, u32, u8, u8, i32, i32)> = None;

        let mut consider = |cand_u: &crate::UnitState, target: CombatTarget, pos: Vec2Fx| {
            if idle_scan && cand_u.spawn_tick == self.tick {
                return;
            }
            if !Self::are_teams_hostile(team, cand_u.team) || cand_u.is_embarked() {
                return;
            }
            let layer = self.live_combat_layer(cand_u);
            if let Some((weapon, w_prof)) = weapon_filter {
                if !self.can_weapon_engage_unit(false, true, cand_u, pos, weapon, w_prof) {
                    return;
                }
            } else if layer == crate::specs::CombatLayer::Underwater {
                return;
            }
            let t_sub = layer == crate::specs::CombatLayer::Underwater;
            if cand_u.is_stealth {
                let tile = self.map.world_to_tile(pos);
                if !self.fog.is_explicit_reveal_all(team)
                    && !self.fog.is_tile_stealth_detected(team, tile)
                {
                    return;
                }
            } else if self.passive_requires_sight()
                && self.fog.unit_visibility_with_id(
                    team,
                    cand_u.id,
                    cand_u.team,
                    pos,
                    cand_u.is_stealth,
                    t_sub,
                ) != UnitVisibility::Visible
            {
                return;
            }
            let domain = self.combat_domain(cand_u);
            let r_tiles = self.effective_range_with_elevation(
                crate::pixel::tiles(range_px),
                shooter_elev,
                pos,
                domain,
                cand_u.target_radius(target.slot),
            );
            let eff_r_px = crate::pixel::pixels(r_tiles);
            let cand_pos_px = (crate::pixel::pixels(pos.x), crate::pixel::pixels(pos.y));
            let dx = cand_pos_px.0 - origin_px.0;
            let dy = cand_pos_px.1 - origin_px.1;
            let d_sq_px = dx * dx + dy * dy;
            if let Some((_, w_prof)) = weapon_filter
                && w_prof.min_range > Fixed::ZERO
            {
                let min_px = crate::pixel::pixels(w_prof.min_range);
                if d_sq_px < min_px * min_px {
                    return;
                }
            }
            if d_sq_px >= eff_r_px * eff_r_px {
                return;
            }
            let (cell_x, cell_y) = self.modular_spatial_cell_key(cand_pos_px.0, cand_pos_px.1);
            let dist_bits = d_sq_px.to_bits();
            let prio_band: u64 = match priority {
                TargetPriority::Nearest => 0,
                TargetPriority::LowestHealth => u64::from(
                    u32::try_from(
                        target
                            .slot
                            .map_or(cand_u.hp, |i| cand_u.modular_slots[usize::from(i)].hp)
                            .max(0),
                    )
                    .unwrap_or(0),
                ),
                TargetPriority::AntiAir => u64::from(domain != MoveDomain::Air),
                TargetPriority::Structure => u64::from(!cand_u.is_structure),
                TargetPriority::HighestThreat
                | TargetPriority::AntiArmor
                | TargetPriority::Experimental => {
                    let max_hp = target.slot.map_or(cand_u.max_hp, |i| {
                        cand_u.modular_slots[usize::from(i)].max_hp
                    });
                    u64::from(u32::try_from(100_000_i32.saturating_sub(max_hp).max(0)).unwrap_or(0))
                }
            };
            let key = (
                prio_band,
                dist_bits,
                cell_x,
                cell_y,
                pos.x.to_raw(),
                pos.y.to_raw(),
                target,
            );
            if prefer_threat && self.can_candidate_threaten_modular_spider(cand_u, spider) {
                if best_threat.is_none_or(|(bt, bp, bd, bcx, bcy, bpx, bpy)| {
                    key < (bp, bd, bcx, bcy, bpx, bpy, bt)
                }) {
                    best_threat = Some((
                        target,
                        prio_band,
                        dist_bits,
                        cell_x,
                        cell_y,
                        pos.x.to_raw(),
                        pos.y.to_raw(),
                    ));
                }
            } else if best_any.is_none_or(|(bt, bp, bd, bcx, bcy, bpx, bpy)| {
                key < (bp, bd, bcx, bcy, bpx, bpy, bt)
            }) {
                best_any = Some((
                    target,
                    prio_band,
                    dist_bits,
                    cell_x,
                    cell_y,
                    pos.x.to_raw(),
                    pos.y.to_raw(),
                ));
            }
        };

        self.spatial.for_each_enemy_in_radius_dsq(
            origin_tiles,
            query_r,
            team,
            cell_domain_mask,
            |node, _d_sq| {
                let Some(cand_u) = self.units.get_dense(node.dense_idx as usize) else {
                    return;
                };
                consider(cand_u, node.unit_id.into(), cand_u.pos);
                if has_modules {
                    self.for_each_occupied_mount(node, |child, target| {
                        consider(cand_u, target, child.pos);
                    });
                }
            },
        );
        best_threat.or(best_any).map(|(t, _, _, _, _, _, _)| t)
    }

    /// Steps a modular child turret toward `target_deg` in binary32 degrees and returns the
    /// applied signed delta (zero once aligned, triggering idle-sweep reversal latches).
    fn step_modular_turret_deg(
        t: &mut crate::TurretState,
        parent_heading: AngleFx,
        target_deg: f32,
        step_deg: f32,
    ) -> f32 {
        let local_world =
            AngleFx::from_raw(parent_heading.to_raw().wrapping_add(t.local_angle.to_raw()));
        let previous = f32::from_bits(t.world_angle_f32_bits);
        let projected = angle_bin(previous);
        let from = if !t.has_precise_angle || local_world != projected {
            degrees(local_world)
        } else if t.world_angle != projected {
            degrees(t.world_angle)
        } else {
            previous
        };
        let delta = signed_angle(target_deg - from);
        if delta == 0.0_f32 {
            t.has_precise_angle = true;
            t.world_angle_f32_bits = signed_angle(target_deg).to_bits();
            t.world_angle = angle_bin(target_deg);
            t.local_angle =
                AngleFx::from_raw(t.world_angle.to_raw().wrapping_sub(parent_heading.to_raw()));
            return 0.0_f32;
        }
        let applied = if delta.abs() <= step_deg {
            delta
        } else {
            step_deg.copysign(delta)
        };
        let next = signed_angle(from + applied);
        t.has_precise_angle = true;
        t.world_angle_f32_bits = next.to_bits();
        t.world_angle = angle_bin(next);
        t.local_angle =
            AngleFx::from_raw(t.world_angle.to_raw().wrapping_sub(parent_heading.to_raw()));
        applied
    }

    /// Runs classic Modular Spider parent target search, parent-to-child target propagation,
    /// per-child `scan_ticks`/`assign_ticks` cadence, and per-child idle sweep / recenter
    /// (`I10`/`A06`).
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "coordinates modular spider parent search, child target sharing, per-child search/assign clocks, and idle turret sweep"
    )]
    fn tick_modular_spider_targeting_and_idle(
        &mut self,
        idx: usize,
        unit_type: rw_types::UnitTypeId,
        team: TeamId,
        shooter_elev: u8,
        shooter_pos: Vec2Fx,
        heading: AngleFx,
        priority: TargetPriority,
        idle_scan: bool,
        explicit_target: Option<CombatTarget>,
        has_modules: bool,
    ) {
        let profile = self
            .unit_profiles
            .get(unit_type.0)
            .unwrap_or(&self.default_unit_profile);
        let max_slots = usize::from(profile.max_module_slots).min(6);
        let parent_range_px = profile
            .max_attack_range_px_bits
            .map_or(290.0_f32, f32::from_bits);
        let parent_origin_px = (
            crate::pixel::pixels(shooter_pos.x),
            crate::pixel::pixels(shooter_pos.y),
        );

        // 1. Parent chassis primary target (`R`) validation & scan (`S`), active even with 0 weapons.
        let mut parent_r = self.units.dense_slice()[idx]
            .primary_target
            .map(|unit| CombatTarget {
                unit,
                slot: self.units.dense_slice()[idx].primary_target_slot,
            });
        if let Some(exp_id) = explicit_target {
            let exp = exp_id;
            if self.is_valid_modular_parent_target(
                team,
                parent_origin_px,
                shooter_elev,
                parent_range_px,
                exp,
            ) {
                parent_r = Some(exp);
                let u = &mut self.units.dense_slice_mut()[idx];
                u.primary_target = Some(exp.unit);
                u.primary_target_slot = exp.slot;
                u.target_scan_ticks = 10;
            }
        }
        if let Some(cur) = parent_r
            && !self.is_valid_modular_parent_target(
                team,
                parent_origin_px,
                shooter_elev,
                parent_range_px,
                cur,
            )
        {
            parent_r = None;
            let u = &mut self.units.dense_slice_mut()[idx];
            u.primary_target = None;
            u.primary_target_slot = None;
        }
        let parent_s_zero = {
            let u = &mut self.units.dense_slice_mut()[idx];
            u.target_scan_ticks = u.target_scan_ticks.saturating_sub(1);
            u.target_scan_ticks == 0
        };
        if parent_r.is_none() && parent_s_zero {
            let interval = Self::modular_scan_interval_px(parent_origin_px.0, parent_origin_px.1);
            self.units.dense_slice_mut()[idx].target_scan_ticks = interval;
            if let Some(found) = self.modular_scan_target(
                idx,
                team,
                parent_origin_px,
                shooter_elev,
                parent_range_px,
                None,
                priority,
                idle_scan,
                has_modules,
            ) {
                parent_r = Some(found);
                let u = &mut self.units.dense_slice_mut()[idx];
                u.primary_target = Some(found.unit);
                u.primary_target_slot = found.slot;
            }
        }

        // 2. Per-child propagation (`prioritizeParentsMainTarget`), independent scan/assign
        // timers, and idle turret sweep / recenter.
        for s_idx in 0..max_slots {
            let (slot_kind, completed, turret_idx_opt, child_origin_px) = {
                let u = &self.units.dense_slice()[idx];
                let slot = u.modular_slots[s_idx];
                let work = u.modular_slot_work[s_idx];
                let t_idx = u
                    .turrets
                    .iter()
                    .position(|t| t.attachment == Some(u8::try_from(s_idx).unwrap_or(u8::MAX)));
                (
                    slot.kind,
                    work.completed,
                    t_idx,
                    Self::modular_child_world_pos_px(u, s_idx),
                )
            };
            let Some(t_idx) = turret_idx_opt else {
                continue;
            };
            if !completed {
                continue;
            }
            let weapon_id = self.units.dense_slice()[idx].turrets[t_idx].weapon_id;
            if self.weapon_proto(weapon_id).is_none() {
                continue;
            }
            let w_prof = self.weapon_profile_for(weapon_id);
            let child_range_px = crate::pixel::pixels(w_prof.effective_range);

            // 2a. Parent target propagation (`prioritizeParentsMainTarget = true`):
            // overwrites `child.target` and sets `child.scan_ticks = 5` WITHOUT resetting
            // `child.assign_ticks` or overwriting live `turret.target` prematurely (`A06`).
            if let Some(pr) = parent_r {
                let current_child_target = {
                    let c = &self.units.dense_slice()[idx].modular_slot_children[s_idx];
                    c.target.map(|unit| CombatTarget {
                        unit,
                        slot: c.target_slot,
                    })
                };
                if current_child_target != Some(pr)
                    && self.is_valid_modular_child_target(
                        team,
                        child_origin_px,
                        shooter_elev,
                        child_range_px,
                        weapon_id,
                        w_prof,
                        pr,
                    )
                {
                    let c = &mut self.units.dense_slice_mut()[idx].modular_slot_children[s_idx];
                    c.target = Some(pr.unit);
                    c.target_slot = pr.slot;
                    c.scan_ticks = 5;
                }
            }

            // 2b. Explicit player AttackTarget outside parent range (e.g. Artillery 350 / AA T2 400).
            if let Some(exp_id) = explicit_target {
                let exp = exp_id;
                let current_child_target = {
                    let c = &self.units.dense_slice()[idx].modular_slot_children[s_idx];
                    c.target.map(|unit| CombatTarget {
                        unit,
                        slot: c.target_slot,
                    })
                };
                if current_child_target != Some(exp)
                    && self.is_valid_modular_child_target(
                        team,
                        child_origin_px,
                        shooter_elev,
                        child_range_px,
                        weapon_id,
                        w_prof,
                        exp,
                    )
                {
                    let c = &mut self.units.dense_slice_mut()[idx].modular_slot_children[s_idx];
                    c.target = Some(exp.unit);
                    c.target_slot = exp.slot;
                    c.scan_ticks = 10;
                    c.assign_ticks = 0;
                }
            }

            // 2c. Validate child `R` and step independent `scan_ticks` (S) / `assign_ticks` (T).
            let mut child_r = {
                let c = &self.units.dense_slice()[idx].modular_slot_children[s_idx];
                c.target.map(|unit| CombatTarget {
                    unit,
                    slot: c.target_slot,
                })
            };
            if let Some(ct) = child_r
                && !self.is_valid_modular_child_target(
                    team,
                    child_origin_px,
                    shooter_elev,
                    child_range_px,
                    weapon_id,
                    w_prof,
                    ct,
                )
            {
                child_r = None;
                let c = &mut self.units.dense_slice_mut()[idx].modular_slot_children[s_idx];
                c.target = None;
                c.target_slot = None;
            }
            let (s_zero, t_zero) = {
                let c = &mut self.units.dense_slice_mut()[idx].modular_slot_children[s_idx];
                c.scan_ticks = c.scan_ticks.saturating_sub(1);
                c.assign_ticks = c.assign_ticks.saturating_sub(1);
                c.turret_lock_ticks = c.turret_lock_ticks.saturating_sub(1).max(0);
                (c.scan_ticks == 0, c.assign_ticks == 0)
            };
            if child_r.is_none() && s_zero {
                let interval = Self::modular_scan_interval_px(child_origin_px.0, child_origin_px.1);
                self.units.dense_slice_mut()[idx].modular_slot_children[s_idx].scan_ticks =
                    interval;
                if let Some(found) = self.modular_scan_target(
                    idx,
                    team,
                    child_origin_px,
                    shooter_elev,
                    child_range_px,
                    Some((weapon_id, w_prof)),
                    priority,
                    idle_scan,
                    has_modules,
                ) {
                    child_r = Some(found);
                    let c = &mut self.units.dense_slice_mut()[idx].modular_slot_children[s_idx];
                    c.target = Some(found.unit);
                    c.target_slot = found.slot;
                    c.assign_ticks = 0;
                }
            }
            let t_now_zero =
                self.units.dense_slice()[idx].modular_slot_children[s_idx].assign_ticks == 0;
            if let Some(cr) = child_r
                && (t_zero || t_now_zero)
            {
                let interval = Self::modular_scan_interval_px(child_origin_px.0, child_origin_px.1);
                let prev_t = self.units.dense_slice()[idx].turrets[t_idx].target;
                let prev_s = self.units.dense_slice()[idx].turrets[t_idx].target_slot;
                // CB-021: Redraw mount aim offset whenever a modular child turret switches targets
                // or reacquires after holding a prior non-zero aim offset (preserving clean
                // zero-offset initial acquisition matching `I10` shot-1 parity).
                let prev_off = self.units.dense_slice()[idx].turrets[t_idx].aim_offset;
                let new_aim_offset = if (prev_t.is_some() || prev_off != Vec2Fx::ZERO)
                    && (prev_t != Some(cr.unit) || prev_s != cr.slot)
                {
                    let shooter_u = &self.units.dense_slice()[idx];
                    let prof = self.profile_for(shooter_u.unit_type);
                    Some(self.compute_turret_aim_offset_for(shooter_u, prof, t_idx, cr))
                } else {
                    None
                };
                let u = &mut self.units.dense_slice_mut()[idx];
                u.modular_slot_children[s_idx].assign_ticks = interval;
                u.turrets[t_idx].target = Some(cr.unit);
                u.turrets[t_idx].target_slot = cr.slot;
                if let Some(off) = new_aim_offset {
                    u.turrets[t_idx].aim_offset = off;
                }
            } else if child_r.is_none() {
                let cur_t_target =
                    self.units.dense_slice()[idx].turrets[t_idx]
                        .target
                        .map(|unit| CombatTarget {
                            unit,
                            slot: self.units.dense_slice()[idx].turrets[t_idx].target_slot,
                        });
                if let Some(ct) = cur_t_target
                    && !self.is_valid_modular_child_target(
                        team,
                        child_origin_px,
                        shooter_elev,
                        child_range_px,
                        weapon_id,
                        w_prof,
                        ct,
                    )
                {
                    let t = &mut self.units.dense_slice_mut()[idx].turrets[t_idx];
                    t.target = None;
                    t.target_slot = None;
                }
            }

            // 2d. Idle turret sweep / resting-angle reset when unlocked and idle (`I10`).
            let (turret_has_target, lock_ticks, sweep_draw_opt) = {
                let u = &self.units.dense_slice()[idx];
                let t = &u.turrets[t_idx];
                let lock = u.modular_slot_children[s_idx].turret_lock_ticks;
                let draw_val = if t.target.is_none() && lock == 0 {
                    crate::specs::modular_slot_idle_sweep(slot_kind).map(|sw| {
                        WeaponDraw::mounted(self, u, t_idx).draw(0, sw.random_delay_max, 0)
                    })
                } else {
                    None
                };
                (t.target.is_some(), lock, draw_val)
            };
            if !turret_has_target && lock_ticks == 0 {
                let spec = crate::specs::modular_slot_turret_spec(s_idx, slot_kind, weapon_id);
                let turn_speed_deg = f32::from(spec.turn_rate_per_tick) * DEGREES_PER_BIN;
                let rest_deg = signed_angle(
                    self.units.dense_slice()[idx].signed_heading_deg()
                        + degrees(spec.base_angle_offset),
                );
                let u = &mut self.units.dense_slice_mut()[idx];
                if let Some(sw) = crate::specs::modular_slot_idle_sweep(slot_kind) {
                    let mut timer =
                        f32::from_bits(u.modular_slot_children[s_idx].idle_sweep_timer_bits);
                    let mut offset =
                        f32::from_bits(u.modular_slot_children[s_idx].idle_sweep_offset_bits);
                    timer += 1.0_f32;
                    let step = turn_speed_deg * sw.speed_scale;
                    if offset > 0.0_f32 {
                        if offset < f32::INFINITY
                            && Self::step_modular_turret_deg(
                                &mut u.turrets[t_idx],
                                heading,
                                signed_angle(rest_deg + offset),
                                step,
                            ) == 0.0_f32
                        {
                            offset = f32::INFINITY;
                        }
                    } else if offset > f32::NEG_INFINITY
                        && Self::step_modular_turret_deg(
                            &mut u.turrets[t_idx],
                            heading,
                            signed_angle(rest_deg + offset),
                            step,
                        ) == 0.0_f32
                    {
                        offset = f32::NEG_INFINITY;
                    }
                    if timer > sw.delay_ticks {
                        let jitter = sweep_draw_opt.unwrap_or(0);
                        #[expect(
                            clippy::cast_precision_loss,
                            reason = "jitter draw in 0..=5 fits cleanly in binary32"
                        )]
                        {
                            timer = -(jitter as f32);
                        }
                        offset = if offset > 0.0_f32 {
                            -sw.angle_deg
                        } else {
                            sw.angle_deg
                        };
                    }
                    u.modular_slot_children[s_idx].idle_sweep_timer_bits = timer.to_bits();
                    u.modular_slot_children[s_idx].idle_sweep_offset_bits = offset.to_bits();
                } else if spec.turn_accel_deg_bits.is_some() {
                    let _ = step_turret_yaw(
                        &mut u.turrets[t_idx],
                        heading,
                        spec.base_angle_offset,
                        turn_speed_deg,
                        spec.turn_accel_deg_bits.map(f32::from_bits),
                        spec.turn_decel_deg_bits.map(f32::from_bits),
                    );
                } else {
                    let _ = Self::step_modular_turret_deg(
                        &mut u.turrets[t_idx],
                        heading,
                        rest_deg,
                        turn_speed_deg,
                    );
                }
            }
        }
    }

    fn spawn_wreck(
        &mut self,
        identity: u64,
        unit_type: rw_types::UnitTypeId,
        domain: MoveDomain,
        pos: Vec2Fx,
        heading: AngleFx,
    ) {
        let death_tile = self.map.clamp_tile(self.map.world_to_tile(pos));
        let profile = self
            .unit_profiles
            .get(unit_type.0)
            .unwrap_or(&self.default_unit_profile);
        let skip_air_wreck = domain == MoveDomain::Air
            && self.map.tile_at(death_tile).is_some_and(|t| {
                matches!(
                    t,
                    rw_types::TerrainKind::DeepWater
                        | rw_types::TerrainKind::ShallowWater
                        | rw_types::TerrainKind::MegastructureCliff
                        | rw_types::TerrainKind::MoltenSlag
                )
            });
        let skip_wreck = skip_air_wreck
            || !self
                .pathing
                .is_tile_passable_ext(death_tile, domain, profile.over_cliff);
        if !skip_wreck && profile.wreck_credit_value > 0 {
            let (remaining_credits, max_credits) =
                (profile.wreck_credit_value, profile.wreck_credit_value);
            let _ = self.wrecks.insert_with(|id| WreckState {
                id,
                creation_seq: identity,
                unit_type,
                pos,
                heading,
                remaining_credits,
                max_credits,
                decay_ticks: WRECK_DECAY_TICKS,
            });
        }
    }

    pub(crate) fn tick_carrier_crashes(&mut self, events: &mut TickEvents) {
        let mut idx = 0;
        while idx < self.carrier_crashes.len() {
            let crash = &mut self.carrier_crashes[idx];
            // Contact is tested before integrating the next descent step.
            if crash.height_px > Fixed::ZERO {
                let moving = crash.vel != Vec2Fx::ZERO;
                crash.fall_speed += if moving {
                    Fixed::from_ratio(17, 1000)
                } else {
                    Fixed::from_ratio(6, 100)
                };
                crash.height_px -= crash.fall_speed;
                crash.pos = self
                    .map
                    .clamp_world_pos(crash.pos + crash.vel.scale(SIM_DT_FX));
                idx += 1;
                continue;
            }
            let crash = self.carrier_crashes.remove(idx);
            self.spawn_wreck(
                crash.creation_seq,
                crash.unit_type,
                crash.domain,
                crash.pos,
                crash.heading,
            );
            let impact = self.map.clamp_world_pos(
                crash.pos - sampled_axis(crash.heading).scale(Fixed::from_ratio(9, 20)),
            );
            for pid in crash.passengers {
                let Some(passenger) = self.units.get_mut(pid) else {
                    continue;
                };
                if passenger.transported_by != Some(crash.carrier) {
                    continue;
                }
                passenger.transported_by = None;
                passenger.pos = impact;
                self.destroy_unit_inner_with_team(
                    pid,
                    crash.killer,
                    crash.killer_team,
                    true,
                    events,
                );
            }
        }
    }

    /// Destroys a unit, spawns a reclaimable wreck, handles transport passenger death rules,
    /// and records death heat for `@pathing`'s `DangerMap`.
    pub(crate) fn destroy_unit(
        &mut self,
        unit_id: UnitId,
        killer: Option<UnitId>,
        events: &mut TickEvents,
    ) {
        self.destroy_unit_inner(unit_id, killer, true, events);
    }

    pub(crate) fn destroy_unit_inner(
        &mut self,
        unit_id: UnitId,
        killer: Option<UnitId>,
        allow_death_nuke: bool,
        events: &mut TickEvents,
    ) {
        let killer_team = killer.and_then(|kid| self.units.get(kid).map(|k| k.team));
        self.destroy_unit_inner_with_team(unit_id, killer, killer_team, allow_death_nuke, events);
    }

    #[expect(
        clippy::too_many_lines,
        reason = "iterative unit destruction pipeline handles death heat, wrecks, passengers, spatial Fabricator chains, and death-nuke shockwaves"
    )]
    pub(crate) fn destroy_unit_inner_with_team(
        &mut self,
        unit_id: UnitId,
        killer: Option<UnitId>,
        killer_team: Option<TeamId>,
        allow_death_nuke: bool,
        events: &mut TickEvents,
    ) {
        let mut queue: VecDeque<(UnitId, Option<UnitId>, Option<TeamId>, bool)> = VecDeque::new();
        queue.push_back((unit_id, killer, killer_team, allow_death_nuke));
        let mut spatial_refreshed = false;
        let mode_allows_death_nuke = self.nukes_allowed();

        while let Some((cur_id, cur_killer, cur_killer_team, cur_allow_nuke)) = queue.pop_front() {
            let resolved_killer_team = cur_killer
                .and_then(|kid| self.units.get(kid).map(|k| k.team))
                .or(cur_killer_team);
            let feet = self.death_feet(cur_id, events);
            let Some(dead) = self.take_unit(cur_id) else {
                continue;
            };
            // Refund paid upfront production/upgrade/work queue items to each item's payer
            // on destruction (matching removal/reclaim/transfer cleanup).
            if !dead.under_construction && dead.team != NEUTRAL_TEAM {
                self.refund_removed_unit_queued_work(&dead);
            }
            if let Some(kid) = cur_killer
                && let Some(k) = self.units.get_mut(kid)
                && Self::are_teams_hostile(k.team, dead.team)
            {
                k.kills = k.kills.saturating_add(1);
            }
            // Record friendly death heat for team's DangerMap so future squads flank around ambushes!
            let death_tile = self.map.clamp_tile(self.map.world_to_tile(dead.pos));
            if let Some(heat_buf) = self.pending_death_heat.get_mut(usize::from(dead.team.0)) {
                let cost_heat = u16::try_from((dead.max_hp / 4).clamp(25, 400)).unwrap_or(100);
                heat_buf.push((death_tile, cost_heat));
            }

            let death_ev = UnitDeathEvent {
                unit: dead.id,
                unit_type: dead.unit_type,
                team: dead.team,
                pos: dead.pos,
                killer: cur_killer,
                killer_team: resolved_killer_team,
                actor_stealth: dead.is_stealth,
            };
            events.deaths.push(death_ev.clone());
            if !dead.under_construction {
                self.pending_hook_deaths.push(death_ev);
            }

            let effects = self.work_rules(dead.unit_type);
            let explode = effects.explode_on_death.unwrap_or(true);
            let airborne = self.combat_domain(&dead) == MoveDomain::Air;
            let (death_tier, death_radius, death_ticks) = if dead.max_hp >= 4_000 {
                (ExplosionTier::Experimental, Fixed::from_ratio(21, 5), 30)
            } else if dead.max_hp >= 1_500 {
                (ExplosionTier::Large, Fixed::from_ratio(14, 5), 22)
            } else if dead.max_hp >= 400 {
                (ExplosionTier::Medium, Fixed::from_ratio(9, 5), 16)
            } else {
                (ExplosionTier::Small, Fixed::from_ratio(6, 5), 12)
            };
            if explode {
                self.emit_visual_effect(
                    VisualEffectKind::Explosion {
                        pos: dead.pos,
                        radius: death_radius,
                        tier: death_tier,
                    },
                    death_ticks,
                    Some(dead.team),
                    dead.is_stealth,
                    events,
                );
            }
            // CB-020: Copy only the needed scalar fields instead of deep-cloning the full
            // 128-field `UnitSimProfile` (including 7 heap `Vec`s) on every unit death.
            let (
                transport_capacity,
                kill_passengers_on_death,
                death_explosion_damage,
                death_explosion_radius,
                death_explosion_friendly_fire,
                death_explosion_expand_ticks,
                nuke_on_death,
                nuke_on_death_damage,
                nuke_on_death_radius,
                nuke_on_death_disable_when_no_nuke,
            ) = {
                let p = self.profile_for(dead.unit_type);
                (
                    p.transport_capacity,
                    p.kill_passengers_on_death,
                    p.death_explosion_damage,
                    p.death_explosion_radius,
                    p.death_explosion_friendly_fire,
                    p.death_explosion_expand_ticks,
                    p.nuke_on_death,
                    p.nuke_on_death_damage,
                    p.nuke_on_death_radius,
                    p.nuke_on_death_disable_when_no_nuke,
                )
            };
            let aft = dead.cargo_release_position();
            let mut dead_passengers = dead.passengers;
            // Lethal damage leaves a falling airframe. Direct removal commands
            // bypass damage and retain their immediate cargo cleanup.
            // DE023: Defer crash handling until AFTER death explosions / death nukes fire.
            let deferred_crash = if dead.hp <= 0
                && !dead.under_construction
                && matches!(dead.move_domain, MoveDomain::Air | MoveDomain::Hover)
                && dead.altitude > Fixed::ZERO
                && transport_capacity > 0
                && kill_passengers_on_death
                && self.work_rules(dead.unit_type).hover_bob.is_none()
                && self.work_rules(dead.unit_type).submerge_bob.is_none()
                && let Some(flight) = dead.vertical_flight.as_deref()
            {
                self.carrier_crashes.push(crate::world::CarrierCrash {
                    creation_seq: dead.creation_seq,
                    carrier: dead.id,
                    domain: dead.move_domain,
                    unit_type: dead.unit_type,
                    pos: dead.pos,
                    vel: dead.vel,
                    heading: dead.heading,
                    height_px: flight.height_px,
                    fall_speed: flight.fall_speed,
                    passengers: core::mem::take(&mut dead_passengers),
                    killer: cur_killer,
                    killer_team: resolved_killer_team,
                });
                true
            } else {
                false
            };
            if !deferred_crash {
                if !dead.under_construction && dead.team != NEUTRAL_TEAM {
                    let ux = crate::pixel::pixels(dead.pos.x);
                    let uy = crate::pixel::pixels(dead.pos.y);
                    for [lx, ly] in feet {
                        let lpos = Vec2Fx::new(crate::pixel::tiles(lx), crate::pixel::tiles(ly));
                        if !self.is_over_liquid_at(lpos) {
                            self.try_add_ground_mark(
                                lx,
                                ly,
                                crate::world::GroundMarkCategory::Normal,
                            );
                        }
                    }
                    let dry = !self.is_water_or_under_bridge_at(dead.pos);
                    if explode && effects.death_smoke.unwrap_or(true) && dry && !airborne {
                        self.spawn_explosion_emitters(dead.pos);
                    }
                    if explode && !effects.hide_scorch_mark && dry && !airborne {
                        let _ = self.try_add_ground_mark(
                            ux,
                            uy,
                            crate::world::GroundMarkCategory::Normal,
                        );
                    }
                    self.spawn_wreck(
                        dead.creation_seq,
                        dead.unit_type,
                        dead.move_domain,
                        dead.pos,
                        dead.heading,
                    );
                }

                for pid in self.release_manifest(dead.unit_type, dead_passengers, aft) {
                    queue.push_back((pid, cur_killer, resolved_killer_team, cur_allow_nuke));
                }
            }

            // Non-nuclear death explosion (e.g. Fabricators T1 350 / T2 450 / T3 850 AoE
            // r=4.5t with friendly fire). Expanding death waves (`G11`: 35 ticks) share the
            // expanding shockwave pipeline with `MatchHeight` domain at `z = 0` (`G12`).
            if cur_allow_nuke
                && !dead.under_construction
                && death_explosion_damage > 0
                && death_explosion_radius > Fixed::ZERO
            {
                let blast_r = death_explosion_radius;
                let base_dmg = death_explosion_damage;
                let friendly_fire = death_explosion_friendly_fire;
                self.emit_visual_effect(
                    VisualEffectKind::Explosion {
                        pos: dead.pos,
                        radius: blast_r,
                        tier: ExplosionTier::Large,
                    },
                    24,
                    Some(dead.team),
                    false,
                    events,
                );
                if death_explosion_expand_ticks > 0 {
                    self.active_nuke_waves.push(crate::world::NukeShockwave {
                        team: dead.team,
                        source: Some(dead.id),
                        source_owner: Some(dead.owner),
                        pos: dead.pos,
                        blast_radius: blast_r,
                        core_damage: base_dmg,
                        born_tick: self.tick,
                        defer_first_tick: self.in_instant_shot_pass,
                        age_ticks: 0,
                        duration_ticks: death_explosion_expand_ticks,
                        impact_height_px: 0.0,
                        area_domain: rw_types::AreaDamageDomain::MatchHeight,
                        friendly_fire,
                        hits_underwater_always: false,
                        already_hit: Vec::new(),
                        already_hit_trees: Vec::new(),
                    });
                } else {
                    if !spatial_refreshed && !self.units.is_empty() {
                        self.rebuild_spatial_grid();
                        spatial_refreshed = true;
                    }
                    let mut hits = Vec::new();
                    let blast = AreaHit {
                        radius: blast_r,
                        min_radius_px: 0.0,
                        damage: base_dmg,
                        no_falloff: false,
                        from_edge: false,
                    };
                    let origin_x = crate::pixel::pixels(dead.pos.x);
                    let origin_y = crate::pixel::pixels(dead.pos.y);
                    self.for_each_combat_target(dead.pos, blast_r, |node, hit| {
                        if node.unit_id == dead.id {
                            return;
                        }
                        let Some(u) = self.units.get(node.unit_id) else {
                            return;
                        };
                        if !area_domain_allows(
                            rw_types::AreaDamageDomain::MatchHeight,
                            0.0,
                            self.combat_domain(u) == MoveDomain::Air,
                        ) {
                            return;
                        }
                        if !area_depth_allows(unit_vertical_height_px(u), 0.0, false) {
                            return;
                        }
                        if !friendly_fire && !Self::are_teams_hostile(dead.team, node.team) {
                            return;
                        }
                        let dx = crate::pixel::pixels(node.pos.x) - origin_x;
                        let dy = crate::pixel::pixels(node.pos.y) - origin_y;
                        let dist_px = (dx * dx + dy * dy).sqrt();
                        let Some(dmg) = blast.damage_at(dist_px, node.radius) else {
                            return;
                        };
                        hits.push((hit, dmg));
                    });
                    hits.sort_by_key(|&(uid, _)| uid);
                    for (uid, dmg) in hits {
                        let hit = PendingDamage {
                            target: uid,
                            attacker: Some(dead.id),
                            attacker_team: Some(dead.team),
                            weapon: None,
                            amount: dmg,
                            shield_pierce_pct: 0,
                            building_damage_mult_pct: 100,
                            shield_damage_mult_pct: 100,
                            shield_defection_mult_pct: 100,
                            armour_ignore_amount: 0,
                        };
                        if let DamageOutcome::Killed(next_kt) =
                            self.apply_damage_no_death(&hit, events)
                        {
                            queue.push_back((uid.unit, Some(dead.id), next_kt, true));
                        }
                    }
                    let r_px = crate::pixel::pixels(blast_r);
                    self.apply_area_damage_to_trees(
                        dead.pos,
                        None,
                        r_px,
                        r_px,
                        f32::from_bits(Single::from_int(base_dmg)),
                        false,
                        false,
                        None,
                    );
                }
            }

            // Per-unit death-nuke rule (`Experimental Spider` & `Modular Spider` 4400/10t,
            // `Carrier` 4000/6.5t, `Laboratory` 5400/12.5t), honoring `nuke_on_death_disable_when_no_nuke`
            // and `NoNukesTactical` (`death_nuke_enabled = "false"`). Emits a 75-tick expanding
            // shockwave + `15t/360t` impact fog revealer (identical to Silo nukes, zero recursion).
            if cur_allow_nuke
                && !dead.under_construction
                && nuke_on_death
                && mode_allows_death_nuke
                && (self.config.nukes_enabled || !nuke_on_death_disable_when_no_nuke)
            {
                let blast_radius = nuke_on_death_radius;
                let core_damage = nuke_on_death_damage;
                self.trigger_nuke_detonation(
                    dead.team,
                    Some(dead.id),
                    Some(dead.owner),
                    dead.pos,
                    blast_radius,
                    core_damage,
                    true,
                    events,
                );
            }
        }
    }

    /// Reserve one warhead while the silo prepares the launch.
    /// Spawns a height-100 sourceless descending nuclear warhead for `SandboxDropNuke` (`NU008`).
    pub(crate) fn spawn_sandbox_drop_nuke(&mut self, team: TeamId, target: Vec2Fx) {
        let spawn_seq = self.allocate_object();
        let _ = self.projectiles.insert_with(|id| ProjectileState {
            id,
            strategic_flight: Some(crate::projectile::StrategicFlight {
                acceleration: Fixed::from_ratio(3, 50),
                max_speed: Fixed::from_ratio(81, 10),
                move_height: Fixed::from_int(4),
                apex: Fixed::from_ratio(11, 2),
                fog_reveal_triggered: true,
                ..Default::default()
            }),
            ground_flight: None,
            tracking_offset: Vec2Fx::ZERO,
            beam: None,
            spawn_seq,
            weapon_id: WeaponId(0),
            kind: ProjectileKind::Nuke,
            team,
            source: UnitId {
                index: u32::MAX,
                generation: 0,
            },
            source_owner: None,
            source_stealth: false,
            source_submerged: false,
            source_pos: target,
            target_unit: None,
            target_slot: None,
            target_nuke: None,
            pos: target,
            prev_pos: target,
            origin_pos: target,
            vel: Vec2Fx::ZERO,
            target_pos: target,
            speed: Fixed::from_ratio(3, 10),
            damage: 5_400,
            splash_radius: Fixed::from_ratio(25, 2),
            shield_pierce_pct: 0,
            building_damage_mult_pct: 100,
            shield_damage_mult_pct: 100,
            deflectable: false,
            elapsed_ticks: 0,
            deflection_hp_centi: 0,
            shield_defection_mult_pct: 100,
            armour_ignore_amount: 0,
            area_damage_no_falloff: false,
            splash_damage: None,
            spawn_unit_on_impact: None,
            apex_reached: true,
            drift_phase: None,
            pod_stage: None,
            hits_submerged: false,
            splash_hits_all_domains: true,
            is_flame: false,
            homing_turn_rate: 0,
            remaining_ticks: 99_999,
            is_air_target_only: false,
            altitude: Fixed::from_int(5),
            friendly_fire: true,
            source_creation_seq: 0,
            source_rng_counter: 0,
            expiry_depth: 0,
            weapon_authored: false,
        });
    }

    /// Returns the strategic launch minimum and optional maximum range in pixels
    /// for `unit_type`, sourced from its `nuke_spec` and `LaunchNuke` ability/profile.
    #[must_use]
    pub fn nuke_launch_range_bounds_px(
        &self,
        unit_type: rw_types::UnitTypeId,
    ) -> Option<(f32, Option<f32>)> {
        let profile = self.profile_for(unit_type);
        let spec = profile.nuke_spec?;
        let min_px = crate::pixel::pixels(spec.min_range);
        let max_px = self.nuke_launch_max_range_px(unit_type, None);
        Some((min_px, max_px))
    }

    /// Returns `true` when `silo_id` can launch a strategic warhead at `target`,
    /// enforcing the exact binary32 squared pixel bounds `[min_px, max_px]` on unclamped `target`.
    #[must_use]
    pub fn can_launch_nuke_at(&self, silo_id: UnitId, target: Vec2Fx) -> bool {
        if !self.nukes_allowed() || !self.config.nukes_enabled {
            return false;
        }
        let Some(silo) = self.units.get(silo_id) else {
            return false;
        };
        if silo.under_construction || silo.is_embarked() || silo.stored_nukes == 0 {
            return false;
        }
        self.nuke_launch_target_in_range(silo, target, None)
    }

    pub(crate) fn nuke_launch_max_range_px(
        &self,
        unit_type: rw_types::UnitTypeId,
        ability_range: Option<Fixed>,
    ) -> Option<f32> {
        if let Some(range) = ability_range
            && range > Fixed::ZERO
        {
            return Some(crate::pixel::pixels(range));
        }
        if let Some(ab) = self.unit_abilities(unit_type).find(|ab| {
            ab.effect_kind() == rw_types::AbilityEffect::LaunchNuke && ab.range > Fixed::ZERO
        }) {
            return Some(crate::pixel::pixels(ab.range));
        }
        self.profile_for(unit_type)
            .max_attack_range_px_bits
            .map(f32::from_bits)
            .filter(|&r| r > 0.0_f32)
    }

    pub(crate) fn nuke_launch_target_in_range(
        &self,
        silo: &crate::unit::UnitState,
        target: Vec2Fx,
        ability_range: Option<Fixed>,
    ) -> bool {
        let Some(spec) = self.profile_for(silo.unit_type).nuke_spec else {
            return false;
        };
        let dx = crate::pixel::pixels(silo.pos.x) - crate::pixel::pixels(target.x);
        let dy = crate::pixel::pixels(silo.pos.y) - crate::pixel::pixels(target.y);
        let d_sq = dx * dx + dy * dy;
        let min_px = crate::pixel::pixels(spec.min_range);
        if d_sq < min_px * min_px {
            return false;
        }
        if let Some(max_px) = self.nuke_launch_max_range_px(silo.unit_type, ability_range)
            && d_sq > max_px * max_px
        {
            return false;
        }
        true
    }

    pub(crate) fn handle_launch_nuke(
        &mut self,
        team: TeamId,
        silo_id: UnitId,
        target: Vec2Fx,
        _events: &mut TickEvents,
    ) -> bool {
        if !self.nukes_allowed() || !self.config.nukes_enabled {
            return false;
        }
        let Some(silo) = self.units.get(silo_id) else {
            return false;
        };
        if silo.team != team
            || silo.under_construction
            || silo.is_embarked()
            || silo.stored_nukes == 0
        {
            return false;
        }
        if !self.nuke_launch_target_in_range(silo, target, None) {
            return false;
        }
        let silo_owner = silo.owner;
        let weapon_id = silo
            .turrets
            .first()
            .map(|t| t.weapon_id)
            .or_else(|| {
                self.registry
                    .weapons
                    .iter()
                    .find(|w| w.kind == ProjectileKind::Nuke)
                    .map(|w| w.id)
            })
            .unwrap_or(WeaponId(0));
        let Some(silo) = self.units.get_mut(silo_id) else {
            return false;
        };
        silo.stored_nukes -= 1;
        // T07/CB-016: Each accepted target enters the producer queue at high priority
        // (3.5s = 210 ticks) and is player-cancelable with warhead ammo refund.
        self.enqueue_work_item(
            silo_id,
            crate::actions::ActionWorkItem::new(
                0,
                crate::actions::ActionWorkKind::LaunchNuke { target, weapon_id },
                0,
                silo_owner,
                1.0_f32 / (3.5_f32 * 60.0_f32),
                true,
                true,
                false,
            ),
        );
        true
    }

    pub(crate) fn launch_warhead(
        &mut self,
        silo_id: UnitId,
        launch: PendingNukeLaunch,
        events: &mut TickEvents,
    ) {
        let Some(silo) = self.units.get(silo_id) else {
            return;
        };
        let Some(spec) = self.profile_for(silo.unit_type).nuke_spec else {
            return;
        };
        let (team, silo_owner, silo_stealth, silo_submerged, silo_pos) = (
            silo.team,
            Some(silo.owner),
            silo.is_stealth,
            silo.is_submerged,
            silo.pos,
        );
        let pos = silo_pos + sampled_axis(AngleFx::QUARTER_TURN).scale(Fixed::from_ratio(1, 5));
        self.begin_weapon_fire(silo_id);
        let spawn_seq = self.prepare_projectile(silo_id);
        let projectile = self.projectiles.insert_with(|id| ProjectileState {
            id,
            strategic_flight: Some(crate::projectile::StrategicFlight {
                acceleration: spec.acceleration,
                max_speed: spec.travel_speed,
                move_height: spec.move_height,
                apex: spec.apex,
                ..Default::default()
            }),
            ground_flight: None,
            tracking_offset: Vec2Fx::ZERO,
            beam: None,
            spawn_seq,
            weapon_id: launch.weapon_id,
            kind: ProjectileKind::Nuke,
            team,
            source: silo_id,
            source_owner: silo_owner,
            source_stealth: silo_stealth,
            source_submerged: silo_submerged,
            source_pos: silo_pos,
            target_unit: None,
            target_slot: None,
            target_nuke: None,
            pos,
            prev_pos: pos,
            origin_pos: pos,
            vel: Vec2Fx::ZERO,
            target_pos: launch.target,
            speed: spec.launch_speed,
            damage: spec.core_damage,
            splash_radius: spec.blast_radius,
            shield_pierce_pct: 0,
            building_damage_mult_pct: 100,
            shield_damage_mult_pct: 100,
            deflectable: false,
            elapsed_ticks: 0,
            deflection_hp_centi: 0,
            shield_defection_mult_pct: 100,
            armour_ignore_amount: 0,
            area_damage_no_falloff: false,
            splash_damage: spec.splash_damage,
            spawn_unit_on_impact: None,
            apex_reached: false,
            drift_phase: None,
            pod_stage: None,
            hits_submerged: false,
            splash_hits_all_domains: true,
            is_flame: false,
            homing_turn_rate: 0,
            remaining_ticks: 99_999,
            is_air_target_only: false,
            altitude: Fixed::ZERO,
            friendly_fire: true,
            source_creation_seq: 0,
            source_rng_counter: 0,
            expiry_depth: 0,
            weapon_authored: true,
        });
        events.shots.push(WeaponFiredEvent {
            shooter: silo_id,
            actor_team: team,
            actor_stealth: silo_stealth,
            weapon: launch.weapon_id,
            kind: ProjectileKind::Nuke,
            origin: pos,
            shooter_pos: pos,
            target_pos: launch.target,
            target_unit: None,
            projectile,
        });
        self.emit_visual_effect(
            VisualEffectKind::MuzzleFlash {
                pos,
                angle: (launch.target - pos).angle(),
                style: WeaponVisualStyle::ThermonuclearWarhead,
            },
            12,
            Some(team),
            silo_stealth,
            events,
        );
    }

    fn tick_wrecks(&mut self) {
        let mut expired = core::mem::take(&mut self.tick_scratch.expired_wrecks);
        expired.clear();
        for w in self.wrecks.dense_slice_mut() {
            w.decay_ticks = w.decay_ticks.saturating_sub(1);
            if w.decay_ticks == 0 || w.remaining_credits <= 0 {
                expired.push(w.id);
            }
        }
        for &id in &expired {
            let _ = self.wrecks.remove(id);
        }
        self.tick_scratch.expired_wrecks = expired;
    }

    /// Live vertical combat layer derived from signed binary32 height, active movement domain,
    /// and the profile's explicit [`crate::specs::CombatLayerModel`].
    #[inline]
    #[must_use]
    pub fn live_combat_layer(&self, target: &crate::unit::UnitState) -> crate::specs::CombatLayer {
        if !self.has_non_air_jet_model
            && target.move_domain != MoveDomain::Air
            && !target.is_submerged
            && target.altitude == Fixed::ZERO
            && target.submerge_depth == Fixed::ZERO
            && target.exact_height_px_bits.is_none()
            && target.vertical_flight.is_none()
        {
            return crate::specs::CombatLayer::Surface;
        }
        classify_unit_live_layer(
            target,
            self.profile_for(target.unit_type),
            self.work_rules.get(target.unit_type.0),
        )
    }

    /// A transport below the four-pixel landing threshold is a ground target, while any
    /// airborne Air unit at or above 4 px is an air target (`P10`/`P1-13`).
    pub(crate) fn combat_domain(&self, target: &crate::unit::UnitState) -> MoveDomain {
        match self.live_combat_layer(target) {
            crate::specs::CombatLayer::Air => MoveDomain::Air,
            crate::specs::CombatLayer::Underwater => MoveDomain::Naval,
            crate::specs::CombatLayer::Surface => {
                if target.move_domain == MoveDomain::Air {
                    MoveDomain::Land
                } else {
                    target.move_domain
                }
            }
        }
    }

    /// Evaluates weapon engagement against a live target unit using exact binary32 height
    /// and live combat-layer classification (`P1-13`).
    #[inline]
    pub(crate) fn can_weapon_engage_unit(
        &self,
        shooter_submerged: bool,
        can_attack_not_touching_water: bool,
        target: &crate::unit::UnitState,
        target_pos: Vec2Fx,
        weapon: &rw_types::WeaponProto,
        w_prof: crate::specs::WeaponSimProfile,
    ) -> bool {
        let layer = self.live_combat_layer(target);
        let target_domain = match layer {
            crate::specs::CombatLayer::Air => MoveDomain::Air,
            crate::specs::CombatLayer::Underwater => MoveDomain::Naval,
            crate::specs::CombatLayer::Surface => {
                if target.move_domain == MoveDomain::Air {
                    MoveDomain::Land
                } else {
                    target.move_domain
                }
            }
        };
        let target_submerged = layer == crate::specs::CombatLayer::Underwater;
        let target_height_px = unit_vertical_height_px(target);
        self.can_weapon_engage_domain_submerge_px(
            shooter_submerged,
            can_attack_not_touching_water,
            target_domain,
            target_pos,
            target_height_px,
            target_submerged,
            weapon,
            w_prof,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "evaluates live water contact (z <= 2 px), submerge depth, and domain gates in binary32"
    )]
    #[inline]
    pub(crate) fn can_weapon_engage_domain_submerge_px(
        &self,
        shooter_submerged: bool,
        can_attack_not_touching_water: bool,
        target_domain: MoveDomain,
        target_pos: Vec2Fx,
        target_height_px: f32,
        target_submerged: bool,
        weapon: &rw_types::WeaponProto,
        w_prof: crate::specs::WeaponSimProfile,
    ) -> bool {
        // P1-13: Air -> Underwater -> Surface with live water contact `waterAt(x,y) && z <= 2.0f`.
        // Raw Naval domain must never substitute for water contact when dry targeting is forbidden.
        if target_domain == MoveDomain::Air && !target_submerged {
            if shooter_submerged || w_prof.submerged_target_only {
                return false;
            }
            return weapon.can_target_domains.contains(&MoveDomain::Air);
        }
        if target_submerged {
            if w_prof.hits_submerged_only_when_submerged && !shooter_submerged {
                return false;
            }
            return w_prof.hits_submerged;
        }
        if w_prof.submerged_target_only {
            return false;
        }
        let is_water_only_weapon = !weapon.can_target_domains.contains(&MoveDomain::Land)
            && !weapon.can_target_domains.contains(&MoveDomain::Hover)
            && !weapon.can_target_domains.contains(&MoveDomain::Air);
        if !can_attack_not_touching_water || shooter_submerged || is_water_only_weapon {
            let touching_water =
                target_height_px <= 2.0_f32 && self.is_water_or_under_bridge_at(target_pos);
            if !can_attack_not_touching_water && !touching_water {
                return false;
            }
            if shooter_submerged || is_water_only_weapon {
                return touching_water;
            }
        }
        weapon.can_target_domains.contains(&target_domain)
    }

    pub(crate) fn submerged_form(&self, u: &crate::UnitState) -> bool {
        self.profile_for(u.unit_type).submerged_form(u)
    }

    pub(crate) fn live_range_override(&self, u: &crate::UnitState) -> Option<Fixed> {
        self.profile_for(u.unit_type).live_range_override(u)
    }

    fn unit_global_attack_range_px(
        &self,
        dense_idx: usize,
        is_submerged: bool,
        is_deployed: bool,
        deployed_range_bonus: Fixed,
        submerged_range_override: Option<Fixed>,
        global_max_range_px: Option<f32>,
    ) -> f32 {
        let u = &self.units.dense_slice()[dense_idx];
        let profile = self.profile_for(u.unit_type);
        if let Some(sub_r) = submerged_range_override {
            return crate::pixel::pixels(sub_r);
        }
        if let Some(base_px) = global_max_range_px {
            let bonus_px = if is_deployed
                && profile
                    .turrets
                    .iter()
                    .any(|t| t.can_shoot && t.applies_deployed_range_bonus)
            {
                crate::pixel::pixels(deployed_range_bonus)
            } else {
                0.0_f32
            };
            return base_px + bonus_px;
        }
        if !is_submerged
            && !is_deployed
            && u.modular_slots_used == 0
            && let Some(hot) = self.unit_hot_cache.get(u.unit_type.0)
            && Self::turrets_match_hot_cache(u, profile, hot)
        {
            return crate::pixel::pixels(hot.base_max_weapon_range);
        }
        let mut max_px = 0.0_f32;
        for (t_idx, t) in u.turrets.iter().enumerate() {
            let sock = t.socket(t_idx);
            if t.attachment.is_none() && profile.turret_spec_ref(sock).is_some_and(|s| !s.can_shoot)
            {
                continue;
            }
            let wid = effective_turret_weapon_id(profile, t, t_idx, is_submerged);
            let Some(w) = self.weapon_proto(wid) else {
                continue;
            };
            if matches!(w.kind, ProjectileKind::Nuke | ProjectileKind::AntiNuke) {
                continue;
            }
            let wp = self.weapon_profile_for(wid);
            if !weapon_usable_in_submerge_state(is_submerged, wp) {
                continue;
            }
            let mut r = wp.effective_range;
            if is_deployed
                && profile
                    .turrets
                    .get(sock)
                    .is_none_or(|ts| ts.applies_deployed_range_bonus)
            {
                r = r.saturating_add(deployed_range_bonus);
            }
            max_px = max_px.max(crate::pixel::pixels(r));
        }
        max_px
    }

    /// Computes the live binary32 XYZ muzzle position in world pixels for `unit_id`'s `slot`
    /// under `origin_mode` and latched alternation state (`P1-17`).
    #[must_use]
    pub fn mount_muzzle_xyz_px(
        &self,
        unit_id: UnitId,
        slot: usize,
        origin_mode: rw_types::WeaponOrigin,
        latched_barrel_odd: bool,
    ) -> Option<(f32, f32, f32)> {
        let u = self.units.get(unit_id)?;
        let t = u.turrets.get(slot)?;
        let profile = self.profile_for(u.unit_type);
        let spec = profile.turret_spec_for(t.socket(slot), t.weapon_id)?;
        Some(compute_mount_muzzle_xyz_px(
            u,
            profile,
            slot,
            &spec,
            origin_mode,
            latched_barrel_odd,
        ))
    }

    /// Runs one mount target assignment pass on `unit_id` (staging targets onto every mount
    /// prior to per-mount validation and firing; `P1-18`).
    #[expect(
        clippy::too_many_lines,
        reason = "collects shooter context and topological mount order before staging assignment"
    )]
    pub fn run_mount_target_assignment(&mut self, unit_id: UnitId) {
        let Some(idx) = self.units.dense_index_of(unit_id) else {
            return;
        };
        let (
            unit_type,
            team,
            shooter_pos,
            shooter_domain,
            heading,
            altitude,
            is_submerged,
            is_deployed,
            shooter_radius,
            turret_count,
            primary_target_r,
        ) = {
            let Some(u) = self.units.get_dense(idx) else {
                return;
            };
            (
                u.unit_type,
                u.team,
                u.pos,
                u.move_domain,
                u.heading,
                u.altitude,
                self.submerged_form(u),
                u.is_deployed,
                u.radius,
                u.turrets.len(),
                u.primary_target.map(|unit| CombatTarget {
                    unit,
                    slot: u.primary_target_slot,
                }),
            )
        };
        if turret_count == 0 {
            return;
        }
        let profile = self
            .unit_profiles
            .get(unit_type.0)
            .unwrap_or(&self.default_unit_profile);
        let deployed_range_bonus = if is_deployed {
            profile.deployed_range_bonus
        } else {
            Fixed::ZERO
        };
        let submerged_range_override = self.live_range_override(&self.units.dense_slice()[idx]);
        let global_max_range_px = profile.max_attack_range_px_bits.map(f32::from_bits);
        let is_melee = profile.is_melee;
        let unit_can_attack_not_touching_water = profile.can_attack_not_touching_water;
        let can_attack_land = profile.can_attack_land_while_flying
            || is_deployed
            || if self.units.dense_slice()[idx].vertical_flight.is_some() {
                altitude <= Fixed::from_ratio(1, 4)
            } else {
                altitude <= Fixed::ONE
            };
        let shooter_elev = if !self.config.elevation_tactics
            || self.elevation_span == 0
            || shooter_domain == MoveDomain::Air
        {
            0
        } else {
            let st = self.map.clamp_tile(self.map.world_to_tile(shooter_pos));
            self.map.elevation_at(st).unwrap_or(1)
        };
        let idle_scan = matches!(self.units.dense_slice()[idx].order, UnitOrder::Idle);
        let has_modules = self
            .units
            .dense_slice()
            .iter()
            .any(|u| u.modular_slots_used > 0);
        let global_r_px = self.unit_global_attack_range_px(
            idx,
            is_submerged,
            is_deployed,
            deployed_range_bonus,
            submerged_range_override,
            global_max_range_px,
        );
        let mut ordered_slots_buf = SlotBuf::<usize, 16>::filled(0, 0);
        let mut ordered_slots_len = 0_usize;
        if turret_count > 1 && profile.turrets.iter().any(|ts| ts.parent_turret.is_some()) {
            compute_topological_turret_order(
                self.units.dense_slice().get(idx),
                profile,
                turret_count,
                &mut ordered_slots_buf,
            );
            ordered_slots_len = turret_count;
        }
        self.assign_mount_targets_at_expiry(
            idx,
            primary_target_r,
            team,
            is_submerged,
            can_attack_land,
            is_melee,
            unit_can_attack_not_touching_water,
            shooter_elev,
            shooter_pos,
            shooter_radius,
            heading,
            deployed_range_bonus,
            submerged_range_override,
            global_max_range_px,
            global_r_px,
            idle_scan,
            has_modules,
            &ordered_slots_buf[..ordered_slots_len],
        );
    }

    /// Transfers target lock and physical turret pose across a mutually reload-linked dual-ammo
    /// mount pair whenever the tracked target transitions domains (e.g. ground lift-off to air or
    /// surface dive to underwater), preventing lost yaw/velocity or assignment pauses.
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        clippy::fn_params_excessive_bools,
        reason = "validates active target domain transition against paired dual-ammo weapon specs"
    )]
    fn handoff_shared_turret_targets(
        &mut self,
        idx: usize,
        team: TeamId,
        is_submerged: bool,
        can_attack_land: bool,
        is_melee: bool,
        unit_can_attack_not_touching_water: bool,
        shooter_elev: u8,
        shooter_pos: Vec2Fx,
        shooter_radius: Fixed,
        heading: AngleFx,
        deployed_range_bonus: Fixed,
        submerged_range_override: Option<Fixed>,
        global_max_range_px: Option<f32>,
    ) {
        let Some((unit_type, turret_count)) = self
            .units
            .get_dense(idx)
            .map(|u| (u.unit_type, u.turrets.len()))
        else {
            return;
        };
        if turret_count < 2 {
            return;
        }
        let profile = self.profile_for(unit_type);
        if !profile
            .turrets
            .iter()
            .any(|ts| ts.linked_reload_turret.is_some())
        {
            return;
        }
        let mut transfers: [(usize, usize); 8] = [(0, 0); 8];
        let mut transfer_len = 0_usize;
        {
            let u = &self.units.dense_slice()[idx];
            for a in 0..turret_count {
                let Some(b) = shared_physical_turret_partner(profile, a) else {
                    continue;
                };
                if a >= b || b >= turret_count {
                    continue;
                }
                let ta = u.turrets[a].target.map(|unit| CombatTarget {
                    unit,
                    slot: u.turrets[a].target_slot,
                });
                let tb = u.turrets[b].target.map(|unit| CombatTarget {
                    unit,
                    slot: u.turrets[b].target_slot,
                });
                let (src, dst, cand) = match (ta, tb) {
                    (Some(c), None) => (a, b, c),
                    (None, Some(c)) => (b, a, c),
                    _ => continue,
                };
                let slot_can_hit = |slot: usize, target: CombatTarget| -> bool {
                    let Some(spec) = profile.turrets.get(slot) else {
                        return false;
                    };
                    let wid = if is_submerged {
                        spec.submerged_weapon_id.unwrap_or(spec.weapon_id)
                    } else {
                        spec.weapon_id
                    };
                    let Some(weapon) = self.weapon_proto(wid) else {
                        return false;
                    };
                    let mut w_prof = self.weapon_profile_for(wid);
                    if is_submerged && !w_prof.hits_submerged && !w_prof.requires_shooter_submerged
                    {
                        return false;
                    }
                    if w_prof.requires_shooter_submerged && !is_submerged {
                        return false;
                    }
                    if w_prof.requires_shooter_surfaced && is_submerged {
                        return false;
                    }
                    if w_prof.requires_shooter_in_water
                        && !self.is_water_or_under_bridge_at(shooter_pos)
                    {
                        return false;
                    }
                    if let Some(sub_r) = submerged_range_override {
                        w_prof.effective_range = sub_r;
                    }
                    if deployed_range_bonus > Fixed::ZERO && spec.applies_deployed_range_bonus {
                        w_prof.effective_range =
                            w_prof.effective_range.saturating_add(deployed_range_bonus);
                    }
                    if is_melee {
                        w_prof.effective_range =
                            w_prof.effective_range.saturating_add(shooter_radius);
                    }
                    let parent_ang = spec
                        .parent_turret
                        .and_then(|p| u.turrets.get(p))
                        .map_or(heading, |pt| pt.world_angle);
                    let rest_world = AngleFx::from_raw(
                        parent_ang
                            .to_raw()
                            .wrapping_add(spec.base_angle_offset.to_raw()),
                    );
                    let strict_arc = !profile.is_fixed_firing && spec.max_traverse_half < 32_768;
                    let slot_not_water = spec
                        .can_attack_not_touching_water
                        .unwrap_or(unit_can_attack_not_touching_water);
                    let slot_limit_max_px = spec.limiting_range_px_bits.map(|bits| {
                        let base = f32::from_bits(bits);
                        if deployed_range_bonus > Fixed::ZERO && spec.applies_deployed_range_bonus {
                            base + crate::pixel::pixels(deployed_range_bonus)
                        } else {
                            base
                        }
                    });
                    let slot_limit_min_px = spec.limiting_min_range_px_bits.map(f32::from_bits);
                    let outer_global_px = global_max_range_px.map(|base| {
                        let b = if let Some(sr) = submerged_range_override {
                            crate::pixel::pixels(sr)
                        } else {
                            base
                        };
                        if deployed_range_bonus > Fixed::ZERO && spec.applies_deployed_range_bonus {
                            b + crate::pixel::pixels(deployed_range_bonus)
                        } else {
                            b
                        }
                    });
                    self.is_valid_weapon_target(
                        team,
                        is_submerged,
                        can_attack_land,
                        is_melee,
                        slot_not_water,
                        shooter_elev,
                        shooter_pos,
                        shooter_radius,
                        rest_world,
                        spec.max_traverse_half,
                        spec.firing_arc_half,
                        strict_arc,
                        outer_global_px,
                        slot_limit_max_px,
                        slot_limit_min_px,
                        target,
                        weapon,
                        w_prof,
                    )
                };
                if !slot_can_hit(src, cand)
                    && slot_can_hit(dst, cand)
                    && transfer_len < transfers.len()
                {
                    transfers[transfer_len] = (src, dst);
                    transfer_len += 1;
                }
            }
        }
        if transfer_len > 0
            && let Some(u) = self.units.get_dense_mut(idx)
        {
            for &(src, dst) in &transfers[..transfer_len] {
                let (
                    target,
                    target_slot,
                    aim_offset,
                    aim_lock,
                    world_angle,
                    world_angle_f32_bits,
                    has_precise_angle,
                    local_angle,
                    yaw_vel_f32_bits,
                    idle_recenter_ticks,
                ) = {
                    let s = &mut u.turrets[src];
                    let out = (
                        s.target.take(),
                        s.target_slot.take(),
                        s.aim_offset,
                        s.aim_lock.take(),
                        s.world_angle,
                        s.world_angle_f32_bits,
                        s.has_precise_angle,
                        s.local_angle,
                        s.yaw_vel_f32_bits,
                        s.idle_recenter_ticks,
                    );
                    s.assignment_ticks = 0;
                    out
                };
                let d = &mut u.turrets[dst];
                d.target = target;
                d.target_slot = target_slot;
                d.aim_offset = aim_offset;
                d.aim_lock = aim_lock;
                d.world_angle = world_angle;
                d.world_angle_f32_bits = world_angle_f32_bits;
                d.has_precise_angle = has_precise_angle;
                d.local_angle = local_angle;
                d.yaw_vel_f32_bits = yaw_vel_f32_bits;
                d.idle_recenter_ticks = idle_recenter_ticks;
            }
        }
    }

    /// Stages per-mount targets on assignment clock expiry (`P1-18`):
    /// - Broadcast mode (`!turret_multi_targeting`): fills all mounts with `primary_target_r`.
    /// - Multi-target mode: visits unslaved mounts accepting legal primary, clearing ONLY rejected
    ///   identical primary references while preserving distinct secondaries; runs AT MOST ONE
    ///   fallback spatial traversal for vacant independent slots (`min(slot_range, scan_range)^2 + 1`,
    ///   strict minimum, strictly better distance); finally copies master targets (including `None`)
    ///   into slaves.
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        clippy::fn_params_excessive_bools,
        reason = "staged per-mount assignment with single fallback scan and slave copy"
    )]
    fn assign_mount_targets_at_expiry(
        &mut self,
        idx: usize,
        primary_target_r: Option<CombatTarget>,
        team: TeamId,
        is_submerged: bool,
        can_attack_land: bool,
        is_melee: bool,
        unit_can_attack_not_touching_water: bool,
        shooter_elev: u8,
        shooter_pos: Vec2Fx,
        shooter_radius: Fixed,
        heading: AngleFx,
        deployed_range_bonus: Fixed,
        submerged_range_override: Option<Fixed>,
        global_max_range_px: Option<f32>,
        global_r_px: f32,
        idle_scan: bool,
        has_modules: bool,
        ordered_slots: &[usize],
    ) {
        let Some((uid, unit_type, turret_count)) = self
            .units
            .get_dense(idx)
            .map(|u| (u.id, u.unit_type, u.turrets.len()))
        else {
            return;
        };
        if turret_count == 0 {
            return;
        }
        let unit_multi_target = self.profile_for(unit_type).turret_multi_targeting;
        if !unit_multi_target {
            if let Some(u) = self.units.get_dense_mut(idx) {
                for t in &mut u.turrets {
                    t.target = primary_target_r.map(|r| r.unit);
                    t.target_slot = primary_target_r.and_then(|r| r.slot);
                }
            }
            return;
        }

        let slot_cap = turret_count;
        let mut staged = SlotBuf::<Option<CombatTarget>, 16>::filled(None, slot_cap);
        let mut is_slave = SlotBuf::<bool, 16>::filled(false, slot_cap);
        let mut parent_of = SlotBuf::<Option<usize>, 16>::filled(None, slot_cap);
        let mut best_d_sq = SlotBuf::<f32, 16>::filled(0.0_f32, slot_cap);
        let mut min_d_sq = SlotBuf::<f32, 16>::filled(0.0_f32, slot_cap);
        let mut vacant = SlotBuf::<bool, 16>::filled(false, slot_cap);

        let scan_range_px =
            crate::pixel::pixels(self.order_stance_scan_radius(uid)).max(global_r_px);
        let mut any_failed = false;
        let mut any_vacant = false;
        let mut max_fallback_r_px = 0.0_f32;

        // Pre-resolve slot specs and evaluate Pass 1 (unslaved mounts against primary R).
        let mut slot_specs = SlotBuf::<Option<crate::TurretSpec>, 16>::filled(None, slot_cap);
        let mut slot_weapon_ids = SlotBuf::<WeaponId, 16>::filled(WeaponId(0), slot_cap);
        let mut slot_origins = SlotBuf::<Vec2Fx, 16>::filled(shooter_pos, slot_cap);
        let mut slot_rest_angles = SlotBuf::<AngleFx, 16>::filled(heading, slot_cap);
        let mut slot_strict_arc = SlotBuf::<bool, 16>::filled(false, slot_cap);
        let mut slot_not_water =
            SlotBuf::<bool, 16>::filled(unit_can_attack_not_touching_water, slot_cap);
        let mut slot_limit_max = SlotBuf::<Option<f32>, 16>::filled(None, slot_cap);
        let mut slot_limit_min = SlotBuf::<Option<f32>, 16>::filled(None, slot_cap);
        let mut slot_outer_global = SlotBuf::<Option<f32>, 16>::filled(None, slot_cap);
        let mut slot_weapon_range_px = SlotBuf::<f32, 16>::filled(0.0_f32, slot_cap);

        {
            let u = &self.units.dense_slice()[idx];
            let profile = self.profile_for(unit_type);
            for slot in 0..slot_cap {
                let t = &u.turrets[slot];
                staged[slot] = t.target.map(|unit| CombatTarget {
                    unit,
                    slot: t.target_slot,
                });
                let Some(spec) = profile.turret_spec_for(t.socket(slot), t.weapon_id) else {
                    continue;
                };
                is_slave[slot] = spec.slave;
                parent_of[slot] = spec.parent_turret;
                let parent_ang = spec
                    .parent_turret
                    .and_then(|p| u.turrets.get(p))
                    .map_or(heading, |pt| pt.world_angle);
                slot_rest_angles[slot] = AngleFx::from_raw(
                    parent_ang
                        .to_raw()
                        .wrapping_add(spec.base_angle_offset.to_raw()),
                );
                // CB-011: Honor `limitingAngle` for all non-fixed-firing root and child mounts.
                slot_strict_arc[slot] = !profile.is_fixed_firing && spec.max_traverse_half < 32_768;
                let is_modular = t.attachment.is_some();
                slot_origins[slot] = if is_modular { t.world_pos } else { shooter_pos };
                slot_not_water[slot] = spec
                    .can_attack_not_touching_water
                    .unwrap_or(unit_can_attack_not_touching_water);
                slot_limit_max[slot] = spec.limiting_range_px_bits.map(|b| {
                    let base = f32::from_bits(b);
                    if deployed_range_bonus > Fixed::ZERO && spec.applies_deployed_range_bonus {
                        base + crate::pixel::pixels(deployed_range_bonus)
                    } else {
                        base
                    }
                });
                slot_limit_min[slot] = spec.limiting_min_range_px_bits.map(f32::from_bits);
                slot_outer_global[slot] = if is_modular {
                    None
                } else {
                    global_max_range_px.map(|base| {
                        let b = if let Some(sr) = submerged_range_override {
                            crate::pixel::pixels(sr)
                        } else {
                            base
                        };
                        if deployed_range_bonus > Fixed::ZERO && spec.applies_deployed_range_bonus {
                            b + crate::pixel::pixels(deployed_range_bonus)
                        } else {
                            b
                        }
                    })
                };
                let wid = if is_modular {
                    t.weapon_id
                } else if is_submerged {
                    spec.submerged_weapon_id.unwrap_or(spec.weapon_id)
                } else {
                    spec.weapon_id
                };
                slot_weapon_ids[slot] = wid;
                let w_prof = self.weapon_profile_for(wid);
                let mut eff_r = if let Some(sub_r) = submerged_range_override {
                    sub_r
                } else {
                    w_prof.effective_range
                };
                if deployed_range_bonus > Fixed::ZERO && spec.applies_deployed_range_bonus {
                    eff_r = eff_r.saturating_add(deployed_range_bonus);
                }
                if is_melee {
                    eff_r = eff_r.saturating_add(shooter_radius);
                }
                slot_weapon_range_px[slot] = crate::pixel::pixels(eff_r);
                slot_specs[slot] = Some(spec);
            }
        }

        let slot_accepts = |slot: usize, cand: CombatTarget| -> bool {
            let Some(spec) = slot_specs[slot] else {
                return false;
            };
            let Some(cand_u) = self.units.get(cand.unit) else {
                return false;
            };
            let Some(cand_pos) = cand_u.target_position(cand.slot) else {
                return false;
            };
            if !Self::are_teams_hostile(team, cand_u.team) || cand_u.is_embarked() {
                return false;
            }
            let cand_layer = self.live_combat_layer(cand_u);
            if !can_attack_land && cand_layer == crate::specs::CombatLayer::Surface {
                return false;
            }
            let slot_wid = slot_weapon_ids[slot];
            let Some(weapon) = self.weapon_proto(slot_wid) else {
                // Non-shooting pivot without weapon proto accepts hostile targets within arc/limits.
                if spec.can_shoot {
                    return false;
                }
                if slot_strict_arc[slot]
                    && !target_in_traverse_arc(
                        slot_origins[slot],
                        cand_pos,
                        slot_rest_angles[slot],
                        spec.max_traverse_half,
                        spec.firing_arc_half,
                    )
                {
                    return false;
                }
                let dx =
                    crate::pixel::pixels(cand_pos.x) - crate::pixel::pixels(slot_origins[slot].x);
                let dy =
                    crate::pixel::pixels(cand_pos.y) - crate::pixel::pixels(slot_origins[slot].y);
                let d_sq = dx * dx + dy * dy;
                if let Some(lim) = slot_limit_max[slot]
                    && d_sq > lim * lim
                {
                    return false;
                }
                if let Some(min_r) = slot_limit_min[slot]
                    && min_r > 0.0_f32
                    && d_sq < min_r * min_r
                {
                    return false;
                }
                return true;
            };
            if matches!(weapon.kind, ProjectileKind::Nuke | ProjectileKind::AntiNuke) {
                return false;
            }
            let mut w_prof = self.weapon_profile_for(slot_wid);
            if is_submerged && !w_prof.hits_submerged && !w_prof.requires_shooter_submerged {
                return false;
            }
            if w_prof.requires_shooter_submerged && !is_submerged {
                return false;
            }
            if w_prof.requires_shooter_surfaced && is_submerged {
                return false;
            }
            if w_prof.requires_shooter_in_water && !self.is_water_or_under_bridge_at(shooter_pos) {
                return false;
            }
            if let Some(sub_r) = submerged_range_override {
                w_prof.effective_range = sub_r;
            }
            if deployed_range_bonus > Fixed::ZERO && spec.applies_deployed_range_bonus {
                w_prof.effective_range =
                    w_prof.effective_range.saturating_add(deployed_range_bonus);
            }
            if is_melee {
                w_prof.effective_range = w_prof.effective_range.saturating_add(shooter_radius);
            }
            self.is_valid_weapon_target(
                team,
                is_submerged,
                can_attack_land,
                is_melee,
                slot_not_water[slot],
                shooter_elev,
                slot_origins[slot],
                shooter_radius,
                slot_rest_angles[slot],
                spec.max_traverse_half,
                spec.firing_arc_half,
                slot_strict_arc[slot],
                slot_outer_global[slot],
                slot_limit_max[slot],
                slot_limit_min[slot],
                cand,
                weapon,
                w_prof,
            )
        };

        for slot in 0..slot_cap {
            if is_slave[slot] {
                continue;
            }
            if let Some(r) = primary_target_r
                && slot_accepts(slot, r)
            {
                staged[slot] = Some(r);
                continue;
            }
            any_failed = true;
            if staged[slot] == primary_target_r {
                staged[slot] = None;
            } else if let Some(prev_sec) = staged[slot]
                && !slot_accepts(slot, prev_sec)
            {
                // CB-022: Vacate stale/dead/invalid retained secondary targets before Pass 2
                // fallback scan so the turret refills immediately instead of idling 20–29 ticks.
                staged[slot] = None;
            }
        }

        if any_failed {
            let max_target_r_px = crate::pixel::pixels(self.max_target_radius);
            let shooter_r_px = crate::pixel::pixels(shooter_radius);
            let has_downhill_bonus =
                self.config.elevation_tactics && self.elevation_span > 0 && shooter_elev > 0;
            for slot in 0..slot_cap {
                if !is_slave[slot] && staged[slot].is_none() && slot_specs[slot].is_some() {
                    let slot_r = slot_limit_max[slot]
                        .unwrap_or(slot_weapon_range_px[slot])
                        .min(scan_range_px);
                    let mut bound = slot_r.max(0.0_f32);
                    if has_downhill_bonus {
                        bound = bound * 1.08_f32 + max_target_r_px;
                    }
                    if is_melee {
                        bound += shooter_r_px + max_target_r_px;
                    }
                    best_d_sq[slot] = bound * bound + 1.0_f32;
                    let w_min = slot_specs[slot].map_or(0.0_f32, |_| {
                        crate::pixel::pixels(
                            self.weapon_profile_for(slot_weapon_ids[slot]).min_range,
                        )
                    });
                    let min_r = slot_limit_min[slot].unwrap_or(0.0_f32).max(w_min);
                    min_d_sq[slot] = min_r * min_r;
                    vacant[slot] = true;
                    any_vacant = true;
                    max_fallback_r_px = max_fallback_r_px.max(bound);
                }
            }
        }

        let mut ran_fallback_scan = false;
        if any_vacant {
            ran_fallback_scan = true;
            let mut query_r = crate::pixel::tiles(max_fallback_r_px + 2.0_f32);
            if is_melee {
                query_r = query_r.saturating_add(self.max_target_radius);
            }
            if has_modules {
                query_r = query_r.saturating_add(Fixed::TWO);
            }
            let origin_px = [
                crate::pixel::pixels(shooter_pos.x),
                crate::pixel::pixels(shooter_pos.y),
            ];
            let mut best_key = SlotBuf::<Option<(u64, CombatTarget)>, 16>::filled(None, slot_cap);
            let mut push_cand = |cand_u: &crate::unit::UnitState,
                                 target: CombatTarget,
                                 cand_pos: Vec2Fx| {
                if !Self::are_teams_hostile(team, cand_u.team) || cand_u.is_embarked() {
                    return;
                }
                if idle_scan && cand_u.spawn_tick == self.tick {
                    return;
                }
                let cand_sub =
                    self.live_combat_layer(cand_u) == crate::specs::CombatLayer::Underwater;
                if cand_u.is_stealth {
                    let tile = self.map.world_to_tile(cand_pos);
                    if !self.fog.is_explicit_reveal_all(team)
                        && !self.fog.is_tile_stealth_detected(team, tile)
                    {
                        return;
                    }
                } else if self.passive_requires_sight()
                    && self.fog.unit_visibility_with_id(
                        team,
                        cand_u.id,
                        cand_u.team,
                        cand_pos,
                        cand_u.is_stealth,
                        cand_sub,
                    ) != UnitVisibility::Visible
                {
                    return;
                }
                let dx = crate::pixel::pixels(cand_pos.x) - origin_px[0];
                let dy = crate::pixel::pixels(cand_pos.y) - origin_px[1];
                let d_sq = dx * dx + dy * dy;
                let key = (cand_u.creation_seq, target);
                for slot in 0..slot_cap {
                    if !vacant[slot] {
                        continue;
                    }
                    let better = match d_sq.partial_cmp(&best_d_sq[slot]) {
                        Some(core::cmp::Ordering::Less) => true,
                        Some(core::cmp::Ordering::Equal) => {
                            best_key[slot].is_some_and(|bk| key < bk)
                        }
                        _ => false,
                    };
                    if !better {
                        continue;
                    }
                    if min_d_sq[slot] > 0.0_f32
                        && d_sq.partial_cmp(&min_d_sq[slot]) != Some(core::cmp::Ordering::Greater)
                    {
                        continue;
                    }
                    if !slot_accepts(slot, target) {
                        continue;
                    }
                    best_d_sq[slot] = d_sq;
                    best_key[slot] = Some(key);
                    staged[slot] = Some(target);
                }
            };

            self.spatial.for_each_enemy_in_radius_dsq(
                shooter_pos,
                query_r,
                team,
                u8::MAX,
                |node, _| {
                    if let Some(cand_u) = self
                        .units
                        .get_dense(node.dense_idx as usize)
                        .filter(|u| u.id == node.unit_id)
                        .or_else(|| self.units.get(node.unit_id))
                    {
                        push_cand(cand_u, node.unit_id.into(), node.pos);
                        if has_modules {
                            self.for_each_mount(node, |child, target| {
                                push_cand(cand_u, target, child.pos);
                            });
                        }
                    }
                },
            );
        }

        // Finally copy master references (including `None`) into slaves in topological order.
        for order_pos in 0..slot_cap {
            let slot = ordered_slots.get(order_pos).copied().unwrap_or(order_pos);
            if slot < slot_cap
                && is_slave[slot]
                && let Some(p_idx) = parent_of[slot]
                && p_idx < slot_cap
            {
                staged[slot] = staged[p_idx];
            }
        }

        if ran_fallback_scan {
            self.last_multi_target_fallback_scans =
                self.last_multi_target_fallback_scans.saturating_add(1);
        }
        // CB-021: Redraw mount aim offset whenever multi-target assignment assigns a secondary
        // target (`!= primary_target_r`, whose offsets were already computed by
        // `compute_all_turret_aim_offsets`) that differs from the mount's prior target.
        let mut new_offsets = SlotBuf::<Option<Vec2Fx>, 16>::filled(None, slot_cap);
        if let Some(u) = self.units.get_dense(idx) {
            let prof = self.profile_for(u.unit_type);
            for (slot, target) in staged[..slot_cap].iter().enumerate() {
                if let Some(new_c) = *target
                    && Some(new_c) != primary_target_r
                    && let Some(t) = u.turrets.get(slot)
                    && (t.target != Some(new_c.unit) || t.target_slot != new_c.slot)
                {
                    new_offsets[slot] =
                        Some(self.compute_turret_aim_offset_for(u, prof, slot, new_c));
                }
            }
        }
        if let Some(u) = self.units.get_dense_mut(idx) {
            for (slot, target) in staged[..slot_cap].iter().enumerate() {
                if let Some(t) = u.turrets.get_mut(slot) {
                    t.target = target.map(|c| c.unit);
                    t.target_slot = target.and_then(|c| c.slot);
                    if let Some(off) = new_offsets[slot] {
                        t.aim_offset = off;
                    }
                }
            }
        }
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        clippy::fn_params_excessive_bools,
        reason = "validates unit-level primary target R against global strict range, arc, domain, water contact, and visibility"
    )]
    fn is_valid_primary_target(
        &self,
        shooter_dense_idx: usize,
        shooter_team: TeamId,
        shooter_submerged: bool,
        can_attack_land: bool,
        is_melee: bool,
        can_attack_not_touching_water: bool,
        shooter_elev: u8,
        shooter_pos: Vec2Fx,
        shooter_radius: Fixed,
        global_range_px: f32,
        target: CombatTarget,
    ) -> bool {
        let Some(t) = self.units.get(target.unit) else {
            return false;
        };
        let Some(pos) = t.target_position(target.slot) else {
            return false;
        };
        if !Self::are_teams_hostile(shooter_team, t.team) || t.is_embarked() {
            return false;
        }
        let layer = self.live_combat_layer(t);
        let domain = match layer {
            crate::specs::CombatLayer::Air => MoveDomain::Air,
            crate::specs::CombatLayer::Underwater => MoveDomain::Naval,
            crate::specs::CombatLayer::Surface => {
                if t.move_domain == MoveDomain::Air {
                    MoveDomain::Land
                } else {
                    t.move_domain
                }
            }
        };
        let t_sub = layer == crate::specs::CombatLayer::Underwater;
        if !can_attack_land && layer == crate::specs::CombatLayer::Surface {
            return false;
        }
        // Check range first (pure, O(1)) before fog or turret compatibility loops.
        let mut r_tiles = crate::pixel::tiles(global_range_px);
        r_tiles = self.effective_range_with_elevation(
            r_tiles,
            shooter_elev,
            pos,
            domain,
            t.target_radius(target.slot),
        );
        let mut r_px = crate::pixel::pixels(r_tiles);
        if is_melee {
            r_px += crate::pixel::pixels(shooter_radius)
                + crate::pixel::pixels(t.target_radius(target.slot));
        }
        let dx = crate::pixel::pixels(pos.x) - crate::pixel::pixels(shooter_pos.x);
        let dy = crate::pixel::pixels(pos.y) - crate::pixel::pixels(shooter_pos.y);
        if dx * dx + dy * dy >= r_px * r_px {
            return false;
        }
        // RC1467: Gate unit-level primary assignment on at least one weapon on the shooter being
        // able to engage the target's live domain/submerge state so incompatible domains (e.g.,
        // AA turret vs taking-off gunship below 4 px) do not arm `target_assign_ticks`.
        if let Some(shooter) = self.units.get_dense(shooter_dense_idx)
            && !shooter.turrets.is_empty()
        {
            let s_prof = self.profile_for(shooter.unit_type);
            let any_compatible = if !shooter_submerged
                && !t_sub
                && shooter.modular_slots_used == 0
                && let Some(hot) = self.unit_hot_cache.get(shooter.unit_type.0)
                && hot.primary_fast_engage_ok
                && Self::turrets_match_hot_cache(shooter, s_prof, hot)
            {
                (hot.base_aggro_domain_mask & (1_u8 << (domain as u8))) != 0
            } else {
                shooter.turrets.iter().enumerate().any(|(slot, mt)| {
                    let spec = s_prof.turrets.get(mt.socket(slot));
                    if mt.attachment.is_none() && spec.is_some_and(|s| !s.can_shoot) {
                        return false;
                    }
                    if !s_prof.is_fixed_firing
                        && let Some(s) = spec
                        && s.parent_turret.is_none()
                        && s.max_traverse_half < 32_768
                    {
                        let rest = AngleFx::from_raw(
                            shooter
                                .heading
                                .to_raw()
                                .wrapping_add(s.base_angle_offset.to_raw()),
                        );
                        if rest
                            .shortest_delta(vec_angle(pos - shooter_pos))
                            .unsigned_abs()
                            > s.max_traverse_half
                        {
                            return false;
                        }
                    }
                    let wid = effective_turret_weapon_id(s_prof, mt, slot, shooter_submerged);
                    let Some(wp) = self.weapon_proto(wid) else {
                        return false;
                    };
                    if matches!(wp.kind, ProjectileKind::Nuke | ProjectileKind::AntiNuke) {
                        return false;
                    }
                    let w_prof = self.weapon_profile_for(wid);
                    if !weapon_usable_in_submerge_state(shooter_submerged, w_prof) {
                        return false;
                    }
                    if w_prof.requires_shooter_in_water
                        && !self.is_water_or_under_bridge_at(shooter_pos)
                    {
                        return false;
                    }
                    let slot_not_water = spec
                        .and_then(|s| s.can_attack_not_touching_water)
                        .unwrap_or(can_attack_not_touching_water);
                    self.can_weapon_engage_unit(
                        shooter_submerged,
                        slot_not_water,
                        t,
                        pos,
                        wp,
                        w_prof,
                    )
                })
            };
            if !any_compatible {
                return false;
            }
        }
        if t.is_stealth {
            let tile = self.map.world_to_tile(pos);
            if !self.fog.is_explicit_reveal_all(shooter_team)
                && !self.fog.is_tile_stealth_detected(shooter_team, tile)
            {
                return false;
            }
        } else if self.passive_requires_sight()
            && self.fog.unit_visibility_with_id(
                shooter_team,
                t.id,
                t.team,
                pos,
                t.is_stealth,
                t_sub,
            ) != UnitVisibility::Visible
        {
            return false;
        }
        // Require actual water contact (`waterAt(x,y) && z <= 2.0f`) for water-restricted units.
        if !can_attack_not_touching_water && layer == crate::specs::CombatLayer::Surface {
            let touching =
                self.is_water_or_under_bridge_at(pos) && unit_vertical_height_px(t) <= 2.0_f32;
            if !touching {
                return false;
            }
        }
        true
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        clippy::fn_params_excessive_bools,
        reason = "primary target scan prefers armed hostile threats then falls back to any valid target (G20/G56)"
    )]
    fn scan_primary_target(
        &self,
        dense_idx: usize,
        shooter_team: TeamId,
        shooter_submerged: bool,
        can_attack_land: bool,
        is_melee: bool,
        can_attack_not_touching_water: bool,
        shooter_elev: u8,
        shooter_pos: Vec2Fx,
        shooter_radius: Fixed,
        global_range_px: f32,
        priority: TargetPriority,
        idle: bool,
        has_modules: bool,
        vis_4x4_mask: Option<&[u64; 16]>,
        vis_enemy_mask: Option<&crate::spatial::VisibleEnemyMask>,
    ) -> Option<CombatTarget> {
        let u = &self.units.dense_slice()[dense_idx];
        let profile = self.profile_for(u.unit_type);
        let query_r = {
            let mut r = crate::pixel::tiles(global_range_px);
            if self.config.elevation_tactics && self.elevation_span > 0 && shooter_elev > 0 {
                r = r
                    .saturating_mul(Fixed::from_ratio(108, 100))
                    .saturating_add(self.max_target_radius);
            }
            if is_melee {
                r = r
                    .saturating_add(shooter_radius)
                    .saturating_add(self.max_target_radius);
            }
            if has_modules {
                r = r.saturating_add(Fixed::TWO);
            }
            r
        };
        let can_any_turret_engage = |cand: &crate::unit::UnitState, t_pos: Vec2Fx| -> bool {
            for (slot_idx, turret) in u.turrets.iter().enumerate() {
                let sock = turret.socket(slot_idx);
                let wid = effective_turret_weapon_id(profile, turret, slot_idx, shooter_submerged);
                let spec_fb;
                let spec = if let Some(s) = profile.turret_spec_ref(sock) {
                    Some(s)
                } else {
                    spec_fb = profile.turret_spec_for(sock, wid);
                    spec_fb.as_ref()
                };
                if spec.is_some_and(|s| !s.can_shoot) {
                    continue;
                }
                if !profile.is_fixed_firing
                    && let Some(s) = spec
                    && s.parent_turret.is_none()
                    && s.max_traverse_half < 32_768
                {
                    let rest = AngleFx::from_raw(
                        u.heading
                            .to_raw()
                            .wrapping_add(s.base_angle_offset.to_raw()),
                    );
                    if rest
                        .shortest_delta(vec_angle(t_pos - shooter_pos))
                        .unsigned_abs()
                        > s.max_traverse_half
                    {
                        continue;
                    }
                }
                let Some(w) = self.weapon_proto(wid) else {
                    continue;
                };
                if matches!(w.kind, ProjectileKind::Nuke | ProjectileKind::AntiNuke) {
                    continue;
                }
                let wp = self.weapon_profile_for(wid);
                if shooter_submerged && !wp.hits_submerged && !wp.requires_shooter_submerged {
                    continue;
                }
                if wp.requires_shooter_submerged && !shooter_submerged {
                    continue;
                }
                if wp.requires_shooter_surfaced && shooter_submerged {
                    continue;
                }
                if wp.requires_shooter_in_water && !self.is_water_or_under_bridge_at(shooter_pos) {
                    continue;
                }
                let slot_not_water = spec
                    .and_then(|ts| ts.can_attack_not_touching_water)
                    .unwrap_or(can_attack_not_touching_water);
                if self.can_weapon_engage_unit(
                    shooter_submerged,
                    slot_not_water,
                    cand,
                    t_pos,
                    w,
                    wp,
                ) {
                    return true;
                }
            }
            false
        };
        if shooter_team == NEUTRAL_TEAM {
            return None;
        }
        // Precompute mount engagement capabilities once outside the spatial candidate loop,
        // using `UnitHotCache` for standard surfaced units to skip per-scan turret/weapon walks.
        let (cell_domain_mask, fast_single_domain_mask, fast_single_ok) = if !shooter_submerged
            && u.modular_slots_used == 0
            && !u.turrets.is_empty()
            && let Some(hot) = self.unit_hot_cache.get(u.unit_type.0)
            && hot.primary_fast_engage_ok
            && (hot.base_aggro_domain_mask & crate::spatial::SUBMERGED_MASK_BIT) == 0
            && Self::turrets_match_hot_cache(u, profile, hot)
        {
            let mut cm = hot.base_aggro_domain_mask;
            if cm & (1_u8 << (MoveDomain::Land as u8)) != 0 {
                cm |= 1_u8 << (MoveDomain::Air as u8);
            }
            (cm, hot.base_aggro_domain_mask, true)
        } else {
            let mut cm = 0_u8;
            let mut fsm = 0_u8;
            let mut fso = !shooter_submerged && !u.turrets.is_empty();
            for (slot_idx, turret) in u.turrets.iter().enumerate() {
                let sock = turret.socket(slot_idx);
                let wid = effective_turret_weapon_id(profile, turret, slot_idx, shooter_submerged);
                let spec_fb;
                let spec = if let Some(s) = profile.turret_spec_ref(sock) {
                    Some(s)
                } else {
                    spec_fb = profile.turret_spec_for(sock, wid);
                    spec_fb.as_ref()
                };
                if spec.is_some_and(|s| !s.can_shoot) {
                    continue;
                }
                if !profile.is_fixed_firing
                    && spec
                        .is_some_and(|s| s.parent_turret.is_none() && s.max_traverse_half < 32_768)
                {
                    fso = false;
                }
                let Some(w) = self.weapon_proto(wid) else {
                    fso = false;
                    continue;
                };
                if matches!(w.kind, ProjectileKind::Nuke | ProjectileKind::AntiNuke) {
                    fso = false;
                    continue;
                }
                let wp = self.weapon_profile_for(wid);
                if !weapon_usable_in_submerge_state(shooter_submerged, wp) {
                    fso = false;
                    continue;
                }
                if wp.requires_shooter_in_water && !self.is_water_or_under_bridge_at(shooter_pos) {
                    fso = false;
                    continue;
                }
                let slot_not_water = spec
                    .and_then(|ts| ts.can_attack_not_touching_water)
                    .unwrap_or(can_attack_not_touching_water);
                let is_water_only = !w.can_target_domains.contains(&MoveDomain::Land)
                    && !w.can_target_domains.contains(&MoveDomain::Hover)
                    && !w.can_target_domains.contains(&MoveDomain::Air);
                if !slot_not_water || is_water_only || wp.submerged_target_only || wp.hits_submerged
                {
                    fso = false;
                }
                if wp.hits_submerged || !slot_not_water || is_water_only || shooter_submerged {
                    cm |= (1_u8 << (MoveDomain::Naval as u8))
                        | (1_u8 << (MoveDomain::Amphibious as u8))
                        | (1_u8 << (MoveDomain::Land as u8))
                        | (1_u8 << (MoveDomain::Hover as u8));
                    if wp.hits_submerged {
                        cm |=
                            (1_u8 << (MoveDomain::Air as u8)) | crate::spatial::SUBMERGED_MASK_BIT;
                    }
                }
                if !wp.submerged_target_only && !shooter_submerged {
                    for &d in &w.can_target_domains {
                        let bit = 1_u8 << (d as u8);
                        cm |= bit;
                        fsm |= bit;
                    }
                }
            }
            if cm & (1_u8 << (MoveDomain::Land as u8)) != 0 {
                // Landed air transports remain indexed under Air in spatial masks.
                cm |= 1_u8 << (MoveDomain::Air as u8);
            }
            (cm, fsm, fso)
        };
        if cell_domain_mask == 0 {
            return None;
        }
        let check_elev =
            self.config.elevation_tactics && self.elevation_span > 0 && shooter_elev > 0;
        let global_r_sq_px = global_range_px * global_range_px;
        let origin_px = (
            crate::pixel::pixels(shooter_pos.x),
            crate::pixel::pixels(shooter_pos.y),
        );
        let is_nearest = priority == TargetPriority::Nearest;
        let shooter_layer = self.live_combat_layer(u);
        let shooter_is_underwater = shooter_layer == crate::specs::CombatLayer::Underwater;
        let shooter_domain_bit = 1_u8
            << (match shooter_layer {
                crate::specs::CombatLayer::Air => MoveDomain::Air,
                crate::specs::CombatLayer::Underwater => MoveDomain::Naval,
                crate::specs::CombatLayer::Surface => {
                    if u.move_domain == MoveDomain::Air {
                        MoveDomain::Land
                    } else {
                        u.move_domain
                    }
                }
            } as u8);
        let passive_requires_sight = self.passive_requires_sight();
        let can_candidate_threaten_shooter = |cand: &crate::UnitState| -> bool {
            // CB-048: Armed buildings under construction still count as threats in Pass 1.
            if cand.turrets.is_empty() {
                return false;
            }
            let c_prof = self.profile_for(cand.unit_type);
            let cand_sub = self.submerged_form(cand);
            if !cand_sub
                && !shooter_is_underwater
                && cand.modular_slots_used == 0
                && let Some(c_hot) = self.unit_hot_cache.get(cand.unit_type.0)
                && c_hot.aggro_fast_engage_ok
                && (c_hot.base_aggro_domain_mask & crate::spatial::SUBMERGED_MASK_BIT) == 0
                && Self::turrets_match_hot_cache(cand, c_prof, c_hot)
            {
                return (c_hot.base_aggro_domain_mask & shooter_domain_bit) != 0;
            }
            let c_not_water = c_prof.can_attack_not_touching_water;
            for (s_idx, turret) in cand.turrets.iter().enumerate() {
                let sock = turret.socket(s_idx);
                if turret.attachment.is_none()
                    && c_prof.turret_spec_ref(sock).is_some_and(|s| !s.can_shoot)
                {
                    continue;
                }
                let wid = effective_turret_weapon_id(c_prof, turret, s_idx, cand_sub);
                let Some(w) = self.weapon_proto(wid) else {
                    continue;
                };
                if matches!(w.kind, ProjectileKind::Nuke | ProjectileKind::AntiNuke) {
                    continue;
                }
                let wp = self.weapon_profile_for(wid);
                if !weapon_usable_in_submerge_state(cand_sub, wp) {
                    continue;
                }
                let slot_not_water = if let Some(s) = c_prof.turret_spec_ref(sock) {
                    s.can_attack_not_touching_water.unwrap_or(c_not_water)
                } else {
                    c_prof
                        .turret_spec_for(sock, wid)
                        .and_then(|ts| ts.can_attack_not_touching_water)
                        .unwrap_or(c_not_water)
                };
                if self.can_weapon_engage_unit(cand_sub, slot_not_water, u, shooter_pos, w, wp) {
                    return true;
                }
            }
            false
        };

        let prefer_threat = is_nearest;
        let mut best_threat: Option<(CombatTarget, u128)> = None;
        let mut best_any: Option<(CombatTarget, u128)> = None;
        let mut consider = |node: &crate::spatial::SpatialNode,
                            target: CombatTarget,
                            d_sq: u64|
         -> u64 {
            if !Self::are_teams_hostile(shooter_team, node.team) {
                return u64::MAX;
            }
            let bound_best = if prefer_threat { best_threat } else { best_any };
            if is_nearest
                && let Some((best_id, best_score)) = bound_best
                && (u128::from(d_sq) > best_score
                    || (u128::from(d_sq) == best_score && target >= best_id))
            {
                return u64::try_from(best_score).unwrap_or(u64::MAX);
            }
            // Fast pre-filtering on cache-hot `SpatialNode` fields before touching cold `UnitState`.
            if target.slot.is_none() {
                if !check_elev && !is_melee {
                    let dx = crate::pixel::pixels(node.pos.x) - origin_px.0;
                    let dy = crate::pixel::pixels(node.pos.y) - origin_px.1;
                    if dx * dx + dy * dy >= global_r_sq_px {
                        return u64::MAX;
                    }
                }
                if fast_single_ok {
                    if node.is_submerged {
                        return u64::MAX;
                    }
                    if (fast_single_domain_mask & (1_u8 << (node.domain as u8))) == 0 {
                        return u64::MAX;
                    }
                }
                if !can_attack_land && !node.is_submerged && node.domain != MoveDomain::Air {
                    return u64::MAX;
                }
                if node.is_stealth {
                    let tile = self.map.world_to_tile(node.pos);
                    if !self.fog.is_explicit_reveal_all(shooter_team)
                        && !self.fog.is_tile_stealth_detected(shooter_team, tile)
                    {
                        return u64::MAX;
                    }
                } else if passive_requires_sight
                    && self.fog.unit_visibility_with_id(
                        shooter_team,
                        node.unit_id,
                        node.team,
                        node.pos,
                        false,
                        node.is_submerged,
                    ) != UnitVisibility::Visible
                {
                    return u64::MAX;
                }
            }
            let Some(cand_u) = self.units.get_dense(node.dense_idx as usize) else {
                return u64::MAX;
            };
            if idle && cand_u.spawn_tick == self.tick {
                return u64::MAX;
            }
            if !Self::are_teams_hostile(shooter_team, cand_u.team) || cand_u.is_embarked() {
                return u64::MAX;
            }
            let cand_layer = self.live_combat_layer(cand_u);
            let cand_sub = cand_layer == crate::specs::CombatLayer::Underwater;
            let domain = match cand_layer {
                crate::specs::CombatLayer::Air => MoveDomain::Air,
                crate::specs::CombatLayer::Underwater => MoveDomain::Naval,
                crate::specs::CombatLayer::Surface => {
                    if cand_u.move_domain == MoveDomain::Air {
                        MoveDomain::Land
                    } else {
                        cand_u.move_domain
                    }
                }
            };
            if fast_single_ok {
                if cand_sub {
                    return u64::MAX;
                }
                if (fast_single_domain_mask & (1_u8 << (domain as u8))) == 0 {
                    return u64::MAX;
                }
            }
            if !can_attack_land && cand_layer == crate::specs::CombatLayer::Surface {
                return u64::MAX;
            }
            let pos = if target.slot.is_none() {
                node.pos
            } else {
                let Some(p) = cand_u.target_position(target.slot) else {
                    return u64::MAX;
                };
                p
            };
            if target.slot.is_some() || check_elev || is_melee {
                let dx = crate::pixel::pixels(pos.x) - origin_px.0;
                let dy = crate::pixel::pixels(pos.y) - origin_px.1;
                if !check_elev && !is_melee {
                    if dx * dx + dy * dy >= global_r_sq_px {
                        return u64::MAX;
                    }
                } else {
                    let mut r_px = if check_elev {
                        let r_tiles = self.effective_range_with_elevation(
                            crate::pixel::tiles(global_range_px),
                            shooter_elev,
                            pos,
                            domain,
                            cand_u.target_radius(target.slot),
                        );
                        crate::pixel::pixels(r_tiles)
                    } else {
                        global_range_px
                    };
                    if is_melee {
                        r_px += crate::pixel::pixels(shooter_radius)
                            + crate::pixel::pixels(cand_u.target_radius(target.slot));
                    }
                    if dx * dx + dy * dy >= r_px * r_px {
                        return u64::MAX;
                    }
                }
            }
            if !can_attack_not_touching_water && cand_layer == crate::specs::CombatLayer::Surface {
                let touching = self.is_water_or_under_bridge_at(pos)
                    && unit_vertical_height_px(cand_u) <= 2.0_f32;
                if !touching {
                    return u64::MAX;
                }
            }
            if !fast_single_ok && !can_any_turret_engage(cand_u, pos) {
                return u64::MAX;
            }
            if target.slot.is_some() {
                if cand_u.is_stealth {
                    let tile = self.map.world_to_tile(pos);
                    if !self.fog.is_explicit_reveal_all(shooter_team)
                        && !self.fog.is_tile_stealth_detected(shooter_team, tile)
                    {
                        return u64::MAX;
                    }
                } else if passive_requires_sight
                    && self.fog.unit_visibility_with_id(
                        shooter_team,
                        cand_u.id,
                        cand_u.team,
                        pos,
                        cand_u.is_stealth,
                        cand_sub,
                    ) != UnitVisibility::Visible
                {
                    return u64::MAX;
                }
            }
            let d_u128 = u128::from(d_sq);
            if prefer_threat {
                // TG003: Single-pass threat preference — check threat capability ONLY after
                // range, domain, and visibility checks pass.
                if can_candidate_threaten_shooter(cand_u) {
                    if best_threat.is_none_or(|(bid, bs)| (d_u128, target) < (bs, bid)) {
                        best_threat = Some((target, d_u128));
                    }
                } else if best_threat.is_none()
                    && best_any.is_none_or(|(bid, bs)| (d_u128, target) < (bs, bid))
                {
                    best_any = Some((target, d_u128));
                }
                return best_threat.map_or(u64::MAX, |(_, s)| u64::try_from(s).unwrap_or(u64::MAX));
            }
            let score = match priority {
                TargetPriority::Nearest => d_u128,
                TargetPriority::LowestHealth => {
                    let hp = u32::try_from(
                        target
                            .slot
                            .map_or(cand_u.hp, |i| cand_u.modular_slots[usize::from(i)].hp)
                            .max(0),
                    )
                    .unwrap_or(0);
                    (u128::from(hp) << 64).saturating_add(d_u128 >> 16)
                }
                TargetPriority::AntiAir => (if domain == MoveDomain::Air {
                    0
                } else {
                    1_u128 << 80
                })
                .saturating_add(d_u128),
                TargetPriority::Structure => {
                    (if node.is_structure { 0 } else { 1_u128 << 80 }).saturating_add(d_u128)
                }
                TargetPriority::HighestThreat
                | TargetPriority::AntiArmor
                | TargetPriority::Experimental => {
                    let max_hp = target.slot.map_or(cand_u.max_hp, |i| {
                        cand_u.modular_slots[usize::from(i)].max_hp
                    });
                    let inv = u32::try_from(100_000_i32.saturating_sub(max_hp).max(0)).unwrap_or(0);
                    (u128::from(inv) << 64).saturating_add(d_u128 >> 16)
                }
            };
            if best_any.is_none_or(|(bid, bs)| (score, target) < (bs, bid)) {
                best_any = Some((target, score));
            }
            if is_nearest {
                best_any.map_or(u64::MAX, |(_, s)| u64::try_from(s).unwrap_or(u64::MAX))
            } else {
                u64::MAX
            }
        };
        if is_nearest && !has_modules {
            self.spatial.for_each_enemy_nearest_ring_vis(
                shooter_pos,
                query_r,
                shooter_team,
                cell_domain_mask,
                vis_enemy_mask,
                vis_4x4_mask,
                |node, d_sq| consider(node, node.unit_id.into(), d_sq),
            );
        } else {
            self.spatial.for_each_enemy_in_radius_dsq(
                shooter_pos,
                query_r,
                shooter_team,
                cell_domain_mask,
                |node, d_sq| {
                    let _ = consider(node, node.unit_id.into(), d_sq);
                    if has_modules {
                        self.for_each_occupied_mount(node, |child, target| {
                            let d = u64::try_from(shooter_pos.distance_sq_raw(child.pos))
                                .unwrap_or(u64::MAX);
                            let _ = consider(child, target, d);
                        });
                    }
                },
            );
        }
        best_threat.or(best_any).map(|(uid, _)| uid)
    }

    /// Computes effective weapon range including `+8%` downhill high-ground bonus for non-air shooters.
    #[inline]
    fn effective_range_with_elevation(
        &self,
        base_range: Fixed,
        shooter_elev: u8,
        target_pos: Vec2Fx,
        target_domain: MoveDomain,
        target_radius: Fixed,
    ) -> Fixed {
        if !self.config.elevation_tactics
            || self.elevation_span == 0
            || shooter_elev == 0
            || target_domain == MoveDomain::Air
        {
            return base_range;
        }
        let target_tile = self.map.clamp_tile(self.map.world_to_tile(target_pos));
        let target_elev = self.map.elevation_at(target_tile).unwrap_or(1);
        if shooter_elev > target_elev {
            // Preserve the optional downhill reach, including the target edge.
            base_range
                .saturating_mul(Fixed::from_ratio(108, 100))
                .saturating_add(target_radius)
        } else {
            base_range
        }
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        clippy::fn_params_excessive_bools,
        reason = "target validation checks team, submerge, flying ground gate, water contact, melee, global strict vs slot inclusive bounds, arc traverse, elevation, and fog visibility"
    )]
    fn is_valid_weapon_target(
        &self,
        shooter_team: TeamId,
        shooter_submerged: bool,
        can_attack_land: bool,
        is_melee: bool,
        can_attack_not_touching_water: bool,
        shooter_elev: u8,
        origin: Vec2Fx,
        shooter_radius: Fixed,
        rest_world_angle: AngleFx,
        max_traverse_half: u16,
        firing_arc_half: u16,
        enforce_strict_arc: bool,
        outer_global_px: Option<f32>,
        slot_limit_max_px: Option<f32>,
        slot_limit_min_px: Option<f32>,
        target: CombatTarget,
        weapon: &rw_types::WeaponProto,
        w_prof: crate::specs::WeaponSimProfile,
    ) -> bool {
        let Some(t) = self.units.get(target.unit) else {
            return false;
        };
        let Some(pos) = t.target_position(target.slot) else {
            return false;
        };
        if !Self::are_teams_hostile(shooter_team, t.team) || t.is_embarked() {
            return false;
        }
        let layer = self.live_combat_layer(t);
        let domain = match layer {
            crate::specs::CombatLayer::Air => MoveDomain::Air,
            crate::specs::CombatLayer::Underwater => MoveDomain::Naval,
            crate::specs::CombatLayer::Surface => {
                if t.move_domain == MoveDomain::Air {
                    MoveDomain::Land
                } else {
                    t.move_domain
                }
            }
        };
        if !can_attack_land && layer == crate::specs::CombatLayer::Surface {
            return false;
        }
        if !self.can_weapon_engage_unit(
            shooter_submerged,
            can_attack_not_touching_water,
            t,
            pos,
            weapon,
            w_prof,
        ) {
            return false;
        }
        if enforce_strict_arc
            && !target_in_traverse_arc(
                origin,
                pos,
                rest_world_angle,
                max_traverse_half,
                firing_arc_half,
            )
        {
            return false;
        }
        let d_sq = origin.distance_sq_raw(pos);
        let dx = crate::pixel::pixels(pos.x) - crate::pixel::pixels(origin.x);
        let dy = crate::pixel::pixels(pos.y) - crate::pixel::pixels(origin.y);
        let d_sq_px = dx * dx + dy * dy;
        if let Some(min_px) = slot_limit_min_px
            && min_px > 0.0_f32
            && d_sq_px < min_px * min_px
        {
            return false;
        }
        if w_prof.min_range > Fixed::ZERO {
            let min_raw = u128::from(w_prof.min_range.to_raw().unsigned_abs());
            if d_sq < min_raw.saturating_mul(min_raw) {
                return false;
            }
        }
        // G04: Outer global range is strict (`D < r²`); explicit per-slot `limiting_range_px`
        // is inclusive (`D <= limit²`).
        if let Some(global_px) = outer_global_px {
            let mut g_tiles = self.effective_range_with_elevation(
                crate::pixel::tiles(global_px),
                shooter_elev,
                pos,
                domain,
                t.target_radius(target.slot),
            );
            if is_melee {
                g_tiles = g_tiles
                    .saturating_add(shooter_radius)
                    .saturating_add(t.target_radius(target.slot));
            }
            let g_px = crate::pixel::pixels(g_tiles);
            if d_sq_px >= g_px * g_px {
                return false;
            }
        }
        if let Some(limit_px) = slot_limit_max_px {
            let mut lim_tiles = self.effective_range_with_elevation(
                crate::pixel::tiles(limit_px),
                shooter_elev,
                pos,
                domain,
                t.target_radius(target.slot),
            );
            if is_melee {
                lim_tiles = lim_tiles
                    .saturating_add(shooter_radius)
                    .saturating_add(t.target_radius(target.slot));
            }
            let lim_px = crate::pixel::pixels(lim_tiles);
            if d_sq_px > lim_px * lim_px {
                return false;
            }
        } else {
            let eff_range = self.effective_range_with_elevation(
                w_prof.effective_range,
                shooter_elev,
                pos,
                domain,
                t.target_radius(target.slot),
            );
            let eff_range = if is_melee {
                eff_range.saturating_add(t.target_radius(target.slot))
            } else {
                eff_range
            };
            let max_r_raw = u128::from(eff_range.to_raw().unsigned_abs());
            if d_sq >= max_r_raw.saturating_mul(max_r_raw) {
                return false;
            }
        }
        if t.is_stealth {
            let tile = self.map.world_to_tile(pos);
            self.fog.is_explicit_reveal_all(shooter_team)
                || self.fog.is_tile_stealth_detected(shooter_team, tile)
        } else if self.passive_requires_sight() {
            self.fog.unit_visibility_with_id(
                shooter_team,
                t.id,
                t.team,
                pos,
                t.is_stealth,
                layer == crate::specs::CombatLayer::Underwater,
            ) == UnitVisibility::Visible
        } else {
            true
        }
    }

    /// Verifies that `u`'s live turret weapon IDs still match the precomputed [`UnitHotCache`].
    ///
    /// Validation is `O(1)` for 0- and 1-mount profiles (a direct length / `first_weapon_id`
    /// comparison) and `O(mounts)` linear verification for multi-mount profiles, intentionally
    /// keeping an explicit zero-staleness check against arbitrary runtime turret swaps or direct
    /// `UnitState::turrets` mutations.
    #[inline]
    pub(crate) fn turrets_match_hot_cache(
        u: &crate::unit::UnitState,
        profile: &crate::specs::UnitSimProfile,
        hot: &crate::world::UnitHotCache,
    ) -> bool {
        let n = hot.turret_count;
        if u.turrets.len() != n {
            return false;
        }
        match n {
            0 => true,
            1 => u.turrets[0].weapon_id == hot.first_weapon_id,
            _ => u
                .turrets
                .iter()
                .zip(profile.turrets.iter())
                .all(|(t, ts)| t.weapon_id == ts.weapon_id),
        }
    }

    pub(crate) fn unit_max_weapon_range_ref(&self, u: &crate::unit::UnitState) -> Fixed {
        let unit_profile = self.profile_for(u.unit_type);
        if u.modular_slots_used == 0
            && !self.submerged_form(u)
            && self.live_range_override(u).is_none()
            && !u.is_deployed
            && let Some(hot) = self.unit_hot_cache.get(u.unit_type.0)
            && Self::turrets_match_hot_cache(u, unit_profile, hot)
        {
            return hot.base_max_weapon_range;
        }
        let deployed_bonus = if u.is_deployed {
            unit_profile.deployed_range_bonus
        } else {
            Fixed::ZERO
        };
        let mut max_r = Fixed::ZERO;
        let u_sub = self.submerged_form(u);
        for (turret_idx, t) in u.turrets.iter().enumerate() {
            let sock = t.socket(turret_idx);
            if t.attachment.is_none()
                && unit_profile
                    .turret_spec_ref(sock)
                    .is_some_and(|s| !s.can_shoot)
            {
                continue;
            }
            let eff_wid = effective_turret_weapon_id(unit_profile, t, turret_idx, u_sub);
            if let Some(w) = self.weapon_proto(eff_wid)
                && matches!(w.kind, ProjectileKind::Nuke | ProjectileKind::AntiNuke)
            {
                continue;
            }
            let w_prof = self.weapon_profile_for(eff_wid);
            if !weapon_usable_in_submerge_state(u_sub, w_prof) {
                continue;
            }
            let base_r = if let Some(sub_r) = self.live_range_override(u) {
                sub_r
            } else {
                w_prof.effective_range
            };
            let turret_deployed_bonus = if unit_profile
                .turrets
                .get(sock)
                .is_none_or(|ts| ts.applies_deployed_range_bonus)
            {
                deployed_bonus
            } else {
                Fixed::ZERO
            };
            let eff_r = base_r.saturating_add(turret_deployed_bonus);
            if eff_r > max_r {
                max_r = eff_r;
            }
        }
        max_r
    }

    pub(crate) fn unit_max_weapon_range(&self, unit_id: UnitId) -> Fixed {
        let Some(u) = self.units.get(unit_id) else {
            return Fixed::ZERO;
        };
        self.unit_max_weapon_range_ref(u)
    }

    pub(crate) fn unit_max_weapon_range_for_target(
        &self,
        unit_id: UnitId,
        target_id: UnitId,
    ) -> Fixed {
        self.weapon_ranges_for_target(unit_id, target_id).1
    }

    /// Shortest and longest reach among the mounts that can engage this target.
    pub(crate) fn weapon_ranges_for_target(
        &self,
        unit_id: UnitId,
        target_id: UnitId,
    ) -> (Fixed, Fixed) {
        let Some(u) = self.units.get(unit_id) else {
            return (Fixed::ZERO, Fixed::ZERO);
        };
        let Some(t) = self.units.get(target_id) else {
            let range = self.unit_max_weapon_range(unit_id);
            return (range, range);
        };
        let socket = u.ordered_socket(target_id);
        let unit_profile = self.profile_for(u.unit_type);
        let deployed_bonus = if u.is_deployed {
            unit_profile.deployed_range_bonus
        } else {
            Fixed::ZERO
        };
        let mut min_r = Fixed::MAX;
        let mut max_r = Fixed::ZERO;
        let u_sub = self.submerged_form(u);
        for (turret_idx, turret) in u.turrets.iter().enumerate() {
            let sock = turret.socket(turret_idx);
            if turret.attachment.is_none()
                && unit_profile
                    .turret_spec_ref(sock)
                    .is_some_and(|s| !s.can_shoot)
            {
                continue;
            }
            let eff_wid = effective_turret_weapon_id(unit_profile, turret, turret_idx, u_sub);
            let Some(w) = self.weapon_proto(eff_wid) else {
                continue;
            };
            if matches!(w.kind, ProjectileKind::Nuke | ProjectileKind::AntiNuke) {
                continue;
            }
            let w_prof = self.weapon_profile_for(eff_wid);
            if !weapon_usable_in_submerge_state(u_sub, w_prof) {
                continue;
            }
            if w_prof.requires_shooter_in_water && !self.is_water_or_under_bridge_at(u.pos) {
                continue;
            }
            let slot_not_water = unit_profile
                .turrets
                .get(sock)
                .and_then(|ts| ts.can_attack_not_touching_water)
                .unwrap_or(unit_profile.can_attack_not_touching_water);
            if !self.can_weapon_engage_unit(
                u_sub,
                slot_not_water,
                t,
                t.target_position(socket).unwrap_or(t.pos),
                w,
                w_prof,
            ) {
                continue;
            }
            let base_r = if let Some(sub_r) = self.live_range_override(u) {
                sub_r
            } else {
                w_prof.effective_range
            };
            let turret_deployed_bonus = if unit_profile
                .turrets
                .get(sock)
                .is_none_or(|ts| ts.applies_deployed_range_bonus)
            {
                deployed_bonus
            } else {
                Fixed::ZERO
            };
            let reach = base_r.saturating_add(turret_deployed_bonus);
            let eff_r = if unit_profile.is_melee {
                reach.saturating_add(u.radius.saturating_add(t.target_radius(socket)))
            } else {
                reach
            };
            if eff_r > Fixed::ZERO {
                min_r = min_r.min(eff_r);
            }
            if eff_r > max_r {
                max_r = eff_r;
            }
        }
        if max_r > Fixed::ZERO {
            (min_r, max_r)
        } else {
            let range = self.unit_max_weapon_range(unit_id);
            (range, range)
        }
    }
}

/// Checks if a target position lies within a turret's angular traverse limits (`TU015`/`TU016`).
#[inline]
fn target_in_traverse_arc(
    origin: Vec2Fx,
    target_pos: Vec2Fx,
    parent_angle: AngleFx,
    max_traverse_half: u16,
    _firing_arc_half: u16,
) -> bool {
    if max_traverse_half >= 32_768 {
        return true;
    }
    let desired_world = sight_bearing(target_pos - origin);
    let delta = parent_angle.shortest_delta(desired_world).unsigned_abs();
    delta <= max_traverse_half
}

/// Computes deterministic 3-pass predictive intercept point (`FL003`) capped by unit range.
fn compute_ballistic_lead_pos(
    origin: Vec2Fx,
    target_pos: Vec2Fx,
    target_vel: Vec2Fx,
    projectile_speed: Fixed,
    max_range: Fixed,
) -> Vec2Fx {
    if target_vel == Vec2Fx::ZERO || projectile_speed <= Fixed::from_ratio(1, 200) {
        return target_pos;
    }
    let mut lead = target_pos;
    for _ in 0..3 {
        let dist = vec_distance(origin, lead);
        let t = fixed_div(dist, projectile_speed);
        lead = target_pos + target_vel.scale(t);
    }
    let delta = lead - origin;
    let clamped = vec_clamp_length(delta, max_range);
    if clamped == delta {
        lead
    } else {
        origin + clamped
    }
}

fn clear_turret_target(t: &mut crate::TurretState, calldown_pct: u16) {
    t.target = None;
    t.target_slot = None;
    t.aim_lock = None;
    t.assignment_ticks = 0;
    decay_turret_warmup(t, calldown_pct);
    t.warmup_f32_bits = f32::from(t.warmup_progress).to_bits();
    t.ramp_warmup_ticks = t.ramp_warmup_ticks.saturating_sub(1);
    t.ramp_stage = u8::try_from((u32::from(t.ramp_warmup_ticks) * 3) / 200).unwrap_or(3);
}

/// Decays `t.warmup_progress` at `warmupCallDownRate` (`calldown_pct` in hundredths
/// of a tick per tick, e.g. `100` = `1.0/t`, `5` = `0.05/t`, `30` = `0.30/t`), using
/// `t.ramp_decay_ticks` as the deterministic `mod 100` fractional accumulator.
#[inline]
fn decay_turret_warmup(t: &mut crate::unit::TurretState, calldown_pct: u16) {
    if t.warmup_progress == 0 {
        t.ramp_decay_ticks = 0;
        return;
    }
    let rate = calldown_pct.max(1);
    let acc = u32::from(t.ramp_decay_ticks).saturating_add(u32::from(rate));
    let dec = u16::try_from(acc / 100).unwrap_or(u16::MAX);
    t.ramp_decay_ticks = u16::try_from(acc % 100).unwrap_or(0);
    if dec > 0 {
        t.warmup_progress = t.warmup_progress.saturating_sub(dec);
        if t.warmup_progress == 0 {
            t.ramp_decay_ticks = 0;
        }
    }
}

#[cfg(test)]
mod pass2_combat_tests {
    use std::sync::Arc;

    use rw_types::{AngleFx, Fixed, FogMode, MatchConfig, ModularSlotKind, TeamId, UnitId, Vec2Fx};

    use crate::default_cyberpunk_registry;
    use crate::events::TickEvents;
    use crate::map::MapData;
    use crate::specs::unit_ids;
    use crate::world::SimWorld;

    fn spawn_stage1_pod(
        w: &mut SimWorld,
        source: UnitId,
        spawn_pos: Vec2Fx,
        target_pos: Vec2Fx,
        offset_deg: i32,
        spawn_unit: rw_types::UnitTypeId,
    ) -> rw_types::ProjectileId {
        let aim = (target_pos - spawn_pos).angle();
        let launch_angle = AngleFx::from_raw(
            aim.to_raw()
                .wrapping_add(AngleFx::from_degrees_int(offset_deg).to_raw()),
        );
        let spawn_seq = w.prepare_projectile(source);
        w.insert_scout_pod(
            source,
            spawn_seq,
            spawn_pos,
            Fixed::ZERO,
            target_pos,
            launch_angle,
            spawn_unit,
            None,
        )
        .unwrap()
    }

    #[test]
    fn firing_arc_distinguishes_authored_degrees_from_neighboring_packed_bins() {
        let mut t = crate::TurretState::new(
            rw_types::WeaponId(1),
            AngleFx::ZERO,
            AngleFx::ZERO,
            Vec2Fx::ZERO,
        );
        let fires = |t: &crate::TurretState, bins, arc| {
            super::within_firing_arc(t, 0.0, super::firing_limit(bins, arc))
        };
        t.world_angle_f32_bits = 5.0_f32.to_bits();
        assert!(!fires(&t, 910, None));
        assert!(!fires(&t, 911, None));
        assert!(fires(&t, 912, None));
        // An authored 10.01-degree cone also projects to bin 911.
        assert!(fires(&t, 911, Some(10.01)));
        t.world_angle_f32_bits = 5.0_f32.to_bits() - 1;
        assert!(fires(&t, 911, None));
        assert!(!fires(&t, 910, None));
        assert!(fires(&t, 910, Some(10.0)));
    }

    #[test]
    fn scout_pods_transition_once_independently_of_steering_rate() {
        use crate::projectile::PodStage;
        let mut w = SimWorld::new(MatchConfig::default_skirmish(36, "pod_stages")).unwrap();
        let origin = Vec2Fx::from_ints(10, 10);
        let id = w.spawn_unit(TeamId(0), unit_ids::TANK, origin).unwrap();
        let mut events = TickEvents::new(w.tick);
        for rate in [727, 728, 729] {
            let pod = spawn_stage1_pod(
                &mut w,
                id,
                origin,
                Vec2Fx::from_ints(40, 10),
                15,
                unit_ids::BUILDER,
            );
            let p = w.projectiles.get_mut(pod).unwrap();
            p.homing_turn_rate = rate;
            p.remaining_ticks = 2;
            w.tick_projectiles(&mut events);
            assert_eq!(
                w.projectiles.get(pod).unwrap().pod_stage,
                Some(PodStage::Launch)
            );
            w.tick_projectiles(&mut events);
            let p = w.projectiles.get_mut(pod).unwrap();
            assert_eq!(p.pod_stage, Some(PodStage::Terminal));
            assert_eq!(p.remaining_ticks, 149);
            p.homing_turn_rate = 728;
            p.remaining_ticks = 1;
            w.tick_projectiles(&mut events);
            assert!(w.projectiles.get(pod).is_none());
        }
    }

    #[test]
    fn f40_two_stage_ballistic_scout_pod_flight_and_arrival_timing() {
        let mut cfg = MatchConfig::default_skirmish(92_040, "f40_pod_flight");
        cfg.set_fog_mode(FogMode::None);
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(64, 64),
            Arc::new(default_cyberpunk_registry()),
            92_040,
            2,
            cfg,
        );
        let caster = w
            .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(20, 30))
            .unwrap();

        // 15-tile east target launched from muzzle offset (~1.4 t forward):
        // matches ~229/232 total ticks after the 105-tick cast queue (124..128 flight ticks).
        let muzzle = Vec2Fx::new(Fixed::from_ratio(214, 10), Fixed::from_ratio(305, 10));
        let east_target = Vec2Fx::from_ints(35, 30);
        let pod_a = spawn_stage1_pod(&mut w, caster, muzzle, east_target, 15, unit_ids::BUILDER);
        let pod_b = spawn_stage1_pod(&mut w, caster, muzzle, east_target, -180, unit_ids::BUILDER);

        // During early vertical climb (first 20 ticks), altitude rises toward 1.0t while
        // horizontal position stays locked at muzzle and heading steers at 4 deg/tick.
        let mut events = TickEvents::new(w.tick);
        for _ in 0..20 {
            w.tick_projectiles(&mut events);
        }
        let pa_climb = w.projectiles.get(pod_a).expect("pod A still climbing");
        assert_eq!(
            pa_climb.pos, muzzle,
            "pod must not move horizontally below 1.0t delaymove"
        );
        assert!(pa_climb.altitude > Fixed::ZERO && pa_climb.altitude <= Fixed::ONE);

        // Step to tick 90 of flight: Stage 1 expires and transitions in-place to Stage 2
        // (life = 149, speed = 6.15 t/s, turn = 9 deg/t = 1638, altitude = 2.5t apex).
        for _ in 20..90 {
            w.tick_projectiles(&mut events);
        }
        let pa_s2 = w
            .projectiles
            .get(pod_a)
            .expect("pod A enters stage 2 at tick 90");
        assert_eq!(pa_s2.homing_turn_rate, 1_638);
        assert_eq!(pa_s2.remaining_ticks, 149);
        assert_eq!(pa_s2.speed, Fixed::from_int(6) + Fixed::from_ratio(3, 20));
        assert_eq!(pa_s2.altitude, Fixed::from_ratio(5, 2));

        let mut arrival_a = None;
        let mut arrival_b = None;
        for flight_tick in 91..=200_u32 {
            w.tick_projectiles(&mut events);
            if arrival_a.is_none() && w.projectiles.get(pod_a).is_none() {
                arrival_a = Some(105 + flight_tick);
            }
            if arrival_b.is_none() && w.projectiles.get(pod_b).is_none() {
                arrival_b = Some(105 + flight_tick);
            }
            if arrival_a.is_some() && arrival_b.is_some() {
                break;
            }
        }
        let ta = arrival_a.expect("pod A must land");
        let tb = arrival_b.expect("pod B must land");
        assert!(
            (225..=238).contains(&ta) && (225..=240).contains(&tb),
            "15-tile split pods must land around ticks 229/232 (got {ta} and {tb})"
        );
        let spawned_payloads = w
            .units
            .dense_slice()
            .iter()
            .filter(|u| u.unit_type == unit_ids::BUILDER)
            .count();
        assert_eq!(
            spawned_payloads, 2,
            "both split pods must spawn their payload unit on impact"
        );

        // Distance & heading variation: 8-tile north target completes inside Stage 1 (< 90 flight ticks).
        let near_north = Vec2Fx::from_ints(20, 22);
        let pod_near = spawn_stage1_pod(
            &mut w,
            caster,
            Vec2Fx::from_ints(20, 30),
            near_north,
            15,
            unit_ids::BUILDER,
        );
        let mut near_flight = None;
        for flight_tick in 1..=120_u32 {
            w.tick_projectiles(&mut events);
            if w.projectiles.get(pod_near).is_none() {
                near_flight = Some(flight_tick);
                break;
            }
        }
        let nf = near_flight.expect("8-tile north pod must land");
        assert!(
            nf < 90,
            "8-tile pod should complete within Stage 1 life (got {nf} flight ticks)"
        );
    }

    #[test]
    fn f55_shield_gen_60_tick_periodic_pulse_unit_behavior() {
        let mut cfg = MatchConfig::default_skirmish(92_055, "f55_shield_pulse");
        cfg.set_fog_mode(FogMode::None);
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(32, 32),
            Arc::new(default_cyberpunk_registry()),
            92_055,
            2,
            cfg,
        );
        let uid = w
            .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(16, 16))
            .unwrap();
        let mut prof = w.unit_profile(unit_ids::TANK).clone();
        prof.max_module_slots = 6;
        prof.shield_regen_per_sec = Fixed::ZERO;
        prof.shield_regen_delay_ticks = 600;
        w.set_unit_profile(unit_ids::TANK, prof);

        // Configure 1 completed ShieldGen slot while unit is inside shield_regen_delay.
        {
            let u = w.units.get_mut(uid).unwrap();
            u.max_shield = 1_000;
            u.shield = 500;
            u.last_damaged_tick = Some(w.tick.0);
            u.modular_slots[0].kind = ModularSlotKind::ShieldGen;
            u.modular_slot_work[0].completed = true;
            u.modular_slot_income_timers[0] = 0;
        }

        // AT008: A completed ShieldGen pulses +30 immediately on its first active update,
        // schedules 60 ticks later (countdown = 59), and pulses again on tick 61.
        for t in 1..=61_u32 {
            let before = w.units.get(uid).unwrap().shield;
            w.tick_shields_and_self_repair();
            let after = w.units.get(uid).unwrap().shield;
            if t == 1 || t == 61 {
                assert_eq!(after, before + 30, "exact +30 shield pulse on tick {t}");
            } else {
                assert_eq!(after, before, "no pulse on tick {t}");
            }
        }

        // Verify 2 completed ShieldGen slots pulse +60 on due tick and clamp cleanly at max_shield.
        {
            let u = w.units.get_mut(uid).unwrap();
            u.shield = 955;
            u.modular_slots[1].kind = ModularSlotKind::ShieldGen;
            u.modular_slot_work[1].completed = true;
            u.modular_slot_children[0].auto_trigger_cooldown = 0;
            u.modular_slot_children[1].auto_trigger_cooldown = 0;
            u.modular_slot_income_timers[0] = 0;
            u.modular_slot_income_timers[1] = 0;
        }
        w.tick_shields_and_self_repair();
        assert_eq!(
            w.units.get(uid).unwrap().shield,
            1_000,
            "dual ShieldGen pulse (+60) must clamp cleanly to max_shield (1000)"
        );
        assert_eq!(w.units.get(uid).unwrap().modular_slot_income_timers[0], 59);
        assert_eq!(w.units.get(uid).unwrap().modular_slot_income_timers[1], 59);
    }

    #[test]
    fn f48_under_construction_takes_exact_175_pct_damage() {
        let mut cfg = MatchConfig::default_skirmish(92_048, "f48_175x_exact");
        cfg.set_fog_mode(FogMode::None);
        let mut w = SimWorld::with_world(
            MapData::flat_industrial(32, 32),
            Arc::new(default_cyberpunk_registry()),
            92_048,
            2,
            cfg,
        );
        let unfinished = w
            .spawn_unit(
                TeamId(0),
                unit_ids::COMMAND_CENTER,
                Vec2Fx::from_ints(10, 16),
            )
            .unwrap();
        let completed = w
            .spawn_unit(
                TeamId(0),
                unit_ids::COMMAND_CENTER,
                Vec2Fx::from_ints(22, 16),
            )
            .unwrap();
        {
            let u = w.units.get_mut(unfinished).unwrap();
            u.under_construction = true;
            u.max_hp = 1_100;
            u.hp = 1_100;
            let c = w.units.get_mut(completed).unwrap();
            c.under_construction = false;
            c.max_hp = 1_100;
            c.hp = 1_100;
        }
        let mut events = TickEvents::new(w.tick);
        w.apply_damage_with_modifiers(unfinished, None, None, 100, 0, 100, 100, &mut events);
        w.apply_damage_with_modifiers(completed, None, None, 100, 0, 100, 100, &mut events);
        assert_eq!(
            w.units.get(unfinished).unwrap().hp,
            925,
            "unfinished 1,100 HP structure taking 100 damage must receive exact 1.75x = 175 -> 925 HP"
        );
        assert_eq!(
            w.units.get(completed).unwrap().hp,
            1_000,
            "completed 1,100 HP structure control taking 100 damage must receive 100 -> 1,000 HP"
        );
    }
}

#[cfg(test)]
mod combat_boundary_tests {
    use std::sync::Arc;

    use rw_types::{Fixed, FogMode, MatchConfig, ProjectileKind, TeamId, Vec2Fx};

    use crate::{MapData, SimWorld, TickEvents, default_cyberpunk_registry, unit_ids};

    fn world() -> SimWorld {
        let mut config = MatchConfig::default_skirmish(4, "combat_boundaries");
        config.set_fog_mode(FogMode::None);
        config.nukes_enabled = true;
        SimWorld::with_world(
            MapData::flat_industrial(80, 64),
            Arc::new(default_cyberpunk_registry()),
            4,
            2,
            config,
        )
    }

    #[test]
    fn radial_damage_rounds_once_after_the_falloff_bias() {
        let area = super::AreaHit {
            damage: 200,
            radius: Fixed::ONE,
            min_radius_px: 0.0,
            no_falloff: false,
            from_edge: false,
        };
        for (distance, damage) in [
            (2, 200_f32),
            (10, f32::from_bits(0x42f0_0001)),
            (15, 70.),
            (20, 20.),
        ] {
            let delta = Vec2Fx::new(Fixed::from_ratio(distance, 20), Fixed::ZERO);
            let Some(super::DamageAmount::Precise(value)) = area.radial_damage(delta, Fixed::ONE)
            else {
                panic!("missing damage")
            };
            assert_eq!(value.to_bits(), damage.to_bits());
        }
        assert!(area.damage_at(21., Fixed::ONE).is_none());
        let flat = super::AreaHit {
            no_falloff: true,
            ..area
        };
        assert!(matches!(
            flat.damage_at(20., Fixed::ZERO),
            Some(super::DamageAmount::Whole(200))
        ));
        let edge = super::AreaHit {
            from_edge: true,
            ..area
        };
        assert!(
            matches!(edge.damage_at(40.,Fixed::ONE),Some(super::DamageAmount::Precise(v)) if v.to_bits()==20_f32.to_bits())
        );
    }

    #[test]
    fn descent_starts_strictly_inside_the_declared_radius_and_tracks_target_height() {
        let mut w = world();
        w.spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(20, 32))
            .unwrap();
        w.spawn_unit(TeamId(1), unit_ids::LAND_FACTORY, Vec2Fx::from_ints(25, 32))
            .unwrap();
        w.step_ticks(21);
        let round = &mut w.projectiles.dense_slice_mut()[0];
        let spec = crate::specs::ProjectileFlightSpec {
            ballistic_height: Fixed::ONE,
            descent_radius: Some(Fixed::from_int(3)),
            ..Default::default()
        };
        round.speed = Fixed::from_int(15);
        round.altitude = Fixed::ONE;
        round.apex_reached = true;
        let target = Fixed::HALF;
        let boundary = Fixed::from_int(3);
        round.advance_arc(spec, boundary, target);
        assert_eq!(round.altitude, Fixed::ONE);
        round.advance_arc(spec, boundary - Fixed::from_raw(1), target);
        assert_eq!(round.altitude, Fixed::from_ratio(3, 4));
        round.advance_arc(spec, boundary, target);
        assert_eq!(round.altitude, Fixed::from_ratio(3, 4));
        for _ in 0..3 {
            round.advance_arc(spec, Fixed::ONE, target);
        }
        assert_eq!(round.altitude, target);
        assert!(round.apex_reached);
    }

    #[test]
    fn custom_laser_spends_positive_energy_and_locks_only_on_overdraft() {
        for balance in [0, 1, 1000, 49_999, 50_000, 50_001] {
            let mut w = world();
            w.spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(20, 32))
                .unwrap();
            let ty = unit_ids::LAND_FACTORY;
            let defense = w
                .spawn_unit(TeamId(1), ty, Vec2Fx::from_ints(25, 32))
                .unwrap();
            w.step_ticks(21);
            let shot = &mut w.projectiles.dense_slice_mut()[0];
            shot.deflectable = true;
            shot.elapsed_ticks = 8;
            shot.deflection_hp_centi = 1000;
            let mut profile = w.unit_profile(ty).clone();
            let mut spec = crate::specs::MODULAR_SPIDER_LASER_SPEC;
            spec.recharge_per_tick_micros = 0;
            profile.laser_defense = Some(spec);
            w.set_unit_profile(ty, profile.clone());
            w.units.get_mut(defense).unwrap().laser_energy_micros = balance;
            let mut events = TickEvents::new(w.tick);
            w.tick_laser_defense(&mut events, super::LaserDefensePass::All);
            let tower = w.unit(defense).unwrap();
            let overdraft = (1..50_000).contains(&balance);
            assert_eq!(events.intercepts.len(), usize::from(balance > 0));
            assert_eq!(tower.laser_energy_micros, (balance - 50_000).max(0));
            assert_eq!(tower.laser_recharging_to_full, overdraft);
            spec.recharge_per_tick_micros = 300;
            profile.laser_defense = Some(spec);
            w.set_unit_profile(ty, profile);
            // G53: Custom lasers scan before recharging. Balances that ended at 0 unlocked
            // (0 and 50_000) recharge to 300 on tick 2 and intercept on tick 3; balances
            // above 50_000 still have positive energy on tick 2 and intercept immediately.
            let mut events = TickEvents::new(w.tick);
            w.tick_laser_defense(&mut events, super::LaserDefensePass::All);
            assert_eq!(events.intercepts.len(), usize::from(balance > 50_000));
            if !overdraft && balance <= 50_000 {
                let mut events = TickEvents::new(w.tick);
                w.tick_laser_defense(&mut events, super::LaserDefensePass::All);
                assert_eq!(events.intercepts.len(), 1);
            }
        }
    }

    #[test]
    fn uba004_only_the_initial_contact_front_deals_area_damage() {
        let mut w = world();
        let target = Vec2Fx::from_ints(50, 32);
        let launcher = w
            .spawn_unit(TeamId(1), unit_ids::ANTI_NUKE, target)
            .unwrap();
        let silo = w
            .spawn_unit(TeamId(0), unit_ids::NUKE_SILO, Vec2Fx::from_ints(10, 32))
            .unwrap();
        w.units.get_mut(launcher).unwrap().stored_anti_nukes = 1;
        w.units.get_mut(silo).unwrap().stored_nukes = 1;
        let mut events = TickEvents::new(w.tick);
        assert!(w.handle_launch_nuke(TeamId(0), silo, target, &mut events));
        w.step_ticks(210);
        w.projectiles.get_dense_mut(0).unwrap().altitude = Fixed::from_int(3);
        w.tick_anti_nuke_launchers();
        let shot = w.projectiles.dense_slice()[1].clone();
        let center = Vec2Fx::from_ints(30, 32);
        let victim = w.spawn_unit(TeamId(0), unit_ids::TANK, center).unwrap();
        let outside = w
            .spawn_unit(
                TeamId(0),
                unit_ids::TANK,
                center + Vec2Fx::new(Fixed::from_ratio(81, 2000), Fixed::ZERO),
            )
            .unwrap();
        w.rebuild_spatial_grid();
        let hp = w.unit(victim).unwrap().hp;
        w.apply_interceptor_contact(&shot, center, (600., 640., 0.), &mut events);
        assert_eq!(w.unit(victim).unwrap().hp, hp - 100);
        assert_eq!(w.unit(outside).unwrap().hp, hp);
    }

    #[test]
    fn f9_height_gate_and_expiry_release_the_global_claim() {
        let mut w = world();
        let silo = w
            .spawn_unit(TeamId(0), unit_ids::NUKE_SILO, Vec2Fx::from_ints(10, 32))
            .unwrap();
        let target = Vec2Fx::from_ints(50, 32);
        let launcher = w
            .spawn_unit(TeamId(1), unit_ids::ANTI_NUKE, target)
            .unwrap();
        let reserve = w
            .spawn_unit(TeamId(1), unit_ids::ANTI_NUKE, Vec2Fx::from_ints(55, 32))
            .unwrap();
        w.units.get_mut(silo).unwrap().stored_nukes = 1;
        w.units.get_mut(launcher).unwrap().stored_anti_nukes = 1;
        let mut events = TickEvents::new(w.tick);
        assert!(w.handle_launch_nuke(TeamId(0), silo, target, &mut events));
        w.step_ticks(210);
        let warhead = w.projectiles.dense_keys()[0];
        w.projectiles.get_mut(warhead).unwrap().altitude = Fixed::from_ratio(50, 20);
        w.tick_anti_nuke_launchers();
        assert_eq!(w.projectiles.len(), 1);
        w.projectiles.get_mut(warhead).unwrap().altitude = Fixed::from_ratio(5001, 2000);
        w.tick_anti_nuke_launchers();
        assert_eq!(w.projectiles.len(), 2);
        let interceptor = w.projectiles.dense_keys()[1];
        w.units.get_mut(reserve).unwrap().stored_anti_nukes = 1;
        w.tick_anti_nuke_launchers();
        assert_eq!(w.unit(reserve).unwrap().stored_anti_nukes, 1);
        let old = w.projectiles.get_mut(interceptor).unwrap();
        old.remaining_ticks = 1;
        let old_seq = old.spawn_seq;
        w.tick_projectiles(&mut events);
        assert!(!w.projectiles.contains(interceptor));
        w.tick_anti_nuke_launchers();
        let replacement = &w.projectiles.dense_slice()[1];
        assert_eq!(replacement.source, reserve);
        assert_eq!(replacement.target_nuke, Some(warhead));
        assert!(replacement.spawn_seq > old_seq);
        assert_eq!(w.unit(reserve).unwrap().stored_anti_nukes, 0);
        for _ in 0..500 {
            let ev = w.step(&[]);
            assert_eq!(ev.nuke_detonations, []);
            if let Some(hit) = ev.intercepts.first() {
                assert_eq!((hit.interceptor, hit.projectile), (reserve, warhead));
                return;
            }
        }
        panic!("replacement did not intercept");
    }

    #[test]
    fn f9_interceptor_requires_strict_horizontal_and_vertical_contact() {
        let mut w = world();
        let silo = w
            .spawn_unit(TeamId(0), unit_ids::NUKE_SILO, Vec2Fx::from_ints(10, 32))
            .unwrap();
        let target = Vec2Fx::from_ints(50, 32);
        w.units.get_mut(silo).unwrap().stored_nukes = 1;
        assert!(w.handle_launch_nuke(TeamId(0), silo, target, &mut TickEvents::new(w.tick)));
        w.step_ticks(210);
        let mut interceptor = w.projectiles.dense_slice()[0].clone();
        interceptor.kind = ProjectileKind::AntiNuke;
        interceptor.apex_reached = true;
        interceptor.speed = Fixed::from_int(6);
        interceptor.altitude = Fixed::from_ratio(11, 2);
        let vertical = Fixed::from_ratio(3, 20);
        let target_px = [
            crate::pixel::pixels(target.x),
            crate::pixel::pixels(target.y),
        ];
        let alt_px = crate::pixel::pixels(interceptor.altitude);
        for (distance_px, height_px, hit) in [
            (6.0_f32, 0.0_f32, false),
            (5.999_f32, 3.0_f32, false),
            (5.999_f32, 2.999_f32, true),
        ] {
            let mut shot = interceptor.clone();
            shot.pos = Vec2Fx::new(crate::pixel::tiles(target_px[0] - distance_px), target.y);
            if let Some(sf) = &mut shot.strategic_flight {
                sf.x_bits = (target_px[0] - distance_px).to_bits();
                sf.y_bits = target_px[1].to_bits();
                sf.z_bits = alt_px.to_bits();
                sf.f32_initialized = true;
            }
            assert_eq!(
                shot.advance_strategic_flight_px(
                    target,
                    [target_px[0], target_px[1], alt_px - height_px],
                )
                .0,
                hit
            );
        }
        interceptor.pos = target - Vec2Fx::new(Fixed::ONE, Fixed::ZERO);
        let lower = Fixed::from_int(3);
        assert!(!interceptor.advance_strategic_flight(target, lower));
        assert_eq!(interceptor.altitude, Fixed::from_ratio(11, 2));
        assert!(!interceptor.advance_strategic_flight(target, lower));
        assert!(interceptor.altitude < Fixed::from_ratio(11, 2));
        for _ in 0..30 {
            if interceptor.advance_strategic_flight(target, lower) {
                assert!(interceptor.altitude.saturating_sub(lower).saturating_abs() < vertical);
                return;
            }
        }
        panic!("interceptor never converged on target altitude");
    }

    #[test]
    fn f10_current_checksum_covers_projectile_order_and_next_sequence() {
        let mut w = world();
        w.spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(20, 32))
            .unwrap();
        w.spawn_unit(TeamId(1), unit_ids::LAND_FACTORY, Vec2Fx::from_ints(25, 32))
            .unwrap();
        w.step_ticks(21);
        let first = w.checksums().projectiles;
        let seq = w.allocate_object();
        let second = w.checksums().projectiles;
        assert_ne!(first, second);
        w.projectiles.get_dense_mut(0).unwrap().spawn_seq = seq;
        assert_ne!(second, w.checksums().projectiles);
    }

    #[test]
    fn f10_altitude_kind_team_and_exact_zero_capacitor_gates() {
        let mut w = world();
        let shooter = w
            .spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(20, 32))
            .unwrap();
        let tower = w
            .spawn_unit(
                TeamId(1),
                unit_ids::LASER_DEFENSE,
                Vec2Fx::from_ints(25, 32),
            )
            .unwrap();
        w.step_ticks(20);
        let ev = w.step(&[]);
        let id = ev
            .shots
            .iter()
            .find(|s| s.shooter == shooter)
            .unwrap()
            .projectile
            .unwrap();
        let mut events = TickEvents::new(w.tick);
        let min_altitude = Fixed::from_ratio(-1, 20);
        let mut shot = w.projectiles.get(id).unwrap().clone();
        shot.elapsed_ticks = 8;
        shot.deflection_hp_centi = 200;
        shot.deflectable = true;
        for (kind, altitude, team, source_id, target) in [
            (
                ProjectileKind::Beam,
                Fixed::ZERO,
                TeamId(0),
                shooter,
                Some(tower),
            ),
            (
                ProjectileKind::InstantHit,
                Fixed::ZERO,
                TeamId(0),
                shooter,
                Some(tower),
            ),
            (
                ProjectileKind::Ballistic,
                min_altitude - Fixed::from_raw(1),
                TeamId(0),
                shooter,
                Some(tower),
            ),
            (
                ProjectileKind::Ballistic,
                min_altitude,
                TeamId(1),
                tower,
                Some(shooter),
            ),
        ] {
            *w.projectiles.get_mut(id).unwrap() = crate::ProjectileState {
                kind,
                altitude,
                team,
                source: source_id,
                target_unit: target,
                ..shot.clone()
            };
            w.tick_laser_defense(&mut events, super::LaserDefensePass::All);
            assert_eq!(events.intercepts, []);
        }
        // A friendly projectile threatening an ally qualifies, even at exactly -1 px.
        let p = w.projectiles.get_mut(id).unwrap();
        p.target_unit = Some(tower);
        let spec = w
            .unit_profile(unit_ids::LASER_DEFENSE)
            .laser_defense
            .unwrap();
        w.units.get_mut(tower).unwrap().laser_energy_micros =
            spec.energy_per_shot_micros - spec.recharge_per_tick_micros;
        w.tick_laser_defense(&mut events, super::LaserDefensePass::All);
        assert_eq!(events.intercepts.len(), 1);
        assert_eq!(w.unit(tower).unwrap().laser_energy_micros, 0);
        assert!(!w.unit(tower).unwrap().laser_recharging_to_full);
        // An enemy projectile with no unit target also qualifies: deflection drops deflection HP
        // <= 0, and `tick_projectiles` removes it cleanly after its final contact step (`CB-009`).
        let p = w.projectiles.get_mut(id).unwrap();
        p.team = TeamId(0);
        p.source = shooter;
        p.target_unit = None;
        w.tick_laser_defense(&mut events, super::LaserDefensePass::All);
        assert_eq!(events.intercepts.len(), 2);
        assert!(w.unit(tower).unwrap().laser_recharging_to_full);
        assert!(w.projectiles.get(id).unwrap().deflection_hp_centi <= 0);
        w.tick_projectiles(&mut events);
        assert!(!w.projectiles.contains(id));
    }
}

#[cfg(test)]
mod combat_flight_tests {
    use std::{path::Path, sync::Arc};

    use rw_modding::ModLoader;
    use rw_types::{
        AngleFx, Fixed, FogMode, MatchConfig, PlayerCommand, PlayerId, TeamId, TerrainKind,
        TilePos, Vec2Fx,
    };

    use crate::{MapData, SimCommand, SimWorld};

    fn scene() -> SimWorld {
        let registry = Arc::new(
            ModLoader::new()
                .load_directory(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods"))
                .unwrap()
                .registry,
        );
        let mut cfg = MatchConfig::default_skirmish(123, "combat_flight");
        cfg.set_fog_mode(FogMode::None);
        let mut map = MapData::flat_industrial(80, 80);
        for x in 50..80 {
            for y in 0..80 {
                map.set_tile(TilePos::new(x, y), TerrainKind::DeepWater);
            }
        }
        let mut w = SimWorld::with_world(map, Arc::clone(&registry), 123, 2, cfg);
        for (team, y) in [(0, 5), (1, 74)] {
            w.spawn_unit(
                TeamId(team),
                registry.unit_by_code_name("command_center").unwrap().id,
                Vec2Fx::from_ints(5, y),
            )
            .unwrap();
        }
        w
    }

    #[test]
    fn f27_fractional_beam_overflow_survives_a_following_whole_hit() {
        let mut w = scene();
        let id = w
            .spawn_unit(
                TeamId(1),
                w.registry
                    .unit_by_code_name("shielded_hovertank")
                    .unwrap()
                    .id,
                Vec2Fx::from_ints(26, 30),
            )
            .unwrap();
        let target = w.units.get_mut(id).unwrap();
        target.set_hp(100);
        target.shield = 1;
        let mut events = super::TickEvents::new(w.tick);
        for amount in [
            super::DamageAmount::Precise(1.75),
            super::DamageAmount::Whole(3),
        ] {
            w.apply_damage_full_with_team(
                id.into(),
                None,
                Some(TeamId(0)),
                None,
                amount,
                0,
                100,
                75,
                100,
                0,
                &mut events,
            );
        }
        let target = w.unit(id).unwrap();
        assert_eq!(target.shield, 0);
        assert_eq!(target.hp_f32_bits(), 96.25_f32.to_bits());
        assert_eq!(events.damages[0].shield_damage, 1);
        assert_eq!(events.damages[1].hull_damage, 3);
    }

    #[test]
    fn f11_cone_after_reset_preserves_sub_bin_degrees() {
        let mut w = scene();
        let gun = w
            .spawn_unit(
                TeamId(0),
                w.registry.unit_by_code_name("tank").unwrap().id,
                Vec2Fx::from_ints(20, 30),
            )
            .unwrap();
        let target = w
            .spawn_unit(
                TeamId(1),
                w.registry.unit_by_code_name("land_factory_t1").unwrap().id,
                Vec2Fx::from_ints(26, 30),
            )
            .unwrap();
        // Measure the cone about an exactly eastward line of sight.
        assert!(w.set_mount_aim_spread(gun, 0, Some(0.0)));
        w.units.get_mut(gun).unwrap().turrets[0].reload_remaining = 100;
        w.step(&[SimCommand::Player {
            player: PlayerId(0),
            command: PlayerCommand::AttackTarget {
                units: vec![gun],
                target,
                queued: false,
            },
        }]);
        w.step_ticks(4);
        let bins =
            (1088..=1096).map(|raw| (super::degrees(AngleFx::from_raw(raw)), false, raw <= 1092));
        let literal = [
            (5.99, true, true),
            (6.0, true, false),
            (9.0, true, false),
            (12.25, true, false),
        ];
        for (angle, precise, fires) in bins.chain(literal) {
            let gun_state = w.units.get_mut(gun).unwrap();
            let t = &mut gun_state.turrets[0];
            t.local_angle = super::angle_bin(angle);
            t.world_angle = t.local_angle;
            if precise {
                t.has_precise_angle = true;
                t.world_angle_f32_bits = angle.to_bits();
            }
            t.reload_remaining = 0;
            t.ramp_warmup_ticks = 0;
            let ev = w.step(&[]);
            let t = &w.unit(gun).unwrap().turrets[0];
            assert_eq!(t.world_angle_f32_bits, (angle - 1.0).to_bits());
            assert_eq!(ev.shots.len(), usize::from(fires), "{angle}");
        }
    }

    struct Volley {
        releases: Vec<(i32, Vec2Fx)>,
        impacts: Vec<(i32, f64)>,
    }

    fn duel(shooter: &str, target_x: i16) -> Volley {
        let mut w = scene();
        let ship = shooter == "heavy_missile_ship";
        let target = if ship { "land_factory_t1" } else { "dropship" };
        let ty = w.registry.unit_by_code_name(shooter).unwrap().id;
        let target_ty = w.registry.unit_by_code_name(target).unwrap().id;
        let pos = Vec2Fx::from_ints(if ship { 55 } else { 20 }, 30);
        let src = w.spawn_unit(TeamId(0), ty, pos).unwrap();
        let dest = w
            .spawn_unit(TeamId(1), target_ty, Vec2Fx::from_ints(target_x / 20, 30))
            .unwrap();
        if ship {
            let profile = w.unit_profile(ty).clone();
            let u = w.units.get_mut(src).unwrap();
            u.heading = AngleFx::HALF_TURN;
            u.update_turret_world_transforms(&profile);
        } else {
            w.units.get_mut(dest).unwrap().altitude = Fixed::from_ratio(35, 20);
        }
        let mut volley = Volley {
            releases: Vec::new(),
            impacts: Vec::new(),
        };
        for tick in 1..=300 {
            let ev = if tick == 1 {
                w.step(&[SimCommand::Player {
                    player: PlayerId(0),
                    command: PlayerCommand::AttackTarget {
                        units: vec![src],
                        target: dest,
                        queued: false,
                    },
                }])
            } else {
                w.step(&[])
            };
            assert_eq!(w.unit(src).unwrap().pos, pos, "drift on tick {tick}");
            for shot in ev.shots.iter().filter(|s| s.shooter == src) {
                let p = w.projectiles.get(shot.projectile.unwrap()).unwrap();
                volley.releases.push((tick, p.pos));
            }
            if !ship && tick == 81 {
                let height = w.unit(dest).unwrap().altitude.to_f64() * 20.;
                assert!((height - 2.6).abs() < 0.001, "altitude {height}");
            }
            if ev.damages.iter().any(|e| e.target == dest) {
                let hp = w.unit(dest).map_or(0., |u| {
                    f64::from(u.hp)
                        + f64::from(i32::try_from(u.hp_heal_accum).unwrap())
                            / f64::from(i32::try_from(crate::unit::FRACTIONAL_ACCUM_UNIT).unwrap())
                });
                volley.impacts.push((tick, hp));
                if hp <= 0. {
                    break;
                }
            }
        }
        volley
    }

    fn check_position(pos: Vec2Fx, x: f64, y: f64) {
        assert!(
            (pos.x.to_f64() * 20. - x).abs() < 0.005 && (pos.y.to_f64() * 20. - y).abs() < 0.005,
            "expected ({x}, {y}), got ({}, {})",
            pos.x.to_f64() * 20.,
            pos.y.to_f64() * 20.
        );
    }

    fn check_volley(volley: &Volley, releases: &[i32], hits: &[i32], hp: f64) {
        assert_eq!(
            volley.releases.iter().map(|v| v.0).collect::<Vec<_>>(),
            releases
        );
        assert_eq!(volley.impacts.iter().map(|v| v.0).collect::<Vec<_>>(), hits);
        let last = volley.impacts.last().unwrap().1;
        assert!((last - hp).abs() < 0.01, "expected {hp}, got {last}");
    }

    #[test]
    fn f12_westbound_bays_hold_position_and_apply_splash_at_impact() {
        let volley = duel("heavy_missile_ship", 780);
        check_volley(&volley, &[1, 21, 41, 61], &[91, 113, 132, 155], 324.12183);
        for ((_, actual), expected) in volley
            .impacts
            .iter()
            .zip([985.2327, 772.23145, 544.698, 324.12183])
        {
            assert!(
                (actual - expected).abs() < 0.01,
                "expected {expected}, got {actual}"
            );
        }
        for ((_, pos), (x, y)) in volley.releases.into_iter().zip([
            (1081.0122, 589.57416),
            (1080.9896, 610.316),
            (1092.0272, 609.53),
            (1091.9955, 589.876),
        ]) {
            check_position(pos, x, y);
        }
    }

    #[test]
    fn f44_twin_missiles_stop_tracking_a_landed_transport() {
        for (x, hits, hp, first, second) in [
            (
                520,
                [50, 58],
                288.88617,
                (404.59732, 606.5725),
                (405.80795, 593.2576),
            ),
            (
                580,
                [62, 70],
                288.40536,
                (404.82675, 606.4212),
                (405.65198, 593.0793),
            ),
        ] {
            let volley = duel("aa_missile_tank", x);
            check_volley(&volley, &[3, 16], &hits, hp);
            check_position(volley.releases[0].1, first.0, first.1);
            check_position(volley.releases[1].1, second.0, second.1);
        }
    }

    #[test]
    fn f44_vertical_launchers_hand_off_to_ground_cannons_on_landing() {
        for (x, shots, hits) in [
            (
                520,
                [16, 31, 81, 122, 143, 165],
                [54, 69, 96, 135, 162, 179],
            ),
            (
                580,
                [16, 31, 81, 116, 141, 161],
                [65, 80, 105, 139, 168, 187],
            ),
        ] {
            let volley = duel("experimental_tank", x);
            check_volley(&volley, &shots, &hits, 0.);
            for (_, pos) in &volley.releases[..2] {
                check_position(*pos, 400., 600.);
            }
            if x == 520 {
                check_position(volley.releases[2].1, 442.78983, 587.6339);
            }
        }
    }

    #[test]
    fn f40_split_pods_steer_through_stage_change_and_land_independently() {
        for (x, expected) in [(400, [229, 232]), (1150, [229, 230])] {
            let mut w = scene();
            let id = w.registry.unit_by_code_name("nautilus").unwrap().id;
            let origin = Vec2Fx::new(Fixed::from_ratio(x, 20), Fixed::from_int(30));
            let source = w.spawn_unit(TeamId(0), id, origin).unwrap();
            let ability = w
                .registry
                .ability_by_code_name("launch_scout_bot")
                .unwrap()
                .id;
            let dest = origin + Vec2Fx::from_ints(15, 0);
            w.step(&[SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::UseAbility {
                    units: vec![source],
                    ability,
                    target_point: Some(dest),
                    target_unit: None,
                },
            }]);
            let mut landings = Vec::new();
            let count = w.units.len();
            for tick in 2..=250 {
                w.step_tick();
                if matches!(tick, 105 | 195) {
                    assert_eq!(w.projectiles.len(), 2);
                    for p in w.projectiles.dense_slice() {
                        if tick == 105 {
                            check_position(p.pos, origin.x.to_f64() * 20. + 27.993, 609.8305);
                        } else {
                            assert_eq!((p.age_ticks(), p.remaining_ticks), (1, 149));
                            assert!((p.speed.to_f64() - 6.15).abs() < 0.0001);
                        }
                    }
                }
                if w.units.len() > count + landings.len() {
                    landings.push(tick);
                }
            }
            assert_eq!(landings, expected);
        }
    }
}

#[cfg(test)]
mod combat_rules;
