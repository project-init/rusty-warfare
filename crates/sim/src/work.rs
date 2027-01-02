//! Physical work settings that are independent of integer UI durations, weapon
//! mounts and visual scale. Hosts may bind these settings to any registry ID.

use std::{collections::BTreeMap, sync::LazyLock};

use rw_types::{BakedRegistry, UnitTypeId};
use serde::Deserialize;

use crate::world::{IdTable, SimWorld};

/// Additional native rules for a producer, worker or product.
#[derive(Clone, Copy, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "independent unit work and death settings"
)]
pub struct WorkRules {
    /// Dedicated defensive mount (lateral, forward, barrel) in pixels.
    pub interceptor_mount_px: Option<[i16; 3]>,
    /// Lock propulsion while upgrading to this form.
    pub upgrade_cannot_move: bool,
    /// Aim the hull during deployment, allowing the reverse bearing.
    pub deploy_heading: Option<f32>,
    /// Mass in individual contact units after deployment.
    pub deployed_contact_mass: Option<u32>,
    /// Suppress body scorch marks while retaining any independent leg effects.
    pub hide_scorch_mark: bool,
    /// Override the default body explosion.
    pub explode_on_death: Option<bool>,
    /// Override creation of the smoke and ash emitters.
    pub death_smoke: Option<bool>,
    /// Fraction of a full product per update at normal speed.
    pub build_rate: Option<f32>,
    /// Live construction level when distinct from the menu's type level.
    pub construction_level: Option<u8>,
    /// Fraction of a downgrade action per update.
    pub revert_rate: Option<f32>,
    /// Alternative authored duration, converted to a rate before accumulation.
    pub revert_seconds: Option<f32>,
    /// Bonuses on the target take precedence over resource-pool defaults.
    pub extra_range: f32,
    /// Restrict live repair and dismantling to structures.
    pub structures_only: bool,
    /// Embark newly produced units directly into cargo while on dry land.
    pub embark_on_produce_on_land: bool,
    /// Resource gathering multiplier, independent of construction speed.
    pub resource_multiplier: Option<f32>,
    /// Custom production origin and first leg.
    pub exit: Option<Exit>,
    /// Construction tool distinct from the combat mounts.
    pub tool: Option<Tool>,
    /// Physical flight independent of presentation height.
    pub lift: Option<Lift>,
    /// Start at drop altitude (`170 px` / `8.5 tiles`) with initial fall speed when spawned
    /// as a match starting preset unit (`P10`).
    pub start_falling_when_starting_unit: bool,
    /// When `true`, hostile units cannot retain a Guard assignment against this unit type (`O11`).
    pub cannot_be_guarded: bool,
    /// Softness divisor for pair collision separation (`0` = rigid default).
    pub soft_collision_on_all: u8,
    /// Reverse speed multiplier relative to forward speed (default `0.6`).
    pub reverse_speed_percentage: Option<f32>,
    /// Extra pathfinding clearance threshold (default `0`).
    pub clearance_threshold: u8,
    /// Whether this unit participates in leader-relative default formations (`M22`, default `true`).
    pub joins_group_formations: Option<bool>,
    /// Per-form binary32 propulsion and turning profile (`M05`–`M10`, `M15`, `M23`).
    pub motion: Option<MotionForm>,
    /// Declarative alternate airborne form for ground-to-air transforming units (`DF006`).
    pub air_form: Option<MotionForm>,
    /// Optional declarative motion form while traversing water (`SC-047`/`DA-014`).
    pub water_form: Option<MotionForm>,
    /// Optional declarative motion form while submerged (`SC-006`/`SC-047`/`DA-014`).
    pub submerged_form: Option<MotionForm>,
    /// Explicit per-tick deploy conversion rate (replaces hardcoded tick-count sniffs).
    pub deploy_rate: Option<f32>,
    /// Explicit per-tick undeploy conversion rate (replaces hardcoded tick-count sniffs).
    pub undeploy_rate: Option<f32>,
    /// Raw binary32 nuke build rate per update before factory speed (`T05`).
    pub nuke_build_rate: Option<f32>,
    /// Raw binary32 anti-nuke build rate per update before factory speed (`T05`).
    pub anti_nuke_build_rate: Option<f32>,
    /// Live factory speed multiplier override (`T05`).
    pub factory_speed: Option<f32>,
    /// Per-form transport disembark geometry and unload gating (`T21`, `T22`).
    pub cargo_exit: Option<CargoExit>,
    /// Periodic hover bobbing profile (`G07`: Landing Craft `3 + 1.5 * sin(phase)` at `0.1 px/t`).
    pub hover_bob: Option<HoverBob>,
    /// Submerged-only birth and diving profile (`G35`: `z=0` birth, `target=-8`, drift, falling accel).
    pub submerge_bob: Option<SubmergeBob>,
    /// Whether root turrets rotate along with hull yaw updates (default `true`).
    pub turret_rotate_with_body: Option<bool>,
}

impl WorkRules {
    /// Constant zero/default work settings for zero-copy reference fallback.
    pub(crate) const DEFAULT: Self = Self {
        interceptor_mount_px: None,
        upgrade_cannot_move: false,
        deploy_heading: None,
        deployed_contact_mass: None,
        hide_scorch_mark: false,
        explode_on_death: None,
        death_smoke: None,
        build_rate: None,
        construction_level: None,
        revert_rate: None,
        revert_seconds: None,
        extra_range: 0.0_f32,
        structures_only: false,
        embark_on_produce_on_land: false,
        resource_multiplier: None,
        exit: None,
        tool: None,
        lift: None,
        start_falling_when_starting_unit: false,
        cannot_be_guarded: false,
        soft_collision_on_all: 0,
        reverse_speed_percentage: None,
        clearance_threshold: 0,
        joins_group_formations: None,
        motion: None,
        air_form: None,
        water_form: None,
        submerged_form: None,
        deploy_rate: None,
        undeploy_rate: None,
        nuke_build_rate: None,
        anti_nuke_build_rate: None,
        factory_speed: None,
        cargo_exit: None,
        hover_bob: None,
        submerge_bob: None,
        turret_rotate_with_body: None,
    };
}

static DEFAULT_WORK_RULES: WorkRules = WorkRules::DEFAULT;

/// Per-turret binary32 rotation overrides bound from `work.toml`.
#[derive(Clone, Copy, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TurretKinematicsOverride {
    /// Idle bearing after deployment, relative to the hull.
    pub deployed_idle_angle_deg: Option<i16>,
    /// Recenter this mount when idle.
    pub reset: Option<bool>,
    /// Recenter override in the deployed form.
    pub deployed_reset: Option<bool>,
    /// Half angle, period, turn scale and random delay limit.
    pub sweep: Option<(f32, f32, f32, i32)>,
    /// Pause sweeps while moving.
    pub stationary_only: bool,
    /// Disable sweeps in the boost form.
    pub disable_sweep_on_boost: bool,
    /// Continuous idle angular spin per update in degrees while recenter hold is zero.
    pub idle_spin_deg: f32,
    /// Exact binary32 turret turn speed in degrees per update (avoids Q0.16 bin quantization).
    pub turn_speed_deg: Option<f32>,
}

/// Compiled per-unit turret rotation table indexed by turret socket.
#[derive(Clone, Debug, Default)]
pub(crate) struct UnitTurretKinematics {
    pub(crate) mounts: Box<[TurretKinematicsOverride]>,
}

/// Submerged-only vertical depth descent and oscillation profile (`G35`).
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SubmergeBob {
    /// Target submerged depth in pixels (`-8.0`).
    pub target_px: f32,
    /// Sinusoidal depth drift amplitude in pixels (`0.4` Probe, `0.3` Heavy Sub).
    pub drift_px: f32,
    /// Gravity acceleration while above `target + drift + 1` (`0.03`).
    pub falling_accel: f32,
}

/// Periodic vertical hover oscillation (`G07`).
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HoverBob {
    /// Resting hover height in pixels when not unloading.
    pub base_px: f32,
    /// Sinusoidal amplitude in pixels.
    pub amp_px: f32,
    /// Phase advance in degrees per update.
    pub phase_step_deg: f32,
    /// Approach rate in pixels per update.
    pub rate_px: f32,
}

/// Binary32 per-form locomotion kinematics (`z, A, B, C, D, bc, bi, bj`).
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MotionForm {
    /// Maximum speed in pixels per update (`z`).
    pub speed_px: f32,
    /// Maximum hull turn rate in degrees per update (`A`).
    pub turn_rate_deg: f32,
    /// Hull turn acceleration in degrees per update² (`B`, `<= 0` for instant turn speed).
    pub turn_accel_deg: f32,
    /// Acceleration step per update (`C`).
    pub accel: f32,
    /// Deceleration step per update (`D`).
    pub decel: f32,
    /// Reverse speed fraction (`bc`).
    pub reverse_pct: f32,
    /// Uses vector-velocity gliding integration (`bi`).
    pub gliding: bool,
    /// Moves along desired bearing independent of hull heading (`bj`).
    pub independent_bearing: bool,
}

/// Launch parameters in pixels and degrees.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Exit {
    /// Horizontal spawn offset.
    #[serde(default)]
    pub x: f32,
    /// Vertical spawn offset.
    pub y: f32,
    /// Departure length.
    pub distance: f32,
    /// Heading offset when mounted on a rotating hull.
    pub direction: Option<f32>,
}

/// Construction tool kinematics in pixels and degrees per update.
#[derive(Clone, Copy, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Tool {
    /// Rotate the hull instead of a turret.
    pub body: bool,
    /// Forward pivot.
    pub forward: f32,
    /// Lateral pivot.
    pub right: f32,
    /// Resting angle relative to the hull.
    pub idle: f32,
    /// Maximum angular speed.
    pub speed: f32,
    /// Speed change per update, zero for instant acceleration.
    pub acceleration: f32,
}

/// Physical lift settings in pixels.
#[derive(Clone, Copy, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Lift {
    /// Initial vertical spawn offset in pixels (`T17`, default `0.0`).
    pub starting_height_offset: f32,
    /// Hover amplitude, default 1.5.
    pub drift: Option<f32>,
    /// Fixed vertical speed for constant-rate aircraft.
    pub speed: Option<f32>,
    /// Keep the air target class throughout lift-off.
    pub always_airborne: bool,
    /// Minimum height for horizontal movement.
    pub move_height: f32,
    /// Only land with no active order.
    pub only_idle: bool,
}

/// Per-form transport disembark geometry and retry timing (`T21`, `T22`).
#[derive(Clone, Copy, Debug, Deserialize)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "declarative TOML flags mirroring independent per-form transport unload options"
)]
#[serde(default, deny_unknown_fields)]
pub struct CargoExit {
    /// Forward exit offset along `heading + facing_delta` in pixels.
    pub forward: f32,
    /// Lateral exit offset perpendicular to `heading + facing_delta` in pixels.
    pub right: f32,
    /// Facing delta added to carrier heading in degrees.
    pub facing_delta: f32,
    /// Alternating lateral spread magnitude in pixels (`+` for odd cargo count, `-` for even).
    pub alternating_side: f32,
    /// Automatic exit move distance in pixels.
    pub move_distance: f32,
    /// If `true`, automatic exit move is anchored at carrier center (`c - move_distance * U(h)`).
    pub move_from_carrier: bool,
    /// Fan angle in degrees added to passenger exit move bearing (`±fan_angle`).
    pub fan_angle: f32,
    /// If `true`, both `cos(h+90)` and `sin(h+90)` lateral projections apply to X while Y uses `-forward` only.
    pub dropship_x_both: bool,
    /// Reset disembarked passenger turret headings to the new body facing.
    pub reset_turrets: bool,
    /// Require carrier height strictly `< 4.0 px` to tick the unload timer.
    pub require_low_altitude: bool,
    /// Require carrier over water to unload.
    pub require_water: bool,
    /// Forbid unloading while carrier is over water.
    pub forbid_water: bool,
    /// Allow untargeted unload to proceed while carrier is moving (`A0063`/`A0067`: Support
    /// Hovertank and surfaced Nautilus use terrain-only unload predicates).
    #[serde(default)]
    pub allow_moving_unload: bool,
    /// Ticks between successive disembark attempts (default `30`).
    pub interval_ticks: u16,
    /// Optional fractional repeat delay in simulation steps.
    pub repeat_delay: Option<f32>,
    /// Explicit action enablement, independent of terrain and motion.
    pub enabled: Option<bool>,
    /// Preserve pending separation and velocity on native exits.
    pub additive_exit: bool,
    /// Preserve passenger queued waypoints across transport unload (`SC-011`).
    #[serde(default)]
    pub keep_waypoints: bool,
}

impl Default for CargoExit {
    fn default() -> Self {
        Self {
            forward: 9.0,
            right: 0.0,
            facing_delta: 180.0,
            alternating_side: 7.0,
            move_distance: 70.0,
            move_from_carrier: false,
            fan_angle: 7.0,
            dropship_x_both: false,
            reset_turrets: true,
            require_low_altitude: false,
            require_water: false,
            forbid_water: true,
            allow_moving_unload: false,
            interval_ticks: 30,
            repeat_delay: None,
            enabled: None,
            additive_exit: false,
            keep_waypoints: false,
        }
    }
}

impl WorkRules {
    /// Effective reverse speed multiplier relative to forward speed (default `0.6`).
    #[must_use]
    pub fn reverse_speed_pct(self) -> f32 {
        self.motion
            .map(|m| m.reverse_pct)
            .or(self.reverse_speed_percentage)
            .unwrap_or(0.6)
    }

    /// Whether this unit joins leader-relative default formations (`M22`).
    #[must_use]
    pub fn joins_formations(self) -> bool {
        self.joins_group_formations.unwrap_or(true)
    }

    /// Whether root turrets inherit hull yaw deltas during movement (default `true`).
    #[must_use]
    pub fn turret_rotate_with_body(self) -> bool {
        self.turret_rotate_with_body.unwrap_or(true)
    }

    pub(crate) fn downgrade(self) -> Option<f32> {
        self.revert_rate
            .or_else(|| self.revert_seconds.map(|s| 1.0 / (s * 60.0)))
            .filter(|&rate| valid_rate(rate))
    }
}

pub(crate) fn valid_rate(rate: f32) -> bool {
    (0.000_001..=1.0).contains(&rate)
}

/// Returns a dense per-`UnitTypeId` table indicating whether each builder can repair structures only.
#[must_use]
pub fn structures_only_table(registry: &BakedRegistry) -> Vec<bool> {
    let table = bind(registry);
    let max_len = registry
        .units
        .iter()
        .map(|u| usize::from(u.id.0) + 1)
        .max()
        .unwrap_or(0);
    let mut out = vec![false; max_len];
    for u in &registry.units {
        out[usize::from(u.id.0)] = table.get(u.id.0).is_some_and(|w| w.structures_only);
    }
    out
}

// Supplement the fields supported by the registry. Bind once at world
// creation or registry replacement. No string lookups in the tick loop.
#[derive(Deserialize)]
struct WorkBinding {
    id: u16,
    stock_speed_raw: i32,
    stock_scale: Option<u16>,
    stock_turn_raw: u16,
    stock_turn_deg: Option<f32>,
    stock_move_accel: Option<f32>,
    stock_move_decel: Option<f32>,
    stock_sliding: Option<bool>,
    stock_steering_model: Option<rw_types::SteeringModel>,
    stock_water_speed_raw: Option<i32>,
    stock_water_turn_raw: Option<u16>,
    stock_submerged_speed_raw: Option<i32>,
    stock_submerged_turn_raw: Option<u16>,
    stock_is_structure: Option<bool>,
    #[serde(default)]
    stock_should_reset_turret: bool,
    stock_factory_speed: Option<u16>,
    stock_deploy_ticks: Option<u32>,
    stock_undeploy_ticks: Option<u32>,
    stock_revert_ticks: Option<u32>,
    stock_ticks: u32,
    stock_nuke_ticks: Option<u32>,
    stock_anti_ticks: Option<u32>,
    #[serde(default)]
    stock_move_domain: Option<rw_types::MoveDomain>,
    stock_vertical_flight: Option<bool>,
    stock_submerged_only: Option<bool>,
    stock_can_reclaim: Option<bool>,
    stock_tech_level: Option<u8>,
    stock_contact_mass: Option<f32>,
    #[serde(default)]
    stock_transport_allowed_domains: Vec<rw_types::MoveDomain>,
    stock_transport_capacity: Option<u8>,
    stock_transport_slot_cost: Option<u8>,
    stock_transport_requires_water: Option<bool>,
    stock_transport_forbids_water_unload: Option<bool>,
    cargo_policy: Option<rw_types::CargoPolicyProto>,
    submerged_cargo_policy: Option<rw_types::CargoPolicyProto>,
    rig: Option<crate::limbs::RigDefinition>,
    water_rig: Option<crate::limbs::RigDefinition>,
    submerged_rig: Option<crate::limbs::RigDefinition>,
    #[serde(default)]
    submerged_rig_none: bool,
    #[serde(default)]
    turrets: BTreeMap<String, TurretKinematicsOverride>,
    #[serde(flatten)]
    rules: WorkRules,
}

static WORK_SETTINGS: LazyLock<BTreeMap<String, WorkBinding>> = LazyLock::new(|| {
    toml::from_str(include_str!(concat!(env!("OUT_DIR"), "/work.toml"))).unwrap_or_default()
});

fn binding_for(
    registry: &BakedRegistry,
    proto: &rw_types::UnitProto,
) -> Option<&'static WorkBinding> {
    let core = registry.mods.iter().find(|m| m.mod_id == "core")?;
    WORK_SETTINGS.get(&proto.code_name).or_else(|| {
        // A renamed bundled unit keeps its stable numeric ID. Remapped registries
        // must resolve by qualified name so IDs cannot alias replacement content.
        if registry.mods.len() != 1
            || &core.content_hash != include_bytes!(concat!(env!("OUT_DIR"), "/core.hash"))
        {
            return None;
        }
        WORK_SETTINGS.iter().find_map(|(name, binding)| {
            (binding.id == proto.id.0
                && registry
                    .unit_by_code_name(name)
                    .is_none_or(|original| original.id == proto.id))
            .then_some(binding)
        })
    })
}

pub(crate) fn cargo_policies(
    registry: &BakedRegistry,
    proto: &rw_types::UnitProto,
) -> (
    Option<&'static rw_types::CargoPolicyProto>,
    Option<&'static rw_types::CargoPolicyProto>,
) {
    binding_for(registry, proto).map_or((None, None), |b| {
        // P2SC-008: If a mod patched transport domains/capacity/slot_cost, invalidate the
        // bundled `work.toml` cargo policy override so the modded traits take effect.
        let transport_patched = proto.traits.transport_allowed_domains
            != b.stock_transport_allowed_domains
            || proto.traits.transport_capacity != b.stock_transport_capacity
            || proto.traits.transport_slot_cost != b.stock_transport_slot_cost;
        if transport_patched {
            (None, None)
        } else {
            (b.cargo_policy.as_ref(), b.submerged_cargo_policy.as_ref())
        }
    })
}

pub(crate) fn bind_forms(
    registry: &BakedRegistry,
    unit: &rw_types::UnitProto,
    profile: &mut crate::UnitSimProfile,
) {
    let Some(binding) = binding_for(registry, unit) else {
        return;
    };
    // P2SC-008: Only apply stock `deployed_contact_mass` when `contact_mass` was not patched.
    if unit.traits.contact_mass.map(f32::to_bits) == binding.stock_contact_mass.map(f32::to_bits) {
        profile.deployed_contact_mass = binding.rules.deployed_contact_mass;
    }
    if let Some(spec) = &mut profile.anti_nuke_spec {
        spec.mount_px = binding.rules.interceptor_mount_px;
    }
    for (spec, proto) in profile.turrets.iter_mut().zip(&unit.traits.turrets) {
        if let Some(def) = binding.turrets.get(&proto.name) {
            spec.deployed_idle_angle_deg = def.deployed_idle_angle_deg;
            if let Some(reset) = def.reset
                && unit.traits.is_structure == binding.stock_is_structure
                && spec.should_reset_turret == binding.stock_should_reset_turret
            {
                spec.should_reset_turret = reset;
            }
            spec.idle_sweep = def
                .sweep
                .map(|(a, d, v, r)| crate::specs::IdleSweepSpec::new(a, d, v, r));
        }
    }
}

fn reconcile_common_motion_traits(
    form: &mut MotionForm,
    unit: &rw_types::UnitProto,
    binding: &WorkBinding,
) {
    if unit.traits.move_acceleration.map(f32::to_bits) != binding.stock_move_accel.map(f32::to_bits)
        && let Some(accel) = unit.traits.move_acceleration
    {
        form.accel = accel;
    }
    if unit.traits.move_deceleration.map(f32::to_bits) != binding.stock_move_decel.map(f32::to_bits)
        && let Some(decel) = unit.traits.move_deceleration
    {
        form.decel = decel;
    }
    if unit.traits.move_sliding_mode != binding.stock_sliding
        && let Some(sliding) = unit.traits.move_sliding_mode
    {
        form.gliding = sliding;
        form.independent_bearing = sliding;
    }
    if unit.traits.steering_model != binding.stock_steering_model
        && let Some(model) = unit.traits.steering_model
    {
        form.turn_accel_deg = match model {
            rw_types::SteeringModel::SlidingAircraft => 0.04_f32,
            rw_types::SteeringModel::Tracked => 0.25_f32,
            _ => -1.0_f32,
        };
    }
}

fn reconcile_air_form(
    air: &mut MotionForm,
    unit: &rw_types::UnitProto,
    binding: &WorkBinding,
    derived_profile: Option<&crate::specs::UnitSimProfile>,
    speed_changed: bool,
    turn_changed: bool,
) {
    if speed_changed && let Some(profile) = derived_profile {
        let new_ground_px = crate::pixel::scalar(profile.effective_move_speed) / 3.0_f32;
        let stock_ground_px = binding.rules.motion.map_or_else(
            || crate::pixel::scalar(rw_types::Fixed::from_raw(binding.stock_speed_raw)) / 3.0,
            |m| m.speed_px,
        );
        if stock_ground_px > 0.0_f32 {
            air.speed_px *= new_ground_px / stock_ground_px;
        } else {
            air.speed_px = new_ground_px;
        }
    }
    if turn_changed {
        let new_turn_deg = unit
            .traits
            .turn_rate_deg_per_tick
            .unwrap_or_else(|| f32::from(unit.turn_rate_per_tick) * (360.0_f32 / 65_536.0_f32));
        let stock_turn_deg = binding.rules.motion.map_or_else(
            || {
                binding.stock_turn_deg.unwrap_or_else(|| {
                    f32::from(binding.stock_turn_raw) * (360.0_f32 / 65_536.0_f32)
                })
            },
            |m| m.turn_rate_deg,
        );
        if stock_turn_deg > 0.0_f32 {
            air.turn_rate_deg *= new_turn_deg / stock_turn_deg;
        } else {
            air.turn_rate_deg = new_turn_deg;
        }
    }
    reconcile_common_motion_traits(air, unit, binding);
}

fn reconcile_medium_form(
    form_slot: &mut Option<MotionForm>,
    unit: &rw_types::UnitProto,
    binding: &WorkBinding,
    speed_changed: bool,
    turn_changed: bool,
    patched_speed: Option<rw_types::Fixed>,
    patched_turn: Option<u16>,
) {
    let Some(form) = form_slot else {
        return;
    };
    if speed_changed {
        if let Some(spd) = patched_speed {
            form.speed_px = crate::pixel::scalar(spd) / 3.0_f32;
        } else {
            *form_slot = None;
            return;
        }
    }
    if turn_changed {
        if let Some(tr) = patched_turn {
            form.turn_rate_deg = f32::from(tr) * (360.0_f32 / 65_536.0_f32);
        } else {
            *form_slot = None;
            return;
        }
    }
    reconcile_common_motion_traits(form, unit, binding);
}

#[expect(
    clippy::too_many_lines,
    reason = "invalidates stock work.toml defaults across all mod-patchable trait families in one pass"
)]
fn reconcile_binding_rules(
    binding: &WorkBinding,
    unit: &rw_types::UnitProto,
    registry: &BakedRegistry,
) -> WorkRules {
    let mut rules = binding.rules;
    // Preserve stock binary32 values only for unchanged source fields (`DA-004`).
    let speed_changed = unit.move_speed.to_raw() != binding.stock_speed_raw
        || unit.traits.speed_scale_pct != binding.stock_scale;
    let turn_changed = unit.turn_rate_per_tick != binding.stock_turn_raw
        || unit.traits.turn_rate_deg_per_tick.map(f32::to_bits)
            != binding.stock_turn_deg.map(f32::to_bits);
    let water_speed_changed = unit.traits.water_move_speed.map(rw_types::Fixed::to_raw)
        != binding.stock_water_speed_raw
        || unit.traits.speed_scale_pct != binding.stock_scale;
    let water_turn_changed = unit.traits.water_turn_rate_per_tick != binding.stock_water_turn_raw;
    let submerged_speed_changed = unit
        .traits
        .submerged_move_speed
        .map(rw_types::Fixed::to_raw)
        != binding.stock_submerged_speed_raw
        || unit.traits.speed_scale_pct != binding.stock_scale;
    let submerged_turn_changed =
        unit.traits.submerged_turn_rate_per_tick != binding.stock_submerged_turn_raw;

    let derived_profile = (speed_changed || water_speed_changed || submerged_speed_changed)
        .then(|| crate::specs::UnitSimProfile::derive_from_proto_in_registry(unit, registry));

    if let Some(form) = &mut rules.motion {
        if speed_changed && let Some(profile) = &derived_profile {
            form.speed_px = crate::pixel::scalar(profile.effective_move_speed) / 3.0_f32;
        }
        if turn_changed {
            form.turn_rate_deg = unit
                .traits
                .turn_rate_deg_per_tick
                .unwrap_or_else(|| f32::from(unit.turn_rate_per_tick) * (360.0_f32 / 65_536.0_f32));
        }
        reconcile_common_motion_traits(form, unit, binding);
    }
    if let Some(air) = &mut rules.air_form {
        reconcile_air_form(
            air,
            unit,
            binding,
            derived_profile.as_ref(),
            speed_changed,
            turn_changed,
        );
    }
    reconcile_medium_form(
        &mut rules.water_form,
        unit,
        binding,
        water_speed_changed,
        water_turn_changed,
        derived_profile.as_ref().and_then(|p| p.water_move_speed),
        unit.traits.water_turn_rate_per_tick,
    );
    reconcile_medium_form(
        &mut rules.submerged_form,
        unit,
        binding,
        submerged_speed_changed,
        submerged_turn_changed,
        derived_profile
            .as_ref()
            .and_then(|p| p.submerged_move_speed),
        unit.traits.submerged_turn_rate_per_tick,
    );

    if unit.traits.production_speed_mult_pct != binding.stock_factory_speed {
        rules.factory_speed = None;
    }
    if unit.traits.deploy_ticks != binding.stock_deploy_ticks {
        rules.deploy_rate = None;
    }
    if unit.traits.undeploy_ticks != binding.stock_undeploy_ticks {
        rules.undeploy_rate = None;
    }
    if unit.traits.revert_ticks != binding.stock_revert_ticks {
        rules.revert_rate = None;
        rules.revert_seconds = None;
    }
    if unit.traits.production_time_ticks.is_some() || unit.build_time_ticks != binding.stock_ticks {
        rules.build_rate = None;
    }
    if unit.traits.nuke_spec.as_ref().map(|spec| spec.build_ticks) != binding.stock_nuke_ticks {
        rules.nuke_build_rate = None;
    }
    if unit
        .traits
        .anti_nuke_spec
        .as_ref()
        .map(|spec| spec.build_ticks)
        != binding.stock_anti_ticks
    {
        rules.anti_nuke_build_rate = None;
    }
    // P2SC-008: Invalidate remaining 6 trait families when patched by a mod.
    if unit.traits.can_reclaim != binding.stock_can_reclaim && unit.traits.can_reclaim == Some(true)
    {
        rules.resource_multiplier = None;
    }
    let req_water_changed =
        unit.traits.transport_requires_water != binding.stock_transport_requires_water;
    let forbid_water_changed =
        unit.traits.transport_forbids_water_unload != binding.stock_transport_forbids_water_unload;
    if (req_water_changed || forbid_water_changed)
        && let Some(exit) = rules.cargo_exit.as_mut()
    {
        if req_water_changed {
            exit.require_water = unit.traits.transport_requires_water.unwrap_or(false);
        }
        if forbid_water_changed {
            exit.forbid_water = unit.traits.transport_forbids_water_unload.unwrap_or(false);
        }
    }
    if binding
        .stock_move_domain
        .is_some_and(|stock_dom| unit.move_domain != stock_dom)
    {
        rules.lift = None;
        rules.hover_bob = None;
        rules.submerge_bob = None;
        rules.air_form = None;
        rules.water_form = None;
        rules.submerged_form = None;
        if let Some(m) = &mut rules.motion {
            m.gliding = unit.traits.move_sliding_mode.unwrap_or(false);
        }
    }
    if unit.traits.vertical_flight != binding.stock_vertical_flight
        && unit.traits.vertical_flight == Some(false)
    {
        rules.lift = None;
        rules.hover_bob = None;
    }
    if unit.traits.submerged_only != binding.stock_submerged_only
        && unit.traits.submerged_only == Some(false)
    {
        rules.submerge_bob = None;
    }
    if unit.traits.tech_level != binding.stock_tech_level {
        rules.construction_level = None;
    }
    rules
}

pub(crate) fn bind(registry: &BakedRegistry) -> IdTable<WorkRules> {
    let mut table = IdTable::new();
    for unit in &registry.units {
        if let Some(binding) = binding_for(registry, unit) {
            table.insert(unit.id.0, reconcile_binding_rules(binding, unit, registry));
        }
    }
    table
}

/// Compile sparse limb rig definitions for each bound unit.
pub(crate) fn bind_rigs(registry: &BakedRegistry) -> IdTable<crate::limbs::UnitRigSet> {
    let mut table = IdTable::new();
    for unit in &registry.units {
        let Some(binding) = binding_for(registry, unit) else {
            continue;
        };
        let land = binding.rig.as_ref().and_then(|rig| rig.bake().ok());
        let surface = binding.water_rig.as_ref().and_then(|rig| rig.bake().ok());
        let submerged = if binding.submerged_rig_none {
            None
        } else {
            binding
                .submerged_rig
                .as_ref()
                .and_then(|rig| rig.bake().ok())
        };
        let has_form_variants = binding.water_rig.is_some()
            || binding.submerged_rig.is_some()
            || binding.submerged_rig_none;
        if land.is_some() || surface.is_some() || submerged.is_some() {
            table.insert(
                unit.id.0,
                crate::limbs::UnitRigSet {
                    land,
                    surface,
                    submerged,
                    has_form_variants,
                },
            );
        }
    }
    table
}

/// Bind per-turret binary32 rotation overrides (`idle_spin_deg` and exact `turn_speed_deg`)
/// for a single unit prototype from an explicit slice of [`rw_types::TurretProto`] mounts.
pub(crate) fn bind_unit_turret_kinematics_from_protos(
    registry: &BakedRegistry,
    unit: &rw_types::UnitProto,
    protos: &[rw_types::TurretProto],
) -> Option<UnitTurretKinematics> {
    const DEGREES_PER_BIN: f32 = 360.0_f32 / 65_536.0_f32;
    let binding = binding_for(registry, unit)?;
    if binding.turrets.is_empty() || protos.is_empty() {
        return None;
    }
    let mut mounts = Vec::with_capacity(protos.len());
    let mut any = false;
    for turret in protos {
        let mut ov = binding
            .turrets
            .get(&turret.name)
            .copied()
            .unwrap_or_default();
        // Drop stock exact turn-speed override if a mod altered the mount's baked turn rate.
        if let Some(exact) = ov.turn_speed_deg {
            let baked_deg = f32::from(turret.turn_rate_per_tick) * DEGREES_PER_BIN;
            if (baked_deg - exact).abs() > 0.05_f32 {
                ov.turn_speed_deg = None;
            }
        }
        if ov.idle_spin_deg != 0.0_f32 {
            any = true;
        }
        if ov.turn_speed_deg.is_some() || ov.sweep.is_some() || ov.deployed_reset.is_some() {
            any = true;
        }
        mounts.push(ov);
    }
    any.then(|| UnitTurretKinematics {
        mounts: mounts.into_boxed_slice(),
    })
}

/// Reconciles cached per-turret overrides against an arbitrary runtime [`UnitSimProfile`]
/// override (e.g. `set_unit_profile`), clearing stale entries whenever mount counts or baked
/// turn rates diverge from the stock binding.
pub(crate) fn reconcile_turret_kinematics_for_profile(
    existing: Option<&UnitTurretKinematics>,
    profile: &crate::specs::UnitSimProfile,
) -> Option<UnitTurretKinematics> {
    const DEGREES_PER_BIN: f32 = 360.0_f32 / 65_536.0_f32;
    let prev = existing?;
    if prev.mounts.len() != profile.turrets.len() {
        return None;
    }
    let mut mounts = Vec::with_capacity(prev.mounts.len());
    let mut any = false;
    for (spec, &orig) in profile.turrets.iter().zip(prev.mounts.iter()) {
        let mut ov = orig;
        if let Some(exact) = ov.turn_speed_deg {
            let baked_deg = f32::from(spec.turn_rate_per_tick) * DEGREES_PER_BIN;
            if (baked_deg - exact).abs() > 0.05_f32 {
                ov.turn_speed_deg = None;
            }
        }
        if ov.idle_spin_deg != 0.0_f32 {
            any = true;
        }
        if ov.turn_speed_deg.is_some() || ov.sweep.is_some() || ov.deployed_reset.is_some() {
            any = true;
        }
        mounts.push(ov);
    }
    any.then(|| UnitTurretKinematics {
        mounts: mounts.into_boxed_slice(),
    })
}

/// Bind per-turret binary32 rotation overrides (`idle_spin_deg` and exact `turn_speed_deg`)
/// into dense socket-indexed tables for O(1) tick-loop lookup.
pub(crate) fn bind_turret_kinematics(registry: &BakedRegistry) -> IdTable<UnitTurretKinematics> {
    let mut table = IdTable::new();
    for unit in &registry.units {
        if let Some(kin) =
            bind_unit_turret_kinematics_from_protos(registry, unit, &unit.traits.turrets)
        {
            table.insert(unit.id.0, kin);
        }
    }
    table
}

impl SimWorld {
    /// Returns work settings for a registry entry.
    #[must_use]
    pub fn work_rules(&self, id: UnitTypeId) -> WorkRules {
        self.work_rules.get(id.0).copied().unwrap_or_default()
    }

    /// Borrows work settings for a registry entry without copying the 320-byte struct.
    #[inline]
    #[must_use]
    pub(crate) fn work_rules_ref(&self, id: UnitTypeId) -> &WorkRules {
        self.work_rules.get(id.0).unwrap_or(&DEFAULT_WORK_RULES)
    }

    /// Binds work settings for a custom unit before spawning or issuing orders.
    pub fn set_work_rules(&mut self, id: UnitTypeId, rules: WorkRules) {
        self.work_rules.insert(id.0, rules);
        self.rebuild_unit_hot_cache();
    }

    /// Resolves the target locomotion domain, speed, turn rate, and binary32 [`MotionForm`]
    /// for a ground/air form transformation (`DF006`).
    ///
    /// Priority order:
    /// 1. Explicit `AbilityProto.transform_target` referencing a registered destination prototype
    ///    whose `move_domain` matches `target_air`.
    /// 2. For airborne form: declarative `WorkRules::air_form` (falling back to the stock jump-air
    ///    profile only for hand-built fixtures without `work.toml`).
    /// 3. For ground form: the unit's own registered prototype (`move_domain`, `move_speed`,
    ///    `turn_rate_per_tick`) and base `WorkRules::motion`.
    #[must_use]
    pub(crate) fn resolve_transform_form(
        &self,
        unit_type: UnitTypeId,
        target_air: bool,
    ) -> (rw_types::MoveDomain, rw_types::Fixed, u16, MotionForm) {
        const STOCK_AIR_FORM: MotionForm = MotionForm {
            speed_px: 2.0_f32,
            turn_rate_deg: 7.0_f32,
            turn_accel_deg: 0.8_f32,
            accel: 0.07_f32,
            decel: 0.17_f32,
            reverse_pct: 0.0_f32,
            gliding: false,
            independent_bearing: false,
        };
        const STOCK_GROUND_FORM: MotionForm = MotionForm {
            speed_px: 0.6_f32,
            turn_rate_deg: 5.0_f32,
            turn_accel_deg: 0.5_f32,
            accel: 0.07_f32,
            decel: 0.17_f32,
            reverse_pct: 1.0_f32,
            gliding: false,
            independent_bearing: false,
        };

        let proto = self.registry.unit(unit_type);
        if let Some(p) = proto {
            for &aid in &p.abilities {
                if let Some(ab) = self.registry.ability(aid)
                    && let Some(ref target_name) = ab.transform_target
                    && let Some(target_proto) = self.registry.unit_by_code_name(target_name)
                    && (target_proto.move_domain == rw_types::MoveDomain::Air) == target_air
                {
                    let rules = self.work_rules(target_proto.id);
                    let target_eff_speed = self.profile_for(target_proto.id).effective_move_speed;
                    let form = rules.motion.unwrap_or_else(|| MotionForm {
                        speed_px: crate::pixel::scalar(target_eff_speed) / 3.0_f32,
                        turn_rate_deg: f32::from(target_proto.turn_rate_per_tick)
                            * (360.0_f32 / 65_536.0_f32),
                        turn_accel_deg: 0.5_f32,
                        accel: 0.07_f32,
                        decel: 0.17_f32,
                        reverse_pct: rules.reverse_speed_pct(),
                        gliding: target_proto.move_domain == rw_types::MoveDomain::Air,
                        independent_bearing: target_proto.move_domain == rw_types::MoveDomain::Air,
                    });
                    return (
                        target_proto.move_domain,
                        target_proto.move_speed,
                        target_proto.turn_rate_per_tick,
                        form,
                    );
                }
            }
        }

        let rules = self.work_rules(unit_type);
        if target_air {
            let form = rules.air_form.unwrap_or(STOCK_AIR_FORM);
            #[expect(
                clippy::cast_possible_truncation,
                reason = "move speed in Q16.16 is bounded well within i32 range"
            )]
            let speed = rw_types::Fixed::from_raw((form.speed_px * 65_536.0_f32).round() as i32);
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "turn rate in binary angular units fits in u16"
            )]
            let turn = ((form.turn_rate_deg.clamp(0.0_f32, 359.0_f32) * 65_536.0_f32 / 360.0_f32)
                .round() as u32)
                .min(u32::from(u16::MAX)) as u16;
            (rw_types::MoveDomain::Air, speed, turn, form)
        } else {
            let form = rules.motion.unwrap_or(STOCK_GROUND_FORM);
            let ground_proto = proto.filter(|p| p.move_domain != rw_types::MoveDomain::Air);
            let domain = ground_proto.map_or(rw_types::MoveDomain::Land, |p| p.move_domain);
            let speed = ground_proto.map_or(rw_types::Fixed::from_ratio(3, 5), |p| p.move_speed);
            let turn = ground_proto.map_or(rw_types::AngleFx::from_degrees_int(5).to_raw(), |p| {
                p.turn_rate_per_tick
            });
            (domain, speed, turn, form)
        }
    }

    /// Resolves effective physical vertical-lift settings for `id`, deriving default lift
    /// behavior for any `Air` unit with `vertical_flight = true` even when cloned or renamed
    /// outside the core work table.
    #[inline]
    #[must_use]
    pub(crate) fn effective_lift(&self, id: UnitTypeId) -> Option<Lift> {
        self.work_rules_ref(id).lift.or_else(|| {
            let profile = self.profile_for(id);
            (profile.vertical_flight
                && self
                    .unit_proto(id)
                    .is_some_and(|p| p.move_domain == rw_types::MoveDomain::Air))
            .then(Lift::default)
        })
    }
}

use crate::{pixel, unit::UnitState};
use rw_types::{AngleFx, Fixed, Vec2Fx};

/// One tool update. A blueprint may be placed at 30 degrees, while actual
/// work needs an angle strictly inside that cone and a charged tool.
pub(crate) struct ToolStep {
    pub(crate) heading: AngleFx,
    pub(crate) motion: Option<(f32, f32)>,
    pub(crate) mount_slot: Option<usize>,
    pub(crate) error: f32,
    pub(crate) warmup: u16,
    pub(crate) engaged: bool,
    pub(crate) ready: bool,
}

impl SimWorld {
    /// Resolves the designated work-tool mount index on `u`, if any (`P1-16`):
    /// prefers an explicit `is_main_nano_turret` mount, or falls back to slot `0` for
    /// non-body-aligned multi-mount units, safely returning `None` for mountless units.
    #[must_use]
    pub fn work_tool_slot(&self, u: &UnitState) -> Option<usize> {
        if u.turrets.is_empty() {
            return None;
        }
        let profile = self.profile_for(u.unit_type);
        if let Some((slot, _)) = u.turrets.iter().enumerate().find(|(idx, t)| {
            profile
                .turret_spec_for(t.socket(*idx), t.weapon_id)
                .is_some_and(|s| s.is_main_nano_turret)
        }) {
            return Some(slot);
        }
        let body_tool = self.work_rules(u.unit_type).tool.is_some_and(|t| t.body)
            || profile.nano_requires_body_alignment;
        if body_tool { None } else { Some(0) }
    }

    /// Resolves the live world XYZ origin (in binary32 pixels) of `u`'s work tool (`P1-16`).
    #[must_use]
    pub fn work_tool_origin_xyz_px(&self, u: &UnitState) -> (f32, f32, f32) {
        let profile = self.profile_for(u.unit_type);
        if let Some(slot) = self.work_tool_slot(u)
            && let Some(t) = u.turrets.get(slot)
            && let Some(spec) = profile.turret_spec_for(t.socket(slot), t.weapon_id)
        {
            return crate::combat::compute_mount_muzzle_xyz_px(
                u,
                profile,
                slot,
                &spec,
                rw_types::WeaponOrigin::Turret,
                t.barrel_odd,
            );
        }
        let z_px = crate::combat::unit_vertical_height_px(u);
        if let Some(tool) = self.work_rules(u.unit_type).tool {
            let axis = Vec2Fx::from_angle(u.heading);
            let pivot = u.pos
                + axis.scale(pixel::tiles(tool.forward))
                + axis.perp().scale(pixel::tiles(tool.right));
            return (pixel::pixels(pivot.x), pixel::pixels(pivot.y), z_px);
        }
        (pixel::pixels(u.pos.x), pixel::pixels(u.pos.y), z_px)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "aims designated work-tool mount or body yaw using unified hierarchical pivot transforms"
    )]
    pub(crate) fn aim_tool(&self, u: &UnitState, point: Vec2Fx, placing: bool) -> ToolStep {
        let profile = self.profile_for(u.unit_type);
        let mut step = ToolStep {
            heading: u.heading,
            motion: u.tool_motion,
            mount_slot: None,
            error: 0.0,
            warmup: u.nano_warmup_ticks,
            engaged: false,
            ready: false,
        };
        let explicit_mount_slot = u.turrets.iter().enumerate().find_map(|(idx, t)| {
            profile
                .turret_spec_for(t.socket(idx), t.weapon_id)
                .filter(|s| s.is_main_nano_turret)
                .map(|s| (idx, s))
        });
        if let Some((slot, spec)) = explicit_mount_slot
            && let Some(t) = u.turrets.get(slot)
        {
            let (px, py, _pz) = crate::combat::resolve_mount_pivot_xyz_px(u, profile, slot, 0);
            let pivot = Vec2Fx::new(pixel::tiles(px), pixel::tiles(py));
            let parent_deg = spec
                .parent_turret
                .and_then(|p_idx| u.turrets.get(p_idx))
                .map_or_else(
                    || u.signed_heading_deg(),
                    |pt| {
                        if pt.has_precise_angle {
                            f32::from_bits(pt.world_angle_f32_bits)
                        } else {
                            f32::from(pt.world_angle.to_raw()) * (360.0 / 65536.0)
                        }
                    },
                );
            let idle_deg = f32::from(spec.base_angle_offset.to_raw()) * (360.0 / 65536.0);
            let mut angle = if t.has_precise_angle {
                f32::from_bits(t.world_angle_f32_bits)
            } else if let Some((ang, _)) = u.tool_motion {
                ang
            } else {
                parent_deg + idle_deg
            };
            let mut speed = if t.has_precise_angle {
                f32::from_bits(t.yaw_vel_f32_bits)
            } else {
                u.tool_motion.map_or(0.0_f32, |(_, s)| s)
            };
            let mut delta = (pixel::heading_degrees(point - pivot) - angle) % 360.0;
            if point == pivot {
                delta = 0.0;
            }
            if delta > 180.0 {
                delta -= 360.0;
            }
            if delta < -180.0 {
                delta += 360.0;
            }
            let accel = spec.turn_accel_deg_bits.map_or(0.0_f32, f32::from_bits);
            let limit = f32::from(spec.turn_rate_per_tick) * (360.0 / 65536.0);
            if accel > 0.0 {
                let braking =
                    delta.abs() < speed.abs() / accel && (delta.signum() == speed.signum());
                let target = if braking { accel } else { limit }.copysign(delta);
                speed += (target - speed).clamp(-accel, accel);
            } else {
                speed = limit.copysign(delta);
            }
            let turn = if delta.abs() <= speed.abs() {
                speed = 0.0;
                delta
            } else {
                speed
            };
            angle = (angle + turn) % 360.0;
            step.motion = Some((angle, speed));
            step.mount_slot = Some(slot);
            step.error = (delta - turn).abs();
            let warmup = profile.nano_warmup_ticks;
            if placing || step.error >= 30.0 {
                step.warmup = step.warmup.saturating_sub(4);
            } else {
                step.engaged = true;
                step.ready = step.warmup >= warmup;
                if u.nano_beam_active {
                    step.warmup = step.warmup.saturating_add(1).min(warmup);
                }
            }
            return step;
        }
        let tool = self.work_rules(u.unit_type).tool.or_else(|| {
            profile.nano_requires_body_alignment.then_some(Tool {
                body: true,
                speed: f32::from(u.turn_rate_per_tick) * 360.0 / 65536.0,
                ..Tool::default()
            })
        });
        if let Some(tool) = tool {
            let hull = f32::from(u.heading.to_raw()) * (360.0 / 65536.0);
            let (mut angle, mut speed) = u.tool_motion.unwrap_or((hull + tool.idle, 0.0));
            if tool.body && pixel::heading_bin(angle) != u.heading {
                angle = hull;
                speed = 0.0;
            }
            let axis = Vec2Fx::from_angle(u.heading);
            let pivot = u.pos
                + axis.scale(pixel::tiles(tool.forward))
                + axis.perp().scale(pixel::tiles(tool.right));
            let mut delta = (pixel::heading_degrees(point - pivot) - angle) % 360.0;
            if point == pivot {
                delta = 0.0;
            }
            if delta > 180.0 {
                delta -= 360.0;
            }
            if delta < -180.0 {
                delta += 360.0;
            }
            let accel = tool.acceleration;
            let limit = if tool.body && self.is_water_or_under_bridge_at(u.pos) {
                profile
                    .water_turn_rate_per_tick
                    .map_or(tool.speed, |raw| f32::from(raw) * 360.0 / 65536.0)
            } else {
                tool.speed
            };
            if accel > 0.0 {
                let braking = delta.abs() < speed.abs() / accel
                    && (tool.body || delta.signum() == speed.signum());
                let target = if braking { accel } else { limit }.copysign(delta);
                speed += (target - speed).clamp(-accel, accel);
            } else {
                speed = limit.copysign(delta);
            }
            let turn = if delta.abs() <= speed.abs() {
                speed = 0.0;
                delta
            } else {
                speed
            };
            angle = (angle + turn) % 360.0;
            step.motion = Some((angle, speed));
            if tool.body {
                step.heading = pixel::heading_bin(angle);
            }
            step.error = if tool.body {
                delta.abs()
            } else {
                (delta - turn).abs()
            };
        }
        let warmup = profile.nano_warmup_ticks;
        if placing || step.error >= 30.0 {
            step.warmup = step.warmup.saturating_sub(4);
        } else {
            step.engaged = true;
            step.ready = step.warmup >= warmup;
            if u.nano_beam_active {
                step.warmup = step.warmup.saturating_add(1).min(warmup);
            }
        }
        step
    }

    /// Effective center-to-center build reach in world tiles.
    #[must_use]
    pub fn construction_range(&self, worker: &UnitState, target: UnitTypeId) -> Fixed {
        let base = self.builder_range(worker);
        let extra = self.work_rules(target).extra_range;
        let profile = self.profile_for(target);
        let bonus = if extra > 0.0 {
            pixel::tiles(extra.trunc())
        } else if profile.is_structure && profile.requires_resource_node && base < Fixed::ONE {
            Fixed::from_ratio(17, 20)
        } else if profile.is_structure
            && self
                .registry
                .unit(target)
                .is_some_and(|p| p.move_domain == rw_types::MoveDomain::Naval)
        {
            Fixed::from_ratio(11, 2)
        } else {
            Fixed::ZERO
        };
        base + bonus
    }

    pub(crate) fn work_reach(&self, worker: &UnitState, target: UnitTypeId) -> Fixed {
        self.construction_range(worker, target) + Self::continuation(worker)
    }

    pub(crate) fn continuation(worker: &UnitState) -> Fixed {
        if worker.nano_beam_active {
            Fixed::from_ratio(1, 4)
        } else {
            Fixed::ZERO
        }
    }

    /// Resource gathering is independent of live dismantling.
    #[must_use]
    pub fn can_gather_resources(&self, worker: UnitTypeId) -> bool {
        self.profile_for(worker).can_reclaim
            && self
                .work_rules(worker)
                .resource_multiplier
                .is_none_or(|v| v.is_finite() && v > 0.0)
    }

    /// Returns `true` iff `worker` is an eligible reclaim/dismantle actor (including Repair Bays).
    ///
    /// Note (`DA-001` / `I06`): `profile.can_reclaim` gates wreck salvage and neutral resource
    /// deposit gathering (`can_gather_resources` + `ReclaimTarget::Wreck`), while any unit with an
    /// active repair tool (`repair_per_sec > 0` or deployed repair) can still dismantle friendly
    /// live units/structures.
    #[must_use]
    pub fn can_reclaim_actor(&self, worker: &UnitState) -> bool {
        let profile = self.profile_for(worker.unit_type);
        let has_repair_tool = profile.repair_per_sec > Fixed::ZERO
            || (worker.is_deployed
                && profile
                    .deployed_repair_per_sec
                    .is_some_and(|v| v > Fixed::ZERO));
        let permitted = (profile.can_reclaim && profile.build_power > 0) || has_repair_tool;
        !worker.under_construction
            && !worker.is_embarked()
            && (!worker.is_structure || profile.role == crate::specs::UnitRole::RepairBay)
            && permitted
    }

    /// Returns `true` iff `worker` is permitted to reclaim or gather `target` under live
    /// ownership, deposit, and structure-class rules.
    #[must_use]
    pub fn can_reclaim_unit(&self, worker: &UnitState, target: &UnitState) -> bool {
        if !self.can_reclaim_actor(worker)
            || target.is_embarked()
            || target.id == worker.id
            || target.hp_f32_bits() == 0
        {
            return false;
        }
        let deposit = matches!(
            self.unit_behavior(target.unit_type),
            rw_types::UnitBehavior::Deposit { .. }
        );
        if deposit {
            target.team == crate::world::NEUTRAL_TEAM && self.can_gather_resources(worker.unit_type)
        } else {
            (target.is_structure || !self.work_rules(worker.unit_type).structures_only)
                && !self.is_team_invincible(worker.team)
                && self.player_can_control_unit(worker.owner, worker.team, target)
        }
    }

    /// Check the acting worker and the target class, including live mobile sites.
    #[must_use]
    pub fn can_repair_target(&self, worker: &UnitState, target: &UnitState) -> bool {
        let profile = self.profile_for(worker.unit_type);
        worker.id != target.id
            && worker.team == target.team
            && !worker.is_embarked()
            && !worker.under_construction
            && !target.is_embarked()
            && (!worker.is_structure || profile.role == crate::specs::UnitRole::RepairBay)
            && (target.is_structure || !self.work_rules(worker.unit_type).structures_only)
            && if target.under_construction {
                let effective_build_power = if worker.is_deployed {
                    profile.deployed_build_power.unwrap_or(profile.build_power)
                } else {
                    profile.build_power
                };
                effective_build_power > 0
            } else {
                profile.repair_per_sec > Fixed::ZERO
                    || (worker.is_deployed
                        && profile
                            .deployed_repair_per_sec
                            .is_some_and(|v| v > Fixed::ZERO))
            }
    }
}

/// Default interaction for a build menu entry on a specific producer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BuildAction {
    /// Select a tile and issue a construction order.
    Place,
    /// Add a product to the producer's queue.
    Produce,
}

impl SimWorld {
    /// Resolve a build menu entry. A mobile product can be placed by one
    /// worker and queued by another producer.
    #[must_use]
    pub fn build_action(&self, producer: UnitTypeId, target: UnitTypeId) -> Option<BuildAction> {
        self.registry.unit(producer)?;
        self.registry.unit(target)?;
        let p = self.profile_for(producer);
        let t = self.profile_for(target);
        if t.tech_level > self.max_tech_level() {
            return None;
        }
        let place = if t.is_structure {
            p.can_build_structures
                && (t.nuke_spec.is_none() || p.can_build_nuke)
                && p.can_build.contains(&target)
        } else {
            p.can_force_nano_build.contains(&target)
        };
        if !p.is_structure && p.build_power > 0 && place {
            Some(BuildAction::Place)
        } else {
            self.can_queue_product(producer, target)
                .then_some(BuildAction::Produce)
        }
    }

    pub(crate) fn can_queue_product(&self, producer: UnitTypeId, target: UnitTypeId) -> bool {
        let p = self.profile_for(producer);
        let t = self.profile_for(target);
        !t.is_structure && t.tech_level <= self.max_tech_level() && p.can_produce.contains(&target)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;
    use std::sync::Arc;

    fn load_core_registry() -> BakedRegistry {
        let mods_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods");
        rw_modding::ModLoader::new()
            .load_directory(&mods_dir)
            .expect("load core registry")
            .registry
    }

    #[test]
    fn mod016_stock_core_work_rules_and_turret_reset_remain_bit_identical() {
        let reg = load_core_registry();
        let table = bind(&reg);
        let flying_mech = reg.unit_by_code_name("flying_mech").expect("flying_mech");
        let rules = table
            .get(flying_mech.id.0)
            .copied()
            .expect("flying_mech work rules");
        let air = rules.air_form.expect("stock flying_mech air_form");
        assert_eq!(air.speed_px.to_bits(), 2.0_f32.to_bits());
        assert_eq!(air.turn_rate_deg.to_bits(), 7.0_f32.to_bits());
        assert_eq!(air.accel.to_bits(), 0.07_f32.to_bits());
        assert_eq!(air.decel.to_bits(), 0.17_f32.to_bits());

        // Stock turret reset overrides remain exact on unpatched core units.
        let turret_t1 = reg.unit_by_code_name("turret_t1").expect("turret_t1");
        let turret_t1_prof =
            crate::specs::UnitSimProfile::derive_from_proto_in_registry(turret_t1, &reg);
        assert!(turret_t1_prof.turrets[0].should_reset_turret);

        let flak = reg.unit_by_code_name("flak_turret").expect("flak_turret");
        let flak_prof = crate::specs::UnitSimProfile::derive_from_proto_in_registry(flak, &reg);
        assert!(!flak_prof.turrets[0].should_reset_turret);

        let aa_tank = reg
            .unit_by_code_name("aa_missile_tank")
            .expect("aa_missile_tank");
        let aa_prof = crate::specs::UnitSimProfile::derive_from_proto_in_registry(aa_tank, &reg);
        assert!(!aa_prof.turrets[0].should_reset_turret);
    }

    #[test]
    fn mod016_work_reconciles_air_form_and_preserves_turret_reset() {
        let base_reg = load_core_registry();

        // 1. Patching `core:flying_mech` ground speed/accel recomputes `rules.air_form`.
        let mut patched_reg = base_reg.clone();
        let fm_idx = patched_reg
            .units
            .iter()
            .position(|u| u.code_name == "core:flying_mech")
            .expect("flying_mech");
        patched_reg.units[fm_idx].move_speed =
            patched_reg.units[fm_idx].move_speed + patched_reg.units[fm_idx].move_speed;
        patched_reg.units[fm_idx].traits.move_acceleration = Some(0.14);
        let patched_table = bind(&patched_reg);
        let patched_fm_id = patched_reg.units[fm_idx].id;
        let patched_air = patched_table
            .get(patched_fm_id.0)
            .and_then(|r| r.air_form)
            .expect("recomputed air_form");
        assert!(
            (patched_air.speed_px - 4.0_f32).abs() < 0.05_f32,
            "doubling flying_mech move_speed must scale air_form speed (~4.0, got {})",
            patched_air.speed_px
        );
        assert_eq!(patched_air.accel.to_bits(), 0.14_f32.to_bits());

        let sim = SimWorld::with_world(
            crate::MapData::flat_industrial(64, 64),
            Arc::new(patched_reg),
            16,
            2,
            rw_types::MatchConfig::default_skirmish(16, "mod016"),
        );
        let (_, _, _, resolved_air) = sim.resolve_transform_form(patched_fm_id, true);
        assert_eq!(
            resolved_air.speed_px.to_bits(),
            patched_air.speed_px.to_bits()
        );

        // 2. Patching `is_structure` on `core:flak_turret` (`work.toml` `reset = false`) preserves
        // the mobile turret's `should_reset_turret = true` instead of clobbering it.
        let mut reg_turret = base_reg;
        let flak_idx = reg_turret
            .units
            .iter()
            .position(|u| u.code_name == "core:flak_turret")
            .expect("flak_turret");
        reg_turret.units[flak_idx].traits.is_structure = Some(false);
        let patched_flak_prof = crate::specs::UnitSimProfile::derive_from_proto_in_registry(
            &reg_turret.units[flak_idx],
            &reg_turret,
        );
        assert!(
            patched_flak_prof.turrets[0].should_reset_turret,
            "patched mobile flak_turret must keep should_reset_turret = true"
        );
    }

    #[test]
    fn mod016_work_reconciles_water_and_submerged_forms() {
        let base_reg = load_core_registry();
        let nautilus = base_reg.unit_by_code_name("nautilus").expect("nautilus");
        let base_binding = binding_for(&base_reg, nautilus).expect("nautilus binding");
        let stock_form = MotionForm {
            speed_px: 0.6,
            turn_rate_deg: 0.8,
            turn_accel_deg: 0.05,
            accel: 0.015,
            decel: 0.05,
            reverse_pct: 0.6,
            gliding: false,
            independent_bearing: false,
        };
        let mut synthetic_binding = WorkBinding {
            id: base_binding.id,
            stock_speed_raw: base_binding.stock_speed_raw,
            stock_scale: base_binding.stock_scale,
            stock_turn_raw: base_binding.stock_turn_raw,
            stock_turn_deg: base_binding.stock_turn_deg,
            stock_move_accel: base_binding.stock_move_accel,
            stock_move_decel: base_binding.stock_move_decel,
            stock_sliding: base_binding.stock_sliding,
            stock_steering_model: base_binding.stock_steering_model,
            stock_water_speed_raw: Some(rw_types::Fixed::from_ratio(3, 5).to_raw()),
            stock_water_turn_raw: Some(146),
            stock_submerged_speed_raw: Some(rw_types::Fixed::from_ratio(9, 20).to_raw()),
            stock_submerged_turn_raw: Some(146),
            stock_is_structure: base_binding.stock_is_structure,
            stock_should_reset_turret: base_binding.stock_should_reset_turret,
            stock_factory_speed: base_binding.stock_factory_speed,
            stock_deploy_ticks: base_binding.stock_deploy_ticks,
            stock_undeploy_ticks: base_binding.stock_undeploy_ticks,
            stock_revert_ticks: base_binding.stock_revert_ticks,
            stock_ticks: base_binding.stock_ticks,
            stock_nuke_ticks: base_binding.stock_nuke_ticks,
            stock_anti_ticks: base_binding.stock_anti_ticks,
            stock_move_domain: base_binding.stock_move_domain,
            stock_vertical_flight: base_binding.stock_vertical_flight,
            stock_submerged_only: base_binding.stock_submerged_only,
            stock_can_reclaim: base_binding.stock_can_reclaim,
            stock_tech_level: base_binding.stock_tech_level,
            stock_contact_mass: base_binding.stock_contact_mass,
            stock_transport_allowed_domains: base_binding.stock_transport_allowed_domains.clone(),
            stock_transport_capacity: base_binding.stock_transport_capacity,
            stock_transport_slot_cost: base_binding.stock_transport_slot_cost,
            stock_transport_requires_water: base_binding.stock_transport_requires_water,
            stock_transport_forbids_water_unload: base_binding.stock_transport_forbids_water_unload,
            cargo_policy: None,
            submerged_cargo_policy: None,
            rig: None,
            water_rig: None,
            submerged_rig: None,
            submerged_rig_none: false,
            turrets: BTreeMap::new(),
            rules: base_binding.rules,
        };
        synthetic_binding.rules.water_form = Some(stock_form);
        synthetic_binding.rules.submerged_form = Some(stock_form);

        let mut mod_nautilus = nautilus.clone();
        mod_nautilus.traits.water_move_speed = Some(rw_types::Fixed::from_ratio(3, 5));
        mod_nautilus.traits.water_turn_rate_per_tick = Some(146);
        mod_nautilus.traits.submerged_move_speed = Some(rw_types::Fixed::from_ratio(9, 20));
        mod_nautilus.traits.submerged_turn_rate_per_tick = Some(146);
        let unpatched = reconcile_binding_rules(&synthetic_binding, &mod_nautilus, &base_reg);
        assert_eq!(
            unpatched.water_form.expect("water_form").speed_px.to_bits(),
            stock_form.speed_px.to_bits()
        );
        assert_eq!(
            unpatched
                .submerged_form
                .expect("submerged_form")
                .speed_px
                .to_bits(),
            stock_form.speed_px.to_bits()
        );

        // Patch water/submerged speeds -> recomputed in form overrides.
        mod_nautilus.traits.water_move_speed = Some(rw_types::Fixed::from_ratio(9, 5));
        mod_nautilus.traits.submerged_move_speed = Some(rw_types::Fixed::from_ratio(6, 5));
        let recomputed = reconcile_binding_rules(&synthetic_binding, &mod_nautilus, &base_reg);
        assert!((recomputed.water_form.expect("water_form").speed_px - 1.8_f32).abs() < 0.01_f32);
        assert!(
            (recomputed.submerged_form.expect("submerged_form").speed_px - 1.2_f32).abs()
                < 0.01_f32
        );

        // Clearing water/submerged turn rate from stock Some -> invalidates form override.
        mod_nautilus.traits.water_turn_rate_per_tick = None;
        mod_nautilus.traits.submerged_turn_rate_per_tick = None;
        let invalidated = reconcile_binding_rules(&synthetic_binding, &mod_nautilus, &base_reg);
        assert!(invalidated.water_form.is_none());
        assert!(invalidated.submerged_form.is_none());
    }

    #[test]
    fn embedded_work_toml_and_limb_rigs_parse_and_bake_cleanly() {
        let parsed: BTreeMap<String, WorkBinding> =
            toml::from_str(include_str!(concat!(env!("OUT_DIR"), "/work.toml")))
                .expect("embedded work.toml must parse cleanly");
        assert!(
            !parsed.is_empty(),
            "embedded work.toml must contain core work bindings"
        );
        assert_eq!(parsed.len(), WORK_SETTINGS.len());
        for (name, binding) in &parsed {
            if let Some(rig) = &binding.rig {
                assert!(
                    rig.bake().is_ok(),
                    "land rig for '{name}' must bake cleanly"
                );
            }
            if let Some(rig) = &binding.water_rig {
                assert!(
                    rig.bake().is_ok(),
                    "water rig for '{name}' must bake cleanly"
                );
            }
            if let Some(rig) = &binding.submerged_rig {
                assert!(
                    rig.bake().is_ok(),
                    "submerged rig for '{name}' must bake cleanly"
                );
            }
        }
    }
}
