//! Deterministic simulation projectile state (`Ballistic`, `Homing`, `Beam`, `InstantHit`, `Nuke`, `AntiNuke`).

use rw_types::{
    AngleFx, Fixed, PlayerId, ProjectileId, ProjectileKind, TeamId, UnitId, Vec2Fx, WeaponId,
};

/// Binary32 multi-stage scout-pod flight state (`T10`, `T11`, `T12`, `T13`).
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub(crate) struct PodFlightState {
    pub x_bits: u32,
    pub y_bits: u32,
    pub height_bits: u32,
    pub az_bits: u32,
    pub speed_bits: u32,
    pub life_bits: u32,
    pub age_bits: u32,
    pub aim_x_bits: u32,
    pub aim_y_bits: u32,
    pub wobble_phase_bits: u32,
    pub turn_rate_bits: u32,
    pub near_turn_rate_bits: u32,
    pub max_speed_bits: u32,
    pub accel_bits: u32,
    pub ballistic_delay_bits: u32,
    pub ballistic_apex_bits: u32,
    pub spread_px_bits: u32,
    pub apex_reached: bool,
}

impl PodFlightState {
    /// Executes the carrier projectile's single firing-tick short-step and height update (`T10`).
    pub(crate) fn step_carrier(&mut self) {
        let pos_x = f32::from_bits(self.x_bits);
        let pos_y = f32::from_bits(self.y_bits);
        let ax = f32::from_bits(self.aim_x_bits);
        let ay = f32::from_bits(self.aim_y_bits);
        let mut height = f32::from_bits(self.height_bits);
        let az = f32::from_bits(self.az_bits);
        let dx = ax - pos_x;
        let dy = ay - pos_y;
        let mut dist_sq = dx * dx + dy * dy;
        let mut step = f32::from_bits(self.speed_bits);
        if dist_sq < step * step {
            step = dist_sq.sqrt();
            dist_sq = 0.0_f32;
        }
        let [ux, uy] = crate::pixel::direction_deg(az);
        let nx = pos_x + ux * step;
        let ny = pos_y + uy * step;
        let err = -height;
        if err != 0.0_f32 {
            let bound = if f64::from(dist_sq) <= 0.1_f64 {
                5.0_f32
            } else {
                (err.abs() / dist_sq.sqrt() * 5.0_f32).min(5.0_f32)
            };
            height += err.clamp(-bound, bound);
        }
        self.x_bits = nx.to_bits();
        self.y_bits = ny.to_bits();
        self.height_bits = height.to_bits();
        self.life_bits = 0.0_f32.to_bits();
    }

    /// Advances a split or successor scout pod by one 60 Hz tick in binary32 (`T12`, `T13`),
    /// returning `(hit_ground, expired)` as independent predicates.
    pub(crate) fn step_pod(&mut self) -> (bool, bool) {
        let dt = 1.0_f32;
        let life = (f32::from_bits(self.life_bits) - dt).max(0.0_f32);
        let mut pos_x = f32::from_bits(self.x_bits);
        let mut pos_y = f32::from_bits(self.y_bits);
        let mut height = f32::from_bits(self.height_bits);
        let mut az = f32::from_bits(self.az_bits);
        let mut speed = f32::from_bits(self.speed_bits);
        let age = f32::from_bits(self.age_bits);
        let ax = f32::from_bits(self.aim_x_bits);
        let ay = f32::from_bits(self.aim_y_bits);

        let dx = ax - pos_x;
        let dy = ay - pos_y;
        let mut dist_sq = dx * dx + dy * dy;
        let pre_err = -height;
        let bearing = crate::pixel::bearing_degrees(dx, dy);

        let cap = if dist_sq < 225.0_f32 {
            f32::from_bits(self.near_turn_rate_bits)
        } else {
            f32::from_bits(self.turn_rate_bits)
        };
        if cap < 0.0_f32 {
            az = bearing;
        } else {
            az += crate::kinematics::angle_delta_deg(az, bearing, cap * dt);
        }

        let delay = f32::from_bits(self.ballistic_delay_bits);
        if height > delay || self.apex_reached {
            let mut step = speed * dt;
            if dist_sq < step * step {
                step = dist_sq.sqrt();
                dist_sq = 0.0_f32;
            }
            let [ux, uy] = crate::pixel::direction_deg(az);
            pos_x += ux * step;
            pos_y += uy * step;
        }

        let apex = f32::from_bits(self.ballistic_apex_bits);
        let v_step = speed * dt;
        if !self.apex_reached {
            if height < apex {
                height = (height + v_step).min(apex);
            } else if height > apex {
                height = (height - v_step).max(apex);
            }
            if height >= apex {
                self.apex_reached = true;
            }
        } else if dist_sq < 400.0_f32 {
            if height < 0.0_f32 {
                height = (height + v_step).min(0.0_f32);
            } else if height > 0.0_f32 {
                height = (height - v_step).max(0.0_f32);
            }
        }

        let max_speed = f32::from_bits(self.max_speed_bits);
        let accel = f32::from_bits(self.accel_bits) * dt;
        if speed < max_speed {
            speed = (speed + accel).min(max_speed);
        } else if speed > max_speed {
            speed = (speed - accel).max(max_speed);
        }

        let wobble_phase = f32::from_bits(self.wobble_phase_bits);
        let w_deg = (age * 360.0_f32 / 60.0_f32 + 360.0_f32 * wobble_phase) % 360.0_f32;
        let [wx, wy] = crate::pixel::direction_deg(az + 90.0_f32);
        let [_, w_sin] = crate::pixel::direction_deg(w_deg);
        let w_step = w_sin * dt;
        pos_x += wx * w_step;
        pos_y += wy * w_step;

        let hit_ground = dist_sq < 36.0_f32 && pre_err.abs() < 3.0_f32;
        let next_age = age + dt;

        self.x_bits = pos_x.to_bits();
        self.y_bits = pos_y.to_bits();
        self.height_bits = height.to_bits();
        self.az_bits = az.to_bits();
        self.speed_bits = speed.to_bits();
        self.life_bits = life.to_bits();
        self.age_bits = next_age.to_bits();

        (hit_ground, life == 0.0_f32)
    }
}

/// Scout pods transition once on expiry of their initial flight.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub(crate) enum PodStage {
    Launch,
    Terminal,
}

/// Unified binary32 projectile flight state (`G15`, `G28`, `G29`, `G32`, `G36`, `G37`, `G38`, `G39`, `G40`).
/// Stored in a cold side-table on `SimWorld` so simple ballistic rounds incur zero memory bloat.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub(crate) struct BinaryFlightState {
    pub x_bits: u32,
    pub y_bits: u32,
    pub z_bits: u32,
    pub w_bits: u32,
    pub az_bits: u32,
    pub speed_bits: u32,
    pub max_speed_bits: u32,
    pub accel_bits: u32,
    pub aim_x_bits: u32,
    pub aim_y_bits: u32,
    pub aim_z_bits: u32,
    pub life_bits: u32,
    pub age_bits: u32,
    pub turn_rate_bits: u32,
    pub near_turn_rate_bits: u32,
    pub delay_height_bits: u32,
    pub apex_bits: u32,
    pub has_arc: bool,
    pub descent_radius_sq_bits: u32,
    /// Fixed vertical climb/descent rate in px/tick (`< 0.0` = use current speed and enable accel during climb).
    pub fixed_arc_rate_bits: u32,
    pub gravity_bits: u32,
    pub true_gravity_bits: u32,
    pub wobble_amp_bits: u32,
    pub wobble_period_bits: u32,
    pub wobble_phase_bits: u32,
    pub apex_reached: bool,
    pub target_ground: bool,
}

impl BinaryFlightState {
    #[inline]
    fn approach(v: f32, target: f32, step: f32) -> f32 {
        if v < target {
            (v + step).min(target)
        } else if v > target {
            (v - step).max(target)
        } else {
            target
        }
    }

    /// Advances one 60 Hz simulation step in binary32 pixel coordinates, returning
    /// `(hit_target, expired)` as independent predicates so simultaneous hit and expiry
    /// children (`G36`) both execute cleanly.
    #[expect(
        clippy::too_many_lines,
        reason = "single sequential binary32 projectile step matching flight, vertical arc, accel, wobble, and contact order"
    )]
    pub(crate) fn step_flight(
        &mut self,
        live_target_px: Option<(f32, f32, f32)>,
        contact_r_px: f32,
    ) -> (bool, bool) {
        let dt = 1.0_f32;
        let life = (f32::from_bits(self.life_bits) - dt).max(0.0_f32);
        let mut x = f32::from_bits(self.x_bits);
        let mut y = f32::from_bits(self.y_bits);
        let mut z = f32::from_bits(self.z_bits);
        let mut w = f32::from_bits(self.w_bits);
        let mut az = f32::from_bits(self.az_bits);
        let mut speed = f32::from_bits(self.speed_bits);
        let age = f32::from_bits(self.age_bits);

        let (tx, ty, tz) = if !self.target_ground
            && let Some((lx, ly, lz)) = live_target_px
        {
            self.aim_x_bits = lx.to_bits();
            self.aim_y_bits = ly.to_bits();
            self.aim_z_bits = lz.to_bits();
            (lx, ly, lz)
        } else {
            (
                f32::from_bits(self.aim_x_bits),
                f32::from_bits(self.aim_y_bits),
                f32::from_bits(self.aim_z_bits),
            )
        };

        let dx = tx - x;
        let dy = ty - y;
        let mut dist_sq = dx * dx + dy * dy;
        let mut z_err = tz - z;
        let bearing = crate::pixel::bearing_degrees(dx, dy);

        let turn_cap = if dist_sq < 225.0_f32 {
            f32::from_bits(self.near_turn_rate_bits)
        } else {
            f32::from_bits(self.turn_rate_bits)
        };
        if turn_cap >= 0.0_f32 {
            az += crate::kinematics::angle_delta_deg(az, bearing, turn_cap * dt);
        } else {
            az = bearing;
        }
        let move_dir = az;

        let gravity = f32::from_bits(self.gravity_bits);
        let true_gravity = f32::from_bits(self.true_gravity_bits);
        if w != 0.0_f32 {
            z += w * dt;
            z_err = tz - z;
        }
        if z > 0.0_f32 {
            if gravity != 0.0_f32 {
                z -= gravity * dt;
                z_err = tz - z;
            }
            if true_gravity != 0.0_f32 {
                w -= true_gravity * dt;
            }
        }

        let apex = f32::from_bits(self.apex_bits);
        let delay_h = f32::from_bits(self.delay_height_bits);
        let has_arc = self.has_arc;
        let mut allow_accel = false;

        if !has_arc || delay_h < z || self.apex_reached {
            let mut step = speed * dt;
            allow_accel = true;
            if dist_sq < step * step {
                step = dist_sq.sqrt();
                dist_sq = 0.0_f32;
            }
            let [ux, uy] = crate::pixel::direction_deg(move_dir);
            x += ux * step;
            y += uy * step;
        }

        if has_arc {
            let fixed_rate = f32::from_bits(self.fixed_arc_rate_bits);
            let v_step = if fixed_rate < 0.0_f32 {
                allow_accel = true;
                speed * dt
            } else {
                fixed_rate * dt
            };
            if !self.apex_reached {
                z = Self::approach(z, apex, v_step);
                if z >= apex {
                    self.apex_reached = true;
                }
            } else if dist_sq < f32::from_bits(self.descent_radius_sq_bits) {
                z = Self::approach(z, tz, v_step);
            }
        } else {
            allow_accel = true;
            if z_err != 0.0_f32 {
                let mut v_cap = speed * dt;
                if f64::from(dist_sq) > 0.1_f64 {
                    v_cap = (z_err.abs() / dist_sq.sqrt() * speed * dt).min(speed * dt);
                }
                z += z_err.clamp(-v_cap, v_cap);
                z_err = tz - z;
            }
        }

        let max_speed = f32::from_bits(self.max_speed_bits);
        let accel = f32::from_bits(self.accel_bits);
        if allow_accel && max_speed > 0.0_f32 && accel != 0.0_f32 {
            speed = Self::approach(speed, max_speed, accel * dt);
        }

        let wobble_amp = f32::from_bits(self.wobble_amp_bits);
        let wobble_period = f32::from_bits(self.wobble_period_bits);
        if wobble_amp != 0.0_f32 && wobble_period > 0.0_f32 {
            let phase = f32::from_bits(self.wobble_phase_bits);
            let w_deg = (age * 360.0_f32 / wobble_period + 360.0_f32 * phase) % 360.0_f32;
            let [_, w_sin] = crate::pixel::direction_deg(w_deg);
            let w_step = w_sin * wobble_amp * dt;
            let [wx, wy] = crate::pixel::direction_deg(move_dir + 90.0_f32);
            x += wx * w_step;
            y += wy * w_step;
        }

        let v_tol = 3.0_f32
            + if w != 0.0_f32 || gravity != 0.0_f32 {
                (w * dt).abs() + (gravity * dt).abs()
            } else {
                0.0_f32
            };
        let hit = dist_sq < contact_r_px * contact_r_px && z_err.abs() < v_tol;

        self.x_bits = x.to_bits();
        self.y_bits = y.to_bits();
        self.z_bits = z.to_bits();
        self.w_bits = w.to_bits();
        self.az_bits = az.to_bits();
        self.speed_bits = speed.to_bits();
        self.life_bits = life.to_bits();
        self.age_bits = (age + dt).to_bits();
        (hit, life == 0.0_f32)
    }
}

/// Strategic motion and detonation state owned by each launched missile.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub(crate) struct StrategicFlight {
    pub acceleration: Fixed,
    pub max_speed: Fixed,
    pub move_height: Fixed,
    pub apex: Fixed,
    pub expansion_ticks: u16,
    /// Set once the warhead has triggered its one-shot `15 t` / `360`-tick fog revealer (`V10`).
    pub fog_reveal_triggered: bool,
    /// Exact binary32 coordinates & speed for long-range strategic flight (`G18`).
    pub f32_initialized: bool,
    pub x_bits: u32,
    pub y_bits: u32,
    pub z_bits: u32,
    pub speed_bits: u32,
}

/// A beam belongs to one physical emitter even if several mounts use the
/// same weapon. Attachment identities survive packing of the turret list.
#[expect(
    clippy::struct_excessive_bools,
    reason = "beam state tracks independent attachment, reuse, parent-tracking, and aim-feedback policies"
)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct BeamState {
    /// Only the current beam of this emitter can receive a refresh.
    pub attached: bool,
    pub mount: u32,
    pub emitter: u8,
    pub attachment: u64,
    pub target_attachment: u64,
    pub ramp_ticks: u32,
    /// True for custom reusable instant beams (damage dealt on commit, not per-tick ramp).
    pub is_instant_reusable: bool,
    /// Whether this beam's origin tracks the live firing mount muzzle each tick.
    pub move_with_parent: bool,
    /// Whether this beam's K/L sweep offsets feed back into the firing mount's aim bearing.
    pub aim_feedback: bool,
    /// Sweep phase (`I`, binary32).
    pub sweep_phase_bits: u32,
    /// Sweep age (`J`, binary32).
    pub sweep_age_bits: u32,
    /// Current horizontal target sweep offset in pixels (`K`, binary32).
    pub sweep_offset_x_bits: u32,
    /// Current vertical target sweep offset in pixels (`L`, binary32).
    pub sweep_offset_y_bits: u32,
    /// Constant sweep amplitude in pixels (`binary32`).
    pub sweep_offset_px_bits: u32,
    /// Target-radius sweep multiplier (`binary32`).
    pub sweep_offset_from_target_radius_bits: u32,
    /// Sweep progression speed per tick (`binary32`).
    pub sweep_speed_bits: u32,
    /// Live muzzle vertical height in pixels (`binary32`).
    pub origin_z_px_bits: u32,
}

/// Runtime state of an in-flight projectile or short-lived beam visual.
#[expect(
    clippy::struct_excessive_bools,
    reason = "projectile flags mirror weapon combat semantics cleanly"
)]
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct ProjectileState {
    /// Generational handle.
    pub id: ProjectileId,
    /// World-local insertion order, independent of arena slot reuse and packed storage.
    pub spawn_seq: u64,
    /// Weapon prototype that spawned this projectile.
    pub weapon_id: WeaponId,
    /// Simulation class (`Ballistic`, `Homing`, `Beam`, `InstantHit`, `Nuke`, `AntiNuke`).
    pub kind: ProjectileKind,
    /// Owning team (avoids friendly fire by default).
    pub team: TeamId,
    /// Firing unit handle.
    pub source: UnitId,
    /// Owning player of the firing unit (preserved for allied-safe nuclear shockwaves).
    pub source_owner: Option<PlayerId>,
    /// `true` if the firing unit was stealth-cloaked when this projectile launched.
    pub source_stealth: bool,
    /// `true` if the firing unit was submerged when this projectile launched.
    pub source_submerged: bool,
    /// Firing unit body position at launch (preserved after source death for cloak checks).
    pub source_pos: Vec2Fx,
    /// Tracked unit target for `Homing` missiles.
    pub target_unit: Option<UnitId>,
    /// Independently tracked mount on the target chassis.
    pub target_slot: Option<u8>,
    /// Tracked incoming enemy nuke handle for `AntiNuke` interceptors.
    pub target_nuke: Option<ProjectileId>,
    /// Current world-space position.
    pub pos: Vec2Fx,
    /// Previous tick world-space position (for smooth render interpolation).
    pub prev_pos: Vec2Fx,
    /// Current velocity vector in world units per second.
    pub vel: Vec2Fx,
    /// Target impact world position.
    pub target_pos: Vec2Fx,
    /// Displacement from the live target center, fixed at launch.
    pub(crate) tracking_offset: Vec2Fx,
    /// Attached continuous or reusable beam state (`P1-15`).
    pub beam: Option<BeamState>,
    /// Precise flight to a scattered ground point, independent of the live target.
    pub(crate) ground_flight: Option<GroundFlight>,
    pub(crate) strategic_flight: Option<StrategicFlight>,
    /// Travel speed in world units per second.
    pub speed: Fixed,
    /// Direct impact damage, or full-strength damage per second for a continuous beam.
    pub damage: i32,
    /// `AoE` splash radius (`Fixed::ZERO` for single-target).
    pub splash_radius: Fixed,
    /// Shield bypass percentage (`0..=100`).
    pub shield_pierce_pct: u16,
    /// Damage multiplier percentage vs structures (`50` for lightning, `100` default).
    pub building_damage_mult_pct: u16,
    /// Damage multiplier percentage vs shields (`75` for AA beam, `100` default).
    pub shield_damage_mult_pct: u16,
    /// Whether point-defense Laser Defense can intercept this projectile.
    pub deflectable: bool,
    /// Age in simulation ticks since launch for flight projectiles, or beam ramp age for
    /// continuous ramping beams.
    pub elapsed_ticks: u32,
    /// Remaining projectile deflection HP in centi-units (`100` = `1.0` std, `200` = `2.0` heavy shell,
    /// `300` = `3.0` bomber; each Laser Defense hit deals `101`, destroying at `<= 0`).
    pub deflection_hp_centi: i32,
    /// Shield defection percentage (`100` = `1.0x` normal, `10` = `0.1x` lightning turret).
    pub shield_defection_mult_pct: u16,
    /// Flat target armor ignored on impact (`0` default).
    pub armour_ignore_amount: i32,
    /// If `true`, splash damage deals flat `100%` across `splash_radius` with no linear falloff.
    pub area_damage_no_falloff: bool,
    /// Optional separate area-of-effect splash damage value (for direct + area hybrid weapons).
    pub splash_damage: Option<i32>,
    /// Optional unit prototype spawned on impact (e.g. Nautilus ballistic pod spawning `robot_crab`).
    pub spawn_unit_on_impact: Option<rw_types::UnitTypeId>,
    pub(crate) pod_stage: Option<PodStage>,
    /// Whether this projectile can hit submerged submarines.
    pub hits_submerged: bool,
    /// Whether `AoE` splash damages both air and ground targets simultaneously.
    pub splash_hits_all_domains: bool,
    /// Whether this projectile is a penetrating flamethrower stream.
    pub is_flame: bool,
    /// Original launch coordinate (used for flame-cone line penetration).
    pub origin_pos: Vec2Fx,
    /// Homing steering rate in `AngleFx` units per tick.
    pub homing_turn_rate: u16,
    /// Remaining lifetime ticks before automatic detonation/expiration.
    pub remaining_ticks: u32,
    /// Whether this projectile is an airborne target (for domain filtering).
    pub is_air_target_only: bool,
    /// Becomes true once on reaching the peak, even when descending to a lower target.
    pub apex_reached: bool,
    /// Lateral oscillation phase at launch, in thousandths of a turn.
    pub(crate) drift_phase: Option<u16>,
    /// Current vertical altitude above ground.
    pub altitude: Fixed,
    /// Whether splash/impact damage from this projectile can also hit friendly/allied units.
    pub friendly_fire: bool,
    /// Retained shooter creation sequence for deterministic stage-2 RNG after shooter death (`RC1474`).
    pub source_creation_seq: u32,
    /// Retained shooter RNG counter for deterministic stage-2 RNG after shooter death (`RC1474`).
    pub source_rng_counter: i32,
    /// Expiry-successor recursion depth (`0` for primary discharge; capped at `3`, `RC1771`).
    pub expiry_depth: u8,
    /// Whether `weapon_id` names an authored weapon prototype (false for synthetic fallback shots, `RC1495`).
    pub weapon_authored: bool,
}

impl ProjectileState {
    /// Constructs a baseline ballistic projectile with sensible defaults for integration harnesses.
    #[must_use]
    #[expect(
        clippy::too_many_arguments,
        reason = "explicit projectile constructor avoids hidden global defaults"
    )]
    pub fn basic(
        id: ProjectileId,
        spawn_seq: u64,
        weapon_id: WeaponId,
        source: UnitId,
        team: TeamId,
        pos: Vec2Fx,
        target_pos: Vec2Fx,
        damage: i32,
    ) -> Self {
        Self {
            id,
            spawn_seq,
            weapon_id,
            kind: ProjectileKind::Ballistic,
            team,
            source,
            source_owner: None,
            source_stealth: false,
            source_submerged: false,
            source_pos: pos,
            target_unit: None,
            target_slot: None,
            target_nuke: None,
            pos,
            prev_pos: pos,
            vel: Vec2Fx::ZERO,
            target_pos,
            tracking_offset: Vec2Fx::ZERO,
            beam: None,
            ground_flight: None,
            strategic_flight: None,
            speed: Fixed::ONE,
            damage,
            splash_radius: Fixed::ZERO,
            shield_pierce_pct: 0,
            building_damage_mult_pct: 100,
            shield_damage_mult_pct: 100,
            deflectable: false,
            elapsed_ticks: 0,
            deflection_hp_centi: 100,
            shield_defection_mult_pct: 100,
            armour_ignore_amount: 0,
            area_damage_no_falloff: false,
            splash_damage: None,
            spawn_unit_on_impact: None,
            pod_stage: None,
            hits_submerged: false,
            splash_hits_all_domains: false,
            is_flame: false,
            origin_pos: pos,
            homing_turn_rate: 0,
            remaining_ticks: 30,
            is_air_target_only: false,
            apex_reached: false,
            drift_phase: None,
            altitude: Fixed::ZERO,
            friendly_fire: false,
            source_creation_seq: 0,
            source_rng_counter: 0,
            expiry_depth: 0,
            weapon_authored: true,
        }
    }

    /// Sets the launch-locked tracking displacement from the live target center.
    #[must_use]
    pub const fn with_tracking_offset(mut self, offset: Vec2Fx) -> Self {
        self.tracking_offset = offset;
        self
    }
}

/// A ground shot retains its sub-tile rounding between steps. Binary32 pixel
/// coordinates are projected to the world's fixed-point grid for each snapshot.
/// Rounding back to tiles between steps can change the next bearing sample.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub(crate) struct GroundFlight {
    pub pos: [f32; 2],
    pub target: [f32; 2],
    pub height: f32,
}

impl GroundFlight {
    pub fn distance_px(self, point: Vec2Fx) -> f32 {
        let dx = crate::pixel::pixels(point.x) - self.pos[0];
        let dy = crate::pixel::pixels(point.y) - self.pos[1];
        (dx * dx + dy * dy).sqrt()
    }

    pub fn launch(pivot: Vec2Fx, angle: AngleFx, barrel: Fixed, offset: Vec2Fx) -> Self {
        let axis = crate::pixel::direction(i32::from(angle.to_raw().cast_signed()) / 8);
        let length = crate::pixel::pixels(barrel);
        let pos = [
            crate::pixel::pixels(pivot.x) + axis[0] * length,
            crate::pixel::pixels(pivot.y) + axis[1] * length,
        ];
        Self::launch_px(pos, offset)
    }

    /// Starts a ground-flight trajectory from pre-computed pixel muzzle coordinates.
    pub fn launch_px(pos: [f32; 2], offset: Vec2Fx) -> Self {
        Self {
            pos,
            target: [offset.x, offset.y].map(|v| crate::pixel::pixels(v).round()),
            height: 0.0,
        }
    }

    /// Mount error is sampled in whole pixels and shell spread in hundredths.
    pub fn aim(mut self, lead: Vec2Fx, scattered: Vec2Fx) -> Self {
        let spread = scattered - lead;
        let axis = |v, delta| {
            crate::pixel::pixels(v) + (crate::pixel::pixels(delta) * 100.0).round() / 100.0
        };
        self.target[0] += axis(lead.x, spread.x);
        self.target[1] += axis(lead.y, spread.y);
        self
    }

    pub fn position(self) -> Vec2Fx {
        Vec2Fx::new(
            crate::pixel::tiles(self.pos[0]),
            crate::pixel::tiles(self.pos[1]),
        )
    }

    /// Rotate the forward and lateral distances before rounding either axis
    /// of an attached muzzle to world coordinates.
    pub fn attached_offset(angle: AngleFx, offset: Vec2Fx) -> Vec2Fx {
        let [x, y] = crate::pixel::direction(i32::from(angle.to_raw().cast_signed()) / 8);
        let forward = crate::pixel::pixels(offset.x);
        let lateral = crate::pixel::pixels(offset.y);
        Vec2Fx::new(
            crate::pixel::tiles(x * forward - y * lateral),
            crate::pixel::tiles(y * forward + x * lateral),
        )
    }

    /// A ground point has a six-pixel contact radius. Test the separation
    /// before travel and the height after descent, then explode at the new
    /// position. A step that reaches the point counts as zero separation.
    fn advance(&mut self, speed: Fixed, spec: crate::specs::ProjectileFlightSpec) -> bool {
        let dx = self.target[0] - self.pos[0];
        let dy = self.target[1] - self.pos[1];
        let mut distance = (dx * dx + dy * dy).sqrt();
        let step = crate::pixel::pixels(speed) / 60.0;
        let travel = step.min(distance);
        if distance < step {
            distance = 0.0;
        }
        let [x, y] = crate::pixel::direction(crate::pixel::bearing(dx, dy));
        self.pos[0] += x * travel;
        self.pos[1] += y * travel;

        let lift = crate::pixel::scalar(spec.vertical_speed_px);
        let gravity = crate::pixel::scalar(spec.gravity_px);
        self.height += lift;
        if self.height > 0.0 {
            self.height -= gravity;
        }
        let descent = if distance > 0.0 {
            (self.height.abs() / distance * step).min(step)
        } else {
            step
        };
        self.height -= self.height.clamp(-descent, descent);
        distance < 6.0 && self.height.abs() < 3.0 + lift.abs() + gravity.abs()
    }
}

pub(crate) use crate::pixel::heading as sight_bearing;

/// Rotation samples are taken at the midpoint of each 1/8192 turn.
pub(crate) fn sampled_axis(bearing: AngleFx) -> Vec2Fx {
    sample_rotation(i32::from(bearing.to_raw().cast_signed()))
}

fn sample_rotation(signed: i32) -> Vec2Fx {
    let index = (signed / 8) * 8 + 4;
    Vec2Fx::from_angle(AngleFx::from_raw(
        u16::try_from(index.rem_euclid(65536)).unwrap_or_default(),
    ))
}

/// Round each component once at the end of the flight step. A truncation
/// bias in either axis changes the splash radius after long guided flights.
fn displacement(axis: Vec2Fx, speed: Fixed, divisor: i64) -> Vec2Fx {
    let component = |v: Fixed| {
        let product = i64::from(v.to_raw()) * i64::from(speed.to_raw());
        let den = divisor * i64::from(Fixed::SCALE);
        Fixed::from_raw_clamped_i64((product + product.signum() * (den / 2)) / den)
    };
    Vec2Fx::new(component(axis.x), component(axis.y))
}

impl ProjectileState {
    pub(crate) fn can_travel(&self, move_height: Fixed) -> bool {
        self.apex_reached || self.altitude > move_height
    }

    /// Vertical motion follows the launch speed for this step, before acceleration.
    /// Distance is sampled before horizontal travel, or zero on reaching the target.
    fn advance_height(
        &mut self,
        apex: Fixed,
        descent_radius: Fixed,
        distance: Fixed,
        target: Fixed,
        step: Fixed,
    ) {
        if !self.apex_reached {
            self.altitude += (apex - self.altitude).clamp(-step, step);
            self.apex_reached = self.altitude >= apex;
        } else if distance < descent_radius {
            self.altitude += (target - self.altitude).clamp(-step, step);
        }
    }

    pub(crate) fn advance_arc(
        &mut self,
        spec: crate::specs::ProjectileFlightSpec,
        distance: Fixed,
        target: Fixed,
    ) {
        self.advance_height(
            spec.ballistic_height,
            spec.descent_radius.unwrap_or(Fixed::ONE),
            distance,
            target,
            self.speed.saturating_div(Fixed::from_int(60)),
        );
    }

    /// Advance a ground-targeted shot without tracking the original unit.
    pub(crate) fn advance_ground(
        &mut self,
        mut flight: GroundFlight,
        spec: crate::specs::ProjectileFlightSpec,
    ) -> bool {
        let contact = flight.advance(self.speed, spec);
        self.prev_pos = self.pos;
        self.pos = flight.position();
        self.vel = (self.pos - self.prev_pos).scale(Fixed::from_int(60));
        self.altitude = crate::pixel::tiles(flight.height);
        self.ground_flight = Some(flight);
        if spec.target_speed > Fixed::ZERO {
            self.speed +=
                (spec.target_speed - self.speed).clamp(-spec.accel_per_tick, spec.accel_per_tick);
        }
        self.advance_age();
        self.remaining_ticks = self.remaining_ticks.saturating_sub(1);
        contact
    }

    /// A spent warhead shares its lifetime with the expanding blast.
    pub(crate) fn is_expanding_warhead(&self) -> bool {
        self.strategic_flight
            .is_some_and(|flight| flight.expansion_ticks > 0)
    }

    fn wobble(&mut self, heading: AngleFx, phase: u16, period: i64, amplitude: Fixed) {
        let cycle = (i64::from(phase) * period + i64::from(self.age_ticks()) * 1000) * 65536
            / (1000 * period);
        let angle = AngleFx::from_raw(u16::try_from(cycle % 65536).unwrap_or_default() & !7 | 4);
        let sideways = sample_rotation(i32::from(heading.to_raw().cast_signed()) + 16384);
        self.pos += displacement(sideways, angle.sin() * amplitude, 1);
    }

    /// Advance a round with independent horizontal and vertical travel. Collision
    /// checks use the separation before travel, except when a step reaches the aim point.
    pub(crate) fn advance_round(
        &mut self,
        flight: Option<crate::specs::ProjectileFlightSpec>,
        target_alt: Fixed,
        contact_radius: Fixed,
        oscillation: Option<(i64, Fixed)>,
    ) -> bool {
        use crate::fast_math::vec_distance;
        self.prev_pos = self.pos;
        let mut distance = vec_distance(self.pos, self.target_pos);
        let delta = self.target_pos - self.pos;
        let heading = sight_bearing(delta);
        let axis = sampled_axis(heading);
        let step = self.speed.saturating_div(Fixed::from_int(60));
        let mut height_gap = target_alt - self.altitude;
        let spec = flight.unwrap_or_default();
        let arc = spec.ballistic_height != Fixed::ZERO;
        if !arc || self.can_travel(spec.delaymove_height) {
            self.vel = axis.scale(self.speed);
            if distance < step {
                self.pos = self.target_pos;
                distance = Fixed::ZERO;
            } else {
                self.pos += displacement(axis, self.speed, 60);
            }
        } else {
            self.vel = Vec2Fx::ZERO;
        }
        if arc {
            self.advance_arc(spec, distance, target_alt);
        } else {
            self.altitude += spec.vertical_speed_px / Fixed::from_int(20);
            if self.altitude > Fixed::ZERO {
                self.altitude -= spec.gravity_px / Fixed::from_int(20);
            }
            height_gap = target_alt - self.altitude;
            let limit = if distance > step {
                height_gap
                    .saturating_abs()
                    .mul_div(step, distance)
                    .min(step)
            } else {
                step
            };
            self.altitude += height_gap.clamp(-limit, limit);
            height_gap = target_alt - self.altitude;
        }
        if let (Some((period, amplitude)), Some(phase)) = (oscillation, self.drift_phase) {
            self.wobble(heading, phase, period, amplitude);
        }
        if let Some(f) = flight
            && f.target_speed > Fixed::ZERO
        {
            self.speed += (f.target_speed - self.speed).clamp(-f.accel_per_tick, f.accel_per_tick);
        }
        self.advance_age();
        self.remaining_ticks = self.remaining_ticks.saturating_sub(1);
        let vertical = (Fixed::from_int(3)
            + spec.vertical_speed_px.saturating_abs()
            + spec.gravity_px.saturating_abs())
            / Fixed::from_int(20);
        distance < contact_radius && height_gap.saturating_abs() < vertical
    }

    /// Split pods steer even during vertical ascent.
    pub(crate) fn advance_scout_pod(&mut self) -> bool {
        use crate::fast_math::{vec_angle, vec_distance};
        let mut distance = vec_distance(self.pos, self.target_pos);
        let desired = vec_angle(self.target_pos - self.pos);
        let heading = if self.vel == Vec2Fx::ZERO || distance < Fixed::from_ratio(3, 4) {
            desired
        } else {
            vec_angle(self.vel).step_toward(desired, self.homing_turn_rate)
        };
        let axis = Vec2Fx::from_angle(heading);
        let step = self.speed.saturating_div(Fixed::from_int(60));
        let apex = Fixed::from_ratio(5, 2);
        let height = self.altitude;
        self.prev_pos = self.pos;
        if self.can_travel(Fixed::ONE) {
            self.pos += axis.scale(step.min(distance));
            if distance < step {
                distance = Fixed::ZERO;
            }
        }
        if let Some(phase) = self.drift_phase {
            self.wobble(heading, phase, 60, Fixed::from_ratio(1, 20));
        }
        self.advance_height(apex, Fixed::ONE, distance, Fixed::ZERO, step);
        self.speed = (self.speed + Fixed::from_ratio(3, 20)).min(Fixed::from_int(18));
        self.vel = axis.scale(self.speed);
        self.advance_age();
        self.remaining_ticks = self.remaining_ticks.saturating_sub(1);
        distance < Fixed::from_ratio(3, 10) && height < Fixed::from_ratio(3, 20)
    }

    /// Exact binary32 strategic position in pixels `(x, y, z)` for claim/intercept checks (`G18`).
    /// Syncs transparently if a caller directly overwrote the fixed-point `pos`/`altitude`.
    #[must_use]
    pub(crate) fn strategic_position_px(&self) -> (f32, f32, f32) {
        if let Some(sf) = self.strategic_flight
            && sf.f32_initialized
        {
            let sx = f32::from_bits(sf.x_bits);
            let sy = f32::from_bits(sf.y_bits);
            let sz = f32::from_bits(sf.z_bits);
            (
                if crate::pixel::tiles(sx) == self.pos.x {
                    sx
                } else {
                    crate::pixel::pixels(self.pos.x)
                },
                if crate::pixel::tiles(sy) == self.pos.y {
                    sy
                } else {
                    crate::pixel::pixels(self.pos.y)
                },
                if crate::pixel::tiles(sz) == self.altitude {
                    sz
                } else {
                    crate::pixel::pixels(self.altitude)
                },
            )
        } else {
            (
                crate::pixel::pixels(self.pos.x),
                crate::pixel::pixels(self.pos.y),
                crate::pixel::pixels(self.altitude),
            )
        }
    }

    /// Advances a warhead or interceptor through vertical launch, cruise and terminal tracking
    /// using exact binary32 pixel coordinates (`G18`).
    /// Contact uses the separations sampled at the start of the step (pre-descent vertical gap).
    /// Horizontal travel that reaches the target counts as zero separation for that step.
    #[cfg(test)]
    pub(crate) fn advance_strategic_flight(
        &mut self,
        target: Vec2Fx,
        target_altitude: Fixed,
    ) -> bool {
        self.advance_strategic_flight_px(
            target,
            [
                crate::pixel::pixels(target.x),
                crate::pixel::pixels(target.y),
                crate::pixel::pixels(target_altitude),
            ],
        )
        .0
    }

    /// Returns `(contact, descending_fog_reveal)` where `descending_fog_reveal` evaluates
    /// the pre-travel horizontal gate (`pre_dist_sq < 400.0`) paired with post-descent altitude
    /// (`|z - gz| > 0.5 && z < 30.0`, `CB-050`).
    pub(crate) fn advance_strategic_flight_px(
        &mut self,
        target: Vec2Fx,
        goal_px: [f32; 3],
    ) -> (bool, bool) {
        let [gx, gy, gz] = goal_px;
        let mut flight = self.strategic_flight.unwrap_or(StrategicFlight {
            max_speed: self.speed,
            ..StrategicFlight::default()
        });
        let (mut x, mut y, mut z, mut speed_px) = if flight.f32_initialized {
            let (sx, sy, sz) = self.strategic_position_px();
            let sp = f32::from_bits(flight.speed_bits);
            let sp_synced = if crate::pixel::fixed(sp * 3.0_f32) == self.speed {
                sp
            } else {
                crate::pixel::pixels(self.speed) / 60.0_f32
            };
            (sx, sy, sz, sp_synced)
        } else {
            flight.f32_initialized = true;
            (
                crate::pixel::pixels(self.pos.x),
                crate::pixel::pixels(self.pos.y),
                crate::pixel::pixels(self.altitude),
                crate::pixel::pixels(self.speed) / 60.0_f32,
            )
        };
        let max_speed_px = crate::pixel::pixels(flight.max_speed) / 60.0_f32;
        let accel_px = crate::pixel::pixels(flight.acceleration) / 60.0_f32;
        let move_h_px = crate::pixel::pixels(flight.move_height);
        let apex_px = crate::pixel::pixels(flight.apex);

        let dx = gx - x;
        let dy = gy - y;
        let pre_dist_sq = dx * dx + dy * dy;
        let mut dist_sq = pre_dist_sq;
        let pre_err = gz - z;

        self.prev_pos = self.pos;
        self.target_pos = target;

        if self.apex_reached || z > move_h_px || apex_px == 0.0_f32 {
            let bearing = crate::pixel::bearing_degrees(dx, dy);
            let [ux, uy] = crate::pixel::direction_deg(bearing);
            let mut step = speed_px;
            if dist_sq < step * step {
                step = dist_sq.sqrt();
                dist_sq = 0.0_f32;
            }
            x += ux * step;
            y += uy * step;
            self.vel = Vec2Fx::new(
                crate::pixel::fixed(ux * speed_px * 3.0_f32),
                crate::pixel::fixed(uy * speed_px * 3.0_f32),
            );
        } else {
            self.vel = Vec2Fx::ZERO;
        }

        if apex_px > 0.0_f32 {
            let v_step = speed_px;
            if !self.apex_reached {
                z = BinaryFlightState::approach(z, apex_px, v_step);
                if z >= apex_px {
                    self.apex_reached = true;
                }
            } else if dist_sq < 400.0_f32 {
                z = BinaryFlightState::approach(z, gz, v_step);
            }
        }

        if max_speed_px > 0.0_f32 && accel_px != 0.0_f32 {
            speed_px = BinaryFlightState::approach(speed_px, max_speed_px, accel_px);
        }

        flight.x_bits = x.to_bits();
        flight.y_bits = y.to_bits();
        flight.z_bits = z.to_bits();
        flight.speed_bits = speed_px.to_bits();
        self.strategic_flight = Some(flight);
        self.pos = Vec2Fx::new(crate::pixel::tiles(x), crate::pixel::tiles(y));
        self.altitude = crate::pixel::tiles(z);
        self.speed = crate::pixel::fixed(speed_px * 3.0_f32);
        self.advance_age();
        self.remaining_ticks = self.remaining_ticks.saturating_sub(1);
        let contact = dist_sq < 36.0_f32 && pre_err.abs() < 3.0_f32;
        let reveal =
            self.apex_reached && dist_sq < 400.0_f32 && (z - gz).abs() > 0.5_f32 && z < 30.0_f32;
        (contact, reveal)
    }

    /// Returns elapsed flight age in simulation ticks (used for Laser Defense age gating).
    #[must_use]
    pub const fn age_ticks(&self) -> u32 {
        self.elapsed_ticks
    }

    /// Advances elapsed flight age by one simulation tick.
    pub const fn advance_age(&mut self) {
        self.elapsed_ticks = self.elapsed_ticks.saturating_add(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::specs::ProjectileFlightSpec;

    #[test]
    fn ground_shell_checks_height_after_travel_and_stops_at_contact() {
        let mut flight = GroundFlight::launch(
            Vec2Fx::from_ints(20, 30),
            AngleFx::from_raw(9),
            Fixed::ONE,
            Vec2Fx::new(Fixed::from_ratio(-4, 20), Fixed::from_ratio(16, 20)),
        )
        .aim(
            Vec2Fx::from_ints(33, 30),
            Vec2Fx::new(
                Fixed::from_ratio(65015, 2000),
                Fixed::from_ratio(57165, 2000),
            ),
        );
        let spec = ProjectileFlightSpec {
            vertical_speed_px: Fixed::from_ratio(12, 10),
            gravity_px: Fixed::from_ratio(18, 100),
            ..ProjectileFlightSpec::default()
        };
        let speed = Fixed::from_ratio(21, 2);
        for _ in 1..64 {
            assert!(!flight.advance(speed, spec));
        }
        assert!(flight.advance(speed, spec));
        assert!((flight.height - 3.4117).abs() < 0.0001);
        assert!((flight.pos[0] - 643.6657).abs() < 0.0001);
        assert!((flight.pos[1] - 587.794).abs() < 0.0001);
    }

    #[test]
    fn advance_age_saturates_and_zero_target_speed_preserves_launch_speed() {
        let mut p = ProjectileState::basic(
            ProjectileId::new(1, 0),
            1,
            WeaponId(0),
            UnitId::new(1, 0),
            TeamId(0),
            Vec2Fx::ZERO,
            Vec2Fx::from_ints(50, 0),
            10,
        );
        p.elapsed_ticks = u32::MAX;
        p.advance_age();
        assert_eq!(p.age_ticks(), u32::MAX);

        p.speed = Fixed::from_int(12);
        let hit = p.advance_round(None, Fixed::ZERO, Fixed::from_int(5), None);
        assert!(!hit);
        assert_eq!(
            p.speed,
            Fixed::from_int(12),
            "P2CM-036: target_speed == 0 must not decelerate projectile speed toward zero"
        );
    }

    #[test]
    fn strategic_flight_fog_reveal_checks_post_clamp_distance() {
        let mut p = ProjectileState::basic(
            ProjectileId::new(2, 0),
            2,
            WeaponId(0),
            UnitId::new(1, 0),
            TeamId(0),
            Vec2Fx::from_ints(10, 10),
            Vec2Fx::new(Fixed::from_ratio(221, 20), Fixed::from_int(10)),
            100,
        );
        p.kind = rw_types::ProjectileKind::Nuke;
        p.altitude = Fixed::from_ratio(29, 20);
        p.apex_reached = true;
        p.speed = Fixed::from_int(66);
        p.remaining_ticks = 200;
        p.strategic_flight = Some(StrategicFlight {
            acceleration: Fixed::ZERO,
            max_speed: Fixed::from_int(66),
            move_height: Fixed::from_int(5),
            apex: Fixed::from_int(6),
            expansion_ticks: 0,
            fog_reveal_triggered: false,
            f32_initialized: true,
            x_bits: 200.0_f32.to_bits(),
            y_bits: 200.0_f32.to_bits(),
            z_bits: 29.0_f32.to_bits(),
            speed_bits: 22.0_f32.to_bits(),
        });
        // Target is 21 px away horizontally (pre_dist_sq = 441 >= 400); speed_px = 25 clamps
        // post-step dist_sq to 0.0 < 400 while descending from z=25 toward 0 (remaining > 0.5 px).
        let (hit, reveal) = p.advance_strategic_flight_px(
            Vec2Fx::new(Fixed::from_ratio(221, 20), Fixed::from_int(10)),
            [221.0, 200.0, 0.0],
        );
        assert!(!hit);
        assert!(
            reveal,
            "P2CM-057: post-clamp dist_sq == 0 < 400 during descent must trigger fog reveal"
        );
    }
}
