//! Binary32 hull yaw, steering permission, reverse gear, absolute glider
//! integration, vector damping, and leader-relative default formations
//! (`M05`, `M06`, `M07`, `M08`, `M10`, `M15`, `M16`, `M22`, `M23`).

use rw_types::{Fixed, MoveDomain, TerrainKind, UnitId, Vec2Fx};

use crate::pixel;
use crate::specs::DiveModel;
use crate::unit::{MotionRemainder, UnitState};
use crate::work::MotionForm;
use crate::world::SimWorld;

/// Approach throttle adjustment mode matching the movement engine's group/follow rules (`M06`).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum KinematicApproach {
    Single,
    Group,
    Follow,
}

/// Result of one binary32 kinematic update.
#[derive(Copy, Clone, Debug)]
pub(crate) struct KinematicStep {
    /// Updated world-space position delta in tiles.
    pub step_delta: Vec2Fx,
    /// Updated velocity projection in tiles per second (`px/update * 3`).
    pub next_vel: Vec2Fx,
    /// Updated signed heading in degrees (also written into `motion.signed_heading_bits`).
    pub next_heading_deg: f32,
    /// Whether reverse gear changed state on this update (`M07` -> turret cooldown raise).
    pub reverse_edge: bool,
    /// Whether pre-reverse throttle demand was strictly positive (`SC-008`: increments `leg_ticks`).
    pub active_throttle_positive: bool,
}

#[inline]
pub(crate) fn approach_f32(x: f32, target: f32, step: f32) -> f32 {
    if x > target + step {
        x - step
    } else if x < target - step {
        x + step
    } else {
        target
    }
}

/// Fast bit-exact `x % 360.0_f32` avoiding out-of-line `fmodf` calls for angles already in `(-360, 360)`.
#[inline(always)]
#[expect(
    clippy::inline_always,
    reason = "hot-path angle reduction eliminates two fmodf calls per unit per tick"
)]
fn rem_360(x: f32) -> f32 {
    if x.abs() < 360.0_f32 {
        x
    } else {
        x % 360.0_f32
    }
}

/// Signed shortest angle delta in degrees, clamped to `[-limit, +limit]`.
#[inline]
pub(crate) fn angle_delta_deg(from: f32, to: f32, limit: f32) -> f32 {
    let mut d = rem_360(to) - rem_360(from);
    if d > 180.0_f32 {
        d -= 360.0_f32;
    }
    if d < -180.0_f32 {
        d += 360.0_f32;
    }
    d.clamp(-limit, limit)
}

/// Applies a signed angular step in degrees, preserving sign history across `±180°` (`M04`/`M05`).
#[inline]
pub(crate) fn apply_heading_step(cg: f32, step: f32) -> f32 {
    let mut a = cg + step;
    if a > 180.0_f32 {
        a -= 360.0_f32;
    }
    if a < -180.0_f32 {
        a += 360.0_f32;
    }
    a
}

/// Resolves whether reverse gear is currently eligible for a mover (`M07`).
#[inline]
#[must_use]
pub(crate) fn can_reverse_m07(
    form: MotionForm,
    is_solo_or_single_leader: bool,
    active_wp_count: usize,
    d_sq_px: f32,
) -> bool {
    if form.reverse_pct > 0.95_f32 {
        return true;
    }
    if !is_solo_or_single_leader || active_wp_count == 0 {
        return false;
    }
    let bc64 = f64::from(form.reverse_pct);
    if bc64 > 0.87_f64 {
        active_wp_count <= 9 && d_sq_px < 250_000.0_f32
    } else if bc64 > 0.7_f64 {
        active_wp_count <= 4 && d_sq_px < 40_000.0_f32
    } else if bc64 > 0.4_f64 {
        active_wp_count <= 2 && d_sq_px < 10_000.0_f32
    } else {
        false
    }
}

/// Advances stateful yaw (`M05`) and updates reverse engagement (`M07`), returning
/// `(next_cg, pre_turn_error, reverse_edge)`.
#[inline]
pub(crate) fn step_yaw_m05(
    mut cg: f32,
    motion: &mut MotionRemainder,
    form: MotionForm,
    target_deg: f32,
    update_reverse: bool,
    reverse_eligible: bool,
    held: bool,
) -> (f32, f32, bool) {
    motion.move_dir_bits = target_deg.to_bits();
    if (cg - target_deg).abs() < 0.01_f32 {
        let edge = update_reverse && motion.reversing;
        if update_reverse {
            motion.reversing = false;
        }
        return (cg, 0.0_f32, edge);
    }
    let mut e = angle_delta_deg(cg, target_deg, 360.0_f32);
    let mut reverse_edge = false;
    if update_reverse {
        if reverse_eligible && e.abs() > 100.0_f32 {
            if !motion.reversing {
                motion.reversing = true;
                reverse_edge = true;
            }
            e = angle_delta_deg(cg, target_deg + 180.0_f32, 360.0_f32);
        } else if motion.reversing {
            motion.reversing = false;
            reverse_edge = true;
        }
    }
    if e.abs() < 0.01_f32 {
        return (cg, 0.0_f32, reverse_edge);
    }
    let pre_turn_e = e;
    if !held {
        if form.turn_accel_deg <= 0.0_f32 {
            let mut step = e.signum() * form.turn_rate_deg;
            if step.abs() > e.abs() {
                step = e;
            }
            cg = apply_heading_step(cg, step);
        } else {
            let mut ce = finite_or_zero(motion.yaw_vel_bits);
            let goal_speed = if e.abs() < ce.abs() / form.turn_accel_deg {
                form.turn_accel_deg
            } else {
                form.turn_rate_deg
            };
            ce = approach_f32(ce, e.signum() * goal_speed, form.turn_accel_deg);
            let mut step = ce;
            if step.abs() > e.abs() {
                ce = 0.0_f32;
                step = e;
            }
            motion.yaw_vel_bits = ce.to_bits();
            cg = apply_heading_step(cg, step);
        }
    }
    (cg, pre_turn_e, reverse_edge)
}

/// Evaluates the steering yaw gate and throttle target (`M06` / `M07`).
#[inline]
#[must_use]
#[expect(
    clippy::too_many_arguments,
    reason = "exact ordered steering gate cascade requires all movement state inputs"
)]
pub(crate) fn compute_throttle_m06(
    form: MotionForm,
    cf: f32,
    pre_turn_e: f32,
    d_sq_px: f32,
    is_last: bool,
    approach: KinematicApproach,
    reversing: bool,
    held: bool,
) -> (f32, bool) {
    if held {
        return (0.0_f32, false);
    }
    let mut limit: f32 = if d_sq_px > 3_600.0_f32 {
        89.0_f32
    } else if d_sq_px > 361.0_f32 {
        46.0_f32
    } else {
        20.0_f32
    };
    if f64::from(form.turn_rate_deg) < 1.4_f64 {
        limit = if d_sq_px > 6_400.0_f32 {
            limit * 0.5_f32
        } else {
            17.0_f32
        };
    }
    if form.speed_px > 5.0_f32 && f64::from(cf) > -0.01_f64 && f64::from(cf) < 0.01_f64 {
        limit = 1.0_f32;
    }
    if f64::from(form.turn_rate_deg) < 1.1_f64 {
        limit *= 0.7_f32;
    }
    if f64::from(cf) > 0.4_f64 && d_sq_px > 16_900.0_f32 {
        limit = 180.0_f32;
    }
    if form.independent_bearing {
        limit = 181.0_f32;
    }

    let mut target = if (!is_last || d_sq_px >= 16.0_f32) && pre_turn_e.abs() <= limit {
        1.0_f32
    } else {
        0.0_f32
    };

    if target > 0.0_f32 {
        match approach {
            KinematicApproach::Group => {
                if d_sq_px < 2_500.0_f32 {
                    target -= 0.15_f32;
                }
                if d_sq_px < 900.0_f32 {
                    target -= 0.15_f32;
                }
                if d_sq_px < 225.0_f32 {
                    target -= 0.3_f32;
                }
            }
            KinematicApproach::Follow => {
                if d_sq_px > 400.0_f32 {
                    target += 0.2_f32;
                }
                if d_sq_px < 49.0_f32 {
                    target -= 0.15_f32;
                }
                if d_sq_px < 9.0_f32 {
                    target -= 0.15_f32;
                }
            }
            KinematicApproach::Single => {}
        }
    }

    if d_sq_px < 9.0_f32 {
        target = 0.0_f32;
    }

    if is_last && target > 0.0_f32 {
        if d_sq_px < 324.0_f32 && form.decel < 0.13_f32 && form.speed_px > 1.0_f32 {
            target *= 0.5_f32;
        }
        if d_sq_px < 169.0_f32 && form.decel < 0.15_f32 && form.speed_px > 0.9_f32 {
            target *= 0.5_f32;
        }
        if form.speed_px > 5.0_f32 {
            if d_sq_px < 324.0_f32 && target > 0.5_f32 {
                target = 0.5_f32;
            }
            if d_sq_px < 81.0_f32 && target > 0.25_f32 {
                target = 0.25_f32;
            }
        }
    }

    let throttle_positive = target > 0.0_f32;
    if reversing && !form.independent_bearing {
        target = -target * form.reverse_pct;
    }
    (target, throttle_positive)
}

/// Applies double-precision 5% vector damping (`M23`).
#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "intentional f64 damping narrowed back to binary32"
)]
pub(crate) fn damp_vector_m23(vx: f32, vy: f32) -> (f32, f32) {
    let nx = (f64::from(vx) - f64::from(vx) * 0.05_f64) as f32;
    let ny = (f64::from(vy) - f64::from(vy) * 0.05_f64) as f32;
    (nx, ny)
}

#[inline]
fn finite_or_zero(bits: u32) -> f32 {
    let v = f32::from_bits(bits);
    if v.is_finite() { v } else { 0.0_f32 }
}

#[inline]
fn drive_axis_px(current: Fixed, saved_bits: u32) -> f32 {
    let prev = finite_or_zero(saved_bits);
    if saved_bits != 0 && pixel::tiles(prev) == current {
        prev
    } else {
        pixel::pixels(current)
    }
}

/// Executes one full binary32 kinematic update (`M05`, `M06`, `M07`, `M08`, `M15`, `M16`, `M23`).
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::fn_params_excessive_bools,
    clippy::similar_names,
    reason = "unified binary32 motion step consolidates yaw, reverse, throttle, glider, and damping"
)]
pub(crate) fn step_kinematics(
    pos: Vec2Fx,
    cg_start: f32,
    motion: &mut MotionRemainder,
    form: MotionForm,
    steer_target_px: Option<(f32, f32)>,
    is_last: bool,
    approach: KinematicApproach,
    is_solo_or_single_leader: bool,
    active_wp_count: usize,
    held: bool,
    use_prior_step: bool,
    hold_hull_for_combat: bool,
) -> KinematicStep {
    let cur_x = drive_axis_px(pos.x, motion.drive_pos[0]);
    let cur_y = drive_axis_px(pos.y, motion.drive_pos[1]);
    let cf_prior = finite_or_zero(motion.throttle);
    let vx_prior = finite_or_zero(motion.vel_px_bits[0]);
    let vy_prior = finite_or_zero(motion.vel_px_bits[1]);

    let (next_cg, target_throttle, reverse_edge, active_throttle_positive) = if let Some((tx, ty)) =
        steer_target_px
    {
        let dx = tx - cur_x;
        let dy = ty - cur_y;
        let d_sq = dx * dx + dy * dy;
        let target_deg = pixel::bearing_degrees(dx, dy);
        let rev_eligible = can_reverse_m07(form, is_solo_or_single_leader, active_wp_count, d_sq);
        // SC-025: Fixed-firing independent-bearing units engaged in combat steer along
        // `move_dir_bits` without pulling hull heading `cg` away from their combat target.
        let (new_cg, pre_e, rev_edge) = if hold_hull_for_combat && form.independent_bearing {
            motion.move_dir_bits = target_deg.to_bits();
            (cg_start, 0.0_f32, false)
        } else {
            step_yaw_m05(cg_start, motion, form, target_deg, true, rev_eligible, held)
        };
        let (tgt, throttle_pos) = compute_throttle_m06(
            form,
            cf_prior,
            pre_e,
            d_sq,
            is_last,
            approach,
            motion.reversing,
            held,
        );
        (new_cg, tgt, rev_edge, throttle_pos)
    } else {
        // No steering target (e.g. Idle / Stop): brake physically to zero without snapping (`M16`)
        // and without raising a spurious `reverse_edge` turret recenter hold (`SC-025`).
        if motion.reversing && cf_prior.abs() < 0.001_f32 {
            motion.reversing = false;
        }
        (cg_start, 0.0_f32, false, false)
    };

    motion.signed_heading_bits = Some(next_cg.to_bits());
    let move_bearing = if form.independent_bearing {
        finite_or_zero(motion.move_dir_bits)
    } else {
        next_cg
    };

    let (move_x, move_y, cached_ux, cached_uy, cached_dir_heading) = if form.gliding {
        // M15 + M23: absolute glider step `1.41 * (C or D)` and `q > z²` 5% damping.
        let cf = target_throttle;
        motion.throttle = cf.to_bits();
        let (wx, wy) = if cf == 0.0_f32 {
            (0.0_f32, 0.0_f32)
        } else {
            let [ux, uy] = pixel::direction_deg(move_bearing);
            (ux * form.speed_px * cf, uy * form.speed_px * cf)
        };
        let step_s = if cf == 0.0_f32 {
            form.decel
        } else {
            form.accel
        } * 1.41_f32;
        let mut vx = vx_prior;
        let mut vy = vy_prior;
        let q = (vx - wx) * (vx - wx) + (vy - wy) * (vy - wy);
        if q > form.speed_px * form.speed_px {
            (vx, vy) = damp_vector_m23(vx, vy);
        }
        if q < step_s * step_s {
            vx = wx;
            vy = wy;
        } else {
            let b = pixel::bearing_degrees(wx - vx, wy - vy);
            let [bx, by] = pixel::direction_deg(b);
            vx += bx * step_s;
            vy += by * step_s;
        }
        motion.vel_px_bits = [vx.to_bits(), vy.to_bits()];
        if use_prior_step {
            (vx_prior, vy_prior, 0.0_f32, 0.0_f32, 0.0_f32)
        } else {
            (vx, vy, 0.0_f32, 0.0_f32, 0.0_f32)
        }
    } else {
        // Non-gliding throttle integration: increasing cf uses C, decreasing cf uses D (`M07`/`M15`).
        let cf = if cf_prior < target_throttle {
            approach_f32(cf_prior, target_throttle, form.accel)
        } else {
            approach_f32(cf_prior, target_throttle, form.decel)
        };
        motion.throttle = cf.to_bits();
        let travel_heading = if use_prior_step && !form.independent_bearing {
            cg_start
        } else {
            move_bearing
        };
        let [ux, uy] = pixel::direction_deg(travel_heading);
        if vx_prior != 0.0_f32 || vy_prior != 0.0_f32 {
            let mut vx = vx_prior;
            let mut vy = vy_prior;
            if vx * vx + vy * vy > form.speed_px * form.speed_px {
                (vx, vy) = damp_vector_m23(vx, vy);
            }
            let decay = 0.5_f32 * form.speed_px;
            vx = approach_f32(vx, 0.0_f32, decay);
            vy = approach_f32(vy, 0.0_f32, decay);
            motion.vel_px_bits = [vx.to_bits(), vy.to_bits()];
        } else {
            motion.vel_px_bits = [0, 0];
        }
        let travel_cf = if use_prior_step { cf_prior } else { cf };
        (
            ux * form.speed_px * travel_cf + vx_prior,
            uy * form.speed_px * travel_cf + vy_prior,
            ux,
            uy,
            travel_heading,
        )
    };

    let next_x = cur_x + move_x;
    let next_y = cur_y + move_y;
    motion.drive_pos = [next_x.to_bits(), next_y.to_bits()];
    let step_delta = Vec2Fx::new(
        if move_x == 0.0_f32 {
            Fixed::ZERO
        } else {
            pixel::tiles(next_x) - pos.x
        },
        if move_y == 0.0_f32 {
            Fixed::ZERO
        } else {
            pixel::tiles(next_y) - pos.y
        },
    );
    let (vel_x, vel_y) = if form.gliding {
        (
            f32::from_bits(motion.vel_px_bits[0]),
            f32::from_bits(motion.vel_px_bits[1]),
        )
    } else {
        let cf_now = f32::from_bits(motion.throttle);
        let [ux, uy] = if cached_dir_heading.to_bits() == move_bearing.to_bits() {
            [cached_ux, cached_uy]
        } else {
            pixel::direction_deg(move_bearing)
        };
        (ux * form.speed_px * cf_now, uy * form.speed_px * cf_now)
    };
    let next_vel = Vec2Fx::new(pixel::fixed(vel_x * 3.0_f32), pixel::fixed(vel_y * 3.0_f32));
    KinematicStep {
        step_delta,
        next_vel,
        next_heading_deg: next_cg,
        reverse_edge,
        active_throttle_positive,
    }
}

impl SimWorld {
    /// Raw terrain query for climbing speed. Building occupancy only affects path legality.
    #[must_use]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "map indexing truncates pixel coordinates toward zero"
    )]
    pub fn is_cliff_at(&self, pos: Vec2Fx) -> bool {
        let tile_px = pixel::pixels(self.map.tile_size);
        let tile = rw_types::TilePos::new(
            (pixel::pixels(pos.x) / tile_px) as i32,
            (pixel::pixels(pos.y) / tile_px) as i32,
        );
        self.map.tile_index(tile).is_none()
            || (!self
                .pathing
                .is_terrain_passable_ext(tile, MoveDomain::Hover, false)
                && self
                    .pathing
                    .is_terrain_passable_ext(tile, MoveDomain::Amphibious, true))
    }

    /// Resolves the active binary32 [`MotionForm`] for `u`, applying dynamic form switches
    /// (`M10`, `M08`) cleanly from runtime state without unit-slug branching.
    #[must_use]
    #[expect(
        clippy::too_many_lines,
        reason = "resolves fallback and dynamic active-form overrides in one place"
    )]
    pub(crate) fn active_motion_form(
        &self,
        u: &UnitState,
        cur_terrain: TerrainKind,
        nautilus_sub_form: bool,
    ) -> MotionForm {
        let hot_opt = self.unit_hot_cache.get(u.unit_type.0);
        if let Some(hot) = hot_opt
            && !hot.has_dynamic_motion_form
            && (hot.default_move_speed > Fixed::ZERO || u.base_move_speed == hot.default_move_speed)
            && u.turn_rate_per_tick == hot.default_turn_rate_per_tick
            && u.move_domain == hot.proto_move_domain
            && u.afterburner_ticks == 0
            && u.move_speed == u.base_move_speed
        {
            return hot.base_motion_form;
        }
        let profile = self.profile_for(u.unit_type);
        let mut form = if let Some(hot) = hot_opt
            && (hot.default_move_speed > Fixed::ZERO || u.base_move_speed == hot.default_move_speed)
            && u.turn_rate_per_tick == hot.default_turn_rate_per_tick
        {
            hot.base_motion_form
        } else {
            let rules = self.work_rules_ref(u.unit_type);
            let mut f = rules.motion.unwrap_or_else(|| {
                let eff_spd = if profile.effective_move_speed > Fixed::ZERO {
                    profile.effective_move_speed
                } else {
                    u.base_move_speed
                };
                let eff_spd_f = pixel::scalar(eff_spd);
                let speed_px = eff_spd_f / 3.0_f32;
                let traits = self.unit_proto(u.unit_type).map(|p| &p.traits);
                let turn_rate_deg = traits
                    .and_then(|t| t.turn_rate_deg_per_tick)
                    .unwrap_or_else(|| {
                        f32::from(u.turn_rate_per_tick) * (360.0_f32 / 65_536.0_f32)
                    });
                let gliding = traits
                    .and_then(|t| t.move_sliding_mode)
                    .unwrap_or(!profile.turn_before_move);
                let accel = traits
                    .and_then(|t| t.move_acceleration)
                    .or_else(|| {
                        (profile.accel_per_sec > Fixed::ZERO && eff_spd_f > 0.0_f32).then(|| {
                            if gliding {
                                pixel::scalar(profile.accel_per_sec) / (180.0_f32 * 1.41_f32)
                            } else {
                                pixel::scalar(profile.accel_per_sec) / (eff_spd_f * 60.0_f32)
                            }
                        })
                    })
                    .unwrap_or(0.07_f32);
                let decel = traits
                    .and_then(|t| t.move_deceleration)
                    .or_else(|| {
                        (profile.decel_per_sec > Fixed::ZERO && eff_spd_f > 0.0_f32).then(|| {
                            if gliding {
                                pixel::scalar(profile.decel_per_sec) / (180.0_f32 * 1.41_f32)
                            } else {
                                pixel::scalar(profile.decel_per_sec) / (eff_spd_f * 60.0_f32)
                            }
                        })
                    })
                    .unwrap_or(0.12_f32);
                MotionForm {
                    speed_px,
                    turn_rate_deg,
                    turn_accel_deg: match profile.steering_model {
                        rw_types::SteeringModel::SlidingAircraft => 0.04_f32,
                        rw_types::SteeringModel::Tracked => 0.25_f32,
                        _ => -1.0_f32,
                    },
                    accel,
                    decel,
                    reverse_pct: rules.reverse_speed_pct(),
                    gliding,
                    independent_bearing: gliding,
                }
            });
            if self
                .unit_proto(u.unit_type)
                .and_then(|p| p.traits.steering_model)
                == Some(rw_types::SteeringModel::Standard)
            {
                f.turn_accel_deg = -1.0_f32;
            }
            f
        };

        let on_water = matches!(
            cur_terrain,
            TerrainKind::ShallowWater | TerrainKind::DeepWater
        );
        let rules = self.work_rules_ref(u.unit_type);
        let traits = self.unit_proto(u.unit_type).map(|p| &p.traits);
        let unquantize_turn_deg = |tr: u16| -> f32 {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "bounded turn-rate degrees/tick fits losslessly in f32"
            )]
            let deg = ((f64::from(tr) * 360.0 / 65_536.0) * 100.0).round() as f32 / 100.0_f32;
            deg
        };

        // M10 / SC-006 / DA-014 / SC-047: Resolve dynamic water & submerged motion forms from
        // declarative `WorkRules::{submerged_form, water_form}` and baked profile traits instead of
        // hardcoded per-archetype overrides.
        if profile.dive_model == DiveModel::Nautilus {
            if nautilus_sub_form {
                if let Some(sub_form) = rules.submerged_form {
                    form = sub_form;
                } else {
                    form.speed_px = profile
                        .submerged_move_speed
                        .map_or(0.45_f32, |s| pixel::scalar(s) / 3.0_f32);
                    form.turn_rate_deg = profile
                        .submerged_turn_rate_per_tick
                        .map_or(0.8_f32, unquantize_turn_deg);
                    form.turn_accel_deg = 0.05_f32;
                    form.accel = 0.015_f32;
                    form.decel = 0.05_f32;
                }
            } else if on_water {
                if let Some(water_form) = rules.water_form {
                    form = water_form;
                } else {
                    form.speed_px = profile
                        .water_move_speed
                        .map_or(0.6_f32, |s| pixel::scalar(s) / 3.0_f32);
                    form.turn_rate_deg = profile
                        .water_turn_rate_per_tick
                        .map_or(0.8_f32, unquantize_turn_deg);
                    form.turn_accel_deg = 0.05_f32;
                    form.accel = 0.015_f32;
                    form.decel = 0.05_f32;
                }
            } else if rules.motion.is_none() {
                // Synthetic registries without bundled `work.toml`: preserve Nautilus land acceleration
                // ramp while still honoring baked speed and turn rate.
                form.turn_rate_deg = traits
                    .and_then(|t| t.turn_rate_deg_per_tick)
                    .unwrap_or_else(|| unquantize_turn_deg(u.turn_rate_per_tick));
                form.turn_accel_deg = 0.2_f32;
                form.accel = 0.05_f32;
                form.decel = 0.05_f32;
            }
            // On land with bundled `work.toml`: `form` already carries `nautilus.motion` (DA-014)
            // and honors mod patches via `DA-004`.
        } else if profile.dive_model == DiveModel::AmphibiousJet {
            // Speed and turn rate switch strictly on `u.is_submerged` (`z < -1 px`),
            // NOT on `submerge_target`, and honor baked `submerged_*` traits / `submerged_form`.
            if u.is_submerged {
                if let Some(sub_form) = rules.submerged_form {
                    form = sub_form;
                } else {
                    form.speed_px = profile
                        .submerged_move_speed
                        .map_or(0.4_f32, |s| pixel::scalar(s) / 3.0_f32);
                    form.turn_rate_deg = profile
                        .submerged_turn_rate_per_tick
                        .map_or(1.5_f32, unquantize_turn_deg);
                }
            } else if rules.motion.is_none()
                && traits.and_then(|t| t.turn_rate_deg_per_tick).is_none()
            {
                form.turn_rate_deg = 3.8_f32;
            }
        } else if profile.dive_model == DiveModel::Submarine {
            if u.is_submerged {
                if let Some(sub_form) = rules.submerged_form {
                    form = sub_form;
                } else {
                    if let Some(sub_spd) = profile.submerged_move_speed {
                        form.speed_px = pixel::scalar(sub_spd) / 3.0_f32;
                    }
                    if let Some(sub_turn) = profile.submerged_turn_rate_per_tick {
                        form.turn_rate_deg = unquantize_turn_deg(sub_turn);
                    }
                }
            }
        } else if u.move_domain == MoveDomain::Air
            && hot_opt.map_or_else(
                || {
                    self.unit_proto(u.unit_type)
                        .is_some_and(|p| p.move_domain != MoveDomain::Air)
                },
                |hot| hot.proto_move_domain != MoveDomain::Air,
            )
        {
            // M10/DF006: Ground-to-air transformed airborne form resolved declaratively.
            let (_, _, _, air_form) = self.resolve_transform_form(u.unit_type, true);
            form = air_form;
        } else if on_water {
            if let Some(water_form) = rules.water_form {
                form = water_form;
            } else if let Some(water_spd) = profile.water_move_speed {
                form.speed_px = pixel::scalar(water_spd) / 3.0_f32;
                if let Some(water_turn) = profile.water_turn_rate_per_tick {
                    form.turn_rate_deg = f32::from(water_turn) * (360.0_f32 / 65_536.0_f32);
                } else if form.gliding {
                    form.accel = 1.0_f32;
                    form.decel = 1.0_f32;
                }
            }
        }

        // MP008/A0053: Over-cliff land/hover walkers slow to 0.7x speed only on cliff cells that
        // block Hover while remaining passable to Over-Cliff-Water (`(Amphibious, over_cliff=true)`),
        // never slowing down on soft terrain where Hover can pass.
        if profile.over_cliff && u.move_domain != MoveDomain::Air && self.is_cliff_at(u.pos) {
            form.speed_px *= 0.7;
        }

        // M08: Gunship / height-gated lift aircraft cannot translate below move_height (15 px).
        if u.move_domain == MoveDomain::Air
            && let Some(lift) = self.effective_lift(u.unit_type)
            && lift.move_height > 0.0_f32
        {
            if pixel::pixels(u.altitude) < lift.move_height {
                form.speed_px = 0.0_f32;
            } else if form.speed_px == 0.0_f32 {
                form.speed_px = pixel::scalar(u.base_move_speed) / 3.0_f32;
            }
        }

        // M10: Afterburner form overrides speed, accel/decel, and preserves authored turn cap.
        if u.afterburner_ticks > 0 {
            form.speed_px = pixel::scalar(u.move_speed) / 3.0_f32;
            form.accel = 0.13_f32;
            form.decel = 0.13_f32;
            form.turn_rate_deg = f32::from(u.turn_rate_per_tick) * (360.0_f32 / 65_536.0_f32);
            form.turn_accel_deg = 0.1_f32;
        } else if profile.max_module_slots > 0 {
            // S13: Modular Spider speed reflects live weapon/speed modules immediately.
            form.speed_px = pixel::scalar(u.move_speed) / 3.0_f32;
        } else if u.move_speed != u.base_move_speed && u.base_move_speed > Fixed::ZERO {
            let ratio = pixel::scalar(u.move_speed) / pixel::scalar(u.base_move_speed);
            form.speed_px *= ratio;
        }

        form
    }

    /// Computes leader-relative default formations (`M22`) in world iteration order.
    ///
    /// Returns `(unit_id, leader_option, formation_offset_tiles)` for each unit in `valid`.
    #[expect(
        clippy::too_many_lines,
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        reason = "implements three-pass leader grouping, row/lateral slot layout, greedy assignment, and swap refinement"
    )]
    pub(crate) fn compute_leader_relative_formations(
        &self,
        valid: &[UnitId],
        destination: Vec2Fx,
        wide_spread: bool,
    ) -> Vec<(UnitId, Option<UnitId>, Vec2Fx)> {
        struct MemberInfo {
            id: UnitId,
            x: f32,
            y: f32,
            radius_px: f32,
            speed_px: f32,
            class_key: (MoveDomain, bool),
            leader_pref: bool,
        }

        let mut results: Vec<(UnitId, Option<UnitId>, Vec2Fx)> = Vec::with_capacity(valid.len());
        if valid.len() <= 1 {
            for &uid in valid {
                results.push((uid, None, Vec2Fx::ZERO));
            }
            return results;
        }
        let mut eligible: Vec<UnitId> = Vec::new();
        let valid_set: std::collections::BTreeSet<UnitId> = valid.iter().copied().collect();

        // Preserve world iteration order for deterministic leader assignment.
        for u in self.units.dense_slice() {
            if !valid_set.contains(&u.id) {
                continue;
            }
            if self.work_rules_ref(u.unit_type).joins_formations() {
                eligible.push(u.id);
            } else {
                results.push((u.id, None, Vec2Fx::ZERO));
            }
        }
        if eligible.is_empty() {
            return results;
        }

        let dest_x = pixel::pixels(destination.x);
        let dest_y = pixel::pixels(destination.y);
        let mut sum_x = 0.0_f32;
        let mut sum_y = 0.0_f32;
        let mut any_prev_leader = false;
        for &uid in &eligible {
            if let Some(u) = self.units.get(uid) {
                sum_x += pixel::pixels(u.pos.x);
                sum_y += pixel::pixels(u.pos.y);
                if u.order.leader() == Some(uid) {
                    any_prev_leader = true;
                }
            }
        }
        let n_el = eligible.len() as f32;
        let group_bearing = pixel::bearing_degrees(dest_x - sum_x / n_el, dest_y - sum_y / n_el);
        let [cos_b, sin_b] = pixel::direction_deg(group_bearing);

        // SC-030/P2CM-025: Only scan world units for previous peer counts when at least one
        // eligible member was previously a leader.
        let mut prev_peer_counts: std::collections::BTreeMap<UnitId, usize> =
            std::collections::BTreeMap::new();
        if any_prev_leader {
            for o in self.units.dense_slice() {
                if let Some(lid) = o.order.leader() {
                    *prev_peer_counts.entry(lid).or_insert(0) += 1;
                }
            }
        }

        let members: Vec<MemberInfo> = eligible
            .iter()
            .filter_map(|&id| {
                let u = self.units.get(id)?;
                let is_sub_form = self.submerged_form(u);
                let prof = self.profile_for(u.unit_type);
                let eff_domain = if (u.is_submerged && u.move_domain == MoveDomain::Air)
                    || (prof.dive_model == crate::specs::DiveModel::Nautilus && is_sub_form)
                {
                    MoveDomain::Naval
                } else {
                    u.move_domain
                };
                let over_cliff = prof.over_cliff
                    && !(prof.dive_model == crate::specs::DiveModel::Nautilus && is_sub_form);
                let cur_terrain = self
                    .map
                    .tile_at(self.map.clamp_tile(self.map.world_to_tile(u.pos)))
                    .unwrap_or(TerrainKind::IndustrialFloor);
                let form = self.active_motion_form(u, cur_terrain, is_sub_form);
                let prev_leader = u.order.leader() == Some(id);
                let prev_peers = if prev_leader {
                    prev_peer_counts.get(&id).copied().unwrap_or(0)
                } else {
                    0
                };
                // SC-030: Compare previous formation bearing `am` when available, falling back to heading.
                let prev_bearing = u
                    .formation_bearing_deg_bits
                    .map_or_else(|| u.signed_heading_deg(), finite_or_zero);
                let heading_delta = angle_delta_deg(prev_bearing, group_bearing, 360.0).abs();
                let leader_pref =
                    prev_leader && prev_peers > 1 && !(prev_peers > 7 && heading_delta > 80.0_f32);
                Some(MemberInfo {
                    id,
                    x: pixel::pixels(u.pos.x),
                    y: pixel::pixels(u.pos.y),
                    radius_px: pixel::pixels(u.radius),
                    speed_px: form.speed_px,
                    class_key: (eff_domain, over_cliff),
                    leader_pref,
                })
            })
            .collect();

        let mut assigned = vec![false; members.len()];
        loop {
            // Pick unassigned unit with minimum dist(u, dest) - (160 if leader_pref).
            let mut best_leader: Option<(usize, f32)> = None;
            for (idx, m) in members.iter().enumerate() {
                if assigned[idx] {
                    continue;
                }
                let dx = dest_x - m.x;
                let dy = dest_y - m.y;
                let mut score = (dx * dx + dy * dy).sqrt();
                if m.leader_pref {
                    score -= 160.0_f32;
                }
                if best_leader.is_none_or(|(_, best_s)| score < best_s) {
                    best_leader = Some((idx, score));
                }
            }
            let Some((leader_idx, _)) = best_leader else {
                break;
            };
            assigned[leader_idx] = true;
            let leader = &members[leader_idx];
            let mut followers: Vec<usize> = Vec::new();

            // Three stable passes: <= 60 px, <= 120 px, unrestricted (all sq < 40000 or 160000 in wide-spread mode).
            let max_group_sq = if wide_spread {
                160_000.0_f32
            } else {
                40_000.0_f32
            };
            for pass_limit_sq in [3_600.0_f32, 14_400.0_f32, max_group_sq] {
                for (idx, m) in members.iter().enumerate() {
                    if assigned[idx] || (!wide_spread && followers.len() >= 25) {
                        continue;
                    }
                    if m.class_key != leader.class_key {
                        continue;
                    }
                    if !wide_spread && (m.speed_px - leader.speed_px).abs() >= 0.4_f32 {
                        continue;
                    }
                    let dx = m.x - leader.x;
                    let dy = m.y - leader.y;
                    let sq = dx * dx + dy * dy;
                    if sq < max_group_sq && sq <= pass_limit_sq {
                        assigned[idx] = true;
                        followers.push(idx);
                    }
                }
            }

            if followers.is_empty() {
                results.push((leader.id, None, Vec2Fx::ZERO));
                continue;
            }

            results.push((leader.id, Some(leader.id), Vec2Fx::ZERO));

            let max_r = followers
                .iter()
                .map(|&fi| members[fi].radius_px)
                .fold(0.0_f32, f32::max);
            let spacing = 2.0_f32 + max_r * 2.0_f32 * 1.5_f32;
            let slot_count = if followers.len() % 2 == 1 {
                followers.len() + 1
            } else {
                followers.len()
            };

            // Generate slots: row 0 uses [-1,+1,-2,+2,-3,+3], subsequent rows prepend 0.
            let mut slots: Vec<(f32, f32)> = Vec::with_capacity(slot_count);
            let mut row = 0_i32;
            while slots.len() < slot_count {
                let laterals: &[i32] = if row == 0 {
                    &[-1, 1, -2, 2, -3, 3]
                } else {
                    &[0, -1, 1, -2, 2, -3, 3]
                };
                for &lat in laterals {
                    if slots.len() >= slot_count {
                        break;
                    }
                    let local_x = -(row as f32) * spacing;
                    let local_y = (lat as f32) * spacing;
                    let rot_x = local_x * cos_b - local_y * sin_b;
                    let rot_y = local_x * sin_b + local_y * cos_b;
                    slots.push((rot_x, rot_y));
                }
                row += 1;
            }

            // Greedy assignment: pick unassigned follower with largest nearest free squared distance.
            let mut slot_used = vec![false; slots.len()];
            let mut assigned_slot: Vec<Option<usize>> = vec![None; followers.len()];
            let mut assigned_sq: Vec<f32> = vec![0.0_f32; followers.len()];
            for _ in 0..followers.len() {
                let mut worst: Option<(usize, usize, f32)> = None;
                for (fi_pos, &mi) in followers.iter().enumerate() {
                    if assigned_slot[fi_pos].is_some() {
                        continue;
                    }
                    let m = &members[mi];
                    let mut best_slot: Option<(usize, f32)> = None;
                    for (si, &(ox, oy)) in slots.iter().enumerate() {
                        if slot_used[si] {
                            continue;
                        }
                        let sx = leader.x + ox;
                        let sy = leader.y + oy;
                        let sq = (m.x - sx) * (m.x - sx) + (m.y - sy) * (m.y - sy);
                        if best_slot.is_none_or(|(_, bsq)| sq < bsq) {
                            best_slot = Some((si, sq));
                        }
                    }
                    if let Some((si, sq)) = best_slot
                        && worst.is_none_or(|(_, _, wsq)| sq > wsq)
                    {
                        worst = Some((fi_pos, si, sq));
                    }
                }
                if let Some((fi_pos, si, sq)) = worst {
                    slot_used[si] = true;
                    assigned_slot[fi_pos] = Some(si);
                    assigned_sq[fi_pos] = sq;
                }
            }

            // Pairwise swap optimization (`aa:95-128`, exact integer floor sqrt `f.a((int)sq)`).
            let mut marked = vec![true; followers.len()];
            let dist_metric = |sq: f32| -> i32 {
                #[expect(
                    clippy::cast_sign_loss,
                    reason = "clamped non-negative squared pixel distance fits cleanly in u32"
                )]
                let n = (sq as i32).max(0) as u32;
                i32::try_from(n.isqrt()).unwrap_or(i32::MAX)
            };
            loop {
                let mut pick: Option<(usize, f32)> = None;
                for (fi_pos, &sq) in assigned_sq.iter().enumerate() {
                    if marked[fi_pos] && sq > 100.0_f32 && pick.is_none_or(|(_, bsq)| sq > bsq) {
                        pick = Some((fi_pos, sq));
                    }
                }
                let Some((a_pos, sq_a)) = pick else {
                    break;
                };
                marked[a_pos] = false;
                let Some(slot_a) = assigned_slot[a_pos] else {
                    continue;
                };
                let ma = &members[followers[a_pos]];
                let mut best_swap: Option<(usize, i32, f32, f32)> = None;
                for b_pos in 0..followers.len() {
                    if b_pos == a_pos || assigned_sq[b_pos] <= 0.0_f32 {
                        continue;
                    }
                    let Some(slot_b) = assigned_slot[b_pos] else {
                        continue;
                    };
                    let mb = &members[followers[b_pos]];
                    let (ax, ay) = (leader.x + slots[slot_b].0, leader.y + slots[slot_b].1);
                    let (bx, by) = (leader.x + slots[slot_a].0, leader.y + slots[slot_a].1);
                    let new_sq_a = (ma.x - ax) * (ma.x - ax) + (ma.y - ay) * (ma.y - ay);
                    let new_sq_b = (mb.x - bx) * (mb.x - bx) + (mb.y - by) * (mb.y - by);
                    let delta = (dist_metric(new_sq_a) + dist_metric(new_sq_b))
                        - (dist_metric(sq_a) + dist_metric(assigned_sq[b_pos]));
                    if delta < 0 && best_swap.is_none_or(|(_, bd, _, _)| delta < bd) {
                        best_swap = Some((b_pos, delta, new_sq_a, new_sq_b));
                    }
                }
                if let Some((b_pos, _, new_sq_a, new_sq_b)) = best_swap {
                    assigned_slot.swap(a_pos, b_pos);
                    assigned_sq[a_pos] = new_sq_a;
                    assigned_sq[b_pos] = new_sq_b;
                }
            }

            for (fi_pos, &mi) in followers.iter().enumerate() {
                let offset = assigned_slot[fi_pos].map_or(Vec2Fx::ZERO, |si| {
                    let (ox, oy) = slots[si];
                    Vec2Fx::new(pixel::tiles(ox), pixel::tiles(oy))
                });
                results.push((members[mi].id, Some(leader.id), offset));
            }
        }

        results
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finite_or_zero_sanitizes_non_finite_motion_remainders() {
        assert_eq!(
            finite_or_zero(f32::NAN.to_bits()).to_bits(),
            0.0_f32.to_bits()
        );
        assert_eq!(
            finite_or_zero(f32::INFINITY.to_bits()).to_bits(),
            0.0_f32.to_bits()
        );
        assert_eq!(
            finite_or_zero(f32::NEG_INFINITY.to_bits()).to_bits(),
            0.0_f32.to_bits()
        );
        assert_eq!(
            finite_or_zero(1.25_f32.to_bits()).to_bits(),
            1.25_f32.to_bits()
        );
    }

    #[test]
    fn damp_vector_m23_applies_five_percent_damping() {
        let (vx, vy) = damp_vector_m23(10.0, -20.0);
        assert!((vx - 9.5).abs() < 1e-6 && (vy - -19.0).abs() < 1e-6);
    }
}
