//! Deterministic foot placement. Authoring slots are sparse, but every runtime
//! reference (including clip channels and neighbor lists) uses compact indices.

use std::collections::BTreeMap;

use rw_types::{TerrainKind, UnitId, UnitTypeId, Vec2Fx};
use serde::{Deserialize, Serialize};

use crate::{MapData, SimWorld, TickEvents, UnitState, pixel};

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RigDefinition {
    /// Slots named leg1 through leg20, followed by arm1 through arm20.
    pub limbs: BTreeMap<String, LimbDefinition>,
    pub clips: Vec<ClipDefinition>,
    pub parent_turret: Option<usize>,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LimbDefinition {
    pub copy_from: Option<u8>,
    pub x: Option<f32>,
    pub y: Option<f32>,
    pub locked: Option<bool>,
    pub explode: Option<bool>,
    pub hidden: Option<bool>,
    pub absolute_height: Option<bool>,
    pub baseline: Option<f32>,
    pub lift: Option<f32>,
    pub speed: Option<f32>,
    pub warmup: Option<f32>,
    pub height_speed: Option<f32>,
    pub turn_rate: Option<f32>,
    pub reset_angle: Option<f32>,
    pub spin_rate: Option<f32>,
    pub prediction: Option<f32>,
    pub hold: Option<f32>,
    pub neighbor_hold: Option<f32>,
    pub hard_limit: Option<f32>,
    pub max_moving: Option<usize>,
    pub furthest_only: Option<bool>,
    pub neighbors: Option<Vec<String>>,
    pub landing_effect: Option<bool>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Trigger {
    Idle,
    Move,
    Work,
    Attack,
    Spawn,
    Construction,
    ConstructionProgress,
    Queued,
}

impl Trigger {
    const fn priority(self) -> u8 {
        match self {
            Self::Idle => 2,
            Self::Move => 3,
            Self::Work | Self::Queued => 4,
            Self::Attack => 5,
            Self::Spawn | Self::Construction | Self::ConstructionProgress => 6,
        }
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum Axis {
    X,
    Y,
    Height,
    Direction,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClipDefinition {
    pub trigger: Trigger,
    pub duration: f32,
    #[serde(default)]
    pub threshold: f32,
    pub tracks: Vec<Track>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Track {
    pub target: String,
    pub axis: Axis,
    pub from: f32,
    pub to: f32,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "independent gait and appearance properties"
)]
pub struct Limb {
    pub offset: [f32; 2],
    pub locked: bool,
    pub explode: bool,
    pub hidden: bool,
    pub absolute_height: bool,
    pub baseline: f32,
    pub lift: f32,
    pub speed: f32,
    pub warmup: f32,
    pub height_speed: f32,
    pub turn_rate: f32,
    pub reset_angle: f32,
    pub spin_rate: f32,
    pub prediction: f32,
    pub hold: f32,
    pub neighbor_hold: f32,
    pub hard_limit: f32,
    pub max_moving: usize,
    pub furthest_only: bool,
    pub neighbors: Vec<usize>,
    pub landing_effect: bool,
}

impl Limb {
    fn new(arm: bool) -> Self {
        Self {
            offset: [0.0; 2],
            locked: arm,
            explode: !arm,
            hidden: false,
            absolute_height: false,
            baseline: 0.0,
            lift: 2.0,
            speed: 1.0,
            warmup: 0.0,
            height_speed: 0.3,
            turn_rate: 3.0,
            reset_angle: 0.0,
            spin_rate: 0.0,
            prediction: 1.0,
            hold: 7.0,
            neighbor_hold: 16.0,
            hard_limit: 50.0,
            max_moving: 3,
            furthest_only: true,
            neighbors: Vec::new(),
            landing_effect: true,
        }
    }

    fn apply(&mut self, d: &LimbDefinition) -> Result<(), String> {
        self.offset = [d.x.unwrap_or(self.offset[0]), d.y.unwrap_or(self.offset[1])];
        self.locked = d.locked.unwrap_or(self.locked);
        self.explode = d.explode.unwrap_or(self.explode);
        self.hidden = d.hidden.unwrap_or(self.hidden);
        self.absolute_height = d.absolute_height.unwrap_or(self.absolute_height);
        self.baseline = d.baseline.unwrap_or(self.baseline);
        self.lift = d.lift.unwrap_or(self.lift);
        self.speed = d.speed.unwrap_or(self.speed);
        self.warmup = d.warmup.unwrap_or(self.warmup);
        self.height_speed = d.height_speed.unwrap_or(self.height_speed);
        self.turn_rate = d.turn_rate.unwrap_or(self.turn_rate);
        self.reset_angle = d.reset_angle.unwrap_or(self.reset_angle);
        self.spin_rate = d.spin_rate.unwrap_or(self.spin_rate);
        self.prediction = d.prediction.unwrap_or(self.prediction);
        self.hold = d.hold.unwrap_or(self.hold);
        self.neighbor_hold = d.neighbor_hold.unwrap_or(self.neighbor_hold);
        self.hard_limit = d.hard_limit.unwrap_or(self.hard_limit);
        self.max_moving = d.max_moving.unwrap_or(self.max_moving);
        self.furthest_only = d.furthest_only.unwrap_or(self.furthest_only);
        self.landing_effect = d.landing_effect.unwrap_or(self.landing_effect);
        if [
            self.offset[0],
            self.offset[1],
            self.baseline,
            self.reset_angle,
            self.spin_rate,
            self.prediction,
        ]
        .iter()
        .any(|v| !v.is_finite())
            || [
                self.lift,
                self.speed,
                self.warmup,
                self.height_speed,
                self.turn_rate,
                self.hold,
                self.neighbor_hold,
                self.hard_limit,
            ]
            .iter()
            .any(|v| !v.is_finite() || *v < 0.0)
        {
            return Err("invalid limb geometry or rate".into());
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize, PartialEq)]
struct Clip {
    trigger: Trigger,
    duration: f32,
    threshold: f32,
    tracks: Vec<(usize, Axis, f32, f32)>,
}

#[derive(Clone, Debug, Default, Serialize, PartialEq)]
pub struct Rig {
    limbs: Vec<Limb>,
    parent_turret: Option<usize>,
    clips: Vec<Clip>,
}

impl RigDefinition {
    /// Resolve copies before compacting the two independent slot families.
    /// # Errors
    /// Rejects unknown slots, forward copies, unbound tracks and conflicting clips.
    pub fn bake(&self) -> Result<Rig, String> {
        let mut rig = Rig {
            parent_turret: self.parent_turret,
            ..Rig::default()
        };
        let slots: Vec<_> = ["leg", "arm"]
            .into_iter()
            .flat_map(|family| {
                (1..=20).map(move |number| (family, number, format!("{family}{number}")))
            })
            .filter(|(_, _, name)| self.limbs.contains_key(name))
            .collect();
        if slots.len() != self.limbs.len() {
            return Err("unknown limb slot".into());
        }
        let index = |name: &str| {
            slots
                .iter()
                .position(|(_, _, key)| key == name)
                .ok_or_else(|| format!("missing limb {name}"))
        };
        for &(family, number, ref name) in &slots {
            let spec = &self.limbs[name];
            let mut limb = if let Some(parent) = spec.copy_from {
                if parent >= number {
                    return Err(format!("invalid copy for {name}"));
                }
                rig.limbs[index(&format!("{family}{parent}"))?].clone()
            } else {
                Limb::new(family == "arm")
            };
            limb.apply(spec)?;
            if let Some(names) = &spec.neighbors {
                limb.neighbors = names.iter().map(|n| index(n)).collect::<Result<_, _>>()?;
            }
            rig.limbs.push(limb);
        }
        for def in &self.clips {
            let construction =
                |t| matches!(t, Trigger::Construction | Trigger::ConstructionProgress);
            if !def.duration.is_finite()
                || def.duration <= 0.0
                || !(0.0..=1.0).contains(&def.threshold)
                || rig.clips.iter().any(|c| {
                    c.trigger == def.trigger
                        || (construction(c.trigger) && construction(def.trigger))
                })
            {
                return Err("invalid or conflicting limb clips".into());
            }
            let mut clip = Clip {
                trigger: def.trigger,
                duration: def.duration,
                threshold: def.threshold,
                tracks: Vec::new(),
            };
            for t in &def.tracks {
                if !t.from.is_finite() || !t.to.is_finite() {
                    return Err("invalid track value".into());
                }
                clip.tracks.push((index(&t.target)?, t.axis, t.from, t.to));
            }
            rig.clips.push(clip);
        }
        Ok(rig)
    }
}

impl Rig {
    /// Runtime order shared by feet, clip targets and neighbor references.
    #[must_use]
    pub fn limbs(&self) -> &[Limb] {
        &self.limbs
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct Pose {
    pub center: [f32; 2],
    pub height: f32,
    pub heading: f32,
    pub predicted: [f32; 2],
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "individual foot contact and step flags"
)]
pub struct Foot {
    pub pos: [f32; 2],
    pub target: [f32; 2],
    pub height: f32,
    pub direction: f32,
    pub spin: f32,
    pub error_sq: f32,
    pub animation: [f32; 2],
    pub warmup: f32,
    pub moving: bool,
    pub dirty: bool,
    pub reset: bool,
    pub compressed: bool,
    pub contact: bool,
    pub water: bool,
}

/// Active locomotion/medium form tag for form-specific limb rigs (e.g. amphibious walkers).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub enum RigForm {
    /// Land or uniform default rig.
    #[default]
    Default,
    /// Surfaced-over-water rig (e.g. Nautilus retracted locked legs).
    Surface,
    /// Underwater submerged rig (typically `None` when legs are hidden/absent).
    Submerged,
}

/// Complete per-unit limb rig set supporting uniform rigs as well as form-specific overrides.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct UnitRigSet {
    /// Land / default rig.
    pub land: Option<Rig>,
    /// Surfaced-over-water rig when [`Self::has_form_variants`] is `true`.
    pub surface: Option<Rig>,
    /// Underwater submerged rig when [`Self::has_form_variants`] is `true`.
    pub submerged: Option<Rig>,
    /// When `true`, selects between [`Self::land`], [`Self::surface`], and [`Self::submerged`]
    /// according to the unit's live medium/submersion form; otherwise always uses [`Self::land`].
    pub has_form_variants: bool,
}

impl UnitRigSet {
    /// Constructs a single form-invariant rig set used for standard land walkers/mechs.
    #[must_use]
    pub fn uniform(rig: Rig) -> Self {
        Self {
            land: Some(rig),
            surface: None,
            submerged: None,
            has_form_variants: false,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct LimbState {
    pub feet: Vec<Foot>,
    pub previous: Pose,
    pub active: Option<Trigger>,
    pub elapsed: f32,
    pub suppression: f32,
    pub attachment_suppressed: bool,
    pub form: RigForm,
}

/// Unfiltered presentation request. Visibility and particle budgets belong to the viewer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Landing {
    pub unit: UnitId,
    pub pos: Vec2Fx,
    pub water: bool,
}

#[must_use]
pub fn prediction([x, y]: [f32; 2]) -> [f32; 2] {
    let magnitude = ((x * x + y * y) * 240.0).min(15.0);
    let [c, s] = pixel::direction_deg(pixel::bearing_degrees(x, y));
    [c * magnitude, s * magnitude]
}

impl LimbState {
    fn animate(&mut self, rig: &Rig, u: &UnitState, delta: f32, shot: bool) {
        if rig.clips.is_empty() || delta == 0.0 {
            return;
        }
        let queue = u
            .work_queue
            .first()
            .map(|i| f32::from_bits(i.progress_bits).max(0.0));
        let current = self.active;
        let selected = rig
            .clips
            .iter()
            .filter(|clip| {
                let ongoing = current == Some(clip.trigger) && self.elapsed < clip.duration;
                match clip.trigger {
                    Trigger::Idle => !u.had_prev_move_req,
                    Trigger::Move => u.had_prev_move_req,
                    Trigger::Work => u.work_beam_target.is_some(),
                    Trigger::Attack => shot || ongoing,
                    Trigger::Spawn => self.feet.is_empty() || ongoing,
                    Trigger::Construction | Trigger::ConstructionProgress => u.under_construction,
                    Trigger::Queued => queue.is_some_and(|q| q >= clip.threshold),
                }
            })
            .max_by_key(|clip| clip.trigger.priority());
        let next = selected.map(|c| c.trigger);
        if current != next {
            self.elapsed = 0.0;
            self.active = next;
            if let Some(prev_trigger) = current
                && let Some(prev_clip) = rig.clips.iter().find(|c| c.trigger == prev_trigger)
            {
                for &(index, axis, _, _) in &prev_clip.tracks {
                    if let (Some(foot), Some(limb)) =
                        (self.feet.get_mut(index), rig.limbs.get(index))
                    {
                        match axis {
                            Axis::X | Axis::Y => {
                                if foot.animation.iter().any(|&value| value != 0.0) {
                                    foot.animation = [0.0; 2];
                                    foot.dirty = true;
                                }
                            }
                            Axis::Height => {
                                foot.height = limb.baseline;
                            }
                            Axis::Direction => {
                                foot.spin = 0.0;
                            }
                        }
                    }
                }
            } else {
                for foot in &mut self.feet {
                    if foot.animation.iter().any(|&value| value != 0.0) {
                        foot.animation = [0.0; 2];
                        foot.dirty = true;
                    }
                }
            }
        }
        let Some(clip) = selected else {
            return;
        };
        self.elapsed = (self.elapsed % clip.duration) + delta;
        let t = match clip.trigger {
            Trigger::ConstructionProgress => f32::from_bits(u.build_progress_bits),
            _ => self.elapsed / clip.duration,
        }
        .clamp(0.0, 1.0);
        for &(index, axis, from, to) in &clip.tracks {
            let foot = &mut self.feet[index];
            let value = from + (to - from) * t;
            match axis {
                Axis::X | Axis::Y => {
                    foot.animation[usize::from(matches!(axis, Axis::Y))] = value;
                    foot.dirty = true;
                    foot.moving = true;
                }
                Axis::Height => foot.height = value,
                Axis::Direction => foot.spin = value,
            }
        }
    }

    fn initialize(&mut self, rig: &Rig, pose: Pose) {
        if self.feet.len() != rig.limbs.len() {
            self.previous = pose;
            self.feet = vec![
                Foot {
                    reset: true,
                    ..Foot::default()
                };
                rig.limbs.len()
            ];
        }
    }

    /// Refresh targets, then admit and move feet in compact slot order.
    pub fn advance(
        &mut self,
        rig: &Rig,
        pose: Pose,
        delta: f32,
        mut contact: impl FnMut(usize, [f32; 2]) -> bool,
    ) {
        if self.attachment_suppressed || (delta != 0.0 && f64::from(self.suppression) > 0.3) {
            return;
        }
        self.initialize(rig, pose);
        let (mut moving, furthest) = self.refresh(rig, pose, delta);
        for (i, limb) in rig.limbs.iter().enumerate() {
            if limb.hidden {
                continue;
            }
            let base = limb.baseline
                - if limb.absolute_height {
                    pose.height
                } else {
                    0.0
                };
            let planted = &self.feet[i];
            let admit = !planted.moving
                && planted.height <= base + 0.1
                && moving < limb.max_moving
                && (!limb.furthest_only || i == furthest);
            let neighbor_moving = admit
                && limb
                    .neighbors
                    .iter()
                    .any(|&n| self.feet.get(n).is_some_and(|f| f.moving));
            let hold = if neighbor_moving {
                limb.neighbor_hold
            } else {
                limb.hold
            };
            let foot = &mut self.feet[i];
            if foot.error_sq > 90_000.0 {
                foot.pos = limb.offset;
                foot.dirty = true;
            } else if foot.error_sq > limb.hard_limit * limb.hard_limit {
                let [x, y] = foot.pos;
                let [tx, ty] = foot.target;
                let [c, s] = pixel::direction_deg(pixel::bearing_degrees(x - tx, y - ty));
                foot.pos = [tx + c * limb.hard_limit, ty + s * limb.hard_limit];
                foot.moving = true;
                foot.dirty = true;
            }
            if admit && !foot.moving && foot.error_sq > hold * hold {
                foot.moving = true;
                moving += 1;
            }
            foot.moving |= limb.locked;
            if foot.moving {
                foot.step(limb, base, pose.heading, delta);
            } else {
                foot.warmup = 0.0;
                if foot.height > base {
                    foot.height = (foot.height - delta * limb.height_speed).max(base);
                    if foot.height <= base && !foot.contact && delta > 0.0 {
                        foot.contact = true;
                        foot.water = contact(
                            i,
                            [pose.center[0] + foot.pos[0], pose.center[1] + foot.pos[1]],
                        );
                    }
                } else if foot.water && foot.height > base - 3.0 {
                    foot.height -= delta * 0.3;
                }
            }
        }
    }

    fn refresh(&mut self, rig: &Rig, pose: Pose, delta: f32) -> (usize, usize) {
        let prev = self.previous;
        self.previous = pose;
        let dx = pose.center[0] - prev.center[0];
        let dy = pose.center[1] - prev.center[1];
        let turn = pose.heading - prev.heading;
        let bias = prediction(pose.predicted);
        let [c, s] = pixel::direction_deg(pose.heading);
        let mut moving = 0;
        let mut furthest = 0;
        let mut max_error = -1.0;
        for (i, (limb, f)) in rig.limbs.iter().zip(&mut self.feet).enumerate() {
            if limb.hidden {
                continue;
            }
            let reset = std::mem::take(&mut f.reset);
            let compressed = std::mem::take(&mut f.compressed);
            if limb.absolute_height {
                f.height -= pose.height - prev.height;
            }
            if limb.locked {
                if turn != 0.0 {
                    let [ct, st] = pixel::direction_deg(turn);
                    let [x, y] = f.pos;
                    f.pos = [ct * x - st * y, st * x + ct * y];
                    f.direction += turn;
                }
            } else {
                f.pos[0] -= dx;
                f.pos[1] -= dy;
                moving += usize::from(f.moving);
            }
            f.spin = (f.spin + limb.spin_rate * delta).rem_euclid(360.0);
            if f.dirty
                || reset
                || compressed
                || dx != 0.0
                || dy != 0.0
                || turn != 0.0
                || pose.predicted.map(f32::to_bits) != prev.predicted.map(f32::to_bits)
            {
                f.dirty = false;
                let x = limb.offset[0] + f.animation[0];
                let y = limb.offset[1] + f.animation[1];
                f.target = [c * y - s * x, s * y + c * x];
                if reset || compressed {
                    f.pos = f.target;
                    f.direction = pose.heading + limb.reset_angle;
                    if compressed {
                        f.pos = [f.pos[0] * 0.6, f.pos[1] * 0.6];
                        f.height = -3.0;
                    }
                }
                if !limb.locked {
                    f.target[0] += bias[0] * limb.prediction;
                    f.target[1] += bias[1] * limb.prediction;
                }
                let ex = f.target[0] - f.pos[0];
                let ey = f.target[1] - f.pos[1];
                f.error_sq = ex * ex + ey * ey;
            }
            if f.error_sq > max_error {
                max_error = f.error_sq;
                furthest = i;
            }
        }
        (moving, furthest)
    }
}

impl Foot {
    fn step(&mut self, limb: &Limb, base: f32, heading: f32, delta: f32) {
        if limb.locked || self.height > base + limb.lift {
            let step = delta * limb.speed;
            if self.error_sq <= step * step {
                self.pos = self.target;
                self.moving = false;
            } else {
                let [c, s] = pixel::direction_deg(pixel::bearing_degrees(
                    self.target[0] - self.pos[0],
                    self.target[1] - self.pos[1],
                ));
                self.pos[0] += c * step;
                self.pos[1] += s * step;
            }
            if limb.locked && self.height > base {
                self.height = (self.height - delta * limb.height_speed).max(base);
            }
            let angle =
                (heading + limb.reset_angle - self.direction + 180.0).rem_euclid(360.0) - 180.0;
            let limit = delta * limb.turn_rate;
            self.direction += angle.clamp(-limit, limit);
            self.contact = false;
            self.dirty = true;
        } else if self.warmup < limb.warmup {
            self.warmup += delta;
        } else {
            self.height += delta * limb.height_speed;
        }
    }
}

pub(crate) fn resolve_unit_limb_rig<'a>(
    u: &UnitState,
    rigs: &'a UnitRigSet,
    profile: &crate::specs::UnitSimProfile,
    map: &MapData,
    pathing: &crate::pathing::PathingEngine,
) -> (RigForm, Option<&'a Rig>) {
    if !rigs.has_form_variants {
        return (RigForm::Default, rigs.land.as_ref());
    }
    let is_submerged = profile.submerged_form(u) || (u.is_submerged && u.submerge_target);
    if is_submerged {
        return (RigForm::Submerged, rigs.submerged.as_ref());
    }
    if crate::world::is_water_or_under_bridge_tile(map, pathing, u.pos) {
        (RigForm::Surface, rigs.surface.as_ref())
    } else {
        (RigForm::Default, rigs.land.as_ref())
    }
}

impl Rig {
    pub(crate) fn update_for_form(
        &self,
        u: &mut UnitState,
        form: RigForm,
        map: &MapData,
        delta: f32,
        events: &mut TickEvents,
    ) {
        let mut state = match u.limbs.take() {
            Some(existing) if existing.form == form => existing,
            Some(existing) => Box::new(LimbState {
                form,
                suppression: existing.suppression,
                attachment_suppressed: existing.attachment_suppressed,
                ..LimbState::default()
            }),
            None => Box::new(LimbState {
                form,
                ..LimbState::default()
            }),
        };
        if u.is_embarked() {
            for foot in &mut state.feet {
                foot.reset = true;
            }
        } else if !state.attachment_suppressed
            && (delta == 0.0 || f64::from(state.suppression) <= 0.3)
        {
            let heading = self
                .parent_turret
                .and_then(|index| u.turrets.get(index))
                .map_or_else(
                    || u.signed_heading_deg(),
                    |t| {
                        if t.has_precise_angle {
                            f32::from_bits(t.world_angle_f32_bits)
                        } else {
                            f32::from(t.world_angle.to_raw()) * (360.0 / 65536.0)
                        }
                    },
                );
            let pose = Pose {
                center: [pixel::pixels(u.pos.x), pixel::pixels(u.pos.y)],
                height: crate::combat::unit_vertical_height_px(u),
                heading,
                // Stored velocity is three times the per-step pixel velocity.
                predicted: [u.vel.x, u.vel.y].map(|v| pixel::scalar(v) / 3.0 * 15.0),
            };
            let spawned = state.feet.is_empty();
            state.initialize(self, pose);
            if !self.clips.is_empty() {
                let attack = events.shots.iter().any(|shot| shot.shooter == u.id);
                if spawned && self.clips.iter().any(|c| c.trigger == Trigger::Spawn) {
                    state.active = Some(Trigger::Spawn);
                }
                state.animate(self, u, delta, attack);
            }
            state.advance(self, pose, delta, |index, [x, y]| {
                let pos = Vec2Fx::new(pixel::tiles(x), pixel::tiles(y));
                let water = matches!(
                    map.tile_at(map.world_to_tile(pos)),
                    Some(TerrainKind::DeepWater | TerrainKind::ShallowWater)
                );
                if self.limbs[index].landing_effect {
                    events.landings.push(Landing {
                        unit: u.id,
                        pos,
                        water,
                    });
                }
                water
            });
        }
        u.limbs = Some(state);
    }
}

impl SimWorld {
    /// Bind an immutable rig before spawning, or replace a rig on reload.
    pub fn set_limb_rig(&mut self, ty: UnitTypeId, rig: Rig) {
        self.set_unit_rig_set(ty, UnitRigSet::uniform(rig));
    }

    /// Bind a form-aware [`UnitRigSet`] before spawning, or replace it on reload.
    pub fn set_unit_rig_set(&mut self, ty: UnitTypeId, rigs: UnitRigSet) {
        if self.limb_rigs.get(ty.0) == Some(&rigs) {
            return;
        }
        self.limb_rigs.insert(ty.0, rigs);
        for u in self.units.dense_slice_mut() {
            if u.unit_type == ty {
                u.limbs = None;
            }
        }
    }

    pub(crate) fn death_feet(&mut self, id: UnitId, events: &mut TickEvents) -> Vec<[f32; 2]> {
        let Some(unit) = self.units.get_mut(id) else {
            return Vec::new();
        };
        let Some(rigs) = self.limb_rigs.get(unit.unit_type.0) else {
            return Vec::new();
        };
        let profile = self
            .unit_profiles
            .get(unit.unit_type.0)
            .unwrap_or(&self.default_unit_profile);
        let (form, active_rig) =
            resolve_unit_limb_rig(unit, rigs, profile, &self.map, &self.pathing);
        let Some(rig) = active_rig else {
            unit.limbs = None;
            return Vec::new();
        };
        rig.update_for_form(unit, form, &self.map, 0.0, events);
        let Some(state) = &unit.limbs else {
            return Vec::new();
        };
        let [x, y] = [pixel::pixels(unit.pos.x), pixel::pixels(unit.pos.y)];
        rig.limbs
            .iter()
            .zip(&state.feet)
            .filter(|(l, _)| !l.hidden && l.explode)
            .map(|(_, foot)| [x + foot.pos[0], y + foot.pos[1]])
            .collect()
    }
}
