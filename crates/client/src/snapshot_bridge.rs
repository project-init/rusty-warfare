//! Bridge translating deterministic `rw_sim::WorldRenderSnapshot` into `rw_render::RenderSnapshot`.
//!
//! Decouples `60 Hz` integer simulation state from `144 Hz+` smooth interpolated cyberpunk rendering,
//! injecting local client UI overlays (selection brackets, hover highlight, Smart-Pathing
//! ghost flank lines, AA killzone threat rings, factory rally lines, explosions, and fog shroud).

use std::collections::{BTreeMap, BTreeSet};
use std::f32::consts::TAU;

use rw_render::{
    Camera2D, ChassisShape, ExplosionKind, FogVisibility, MuzzleFlashStyle, RangeRingKind,
    RenderBeam, RenderExplosion, RenderFlameStream, RenderFogGhost, RenderFogGrid,
    RenderFormationPreview, RenderGhostRoute, RenderMapProp, RenderMuzzleFlash, RenderOrderRipple,
    RenderProjectile, RenderPropKind, RenderQuality, RenderRadarBlip, RenderRallyLine,
    RenderRangeRing, RenderShield, RenderSnapshot, RenderThreatZone, RenderTurret, RenderUnit,
    RenderWaterWake, RenderWaypointChain, RenderWorkBeam, RenderWreck, TransportOccupancy,
    ViewerPresentation, WorkBeamKind,
};
use rw_sim::{
    ExplosionTier, FogState, MODULAR_SPIDER_ANTI_NUKE_SPEC, MODULAR_SPIDER_LASER_SPEC, MapPropKind,
    ModularSlotKind, OrderRippleKind, SimWorld, UnitOrder, UnitRole, UnitState, UnitVisibility,
    VisualEffectKind, WorldRenderSnapshot, work_beam_kind,
};
use rw_types::{
    AngleFx, BakedRegistry, CYBERPUNK_HUD, Fixed, FogMode, MoveDomain, PlayerId, ProjectileKind,
    RallyMode, Rgba8, StrategicIcon, TeamId, TerrainKind, TilePos, TrailStyle, UnitId, UnitTypeId,
    Vec2Fx, WeaponVisualStyle,
};

use crate::theme::owner_rgba8_for_config;

/// Active client-side visual overlay inputs merged into each rendered [`RenderSnapshot`].
#[expect(
    clippy::struct_excessive_bools,
    reason = "tracks independent client overlay visibility toggles alongside fog overrides"
)]
#[derive(Clone, Debug)]
pub struct ClientOverlayData {
    /// Currently selected unit handles.
    pub selected_units: BTreeSet<UnitId>,
    /// Selected chassis and physical socket.
    pub selected_socket: Option<(UnitId, u8)>,
    /// Currently hovered unit handle, if any.
    pub hovered_unit: Option<UnitId>,
    /// Active drag box-selection rectangle in world space `[min_x, min_y, max_x, max_y]`.
    pub selection_box_world: Option<[f32; 4]>,
    /// Active Smart-Pathing ghost flank routes with expiration times.
    pub ghost_routes: Vec<RenderGhostRoute>,
    /// Explicit connected `Shift` waypoint chains rendered for selected units.
    pub waypoint_chains: Vec<RenderWaypointChain>,
    /// Optional active RMB-drag line formation preview (slot dots + directional facing arrow).
    pub formation_preview: Option<RenderFormationPreview>,
    /// Primary control-group badge digit (`0..=9`) per unit for selected-unit group pips.
    pub unit_control_groups: BTreeMap<UnitId, u8>,
    /// Standalone threat rings (e.g. enemy AA killzones / artillery ranges).
    pub threat_zones: Vec<RenderThreatZone>,
    /// Optional viewer player handle used to enforce isolated per-player fog when
    /// `!world.shares_fog_with_allies()` (`SC-042` / `P2CU-004`).
    pub viewer_player: Option<PlayerId>,
    /// Whether observer mode reveals the entire map (disables fog shroud).
    pub reveal_all_fog: bool,
    /// When `true` (e.g. Sandbox toggled `FOG: ON` while paused before the queued
    /// `SandboxRevealFog { enabled: false }` command steps), ignores `SimWorld::fog().is_reveal_all`
    /// and renders authentic explored/visible shroud immediately.
    pub suppress_sim_reveal_all: bool,
    /// Optional active structure build-placement ghost `(structure_type, world_center)` for live range rings.
    pub build_ghost_range: Option<(UnitTypeId, [f32; 2])>,
    /// Request health bars for unselected units (`ClientSettings::always_show_hp`).
    pub always_show_hp_bars: bool,
    /// Render unit waypoint chains on the battlefield (`ClientSettings::show_unit_waypoints`).
    pub show_unit_waypoints: bool,
    /// Smoothly decaying trailing HP fractions per damaged unit (`ClientSettings::show_hp_changes`).
    pub trailing_hp: BTreeMap<UnitId, f32>,
    /// Trees previously observed felled while on a `Visible` tile (`tree_id -> fall_angle_deg`),
    /// preventing live tree-felling updates from leaking under `Explored` shroud (`P4CU-004`).
    pub remembered_felled_trees: BTreeMap<u32, i16>,
}

impl Default for ClientOverlayData {
    fn default() -> Self {
        Self {
            selected_units: BTreeSet::new(),
            selected_socket: None,
            hovered_unit: None,
            selection_box_world: None,
            ghost_routes: Vec::new(),
            waypoint_chains: Vec::new(),
            formation_preview: None,
            unit_control_groups: BTreeMap::new(),
            threat_zones: Vec::new(),
            viewer_player: None,
            reveal_all_fog: false,
            suppress_sim_reveal_all: false,
            build_ghost_range: None,
            always_show_hp_bars: true,
            show_unit_waypoints: true,
            trailing_hp: BTreeMap::new(),
            remembered_felled_trees: BTreeMap::new(),
        }
    }
}

/// Hard safety cap on simultaneous live world range rings emitted into [`RenderSnapshot::range_rings`].
const MAX_OVERLAY_RANGE_RINGS: usize = 48;

/// Computes all live world-space tactical [`RenderRangeRing`]s (Attack, distinct Anti-Air,
/// Build/Repair `nanoRange`, Laser Defense dome, dashed Anti-Nuke `50t` perimeter) for a unit
/// prototype or live unit instance centered at `pos`.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn collect_unit_range_rings(
    world: &SimWorld,
    registry: &BakedRegistry,
    pos: [f32; 2],
    unit_type: UnitTypeId,
    unit_state: Option<&UnitState>,
    alpha: f32,
) -> Vec<RenderRangeRing> {
    let mut rings = Vec::new();
    let proto = registry.unit(unit_type);
    let profile = world.unit_profile(unit_type);
    let is_deployed = unit_state.is_some_and(|u| u.is_deployed);
    let is_submerged = unit_state.map_or(profile.submerged_only, |u| profile.submerged_form(u));
    let range_override = unit_state.map_or(
        profile.submerged_range_override.filter(|_| is_submerged),
        |u| profile.live_range_override(u),
    );
    let deployed_bonus = if is_deployed {
        profile.deployed_range_bonus.to_f32().max(0.0)
    } else {
        0.0
    };

    let is_in_water = unit_state.is_none_or(|u| {
        let m = world.map();
        is_map_tile_water(
            m.width,
            m.height,
            &m.tiles,
            [u.pos.x.to_f32(), u.pos.y.to_f32()],
            m.tile_size.to_f32(),
        )
    });
    let mut max_attack_range = 0.0_f32;
    let mut max_aa_range = 0.0_f32;
    let mut consider_weapon = |w: &rw_types::WeaponProto,
                               turret_spec: Option<&rw_sim::TurretSpec>,
                               is_modular_attachment: bool| {
        // Strategic global Nuke launchers and Anti-Nuke interceptors use dedicated perimeter rings
        // (e.g. dashed 50t Anti-Nuke shield) rather than conventional Attack/AntiAir rings.
        if matches!(w.kind, ProjectileKind::Nuke | ProjectileKind::AntiNuke) {
            return;
        }
        let w_prof = world.weapon_profile_for(w.id);
        if (w_prof.requires_shooter_submerged && !is_submerged)
            || (w_prof.requires_shooter_surfaced && is_submerged)
            || (w_prof.requires_shooter_in_water && !is_in_water)
        {
            return;
        }
        let dep_bonus =
            if is_deployed && turret_spec.is_none_or(|ts| ts.applies_deployed_range_bonus) {
                deployed_bonus
            } else {
                0.0
            };
        let base_range = if !is_modular_attachment && let Some(sub_ovr) = range_override {
            sub_ovr.to_f32()
        } else {
            w_prof.effective_range.to_f32()
        };
        let mut eff = (base_range + dep_bonus).max(0.0);
        if !is_modular_attachment && let Some(global_bits) = profile.max_attack_range_px_bits {
            let base_g = if let Some(sr) = range_override {
                sr.to_f32()
            } else {
                f32::from_bits(global_bits) / 20.0_f32
            };
            eff = eff.min((base_g + dep_bonus).max(0.0));
        }
        if let Some(ts) = turret_spec
            && let Some(limit_bits) = ts.limiting_range_px_bits
        {
            let lim = (f32::from_bits(limit_bits) / 20.0_f32 + dep_bonus).max(0.0);
            eff = eff.min(lim);
        }
        if eff <= 0.0 {
            return;
        }
        let targets_air = w.can_target_domains.contains(&MoveDomain::Air);
        let targets_surface = w.can_target_domains.is_empty()
            || w.can_target_domains.iter().any(|&d| d != MoveDomain::Air);
        if targets_surface {
            max_attack_range = max_attack_range.max(eff);
        }
        if targets_air {
            max_aa_range = max_aa_range.max(eff);
        }
    };

    if !profile.turrets.is_empty() {
        for ts in &profile.turrets {
            if !ts.can_shoot {
                continue;
            }
            let wid = if is_submerged {
                ts.submerged_weapon_id.unwrap_or(ts.weapon_id)
            } else {
                ts.weapon_id
            };
            if let Some(w) = registry.weapon(wid) {
                consider_weapon(w, Some(ts), false);
            }
        }
    } else if let Some(p) = proto {
        for &wid in &p.weapons {
            if let Some(w) = registry.weapon(wid) {
                consider_weapon(w, None, false);
            }
        }
    }
    if let Some(u) = unit_state
        && profile.max_module_slots > 0
    {
        for (slot, work) in u.modular_slots.iter().zip(u.modular_slot_work.iter()) {
            if !work.completed {
                continue;
            }
            if let Some(&wid) = proto.and_then(|p| p.traits.module_weapon_ids.get(&slot.kind))
                && let Some(w) = registry.weapon(wid)
            {
                consider_weapon(w, None, true);
            }
        }
    }

    if max_attack_range > 0.0 {
        rings.push(RenderRangeRing {
            pos,
            radius_tiles: max_attack_range,
            kind: RangeRingKind::Attack,
            dashed: false,
            alpha,
        });
    }
    if max_aa_range > 0.0
        && (max_attack_range <= 0.0 || (max_aa_range - max_attack_range).abs() > 0.5)
    {
        rings.push(RenderRangeRing {
            pos,
            radius_tiles: max_aa_range,
            kind: RangeRingKind::AntiAir,
            dashed: false,
            alpha,
        });
    }

    // Build / Repair (`nanoRange`) ring on builders, repair bays, and mobile repair auras
    let build_range = if is_deployed {
        profile
            .deployed_build_range
            .unwrap_or(profile.build_range)
            .to_f32()
    } else {
        profile.build_range.to_f32()
    };
    let has_build_or_repair = !profile.can_build.is_empty()
        || profile.repair_per_sec > Fixed::ZERO
        || profile.auto_repair_aura
        || matches!(profile.role, UnitRole::Builder | UnitRole::RepairBay);
    if has_build_or_repair && build_range > 0.5 {
        rings.push(RenderRangeRing {
            pos,
            radius_tiles: build_range,
            kind: RangeRingKind::BuildRepair,
            dashed: false,
            alpha,
        });
    }

    // Laser Defense point-defense dome ring (`8t` T1 / `10.5t` T2 / `4t` / `7t` / Modular Spider).
    // Skip chassis laser defense when under construction or when `laser_defense_only_when_deployed`
    // is set and the live unit is not currently deployed (laser point-defense is inactive while mobile).
    if let Some(u) = unit_state.filter(|u| !u.under_construction && !u.is_embarked()) {
        let mut emitted_modular_shield = false;
        let max_slots = u
            .modular_slots
            .len()
            .min(usize::from(profile.max_module_slots));
        for (idx, slot) in u.modular_slots.iter().enumerate().take(max_slots) {
            if !u.modular_slot_work[idx].completed {
                continue;
            }
            let child = &u.modular_slot_children[idx];
            let center = u.modular_slot_world_pos(idx);
            let (origin, kind, radius, dashed) = match slot.kind {
                ModularSlotKind::LaserDefense => {
                    let ld = MODULAR_SPIDER_LASER_SPEC;
                    (
                        rw_sim::combat::defensive_mount_origin(
                            center,
                            u.signed_heading_deg(),
                            f32::from_bits(ld.offset_x_px_bits),
                            f32::from_bits(ld.offset_y_px_bits),
                            f32::from_bits(ld.barrel_px_bits),
                        ),
                        RangeRingKind::LaserDefense,
                        ld.range.to_f32(),
                        false,
                    )
                }
                ModularSlotKind::AntiNuke
                    if !child.anti_nuke_disabled && child.stored_interceptors > 0 =>
                {
                    (
                        center,
                        RangeRingKind::AntiNuke,
                        MODULAR_SPIDER_ANTI_NUKE_SPEC
                            .target_intercept_radius
                            .to_f32(),
                        true,
                    )
                }
                ModularSlotKind::ShieldGen if u.max_shield > 0 && !emitted_modular_shield => {
                    emitted_modular_shield = true;
                    (
                        u.pos,
                        RangeRingKind::Shield,
                        u.radius.to_f32() * 1.45,
                        false,
                    )
                }
                _ => continue,
            };
            rings.push(RenderRangeRing {
                pos: [origin.x.to_f32(), origin.y.to_f32()],
                radius_tiles: radius,
                kind,
                dashed,
                alpha,
            });
        }
    }
    let chassis_ld_active = !unit_state.is_some_and(|u| u.under_construction)
        && (!profile.laser_defense_only_when_deployed || unit_state.is_none_or(|u| u.is_deployed));
    let ld_radius = chassis_ld_active
        .then_some(profile.laser_defense)
        .flatten()
        .map(|ld| ld.range.to_f32());
    if let Some(r) = ld_radius
        && r > 0.0
    {
        rings.push(RenderRangeRing {
            pos,
            radius_tiles: r,
            kind: RangeRingKind::LaserDefense,
            dashed: false,
            alpha,
        });
    }

    // Dashed Anti-Nuke protected target perimeter (`50t`)
    let an_radius = profile.anti_nuke_spec.map(|an| {
        let target_r = an.target_intercept_radius.to_f32();
        if target_r > 0.0 {
            target_r
        } else {
            an.intercept_radius.to_f32()
        }
    });
    if let Some(r) = an_radius
        && r > 0.0
    {
        rings.push(RenderRangeRing {
            pos,
            radius_tiles: r,
            kind: RangeRingKind::AntiNuke,
            dashed: true,
            alpha,
        });
    }

    // Radar detection sweep perimeter (`Watch Tower T1/T2` and modded radar structures):
    // active only when `elevation_tactics` is enabled and construction is complete (matching
    // `rw_sim::fog::sensor_ranges`).
    let radar_range = profile.radar_range.to_f32();
    if world.config().elevation_tactics
        && !unit_state.is_some_and(|u| u.under_construction)
        && radar_range > 0.5
    {
        rings.push(RenderRangeRing {
            pos,
            radius_tiles: radar_range,
            kind: RangeRingKind::AntiAir,
            dashed: true,
            alpha: alpha * 0.85,
        });
    }

    rings
}

/// Collects all live world range rings for the active Build Ghost (highest priority) and
/// currently selected units, bounded safely to `MAX_OVERLAY_RANGE_RINGS`.
#[must_use]
pub fn collect_overlay_range_rings(
    world: &SimWorld,
    registry: &BakedRegistry,
    selected_units: &BTreeSet<UnitId>,
    build_ghost_range: Option<(UnitTypeId, [f32; 2])>,
) -> Vec<RenderRangeRing> {
    collect_overlay_range_rings_filtered(world, registry, selected_units, build_ghost_range, |_| {
        true
    })
}

/// Fog-aware variant of [`collect_overlay_range_rings`] that strictly enforces viewer visibility
/// so stale/fogged selections never leak enemy positions or range rings (`P2CU-017`).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn collect_overlay_range_rings_for_viewer(
    world: &SimWorld,
    registry: &BakedRegistry,
    viewer_team: TeamId,
    viewer_player: Option<PlayerId>,
    reveal_all_fog: bool,
    suppress_sim_reveal_all: bool,
    selected_units: &BTreeSet<UnitId>,
    build_ghost_range: Option<(UnitTypeId, [f32; 2])>,
) -> Vec<RenderRangeRing> {
    let sim_explicit_reveal =
        !suppress_sim_reveal_all && world.fog().is_explicit_reveal_all(viewer_team);
    let is_omni = reveal_all_fog || sim_explicit_reveal;
    let isolated_player = (!world.shares_fog_with_allies() && !is_omni)
        .then_some(viewer_player)
        .flatten();
    collect_overlay_range_rings_filtered(world, registry, selected_units, build_ghost_range, |u| {
        if is_omni {
            return true;
        }
        if let Some(vp) = isolated_player {
            if u.owner == vp {
                return true;
            }
            let vis = if suppress_sim_reveal_all {
                world.unit_visibility_for_player_ignoring_reveal_all(vp, u.id)
            } else {
                world.unit_visibility_for_player(vp, u.id)
            };
            return vis == UnitVisibility::Visible;
        }
        if u.team == viewer_team {
            return true;
        }
        let vis = if suppress_sim_reveal_all {
            world.unit_visibility_ignoring_reveal_all(viewer_team, u.id)
        } else {
            world.unit_visibility(viewer_team, u.id)
        };
        vis == UnitVisibility::Visible
    })
}

fn collect_overlay_range_rings_filtered(
    world: &SimWorld,
    registry: &BakedRegistry,
    selected_units: &BTreeSet<UnitId>,
    build_ghost_range: Option<(UnitTypeId, [f32; 2])>,
    mut is_visible: impl FnMut(&UnitState) -> bool,
) -> Vec<RenderRangeRing> {
    let mut rings = Vec::new();
    if let Some((ghost_type, ghost_pos)) = build_ghost_range {
        rings.extend(collect_unit_range_rings(
            world, registry, ghost_pos, ghost_type, None, 0.55,
        ));
    }
    for &uid in selected_units {
        if rings.len() >= MAX_OVERLAY_RANGE_RINGS {
            break;
        }
        let Some(u) = world.unit(uid) else {
            continue;
        };
        if u.is_embarked() || !is_visible(u) {
            continue;
        }
        let pos = [u.pos.x.to_f32(), u.pos.y.to_f32()];
        for ring in collect_unit_range_rings(world, registry, pos, u.unit_type, Some(u), 0.42) {
            if rings.len() >= MAX_OVERLAY_RANGE_RINGS {
                break;
            }
            rings.push(ring);
        }
    }
    rings
}

/// Exponential smoothing rate (per second) driving `60–144 FPS` temporal fog interpolation
/// over `10 Hz` deterministic simulation fog refreshes (`95%` convergence in `~0.21 s`).
const FOG_TEMPORAL_LERP_RATE: f32 = 14.0;

/// Client-side temporal fog smoother interpolating discrete `RenderFogGrid` states
/// (`Unexplored = 0`, `Explored = 128`, `Visible = 255`) per display frame into `fog_smooth` bytes.
#[derive(Clone, Debug, Default)]
pub struct FogTemporalSmoother {
    width: u32,
    height: u32,
    viewer_key: (u8, u64),
    current: Vec<f32>,
    output: Vec<u8>,
    snap_next: bool,
}

impl FogTemporalSmoother {
    /// Creates a new smoother that will snap instantaneously on its first fog grid update.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            width: 0,
            height: 0,
            viewer_key: (0, 0),
            current: Vec::new(),
            output: Vec::new(),
            snap_next: true,
        }
    }

    /// Marks the smoother to snap immediately on the next update (match start, replay scrub,
    /// team switch, or state resync).
    pub const fn reset(&mut self) {
        self.snap_next = true;
    }

    /// Advances the smoothed fog buffer toward `grid` by `dt_secs` and returns the quantized
    /// row-major `[0..=255]` texel slice (`0 = Unexplored, 128 = Explored, 255 = Visible`).
    pub fn update(&mut self, grid: Option<&RenderFogGrid>, dt_secs: f32) -> Option<&[u8]> {
        self.update_for_context(grid, dt_secs, self.viewer_key)
    }

    /// Context-keyed variant of [`Self::update`] that automatically snaps whenever
    /// `(viewer_team, match_generation)` changes so equal-size map/team switches never bleed
    /// old fog across perspectives (`P2CU-067`).
    pub fn update_for_context(
        &mut self,
        grid: Option<&RenderFogGrid>,
        dt_secs: f32,
        viewer_key: (u8, u64),
    ) -> Option<&[u8]> {
        let Some(grid) = grid else {
            self.width = 0;
            self.height = 0;
            self.current.clear();
            self.output.clear();
            self.snap_next = true;
            return None;
        };
        let expected_len = (grid.width as usize).saturating_mul(grid.height as usize);
        if expected_len == 0 || grid.cells.len() != expected_len {
            self.width = 0;
            self.height = 0;
            self.current.clear();
            self.output.clear();
            self.snap_next = true;
            return None;
        }
        let needs_snap = self.snap_next
            || self.width != grid.width
            || self.height != grid.height
            || self.viewer_key != viewer_key
            || self.current.len() != expected_len
            || self.output.len() != expected_len;
        if needs_snap {
            self.width = grid.width;
            self.height = grid.height;
            self.viewer_key = viewer_key;
            self.current.resize(expected_len, 0.0);
            self.output.resize(expected_len, 0);
            for (idx, &cell) in grid.cells.iter().enumerate() {
                let target_u8 = fog_cell_to_texel_u8(cell);
                self.current[idx] = f32::from(target_u8);
                self.output[idx] = target_u8;
            }
            self.snap_next = false;
            return Some(&self.output);
        }

        let dt = if dt_secs.is_finite() {
            dt_secs.clamp(0.0, 0.25)
        } else {
            0.0
        };
        let alpha = if dt <= 0.0 {
            0.0
        } else {
            (1.0 - (-FOG_TEMPORAL_LERP_RATE * dt).exp()).clamp(0.0, 1.0)
        };
        if alpha > 0.0 {
            for ((cur, out), &cell) in self
                .current
                .iter_mut()
                .zip(self.output.iter_mut())
                .zip(grid.cells.iter())
            {
                let target_u8 = fog_cell_to_texel_u8(cell);
                let target = f32::from(target_u8);
                // Keep untouched unexplored shroud locked at exact 0.0 (zero luminance drift).
                if target_u8 == 0 && *cur <= 0.5 {
                    *cur = 0.0;
                    *out = 0;
                    continue;
                }
                let mut next = *cur + (target - *cur) * alpha;
                if (target - next).abs() <= 0.5 {
                    next = target;
                }
                *cur = next;
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                {
                    *out = next.round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        Some(&self.output)
    }

    /// Clones the latest smoothed fog texel buffer if its dimensions match `expected_len`.
    #[must_use]
    pub fn snapshot_bytes(&self, expected_len: usize) -> Option<Vec<u8>> {
        (!self.snap_next && expected_len > 0 && self.output.len() == expected_len)
            .then(|| self.output.clone())
    }

    /// Copies the latest smoothed fog texels into `dst` without reallocating its backing buffer
    /// when dimensions match (`P2CU-067`).
    pub fn copy_into(&self, expected_len: usize, dst: &mut Option<Vec<u8>>) {
        if self.snap_next || expected_len == 0 || self.output.len() != expected_len {
            *dst = None;
            return;
        }
        if let Some(buf) = dst.as_mut() {
            buf.clear();
            buf.extend_from_slice(&self.output);
        } else {
            *dst = Some(self.output.clone());
        }
    }
}

const fn fog_cell_to_texel_u8(cell: u8) -> u8 {
    if cell == FogVisibility::Visible as u8 {
        255
    } else if cell == FogVisibility::Explored as u8 {
        128
    } else {
        0
    }
}

/// Converts a deterministic `AngleFx` (`0..65536`) into radians in `[0, TAU)`.
#[must_use]
pub fn angle_fx_to_rad(angle: AngleFx) -> f32 {
    f32::from(angle.to_raw()) * (TAU / 65_536.0)
}

/// Builds a complete [`RenderSnapshot`] from `world`, `viewer_team`, `camera`, `quality`, and overlays.
#[must_use]
pub fn build_render_snapshot(
    world: &SimWorld,
    viewer_team: TeamId,
    camera: Camera2D,
    quality: RenderQuality,
    time_secs: f32,
    overlays: &ClientOverlayData,
) -> RenderSnapshot {
    build_render_snapshot_with_presentation(
        world,
        viewer_team,
        camera,
        quality,
        time_secs,
        overlays,
        None,
    )
}

/// Immutable static map geometry buffers recycled across 60 Hz [`RenderSnapshot`] ticks (`P3CU-007`)
/// via O(1) `Vec` moves, eliminating ~500 KB/tick (~30 MB/s) terrain/elevation/road/material/prop
/// cloning and rebuilding during simulation stepping while preserving 100% `rw-render` compatibility.
#[derive(Default)]
pub(crate) struct StaticMapBuffers {
    pub map_content_hash: [u8; 32],
    pub map_width: u32,
    pub map_height: u32,
    pub tile_size: f32,
    pub terrain: Vec<TerrainKind>,
    pub elevation: Vec<u8>,
    pub road_mask: Vec<u8>,
    pub visual_material: Vec<u8>,
    pub props: Vec<RenderMapProp>,
}

/// Computes a BLAKE3 content hash covering all static map buffers copied into a
/// [`RenderSnapshot`] (`width`, `height`, `tile_size`, `tiles`, `elevation`, `road_mask`,
/// `visual_material`, and `props`) so buffer reuse is keyed on immutable visual map identity
/// for static map buffer reuse validation.
#[must_use]
pub(crate) fn static_map_content_hash(map: &rw_sim::MapData) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"rw-client-static-map-v1");
    hasher.update(&map.width.to_le_bytes());
    hasher.update(&map.height.to_le_bytes());
    hasher.update(&map.tile_size.to_raw().to_le_bytes());
    hasher.update(&map.content_hash());
    hasher.update(
        &u64::try_from(map.road_mask.len())
            .unwrap_or(u64::MAX)
            .to_le_bytes(),
    );
    hasher.update(&map.road_mask);
    hasher.update(
        &u64::try_from(map.visual_material.len())
            .unwrap_or(u64::MAX)
            .to_le_bytes(),
    );
    hasher.update(&map.visual_material);
    hasher.update(
        &u64::try_from(map.props.len())
            .unwrap_or(u64::MAX)
            .to_le_bytes(),
    );
    for prop in &map.props {
        hasher.update(&prop.tile.x.to_le_bytes());
        hasher.update(&prop.tile.y.to_le_bytes());
        hasher.update(&[
            prop.offset_x_q8.cast_unsigned(),
            prop.offset_y_q8.cast_unsigned(),
            prop.scale_pct,
            prop.variant,
            map_prop_kind_discriminant(prop.kind),
        ]);
    }
    *hasher.finalize().as_bytes()
}

impl StaticMapBuffers {
    /// Extracts the 5 static map buffers from `snap` in O(1) (zero allocation / zero memcpy),
    /// tagged with the immutable static-map identity hash they were populated from.
    pub(crate) fn take_from(snap: &mut RenderSnapshot, map_content_hash: [u8; 32]) -> Self {
        Self {
            map_content_hash,
            map_width: snap.map_width,
            map_height: snap.map_height,
            tile_size: snap.tile_size,
            terrain: std::mem::take(&mut snap.terrain),
            elevation: std::mem::take(&mut snap.elevation),
            road_mask: std::mem::take(&mut snap.road_mask),
            visual_material: std::mem::take(&mut snap.visual_material),
            props: std::mem::take(&mut snap.props),
        }
    }

    /// Returns `true` when these recycled buffers match `map`'s immutable content hash,
    /// dimensions, and element counts.
    #[must_use]
    pub(crate) fn matches_map(
        &self,
        map: &rw_sim::MapData,
        tile_size: f32,
        target_map_hash: [u8; 32],
    ) -> bool {
        self.map_content_hash == target_map_hash
            && self.map_width == u32::from(map.width)
            && self.map_height == u32::from(map.height)
            && (self.tile_size - tile_size).abs() <= f32::EPSILON
            && self.terrain.len() == map.tiles.len()
            && self.elevation.len() == map.elevation.len()
            && self.road_mask.len() == map.road_mask.len()
            && self.visual_material.len() == map.visual_material.len()
            && self.props.len() == map.props.len()
            && !self.terrain.is_empty()
    }
}

/// Copies all dynamic fields from `src` into `dst` while keeping `dst`'s already-populated static
/// map buffers intact only when `same_map` is `true` and dimensions/lengths match (`P3CU-007`,
/// static map identity check).
pub(crate) fn clone_snapshot_reusing_static(
    src: &RenderSnapshot,
    dst: &mut RenderSnapshot,
    same_map: bool,
) {
    let same_static = same_map
        && dst.map_width == src.map_width
        && dst.map_height == src.map_height
        && (dst.tile_size - src.tile_size).abs() <= f32::EPSILON
        && dst.terrain.len() == src.terrain.len()
        && dst.elevation.len() == src.elevation.len()
        && dst.road_mask.len() == src.road_mask.len()
        && dst.visual_material.len() == src.visual_material.len()
        && dst.props.len() == src.props.len()
        && !dst.terrain.is_empty();
    if !same_static {
        *dst = src.clone();
        return;
    }
    dst.tick = src.tick;
    dst.time_secs = src.time_secs;
    dst.biome = src.biome;
    dst.quality = src.quality;
    dst.camera = src.camera;
    dst.dpi_scale = src.dpi_scale;
    dst.trees.clone_from(&src.trees);
    dst.units.clone_from(&src.units);
    dst.projectiles.clone_from(&src.projectiles);
    dst.beams.clone_from(&src.beams);
    dst.work_beams.clone_from(&src.work_beams);
    dst.flame_streams.clone_from(&src.flame_streams);
    dst.shields.clone_from(&src.shields);
    dst.wrecks.clone_from(&src.wrecks);
    dst.explosions.clone_from(&src.explosions);
    dst.order_ripples.clone_from(&src.order_ripples);
    dst.muzzle_flashes.clone_from(&src.muzzle_flashes);
    dst.water_wakes.clone_from(&src.water_wakes);
    dst.fog.clone_from(&src.fog);
    dst.fog_smooth.clone_from(&src.fog_smooth);
    dst.fog_ghosts.clone_from(&src.fog_ghosts);
    dst.radar_blips.clone_from(&src.radar_blips);
    dst.ghost_routes.clone_from(&src.ghost_routes);
    dst.threat_zones.clone_from(&src.threat_zones);
    dst.range_rings.clone_from(&src.range_rings);
    dst.rally_lines.clone_from(&src.rally_lines);
    dst.waypoint_chains.clone_from(&src.waypoint_chains);
    dst.formation_preview.clone_from(&src.formation_preview);
    dst.selection_box = src.selection_box;
    dst.always_show_hp_bars = src.always_show_hp_bars;
    dst.show_unit_waypoints = src.show_unit_waypoints;
}

/// Builds a [`RenderSnapshot`] while also updating local [`ViewerPresentation`] transport
/// occupancy (`D20`) and consulting prior-draw projectile visibility (`V13`).
#[must_use]
pub fn build_render_snapshot_with_presentation(
    world: &SimWorld,
    viewer_team: TeamId,
    camera: Camera2D,
    quality: RenderQuality,
    time_secs: f32,
    overlays: &ClientOverlayData,
    presentation: Option<&mut ViewerPresentation>,
) -> RenderSnapshot {
    let sim_snap = world.snapshot();
    build_render_snapshot_from_world_snap_with_presentation(
        world,
        &sim_snap,
        world.registry(),
        viewer_team,
        camera,
        quality,
        time_secs,
        overlays,
        presentation,
    )
}

/// Zero-copy static-map variant of [`build_render_snapshot_with_presentation`] used on the 60 Hz
/// [`crate::match_runner::MatchRunner`] tick path (`P3CU-007`). Moves `recycled_static` directly
/// into the returned [`RenderSnapshot`] with zero terrain/prop cloning only when `same_map` is
/// `true` and `recycled_static.map_content_hash == target_map_hash`.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_render_snapshot_reusing_static(
    world: &SimWorld,
    viewer_team: TeamId,
    camera: Camera2D,
    quality: RenderQuality,
    time_secs: f32,
    overlays: &ClientOverlayData,
    presentation: Option<&mut ViewerPresentation>,
    recycled_static: StaticMapBuffers,
    target_map_hash: [u8; 32],
    same_map: bool,
) -> RenderSnapshot {
    let sim_snap = world.snapshot();
    build_render_snapshot_from_world_snap_inner(
        world,
        &sim_snap,
        world.registry(),
        viewer_team,
        camera,
        quality,
        time_secs,
        overlays,
        presentation,
        same_map.then_some((recycled_static, target_map_hash)),
    )
}

/// Payload carriers and strategic interceptors can originate outside the weapon
/// registry. Resolve their source before considering an ordinary weapon handle.
fn projectile_weapon<'a>(
    world: &rw_sim::SimWorld,
    registry: &'a rw_types::BakedRegistry,
    shot: &rw_sim::ProjectileSnapshot,
) -> Option<&'a rw_types::WeaponProto> {
    if world
        .projectiles()
        .get(shot.id)
        .is_some_and(|p| p.spawn_unit_on_impact.is_some())
    {
        return None;
    }
    let weapon = registry
        .weapon(shot.weapon_id)
        .filter(|weapon| weapon.kind == shot.kind);
    if shot.kind == ProjectileKind::AntiNuke && weapon.is_none() {
        return registry.weapons.iter().find(|w| w.kind == shot.kind);
    }
    weapon
}

/// Lower-level builder accepting an already-captured [`WorldRenderSnapshot`].
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn build_render_snapshot_from_world_snap(
    world: &SimWorld,
    sim_snap: &WorldRenderSnapshot,
    registry: &BakedRegistry,
    viewer_team: TeamId,
    camera: Camera2D,
    quality: RenderQuality,
    time_secs: f32,
    overlays: &ClientOverlayData,
) -> RenderSnapshot {
    build_render_snapshot_from_world_snap_with_presentation(
        world,
        sim_snap,
        registry,
        viewer_team,
        camera,
        quality,
        time_secs,
        overlays,
        None,
    )
}

/// Lower-level builder accepting an already-captured [`WorldRenderSnapshot`] and optional
/// local [`ViewerPresentation`] state (`D20`, `V13`).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn build_render_snapshot_from_world_snap_with_presentation(
    world: &SimWorld,
    sim_snap: &WorldRenderSnapshot,
    registry: &BakedRegistry,
    viewer_team: TeamId,
    camera: Camera2D,
    quality: RenderQuality,
    time_secs: f32,
    overlays: &ClientOverlayData,
    presentation: Option<&mut ViewerPresentation>,
) -> RenderSnapshot {
    build_render_snapshot_from_world_snap_inner(
        world,
        sim_snap,
        registry,
        viewer_team,
        camera,
        quality,
        time_secs,
        overlays,
        presentation,
        None,
    )
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn build_render_snapshot_from_world_snap_inner(
    world: &SimWorld,
    sim_snap: &WorldRenderSnapshot,
    registry: &BakedRegistry,
    viewer_team: TeamId,
    camera: Camera2D,
    quality: RenderQuality,
    time_secs: f32,
    overlays: &ClientOverlayData,
    mut presentation: Option<&mut ViewerPresentation>,
    recycled_static: Option<(StaticMapBuffers, [u8; 32])>,
) -> RenderSnapshot {
    if let Some(pres) = presentation.as_deref_mut() {
        pres.transports.clear();
    }
    let map = world.map();
    let tile_size = sim_snap.tile_size.to_f32().max(0.25);
    let sim_explicit_reveal =
        !overlays.suppress_sim_reveal_all && world.fog().is_explicit_reveal_all(viewer_team);
    let is_omni = overlays.reveal_all_fog || sim_explicit_reveal;
    let shroud_disabled = is_omni || world.config().effective_fog_mode() == FogMode::None;
    let fog_active = !shroud_disabled;
    let isolated_player = (!world.shares_fog_with_allies() && !is_omni)
        .then_some(overlays.viewer_player)
        .flatten();
    let sanitized_fog_snap: Option<rw_sim::TeamFogSnapshot> =
        if fog_active && overlays.suppress_sim_reveal_all {
            sim_snap
                .fog
                .iter()
                .find(|f| f.team == viewer_team)
                .map(|tf| {
                    let mut copy = tf.clone();
                    copy.explicit_reveal_all = false;
                    copy.reveal_all = false;
                    copy
                })
        } else {
            None
        };
    let viewer_fog_snap = sanitized_fog_snap.as_ref();
    let terrain_revealed = world.fog().is_terrain_revealed();

    let tile_fog_state = |tile: TilePos| -> FogState {
        if shroud_disabled {
            FogState::Visible
        } else if let Some(vp) = isolated_player {
            world.player_fog_tile_state(vp, tile)
        } else if let Some(tf) = viewer_fog_snap {
            let Some(idx) = map_tile_bit_index(map, tile) else {
                return FogState::Unexplored;
            };
            if fog_snap_bit(&tf.visible, idx) {
                FogState::Visible
            } else if terrain_revealed || fog_snap_bit(&tf.explored, idx) {
                FogState::Explored
            } else {
                FogState::Unexplored
            }
        } else {
            world.fog().tile_state(viewer_team, tile)
        }
    };

    let unit_vis_for = |uid: UnitId,
                        u_team: TeamId,
                        u_owner: PlayerId,
                        u_pos: Vec2Fx,
                        is_stealth: bool,
                        is_submerged: bool|
     -> UnitVisibility {
        if is_omni {
            return UnitVisibility::Visible;
        }
        if let Some(vp) = isolated_player {
            if u_owner == vp {
                return UnitVisibility::Visible;
            }
            if world.unit(uid).is_some() {
                return if overlays.suppress_sim_reveal_all {
                    world.unit_visibility_for_player_ignoring_reveal_all(vp, uid)
                } else {
                    world.unit_visibility_for_player(vp, uid)
                };
            }
        } else if u_team == viewer_team {
            return UnitVisibility::Visible;
        }
        if overlays.suppress_sim_reveal_all {
            if world.unit(uid).is_some() {
                world.unit_visibility_ignoring_reveal_all(viewer_team, uid)
            } else if let Some(tf) = viewer_fog_snap {
                unit_visibility_from_fog_snap(map, tf, u_pos, is_stealth, is_submerged)
            } else {
                world.unit_visibility_ignoring_reveal_all(viewer_team, uid)
            }
        } else {
            world.unit_visibility(viewer_team, uid)
        }
    };

    let mut units = Vec::with_capacity(sim_snap.units.len());
    let mut shields = Vec::new();
    let mut work_beams = Vec::new();
    let mut radar_blips = Vec::new();
    let mut rally_lines = Vec::new();
    let mut waypoint_chains = overlays.waypoint_chains.clone();

    let mut fog_ghosts = Vec::new();
    if !shroud_disabled {
        let remembered_from_snap = sim_snap
            .fog
            .iter()
            .find(|f| f.team == viewer_team)
            .map(|f| f.remembered_structures.as_slice());
        let mut push_ghost = |r: &rw_sim::RememberedStructure| {
            if tile_fog_state(r.tile) != FogState::Explored {
                return;
            }
            let proto = registry.unit(r.unit_type);
            let code_name = proto.map_or_else(String::new, |p| p.code_name.clone());
            let radius = proto.map_or_else(
                || (f32::from(r.footprint_tiles.max(1)) * 0.5).clamp(0.45, 2.2),
                |p| p.radius.to_f32().max(0.25),
            );
            fog_ghosts.push(RenderFogGhost {
                unit_type: r.unit_type,
                code_name,
                team: r.team,
                pos: [r.world_pos.x.to_f32(), r.world_pos.y.to_f32()],
                radius,
                is_complete: r.is_complete,
            });
        };
        if let Some(rem) = remembered_from_snap {
            for r in rem {
                push_ghost(r);
            }
        } else {
            for r in world.fog().remembered_structures(viewer_team) {
                push_ghost(r);
            }
        }
    }

    for u in &sim_snap.units {
        let vis = unit_vis_for(u.id, u.team, u.owner, u.pos, u.is_stealth, u.is_submerged);

        let pos = [u.pos.x.to_f32(), u.pos.y.to_f32()];
        let accent = owner_rgba8_for_config(world.config(), u.owner, u.team);

        match vis {
            UnitVisibility::Hidden => continue,
            UnitVisibility::RadarBlip => {
                // Under active Fog of War, render enemy radar signatures in a neutral unidentified
                // amber accent so 3+ team FFA matches never leak exact enemy team identity!
                let blip_color = if fog_active && u.team != viewer_team {
                    CYBERPUNK_HUD.accent_amber
                } else {
                    accent
                };
                radar_blips.push(RenderRadarBlip {
                    pos,
                    team: u.team,
                    domain: u.move_domain,
                    pulse_phase: (time_secs * 1.4
                        + f32::from(u16::try_from(u.id.index & 0xFFFF).unwrap_or(0)) * 0.13)
                        .fract(),
                    color: blip_color,
                });
                continue;
            }
            UnitVisibility::Visible => {}
        }

        let live = world.unit(u.id);
        let profile = world.unit_profile(u.unit_type);
        let is_own_or_omni = is_omni
            || if let Some(vp) = isolated_player {
                u.owner == vp
            } else {
                u.team == viewer_team
            };

        let proto = registry.unit(u.unit_type);
        let (
            chassis_shape,
            strategic_icon,
            trail_style,
            primary_color,
            secondary_color,
            radius,
            tier,
        ) = if let Some(p) = proto {
            let shape = infer_chassis_shape(p, profile.role);
            let tier = if p.cost_credits >= 8_000 {
                4
            } else if p.cost_credits >= 2_500 {
                3
            } else if p.cost_credits >= 900 {
                2
            } else {
                1
            };
            (
                shape,
                p.visual.strategic_icon,
                p.visual.trail_style,
                p.visual.primary_gunmetal,
                p.visual.secondary_plate,
                p.radius.to_f32().max(0.25),
                tier,
            )
        } else {
            (
                if u.is_structure {
                    ChassisShape::Factory
                } else {
                    ChassisShape::Tank
                },
                if u.is_structure {
                    StrategicIcon::Factory
                } else {
                    StrategicIcon::Tank
                },
                TrailStyle::None,
                Rgba8::from_rgb(0x1E, 0x26, 0x36),
                Rgba8::from_rgb(0x31, 0x3E, 0x56),
                0.85,
                1,
            )
        };

        let code_name = proto.map_or("", |p| p.code_name.as_str());
        let is_walker = !profile.is_structure
            && proto
                .is_some_and(|p| p.visual.silhouette == rw_types::ChassisSilhouette::WalkerMech);
        let rotor_blades = match chassis_shape {
            ChassisShape::Transport if u.move_domain == MoveDomain::Air => 2,
            ChassisShape::Gunship if u.move_domain == MoveDomain::Air => 1,
            _ => 0,
        };

        let heading = angle_fx_to_rad(u.heading);
        let cos_h = heading.cos();
        let sin_h = heading.sin();

        let mut sockets = Vec::new();
        if let Some(state) = live {
            let max_slots = u
                .modular_slots
                .len()
                .min(state.modular_slot_work.len())
                .min(state.modular_slot_children.len())
                .min(usize::from(profile.max_module_slots));
            for (index, _) in (0u8..).zip(&state.attachments).take(max_slots) {
                let i = usize::from(index);
                let center = state.modular_slot_world_pos(i);
                if !is_own_or_omni {
                    let socket_visible = if let Some(tf) = viewer_fog_snap {
                        unit_visibility_from_fog_snap(map, tf, center, u.is_stealth, u.is_submerged)
                            == UnitVisibility::Visible
                    } else if fog_active {
                        tile_fog_state(map.world_to_tile(center)) == FogState::Visible
                    } else {
                        true
                    };
                    if !socket_visible {
                        continue;
                    }
                }
                let slot = &u.modular_slots[i];
                let dx = center.x.to_f32() - pos[0];
                let dy = center.y.to_f32() - pos[1];
                let completion = if state.modular_slot_work[i].completed {
                    1.0
                } else {
                    f32::from_bits(state.modular_slot_children[i].build_fraction_bits)
                        .clamp(0.0, 1.0)
                };
                #[allow(clippy::cast_precision_loss)]
                let condition =
                    (state.module_health(i) / slot.max_hp.max(1) as f32).clamp(0.0, 1.0);
                sockets.push(rw_render::RenderSocket {
                    index,
                    offset: [dx * cos_h + dy * sin_h, -dx * sin_h + dy * cos_h],
                    bearing: angle_fx_to_rad(rw_sim::modular_spider_attachment_idle_dir(i)),
                    kind: slot.kind,
                    completion,
                    condition,
                    selected: is_own_or_omni && overlays.selected_socket == Some((u.id, index)),
                });
            }
        }
        let turrets: Vec<RenderTurret> = u
            .turrets
            .iter()
            .enumerate()
            .filter(|(idx, _)| {
                live.and_then(|st| st.turrets.get(*idx))
                    .and_then(|mount| mount.attachment)
                    .is_none_or(|slot| sockets.iter().any(|s| s.index == slot))
            })
            .map(|(t_idx, t)| {
                let dx = t.world_pos.x.to_f32() - pos[0];
                let dy = t.world_pos.y.to_f32() - pos[1];
                // Inverse rotate into unit-local offset
                let local_x = dx * cos_h + dy * sin_h;
                let local_y = -dx * sin_h + dy * cos_h;
                let recoil_pct =
                    f32::from(u.turret_recoil_pct.get(t_idx).copied().unwrap_or(0)) / 100.0;
                let recoil = recoil_pct.max(t.recoil_offset.to_f32()).clamp(0.0, 1.0);
                let muzzle_style = registry
                    .weapon(t.weapon_id)
                    .map_or(MuzzleFlashStyle::Cannon, muzzle_style_from_weapon);
                RenderTurret {
                    offset: [local_x, local_y],
                    angle: angle_fx_to_rad(t.world_angle),
                    barrel_length: (radius * 1.15).clamp(0.65, 1.6),
                    barrel_width: (radius * 0.16).clamp(0.10, 0.22),
                    barrel_count: if tier >= 3 { 2 } else { 1 },
                    recoil,
                    muzzle_flash: if recoil > 0.58 {
                        ((recoil - 0.58) / 0.42).clamp(0.0, 1.0)
                    } else {
                        0.0
                    },
                    muzzle_style,
                    accent_color: accent,
                }
            })
            .collect();

        #[allow(clippy::cast_precision_loss)]
        let hp_frac = if u.max_hp > 0 {
            (u.hp.max(0) as f32 / u.max_hp as f32).clamp(0.0, 1.0)
        } else {
            1.0
        };
        #[allow(clippy::cast_precision_loss)]
        let shield_frac = if u.max_shield > 0 {
            (u.shield.max(0) as f32 / u.max_shield as f32).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let build_frac = f32::from(u.build_progress_pct) / 100.0;
        let alt_from_q8 = f32::from(u.altitude_q8) / 96.0;
        let altitude = u.altitude.to_f32().max(alt_from_q8);
        let lifted_pos = [pos[0], pos[1] - altitude * 0.35];

        if u.shield > 0 || u.shield_hit_flash_pct > 0 {
            shields.push(RenderShield {
                unit_id: Some(u.id),
                pos: lifted_pos,
                radius: radius * 1.45,
                strength_frac: shield_frac.max(0.15),
                hit_flash: f32::from(u.shield_hit_flash_pct) / 100.0,
                hit_angle: angle_fx_to_rad(u.shield_hit_angle),
                color: CYBERPUNK_HUD.shield_cyan,
            });
        }

        if let Some(target) = u.work_beam_target {
            let wb_kind = match u.work_beam_kind {
                work_beam_kind::BUILD => Some(WorkBeamKind::Build),
                work_beam_kind::REPAIR => Some(WorkBeamKind::Repair),
                work_beam_kind::RECLAIM => Some(WorkBeamKind::Reclaim),
                _ => None,
            };
            let target_tile_visible = is_own_or_omni
                || !fog_active
                || tile_fog_state(map.world_to_tile(target)) == FogState::Visible;
            // P2CU-005 & P2CU-073: Resolve the repaired/worked target unit in O(1) via live state
            // so visible enemy repair beams NEVER leak cloaked (`is_stealth`) enemy unit positions
            // or altitudes, and avoid O(B * U) scans over `sim_snap.units`.
            let direct_target_id = live.and_then(|live_u| {
                live_u.sticky_repair_target.or(match live_u.order {
                    UnitOrder::Repair { target }
                    | UnitOrder::Build { target }
                    | UnitOrder::Guard { target }
                    | UnitOrder::Reclaim {
                        target:
                            Some(
                                rw_sim::ReclaimTarget::Structure(target)
                                | rw_sim::ReclaimTarget::Deposit(target),
                            ),
                        ..
                    } => Some(target),
                    _ => None,
                })
            });
            let direct_target_unit = direct_target_id.and_then(|tid| world.unit(tid));
            let target_stealth_hidden = if is_own_or_omni {
                false
            } else if let Some(tu) = direct_target_unit {
                tu.is_stealth
                    && unit_vis_for(tu.id, tu.team, tu.owner, tu.pos, true, tu.is_submerged)
                        != UnitVisibility::Visible
            } else {
                // Fallback for synthetic/snap-only states without `sticky_repair_target`:
                // ensure no cloaked hidden enemy sits at the beam endpoint.
                sim_snap.units.iter().any(|other| {
                    other.is_stealth
                        && other.team != viewer_team
                        && (other.pos.x.to_f32() - target.x.to_f32())
                            .hypot(other.pos.y.to_f32() - target.y.to_f32())
                            <= 0.45
                        && unit_vis_for(
                            other.id,
                            other.team,
                            other.owner,
                            other.pos,
                            true,
                            other.is_submerged,
                        ) != UnitVisibility::Visible
                })
            };

            if let Some(kind) = wb_kind
                && target_tile_visible
                && !target_stealth_hidden
            {
                let mut end_pos = [target.x.to_f32(), target.y.to_f32()];
                // Lift endpoint only for visible airborne targets (never hidden/cloaked units!).
                if let Some(tu) = direct_target_unit {
                    let tu_visible = is_own_or_omni
                        || unit_vis_for(
                            tu.id,
                            tu.team,
                            tu.owner,
                            tu.pos,
                            tu.is_stealth,
                            tu.is_submerged,
                        ) == UnitVisibility::Visible;
                    if tu_visible {
                        let tu_alt = world
                            .unit_profile(tu.unit_type)
                            .rendered_altitude(tu.altitude)
                            .to_f32();
                        if tu_alt > 0.05 {
                            end_pos[1] -= tu_alt * 0.35;
                        }
                    }
                }
                let beam_start = if let Some(live_u) = live {
                    let tool_origin = world.work_tool_origin_xyz_px(live_u);
                    let offset_east = tool_origin.0 / 20.0 - live_u.pos.x.to_f32();
                    let offset_south = tool_origin.1 / 20.0 - live_u.pos.y.to_f32();
                    #[allow(clippy::cast_possible_truncation)]
                    let tool_alt_fx = Fixed::from_raw(((tool_origin.2 / 20.0) * 65_536.0) as i32);
                    let tool_alt = profile
                        .rendered_altitude(tool_alt_fx)
                        .to_f32()
                        .max(altitude);
                    [
                        pos[0] + offset_east,
                        pos[1] + offset_south - tool_alt * 0.35,
                    ]
                } else {
                    lifted_pos
                };
                if let Some(strands) = live
                    .and_then(|live_u| live_u.repair_beam_strands.as_deref())
                    .filter(|s| s.tracked_target.is_some())
                {
                    for strand in &strands.strands {
                        work_beams.push(RenderWorkBeam {
                            start: beam_start,
                            end: [
                                end_pos[0] + strand.current_x_px / 20.0,
                                end_pos[1] + strand.current_y_px / 20.0,
                            ],
                            kind,
                            intensity: 1.0,
                        });
                    }
                } else {
                    work_beams.push(RenderWorkBeam {
                        start: beam_start,
                        end: end_pos,
                        kind,
                        intensity: 1.0,
                    });
                }
            }
        }

        let speed = if u.is_moving {
            u.vel.x.to_f32().hypot(u.vel.y.to_f32()).max(1.2)
        } else {
            0.0
        };
        if let Some(pres) = presentation.as_deref_mut()
            && is_own_or_omni
            && let Some(st) = live
        {
            let cap = profile.transport_capacity;
            if cap > 0 {
                let used = occupied_slots(world, st);
                pres.transports.insert(
                    u.id,
                    TransportOccupancy {
                        used,
                        capacity: cap,
                    },
                );
            }
        }
        // Stock policy (`V07`, `showVisibleProductionProgress = true`): emit only active
        // production/upgrade fraction for directly visible completed producers while keeping
        // queue contents, future items, stockpiles, and capacitors owner/omni-only.
        let production_progress = live
            .filter(|st| !st.under_construction)
            .and_then(|st| {
                if let Some(item) = st.production_queue.first()
                    && item.total_ticks > 0
                {
                    #[allow(clippy::cast_precision_loss)]
                    return Some(
                        (item.progress_ticks as f32 / item.total_ticks as f32).clamp(0.02, 1.0),
                    );
                }
                if let Some(upg) = st.upgrade
                    && upg.total_ticks > 0
                {
                    #[allow(clippy::cast_precision_loss)]
                    return Some(
                        (upg.progress_ticks as f32 / upg.total_ticks as f32).clamp(0.02, 1.0),
                    );
                }
                None
            })
            .unwrap_or(0.0);
        let anti_nuke_build_frac = if is_own_or_omni {
            live.and_then(|st| {
                if st.anti_nuke_build_queue == 0 {
                    return None;
                }
                let build_ticks = profile
                    .anti_nuke_spec
                    .map_or(MODULAR_SPIDER_ANTI_NUKE_SPEC.build_ticks, |s| s.build_ticks)
                    .max(1);
                #[allow(clippy::cast_precision_loss)]
                let frac =
                    (st.anti_nuke_build_progress as f32 / build_ticks as f32).clamp(0.02, 1.0);
                Some(frac)
            })
        } else {
            None
        };
        let nuke_build_frac = if is_own_or_omni {
            live.and_then(|st| {
                if st.nuke_build_queue == 0 {
                    return None;
                }
                let build_ticks = profile.nuke_spec.map_or(3_333, |s| s.build_ticks).max(1);
                #[allow(clippy::cast_precision_loss)]
                let frac = (st.nuke_build_progress as f32 / build_ticks as f32).clamp(0.02, 1.0);
                Some(frac)
            })
        } else {
            None
        };
        let laser_capacitor_frac = if is_own_or_omni {
            live.filter(|st| !st.under_construction).and_then(|st| {
                let chassis_ld_active = !profile.laser_defense_only_when_deployed || st.is_deployed;
                if let Some(ld) = chassis_ld_active.then_some(profile.laser_defense).flatten() {
                    if ld.max_energy_micros <= 0 || st.laser_energy_micros >= ld.max_energy_micros {
                        return None;
                    }
                    #[allow(clippy::cast_precision_loss)]
                    let frac = (st.laser_energy_micros.max(0) as f32 / ld.max_energy_micros as f32)
                        .clamp(0.02, 0.98);
                    return Some(frac);
                }
                if st.modular_has_laser && MODULAR_SPIDER_LASER_SPEC.max_energy_micros > 0 {
                    // P2CU-069: Inspect minimum charge ratio across completed LaserDefense slots
                    // so a depleted slot is not masked by another full slot.
                    let max_e = MODULAR_SPIDER_LASER_SPEC.max_energy_micros;
                    let max_slots = st
                        .modular_slots
                        .len()
                        .min(st.modular_slot_work.len())
                        .min(st.modular_slot_children.len())
                        .min(usize::from(profile.max_module_slots));
                    let min_micros = (0..max_slots)
                        .filter(|&i| {
                            st.modular_slot_work[i].completed
                                && st.modular_slots[i].kind == ModularSlotKind::LaserDefense
                        })
                        .map(|i| st.modular_slot_children[i].laser_energy_micros)
                        .min()
                        .unwrap_or(st.laser_energy_micros);
                    if min_micros >= max_e {
                        return None;
                    }
                    #[allow(clippy::cast_precision_loss)]
                    let frac = (min_micros.max(0) as f32 / max_e as f32).clamp(0.02, 0.98);
                    return Some(frac);
                }
                None
            })
        } else {
            None
        };
        let special_charge_frac = if matches!(
            profile.role,
            UnitRole::Extractor { .. } | UnitRole::Fabricator { .. }
        ) {
            0.55 + 0.45 * f32::from(u.extractor_pulse_deg).to_radians().sin().abs()
        } else if chassis_shape == ChassisShape::Factory && production_progress > 0.0 {
            // Completed production factories (`ChassisShape::Factory`, non-fabricator): mirror
            // `production_progress` (`V07`) when actively producing/upgrading.
            production_progress
        } else if !is_own_or_omni {
            // Strictly redact enemy silo charge/stockpile, laser defense capacitor,
            // and weapon energy pool under both Fog of War and FogMode::None (`P2CU-003`)!
            0.0
        } else if profile.role == UnitRole::AntiNuke {
            if let Some(frac) = anti_nuke_build_frac {
                frac
            } else if u.nuke_charge_pct > 0 {
                (f32::from(u.nuke_charge_pct) / 100.0).clamp(0.02, 1.0)
            } else if u.stored_anti_nukes > 0 {
                1.0
            } else {
                0.0
            }
        } else if chassis_shape == ChassisShape::NukeSilo {
            if let Some(frac) = nuke_build_frac.or(anti_nuke_build_frac) {
                frac
            } else if u.nuke_charge_pct > 0 {
                (f32::from(u.nuke_charge_pct) / 100.0).clamp(0.02, 1.0)
            } else if u.stored_nukes > 0 || u.stored_anti_nukes > 0 {
                1.0
            } else {
                0.0
            }
        } else if u.energy_max > Fixed::ZERO {
            // All 9 energy-pool units (`bomber`, `fire_bee`, `missile_airship`, `aa_beam_gunship`,
            // `nautilus`, `plasma_mech`, `heavy_missile_ship`, `flying_mech`, `robot_crab`) + mods.
            if let Some(an_frac) = anti_nuke_build_frac
                && u.energy >= u.energy_max
            {
                an_frac
            } else {
                let raw_ratio = (u.energy.to_f32() / u.energy_max.to_f32()).clamp(0.0, 1.0);
                if u.energy < u.energy_max {
                    raw_ratio.max(0.02)
                } else {
                    raw_ratio
                }
            }
        } else {
            anti_nuke_build_frac.or(laser_capacitor_frac).unwrap_or(0.0)
        };
        let in_water = u.move_domain == MoveDomain::Naval
            || (matches!(u.move_domain, MoveDomain::Hover | MoveDomain::Amphibious)
                && is_map_tile_water(map.width, map.height, &map.tiles, pos, tile_size));

        let selected = overlays.selected_units.contains(&u.id);
        let hovered = overlays.hovered_unit == Some(u.id);
        let control_group = overlays
            .unit_control_groups
            .get(&u.id)
            .copied()
            .filter(|&d| d <= 9);

        if selected
            && is_own_or_omni
            && let Some(unit_state) = live
        {
            if let Some(target_id) = unit_state.rally_target
                && let Some(target_unit) = world.unit(target_id)
                && (is_omni
                    || (isolated_player.is_none() && target_unit.team == viewer_team)
                    || unit_vis_for(
                        target_id,
                        target_unit.team,
                        target_unit.owner,
                        target_unit.pos,
                        target_unit.is_stealth,
                        target_unit.is_submerged,
                    ) == UnitVisibility::Visible)
            {
                rally_lines.push(RenderRallyLine {
                    from: pos,
                    to: [target_unit.pos.x.to_f32(), target_unit.pos.y.to_f32()],
                    color: CYBERPUNK_HUD.accent_acid,
                });
            } else if let Some((rally, rally_mode)) = unit_state.rally_point {
                let rally_color = match rally_mode {
                    RallyMode::Move => CYBERPUNK_HUD.accent_cyan,
                    RallyMode::AttackMove => CYBERPUNK_HUD.accent_magenta,
                    RallyMode::Patrol => CYBERPUNK_HUD.accent_amber,
                };
                rally_lines.push(RenderRallyLine {
                    from: pos,
                    to: [rally.x.to_f32(), rally.y.to_f32()],
                    color: rally_color,
                });
            }
        }

        // Render connected Shift-queued waypoint chains directly from deterministic sim state
        // for selected friendly/omni units when client-side custom chains were not supplied.
        if selected
            && is_own_or_omni
            && overlays.waypoint_chains.is_empty()
            && !u.queued_waypoints.is_empty()
        {
            let mut points = Vec::with_capacity(u.queued_waypoints.len() + 1);
            points.push(pos);
            for wp in &u.queued_waypoints {
                points.push([wp.x.to_f32(), wp.y.to_f32()]);
            }
            waypoint_chains.push(RenderWaypointChain {
                points,
                color: CYBERPUNK_HUD.accent_cyan,
                is_attack: false,
                is_patrol: false,
            });
        }

        let bank_angle = (f32::from(u.bank_angle_q8) / 100.0).clamp(-1.0, 1.0);

        let trailing_hp_frac = overlays
            .trailing_hp
            .get(&u.id)
            .copied()
            .filter(|&t| t.is_finite() && t > hp_frac + 0.005);

        units.push(RenderUnit {
            id: u.id,
            code_name: code_name.to_owned(),
            team: u.team,
            pos,
            altitude,
            heading,
            radius,
            tier,
            domain: u.move_domain,
            chassis_shape,
            strategic_icon,
            trail_style,
            primary_color,
            secondary_color,
            accent_color: accent,
            hp_frac,
            trailing_hp_frac,
            shield_frac,
            build_frac,
            selected,
            hovered,
            cloaked: u.is_stealth,
            speed,
            walk_phase_rad: f32::from(u.walk_phase_deg).to_radians(),
            is_walker,
            rotor_angle_rad: f32::from(u.rotor_angle_deg).to_radians(),
            rotor_blades,
            is_submerged: u.is_submerged,
            is_deployed: u.is_deployed,
            afterburner_active: u.afterburner_active,
            special_charge_frac,
            production_progress,
            in_water,
            bank_angle,
            is_structure: u.is_structure,
            control_group,
            sockets,
            turrets,
        });
    }

    let mut projectiles = Vec::with_capacity(sim_snap.projectiles.len());
    let mut beams: Vec<RenderBeam> = Vec::new();
    let mut explosions: Vec<RenderExplosion> = Vec::new();
    let mut flame_streams = Vec::new();
    let mut order_ripples = Vec::new();
    let mut muzzle_flashes = Vec::new();
    let mut water_wakes = Vec::new();

    let is_fx_visible = |pos: Vec2Fx| -> bool {
        !fog_active || tile_fog_state(map.world_to_tile(pos)) == FogState::Visible
    };
    let is_stealth_observable = |actor_team: Option<TeamId>,
                                 actor_stealth: bool,
                                 pos: Vec2Fx|
     -> bool {
        if is_omni || !actor_stealth {
            return true;
        }
        if let Some(vp) = isolated_player {
            // Under isolated per-player fog (`!shares_fog_with_allies`), never auto-reveal an
            // ally's cloaked unit VFX; allow only `vp`'s own stealth unit or tiles actively covered
            // by `vp`'s own stealth detectors (`P3CU-002`).
            let own_stealth_actor = actor_team == Some(viewer_team)
                && world.units().dense_slice().iter().any(|u| {
                    u.owner == vp
                        && u.is_stealth
                        && !u.is_embarked()
                        && (u.pos - pos).length() <= Fixed::from_int(2)
                });
            return own_stealth_actor
                || is_tile_stealth_detected_for_player(world, viewer_team, vp, pos);
        }
        if actor_team == Some(viewer_team) {
            return true;
        }
        if let Some(tf) = viewer_fog_snap {
            is_stealth_fx_observable_in_snap(
                map,
                tf,
                viewer_team,
                is_omni,
                actor_team,
                actor_stealth,
                pos,
            )
        } else {
            is_stealth_fx_observable(world, viewer_team, is_omni, actor_team, actor_stealth, pos)
        }
    };

    for p in &sim_snap.projectiles {
        let wp_opt = projectile_weapon(world, registry, p);
        let is_torpedo_proj = wp_opt.is_some_and(|wp| {
            wp.kind == ProjectileKind::Homing && wp.traits.hits_submerged == Some(true)
        });
        let already_seen = presentation.as_deref().is_some_and(|pres| {
            p.kind == ProjectileKind::Ballistic
                && !is_torpedo_proj
                && pres.has_seen_shell(viewer_team, p.id)
        });
        let proj_visible = if is_omni {
            true
        } else if let Some(vp) = isolated_player {
            if matches!(p.kind, ProjectileKind::Nuke | ProjectileKind::AntiNuke)
                || world.unit(p.source).is_some_and(|s| s.owner == vp)
            {
                true
            } else {
                let source_hidden = (p.source_stealth || p.source_submerged)
                    && world.unit(p.source).map_or_else(
                        || !is_stealth_observable(Some(p.team), p.source_stealth, p.source_pos),
                        |s| {
                            let vis = if overlays.suppress_sim_reveal_all {
                                world.unit_visibility_for_player_ignoring_reveal_all(vp, s.id)
                            } else {
                                world.unit_visibility_for_player(vp, s.id)
                            };
                            vis != UnitVisibility::Visible
                        },
                    );
                !source_hidden
                    && (already_seen
                        || is_fx_visible(p.pos)
                        || (matches!(p.kind, ProjectileKind::Beam | ProjectileKind::InstantHit)
                            && is_fx_visible(p.target_pos)))
            }
        } else if let Some(tf) = viewer_fog_snap {
            rw_sim::is_projectile_visible_in_snapshot_with_seen(
                sim_snap,
                Some(tf),
                viewer_team,
                p,
                already_seen,
            )
        } else {
            world.is_projectile_visible_with_seen(viewer_team, p, false, already_seen)
        };
        if !proj_visible {
            continue;
        }
        let pos = [p.pos.x.to_f32(), p.pos.y.to_f32()];
        let prev_pos = [p.prev_pos.x.to_f32(), p.prev_pos.y.to_f32()];
        let p_color_idx = crate::theme::team_color_index_in_config(world.config(), p.team);
        let fallback_glow = CYBERPUNK_HUD.team_color(p_color_idx);

        let (style, neon_glow, core_color, trail_width, is_torpedo) = if let Some(wp) = wp_opt {
            (
                wp.visual.style,
                wp.visual.neon_glow,
                wp.visual.core_color,
                wp.visual.trail_width.to_f32().clamp(0.08, 0.45),
                is_torpedo_proj,
            )
        } else {
            (
                WeaponVisualStyle::PlasmaBolt,
                fallback_glow,
                Rgba8::from_rgb(0xFF, 0xFF, 0xFF),
                0.16,
                false,
            )
        };

        if matches!(p.kind, ProjectileKind::Beam | ProjectileKind::InstantHit) {
            beams.push(RenderBeam {
                start: prev_pos,
                end: [p.target_pos.x.to_f32(), p.target_pos.y.to_f32()],
                width: trail_width.max(0.18),
                style,
                neon_glow,
                core_color,
                intensity: 0.92,
                is_laser_defense: false,
            });
            continue;
        }

        let dx = pos[0] - prev_pos[0];
        let dy = pos[1] - prev_pos[1];
        let angle = if dx * dx + dy * dy > 1e-8 {
            dy.atan2(dx)
        } else {
            p.vel.y.to_f32().atan2(p.vel.x.to_f32())
        };
        let radius = if p.kind == ProjectileKind::Nuke {
            0.42
        } else {
            0.18
        };
        let arc_height = if style == WeaponVisualStyle::ArtilleryShell {
            let sx = p.source_pos.x.to_f32();
            let sy = p.source_pos.y.to_f32();
            let tx = p.target_pos.x.to_f32();
            let ty = p.target_pos.y.to_f32();
            let total = (tx - sx).hypot(ty - sy).max(0.25);
            let traveled = (pos[0] - sx).hypot(pos[1] - sy);
            let prog = (traveled / total).clamp(0.0, 1.0);
            let parabola = 4.0 * prog * (1.0 - prog);
            (total * 0.16 * parabola).clamp(0.0, 2.2)
        } else {
            0.0
        };
        let age_secs = world.projectiles().get(p.id).map_or(0.15, |lp| {
            #[allow(clippy::cast_precision_loss)]
            let secs = lp.age_ticks() as f32 / 60.0;
            secs.max(0.0)
        });

        projectiles.push(RenderProjectile {
            id: p.id,
            kind: p.kind,
            style,
            pos,
            prev_pos,
            angle,
            radius,
            trail_width,
            neon_glow,
            core_color,
            age_secs,
            arc_height,
            is_torpedo,
        });
    }

    // Wire all deterministic active VisualEffectSnapshot entries exported by `rw-sim`!
    for fx in &sim_snap.active_effects {
        let progress = if fx.max_ticks > 0 {
            (f32::from(fx.age_ticks) / f32::from(fx.max_ticks)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let fade = (1.0 - progress).clamp(0.0, 1.0);
        match &fx.kind {
            VisualEffectKind::MuzzleFlash { pos, angle, style } => {
                let stealth_anchor = fx.actor_pos.unwrap_or(*pos);
                let visible = if fx.actor_stealth
                    && (isolated_player.is_some() || fx.actor_team != Some(viewer_team))
                {
                    is_stealth_observable(fx.actor_team, true, stealth_anchor)
                } else {
                    !fog_active || is_fx_visible(*pos)
                };
                if !visible {
                    continue;
                }
                muzzle_flashes.push(RenderMuzzleFlash {
                    pos: [pos.x.to_f32(), pos.y.to_f32()],
                    angle: angle_fx_to_rad(*angle),
                    style: muzzle_style_from_visual(*style),
                    intensity: fade.max(0.25),
                    scale: 1.0,
                });
            }
            VisualEffectKind::LightningArc { from, to, seed: _ } => {
                let stealth_anchor = fx.actor_pos.unwrap_or(*from);
                let visible = if fx.actor_stealth
                    && (isolated_player.is_some() || fx.actor_team != Some(viewer_team))
                {
                    is_stealth_observable(fx.actor_team, true, stealth_anchor)
                } else {
                    !fog_active || is_fx_visible(*from) || is_fx_visible(*to)
                };
                if !visible {
                    continue;
                }
                beams.push(RenderBeam {
                    start: [from.x.to_f32(), from.y.to_f32()],
                    end: [to.x.to_f32(), to.y.to_f32()],
                    width: 0.24,
                    style: WeaponVisualStyle::IonArc,
                    neon_glow: CYBERPUNK_HUD.accent_cyan,
                    core_color: Rgba8::from_rgb(0xFF, 0xFF, 0xFF),
                    intensity: fade.max(0.30),
                    is_laser_defense: false,
                });
            }
            VisualEffectKind::FlameStream { from, to } => {
                let stealth_anchor = fx.actor_pos.unwrap_or(*from);
                let visible = if fx.actor_stealth
                    && (isolated_player.is_some() || fx.actor_team != Some(viewer_team))
                {
                    is_stealth_observable(fx.actor_team, true, stealth_anchor)
                } else {
                    !fog_active || is_fx_visible(*from) || is_fx_visible(*to)
                };
                if !visible {
                    continue;
                }
                flame_streams.push(RenderFlameStream {
                    start: [from.x.to_f32(), from.y.to_f32()],
                    end: [to.x.to_f32(), to.y.to_f32()],
                    spread: 1.05,
                    intensity: fade.max(0.25),
                    seed: (from.x.to_f32() * 0.7 + to.y.to_f32() * 1.1).abs(),
                });
            }
            VisualEffectKind::BeamFlash {
                from,
                to,
                color,
                width,
            } => {
                let stealth_anchor = fx.actor_pos.unwrap_or(*from);
                let visible = if fx.actor_stealth
                    && (isolated_player.is_some() || fx.actor_team != Some(viewer_team))
                {
                    is_stealth_observable(fx.actor_team, true, stealth_anchor)
                } else {
                    !fog_active || is_fx_visible(*from) || is_fx_visible(*to)
                };
                if !visible {
                    continue;
                }
                let w = width.to_f32().clamp(0.10, 0.55);
                let is_ld = (w <= 0.16 && color.b() >= 200 && color.r() <= 80)
                    || ((w - 0.25).abs() <= 0.02
                        && *color == CYBERPUNK_HUD.accent_cyan
                        && fx.max_ticks == 8);
                beams.push(RenderBeam {
                    start: [from.x.to_f32(), from.y.to_f32()],
                    end: [to.x.to_f32(), to.y.to_f32()],
                    width: w,
                    style: WeaponVisualStyle::LaserBeam,
                    neon_glow: *color,
                    core_color: Rgba8::from_rgb(0xFF, 0xFF, 0xFF),
                    intensity: fade.max(0.25),
                    is_laser_defense: is_ld,
                });
            }
            VisualEffectKind::Explosion { pos, radius, tier } => {
                let stealth_anchor = fx.actor_pos.unwrap_or(*pos);
                let visible = if matches!(tier, ExplosionTier::AntiNukeIntercept) {
                    true
                } else if fx.actor_stealth
                    && (isolated_player.is_some() || fx.actor_team != Some(viewer_team))
                {
                    is_stealth_observable(fx.actor_team, true, stealth_anchor)
                } else {
                    !fog_active || is_fx_visible(*pos)
                };
                if !visible {
                    continue;
                }
                let (kind, primary, core) = match tier {
                    ExplosionTier::Small => (
                        ExplosionKind::Small,
                        CYBERPUNK_HUD.accent_amber,
                        Rgba8::from_rgb(0xFF, 0xFA, 0xE0),
                    ),
                    ExplosionTier::Medium => (
                        ExplosionKind::Medium,
                        CYBERPUNK_HUD.accent_amber,
                        Rgba8::from_rgb(0xFF, 0xFF, 0xFF),
                    ),
                    ExplosionTier::Large => (
                        ExplosionKind::Large,
                        Rgba8::from_rgb(0xFF, 0x5E, 0x1A),
                        Rgba8::from_rgb(0xFF, 0xFA, 0xD0),
                    ),
                    ExplosionTier::Experimental => (
                        ExplosionKind::Experimental,
                        CYBERPUNK_HUD.accent_magenta,
                        Rgba8::from_rgb(0xFF, 0xEA, 0xA0),
                    ),
                    ExplosionTier::Nuke => (
                        ExplosionKind::NukeShockwave,
                        CYBERPUNK_HUD.accent_magenta,
                        CYBERPUNK_HUD.accent_amber,
                    ),
                    ExplosionTier::AntiNukeIntercept => (
                        ExplosionKind::AntiNukeIntercept,
                        CYBERPUNK_HUD.accent_cyan,
                        Rgba8::from_rgb(0xFF, 0xFF, 0xFF),
                    ),
                    ExplosionTier::LaserDeflect => (
                        ExplosionKind::LaserDeflect,
                        CYBERPUNK_HUD.accent_cyan,
                        Rgba8::from_rgb(0xFF, 0xFF, 0xFF),
                    ),
                };
                explosions.push(RenderExplosion {
                    pos: [pos.x.to_f32(), pos.y.to_f32()],
                    radius: radius.to_f32().max(0.6),
                    progress,
                    kind,
                    primary_color: primary,
                    core_color: core,
                });
            }
            VisualEffectKind::WaterWake {
                pos,
                angle,
                is_dive,
            } => {
                let stealth_anchor = fx.actor_pos.unwrap_or(*pos);
                let visible = if fx.actor_stealth
                    && (isolated_player.is_some() || fx.actor_team != Some(viewer_team))
                {
                    is_stealth_observable(fx.actor_team, true, stealth_anchor)
                } else {
                    !fog_active || is_fx_visible(*pos)
                };
                if !visible {
                    continue;
                }
                water_wakes.push(RenderWaterWake {
                    pos: [pos.x.to_f32(), pos.y.to_f32()],
                    angle: angle_fx_to_rad(*angle),
                    is_dive: *is_dive,
                    progress,
                    radius: if *is_dive { 1.4 } else { 1.1 },
                });
            }
            VisualEffectKind::OrderRipple { team, pos, kind } => {
                // Strictly filter by issuing team (or omniscient observer, `P2CU-130`): own clicks
                // into unexplored/dimmed shroud ALWAYS render, while enemy clicks NEVER leak!
                if !is_omni && *team != viewer_team {
                    continue;
                }
                let color = match kind {
                    OrderRippleKind::Move => CYBERPUNK_HUD.accent_cyan,
                    OrderRippleKind::Attack => CYBERPUNK_HUD.alert_danger,
                    OrderRippleKind::SmartFlank => Rgba8::from_rgb(0x00, 0xFF, 0xAA),
                };
                order_ripples.push(RenderOrderRipple {
                    pos: [pos.x.to_f32(), pos.y.to_f32()],
                    radius: 1.65,
                    progress,
                    color,
                });
            }
        }
    }

    let wrecks: Vec<RenderWreck> = sim_snap
        .wrecks
        .iter()
        .filter(|w| !fog_active || is_fx_visible(w.pos))
        .map(|w| {
            let proto = registry.unit(w.unit_type);
            RenderWreck {
                pos: [w.pos.x.to_f32(), w.pos.y.to_f32()],
                heading: angle_fx_to_rad(w.heading),
                radius: proto.map_or(0.85, |p| p.radius.to_f32().max(0.25)),
                chassis_shape: proto.map_or(ChassisShape::Tank, |p| {
                    infer_chassis_shape(p, world.unit_profile(w.unit_type).role)
                }),
                code_name: proto.map(|p| p.code_name.clone()),
                smoke_intensity: 0.55,
            }
        })
        .collect();

    let fog = if shroud_disabled {
        None
    } else if let Some(vp) = isolated_player {
        Some(decode_isolated_player_fog(world, vp, tile_size))
    } else {
        decode_team_fog(sim_snap, viewer_team, tile_size, terrain_revealed)
    };

    let (terrain, elevation, road_mask, visual_material, props) = match recycled_static {
        Some((bufs, expected_hash)) if bufs.matches_map(map, tile_size, expected_hash) => (
            bufs.terrain,
            bufs.elevation,
            bufs.road_mask,
            bufs.visual_material,
            bufs.props,
        ),
        _ => {
            let props: Vec<RenderMapProp> = map
                .props
                .iter()
                .map(|p| {
                    #[allow(clippy::cast_precision_loss)]
                    let wx = (p.tile.x as f32 + 0.5 + f32::from(p.offset_x_q8) / 256.0) * tile_size;
                    #[allow(clippy::cast_precision_loss)]
                    let wy = (p.tile.y as f32 + 0.5 + f32::from(p.offset_y_q8) / 256.0) * tile_size;
                    RenderMapProp {
                        pos: [wx, wy],
                        kind: map_prop_kind_to_render(p.kind),
                        scale: (f32::from(p.scale_pct) / 100.0).clamp(0.4, 2.5),
                        variant: p.variant,
                    }
                })
                .collect();
            (
                map.tiles.clone(),
                map.elevation.clone(),
                map.road_mask.clone(),
                map.visual_material.clone(),
                props,
            )
        }
    };

    let trees: Vec<rw_render::RenderTree> = sim_snap
        .trees
        .iter()
        .filter_map(|t| {
            let fog_state = if fog_active {
                tile_fog_state(map.world_to_tile(t.pos))
            } else {
                FogState::Visible
            };
            if fog_state == FogState::Unexplored {
                return None;
            }
            // P4CU-004: Do not leak live felled-tree updates under `Explored` shroud;
            // show live felled state only when the tile is `Visible`, and otherwise preserve
            // remembered felled state (or intact standing state if never seen felled).
            let (felled, fall_angle_rad) = if fog_state == FogState::Visible {
                (t.felled, f32::from(t.fall_angle_deg).to_radians())
            } else if let Some(&angle_deg) = overlays.remembered_felled_trees.get(&t.id) {
                (true, f32::from(angle_deg).to_radians())
            } else {
                (false, 0.0)
            };
            Some(rw_render::RenderTree {
                // P2CU-013: `TreeSnapshot::pos` is already in world coordinates (no `* tile_size`).
                pos: [t.pos.x.to_f32(), t.pos.y.to_f32()],
                tree_type: t.tree_type,
                sub_type: t.sub_type.unwrap_or(0),
                felled,
                fall_angle_rad,
            })
        })
        .collect();

    // Never recover hidden installations via a stale selection after a vision change.
    let range_rings = collect_overlay_range_rings_for_viewer(
        world,
        registry,
        viewer_team,
        overlays.viewer_player,
        overlays.reveal_all_fog,
        overlays.suppress_sim_reveal_all,
        &overlays.selected_units,
        overlays.build_ghost_range,
    );

    RenderSnapshot {
        tick: sim_snap.tick,
        time_secs,
        biome: sim_snap.biome,
        quality,
        camera,
        dpi_scale: 1.0,
        map_width: u32::from(map.width),
        map_height: u32::from(map.height),
        tile_size,
        terrain,
        elevation,
        road_mask,
        visual_material,
        props,
        trees,
        units,
        projectiles,
        beams,
        work_beams,
        flame_streams,
        shields,
        wrecks,
        explosions,
        order_ripples,
        muzzle_flashes,
        water_wakes,
        fog,
        fog_smooth: None,
        fog_ghosts,
        radar_blips,
        ghost_routes: overlays.ghost_routes.clone(),
        threat_zones: overlays.threat_zones.clone(),
        range_rings,
        rally_lines,
        waypoint_chains,
        formation_preview: overlays.formation_preview.clone(),
        selection_box: overlays.selection_box_world,
        always_show_hp_bars: overlays.always_show_hp_bars,
        show_unit_waypoints: overlays.show_unit_waypoints,
    }
}

const fn map_prop_kind_discriminant(kind: MapPropKind) -> u8 {
    match kind {
        MapPropKind::PineTree => 0,
        MapPropKind::BroadleafTree => 1,
        MapPropKind::PalmTree => 2,
        MapPropKind::DeadTree => 3,
        MapPropKind::Boulder => 4,
        MapPropKind::RockOutcrop => 5,
        MapPropKind::MountainPeak => 6,
        MapPropKind::Crater => 7,
        MapPropKind::RuinWall => 8,
        MapPropKind::ConcreteBunker => 9,
        MapPropKind::BridgePiling => 10,
        MapPropKind::MarshReeds => 11,
        MapPropKind::IceSpire => 12,
        MapPropKind::LavaVent => 13,
        MapPropKind::SnowDrift => 14,
    }
}

const fn map_prop_kind_to_render(kind: MapPropKind) -> RenderPropKind {
    match kind {
        MapPropKind::PineTree => RenderPropKind::PineTree,
        MapPropKind::BroadleafTree => RenderPropKind::BroadleafTree,
        MapPropKind::PalmTree => RenderPropKind::PalmTree,
        MapPropKind::DeadTree => RenderPropKind::DeadTree,
        MapPropKind::Boulder => RenderPropKind::Boulder,
        MapPropKind::RockOutcrop => RenderPropKind::RockOutcrop,
        MapPropKind::MountainPeak => RenderPropKind::MountainPeak,
        MapPropKind::Crater => RenderPropKind::Crater,
        MapPropKind::RuinWall => RenderPropKind::RuinWall,
        MapPropKind::ConcreteBunker => RenderPropKind::ConcreteBunker,
        MapPropKind::BridgePiling => RenderPropKind::BridgePiling,
        MapPropKind::MarshReeds => RenderPropKind::MarshReeds,
        MapPropKind::IceSpire => RenderPropKind::IceSpire,
        MapPropKind::LavaVent => RenderPropKind::LavaVent,
        MapPropKind::SnowDrift => RenderPropKind::SnowDrift,
    }
}

fn muzzle_style_from_weapon(weapon: &rw_types::WeaponProto) -> MuzzleFlashStyle {
    if weapon.traits.ramped_reload_ticks.is_some() {
        return MuzzleFlashStyle::Minigun;
    }
    if weapon.traits.is_flame == Some(true) {
        return MuzzleFlashStyle::Flame;
    }
    muzzle_style_from_visual(weapon.visual.style)
}

fn muzzle_style_from_visual(style: WeaponVisualStyle) -> MuzzleFlashStyle {
    match style {
        WeaponVisualStyle::RailgunSlug => MuzzleFlashStyle::Railgun,
        WeaponVisualStyle::ArtilleryShell => MuzzleFlashStyle::Artillery,
        WeaponVisualStyle::MissilePlume | WeaponVisualStyle::ThermonuclearWarhead => {
            MuzzleFlashStyle::Missile
        }
        WeaponVisualStyle::LaserBeam => MuzzleFlashStyle::Laser,
        WeaponVisualStyle::IonArc => MuzzleFlashStyle::Tesla,
        WeaponVisualStyle::KineticTracer
        | WeaponVisualStyle::FlakBurst
        | WeaponVisualStyle::PlasmaBolt => MuzzleFlashStyle::Cannon,
    }
}

fn is_map_tile_water(
    width: u16,
    height: u16,
    tiles: &[TerrainKind],
    pos: [f32; 2],
    tile_size: f32,
) -> bool {
    let ts = tile_size.max(0.25);
    #[allow(clippy::cast_possible_truncation)]
    let tx = (pos[0] / ts).floor() as i32;
    #[allow(clippy::cast_possible_truncation)]
    let ty = (pos[1] / ts).floor() as i32;
    if tx < 0 || ty < 0 {
        return false;
    }
    let ux = u16::try_from(tx).unwrap_or(u16::MAX);
    let uy = u16::try_from(ty).unwrap_or(u16::MAX);
    if ux >= width || uy >= height {
        return false;
    }
    let idx = usize::from(uy) * usize::from(width) + usize::from(ux);
    let is_water = |k: TerrainKind| {
        matches!(
            k,
            TerrainKind::DeepWater | TerrainKind::ShallowWater | TerrainKind::AcidSwamp
        )
    };
    match tiles.get(idx).copied() {
        Some(k) if is_water(k) => true,
        // P2CU-070: Match `SimWorld::is_water_or_under_bridge_at` for bridges spanning water.
        Some(TerrainKind::Bridge) => {
            let w = usize::from(width);
            let h = usize::from(height);
            let x = usize::from(ux);
            let y = usize::from(uy);
            let neighbors = [
                (x > 0).then(|| y * w + (x - 1)),
                (x + 1 < w).then(|| y * w + (x + 1)),
                (y > 0).then(|| (y - 1) * w + x),
                (y + 1 < h).then(|| (y + 1) * w + x),
            ];
            neighbors
                .into_iter()
                .flatten()
                .any(|n| tiles.get(n).copied().is_some_and(is_water))
        }
        _ => false,
    }
}

fn decode_isolated_player_fog(
    world: &SimWorld,
    viewer_player: PlayerId,
    tile_size: f32,
) -> RenderFogGrid {
    let w = u32::from(world.map().width);
    let h = u32::from(world.map().height);
    let total = (w as usize).saturating_mul(h as usize);
    let mut cells = Vec::with_capacity(total);
    for y in 0..i32::from(world.map().height) {
        for x in 0..i32::from(world.map().width) {
            let cell = match world.player_fog_tile_state(viewer_player, TilePos { x, y }) {
                FogState::Visible => FogVisibility::Visible as u8,
                FogState::Explored => FogVisibility::Explored as u8,
                FogState::Unexplored => FogVisibility::Unexplored as u8,
            };
            cells.push(cell);
        }
    }
    RenderFogGrid {
        width: w,
        height: h,
        cell_size: tile_size,
        cells,
    }
}

fn decode_team_fog(
    sim_snap: &WorldRenderSnapshot,
    viewer_team: TeamId,
    tile_size: f32,
    terrain_revealed: bool,
) -> Option<RenderFogGrid> {
    let tf = sim_snap.fog.iter().find(|f| f.team == viewer_team)?;
    let w = u32::from(sim_snap.map_width);
    let h = u32::from(sim_snap.map_height);
    let total = (w as usize).saturating_mul(h as usize);
    let default_cell = if terrain_revealed {
        FogVisibility::Explored as u8
    } else {
        FogVisibility::Unexplored as u8
    };
    let mut cells = vec![default_cell; total];
    for (idx, slot) in cells.iter_mut().enumerate() {
        let word = idx / 64;
        let bit = 1_u64 << (idx % 64);
        let is_vis = tf.visible.get(word).is_some_and(|w_val| (w_val & bit) != 0);
        if is_vis {
            *slot = FogVisibility::Visible as u8;
        } else if !terrain_revealed
            && tf
                .explored
                .get(word)
                .is_some_and(|w_val| (w_val & bit) != 0)
        {
            *slot = FogVisibility::Explored as u8;
        }
    }
    Some(RenderFogGrid {
        width: w,
        height: h,
        cell_size: tile_size,
        cells,
    })
}

fn infer_chassis_shape(proto: &rw_types::UnitProto, role: UnitRole) -> ChassisShape {
    match role {
        UnitRole::Extractor { .. } => ChassisShape::Extractor,
        UnitRole::NukeSilo | UnitRole::AntiNuke => ChassisShape::NukeSilo,
        UnitRole::Factory | UnitRole::CommandCenter | UnitRole::Fabricator { .. } => {
            ChassisShape::Factory
        }
        UnitRole::Turret | UnitRole::LaserDefense | UnitRole::Radar => ChassisShape::Turret,
        UnitRole::Builder => ChassisShape::Builder,
        UnitRole::Transport if proto.visual.strategic_icon != StrategicIcon::Experimental => {
            ChassisShape::Transport
        }
        _ => ChassisShape::from(proto.visual.silhouette),
    }
}

fn fog_snap_bit(bits: &[u64], idx: usize) -> bool {
    let word = idx / 64;
    let bit = 1_u64 << (idx % 64);
    bits.get(word).is_some_and(|w| (w & bit) != 0)
}

fn map_tile_bit_index(map: &rw_sim::MapData, tile: rw_types::TilePos) -> Option<usize> {
    if tile.x < 0 || tile.y < 0 {
        return None;
    }
    let ux = usize::try_from(tile.x).ok()?;
    let uy = usize::try_from(tile.y).ok()?;
    let w = usize::from(map.width);
    let h = usize::from(map.height);
    if ux >= w || uy >= h {
        return None;
    }
    Some(uy.saturating_mul(w).saturating_add(ux))
}

fn is_stealth_fx_observable_in_snap(
    map: &rw_sim::MapData,
    tf: &rw_sim::TeamFogSnapshot,
    viewer_team: TeamId,
    observer_reveal_all: bool,
    actor_team: Option<TeamId>,
    actor_stealth: bool,
    pos: Vec2Fx,
) -> bool {
    if observer_reveal_all || !actor_stealth || actor_team == Some(viewer_team) {
        return true;
    }
    let tile = map.world_to_tile(pos);
    map_tile_bit_index(map, tile).is_some_and(|idx| fog_snap_bit(&tf.stealth_detect, idx))
}

fn unit_visibility_from_fog_snap(
    map: &rw_sim::MapData,
    tf: &rw_sim::TeamFogSnapshot,
    pos: Vec2Fx,
    is_stealth: bool,
    is_submerged: bool,
) -> UnitVisibility {
    let tile = map.world_to_tile(pos);
    let Some(idx) = map_tile_bit_index(map, tile) else {
        return UnitVisibility::Hidden;
    };
    // Detection alone reveals cloaked units (`V14`), independent of ordinary terrain vision.
    if is_stealth {
        if fog_snap_bit(&tf.stealth_detect, idx) {
            return UnitVisibility::Visible;
        }
        return UnitVisibility::Hidden;
    }
    // Non-stealth units (including submerged submarines, `P05`) are visible in direct sight or FogMode::None.
    if tf.fog_mode == FogMode::None || fog_snap_bit(&tf.visible, idx) {
        UnitVisibility::Visible
    } else if !is_submerged && fog_snap_bit(&tf.radar, idx) {
        UnitVisibility::RadarBlip
    } else {
        UnitVisibility::Hidden
    }
}

fn is_stealth_fx_observable(
    world: &SimWorld,
    viewer_team: TeamId,
    observer_reveal_all: bool,
    actor_team: Option<TeamId>,
    actor_stealth: bool,
    pos: Vec2Fx,
) -> bool {
    if observer_reveal_all || !actor_stealth || actor_team == Some(viewer_team) {
        return true;
    }
    let tile = world.map().world_to_tile(pos);
    world.fog().is_tile_stealth_detected(viewer_team, tile)
}

/// Checks whether world position `pos` falls inside isolated player `vp`'s own stealth-detector
/// coverage (`P3CU-002`), matching `FogOfWar::stamp_isolated_player_observer_full` (`range_to_tiles`
/// + `elevation_tactics`).
pub(crate) fn is_tile_stealth_detected_for_player(
    world: &SimWorld,
    viewer_team: TeamId,
    vp: PlayerId,
    pos: Vec2Fx,
) -> bool {
    if !world.config().elevation_tactics {
        return false;
    }
    let map = world.map();
    let tile = map.world_to_tile(pos);
    if !world.fog().is_tile_stealth_detected(viewer_team, tile) {
        return false;
    }
    let tile_size = map.tile_size;
    if tile_size <= Fixed::ZERO {
        return false;
    }
    world.units().dense_slice().iter().any(|u| {
        if u.owner != vp || u.under_construction || u.is_embarked() {
            return false;
        }
        let range = world.unit_profile(u.unit_type).detects_stealth_range;
        if range <= Fixed::ZERO {
            return false;
        }
        let detect_tiles = if tile_size.to_raw() == Fixed::ONE.to_raw() {
            range.to_int_round().clamp(0, i32::from(u16::MAX))
        } else {
            range
                .saturating_div(tile_size)
                .to_int_round()
                .clamp(0, i32::from(u16::MAX))
        };
        if detect_tiles <= 0 {
            return false;
        }
        let center = map.world_to_tile(u.pos);
        let dx = tile.x - center.x;
        let dy = tile.y - center.y;
        dx.saturating_mul(dx).saturating_add(dy.saturating_mul(dy))
            <= detect_tiles.saturating_mul(detect_tiles)
    })
}

/// Passenger count and occupied capacity can differ for heavy units.
pub(crate) fn occupied_slots(world: &rw_sim::SimWorld, carrier: &rw_sim::UnitState) -> u16 {
    carrier
        .passengers
        .iter()
        .filter_map(|&id| world.unit(id))
        .map(|passenger| {
            world
                .unit_profile(passenger.unit_type)
                .transport_slot_cost
                .max(1)
        })
        .fold(0_u16, u16::saturating_add)
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;
    use crate::adapters::{ModBridge, build_tactical_arena, resolve_unit_type};
    use rw_sim::{ModularSlotAction, SimCommand, unit_ids};
    use rw_types::{BiomeKind, MatchConfig};

    #[test]
    fn combat_chassis_follows_the_loaded_silhouette() {
        let mods =
            ModBridge::load_from_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods"));
        let reg = mods.active_registry();
        let mut proto = reg.unit_by_code_name("heavy_tank").unwrap().clone();
        proto.code_name = "addon:other".into();
        assert_eq!(
            infer_chassis_shape(&proto, UnitRole::Combat),
            ChassisShape::HeavyTank
        );
        proto.code_name = "addon:heavy_tank".into();
        proto.visual.silhouette = rw_types::ChassisSilhouette::TrackedHull;
        assert_eq!(
            infer_chassis_shape(&proto, UnitRole::Combat),
            ChassisShape::Tank
        );
    }

    #[test]
    fn heavy_tank_wrecks_keep_distinct_hulls_through_the_client_bridge() {
        let mods =
            ModBridge::load_from_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods"));
        let reg = mods.active_registry();
        let mut cfg = MatchConfig::default_skirmish(17, "wrecks");
        cfg.set_fog_mode(FogMode::None);
        let mut world = SimWorld::with_world(
            rw_sim::MapData::flat_industrial(24, 24),
            reg.clone(),
            17,
            2,
            cfg,
        );
        let names = ["mammoth_tank", "heavy_tank"];
        for (name, x) in names.into_iter().zip([8, 16]) {
            let ty = reg.unit_by_code_name(name).unwrap().id;
            let unit = world
                .spawn_unit(TeamId(0), ty, Vec2Fx::from_ints(x, 12))
                .unwrap();
            world.step(&[SimCommand::SandboxDestroyUnit { unit }]);
        }
        let scene = build_render_snapshot(
            &world,
            TeamId(0),
            Camera2D::new([12., 12.], 24.),
            RenderQuality::High,
            0.,
            &ClientOverlayData::default(),
        );
        assert_eq!(scene.wrecks.len(), 2);
        assert!(
            scene
                .wrecks
                .iter()
                .all(|w| w.chassis_shape == ChassisShape::HeavyTank)
        );
        let frame = rw_render::prepare_frame(&scene, 400, 160);
        let tiles: Vec<_> = frame
            .instances
            .iter()
            .filter(|i| i.kind() == rw_render::batch::KIND_WRECK)
            .map(rw_render::GpuInstance::subkind)
            .collect();
        let atlas = rw_render::global_unit_atlas();
        assert_eq!(
            tiles,
            names.map(|name| atlas.entry_by_slug(name).unwrap().chassis_tile)
        );
        assert_ne!(tiles[0], tiles[1]);
    }

    #[test]
    fn active_repair_bays_emit_one_beam_each_without_builders() {
        let mods =
            ModBridge::load_from_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods"));
        let reg = mods.active_registry();
        let bay = reg.unit_by_code_name("repair_bay").unwrap().id;
        let tank = reg.unit_by_code_name("heavy_tank").unwrap().id;
        // The bay uses radial reach even though its own build site is rectangular.
        for (bays, dx, dy, damage, active) in [
            (0, 7, 0, 100, 0),
            (1, 7, 0, 100, 1),
            (2, 7, 0, 100, 2),
            (1, 7, 0, 0, 0),
            (1, 10, 0, 100, 1),
            (1, 0, 10, 100, 1),
            (1, 0, 11, 100, 1),
            (1, 13, 0, 100, 0),
            (1, 0, 13, 100, 0),
            (1, 7, 7, 100, 1),
            (1, 8, 8, 100, 1),
            (1, 9, 8, 100, 0),
            (1, 9, 9, 100, 0),
        ] {
            let mut cfg = MatchConfig::default_skirmish(1515, "repair");
            cfg.game_mode = "sandbox".into();
            cfg.set_fog_mode(FogMode::None);
            let mut world = SimWorld::with_world(
                rw_sim::MapData::flat_industrial(48, 48),
                reg.clone(),
                1515,
                2,
                cfg,
            );
            let mut bay_ids = Vec::new();
            for i in 0..bays {
                bay_ids.push(
                    world
                        .spawn_unit(TeamId(0), bay, Vec2Fx::from_ints(16, 22 + 4 * i))
                        .unwrap(),
                );
            }
            let target = world
                .spawn_unit(TeamId(0), tank, Vec2Fx::from_ints(16 + dx, 22 + dy))
                .unwrap();
            let start = world.unit(target).unwrap().max_hp - damage;
            let _ = world.step(&[SimCommand::SandboxSetHealth {
                unit: target,
                hp: start,
                shield: None,
            }]);
            for _ in 1..120 {
                world.step_tick();
            }
            let snap = build_render_snapshot(
                &world,
                TeamId(0),
                Camera2D::new([19.5, 22.0], 32.0),
                RenderQuality::High,
                2.0,
                &ClientOverlayData::default(),
            );
            assert_eq!(world.unit(target).unwrap().hp > start, active > 0);
            let beams = snap
                .work_beams
                .iter()
                .filter(|beam| beam.kind == WorkBeamKind::Repair)
                .collect::<Vec<_>>();
            let expected_ends: Vec<[f32; 2]> = bay_ids
                .iter()
                .filter_map(|&bid| world.unit(bid))
                .filter_map(|u| {
                    let strands = u.repair_beam_strands.as_deref()?;
                    strands.tracked_target?;
                    Some(strands.strands.map(|s| {
                        [
                            f32::from(16 + dx) + s.current_x_px / 20.0,
                            f32::from(22 + dy) + s.current_y_px / 20.0,
                        ]
                    }))
                })
                .flatten()
                .collect();
            assert_eq!(beams.len(), active * rw_sim::REPAIR_BAY_STRAND_COUNT);
            assert_eq!(expected_ends.len(), beams.len());
            for (beam, expected_end) in beams.iter().zip(&expected_ends) {
                assert!((beam.end[0] - expected_end[0]).abs() < 1e-5);
                assert!((beam.end[1] - expected_end[1]).abs() < 1e-5);
                assert!(matches!(beam.start, [16.0, 22.0 | 26.0]));
            }
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn repair_bay_strand_offsets_drive_render_work_beams_with_fog_suppression() {
        let mods =
            ModBridge::load_from_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods"));
        let reg = mods.active_registry();
        let bay_ty = reg.unit_by_code_name("repair_bay").unwrap().id;
        let tank_ty = reg.unit_by_code_name("heavy_tank").unwrap().id;
        let builder_ty = reg.unit_by_code_name("builder").unwrap().id;

        let mut cfg = MatchConfig::default_skirmish(1516, "repair_strands");
        cfg.game_mode = "sandbox".into();
        cfg.set_fog_mode(FogMode::Los);
        let mut world = SimWorld::with_world(
            rw_sim::MapData::flat_industrial(64, 64),
            reg.clone(),
            1516,
            2,
            cfg,
        );

        let bay_id = world
            .spawn_unit(TeamId(0), bay_ty, Vec2Fx::from_ints(16, 22))
            .unwrap();
        let target_id = world
            .spawn_unit(TeamId(0), tank_ty, Vec2Fx::from_ints(20, 22))
            .unwrap();
        let builder_id = world
            .spawn_unit(TeamId(0), builder_ty, Vec2Fx::from_ints(16, 28))
            .unwrap();
        let enemy_bay_id = world
            .spawn_unit(TeamId(1), bay_ty, Vec2Fx::from_ints(52, 52))
            .unwrap();
        let enemy_target_id = world
            .spawn_unit(TeamId(1), tank_ty, Vec2Fx::from_ints(56, 52))
            .unwrap();

        let friendly_damaged_hp = world.unit(target_id).unwrap().max_hp - 150;
        let enemy_damaged_hp = world.unit(enemy_target_id).unwrap().max_hp - 150;
        let _ = world.step(&[
            SimCommand::SandboxSetHealth {
                unit: target_id,
                hp: friendly_damaged_hp,
                shield: None,
            },
            SimCommand::SandboxSetHealth {
                unit: enemy_target_id,
                hp: enemy_damaged_hp,
                shield: None,
            },
        ]);
        for _ in 1..60 {
            world.step_tick();
        }

        // Confirm both Repair Bays are actively engaged with strand state.
        assert!(
            world
                .unit(bay_id)
                .unwrap()
                .repair_beam_strands
                .as_deref()
                .is_some_and(|s| s.tracked_target == Some(target_id))
        );
        assert!(
            world
                .unit(enemy_bay_id)
                .unwrap()
                .repair_beam_strands
                .as_deref()
                .is_some_and(|s| s.tracked_target == Some(enemy_target_id))
        );

        // Also give the non-Repair-Bay builder an active repair beam to verify it still emits 1 beam.
        if let Some(b) = world.unit_mut(builder_id) {
            b.work_beam_target = Some(Vec2Fx::from_ints(20, 22));
            b.work_beam_kind = work_beam_kind::REPAIR;
            assert!(b.repair_beam_strands.is_none());
        }

        let sim_snap = world.snapshot();
        let cam = Camera2D::new([20.0, 22.0], 32.0);
        let before = build_render_snapshot_from_world_snap(
            &world,
            &sim_snap,
            &reg,
            TeamId(0),
            cam,
            RenderQuality::High,
            1.0,
            &ClientOverlayData::default(),
        );
        let before_bay_beams: Vec<&RenderWorkBeam> = before
            .work_beams
            .iter()
            .filter(|b| b.kind == WorkBeamKind::Repair && (b.start[1] - 22.0).abs() < 0.5)
            .collect();
        let before_builder_beams: Vec<&RenderWorkBeam> = before
            .work_beams
            .iter()
            .filter(|b| b.kind == WorkBeamKind::Repair && (b.start[1] - 28.0).abs() < 0.5)
            .collect();
        assert_eq!(before_bay_beams.len(), rw_sim::REPAIR_BAY_STRAND_COUNT);
        assert_eq!(before_builder_beams.len(), 1);
        assert_eq!(before_builder_beams[0].end, [20.0, 22.0]);
        // Shrouded enemy Repair Bay strands must not leak to Team 0.
        assert!(
            before
                .work_beams
                .iter()
                .all(|b| b.start[0] < 40.0 && b.end[0] < 40.0),
            "shrouded enemy repair bay strands must be suppressed by fog"
        );

        // Mutate individual simulated strand offsets on the friendly Repair Bay and verify the
        // exact corresponding RenderWorkBeam endpoints move while untouched strands remain fixed.
        {
            let strands = world
                .unit_mut(bay_id)
                .unwrap()
                .repair_beam_strands
                .as_deref_mut()
                .unwrap();
            strands.strands[0].current_x_px = 12.0;
            strands.strands[0].current_y_px = -8.0;
            strands.strands[3].current_x_px = -6.0;
            strands.strands[3].current_y_px = 14.0;
            strands.strands[5].current_x_px = 4.0;
            strands.strands[5].current_y_px = 10.0;
        }
        let after = build_render_snapshot_from_world_snap(
            &world,
            &sim_snap,
            &reg,
            TeamId(0),
            cam,
            RenderQuality::High,
            1.0,
            &ClientOverlayData::default(),
        );
        let after_bay_beams: Vec<&RenderWorkBeam> = after
            .work_beams
            .iter()
            .filter(|b| b.kind == WorkBeamKind::Repair && (b.start[1] - 22.0).abs() < 0.5)
            .collect();
        assert_eq!(after_bay_beams.len(), rw_sim::REPAIR_BAY_STRAND_COUNT);
        assert!((after_bay_beams[0].end[0] - 20.6).abs() < 1e-5);
        assert!((after_bay_beams[0].end[1] - 21.6).abs() < 1e-5);
        assert!((after_bay_beams[3].end[0] - 19.7).abs() < 1e-5);
        assert!((after_bay_beams[3].end[1] - 22.7).abs() < 1e-5);
        assert!((after_bay_beams[5].end[0] - 20.2).abs() < 1e-5);
        assert!((after_bay_beams[5].end[1] - 22.5).abs() < 1e-5);
        for untouched in [1_usize, 2, 4] {
            assert_eq!(
                after_bay_beams[untouched].end,
                before_bay_beams[untouched].end
            );
        }
        assert!(
            after
                .work_beams
                .iter()
                .all(|b| b.start[0] < 40.0 && b.end[0] < 40.0),
            "fog suppression must remain intact after strand offset updates"
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn w15_range_rings_selected_units_build_ghost_and_visual_flags() {
        let mods_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("mods");
        let mods = ModBridge::load_from_dir(&mods_dir);
        let reg = mods.active_registry();
        let map = build_tactical_arena("ring_arena", "Ring Arena", BiomeKind::NeonRidge, 64, 64, 2);
        let cfg = MatchConfig::default_skirmish(1501, &map.id);
        let mut world = SimWorld::with_world(map.map, std::sync::Arc::clone(&reg), 1501, 2, cfg);

        let tank_ty = resolve_unit_type(&reg, &["heavy_tank", "tank"], unit_ids::HEAVY_TANK);
        let aa_ty = resolve_unit_type(&reg, &["aa_turret_t1", "aa_turret"], unit_ids::AA_TURRET);
        let builder_ty = resolve_unit_type(&reg, &["builder"], unit_ids::BUILDER);
        let ld_ty = resolve_unit_type(
            &reg,
            &["laser_defense_t1", "laser_defense"],
            unit_ids::LASER_DEFENSE,
        );
        let anti_nuke_ty = resolve_unit_type(
            &reg,
            &["anti_nuke_defense", "anti_nuke_launcher", "anti_nuke"],
            unit_ids::ANTI_NUKE,
        );
        let spider_ty = resolve_unit_type(&reg, &["modular_spider"], unit_ids::HEAVY_TANK);

        let tank_id = world
            .spawn_unit(
                TeamId(0),
                tank_ty,
                Vec2Fx::new(Fixed::from_int(14), Fixed::from_int(14)),
            )
            .expect("spawn tank");
        let aa_id = world
            .spawn_unit(
                TeamId(0),
                aa_ty,
                Vec2Fx::new(Fixed::from_int(18), Fixed::from_int(14)),
            )
            .expect("spawn aa");
        let builder_id = world
            .spawn_unit(
                TeamId(0),
                builder_ty,
                Vec2Fx::new(Fixed::from_int(22), Fixed::from_int(14)),
            )
            .expect("spawn builder");
        let ld_id = world
            .spawn_unit(
                TeamId(0),
                ld_ty,
                Vec2Fx::new(Fixed::from_int(26), Fixed::from_int(14)),
            )
            .expect("spawn laser defense");
        let anti_nuke_id = world
            .spawn_unit(
                TeamId(0),
                anti_nuke_ty,
                Vec2Fx::new(Fixed::from_int(30), Fixed::from_int(14)),
            )
            .expect("spawn anti-nuke");
        let spider_id = world
            .spawn_unit(
                TeamId(0),
                spider_ty,
                Vec2Fx::new(Fixed::from_int(34), Fixed::from_int(14)),
            )
            .expect("spawn modular spider");
        let tank_half_hp = world.unit(tank_id).map_or(50, |u| (u.max_hp / 2).max(1));
        let _ = world.step(&[
            SimCommand::SandboxSetHealth {
                unit: tank_id,
                hp: tank_half_hp,
                shield: None,
            },
            SimCommand::SandboxGrantCredits {
                team: TeamId(0),
                delta: 200_000,
            },
            SimCommand::ModularSlotAction {
                team: TeamId(0),
                spider: spider_id,
                slot_index: 0,
                action: ModularSlotAction::Install(ModularSlotKind::LaserDefense),
            },
            SimCommand::ModularSlotAction {
                team: TeamId(0),
                spider: spider_id,
                slot_index: 1,
                action: ModularSlotAction::Install(ModularSlotKind::AntiNuke),
            },
        ]);

        let mut selected = BTreeSet::new();
        selected.insert(tank_id);
        selected.insert(aa_id);
        selected.insert(builder_id);
        selected.insert(ld_id);
        selected.insert(anti_nuke_id);

        let mut trailing_hp = BTreeMap::new();
        trailing_hp.insert(tank_id, 0.85_f32);

        let overlays = ClientOverlayData {
            selected_socket: Some((spider_id, 1)),
            selected_units: selected,
            build_ghost_range: Some((anti_nuke_ty, [40.0, 40.0])),
            always_show_hp_bars: true,
            show_unit_waypoints: false,
            trailing_hp,
            reveal_all_fog: true,
            ..ClientOverlayData::default()
        };

        let snap = build_render_snapshot(
            &world,
            TeamId(0),
            Camera2D::new([25.0, 25.0], 20.0),
            RenderQuality::High,
            1.0,
            &overlays,
        );
        assert!(snap.always_show_hp_bars);
        assert!(!snap.show_unit_waypoints);
        assert!(
            snap.range_rings
                .iter()
                .any(|r| r.kind == RangeRingKind::Attack && (r.pos[0] - 14.0).abs() < 1.0),
            "selected combat unit must emit Attack range ring"
        );
        assert!(
            snap.range_rings
                .iter()
                .any(|r| r.kind == RangeRingKind::AntiAir && (r.pos[0] - 18.0).abs() < 1.0),
            "selected AA turret must emit distinct AntiAir range ring"
        );
        assert!(
            snap.range_rings
                .iter()
                .any(|r| r.kind == RangeRingKind::BuildRepair && (r.pos[0] - 22.0).abs() < 1.0),
            "selected builder must emit BuildRepair nanoRange ring"
        );
        assert!(
            snap.range_rings
                .iter()
                .any(|r| r.kind == RangeRingKind::LaserDefense && (r.pos[0] - 26.0).abs() < 1.0),
            "selected laser defense must emit LaserDefense ring"
        );
        assert!(
            snap.range_rings.iter().any(|r| {
                r.kind == RangeRingKind::AntiNuke
                    && r.dashed
                    && (r.radius_tiles - 50.0).abs() < 1.0
                    && (r.pos[0] - 30.0).abs() < 1.0
            }),
            "selected anti-nuke must emit dashed 50t AntiNuke ring"
        );
        assert!(
            snap.range_rings.iter().any(|r| {
                r.kind == RangeRingKind::AntiNuke
                    && r.dashed
                    && (r.pos[0] - 40.0).abs() < 1e-4
                    && (r.pos[1] - 40.0).abs() < 1e-4
            }),
            "active build ghost must emit range ring centered at ghost position"
        );
        let tank_render = snap
            .units
            .iter()
            .find(|u| u.id == tank_id)
            .expect("tank render unit");
        assert_eq!(tank_render.trailing_hp_frac, Some(0.85));

        // Modular Spider installed LaserDefense + AntiNuke slots must emit both rings
        let mut spider_sel = BTreeSet::new();
        spider_sel.insert(spider_id);
        let installing = collect_overlay_range_rings(&world, &reg, &spider_sel, None);
        assert_eq!(installing.len(), 1);
        assert_eq!(installing[0].kind, RangeRingKind::BuildRepair);
        world.step_ticks(1_200);
        let sockets = &snap
            .units
            .iter()
            .find(|u| u.id == spider_id)
            .expect("visible chassis")
            .sockets;
        assert_eq!(sockets.len(), 6);
        assert_eq!(sockets[1].index, 1);
        assert_eq!(sockets[1].kind, ModularSlotKind::AntiNuke);
        assert!(sockets[1].completion < 1.0);
        assert!(sockets[1].selected);
        assert_ne!(sockets[0].offset, sockets[1].offset);
        world.step(&[SimCommand::SandboxStockpileOrdnance {
            unit: spider_id,
            count: 1,
        }]);
        let spider_rings = collect_overlay_range_rings(&world, &reg, &spider_sel, None);
        assert!(
            spider_rings
                .iter()
                .any(|r| r.kind == RangeRingKind::LaserDefense),
            "Modular Spider with LaserDefense slot must emit LaserDefense ring"
        );
        assert!(
            spider_rings
                .iter()
                .any(|r| r.kind == RangeRingKind::AntiNuke && r.dashed),
            "Modular Spider with AntiNuke slot must emit dashed AntiNuke ring"
        );
    }

    #[test]
    fn core_mods_range_rings_use_tile_scale_not_20x_pixel_scale() {
        let mods_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods");
        let mod_bridge = ModBridge::load_from_dir(&mods_dir);
        let reg = mod_bridge.active_registry();
        let map = build_tactical_arena("ring_scale", "Ring Scale", BiomeKind::NeonRidge, 64, 64, 2);
        let cfg = MatchConfig::default_skirmish(2026, &map.id);
        let mut world = SimWorld::with_world(map.map, std::sync::Arc::clone(&reg), 2026, 2, cfg);

        let lookup = |tail: &str| {
            reg.units
                .iter()
                .find(|u| u.code_name == tail || u.code_name.ends_with(&format!(":{tail}")))
                .map_or_else(|| panic!("missing core unit '{tail}'"), |u| u.id)
        };

        let expected_attack_ranges = [
            ("bug_bee", 0.45_f32),
            ("robot_crab", 5.5_f32),
            ("tank", 6.5_f32),
            ("heavy_tank", 8.0_f32),
            ("turret_t2", 9.25_f32),
            ("artillery", 14.5_f32),
        ];

        for (tail, expected_tiles) in expected_attack_ranges {
            let utype = lookup(tail);
            let uid = world
                .spawn_unit(
                    TeamId(0),
                    utype,
                    Vec2Fx::new(Fixed::from_int(20), Fixed::from_int(20)),
                )
                .expect("spawn unit");
            let u = world.unit(uid).expect("unit state");
            let rings = collect_unit_range_rings(&world, &reg, [20.0, 20.0], utype, Some(u), 0.75);
            let atk = rings
                .iter()
                .find(|r| r.kind == RangeRingKind::Attack)
                .unwrap_or_else(|| panic!("{tail} must emit Attack range ring"));
            assert!(
                atk.radius_tiles <= 25.0,
                "{tail} Attack range ring must be in tile scale (<= 25t), got {}",
                atk.radius_tiles
            );
            assert!(
                (atk.radius_tiles - expected_tiles).abs() < 0.05,
                "{tail} Attack range ring expected {expected_tiles}t, got {}t",
                atk.radius_tiles
            );
        }

        // Build ghost range rings must also use tile scale (e.g., Turret T2 = 9.25t, never 185t).
        let turret_t2 = lookup("turret_t2");
        let ghost_rings = collect_overlay_range_rings(
            &world,
            &reg,
            &BTreeSet::new(),
            Some((turret_t2, [30.0, 30.0])),
        );
        let ghost_atk = ghost_rings
            .iter()
            .find(|r| r.kind == RangeRingKind::Attack)
            .expect("build ghost turret must emit Attack ring");
        assert!(
            (ghost_atk.radius_tiles - 9.25).abs() < 0.05,
            "turret_t2 build ghost Attack ring must be 9.25t, got {}t",
            ghost_atk.radius_tiles
        );

        // Modular Spider installed Small Gun must also normalize to tile scale (<= 25t).
        let spider_ty = lookup("modular_spider");
        let spider_id = world
            .spawn_unit(
                TeamId(0),
                spider_ty,
                Vec2Fx::new(Fixed::from_int(28), Fixed::from_int(28)),
            )
            .expect("spawn spider");
        let _ = world.step(&[
            SimCommand::SandboxGrantCredits {
                team: TeamId(0),
                delta: 50_000,
            },
            SimCommand::ModularSlotAction {
                team: TeamId(0),
                spider: spider_id,
                slot_index: 0,
                action: ModularSlotAction::Install(ModularSlotKind::SmallGun),
            },
        ]);
        let mut spider_sel = BTreeSet::new();
        spider_sel.insert(spider_id);
        let installing = collect_overlay_range_rings(&world, &reg, &spider_sel, None);
        assert_eq!(installing.len(), 1);
        assert_eq!(installing[0].kind, RangeRingKind::BuildRepair);
        world.step_ticks(1_200);
        let spider_rings = collect_overlay_range_rings(&world, &reg, &spider_sel, None);
        let spider_atk = spider_rings
            .iter()
            .find(|r| r.kind == RangeRingKind::Attack)
            .expect("Modular Spider with SmallGun must emit Attack ring");
        assert!(
            spider_atk.radius_tiles > 4.0 && spider_atk.radius_tiles <= 25.0,
            "Modular Spider SmallGun Attack ring must be in tile scale, got {}t",
            spider_atk.radius_tiles
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn w16_deployed_laser_ring_altitude_q8_terrain_revealed_and_neutral_radar() {
        let mods_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods");
        let mods = ModBridge::load_from_dir(&mods_dir);
        let reg = mods.active_registry();

        for (raw, pixels, expected) in [
            (10.25, false, 10.25),
            (205.0, true, 10.25),
            (50.0, false, 50.0),
            (1000.0, true, 50.0),
            (1000.0, false, 1000.0),
        ] {
            let value = rw_modding::f64_to_fixed(raw, "range").unwrap();
            assert_eq!(
                rw_types::registry::range_tiles(value, pixels).to_f64(),
                expected
            );
        }

        // 2. laser_defense_only_when_deployed skips LaserDefense ring while mobile, shows when deployed
        let map = build_tactical_arena("w16_snap", "W16 Snap", BiomeKind::NeonRidge, 64, 64, 3);
        let mut cfg = MatchConfig::default_skirmish(1602, &map.id);
        cfg.set_fog_mode(FogMode::Regular);
        cfg.revealed_map = true;
        let mut world = SimWorld::with_world(map.map, std::sync::Arc::clone(&reg), 1602, 3, cfg);

        let support_ty = resolve_unit_type(&reg, &["support_hovertank"], unit_ids::HEAVY_TANK);
        let support_id = world
            .spawn_unit(
                TeamId(0),
                support_ty,
                Vec2Fx::new(Fixed::from_int(10), Fixed::from_int(10)),
            )
            .expect("spawn support_hovertank");
        let u_mobile = world.unit(support_id).expect("support unit");
        let mobile_rings =
            collect_unit_range_rings(&world, &reg, [10.0, 10.0], support_ty, Some(u_mobile), 0.75);
        assert!(
            !mobile_rings
                .iter()
                .any(|r| r.kind == RangeRingKind::LaserDefense),
            "undeployed support_hovertank must NOT emit LaserDefense ring"
        );
        let mut deployed_clone = u_mobile.clone();
        deployed_clone.is_deployed = true;
        let deployed_rings = collect_unit_range_rings(
            &world,
            &reg,
            [10.0, 10.0],
            support_ty,
            Some(&deployed_clone),
            0.75,
        );
        // `support_hovertank` has NO active Laser Defense;
        // verify it omits LaserDefense while exposing its 14.25t deployed_build_range ring, and
        // verify `laser_defense_t1` emits its 8.0t LaserDefense dome ring!
        assert!(
            !deployed_rings
                .iter()
                .any(|r| r.kind == RangeRingKind::LaserDefense),
            "deployed support_hovertank must have no active LaserDefense ring"
        );
        assert!(
            deployed_rings
                .iter()
                .any(|r| r.kind == RangeRingKind::BuildRepair
                    && (r.radius_tiles - 14.25).abs() < 0.1),
            "deployed support_hovertank must emit 14.25t deployed_build_range ring"
        );
        let laser_t1_ty = resolve_unit_type(
            &reg,
            &["laser_defense_t1", "laser_defense"],
            unit_ids::LASER_DEFENSE,
        );
        let laser_rings =
            collect_unit_range_rings(&world, &reg, [12.0, 10.0], laser_t1_ty, None, 0.75);
        assert!(
            laser_rings.iter().any(
                |r| r.kind == RangeRingKind::LaserDefense && (r.radius_tiles - 8.0).abs() < 0.1
            ),
            "laser_defense_t1 must emit 8.0t LaserDefense ring"
        );

        // 3. Regular FogMode + revealed_map -> terrain is FogVisibility::Explored while enemy hidden
        let tank_ty = resolve_unit_type(&reg, &["tank"], unit_ids::TANK);
        let enemy_id = world
            .spawn_unit(
                TeamId(1),
                tank_ty,
                Vec2Fx::new(Fixed::from_int(52), Fixed::from_int(52)),
            )
            .expect("spawn distant enemy");
        let _ = world.step(&[]);
        assert!(world.fog().is_terrain_revealed());
        let snap = build_render_snapshot(
            &world,
            TeamId(0),
            Camera2D::new([32.0, 32.0], 20.0),
            RenderQuality::High,
            1.0,
            &ClientOverlayData::default(),
        );
        let fog_grid = snap
            .fog
            .as_ref()
            .expect("fog grid present under Regular fog");
        let distant_idx = 52_usize * (fog_grid.width as usize) + 52_usize;
        assert_eq!(
            fog_grid.cells[distant_idx],
            FogVisibility::Explored as u8,
            "is_terrain_revealed() must render unexplored tiles as Explored"
        );
        assert!(
            !snap.units.iter().any(|u| u.id == enemy_id),
            "enemy unit on revealed-terrain unexplored tile must stay strictly hidden"
        );

        // 4. Shield & WorkBeam positions incorporate altitude_q8 / 96.0 matching RenderUnit.altitude
        let mut sim_snap = world.snapshot();
        if let Some(su) = sim_snap.units.iter_mut().find(|u| u.id == support_id) {
            su.altitude = Fixed::ZERO;
            su.altitude_q8 = 192; // 192 / 96.0 = 2.0 tiles -> 2.0 * 0.35 = 0.70 lift
            su.max_shield = 1000;
            su.shield = 1000;
            su.work_beam_target = Some(Vec2Fx::new(Fixed::from_int(14), Fixed::from_int(10)));
            su.work_beam_kind = work_beam_kind::REPAIR;
        }
        let lift_snap = build_render_snapshot_from_world_snap(
            &world,
            &sim_snap,
            &reg,
            TeamId(0),
            Camera2D::new([10.0, 10.0], 20.0),
            RenderQuality::High,
            1.0,
            &ClientOverlayData::default(),
        );
        let r_unit = lift_snap
            .units
            .iter()
            .find(|u| u.id == support_id)
            .expect("render unit");
        assert!((r_unit.altitude - 2.0).abs() < 1e-4);
        let r_shield = lift_snap
            .shields
            .iter()
            .find(|s| s.unit_id == Some(support_id))
            .expect("render shield");
        assert!((r_shield.pos[1] - (r_unit.pos[1] - 0.70)).abs() < 1e-4);
        let r_beam = lift_snap.work_beams.first().expect("render work beam");
        let live_support = world.unit(support_id).expect("live support unit");
        let tool_origin = world.work_tool_origin_xyz_px(live_support);
        let expected_beam_y =
            r_unit.pos[1] + (tool_origin.1 / 20.0 - live_support.pos.y.to_f32()) - 0.70;
        assert!((r_beam.start[1] - expected_beam_y).abs() < 1e-4);

        // P1-16: Mech Engineer work beam originates from its turret-mounted nano tool rather than hull center.
        let mech_eng_ty = resolve_unit_type(&reg, &["mech_engineer"], unit_ids::BUILDER);
        let mech_map =
            build_tactical_arena("p1_16_mech", "P1-16 Mech", BiomeKind::NeonRidge, 24, 24, 2);
        let mut mech_world = SimWorld::with_world(
            mech_map.map,
            std::sync::Arc::clone(&reg),
            1604,
            2,
            MatchConfig::default_skirmish(1604, &mech_map.id),
        );
        let mech_id = mech_world
            .spawn_unit(
                TeamId(0),
                mech_eng_ty,
                Vec2Fx::new(Fixed::from_int(5), Fixed::from_int(5)),
            )
            .expect("spawn mech engineer");
        if let Some(mech) = mech_world.unit_mut(mech_id) {
            mech.heading = AngleFx::ZERO;
            if let Some(parent) = mech.turrets.first_mut() {
                parent.world_angle = AngleFx::from_degrees_int(90);
                parent.world_angle_f32_bits = 90.0_f32.to_bits();
                parent.has_precise_angle = true;
            }
            mech.work_beam_target = Some(Vec2Fx::new(Fixed::from_int(8), Fixed::from_int(5)));
            mech.work_beam_kind = work_beam_kind::REPAIR;
        }
        let mech_snap = mech_world.snapshot();
        let mech_render = build_render_snapshot_from_world_snap(
            &mech_world,
            &mech_snap,
            &reg,
            TeamId(0),
            Camera2D::new([5.0, 5.0], 20.0),
            RenderQuality::High,
            1.0,
            &ClientOverlayData::default(),
        );
        let mech_beam = mech_render.work_beams.first().expect("mech work beam");
        assert!((mech_beam.start[0] - 5.0).abs() < 0.05);
        assert!((mech_beam.start[1] - 4.75).abs() < 0.05);

        // 5. Enemy radar blips under FogMode::Los use neutral unidentified color (no FFA team leak)
        let map_los =
            build_tactical_arena("w16_radar", "W16 Radar", BiomeKind::NeonRidge, 64, 64, 3);
        let mut cfg_los = MatchConfig::default_skirmish(1603, &map_los.id);
        cfg_los.elevation_tactics = true;
        cfg_los.set_fog_mode(FogMode::Los);
        let mut world_los =
            SimWorld::with_world(map_los.map, std::sync::Arc::clone(&reg), 1603, 3, cfg_los);
        let radar_ty = resolve_unit_type(
            &reg,
            &["watch_tower_t1", "radar_tower", "radar"],
            unit_ids::RADAR_TOWER,
        );
        // `watch_tower_t1` has sight_range = 34t and radar_range = 42t: place enemy tanks at
        // ~38t distance so they fall strictly inside radar range but outside direct line-of-sight!
        let _ = world_los.spawn_unit(
            TeamId(0),
            radar_ty,
            Vec2Fx::new(Fixed::from_int(10), Fixed::from_int(32)),
        );
        let _ = world_los.spawn_unit(
            TeamId(1),
            tank_ty,
            Vec2Fx::new(Fixed::from_int(48), Fixed::from_int(30)),
        );
        let _ = world_los.spawn_unit(
            TeamId(2),
            tank_ty,
            Vec2Fx::new(Fixed::from_int(48), Fixed::from_int(34)),
        );
        let _ = world_los.step(&[]);
        let radar_snap = build_render_snapshot(
            &world_los,
            TeamId(0),
            Camera2D::new([32.0, 32.0], 20.0),
            RenderQuality::High,
            1.0,
            &ClientOverlayData::default(),
        );
        assert!(
            radar_snap.radar_blips.len() >= 2,
            "expected radar blips for teams 1 and 2, got {}",
            radar_snap.radar_blips.len()
        );
        for blip in &radar_snap.radar_blips {
            assert_eq!(
                blip.color, CYBERPUNK_HUD.accent_amber,
                "enemy radar blips under fog must use neutral unidentified color"
            );
        }
    }

    fn watch_tower_world(tier: u8, extended: bool) -> (SimWorld, UnitId, UnitId) {
        let mods =
            ModBridge::load_from_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods"));
        let reg = mods.active_registry();
        let tower = reg
            .unit_by_code_name(&format!("core:watch_tower_t{tier}"))
            .unwrap()
            .id;
        let tank = reg.unit_by_code_name("core:tank").unwrap().id;
        let mut cfg = MatchConfig::default_skirmish(63, "watch_tower");
        cfg.set_fog_mode(FogMode::Los);
        cfg.elevation_tactics = extended;
        cfg.win_condition = rw_types::WinCondition::Annihilation;
        let mut world =
            SimWorld::with_world(rw_sim::MapData::flat_industrial(80, 64), reg, 63, 2, cfg);
        world
            .spawn_unit(TeamId(0), tower, Vec2Fx::from_ints(10, 32))
            .unwrap();
        let x = if tier == 1 { 40 } else { 50 };
        let near = world
            .spawn_unit(TeamId(1), tank, Vec2Fx::from_ints(x, 32))
            .unwrap();
        let far = world
            .spawn_unit(TeamId(1), tank, Vec2Fx::from_ints(x + 8, 32))
            .unwrap();
        for _ in 0..60 {
            world.step(&[]);
        }
        (world, near, far)
    }

    #[test]
    fn watch_tower_radar_extension_shows_one_blip_outside_sight() {
        for tier in [1, 2] {
            let (world, near, far) = watch_tower_world(tier, true);
            let scene = build_render_snapshot(
                &world,
                TeamId(0),
                Camera2D::default(),
                RenderQuality::High,
                1.0,
                &ClientOverlayData::default(),
            );
            assert!(scene.units.iter().any(|u| u.id == near));
            assert!(scene.units.iter().all(|u| u.id != far));
            assert_eq!(scene.radar_blips.len(), 1, "tier {tier}");
        }
    }

    #[test]
    fn stock_watch_tower_snapshot_does_not_reintroduce_hidden_contacts() {
        for tier in [1, 2] {
            let (world, near, far) = watch_tower_world(tier, false);
            // Exercise the captured fog path with a sight-only mask, independent
            // of the live world's visibility query.
            let mut snapshot = world.snapshot();
            let viewer = snapshot
                .fog
                .iter_mut()
                .find(|f| f.team == TeamId(0))
                .unwrap();
            viewer.radar.fill(0);
            let scene = build_render_snapshot_from_world_snap(
                &world,
                &snapshot,
                world.registry(),
                TeamId(0),
                Camera2D::default(),
                RenderQuality::High,
                1.0,
                &ClientOverlayData {
                    suppress_sim_reveal_all: true,
                    ..Default::default()
                },
            );
            assert!(scene.units.iter().any(|u| u.id == near));
            assert!(scene.units.iter().all(|u| u.id != far));
            assert_eq!(scene.radar_blips.len(), 0, "tier {tier}");
        }
    }

    #[test]
    fn stock_watch_tower_live_fog_does_not_leak_radar_blips() {
        for tier in [1, 2] {
            let (world, near, far) = watch_tower_world(tier, false);
            let scene = build_render_snapshot(
                &world,
                TeamId(0),
                Camera2D::default(),
                RenderQuality::High,
                1.0,
                &ClientOverlayData::default(),
            );
            assert!(scene.units.iter().any(|u| u.id == near));
            assert!(scene.units.iter().all(|u| u.id != far));
            assert_eq!(scene.radar_blips.len(), 0, "tier {tier}");
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn w17_world_space_energy_factory_queue_anti_nuke_recoil6_and_watch_tower_radar_ring() {
        let mods_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods");
        let mods = ModBridge::load_from_dir(&mods_dir);
        let reg = mods.active_registry();
        let map = build_tactical_arena("w17_snap", "W17 Snap", BiomeKind::NeonRidge, 64, 64, 2);
        let mut cfg = MatchConfig::default_skirmish(1707, &map.id);
        cfg.elevation_tactics = true;
        let mut world = SimWorld::with_world(map.map, std::sync::Arc::clone(&reg), 1707, 2, cfg);

        let bomber_ty = resolve_unit_type(&reg, &["bomber"], unit_ids::GUNSHIP);
        let land_fac_ty = resolve_unit_type(
            &reg,
            &["land_factory_t1", "land_factory"],
            unit_ids::LAND_FACTORY,
        );
        let anti_nuke_ty = resolve_unit_type(
            &reg,
            &["anti_nuke_defense", "anti_nuke_launcher", "anti_nuke"],
            unit_ids::ANTI_NUKE,
        );
        let watch_tower_ty = resolve_unit_type(
            &reg,
            &["watch_tower_t1", "radar_tower", "radar"],
            unit_ids::RADAR_TOWER,
        );
        let tank_ty = resolve_unit_type(&reg, &["tank"], unit_ids::TANK);

        let bomber_id = world
            .spawn_unit(
                TeamId(0),
                bomber_ty,
                Vec2Fx::new(Fixed::from_int(14), Fixed::from_int(14)),
            )
            .expect("spawn bomber");
        let fac_id = world
            .spawn_unit(
                TeamId(0),
                land_fac_ty,
                Vec2Fx::new(Fixed::from_int(20), Fixed::from_int(14)),
            )
            .expect("spawn land_factory");
        let anti_nuke_id = world
            .spawn_unit(
                TeamId(0),
                anti_nuke_ty,
                Vec2Fx::new(Fixed::from_int(26), Fixed::from_int(14)),
            )
            .expect("spawn anti_nuke_defense");
        let watch_id = world
            .spawn_unit(
                TeamId(0),
                watch_tower_ty,
                Vec2Fx::new(Fixed::from_int(32), Fixed::from_int(14)),
            )
            .expect("spawn watch_tower_t1");

        // 1. Watch Tower emits dashed radar_range ring in `collect_unit_range_rings`
        let watch_u = world.unit(watch_id).expect("watch tower unit");
        let watch_rings = collect_unit_range_rings(
            &world,
            &reg,
            [32.0, 14.0],
            watch_tower_ty,
            Some(watch_u),
            0.75,
        );
        assert!(
            watch_rings
                .iter()
                .any(|r| r.kind == RangeRingKind::AntiAir && r.dashed && r.radius_tiles >= 30.0),
            "Watch Tower must emit dashed radar_range ring, got {watch_rings:?}"
        );

        // 2. Idle anti_nuke_defense must NOT display bogus NukeSilo 20% bar (special_charge_frac == 0.0),
        //    whereas queued factory production and active anti-nuke construction expose progress cleanly!
        let _ = world.step(&[
            SimCommand::SandboxGrantCredits {
                team: TeamId(0),
                delta: 100_000,
            },
            SimCommand::Player {
                player: rw_types::PlayerId(0),
                command: rw_types::PlayerCommand::QueueProduction {
                    factory: fac_id,
                    unit_type: tank_ty,
                    count: 1,
                },
            },
        ]);
        for _ in 0..20 {
            let _ = world.step(&[]);
        }

        let mut sim_snap = world.snapshot();
        if let Some(su) = sim_snap.units.iter_mut().find(|u| u.id == bomber_id) {
            su.energy_max = Fixed::from_int(100);
            su.energy = Fixed::from_int(45);
        }
        // 3. 6-slot `turret_recoil_pct` populates recoil & muzzle flash on slots 4 and 5
        if let Some(su) = sim_snap.units.iter_mut().find(|u| u.id == watch_id) {
            su.turrets = (0..6)
                .map(|_| rw_sim::TurretSnapshot {
                    weapon_id: rw_types::WeaponId(1),
                    world_pos: su.pos,
                    world_angle: rw_types::AngleFx::ZERO,
                    recoil_offset: Fixed::ZERO,
                })
                .collect();
            su.turret_recoil_pct = [10, 20, 30, 40, 80, 95];
        }

        let snap = build_render_snapshot_from_world_snap(
            &world,
            &sim_snap,
            &reg,
            TeamId(0),
            Camera2D::new([22.0, 14.0], 20.0),
            RenderQuality::High,
            1.0,
            &ClientOverlayData {
                reveal_all_fog: true,
                ..ClientOverlayData::default()
            },
        );

        let r_bomber = snap
            .units
            .iter()
            .find(|u| u.id == bomber_id)
            .expect("bomber");
        assert!(
            (r_bomber.special_charge_frac - 0.45).abs() < 0.02,
            "energy-pool unit must expose u.energy / u.energy_max, got {}",
            r_bomber.special_charge_frac
        );

        let r_fac = snap.units.iter().find(|u| u.id == fac_id).expect("factory");
        assert!(
            r_fac.special_charge_frac > 0.01 && r_fac.special_charge_frac <= 1.0,
            "completed production factory must expose build_queue[0] progress, got {}",
            r_fac.special_charge_frac
        );

        let r_an_idle = snap
            .units
            .iter()
            .find(|u| u.id == anti_nuke_id)
            .expect("anti_nuke idle");
        assert!(
            r_an_idle.special_charge_frac < 0.01,
            "idle anti_nuke_defense with 0 ammo & not building must have special_charge_frac == 0, got {}",
            r_an_idle.special_charge_frac
        );

        let r_watch = snap.units.iter().find(|u| u.id == watch_id).expect("watch");
        assert_eq!(r_watch.turrets.len(), 6);
        assert!((r_watch.turrets[4].recoil - 0.80).abs() < 0.01);
        assert!((r_watch.turrets[5].recoil - 0.95).abs() < 0.01);
        assert!(r_watch.turrets[5].muzzle_flash > 0.8);

        // Now queue an Anti-Nuke interceptor and advance 30 ticks -> special_charge_frac > 0.01!
        let _ = world.step(&[SimCommand::Player {
            player: rw_types::PlayerId(0),
            command: rw_types::PlayerCommand::QueueAntiNuke {
                launcher: anti_nuke_id,
                count: 1,
            },
        }]);
        for _ in 0..30 {
            let _ = world.step(&[]);
        }
        let snap2 = build_render_snapshot(
            &world,
            TeamId(0),
            Camera2D::new([22.0, 14.0], 20.0),
            RenderQuality::High,
            1.0,
            &ClientOverlayData {
                reveal_all_fog: true,
                ..ClientOverlayData::default()
            },
        );
        let r_an_building = snap2
            .units
            .iter()
            .find(|u| u.id == anti_nuke_id)
            .expect("anti_nuke building");
        assert!(
            r_an_building.special_charge_frac > 0.01 && r_an_building.special_charge_frac <= 1.0,
            "anti_nuke_defense building interceptor must expose progress, got {}",
            r_an_building.special_charge_frac
        );
    }

    fn find_render_unit(snap: &RenderSnapshot, id: UnitId) -> &RenderUnit {
        snap.units
            .iter()
            .find(|u| u.id == id)
            .expect("unit present")
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn w18_mobile_turret_nuke_idle_laser_capacitor_production_progress_and_fow_redaction() {
        let mods_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods");
        let mods = ModBridge::load_from_dir(&mods_dir);
        let reg = mods.active_registry();
        let map = build_tactical_arena("w18_snap", "W18 Snap", BiomeKind::NeonRidge, 64, 64, 2);
        let mut cfg = MatchConfig::default_skirmish(1808, &map.id);
        cfg.set_fog_mode(FogMode::Los);
        let mut world = SimWorld::with_world(map.map, std::sync::Arc::clone(&reg), 1808, 2, cfg);

        let mobile_turret_ty =
            resolve_unit_type(&reg, &["mobile_turret"], unit_ids::LIGHTNING_MECH);
        let nuke_ty = resolve_unit_type(&reg, &["nuke_launcher", "nuke_silo"], unit_ids::NUKE_SILO);
        let anti_nuke_ty = resolve_unit_type(
            &reg,
            &["anti_nuke_defense", "anti_nuke_launcher"],
            unit_ids::ANTI_NUKE,
        );
        let laser_t1_ty = resolve_unit_type(
            &reg,
            &["laser_defense_t1", "laser_defense"],
            unit_ids::LASER_DEFENSE,
        );
        let laser_t2_ty = resolve_unit_type(&reg, &["laser_defense_t2"], unit_ids::LASER_DEFENSE);
        let land_fac_ty = resolve_unit_type(&reg, &["land_factory_t1"], unit_ids::LAND_FACTORY);
        let cc_ty = resolve_unit_type(&reg, &["command_center"], unit_ids::COMMAND_CENTER);
        let carrier_ty = resolve_unit_type(&reg, &["carrier"], unit_ids::NAVAL_DESTROYER);
        let fortress_ty = resolve_unit_type(&reg, &["flying_fortress"], unit_ids::GUNSHIP);
        let nautilus_ty = resolve_unit_type(&reg, &["nautilus"], unit_ids::SUBMARINE);
        let heavy_missile_ship_ty =
            resolve_unit_type(&reg, &["heavy_missile_ship"], unit_ids::NAVAL_DESTROYER);
        let ext_t1_ty = resolve_unit_type(&reg, &["extractor_t1"], unit_ids::EXTRACTOR_T1);
        let ext_t2_ty = resolve_unit_type(&reg, &["extractor_t2"], unit_ids::EXTRACTOR_T2);
        let ext_reinf_ty = resolve_unit_type(
            &reg,
            &["extractor_reinforced"],
            unit_ids::EXTRACTOR_REINFORCED,
        );
        let tank_ty = resolve_unit_type(&reg, &["tank"], unit_ids::TANK);
        let builder_ty = resolve_unit_type(&reg, &["builder"], unit_ids::BUILDER);
        let interceptor_ty = resolve_unit_type(&reg, &["interceptor"], unit_ids::GUNSHIP);
        let probe_ty = resolve_unit_type(&reg, &["underwater_probe"], unit_ids::SUBMARINE);
        let bomber_ty = resolve_unit_type(&reg, &["bomber"], unit_ids::GUNSHIP);

        // Grant abundant credits to both teams for queuing production/upgrades/silos
        let _ = world.step(&[
            SimCommand::SandboxGrantCredits {
                team: TeamId(0),
                delta: 500_000,
            },
            SimCommand::SandboxGrantCredits {
                team: TeamId(1),
                delta: 500_000,
            },
        ]);

        // 1. Live `mobile_turret` + `mobile_turret` wreck MUST classify as `Spider` (walker), NOT `Turret`!
        let mt_id = world
            .spawn_unit(TeamId(0), mobile_turret_ty, Vec2Fx::from_ints(10, 10))
            .expect("spawn mobile_turret");
        let own_nuke_id = world
            .spawn_unit(TeamId(0), nuke_ty, Vec2Fx::from_ints(14, 10))
            .expect("spawn own nuke");
        let own_laser1_id = world
            .spawn_unit(TeamId(0), laser_t1_ty, Vec2Fx::from_ints(18, 48))
            .expect("spawn own laser_defense_t1");
        let own_laser2_id = world
            .spawn_unit(TeamId(0), laser_t2_ty, Vec2Fx::from_ints(54, 54))
            .expect("spawn own laser_defense_t2");
        // Keep both guns ten tiles away with a short hull turn so the lasers
        // drain while the producers below are still working.
        let artillery_ty = resolve_unit_type(&reg, &["artillery", "tank"], unit_ids::ARTILLERY);
        let enemy_sheller_id = world
            .spawn_unit(TeamId(1), artillery_ty, Vec2Fx::from_ints(10, 42))
            .expect("spawn enemy artillery attacking own laser defense");
        let friendly_sheller_id = world
            .spawn_unit(TeamId(0), artillery_ty, Vec2Fx::from_ints(40, 42))
            .expect("spawn friendly artillery attacking enemy laser defense");
        let own_fac_id = world
            .spawn_unit(TeamId(0), land_fac_ty, Vec2Fx::from_ints(10, 16))
            .expect("spawn own land_factory");
        let own_cc_id = world
            .spawn_unit(TeamId(0), cc_ty, Vec2Fx::from_ints(16, 16))
            .expect("spawn own command_center");
        let own_carrier_id = world
            .spawn_unit(TeamId(0), carrier_ty, Vec2Fx::from_ints(22, 16))
            .expect("spawn own carrier");
        let own_fortress_id = world
            .spawn_unit(TeamId(0), fortress_ty, Vec2Fx::from_ints(28, 16))
            .expect("spawn own flying_fortress");
        let own_nautilus_id = world
            .spawn_unit(TeamId(0), nautilus_ty, Vec2Fx::from_ints(34, 16))
            .expect("spawn own nautilus");
        let own_hms_id = world
            .spawn_unit(TeamId(0), heavy_missile_ship_ty, Vec2Fx::from_ints(40, 16))
            .expect("spawn own heavy_missile_ship");
        let own_ext_upg_id = world
            .spawn_unit(TeamId(0), ext_t1_ty, Vec2Fx::from_ints(10, 22))
            .expect("spawn own upgrading extractor");
        let own_ext_rev_id = world
            .spawn_unit(TeamId(0), ext_reinf_ty, Vec2Fx::from_ints(16, 22))
            .expect("spawn own reverting extractor_reinforced");

        // Visible ENEMY units placed right inside Team 0's sight range so FoW Visibility == Visible!
        let enemy_nuke_id = world
            .spawn_unit(TeamId(1), nuke_ty, Vec2Fx::from_ints(12, 12))
            .expect("spawn enemy nuke");
        let enemy_anti_nuke_id = world
            .spawn_unit(TeamId(1), anti_nuke_ty, Vec2Fx::from_ints(16, 12))
            .expect("spawn enemy anti_nuke");
        let enemy_laser_id = world
            .spawn_unit(TeamId(1), laser_t1_ty, Vec2Fx::from_ints(48, 48))
            .expect("spawn enemy laser_defense_t1");
        let enemy_fac_id = world
            .spawn_unit(TeamId(1), land_fac_ty, Vec2Fx::from_ints(24, 12))
            .expect("spawn enemy land_factory");
        let enemy_carrier_id = world
            .spawn_unit(TeamId(1), carrier_ty, Vec2Fx::from_ints(28, 12))
            .expect("spawn enemy carrier");
        let enemy_ext_id = world
            .spawn_unit(TeamId(1), ext_t1_ty, Vec2Fx::from_ints(32, 12))
            .expect("spawn enemy extractor");
        let enemy_bomber_id = world
            .spawn_unit(TeamId(1), bomber_ty, Vec2Fx::from_ints(14, 14))
            .expect("spawn enemy bomber");

        // Queue production / upgrades / revert / silos + attack orders on both laser defense towers
        let _ = world.step(&[
            SimCommand::Player {
                player: rw_types::PlayerId(1),
                command: rw_types::PlayerCommand::AttackTarget {
                    units: vec![enemy_sheller_id],
                    target: own_laser1_id,
                    queued: false,
                },
            },
            SimCommand::Player {
                player: rw_types::PlayerId(0),
                command: rw_types::PlayerCommand::AttackTarget {
                    units: vec![friendly_sheller_id],
                    target: enemy_laser_id,
                    queued: false,
                },
            },
            SimCommand::Player {
                player: rw_types::PlayerId(0),
                command: rw_types::PlayerCommand::QueueProduction {
                    factory: own_fac_id,
                    unit_type: tank_ty,
                    count: 1,
                },
            },
            SimCommand::Player {
                player: rw_types::PlayerId(0),
                command: rw_types::PlayerCommand::QueueProduction {
                    factory: own_cc_id,
                    unit_type: builder_ty,
                    count: 1,
                },
            },
            SimCommand::Player {
                player: rw_types::PlayerId(0),
                command: rw_types::PlayerCommand::QueueProduction {
                    factory: own_carrier_id,
                    unit_type: interceptor_ty,
                    count: 1,
                },
            },
            SimCommand::Player {
                player: rw_types::PlayerId(0),
                command: rw_types::PlayerCommand::QueueProduction {
                    factory: own_fortress_id,
                    unit_type: builder_ty,
                    count: 1,
                },
            },
            SimCommand::Player {
                player: rw_types::PlayerId(0),
                command: rw_types::PlayerCommand::QueueProduction {
                    factory: own_nautilus_id,
                    unit_type: probe_ty,
                    count: 1,
                },
            },
            SimCommand::Player {
                player: rw_types::PlayerId(0),
                command: rw_types::PlayerCommand::QueueProduction {
                    factory: own_hms_id,
                    unit_type: probe_ty,
                    count: 1,
                },
            },
            SimCommand::UpgradeStructure {
                team: TeamId(0),
                structure: own_ext_upg_id,
                target_type: ext_t2_ty,
            },
            SimCommand::RevertStructure {
                team: TeamId(0),
                structure: own_ext_rev_id,
            },
            SimCommand::Player {
                player: rw_types::PlayerId(1),
                command: rw_types::PlayerCommand::QueueNukeMissile {
                    silo: enemy_nuke_id,
                    count: 1,
                },
            },
            SimCommand::Player {
                player: rw_types::PlayerId(1),
                command: rw_types::PlayerCommand::QueueAntiNuke {
                    launcher: enemy_anti_nuke_id,
                    count: 1,
                },
            },
            SimCommand::Player {
                player: rw_types::PlayerId(1),
                command: rw_types::PlayerCommand::QueueProduction {
                    factory: enemy_fac_id,
                    unit_type: tank_ty,
                    count: 1,
                },
            },
            SimCommand::Player {
                player: rw_types::PlayerId(1),
                command: rw_types::PlayerCommand::QueueProduction {
                    factory: enemy_carrier_id,
                    unit_type: interceptor_ty,
                    count: 1,
                },
            },
            SimCommand::UpgradeStructure {
                team: TeamId(1),
                structure: enemy_ext_id,
                target_type: ext_t2_ty,
            },
        ]);
        for _ in 0..80 {
            let _ = world.step(&[]);
            let own_drained = world
                .unit(own_laser1_id)
                .is_some_and(|st| st.laser_energy_micros < 1_000_000);
            let enemy_drained = world
                .unit(enemy_laser_id)
                .is_some_and(|st| st.laser_energy_micros < 1_000_000);
            if own_drained && enemy_drained {
                break;
            }
        }
        assert!(
            world
                .unit(own_laser1_id)
                .is_some_and(|st| st.laser_energy_micros < 1_000_000),
            "own laser_defense_t1 must intercept artillery shell and drain capacitor"
        );
        assert!(
            world
                .unit(enemy_laser_id)
                .is_some_and(|st| st.laser_energy_micros < 1_000_000),
            "enemy laser_defense_t1 must intercept artillery shell and drain capacitor"
        );

        // Inject a synthetic `mobile_turret` wreck + half-energy enemy bomber into `sim_snap`
        let mut sim_snap = world.snapshot();
        sim_snap.wrecks.push(rw_sim::WreckSnapshot {
            id: rw_sim::WreckId::new(99, 1),
            unit_type: mobile_turret_ty,
            pos: Vec2Fx::from_ints(11, 10),
            heading: rw_types::AngleFx::ZERO,
            remaining_credits: 200,
            max_credits: 200,
        });
        if let Some(eb) = sim_snap.units.iter_mut().find(|u| u.id == enemy_bomber_id) {
            eb.energy_max = Fixed::from_int(100);
            eb.energy = Fixed::from_int(50);
        }

        // A. Team 0 LoS Fog-Active Snapshot (strict FoW redaction!)
        let fog_snap = build_render_snapshot_from_world_snap(
            &world,
            &sim_snap,
            &reg,
            TeamId(0),
            Camera2D::new([20.0, 14.0], 20.0),
            RenderQuality::High,
            1.0,
            &ClientOverlayData::default(),
        );

        // mobile_turret live + wreck
        let r_mt = find_render_unit(&fog_snap, mt_id);
        assert_eq!(r_mt.chassis_shape, ChassisShape::Spider);
        assert!(r_mt.is_walker);
        assert!(
            fog_snap
                .wrecks
                .iter()
                .any(|w| w.chassis_shape == ChassisShape::Spider),
            "mobile_turret wreck must use Spider mech wreck, not Turret bunker"
        );

        // Idle nuke_launcher -> 0.0 (no bogus 0.2 bar!)
        let r_own_nuke = find_render_unit(&fog_snap, own_nuke_id);
        assert!(
            r_own_nuke.special_charge_frac == 0.0,
            "idle nuke_launcher must have special_charge_frac == 0.0, got {}",
            r_own_nuke.special_charge_frac
        );

        // laser_defense_t1 drained vs laser_defense_t2 full (0.0)
        let r_own_ld1 = find_render_unit(&fog_snap, own_laser1_id);
        assert!(
            r_own_ld1.special_charge_frac > 0.01 && r_own_ld1.special_charge_frac < 0.99,
            "drained own laser_defense_t1 must expose capacitor ratio in (0.01, 0.99), got {}",
            r_own_ld1.special_charge_frac
        );
        let r_own_ld2 = find_render_unit(&fog_snap, own_laser2_id);
        assert!(
            r_own_ld2.special_charge_frac == 0.0,
            "full laser_defense_t2 must have special_charge_frac == 0.0, got {}",
            r_own_ld2.special_charge_frac
        );

        // Own factories, non-factory producers, upgrading & reverting structures populate `production_progress`!
        for (label, id) in [
            ("land_factory", own_fac_id),
            ("command_center", own_cc_id),
            ("carrier", own_carrier_id),
            ("flying_fortress", own_fortress_id),
            ("nautilus", own_nautilus_id),
            ("heavy_missile_ship", own_hms_id),
            ("upgrading_extractor", own_ext_upg_id),
            ("reverting_extractor_reinforced", own_ext_rev_id),
        ] {
            let ru = find_render_unit(&fog_snap, id);
            assert!(
                ru.production_progress > 0.01 && ru.production_progress <= 1.0,
                "own {label} must populate production_progress in (0.01, 1.0], got {}",
                ru.production_progress
            );
        }

        // Visible ENEMY silos, laser defense, and energy pools MUST NEVER leak `special_charge_frac`
        // under FoW; directly visible completed producers expose only active `production_progress` (`V07`).
        for (label, id) in [
            ("enemy_nuke", enemy_nuke_id),
            ("enemy_anti_nuke", enemy_anti_nuke_id),
            ("enemy_laser_defense", enemy_laser_id),
            ("enemy_bomber", enemy_bomber_id),
        ] {
            let ru = find_render_unit(&fog_snap, id);
            assert!(
                ru.special_charge_frac == 0.0,
                "visible {label} MUST NOT leak special_charge_frac under FoW, got {}",
                ru.special_charge_frac
            );
            assert!(
                ru.production_progress == 0.0,
                "visible {label} MUST NOT leak production_progress under FoW, got {}",
                ru.production_progress
            );
        }
        for (label, id) in [
            ("enemy_factory", enemy_fac_id),
            ("enemy_carrier", enemy_carrier_id),
            ("enemy_ext", enemy_ext_id),
        ] {
            let ru = find_render_unit(&fog_snap, id);
            assert!(
                ru.production_progress > 0.01 && ru.production_progress <= 1.0,
                "directly visible {label} exposes active production_progress under V07, got {}",
                ru.production_progress
            );
        }

        // B. Observer / Omni (`reveal_all_fog: true`) CAN inspect enemy silo/capacitor/production bars!
        let obs_snap = build_render_snapshot_from_world_snap(
            &world,
            &sim_snap,
            &reg,
            TeamId(0),
            Camera2D::new([20.0, 14.0], 20.0),
            RenderQuality::High,
            1.0,
            &ClientOverlayData {
                reveal_all_fog: true,
                ..ClientOverlayData::default()
            },
        );
        assert!(find_render_unit(&obs_snap, enemy_nuke_id).special_charge_frac > 0.01);
        assert!(find_render_unit(&obs_snap, enemy_anti_nuke_id).special_charge_frac > 0.01);
        let r_obs_enemy_ld = find_render_unit(&obs_snap, enemy_laser_id).special_charge_frac;
        assert!(
            r_obs_enemy_ld > 0.01 && r_obs_enemy_ld < 0.99,
            "observer must see drained enemy laser defense capacitor ratio, got {r_obs_enemy_ld}"
        );
        assert!(
            (find_render_unit(&obs_snap, enemy_bomber_id).special_charge_frac - 0.50).abs() < 0.02
        );
        assert!(find_render_unit(&obs_snap, enemy_fac_id).production_progress > 0.01);
        assert!(find_render_unit(&obs_snap, enemy_carrier_id).production_progress > 0.01);
        assert!(find_render_unit(&obs_snap, enemy_ext_id).production_progress > 0.01);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn w19_snapshot_bridge_deployed_laser_guard_nuke_build_and_modular_spider_priority() {
        let mods_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods");
        let mods = ModBridge::load_from_dir(&mods_dir);
        let reg = mods.active_registry();
        let map = build_tactical_arena("w19_snap", "W19 Snap", BiomeKind::NeonRidge, 64, 64, 2);
        let mut cfg = MatchConfig::default_skirmish(1907, &map.id);
        cfg.set_fog_mode(FogMode::Los);
        let mut world = SimWorld::with_world(map.map, std::sync::Arc::clone(&reg), 1907, 2, cfg);

        let support_ty = resolve_unit_type(&reg, &["support_hovertank"], unit_ids::HEAVY_TANK);
        let laser_t1_ty = resolve_unit_type(
            &reg,
            &["laser_defense_t1", "laser_defense"],
            unit_ids::LASER_DEFENSE,
        );
        let artillery_ty = resolve_unit_type(&reg, &["artillery", "tank"], unit_ids::ARTILLERY);
        let nuke_ty = resolve_unit_type(&reg, &["nuke_launcher", "nuke_silo"], unit_ids::NUKE_SILO);
        let spider_ty = resolve_unit_type(&reg, &["modular_spider"], unit_ids::HEAVY_TANK);

        // Configure `support_hovertank` with a deployed-only laser defense dome and instant deploy
        // so we can genuinely drain its laser capacitor while deployed, then undeploy and verify
        // `laser_capacitor_frac` is gated by `!profile.laser_defense_only_when_deployed || st.is_deployed`.
        let mut deployed_ld_prof = world.unit_profile(support_ty).clone();
        let ld_spec = world
            .unit_profile(laser_t1_ty)
            .laser_defense
            .expect("laser_defense_t1 must have laser_defense spec");
        deployed_ld_prof.laser_defense = Some(ld_spec);
        deployed_ld_prof.laser_defense_only_when_deployed = true;
        deployed_ld_prof.deploy_ticks = 0;
        deployed_ld_prof.undeploy_ticks = 0;
        world.set_unit_profile(support_ty, deployed_ld_prof);

        let deploy_ability_id = reg
            .unit(support_ty)
            .and_then(|p| {
                p.abilities.iter().copied().find(|&aid| {
                    reg.ability(aid).is_some_and(|ab| {
                        matches!(
                            crate::input::ability_effect(ab),
                            "deploy_fortify" | "deploy_toggle"
                        )
                    })
                })
            })
            .expect("support_hovertank must have deploy_fortify ability");

        let _ = world.step(&[SimCommand::SandboxGrantCredits {
            team: TeamId(0),
            delta: 500_000,
        }]);

        let mobile_ld_id = world
            .spawn_unit(TeamId(0), support_ty, Vec2Fx::from_ints(12, 48))
            .expect("spawn support_hovertank with deployed-only laser defense");
        assert_eq!(
            world.unit(mobile_ld_id).map(|u| u.max_energy),
            Some(Fixed::ZERO),
            "support_hovertank must have max_energy == 0 so special_charge_frac reflects laser_capacitor_frac"
        );

        let spider_id = world
            .spawn_unit(TeamId(0), spider_ty, Vec2Fx::from_ints(36, 48))
            .expect("spawn modular_spider");

        let silo_id = world
            .spawn_unit(TeamId(0), nuke_ty, Vec2Fx::from_ints(14, 14))
            .expect("spawn nuke_launcher");

        // Deploy `support_hovertank` and install BOTH `LaserDefense` + `AntiNuke` on `modular_spider`,
        // then advance past `deploy_fortify`'s 4.5s (270-tick) cooldown so we can undeploy cleanly
        // immediately after draining its laser capacitor.
        let _ = world.step(&[
            SimCommand::Player {
                player: rw_types::PlayerId(0),
                command: rw_types::PlayerCommand::UseAbility {
                    units: vec![mobile_ld_id],
                    ability: deploy_ability_id,
                    target_point: None,
                    target_unit: None,
                },
            },
            SimCommand::ModularSlotAction {
                team: TeamId(0),
                spider: spider_id,
                slot_index: 0,
                action: ModularSlotAction::Install(ModularSlotKind::LaserDefense),
            },
            SimCommand::ModularSlotAction {
                team: TeamId(0),
                spider: spider_id,
                slot_index: 1,
                action: ModularSlotAction::Install(ModularSlotKind::AntiNuke),
            },
        ]);
        assert!(
            world.unit(mobile_ld_id).is_some_and(|u| u.is_deployed),
            "support_hovertank must be deployed after instant deploy_fortify"
        );
        // Wait for both 1,000-tick modular installs (2,000t) plus deploy cooldown (270t).
        for _ in 0..2_005 {
            let _ = world.step(&[]);
        }

        // Use a short hull turn at ten tiles so the guns fire before counterfire kills them.
        let sheller_for_support = world
            .spawn_unit(TeamId(1), artillery_ty, Vec2Fx::from_ints(4, 42))
            .expect("spawn enemy artillery for support_hovertank");
        let sheller_for_spider = world
            .spawn_unit(TeamId(1), artillery_ty, Vec2Fx::from_ints(28, 42))
            .expect("spawn enemy artillery for modular_spider");
        let _ = world.step(&[
            SimCommand::Player {
                player: rw_types::PlayerId(0),
                command: rw_types::PlayerCommand::QueueNukeMissile {
                    silo: silo_id,
                    count: 1,
                },
            },
            SimCommand::Player {
                player: rw_types::PlayerId(1),
                command: rw_types::PlayerCommand::AttackTarget {
                    units: vec![sheller_for_support],
                    target: mobile_ld_id,
                    queued: false,
                },
            },
            SimCommand::Player {
                player: rw_types::PlayerId(1),
                command: rw_types::PlayerCommand::AttackTarget {
                    units: vec![sheller_for_spider],
                    target: spider_id,
                    queued: false,
                },
            },
        ]);

        // 1. Verify early nuke build ticks (ticks 1..66 where `nuke_charge_pct == 0`) show `nuke_build_frac >= 0.02`.
        let _ = world.step(&[]);
        let early_nuke_snap = build_render_snapshot(
            &world,
            TeamId(0),
            Camera2D::new([24.0, 24.0], 20.0),
            RenderQuality::High,
            1.0,
            &ClientOverlayData::default(),
        );
        let r_silo_early = find_render_unit(&early_nuke_snap, silo_id);
        assert!(
            r_silo_early.special_charge_frac >= 0.02 && r_silo_early.special_charge_frac < 0.2,
            "early 1st nuke build ticks must expose clamped nuke_build_frac >= 0.02, got {}",
            r_silo_early.special_charge_frac
        );

        // Step until BOTH deployed `support_hovertank` and `modular_spider` intercept a shell and drain capacitors!
        let spider_max_micros = MODULAR_SPIDER_LASER_SPEC.max_energy_micros;
        for _ in 0..120 {
            let _ = world.step(&[]);
            let hovertank_drained = world
                .unit(mobile_ld_id)
                .is_some_and(|u| u.laser_energy_micros < ld_spec.max_energy_micros);
            let spider_drained = world
                .unit(spider_id)
                .is_some_and(|u| u.laser_energy_micros < spider_max_micros);
            if hovertank_drained && spider_drained {
                break;
            }
        }
        assert!(
            world
                .unit(mobile_ld_id)
                .is_some_and(|u| u.laser_energy_micros < ld_spec.max_energy_micros),
            "deployed support_hovertank must intercept shell and drain laser capacitor"
        );
        assert!(
            world
                .unit(spider_id)
                .is_some_and(|u| u.laser_energy_micros < spider_max_micros),
            "modular_spider must intercept shell and drain laser capacitor"
        );

        // 2. While DEPLOYED with drained capacitor -> `special_charge_frac` exposes `laser_capacitor_frac` in (0.01, 0.99).
        let deployed_snap = build_render_snapshot(
            &world,
            TeamId(0),
            Camera2D::new([24.0, 32.0], 20.0),
            RenderQuality::High,
            1.0,
            &ClientOverlayData::default(),
        );
        let r_sup_deployed = find_render_unit(&deployed_snap, mobile_ld_id);
        assert!(
            r_sup_deployed.special_charge_frac > 0.01 && r_sup_deployed.special_charge_frac < 0.99,
            "deployed laser_defense_only_when_deployed unit must show drained laser_capacitor_frac, got {}",
            r_sup_deployed.special_charge_frac
        );
        // Spider has drained laser + idle anti-nuke -> shows laser_capacitor_frac!
        let r_spider_laser_only = find_render_unit(&deployed_snap, spider_id);
        assert!(
            r_spider_laser_only.special_charge_frac > 0.01
                && r_spider_laser_only.special_charge_frac < 0.99,
            "modular_spider with drained laser and idle anti-nuke must show laser_capacitor_frac, got {}",
            r_spider_laser_only.special_charge_frac
        );

        // 3. Undeploy `support_hovertank` AND queue an Anti-Nuke on `modular_spider`:
        //    - Undeployed `support_hovertank` (still drained capacitor!) MUST return `0.0`!
        //    - `modular_spider` with active Anti-Nuke build + drained laser MUST prioritize `AntiNuke` (`~0.02`) over `LaserDefense`!
        let _ = world.step(&[
            SimCommand::Player {
                player: rw_types::PlayerId(0),
                command: rw_types::PlayerCommand::UseAbility {
                    units: vec![mobile_ld_id],
                    ability: deploy_ability_id,
                    target_point: None,
                    target_unit: None,
                },
            },
            SimCommand::Player {
                player: rw_types::PlayerId(0),
                command: rw_types::PlayerCommand::QueueAntiNuke {
                    launcher: spider_id,
                    count: 1,
                },
            },
        ]);
        assert!(
            world.unit(mobile_ld_id).is_some_and(
                |u| !u.is_deployed && u.laser_energy_micros < ld_spec.max_energy_micros
            ),
            "undeployed support_hovertank must still have drained capacitor to verify deployed guard"
        );
        let spider_st = world.unit(spider_id).expect("modular_spider live");
        assert!(spider_st.anti_nuke_build_queue > 0);
        assert!(spider_st.laser_energy_micros < spider_max_micros);

        // Also test NukeSilo with `stored_nukes >= 1` while building a 2nd nuke -> shows active build progress (< 1.0), NOT 1.0!
        let mut sim_snap = world.snapshot();
        if let Some(silo_snap) = sim_snap.units.iter_mut().find(|u| u.id == silo_id) {
            silo_snap.stored_nukes = 1;
            silo_snap.nuke_charge_pct = 0;
        }
        let post_snap = build_render_snapshot_from_world_snap(
            &world,
            &sim_snap,
            &reg,
            TeamId(0),
            Camera2D::new([24.0, 32.0], 20.0),
            RenderQuality::High,
            1.0,
            &ClientOverlayData::default(),
        );
        let r_sup_undeployed = find_render_unit(&post_snap, mobile_ld_id);
        assert!(
            r_sup_undeployed.special_charge_frac == 0.0,
            "undeployed laser_defense_only_when_deployed unit MUST hide laser_capacitor_frac (0.0), got {}",
            r_sup_undeployed.special_charge_frac
        );
        let r_silo_second = find_render_unit(&post_snap, silo_id);
        assert!(
            r_silo_second.special_charge_frac >= 0.02 && r_silo_second.special_charge_frac < 0.95,
            "nuke silo with stored_nukes >= 1 building 2nd nuke must expose active nuke_build_frac (< 1.0), got {}",
            r_silo_second.special_charge_frac
        );

        #[allow(clippy::cast_precision_loss)]
        let expected_an_frac = (spider_st.anti_nuke_build_progress as f32
            / MODULAR_SPIDER_ANTI_NUKE_SPEC.build_ticks.max(1) as f32)
            .clamp(0.02, 1.0);
        let r_spider_both = find_render_unit(&post_snap, spider_id);
        assert!(
            (r_spider_both.special_charge_frac - expected_an_frac).abs() < 1e-4,
            "modular_spider with BOTH AntiNuke build and drained LaserDefense must prioritize AntiNuke ({expected_an_frac}), got {}",
            r_spider_both.special_charge_frac
        );
    }
}
