//! Offscreen vision-LLM PNG frame renderer for the `rw-headless` MCP `render_frame` tool.
//!
//! Translates a live [`rw_sim::SimWorld`] into a fog-respecting [`rw_render::RenderSnapshot`],
//! rasterizes it purely on the CPU via [`rw_render::render_snapshot_software`], encodes it
//! to PNG using the existing `png` workspace crate, and base64-encodes it with a zero-dep
//! RFC 4648 encoder.

use std::collections::BTreeMap;
use std::f32::consts::TAU;
use std::fs;
use std::io::Write;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use rw_modding::LoadedModPack;
use rw_render::{
    Camera2D, ChassisShape, ExplosionKind, FogVisibility, MuzzleFlashStyle, RenderBeam,
    RenderExplosion, RenderFlameStream, RenderFogGhost, RenderFogGrid, RenderMapProp,
    RenderMuzzleFlash, RenderOrderRipple, RenderProjectile, RenderPropKind, RenderQuality,
    RenderRadarBlip, RenderShield, RenderSnapshot, RenderTurret, RenderUnit, RenderWaterWake,
    RenderWorkBeam, RenderWreck, TransportOccupancy, UnitAtlas, ViewerPresentation, WorkBeamKind,
    active_unit_atlas, build_unit_atlas_from_registry, prepare_frame_with_presentation,
    render_prepared_to_rgba_with_atlas,
};
use rw_sim::{
    ExplosionTier, FogState, MapPropKind, OrderRippleKind, SimWorld, UnitVisibility,
    VisualEffectKind, WorldRenderSnapshot, work_beam_kind,
};
use rw_types::{
    AngleFx, BakedRegistry, CYBERPUNK_HUD, Fixed, MoveDomain, PlayerControl, PlayerId,
    ProjectileKind, Rgba8, StrategicIcon, TeamId, TerrainKind, TrailStyle, Vec2Fx,
    WeaponVisualStyle,
};

use crate::paths;

/// Neutral unidentified radar-contact color used under `respect_fog` so 3+ team FFA radar
/// blips never leak which enemy team owns a distant contact.
const UNIDENTIFIED_RADAR_BLIP_COLOR: Rgba8 = Rgba8::from_rgb(0xD8, 0xB8, 0x60);

/// Neutral unidentified radar-contact team sentinel used under `respect_fog`.
const UNIDENTIFIED_RADAR_BLIP_TEAM: TeamId = TeamId(u8::MAX);

/// Result of rendering a top-down PNG screenshot of a live [`SimWorld`].
#[derive(Clone, Debug)]
pub struct RenderedFrame {
    /// Output width in pixels.
    pub width: u32,
    /// Output height in pixels.
    pub height: u32,
    /// World camera center `[x, y]` used for rendering.
    pub camera_center: [f32; 2],
    /// Camera zoom in pixels per world unit.
    pub zoom: f32,
    /// Raw encoded PNG bytes.
    pub png_bytes: Vec<u8>,
    /// Number of visible units rendered in this frame.
    pub visible_units: usize,
    /// Number of radar blips rendered in this frame.
    pub radar_blips: usize,
    /// Number of last-seen fog-memory structure ghosts rendered in this frame.
    pub fog_ghosts: usize,
    /// Renderer draw-call count reported by `rw-render`.
    pub draw_calls: u32,
}

/// Optional camera framing parameters for [`render_world_frame_png`].
#[derive(Copy, Clone, Debug, Default)]
pub struct RenderFrameRequest {
    /// Viewer team when `respect_fog` is `true` (or for team-relative rendering).
    pub viewer_team: TeamId,
    /// Optional explicit viewer player slot used for isolated per-player fog-of-war when
    /// `!world.shares_fog_with_allies()` (`P4AH-001`).
    pub viewer_player: Option<PlayerId>,
    /// When `true`, hides fogged/stealthed enemy units and renders the fog-of-war shroud.
    pub respect_fog: bool,
    /// Viewport width in pixels (`64..=1920`).
    pub width: u32,
    /// Viewport height in pixels (`64..=1080`).
    pub height: u32,
    /// Optional explicit world camera center `[x, y]` (defaults to map center).
    pub center: Option<[f32; 2]>,
    /// Optional explicit zoom in pixels per world unit (defaults to full-map framing).
    pub zoom: Option<f32>,
}

/// Builds an isolated match-local [`UnitAtlas`] from `registry` and `pack`'s validated custom
/// hull and named turret PNG sprites (preserving declared mount order and keeping concurrent
/// headless matches isolated from the global atlas).
#[must_use]
pub fn build_headless_unit_atlas(
    registry: &BakedRegistry,
    pack: Option<&LoadedModPack>,
) -> Arc<UnitAtlas> {
    let empty_hulls = BTreeMap::new();
    let empty_turrets = BTreeMap::new();
    let (hulls, turrets) = match pack {
        Some(pack) => (&pack.unit_sprites, &pack.turret_sprites),
        None => (&empty_hulls, &empty_turrets),
    };
    let (atlas, _warnings) = build_unit_atlas_from_registry(&registry.units, hulls, turrets);
    atlas
}

/// Renders a live [`SimWorld`] into a fog-respecting top-down PNG image on the CPU using the
/// active global unit atlas.
///
/// # Errors
/// Returns an error message if PNG encoding or optional file persistence fails.
pub fn render_world_frame_png(
    world: &SimWorld,
    req: RenderFrameRequest,
    output_path: Option<&Path>,
) -> Result<RenderedFrame, String> {
    render_world_frame_png_inner(world, req, output_path, None)
}

/// Renders a live [`SimWorld`] into a fog-respecting top-down PNG image on the CPU using an
/// explicit match-local [`UnitAtlas`].
///
/// # Errors
/// Returns an error message if PNG encoding or optional file persistence fails.
pub fn render_world_frame_png_with_atlas(
    world: &SimWorld,
    atlas: &UnitAtlas,
    req: RenderFrameRequest,
    output_path: Option<&Path>,
) -> Result<RenderedFrame, String> {
    render_world_frame_png_inner(world, req, output_path, Some(atlas))
}

fn render_world_frame_png_inner(
    world: &SimWorld,
    req: RenderFrameRequest,
    output_path: Option<&Path>,
    atlas: Option<&UnitAtlas>,
) -> Result<RenderedFrame, String> {
    if let Some([cx, cy]) = req.center
        && (!cx.is_finite() || !cy.is_finite())
    {
        return Err(String::from("camera center coordinates must be finite"));
    }
    if let Some(z) = req.zoom
        && (!z.is_finite() || z <= 0.0)
    {
        return Err(String::from("camera zoom must be finite and > 0"));
    }

    let width = req.width.clamp(64, 1920);
    let height = req.height.clamp(64, 1080);

    let map = world.map();
    let tile_size = map.tile_size.to_f32().max(0.25);
    let world_w = f32::from(map.width) * tile_size;
    let world_h = f32::from(map.height) * tile_size;

    let center = req.center.unwrap_or([world_w * 0.5, world_h * 0.5]);
    #[expect(
        clippy::cast_precision_loss,
        reason = "viewport dimensions are <= 1920 and fit exactly in f32"
    )]
    let fit_zoom = ((width as f32) / world_w.max(1.0))
        .min((height as f32) / world_h.max(1.0))
        .clamp(0.5, 64.0);
    let zoom = req.zoom.map_or(fit_zoom, |z| z.clamp(0.5, 64.0));

    let camera = Camera2D::new(center, zoom);
    let sim_snap = world.snapshot();
    #[expect(
        clippy::cast_precision_loss,
        reason = "elapsed seconds animation clock tolerates f32 precision"
    )]
    let time_secs = (sim_snap.tick.0 as f32) / 60.0;
    let render_snap = build_headless_render_snapshot_for_player(
        world,
        &sim_snap,
        world.registry(),
        req.viewer_team,
        req.viewer_player,
        req.respect_fog,
        camera,
        time_secs,
    );
    let visible_units = render_snap.units.len();
    let radar_blips = render_snap.radar_blips.len();
    let fog_ghosts = render_snap.fog_ghosts.len();

    let confined_output = if let Some(path) = output_path {
        Some(paths::confine_write_path(path)?)
    } else {
        None
    };

    let presentation = build_headless_presentation(world, &render_snap, req);
    let (rgba, stats) = {
        let active;
        let atlas_ref = if let Some(a) = atlas {
            a
        } else {
            active = active_unit_atlas();
            &active
        };
        let prepared = prepare_frame_with_presentation(
            &render_snap,
            atlas_ref,
            width,
            height,
            req.viewer_team,
            &presentation,
        );
        render_prepared_to_rgba_with_atlas(&prepared, atlas_ref)
    };
    let png_bytes = encode_rgba_png(&rgba, width, height)?;

    if let Some(path) = confined_output.as_deref() {
        write_png_atomically(path, &png_bytes)?;
    }

    Ok(RenderedFrame {
        width,
        height,
        camera_center: center,
        zoom,
        png_bytes,
        visible_units,
        radar_blips,
        fog_ghosts,
        draw_calls: stats.draw_calls,
    })
}

static PNG_TMP_COUNTER: AtomicU64 = AtomicU64::new(1);

fn write_png_atomically(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => {
            fs::create_dir_all(p)
                .map_err(|err| format!("failed creating directory '{}': {err}", p.display()))?;
            p
        }
        _ => Path::new("."),
    };
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|n| !n.is_empty())
        .unwrap_or("frame.png");
    let pid = std::process::id();

    let mut created = None;
    for _ in 0..16 {
        let seq = PNG_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp_path = parent.join(format!(".{file_name}.{pid}.{seq}.tmp"));
        match fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
        {
            Ok(file) => {
                created = Some((tmp_path, file));
                break;
            }
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(err) => {
                return Err(format!(
                    "failed creating temp PNG '{}': {err}",
                    tmp_path.display()
                ));
            }
        }
    }
    let Some((tmp_path, mut file)) = created else {
        return Err(format!(
            "failed allocating unique sibling temp file for PNG '{}'",
            path.display()
        ));
    };

    let write_res = file.write_all(bytes).and_then(|()| file.sync_all());
    drop(file);
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!("failed writing PNG to '{}': {err}", path.display()));
    }
    if let Err(err) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!(
            "failed atomically renaming PNG into '{}': {err}",
            path.display()
        ));
    }
    Ok(())
}

fn build_headless_presentation(
    world: &SimWorld,
    render_snap: &RenderSnapshot,
    req: RenderFrameRequest,
) -> ViewerPresentation {
    let mut presentation = ViewerPresentation::default();
    let reveal_all = !req.respect_fog || world.fog().is_explicit_reveal_all(req.viewer_team);
    let isolated_player =
        resolve_isolated_viewer_player(world, req.viewer_team, req.viewer_player, req.respect_fog);
    for ru in &render_snap.units {
        if let Some(u) = world.unit(ru.id)
            && (reveal_all
                || isolated_player.map_or(ru.team == req.viewer_team, |vp| u.owner == vp))
        {
            let cap = world.unit_profile(u.unit_type).transport_capacity;
            if cap > 0 {
                let used: u16 = u
                    .passengers
                    .iter()
                    .filter_map(|&pid| world.unit(pid))
                    .map(|p| world.unit_profile(p.unit_type).transport_slot_cost.max(1))
                    .fold(0_u16, u16::saturating_add);
                presentation.transports.insert(
                    u.id,
                    TransportOccupancy {
                        used,
                        capacity: cap,
                    },
                );
            }
        }
    }
    presentation
}

/// Encodes tight `RGBA8` pixels into a standard PNG byte buffer using the `png` crate.
///
/// # Errors
/// Returns a descriptive error string if the buffer size does not match `width * height * 4`
/// or PNG encoding fails.
pub fn encode_rgba_png(rgba: &[u8], width: u32, height: u32) -> Result<Vec<u8>, String> {
    let expected = (width as usize)
        .saturating_mul(height as usize)
        .saturating_mul(4);
    if rgba.len() != expected {
        return Err(format!(
            "RGBA pixel buffer length mismatch: got {}, expected {expected}",
            rgba.len()
        ));
    }
    let mut out = Vec::with_capacity(expected / 4);
    {
        let mut encoder = png::Encoder::new(&mut out, width, height);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder
            .write_header()
            .map_err(|err| format!("PNG header encoding error: {err}"))?;
        writer
            .write_image_data(rgba)
            .map_err(|err| format!("PNG image data encoding error: {err}"))?;
    }
    Ok(out)
}

/// Zero-dependency RFC 4648 standard Base64 encoder for MCP image payloads.
#[must_use]
pub fn encode_base64(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3).saturating_mul(4));
    for chunk in input.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = if chunk.len() > 1 {
            u32::from(chunk[1])
        } else {
            0
        };
        let b2 = if chunk.len() > 2 {
            u32::from(chunk[2])
        } else {
            0
        };
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(char::from(TABLE[((triple >> 18) & 0x3F) as usize]));
        out.push(char::from(TABLE[((triple >> 12) & 0x3F) as usize]));
        if chunk.len() > 1 {
            out.push(char::from(TABLE[((triple >> 6) & 0x3F) as usize]));
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(char::from(TABLE[(triple & 0x3F) as usize]));
        } else {
            out.push('=');
        }
    }
    out
}

fn resolve_isolated_viewer_player(
    world: &SimWorld,
    viewer_team: TeamId,
    explicit_player: Option<PlayerId>,
    respect_fog: bool,
) -> Option<PlayerId> {
    if !respect_fog
        || world.shares_fog_with_allies()
        || world.fog().is_explicit_reveal_all(viewer_team)
    {
        return None;
    }
    if let Some(vp) = explicit_player {
        return Some(vp);
    }
    world
        .config()
        .players
        .iter()
        .find(|p| p.team == viewer_team && p.control != PlayerControl::Observer)
        .map(|p| p.id)
        .or_else(|| {
            world
                .resolved_ai_actors()
                .iter()
                .find(|a| a.team == viewer_team)
                .map(|a| a.player)
        })
}

/// Checks whether world position `pos` falls inside isolated player `vp`'s own stealth-detector
/// coverage (`P4AH-001`, mirroring desktop `snapshot_bridge::is_tile_stealth_detected_for_player`).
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

/// Checks whether a stealth-actor VFX at `pos` is observable to isolated player `vp`
/// (`P4AH-001`, matching desktop `snapshot_bridge.rs`).
pub(crate) fn is_stealth_fx_observable_for_player(
    world: &SimWorld,
    viewer_team: TeamId,
    vp: PlayerId,
    actor_team: Option<TeamId>,
    pos: Vec2Fx,
) -> bool {
    let own_stealth_actor = actor_team == Some(viewer_team)
        && world.units().dense_slice().iter().any(|u| {
            u.owner == vp
                && u.is_stealth
                && !u.is_embarked()
                && (u.pos - pos).length() <= Fixed::from_int(2)
        });
    own_stealth_actor || is_tile_stealth_detected_for_player(world, viewer_team, vp, pos)
}

/// Checks projectile visibility under isolated per-player fog (`!world.shares_fog_with_allies()`,
/// `P4AH-001`, matching desktop `snapshot_bridge.rs`).
pub(crate) fn is_isolated_projectile_visible(
    world: &SimWorld,
    viewer_team: TeamId,
    vp: PlayerId,
    p: &rw_sim::ProjectileSnapshot,
) -> bool {
    if world.fog().is_explicit_reveal_all(viewer_team) {
        return true;
    }
    if matches!(p.kind, ProjectileKind::Nuke | ProjectileKind::AntiNuke)
        || world.unit(p.source).is_some_and(|s| s.owner == vp)
    {
        return true;
    }
    let map = world.map();
    let shroud_active = !world.fog().is_reveal_all(viewer_team);
    let pos_visible = |pt: Vec2Fx| {
        !shroud_active
            || world.player_fog_tile_state(vp, map.world_to_tile(pt)) == FogState::Visible
    };
    let source_hidden = (p.source_stealth || p.source_submerged)
        && world.unit(p.source).map_or_else(
            || {
                !is_stealth_fx_observable_for_player(
                    world,
                    viewer_team,
                    vp,
                    Some(p.team),
                    p.source_pos,
                )
            },
            |s| world.unit_visibility_for_player(vp, s.id) != UnitVisibility::Visible,
        );
    !source_hidden
        && (pos_visible(p.pos)
            || (matches!(p.kind, ProjectileKind::Beam | ProjectileKind::InstantHit)
                && pos_visible(p.target_pos)))
}

#[cfg(test)]
fn build_headless_render_snapshot(
    world: &SimWorld,
    sim_snap: &WorldRenderSnapshot,
    registry: &BakedRegistry,
    viewer_team: TeamId,
    respect_fog: bool,
    camera: Camera2D,
    time_secs: f32,
) -> RenderSnapshot {
    build_headless_render_snapshot_for_player(
        world,
        sim_snap,
        registry,
        viewer_team,
        None,
        respect_fog,
        camera,
        time_secs,
    )
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "translates deterministic SimWorld snapshot into fog-filtered RenderSnapshot with isolated player fog parity"
)]
fn build_headless_render_snapshot_for_player(
    world: &SimWorld,
    sim_snap: &WorldRenderSnapshot,
    registry: &BakedRegistry,
    viewer_team: TeamId,
    viewer_player: Option<PlayerId>,
    respect_fog: bool,
    camera: Camera2D,
    time_secs: f32,
) -> RenderSnapshot {
    let map = world.map();
    let tile_size = sim_snap.tile_size.to_f32().max(0.25);
    let shroud_active = respect_fog && !world.fog().is_reveal_all(viewer_team);
    let is_explicit_omni = !respect_fog || world.fog().is_explicit_reveal_all(viewer_team);
    let isolated_player =
        resolve_isolated_viewer_player(world, viewer_team, viewer_player, respect_fog);

    let tile_fog_state = |tile: rw_types::TilePos| -> FogState {
        if !shroud_active {
            FogState::Visible
        } else if let Some(vp) = isolated_player {
            world.player_fog_tile_state(vp, tile)
        } else {
            world.fog().tile_state(viewer_team, tile)
        }
    };
    let is_own_unit = |u_team: TeamId, u_owner: PlayerId| -> bool {
        isolated_player.map_or(u_team == viewer_team, |vp| u_owner == vp)
    };
    let unit_vis_for =
        |uid: rw_types::UnitId, u_team: TeamId, u_owner: PlayerId| -> UnitVisibility {
            if is_explicit_omni {
                return UnitVisibility::Visible;
            }
            if let Some(vp) = isolated_player {
                if u_owner == vp {
                    UnitVisibility::Visible
                } else {
                    world.unit_visibility_for_player(vp, uid)
                }
            } else if u_team == viewer_team {
                UnitVisibility::Visible
            } else {
                world.unit_visibility(viewer_team, uid)
            }
        };
    let is_pos_visible =
        |pos: Vec2Fx| !shroud_active || tile_fog_state(map.world_to_tile(pos)) == FogState::Visible;
    let is_stealth_observable = |actor_team: Option<TeamId>, anchor: Vec2Fx| -> bool {
        if is_explicit_omni {
            return true;
        }
        if let Some(vp) = isolated_player {
            is_stealth_fx_observable_for_player(world, viewer_team, vp, actor_team, anchor)
        } else {
            actor_team == Some(viewer_team)
                || is_fx_pos_stealth_detected(world, viewer_team, anchor)
        }
    };

    // Pre-index undetected enemy (or non-owned under isolated fog) stealth unit positions once per
    // frame to keep repair-beam redaction O(R * S_hidden) instead of scanning all units per beam.
    let hidden_stealth_positions: Vec<(f32, f32)> = if is_explicit_omni {
        Vec::new()
    } else {
        world
            .units()
            .dense_slice()
            .iter()
            .filter(|other| {
                !is_own_unit(other.team, other.owner)
                    && !other.is_embarked()
                    && other.is_stealth
                    && unit_vis_for(other.id, other.team, other.owner) != UnitVisibility::Visible
            })
            .map(|other| (other.pos.x.to_f32(), other.pos.y.to_f32()))
            .collect()
    };

    let mut units = Vec::with_capacity(sim_snap.units.len());
    let mut shields = Vec::new();
    let mut work_beams = Vec::new();
    let mut radar_blips = Vec::new();

    for u in &sim_snap.units {
        let vis = unit_vis_for(u.id, u.team, u.owner);

        let pos = [u.pos.x.to_f32(), u.pos.y.to_f32()];
        let accent = CYBERPUNK_HUD.team_color(world.config().team_color_index(u.team));

        match vis {
            UnitVisibility::Hidden => continue,
            UnitVisibility::RadarBlip => {
                radar_blips.push(RenderRadarBlip {
                    pos,
                    team: UNIDENTIFIED_RADAR_BLIP_TEAM,
                    domain: u.move_domain,
                    pulse_phase: (time_secs * 1.4 + (pos[0] * 0.17 + pos[1] * 0.23).abs()).fract(),
                    color: UNIDENTIFIED_RADAR_BLIP_COLOR,
                });
                continue;
            }
            UnitVisibility::Visible => {}
        }

        let proto = registry.unit(u.unit_type);
        let unit_profile = world.unit_profile(u.unit_type);
        let (
            chassis_shape,
            strategic_icon,
            trail_style,
            primary_color,
            secondary_color,
            radius,
            tier,
        ) = if let Some(p) = proto {
            let shape = infer_chassis_shape(p, unit_profile.role);
            let tier = unit_profile.tech_tier.clamp(1, 4);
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
        let is_walker = !world.unit_profile(u.unit_type).is_structure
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

        let turrets: Vec<RenderTurret> = u
            .turrets
            .iter()
            .enumerate()
            .map(|(t_idx, t)| {
                let dx = t.world_pos.x.to_f32() - pos[0];
                let dy = t.world_pos.y.to_f32() - pos[1];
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

        #[expect(clippy::cast_precision_loss, reason = "unit HP ratios fit in f32")]
        let hp_frac = if u.max_hp > 0 {
            (u.hp.max(0) as f32 / u.max_hp as f32).clamp(0.0, 1.0)
        } else {
            1.0
        };
        #[expect(clippy::cast_precision_loss, reason = "shield ratios fit in f32")]
        let shield_frac = if u.max_shield > 0 {
            (u.shield.max(0) as f32 / u.max_shield as f32).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let build_frac = f32::from(u.build_progress_pct) / 100.0;

        if shield_frac > 0.05 || u.shield_hit_flash_pct > 0 {
            shields.push(RenderShield {
                unit_id: Some(u.id),
                pos: [pos[0], pos[1] - u.altitude.to_f32() * 0.35],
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
            let targets_hidden_stealth = wb_kind.is_some()
                && !is_explicit_omni
                && !is_own_unit(u.team, u.owner)
                && hidden_stealth_positions.iter().any(|&(sx, sy)| {
                    (sx - target.x.to_f32()).abs() <= 0.5 && (sy - target.y.to_f32()).abs() <= 0.5
                });
            let target_visible =
                (is_own_unit(u.team, u.owner) || is_pos_visible(target)) && !targets_hidden_stealth;
            if let Some(kind) = wb_kind
                && target_visible
            {
                work_beams.push(RenderWorkBeam {
                    start: [pos[0], pos[1] - u.altitude.to_f32() * 0.35],
                    end: [target.x.to_f32(), target.y.to_f32()],
                    kind,
                    intensity: 1.0,
                });
            }
        }

        let speed = if u.is_moving {
            u.vel.x.to_f32().hypot(u.vel.y.to_f32()).max(1.2)
        } else {
            0.0
        };
        let altitude = u.altitude.to_f32().max(f32::from(u.altitude_q8) / 96.0);
        let bank_angle = (f32::from(u.bank_angle_q8) / 100.0).clamp(-1.0, 1.0);
        let is_own_or_omni = is_explicit_omni || is_own_unit(u.team, u.owner);
        let live_unit_state = world.unit(u.id);
        // Stock policy (`V07`): emit only active production/upgrade fraction on directly visible
        // completed producers while keeping queues, stockpiles, and capacitors owner/omni-only.
        let production_progress = if build_frac >= 0.99 {
            live_unit_state.map_or(0.0, |us| {
                if let Some(item) = us.production_queue.first()
                    && item.total_ticks > 0
                {
                    #[expect(
                        clippy::cast_precision_loss,
                        reason = "production tick counters fit comfortably in f32"
                    )]
                    let frac = item.progress_ticks as f32 / item.total_ticks as f32;
                    frac.clamp(0.02, 1.0)
                } else if let Some(upg) = &us.upgrade
                    && upg.total_ticks > 0
                {
                    #[expect(
                        clippy::cast_precision_loss,
                        reason = "upgrade tick counters fit comfortably in f32"
                    )]
                    let frac = upg.progress_ticks as f32 / upg.total_ticks as f32;
                    frac.clamp(0.02, 1.0)
                } else {
                    0.0
                }
            })
        } else {
            0.0
        };
        let anti_nuke_build_frac = if is_own_or_omni {
            live_unit_state.and_then(|st| {
                if st.anti_nuke_build_queue == 0 {
                    return None;
                }
                let build_ticks = world
                    .unit_profile(u.unit_type)
                    .anti_nuke_spec
                    .map_or(rw_sim::MODULAR_SPIDER_ANTI_NUKE_SPEC.build_ticks, |s| {
                        s.build_ticks
                    })
                    .max(1);
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "anti-nuke build tick counters fit comfortably in f32"
                )]
                let frac =
                    (st.anti_nuke_build_progress as f32 / build_ticks as f32).clamp(0.02, 1.0);
                Some(frac)
            })
        } else {
            None
        };
        let nuke_build_frac = if is_own_or_omni {
            live_unit_state.and_then(|st| {
                if st.nuke_build_queue == 0 {
                    return None;
                }
                let build_ticks = world
                    .unit_profile(u.unit_type)
                    .nuke_spec
                    .map_or(6_667, |s| s.build_ticks)
                    .max(1);
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "nuke build tick counters fit comfortably in f32"
                )]
                let frac = (st.nuke_build_progress as f32 / build_ticks as f32).clamp(0.02, 1.0);
                Some(frac)
            })
        } else {
            None
        };
        let laser_capacitor_frac = if is_own_or_omni {
            live_unit_state
                .filter(|st| !st.under_construction)
                .and_then(|st| {
                    let profile = world.unit_profile(u.unit_type);
                    let chassis_ld_active =
                        !profile.laser_defense_only_when_deployed || st.is_deployed;
                    let spec = chassis_ld_active
                        .then_some(profile.laser_defense)
                        .flatten()
                        .or_else(|| {
                            st.modular_has_laser
                                .then_some(rw_sim::MODULAR_SPIDER_LASER_SPEC)
                        })?;
                    if spec.max_energy_micros <= 0
                        || st.laser_energy_micros >= spec.max_energy_micros
                    {
                        return None;
                    }
                    #[expect(
                        clippy::cast_precision_loss,
                        reason = "laser defense capacitor micro-units ratio fits comfortably in f32"
                    )]
                    let frac = (st.laser_energy_micros.max(0) as f32
                        / spec.max_energy_micros as f32)
                        .clamp(0.02, 0.98);
                    Some(frac)
                })
        } else {
            None
        };
        let unit_role = world.unit_profile(u.unit_type).role;
        let special_charge_frac = if matches!(
            unit_role,
            rw_sim::UnitRole::Extractor { .. } | rw_sim::UnitRole::Fabricator { .. }
        ) {
            0.55 + 0.45 * f32::from(u.extractor_pulse_deg).to_radians().sin().abs()
        } else if chassis_shape == ChassisShape::Factory && build_frac >= 0.99 {
            production_progress
        } else if !is_own_or_omni {
            0.0
        } else if unit_role == rw_sim::UnitRole::AntiNuke {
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

        let unit_tile = map.clamp_tile(map.world_to_tile(u.pos));
        let in_water = u.move_domain == MoveDomain::Naval
            || (matches!(u.move_domain, MoveDomain::Hover | MoveDomain::Amphibious)
                && map.tile_at(unit_tile).is_some_and(is_water_terrain));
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
            trailing_hp_frac: None,
            shield_frac,
            build_frac,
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
            turrets,
            ..RenderUnit::default()
        });
    }

    let mut projectiles = Vec::with_capacity(sim_snap.projectiles.len());
    let mut beams = Vec::new();
    let mut explosions = Vec::new();
    let mut flame_streams = Vec::new();
    let mut muzzle_flashes = Vec::new();
    let mut water_wakes = Vec::new();
    let mut order_ripples = Vec::new();

    for p in &sim_snap.projectiles {
        let is_beam = matches!(p.kind, ProjectileKind::Beam | ProjectileKind::InstantHit);
        let proj_visible = if !respect_fog {
            true
        } else if let Some(vp) = isolated_player {
            is_isolated_projectile_visible(world, viewer_team, vp, p)
        } else {
            world.is_projectile_visible(viewer_team, p, false)
        };
        if !proj_visible {
            continue;
        }
        let pos = [p.pos.x.to_f32(), p.pos.y.to_f32()];
        let prev_pos = [p.prev_pos.x.to_f32(), p.prev_pos.y.to_f32()];
        let fallback_glow = CYBERPUNK_HUD.team_color(world.config().team_color_index(p.team));
        let wp_opt = projectile_weapon(world, registry, p);
        let (style, neon_glow, core_color, trail_width, is_torpedo) = if let Some(wp) = wp_opt {
            (
                wp.visual.style,
                wp.visual.neon_glow,
                wp.visual.core_color,
                wp.visual.trail_width.to_f32().clamp(0.08, 0.45),
                wp.kind == ProjectileKind::Homing && wp.traits.hits_submerged == Some(true),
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

        if is_beam {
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
        let angle = if dx * dx + dy * dy > 1e-12 {
            dy.atan2(dx)
        } else {
            p.vel.y.to_f32().atan2(p.vel.x.to_f32())
        };
        let arc_height = if style == WeaponVisualStyle::ArtilleryShell {
            let rem = (p.target_pos.x.to_f32() - pos[0]).hypot(p.target_pos.y.to_f32() - pos[1]);
            (rem * 0.22).clamp(0.15, 2.2)
        } else {
            0.0
        };
        projectiles.push(RenderProjectile {
            id: p.id,
            kind: p.kind,
            style,
            pos,
            prev_pos,
            angle,
            radius: if p.kind == ProjectileKind::Nuke {
                0.42
            } else {
                (trail_width * 0.9).clamp(0.12, 0.42)
            },
            trail_width,
            neon_glow,
            core_color,
            age_secs: 0.1,
            arc_height,
            is_torpedo,
        });
    }

    // Render fog-fair deterministic active visual effects, hiding cloaked enemy VFX unless
    // `stealth_detect` covers the tile, honoring isolated player fog (`P4AH-001`), and matching
    // desktop shroud/AntiNukeIntercept/OrderRipple parity (`P4AH-005`).
    for fx in &sim_snap.active_effects {
        let progress = if fx.max_ticks > 0 {
            (f32::from(fx.age_ticks) / f32::from(fx.max_ticks)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let fade = (1.0 - progress).clamp(0.0, 1.0);
        let stealth_gated = !is_explicit_omni
            && fx.actor_stealth
            && (isolated_player.is_some() || fx.actor_team != Some(viewer_team));

        match &fx.kind {
            VisualEffectKind::MuzzleFlash { pos, angle, style } => {
                let anchor = fx.actor_pos.unwrap_or(*pos);
                if stealth_gated && !is_stealth_observable(fx.actor_team, anchor) {
                    continue;
                }
                if shroud_active && !is_pos_visible(*pos) {
                    continue;
                }
                muzzle_flashes.push(RenderMuzzleFlash {
                    pos: [pos.x.to_f32(), pos.y.to_f32()],
                    angle: angle_fx_to_rad(*angle),
                    style: muzzle_style_from_weapon_style(*style),
                    intensity: fade.max(0.25),
                    scale: 1.0,
                });
            }
            VisualEffectKind::LightningArc { from, to, seed: _ } => {
                let anchor = fx.actor_pos.unwrap_or(*from);
                if stealth_gated && !is_stealth_observable(fx.actor_team, anchor) {
                    continue;
                }
                if shroud_active && !is_pos_visible(*from) && !is_pos_visible(*to) {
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
                let anchor = fx.actor_pos.unwrap_or(*from);
                if stealth_gated && !is_stealth_observable(fx.actor_team, anchor) {
                    continue;
                }
                if shroud_active && !is_pos_visible(*from) && !is_pos_visible(*to) {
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
                let anchor = fx.actor_pos.unwrap_or(*from);
                if stealth_gated && !is_stealth_observable(fx.actor_team, anchor) {
                    continue;
                }
                if shroud_active && !is_pos_visible(*from) && !is_pos_visible(*to) {
                    continue;
                }
                let w = width.to_f32().clamp(0.10, 0.55);
                let is_ld = w <= 0.16 && color.b() >= 200 && color.r() <= 80;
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
                if !matches!(tier, ExplosionTier::AntiNukeIntercept) {
                    let anchor = fx.actor_pos.unwrap_or(*pos);
                    if stealth_gated && !is_stealth_observable(fx.actor_team, anchor) {
                        continue;
                    }
                    if shroud_active && !is_pos_visible(*pos) {
                        continue;
                    }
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
                let anchor = fx.actor_pos.unwrap_or(*pos);
                if stealth_gated && !is_stealth_observable(fx.actor_team, anchor) {
                    continue;
                }
                if shroud_active && !is_pos_visible(*pos) {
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
                if !is_explicit_omni && *team != viewer_team {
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

    let mut fog_ghosts = Vec::new();
    if shroud_active {
        for rem in world.fog().remembered_structures(viewer_team) {
            if tile_fog_state(rem.tile) != FogState::Explored {
                continue;
            }
            let proto = registry.unit(rem.unit_type);
            let code_name = proto.map_or_else(String::new, |p| p.code_name.clone());
            let radius = proto.map_or_else(
                || (f32::from(rem.footprint_tiles.max(1)) * tile_size * 0.45).clamp(0.55, 2.2),
                |p| p.radius.to_f32().max(0.25),
            );
            fog_ghosts.push(RenderFogGhost {
                unit_type: rem.unit_type,
                code_name,
                team: rem.team,
                pos: [rem.world_pos.x.to_f32(), rem.world_pos.y.to_f32()],
                radius,
                is_complete: rem.is_complete,
            });
        }
    }

    let wrecks: Vec<RenderWreck> = sim_snap
        .wrecks
        .iter()
        .filter(|w| !shroud_active || is_pos_visible(w.pos))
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

    let fog = if shroud_active {
        if let Some(vp) = isolated_player {
            Some(decode_isolated_player_fog(world, vp, tile_size))
        } else {
            Some(decode_team_fog(
                sim_snap,
                viewer_team,
                tile_size,
                world.fog().is_terrain_revealed(),
            ))
        }
    } else {
        None
    };

    let props: Vec<RenderMapProp> = map
        .props
        .iter()
        .map(|p| {
            #[expect(clippy::cast_precision_loss, reason = "map tile coords <= 512")]
            let wx = (p.tile.x as f32 + 0.5 + f32::from(p.offset_x_q8) / 256.0) * tile_size;
            #[expect(clippy::cast_precision_loss, reason = "map tile coords <= 512")]
            let wy = (p.tile.y as f32 + 0.5 + f32::from(p.offset_y_q8) / 256.0) * tile_size;
            RenderMapProp {
                pos: [wx, wy],
                kind: map_prop_kind_to_render(p.kind),
                scale: (f32::from(p.scale_pct) / 100.0).clamp(0.4, 2.5),
                variant: p.variant,
            }
        })
        .collect();

    let trees: Vec<rw_render::RenderTree> = sim_snap
        .trees
        .iter()
        .filter_map(|t| {
            let state = tile_fog_state(map.world_to_tile(t.pos));
            if shroud_active && state == FogState::Unexplored {
                return None;
            }
            // P4AH-005: Never leak live felled tree states/angles under `Explored` shroud; render
            // intact tree appearance until the tile is actively `Visible` again.
            let reveal_felled = !shroud_active || state == FogState::Visible;
            Some(rw_render::RenderTree {
                pos: [t.pos.x.to_f32(), t.pos.y.to_f32()],
                tree_type: t.tree_type,
                sub_type: t.sub_type.unwrap_or(0),
                felled: reveal_felled && t.felled,
                fall_angle_rad: if reveal_felled {
                    f32::from(t.fall_angle_deg).to_radians()
                } else {
                    0.0
                },
            })
        })
        .collect();

    RenderSnapshot {
        tick: sim_snap.tick,
        time_secs,
        biome: sim_snap.biome,
        quality: RenderQuality::High,
        camera,
        dpi_scale: 1.0,
        map_width: u32::from(map.width),
        map_height: u32::from(map.height),
        tile_size,
        terrain: map.tiles.clone(),
        elevation: map.elevation.clone(),
        road_mask: map.road_mask.clone(),
        visual_material: map.visual_material.clone(),
        props,
        trees,
        units,
        projectiles,
        beams,
        explosions,
        flame_streams,
        order_ripples,
        muzzle_flashes,
        water_wakes,
        work_beams,
        shields,
        wrecks,
        fog,
        fog_ghosts,
        radar_blips,
        range_rings: Vec::new(),
        always_show_hp_bars: false,
        show_unit_waypoints: true,
        ..RenderSnapshot::default()
    }
}

fn angle_fx_to_rad(angle: AngleFx) -> f32 {
    f32::from(angle.to_raw()) * (TAU / 65_536.0)
}

fn is_fx_pos_stealth_detected(world: &SimWorld, viewer_team: TeamId, pos: Vec2Fx) -> bool {
    let tile = world.map().world_to_tile(pos);
    world.fog().is_tile_stealth_detected(viewer_team, tile)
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
            let cell = match world.player_fog_tile_state(viewer_player, rw_types::TilePos { x, y })
            {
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

fn projectile_weapon<'a>(
    world: &SimWorld,
    registry: &'a BakedRegistry,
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
        let mut candidates = registry.weapons.iter().filter(|w| w.kind == shot.kind);
        let candidate = candidates.next()?;
        return candidates.next().is_none().then_some(candidate);
    }
    weapon
}

fn muzzle_style_from_weapon(weapon: &rw_types::WeaponProto) -> MuzzleFlashStyle {
    if weapon.traits.ramped_reload_ticks.is_some() {
        return MuzzleFlashStyle::Minigun;
    }
    if weapon.traits.is_flame == Some(true) {
        return MuzzleFlashStyle::Flame;
    }
    muzzle_style_from_weapon_style(weapon.visual.style)
}

const fn muzzle_style_from_weapon_style(style: WeaponVisualStyle) -> MuzzleFlashStyle {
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

fn decode_team_fog(
    sim_snap: &WorldRenderSnapshot,
    viewer_team: TeamId,
    tile_size: f32,
    terrain_revealed: bool,
) -> RenderFogGrid {
    let w = u32::from(sim_snap.map_width);
    let h = u32::from(sim_snap.map_height);
    let total = (w as usize).saturating_mul(h as usize);
    let Some(tf) = sim_snap.fog.iter().find(|f| f.team == viewer_team) else {
        // Fail closed when `viewer_team` has no fog entry: render an all-unexplored shroud.
        return RenderFogGrid {
            width: w,
            height: h,
            cell_size: tile_size,
            cells: vec![FogVisibility::Unexplored as u8; total],
        };
    };
    let fallback = if terrain_revealed {
        FogVisibility::Explored as u8
    } else {
        FogVisibility::Unexplored as u8
    };
    let mut cells = vec![fallback; total];
    for (idx, slot) in cells.iter_mut().enumerate() {
        let word = idx / 64;
        let bit = 1_u64 << (idx % 64);
        if tf.visible.get(word).is_some_and(|w_val| (w_val & bit) != 0) {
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
    RenderFogGrid {
        width: w,
        height: h,
        cell_size: tile_size,
        cells,
    }
}

fn infer_chassis_shape(proto: &rw_types::UnitProto, role: rw_sim::UnitRole) -> ChassisShape {
    match role {
        rw_sim::UnitRole::Extractor { .. } => ChassisShape::Extractor,
        rw_sim::UnitRole::NukeSilo | rw_sim::UnitRole::AntiNuke => ChassisShape::NukeSilo,
        rw_sim::UnitRole::Factory
        | rw_sim::UnitRole::CommandCenter
        | rw_sim::UnitRole::Fabricator { .. } => ChassisShape::Factory,
        rw_sim::UnitRole::Turret | rw_sim::UnitRole::LaserDefense | rw_sim::UnitRole::Radar => {
            ChassisShape::Turret
        }
        rw_sim::UnitRole::Builder => ChassisShape::Builder,
        rw_sim::UnitRole::Transport
            if proto.visual.strategic_icon != StrategicIcon::Experimental =>
        {
            ChassisShape::Transport
        }
        _ => ChassisShape::from(proto.visual.silhouette),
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

/// Checks if a terrain kind is water-like (exported helper for render/map checks).
#[must_use]
pub const fn is_water_terrain(kind: TerrainKind) -> bool {
    matches!(
        kind,
        TerrainKind::DeepWater | TerrainKind::ShallowWater | TerrainKind::AcidSwamp
    )
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use rw_sim::{
        MapData, ProjectileSnapshot, SimWorld, VisualEffectKind, VisualEffectSnapshot,
        default_cyberpunk_registry, unit_ids,
    };
    use rw_types::{AngleFx, Fixed, MatchConfig, ProjectileId, WeaponId, WeaponVisualStyle};

    use super::*;

    fn core_render_world() -> (SimWorld, Arc<BakedRegistry>) {
        let mods = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods");
        let reg = rw_modding::ModLoader::new()
            .load_directory(&mods)
            .unwrap()
            .registry;
        let reg = Arc::new(reg);
        let world = SimWorld::with_world(
            MapData::flat_industrial(20, 20),
            reg.clone(),
            9,
            2,
            MatchConfig::default_skirmish(9, "render_test"),
        );
        (world, reg)
    }

    #[test]
    fn core_portrait_emblems_match_profiles_and_special_roles() {
        let (world, reg) = core_render_world();
        let atlas = rw_render::global_unit_atlas();
        for proto in &reg.units {
            let entry = atlas.entry_by_slug(&proto.code_name).unwrap();
            let profile = world.unit_profile(proto.id);
            let expected = if profile.sandbox_only {
                "SBX"
            } else if proto.visual.strategic_icon == StrategicIcon::Experimental {
                "EXP"
            } else {
                match profile.tech_tier {
                    1 => "T1",
                    2 => "T2",
                    3 => "T3",
                    _ => "EXP",
                }
            };
            assert_eq!(entry.portrait_emblem, expected, "{}", proto.code_name);
        }
    }

    #[test]
    fn headless_wrecks_select_each_core_hull_without_overrides() {
        let (world, reg) = core_render_world();
        let mut snap = world.snapshot();
        let atlas = rw_render::global_unit_atlas();
        let mut expected = Vec::new();
        for &name in rw_render::VANILLA_CORE_UNIT_SLUGS {
            let unit_type = reg.unit_by_code_name(name).unwrap().id;
            let tile = atlas.entry_by_slug(name).unwrap().chassis_tile;
            expected.push(tile);
            snap.wrecks.push(rw_sim::WreckSnapshot {
                id: rw_sim::WreckId::new(u32::from(tile), 1),
                unit_type,
                pos: Vec2Fx::from_ints(10, 10),
                heading: AngleFx::ZERO,
                remaining_credits: 10,
                max_credits: 10,
            });
        }
        let scene = build_headless_render_snapshot(
            &world,
            &snap,
            &reg,
            TeamId(0),
            false,
            Camera2D::new([10., 10.], 24.),
            0.,
        );
        let frame = rw_render::prepare_frame(&scene, 200, 200);
        let tiles: Vec<_> = frame
            .instances
            .iter()
            .filter(|i| i.kind() == rw_render::batch::KIND_WRECK)
            .map(rw_render::GpuInstance::subkind)
            .collect();
        assert_eq!(tiles, expected);
    }

    #[test]
    fn headless_snapshot_preserves_every_core_unit_radius() {
        let team = TeamId(0);
        let (mut world, reg) = core_render_world();
        for p in &reg.units {
            world
                .spawn_unit(team, p.id, Vec2Fx::from_ints(10, 10))
                .unwrap();
        }
        let camera = Camera2D::new([10., 10.], 30.);
        let scene = build_headless_render_snapshot(
            &world,
            &world.snapshot(),
            &reg,
            team,
            false,
            camera,
            0.0,
        );
        assert_eq!(scene.units.len(), reg.units.len());
        for drawn in &scene.units {
            let body = world.unit(drawn.id).unwrap();
            assert_eq!(
                drawn.radius.to_bits(),
                body.radius.to_f32().to_bits(),
                "{}",
                drawn.code_name
            );
        }
    }

    #[test]
    fn base64_encoder_matches_rfc4648_vectors() {
        assert_eq!(encode_base64(b""), "");
        assert_eq!(encode_base64(b"f"), "Zg==");
        assert_eq!(encode_base64(b"fo"), "Zm8=");
        assert_eq!(encode_base64(b"foo"), "Zm9v");
        assert_eq!(encode_base64(b"foob"), "Zm9vYg==");
        assert_eq!(encode_base64(b"fooba"), "Zm9vYmE=");
        assert_eq!(encode_base64(b"foobar"), "Zm9vYmFy");
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies cloaked VFX, own/enemy OrderRipple, and dual-endpoint beam visibility in one fixture"
    )]
    fn headless_render_snapshot_filters_cloaked_effects_order_ripples_and_beam_targets() {
        let map = MapData::flat_industrial(64, 64);
        let reg = Arc::new(default_cyberpunk_registry());
        let mut cfg = MatchConfig::default_skirmish(9001, "fx_fog_test");
        cfg.elevation_tactics = true;
        cfg.set_fog_mode(rw_types::FogMode::Los);
        let mut world = SimWorld::with_world(map, Arc::clone(&reg), 9001, 2, cfg);

        // Team 0 Tank at (10, 10) gives direct vision over (10, 10) with ZERO stealth_detect.
        let _ = world.spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(10, 10));
        let _ = world.step(&[]);

        let mut sim_snap = world.snapshot();
        // 1. Cloaked enemy muzzle flash inside normal sight without detector -> MUST be hidden!
        sim_snap.active_effects.push(VisualEffectSnapshot {
            kind: VisualEffectKind::MuzzleFlash {
                pos: Vec2Fx::from_ints(11, 10),
                angle: AngleFx::ZERO,
                style: WeaponVisualStyle::KineticTracer,
            },
            age_ticks: 0,
            max_ticks: 8,
            actor_team: Some(TeamId(1)),
            actor_stealth: true,
            actor_pos: None,
        });
        // 2. Non-cloaked enemy explosion inside normal sight -> MUST be rendered!
        sim_snap.active_effects.push(VisualEffectSnapshot {
            kind: VisualEffectKind::Explosion {
                pos: Vec2Fx::from_ints(11, 10),
                radius: Fixed::from_int(2),
                tier: ExplosionTier::Medium,
            },
            age_ticks: 1,
            max_ticks: 10,
            actor_team: Some(TeamId(1)),
            actor_stealth: false,
            actor_pos: None,
        });
        // 3. Viewer's OWN OrderRipple in pitch-black fog (55, 55) -> MUST be rendered!
        sim_snap.active_effects.push(VisualEffectSnapshot {
            kind: VisualEffectKind::OrderRipple {
                team: TeamId(0),
                pos: Vec2Fx::from_ints(55, 55),
                kind: OrderRippleKind::Move,
            },
            age_ticks: 0,
            max_ticks: 15,
            actor_team: Some(TeamId(0)),
            actor_stealth: false,
            actor_pos: None,
        });
        // 4. Enemy OrderRipple on visible tile (10, 10) -> MUST be hidden!
        sim_snap.active_effects.push(VisualEffectSnapshot {
            kind: VisualEffectKind::OrderRipple {
                team: TeamId(1),
                pos: Vec2Fx::from_ints(10, 10),
                kind: OrderRippleKind::Attack,
            },
            age_ticks: 0,
            max_ticks: 15,
            actor_team: Some(TeamId(1)),
            actor_stealth: false,
            actor_pos: None,
        });
        // 5. Enemy beam projectile firing from fog (40, 40) to visible target_pos (10, 10) ->
        //    MUST be rendered because `p.target_pos` is visible!
        sim_snap.projectiles.push(ProjectileSnapshot {
            creation_seq: 1,
            apex_reached: false,
            id: ProjectileId::new(1, 0),
            weapon_id: WeaponId(0),
            kind: ProjectileKind::Beam,
            team: TeamId(1),
            source: rw_types::UnitId::new(999, 0),
            source_stealth: false,
            source_submerged: false,
            source_pos: Vec2Fx::from_ints(40, 40),
            pos: Vec2Fx::from_ints(40, 40),
            prev_pos: Vec2Fx::from_ints(40, 40),
            vel: Vec2Fx::ZERO,
            target_pos: Vec2Fx::from_ints(10, 10),
            splash_radius: Fixed::ZERO,
        });
        // 6. Enemy beam completely inside fog (40, 40) -> (50, 50) -> MUST be hidden!
        sim_snap.projectiles.push(ProjectileSnapshot {
            creation_seq: 2,
            apex_reached: false,
            id: ProjectileId::new(2, 0),
            weapon_id: WeaponId(0),
            kind: ProjectileKind::Beam,
            team: TeamId(1),
            source: rw_types::UnitId::new(999, 0),
            source_stealth: false,
            source_submerged: false,
            source_pos: Vec2Fx::from_ints(40, 40),
            pos: Vec2Fx::from_ints(40, 40),
            prev_pos: Vec2Fx::from_ints(40, 40),
            vel: Vec2Fx::ZERO,
            target_pos: Vec2Fx::from_ints(50, 50),
            splash_radius: Fixed::ZERO,
        });

        let camera = Camera2D::new([32.0, 32.0], 4.0);
        let rsnap =
            build_headless_render_snapshot(&world, &sim_snap, &reg, TeamId(0), true, camera, 1.0);

        assert!(
            rsnap.muzzle_flashes.is_empty(),
            "cloaked enemy muzzle flash without stealth_detect must be hidden"
        );
        assert_eq!(
            rsnap.explosions.len(),
            1,
            "visible non-cloaked explosion must render"
        );
        assert_eq!(
            rsnap.order_ripples.len(),
            1,
            "viewer's own fog OrderRipple must render and enemy OrderRipple must be hidden"
        );
        assert!((rsnap.order_ripples[0].pos[0] - 55.0).abs() < 0.01);
        assert_eq!(
            rsnap.beams.len(),
            1,
            "beam with visible target_pos must render and fully-fogged beam must be hidden"
        );

        // Once Team 0 has a completed stealth detector covering (11, 10), cloaked VFX becomes visible!
        let _ = world.spawn_unit(TeamId(0), unit_ids::RADAR_TOWER, Vec2Fx::from_ints(10, 11));
        for _ in 0..8 {
            let _ = world.step(&[]);
        }
        let rsnap_det =
            build_headless_render_snapshot(&world, &sim_snap, &reg, TeamId(0), true, camera, 1.0);
        assert_eq!(
            rsnap_det.muzzle_flashes.len(),
            1,
            "cloaked enemy muzzle flash with active stealth_detect must render"
        );
    }

    #[test]
    fn render_shield_populates_unit_id_and_applies_airborne_altitude_offset() {
        use std::sync::Arc;

        use rw_sim::{MapData, SimWorld, default_cyberpunk_registry, unit_ids};
        use rw_types::{Fixed, MatchConfig, TeamId, Vec2Fx};

        let map = MapData::flat_industrial(32, 32);
        let reg = Arc::new(default_cyberpunk_registry());
        let cfg = MatchConfig::default_skirmish(9002, "shield_altitude_test");
        let mut world = SimWorld::with_world(map, Arc::clone(&reg), 9002, 2, cfg);

        let uid = world
            .spawn_unit(TeamId(0), unit_ids::GUNSHIP, Vec2Fx::from_ints(16, 16))
            .expect("spawn gunship");
        let _ = world.step(&[]);

        let mut sim_snap = world.snapshot();
        let unit_snap = sim_snap
            .units
            .iter_mut()
            .find(|u| u.id == uid)
            .expect("unit snapshot");
        unit_snap.max_shield = 500;
        unit_snap.shield = 400;
        unit_snap.altitude = Fixed::from_int(4);
        let expected_x = unit_snap.pos.x.to_f32();
        let expected_y = unit_snap.pos.y.to_f32() - 4.0 * 0.35;

        let camera = Camera2D::new([16.0, 16.0], 4.0);
        let rsnap =
            build_headless_render_snapshot(&world, &sim_snap, &reg, TeamId(0), false, camera, 1.0);
        assert_eq!(rsnap.shields.len(), 1);
        let shield = &rsnap.shields[0];
        assert_eq!(shield.unit_id, Some(uid));
        assert!((shield.pos[0] - expected_x).abs() < 1e-4);
        assert!(
            (shield.pos[1] - expected_y).abs() < 1e-4,
            "expected elevated shield pos[1] == {expected_y}, got {}",
            shield.pos[1]
        );
    }

    #[test]
    fn w16_radar_blips_use_neutral_unidentified_color_and_team_in_3_team_ffa() {
        let map = MapData::flat_industrial(80, 80);
        let reg = Arc::new(default_cyberpunk_registry());
        let mut cfg = MatchConfig::default_skirmish(16001, "ffa_radar_blip_test");
        cfg.elevation_tactics = true;
        cfg.set_fog_mode(rw_types::FogMode::Los);
        cfg.players = vec![
            rw_types::PlayerSlot {
                id: rw_types::PlayerId(0),
                team: TeamId(0),
                name: String::from("P0"),
                control: rw_types::PlayerControl::Human,
                color_index: 0,
            },
            rw_types::PlayerSlot {
                id: rw_types::PlayerId(1),
                team: TeamId(1),
                name: String::from("P1"),
                control: rw_types::PlayerControl::Ai,
                color_index: 1,
            },
            rw_types::PlayerSlot {
                id: rw_types::PlayerId(2),
                team: TeamId(2),
                name: String::from("P2"),
                control: rw_types::PlayerControl::Ai,
                color_index: 2,
            },
        ];
        let mut world = SimWorld::with_world(map, Arc::clone(&reg), 16001, 3, cfg);

        // Team 0 Radar Tower at (10, 10) covers (36, 10) and (10, 36) via radar (outside direct sight).
        let _ = world.spawn_unit(TeamId(0), unit_ids::RADAR_TOWER, Vec2Fx::from_ints(10, 10));
        let _ = world.spawn_unit(TeamId(1), unit_ids::TANK, Vec2Fx::from_ints(36, 10));
        let _ = world.spawn_unit(TeamId(2), unit_ids::TANK, Vec2Fx::from_ints(10, 36));
        let _ = world.step(&[]);

        let sim_snap = world.snapshot();
        let camera = Camera2D::new([40.0, 40.0], 4.0);
        let rsnap =
            build_headless_render_snapshot(&world, &sim_snap, &reg, TeamId(0), true, camera, 2.5);

        assert_eq!(
            rsnap.radar_blips.len(),
            2,
            "both distant enemy tanks in radar range must produce radar blips"
        );
        let team1_accent = CYBERPUNK_HUD.team_color(world.config().team_color_index(TeamId(1)));
        let team2_accent = CYBERPUNK_HUD.team_color(world.config().team_color_index(TeamId(2)));
        for blip in &rsnap.radar_blips {
            assert_eq!(
                blip.team, UNIDENTIFIED_RADAR_BLIP_TEAM,
                "radar blip must never leak enemy TeamId"
            );
            assert_eq!(
                blip.color, UNIDENTIFIED_RADAR_BLIP_COLOR,
                "radar blip must use neutral unidentified color"
            );
            assert_ne!(blip.color, team1_accent);
            assert_ne!(blip.color, team2_accent);
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies both cloaked stealth and hidden submerged enemy projectile redaction under respect_fog"
    )]
    fn w16_render_snapshot_hides_stealth_and_submerged_enemy_projectiles_under_fog() {
        // 1. Cloaked enemy unit firing inside Team 0's direct sight (NO stealth detector).
        let map = MapData::flat_industrial(64, 64);
        let reg = Arc::new(default_cyberpunk_registry());
        let mut cfg = MatchConfig::default_skirmish(16002, "stealth_proj_test");
        cfg.elevation_tactics = true;
        cfg.set_fog_mode(rw_types::FogMode::Los);
        let mut world = SimWorld::with_world(map, Arc::clone(&reg), 16002, 2, cfg);

        // `LAND_FACTORY` has direct sight without stealth detection (`detects_stealth_range == 0`).
        let viewer_fac = world
            .spawn_unit(TeamId(0), unit_ids::LAND_FACTORY, Vec2Fx::from_ints(12, 12))
            .expect("spawn viewer factory");
        let stealth_enemy = world
            .spawn_unit(
                TeamId(1),
                unit_ids::STEALTH_STRIKER,
                Vec2Fx::from_ints(18, 12),
            )
            .expect("spawn stealth_striker");
        let _ = world.step(&[rw_sim::SimCommand::Player {
            player: rw_types::PlayerId(1),
            command: rw_types::PlayerCommand::AttackTarget {
                units: vec![stealth_enemy],
                target: viewer_fac,
                queued: false,
            },
        }]);
        assert!(world.unit(stealth_enemy).expect("stealth").is_stealth);
        assert_eq!(
            world.unit_visibility(TeamId(0), stealth_enemy),
            UnitVisibility::Hidden,
            "stealth_striker must be hidden without a stealth detector"
        );

        let mut saw_live_projectile = false;
        let camera = Camera2D::new([15.0, 12.0], 8.0);
        for _ in 0..40 {
            let _ = world.step(&[]);
            let sim_snap = world.snapshot();
            if sim_snap.projectiles.iter().any(|p| p.team == TeamId(1)) {
                saw_live_projectile = true;
                let rsnap_fog = build_headless_render_snapshot(
                    &world,
                    &sim_snap,
                    &reg,
                    TeamId(0),
                    true,
                    camera,
                    1.0,
                );
                let rsnap_omni = build_headless_render_snapshot(
                    &world,
                    &sim_snap,
                    &reg,
                    TeamId(0),
                    false,
                    camera,
                    1.0,
                );
                assert!(
                    rsnap_fog.projectiles.is_empty() && rsnap_fog.beams.is_empty(),
                    "cloaked enemy projectile without stealth detector must be hidden under respect_fog"
                );
                assert!(
                    !rsnap_omni.projectiles.is_empty() || !rsnap_omni.beams.is_empty(),
                    "omniscient snapshot must still see the live projectile"
                );
                break;
            }
        }
        assert!(
            saw_live_projectile,
            "stealth enemy tank must fire at least one live projectile"
        );

        // Once Team 0 has a stealth detector covering the cloaked shooter, its projectile renders!
        let _ = world.spawn_unit(TeamId(0), unit_ids::RADAR_TOWER, Vec2Fx::from_ints(14, 12));
        let mut saw_detected_projectile = false;
        for _ in 0..80 {
            let _ = world.step(&[]);
            let sim_snap = world.snapshot();
            if sim_snap.projectiles.iter().any(|p| p.team == TeamId(1)) {
                let rsnap_det = build_headless_render_snapshot(
                    &world,
                    &sim_snap,
                    &reg,
                    TeamId(0),
                    true,
                    camera,
                    2.0,
                );
                if !rsnap_det.projectiles.is_empty() || !rsnap_det.beams.is_empty() {
                    saw_detected_projectile = true;
                    break;
                }
            }
        }
        assert!(
            saw_detected_projectile,
            "cloaked enemy projectile must render once stealth detector reveals the shooter"
        );

        // 2. Submerged enemy submarine outside direct sight firing into a visible tile (e.g.
        //    at a 3rd team's ship inside Team 0's sight) must have its projectile hidden.
        let mut ocean = MapData::flat_industrial(64, 64);
        ocean.tiles.fill(TerrainKind::DeepWater);
        let mut reg_ocean_val = default_cyberpunk_registry();
        if let Some(ship_proto) = reg_ocean_val
            .units
            .iter_mut()
            .find(|u| u.id == unit_ids::NAVAL_DESTROYER)
        {
            ship_proto.sight_range = Fixed::from_int(5);
        }
        let reg_ocean = Arc::new(reg_ocean_val);
        let mut cfg_ocean = MatchConfig::default_skirmish(16003, "sub_proj_test");
        cfg_ocean.set_fog_mode(rw_types::FogMode::Los);
        cfg_ocean.players.push(rw_types::PlayerSlot {
            id: rw_types::PlayerId(2),
            team: TeamId(2),
            name: String::from("P2"),
            control: rw_types::PlayerControl::Ai,
            color_index: 2,
        });
        let mut ocean_world =
            SimWorld::with_world(ocean, Arc::clone(&reg_ocean), 16003, 3, cfg_ocean);
        let viewer_ship = ocean_world
            .spawn_unit(
                TeamId(0),
                unit_ids::NAVAL_DESTROYER,
                Vec2Fx::from_ints(12, 32),
            )
            .expect("spawn team 0 destroyer");
        let target_ship = ocean_world
            .spawn_unit(
                TeamId(2),
                unit_ids::NAVAL_DESTROYER,
                Vec2Fx::from_ints(15, 32),
            )
            .expect("spawn team 2 destroyer");
        let sub = ocean_world
            .spawn_unit(TeamId(1), unit_ids::SUBMARINE, Vec2Fx::from_ints(22, 32))
            .expect("spawn enemy submarine");
        let _ = ocean_world.step(&[
            rw_sim::SimCommand::Player {
                player: rw_types::PlayerId(0),
                command: rw_types::PlayerCommand::SetStance {
                    units: vec![viewer_ship],
                    stance: rw_types::Stance::HoldFire,
                },
            },
            rw_sim::SimCommand::Player {
                player: rw_types::PlayerId(2),
                command: rw_types::PlayerCommand::SetStance {
                    units: vec![target_ship],
                    stance: rw_types::Stance::HoldFire,
                },
            },
            rw_sim::SimCommand::SetSubmerged {
                team: TeamId(1),
                units: vec![sub],
                submerged: true,
            },
        ]);
        for _ in 0..45 {
            let _ = ocean_world.step(&[]);
        }
        assert!(
            ocean_world.unit(sub).expect("sub").is_submerged,
            "submarine must be submerged in DeepWater after gradual RW dive"
        );
        let _ = ocean_world.step(&[rw_sim::SimCommand::Player {
            player: rw_types::PlayerId(1),
            command: rw_types::PlayerCommand::AttackTarget {
                units: vec![sub],
                target: target_ship,
                queued: false,
            },
        }]);
        let mut saw_hidden_sub_projectile = false;
        for _ in 0..80 {
            let _ = ocean_world.step(&[]);
            if ocean_world.unit_visibility(TeamId(0), sub) == UnitVisibility::Hidden
                && ocean_world
                    .projectiles()
                    .dense_slice()
                    .iter()
                    .any(|p| p.source == sub)
            {
                saw_hidden_sub_projectile = true;
                let snap = ocean_world.snapshot();
                let rsnap = build_headless_render_snapshot(
                    &ocean_world,
                    &snap,
                    &reg_ocean,
                    TeamId(0),
                    true,
                    Camera2D::new([17.0, 32.0], 8.0),
                    1.0,
                );
                assert!(
                    rsnap.projectiles.is_empty(),
                    "hidden submerged enemy submarine projectile must not render under respect_fog"
                );
                break;
            }
        }
        assert!(
            saw_hidden_sub_projectile,
            "submerged enemy submarine must fire while hidden so shooter-visibility guard is verified"
        );
    }

    #[test]
    fn w16_regular_fog_with_revealed_map_renders_explored_terrain_and_hides_unvisited_enemies() {
        let map = MapData::flat_industrial(64, 64);
        let reg = Arc::new(default_cyberpunk_registry());
        let mut cfg = MatchConfig::default_skirmish(16004, "regular_revealed_map_test");
        cfg.set_fog_mode(rw_types::FogMode::Regular);
        cfg.revealed_map = true;
        let mut world = SimWorld::with_world(map, Arc::clone(&reg), 16004, 2, cfg);

        let _ = world.spawn_unit(TeamId(0), unit_ids::TANK, Vec2Fx::from_ints(8, 8));
        let enemy = world
            .spawn_unit(TeamId(1), unit_ids::TANK, Vec2Fx::from_ints(56, 56))
            .expect("spawn distant enemy");
        let _ = world.step(&[]);

        assert!(world.fog().is_terrain_revealed());
        assert_eq!(
            world.unit_visibility(TeamId(0), enemy),
            UnitVisibility::Hidden,
            "FogMode::Regular + revealed_map must still hide enemies on unvisited tiles"
        );

        let sim_snap = world.snapshot();
        let rsnap = build_headless_render_snapshot(
            &world,
            &sim_snap,
            &reg,
            TeamId(0),
            true,
            Camera2D::new([32.0, 32.0], 4.0),
            1.0,
        );
        let fog_grid = rsnap
            .fog
            .as_ref()
            .expect("FogMode::Regular + revealed_map must still emit RenderFogGrid");
        let w = fog_grid.width as usize;
        // Unvisited tile (56, 56) must render as Explored (terrain revealed), NOT Unexplored shroud!
        assert_eq!(
            fog_grid.cells[56 * w + 56],
            FogVisibility::Explored as u8,
            "unvisited tile under Regular + revealed_map must be FogVisibility::Explored"
        );
        // Visited tile (8, 8) near Team 0 must render as Visible!
        assert_eq!(
            fog_grid.cells[8 * w + 8],
            FogVisibility::Visible as u8,
            "visited tile near Team 0 must be FogVisibility::Visible"
        );
        // Distant enemy unit on unvisited tile (56, 56) MUST stay hidden!
        assert!(
            rsnap.units.iter().all(|u| u.id != enemy),
            "distant enemy on unvisited tile must NOT render under Regular + revealed_map"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies special_charge_frac across energy-pool units, completed factories, and fog redaction"
    )]
    fn w17_render_snapshot_populates_special_charge_frac_for_energy_units_and_factories() {
        use std::path::Path;

        use rw_modding::ModLoader;
        use rw_sim::SimCommand;
        use rw_types::{PlayerCommand, PlayerId};

        let mods_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods");
        let pack = ModLoader::new()
            .load_directory(&mods_dir)
            .expect("load mods/core");
        let reg = Arc::new(pack.registry.clone());

        let mut map = MapData::flat_industrial(64, 64);
        for y in 40..=55 {
            for x in 10..=30 {
                let _ = map.set_tile(rw_types::TilePos::new(x, y), TerrainKind::DeepWater);
            }
        }
        let mut cfg = MatchConfig::default_skirmish(17001, "w17_special_charge_test");
        cfg.set_fog_mode(rw_types::FogMode::Los);
        cfg.starting_credits = 50_000;
        let mut world = SimWorld::with_world(map, Arc::clone(&reg), 17001, 2, cfg);

        let resolve = |slug: &str| {
            reg.unit_by_code_name(slug)
                .unwrap_or_else(|| panic!("missing unit '{slug}'"))
                .id
        };

        // Spawn all 9 energy-pool units on Team 0 and verify non-zero energy fraction propagates.
        let energy_slugs = [
            ("bomber", 10, 10),
            ("fire_bee", 12, 10),
            ("missile_airship", 14, 10),
            ("aa_beam_gunship", 16, 10),
            ("nautilus", 16, 46),
            ("plasma_mech", 18, 10),
            ("heavy_missile_ship", 20, 46),
            ("flying_mech", 22, 10),
            ("robot_crab", 24, 10),
        ];
        let mut energy_ids = Vec::new();
        for (slug, x, y) in energy_slugs {
            let uid = world
                .spawn_unit(TeamId(0), resolve(slug), Vec2Fx::from_ints(x, y))
                .unwrap_or_else(|| panic!("spawn {slug}"));
            energy_ids.push((slug, uid));
        }

        // Spawn completed producing factory + idle factory on Team 0, and a visible producing factory on Team 1.
        let prod_fac = world
            .spawn_unit(
                TeamId(0),
                resolve("land_factory_t1"),
                Vec2Fx::from_ints(12, 20),
            )
            .expect("spawn prod factory");
        let idle_fac = world
            .spawn_unit(
                TeamId(0),
                resolve("land_factory_t1"),
                Vec2Fx::from_ints(18, 20),
            )
            .expect("spawn idle factory");
        let enemy_fac = world
            .spawn_unit(
                TeamId(1),
                resolve("land_factory_t1"),
                Vec2Fx::from_ints(12, 24),
            )
            .expect("spawn enemy factory");

        let _ = world.step(&[
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::QueueProduction {
                    factory: prod_fac,
                    unit_type: resolve("tank"),
                    count: 1,
                },
            },
            SimCommand::Player {
                player: PlayerId(1),
                command: PlayerCommand::QueueProduction {
                    factory: enemy_fac,
                    unit_type: resolve("tank"),
                    count: 1,
                },
            },
        ]);
        for _ in 0..30 {
            let _ = world.step(&[]);
        }

        let sim_snap = world.snapshot();
        let camera = Camera2D::new([20.0, 24.0], 8.0);
        let rsnap_fog =
            build_headless_render_snapshot(&world, &sim_snap, &reg, TeamId(0), true, camera, 1.0);
        let rsnap_omni =
            build_headless_render_snapshot(&world, &sim_snap, &reg, TeamId(0), false, camera, 1.0);

        for (slug, uid) in &energy_ids {
            let ru = rsnap_fog
                .units
                .iter()
                .find(|u| u.id == *uid)
                .unwrap_or_else(|| panic!("missing rendered unit '{slug}'"));
            assert!(
                ru.special_charge_frac > 0.0,
                "energy-pool unit '{slug}' must populate special_charge_frac > 0, got {}",
                ru.special_charge_frac
            );
        }

        let r_prod = rsnap_fog
            .units
            .iter()
            .find(|u| u.id == prod_fac)
            .expect("prod factory");
        assert!(r_prod.build_frac >= 0.99);
        assert!(
            r_prod.special_charge_frac > 0.01 && r_prod.special_charge_frac <= 1.0,
            "producing completed factory must populate special_charge_frac, got {}",
            r_prod.special_charge_frac
        );

        let r_idle = rsnap_fog
            .units
            .iter()
            .find(|u| u.id == idle_fac)
            .expect("idle factory");
        assert_eq!(
            r_idle.special_charge_frac, 0.0,
            "idle completed factory must have special_charge_frac == 0.0"
        );

        let r_enemy_fog = rsnap_fog
            .units
            .iter()
            .find(|u| u.id == enemy_fac)
            .expect("visible enemy factory under fog");
        assert!(
            r_enemy_fog.production_progress > 0.01 && r_enemy_fog.special_charge_frac > 0.01,
            "directly visible enemy factory exposes active production_progress under V07"
        );
        let r_enemy_omni = rsnap_omni
            .units
            .iter()
            .find(|u| u.id == enemy_fac)
            .expect("enemy factory omniscient");
        assert!(
            r_enemy_omni.special_charge_frac > 0.01,
            "omniscient render must still show enemy factory production progress"
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies W18 render_frame enemy nuke FoW redaction, idle silo 0.0, mobile_turret shape, laser capacitor bar, and production_progress across all producer/upgrade/revert types"
    )]
    fn w18_render_frame_nuke_fow_mobile_turret_laser_cap_and_production_progress() {
        use std::path::Path;

        use rw_modding::ModLoader;
        use rw_sim::SimCommand;
        use rw_types::{PlayerCommand, PlayerId};

        fn find_u<'a>(
            snap: &'a RenderSnapshot,
            id: rw_types::UnitId,
            label: &str,
        ) -> &'a RenderUnit {
            snap.units
                .iter()
                .find(|u| u.id == id)
                .unwrap_or_else(|| panic!("missing rendered unit '{label}'"))
        }

        let mods_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods");
        let pack = ModLoader::new()
            .load_directory(&mods_dir)
            .expect("load mods/core");
        let reg = Arc::new(pack.registry.clone());

        let mut map = MapData::flat_industrial(80, 80);
        for y in 48..=72 {
            for x in 8..=48 {
                let _ = map.set_tile(rw_types::TilePos::new(x, y), TerrainKind::DeepWater);
            }
        }
        let mut cfg = MatchConfig::default_skirmish(18001, "w18_render_frame_test");
        cfg.set_fog_mode(rw_types::FogMode::Los);
        cfg.nukes_enabled = true;
        cfg.starting_credits = 200_000;
        let mut world = SimWorld::with_world(map, Arc::clone(&reg), 18001, 2, cfg);

        let resolve = |slug: &str| {
            reg.unit_by_code_name(slug)
                .unwrap_or_else(|| panic!("missing unit '{slug}'"))
                .id
        };

        // 1. Own idle nuke_launcher + anti_nuke_defense -> MUST return 0.0 (NOT 0.2)!
        let own_idle_nuke = world
            .spawn_unit(
                TeamId(0),
                resolve("nuke_launcher"),
                Vec2Fx::from_ints(10, 10),
            )
            .expect("spawn own idle nuke");
        let own_idle_anti = world
            .spawn_unit(
                TeamId(0),
                resolve("anti_nuke_defense"),
                Vec2Fx::from_ints(14, 10),
            )
            .expect("spawn own idle anti_nuke");

        // Visible enemy nuke_launcher (stockpiled) + anti_nuke_defense (stockpiled + building) inside Team 0 sight.
        let _spotter = world
            .spawn_unit(TeamId(0), resolve("builder"), Vec2Fx::from_ints(20, 14))
            .expect("spawn spotter");
        let enemy_nuke = world
            .spawn_unit(
                TeamId(1),
                resolve("nuke_launcher"),
                Vec2Fx::from_ints(20, 10),
            )
            .expect("spawn enemy nuke");
        let enemy_anti = world
            .spawn_unit(
                TeamId(1),
                resolve("anti_nuke_defense"),
                Vec2Fx::from_ints(24, 10),
            )
            .expect("spawn enemy anti_nuke");

        // 2. mobile_turret (live + wreck) -> excluded from ChassisShape::Turret!
        let mt_live = world
            .spawn_unit(
                TeamId(0),
                resolve("mobile_turret"),
                Vec2Fx::from_ints(12, 16),
            )
            .expect("spawn live mobile_turret");
        let mt_dead = world
            .spawn_unit(
                TeamId(0),
                resolve("mobile_turret"),
                Vec2Fx::from_ints(16, 16),
            )
            .expect("spawn mobile_turret for wreck");

        // 3. Laser Defense T1/T2 capacitor drain (own + visible enemy) -> own shows drained frac, enemy redacted!
        let own_ld1 = world
            .spawn_unit(
                TeamId(0),
                resolve("laser_defense_t1"),
                Vec2Fx::from_ints(36, 16),
            )
            .expect("spawn own laser_defense_t1");
        let own_ld2_full = world
            .spawn_unit(
                TeamId(0),
                resolve("laser_defense_t2"),
                Vec2Fx::from_ints(10, 20),
            )
            .expect("spawn full laser_defense_t2");
        let enemy_ld1 = world
            .spawn_unit(
                TeamId(1),
                resolve("laser_defense_t1"),
                Vec2Fx::from_ints(42, 16),
            )
            .expect("spawn enemy laser_defense_t1");
        // Give both guns the same short turn so both lasers drain during production.
        let enemy_arty = world
            .spawn_unit(TeamId(1), resolve("artillery"), Vec2Fx::from_ints(29, 20))
            .expect("spawn enemy artillery");
        let own_arty = world
            .spawn_unit(TeamId(0), resolve("artillery"), Vec2Fx::from_ints(35, 20))
            .expect("spawn own artillery");

        // 4. Non-factory producers (command_center, carrier, flying_fortress, nautilus, heavy_missile_ship)
        //    + upgrading (extractor_t1) + reverting (extractor_reinforced) structures + enemy carrier/extractor.
        let cc = world
            .spawn_unit(
                TeamId(0),
                resolve("command_center"),
                Vec2Fx::from_ints(12, 28),
            )
            .expect("spawn cc");
        let carrier = world
            .spawn_unit(TeamId(0), resolve("carrier"), Vec2Fx::from_ints(16, 56))
            .expect("spawn carrier");
        let ff = world
            .spawn_unit(
                TeamId(0),
                resolve("flying_fortress"),
                Vec2Fx::from_ints(20, 28),
            )
            .expect("spawn flying_fortress");
        let naut = world
            .spawn_unit(TeamId(0), resolve("nautilus"), Vec2Fx::from_ints(24, 56))
            .expect("spawn nautilus");
        let hms = world
            .spawn_unit(
                TeamId(0),
                resolve("heavy_missile_ship"),
                Vec2Fx::from_ints(32, 56),
            )
            .expect("spawn heavy_missile_ship");
        let ext_upg = world
            .spawn_unit(
                TeamId(0),
                resolve("extractor_t1"),
                Vec2Fx::from_ints(12, 34),
            )
            .expect("spawn extractor_t1");
        let ext_rev = world
            .spawn_unit(
                TeamId(0),
                resolve("extractor_reinforced"),
                Vec2Fx::from_ints(16, 34),
            )
            .expect("spawn extractor_reinforced");
        let enemy_carrier = world
            .spawn_unit(TeamId(1), resolve("carrier"), Vec2Fx::from_ints(20, 56))
            .expect("spawn enemy carrier");
        let enemy_ext_upg = world
            .spawn_unit(
                TeamId(1),
                resolve("extractor_t1"),
                Vec2Fx::from_ints(20, 34),
            )
            .expect("spawn enemy extractor_t1");

        let first_producible = |slug: &str| {
            let ut = resolve(slug);
            *world
                .unit_profile(ut)
                .can_produce
                .first()
                .unwrap_or_else(|| panic!("producer '{slug}' must have can_produce entries"))
        };

        let _ = world.step(&[
            SimCommand::SandboxStockpileOrdnance {
                unit: enemy_nuke,
                count: 1,
            },
            SimCommand::SandboxStockpileOrdnance {
                unit: enemy_anti,
                count: 1,
            },
            SimCommand::QueueAntiNuke {
                team: TeamId(1),
                launcher: enemy_anti,
                count: 1,
            },
            SimCommand::SandboxDestroyUnit { unit: mt_dead },
            SimCommand::Player {
                player: PlayerId(1),
                command: PlayerCommand::AttackTarget {
                    units: vec![enemy_arty],
                    target: own_ld1,
                    queued: false,
                },
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::AttackTarget {
                    units: vec![own_arty],
                    target: enemy_ld1,
                    queued: false,
                },
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::QueueProduction {
                    factory: cc,
                    unit_type: first_producible("command_center"),
                    count: 1,
                },
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::QueueProduction {
                    factory: carrier,
                    unit_type: first_producible("carrier"),
                    count: 1,
                },
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::QueueProduction {
                    factory: ff,
                    unit_type: first_producible("flying_fortress"),
                    count: 1,
                },
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::QueueProduction {
                    factory: naut,
                    unit_type: first_producible("nautilus"),
                    count: 1,
                },
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::QueueProduction {
                    factory: hms,
                    unit_type: first_producible("heavy_missile_ship"),
                    count: 1,
                },
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::UpgradeStructure {
                    structure: ext_upg,
                    target_type: resolve("extractor_t2"),
                },
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::RevertStructure { structure: ext_rev },
            },
            SimCommand::Player {
                player: PlayerId(1),
                command: PlayerCommand::QueueProduction {
                    factory: enemy_carrier,
                    unit_type: first_producible("carrier"),
                    count: 1,
                },
            },
            SimCommand::Player {
                player: PlayerId(1),
                command: PlayerCommand::UpgradeStructure {
                    structure: enemy_ext_upg,
                    target_type: resolve("extractor_t2"),
                },
            },
        ]);

        // Step until both own and enemy laser defenses intercept at least one shell (draining capacitors).
        let ld_max = world
            .unit_profile(resolve("laser_defense_t1"))
            .laser_defense
            .expect("laser_defense_t1 spec")
            .max_energy_micros;
        let mut both_drained = false;
        for _ in 0..180 {
            let _ = world.step(&[]);
            let own_e = world
                .unit(own_ld1)
                .map_or(ld_max, |u| u.laser_energy_micros);
            let en_e = world
                .unit(enemy_ld1)
                .map_or(ld_max, |u| u.laser_energy_micros);
            if own_e < ld_max && en_e < ld_max {
                both_drained = true;
                break;
            }
        }
        assert!(
            both_drained,
            "both own and enemy laser_defense_t1 must intercept artillery shells and drain capacitor"
        );

        let sim_snap = world.snapshot();
        let camera = Camera2D::new([30.0, 34.0], 8.0);
        let rsnap_fog =
            build_headless_render_snapshot(&world, &sim_snap, &reg, TeamId(0), true, camera, 2.0);
        let rsnap_omni =
            build_headless_render_snapshot(&world, &sim_snap, &reg, TeamId(0), false, camera, 2.0);

        // Idle silos return exact 0.0 (not 0.2).
        assert_eq!(
            find_u(&rsnap_fog, own_idle_nuke, "own_idle_nuke").special_charge_frac,
            0.0
        );
        assert_eq!(
            find_u(&rsnap_fog, own_idle_anti, "own_idle_anti").special_charge_frac,
            0.0
        );

        // Visible enemy silos are redacted to 0.0 under respect_fog: true, visible under omni!
        assert_eq!(
            find_u(&rsnap_fog, enemy_nuke, "enemy_nuke_fog").special_charge_frac,
            0.0,
            "enemy nuke_launcher charge/stockpile must be redacted under respect_fog"
        );
        assert_eq!(
            find_u(&rsnap_fog, enemy_anti, "enemy_anti_fog").special_charge_frac,
            0.0,
            "enemy anti_nuke_defense charge/stockpile must be redacted under respect_fog"
        );
        assert!(find_u(&rsnap_omni, enemy_nuke, "enemy_nuke_omni").special_charge_frac > 0.9);
        assert!(find_u(&rsnap_omni, enemy_anti, "enemy_anti_omni").special_charge_frac > 0.0);

        // mobile_turret excluded from ChassisShape::Turret on both live unit and wreck!
        let r_mt = find_u(&rsnap_fog, mt_live, "mobile_turret");
        assert_eq!(r_mt.chassis_shape, ChassisShape::Spider);
        assert!(r_mt.is_walker);
        assert!(
            rsnap_fog
                .wrecks
                .iter()
                .any(|w| w.chassis_shape == ChassisShape::Spider),
            "mobile_turret wreck must use Spider chassis shape, not Turret"
        );
        assert!(
            rsnap_fog
                .wrecks
                .iter()
                .all(|w| w.chassis_shape != ChassisShape::Turret)
        );

        // Laser Defense capacitor bar: own drained > 0 & < 1, own full == 0, enemy drained redacted!
        let r_own_ld1 = find_u(&rsnap_fog, own_ld1, "own_ld1");
        assert!(
            r_own_ld1.special_charge_frac > 0.0 && r_own_ld1.special_charge_frac < 1.0,
            "drained own laser_defense_t1 must populate capacitor fraction, got {}",
            r_own_ld1.special_charge_frac
        );
        assert_eq!(
            find_u(&rsnap_fog, own_ld2_full, "own_ld2_full").special_charge_frac,
            0.0,
            "full laser_defense_t2 must not show drained capacitor bar"
        );
        assert_eq!(
            find_u(&rsnap_fog, enemy_ld1, "enemy_ld1_fog").special_charge_frac,
            0.0,
            "enemy laser_defense_t1 capacitor drain must be redacted under respect_fog"
        );
        let r_enemy_ld1_omni = find_u(&rsnap_omni, enemy_ld1, "enemy_ld1_omni");
        assert!(
            r_enemy_ld1_omni.special_charge_frac > 0.0
                && r_enemy_ld1_omni.special_charge_frac < 1.0,
            "omniscient render must expose enemy drained laser capacitor"
        );

        // production_progress populated for all own non-factory producers + upgrading/reverting structures!
        for (id, label) in [
            (cc, "command_center"),
            (carrier, "carrier"),
            (ff, "flying_fortress"),
            (naut, "nautilus"),
            (hms, "heavy_missile_ship"),
            (ext_upg, "extractor_t1_upgrading"),
            (ext_rev, "extractor_reinforced_reverting"),
        ] {
            let ru = find_u(&rsnap_fog, id, label);
            assert!(
                ru.production_progress > 0.0 && ru.production_progress <= 1.0,
                "own '{label}' must populate production_progress > 0, got {}",
                ru.production_progress
            );
        }
        // Directly visible enemy completed producers expose active production_progress (`V07`)
        // while silos, stockpiles, and laser capacitors remain strictly redacted above.
        assert!(find_u(&rsnap_fog, enemy_carrier, "enemy_carrier_fog").production_progress > 0.0);
        assert!(find_u(&rsnap_fog, enemy_ext_upg, "enemy_ext_upg_fog").production_progress > 0.0);
        assert!(find_u(&rsnap_omni, enemy_carrier, "enemy_carrier_omni").production_progress > 0.0);
        assert!(find_u(&rsnap_omni, enemy_ext_upg, "enemy_ext_upg_omni").production_progress > 0.0);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies W19 P2-7 live nuke_build_frac for 2nd nuke + early ticks 1..66, ModularSpider AntiNuke > LaserDefense priority, LaserDefense fallback, and strict enemy FoW redaction"
    )]
    #[expect(
        clippy::cast_precision_loss,
        reason = "build tick and capacitor ratios fit comfortably in f32"
    )]
    fn w19_p2_7_nuke_build_frac_modular_spider_priority_and_enemy_fow_redaction() {
        use std::path::Path;

        use rw_modding::ModLoader;
        use rw_sim::{ModularSlotAction, ModularSlotKind, SimCommand};
        use rw_types::{PlayerCommand, PlayerId};

        fn find_u<'a>(
            snap: &'a RenderSnapshot,
            id: rw_types::UnitId,
            label: &str,
        ) -> &'a RenderUnit {
            snap.units
                .iter()
                .find(|u| u.id == id)
                .unwrap_or_else(|| panic!("missing rendered unit '{label}'"))
        }

        let mods_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mods");
        let pack = ModLoader::new()
            .load_directory(&mods_dir)
            .expect("load mods/core");
        let reg = Arc::new(pack.registry.clone());

        let map = MapData::flat_industrial(80, 80);
        let mut cfg = MatchConfig::default_skirmish(19_207, "w19_p2_7_render_frame");
        cfg.set_fog_mode(rw_types::FogMode::Los);
        cfg.nukes_enabled = true;
        cfg.starting_credits = 400_000;
        let mut world = SimWorld::with_world(map, Arc::clone(&reg), 19_207, 2, cfg);

        let resolve = |slug: &str| {
            reg.unit_by_code_name(slug)
                .unwrap_or_else(|| panic!("missing unit '{slug}'"))
                .id
        };

        // 1. Own nuke_launcher with stored_nukes == 1 actively building a 2nd nuke.
        let own_silo_second = world
            .spawn_unit(
                TeamId(0),
                resolve("nuke_launcher"),
                Vec2Fx::from_ints(10, 10),
            )
            .expect("spawn own silo building 2nd nuke");

        // 2. Own nuke_launcher on early tick (progress inside 1..33 so nuke_charge_pct rounds to 0).
        let own_silo_early = world
            .spawn_unit(
                TeamId(0),
                resolve("nuke_launcher"),
                Vec2Fx::from_ints(16, 10),
            )
            .expect("spawn own early-tick silo");

        // 3. Visible enemy nuke_launcher (stored_nukes == 1 + building 2nd nuke) inside Team 0 sight.
        let _spotter = world
            .spawn_unit(TeamId(0), resolve("builder"), Vec2Fx::from_ints(24, 14))
            .expect("spawn spotter");
        let enemy_silo_second = world
            .spawn_unit(
                TeamId(1),
                resolve("nuke_launcher"),
                Vec2Fx::from_ints(24, 10),
            )
            .expect("spawn enemy silo building 2nd nuke");

        // 4. Own ModularSpider with BOTH AntiNuke (building) + LaserDefense (drained) -> AntiNuke wins!
        let own_spider_both = world
            .spawn_unit(
                TeamId(0),
                resolve("modular_spider"),
                Vec2Fx::from_ints(20, 36),
            )
            .expect("spawn own spider with both modules");

        // 5. Own ModularSpider with AntiNuke installed (NOT building) + LaserDefense (drained) -> LaserDefense fallback!
        let own_spider_ld_only = world
            .spawn_unit(
                TeamId(0),
                resolve("modular_spider"),
                Vec2Fx::from_ints(20, 52),
            )
            .expect("spawn own spider for laser defense fallback");

        // 6. Visible enemy ModularSpider with BOTH AntiNuke (building) + LaserDefense (drained) -> redacted under FoW!
        let enemy_spider_both = world
            .spawn_unit(
                TeamId(1),
                resolve("modular_spider"),
                Vec2Fx::from_ints(48, 36),
            )
            .expect("spawn enemy spider with both modules");
        let _spider_spotter = world
            .spawn_unit(TeamId(0), resolve("builder"), Vec2Fx::from_ints(46, 42))
            .expect("spawn spider spotter");

        // Install AntiNuke + LaserDefense on all 3 spiders and allow the two 1,000-tick installs to finish.
        let _ = world.step(&[
            SimCommand::ModularSlotAction {
                team: TeamId(0),
                spider: own_spider_both,
                slot_index: 0,
                action: ModularSlotAction::Install(ModularSlotKind::AntiNuke),
            },
            SimCommand::ModularSlotAction {
                team: TeamId(0),
                spider: own_spider_both,
                slot_index: 1,
                action: ModularSlotAction::Install(ModularSlotKind::LaserDefense),
            },
            SimCommand::ModularSlotAction {
                team: TeamId(0),
                spider: own_spider_ld_only,
                slot_index: 0,
                action: ModularSlotAction::Install(ModularSlotKind::AntiNuke),
            },
            SimCommand::ModularSlotAction {
                team: TeamId(0),
                spider: own_spider_ld_only,
                slot_index: 1,
                action: ModularSlotAction::Install(ModularSlotKind::LaserDefense),
            },
            SimCommand::ModularSlotAction {
                team: TeamId(1),
                spider: enemy_spider_both,
                slot_index: 0,
                action: ModularSlotAction::Install(ModularSlotKind::AntiNuke),
            },
            SimCommand::ModularSlotAction {
                team: TeamId(1),
                spider: enemy_spider_both,
                slot_index: 1,
                action: ModularSlotAction::Install(ModularSlotKind::LaserDefense),
            },
        ]);
        world.step_ticks(2_005);

        // Spawn artilleries and setup silos AFTER modular installation finishes so capacitors & nuke queues are fresh.
        let enemy_arty_for_both = world
            .spawn_unit(TeamId(1), resolve("artillery"), Vec2Fx::from_ints(30, 36))
            .expect("spawn enemy artillery for own_spider_both");
        let enemy_arty_for_ld = world
            .spawn_unit(TeamId(1), resolve("artillery"), Vec2Fx::from_ints(30, 52))
            .expect("spawn enemy artillery for own_spider_ld_only");
        let own_arty_for_enemy = world
            .spawn_unit(TeamId(0), resolve("artillery"), Vec2Fx::from_ints(38, 36))
            .expect("spawn own artillery for enemy_spider_both");
        let _ = world.step(&[
            SimCommand::SandboxStockpileOrdnance {
                unit: own_silo_second,
                count: 1,
            },
            SimCommand::QueueNukeMissile {
                team: TeamId(0),
                silo: own_silo_second,
                count: 1,
            },
            SimCommand::SandboxStockpileOrdnance {
                unit: enemy_silo_second,
                count: 1,
            },
            SimCommand::QueueNukeMissile {
                team: TeamId(1),
                silo: enemy_silo_second,
                count: 1,
            },
        ]);

        // Queue anti-nukes on `own_spider_both` & `enemy_spider_both` (NOT on `own_spider_ld_only`),
        // and fire artillery so every spider's LaserDefense capacitor drains.
        let _ = world.step(&[
            SimCommand::QueueAntiNuke {
                team: TeamId(0),
                launcher: own_spider_both,
                count: 1,
            },
            SimCommand::QueueAntiNuke {
                team: TeamId(1),
                launcher: enemy_spider_both,
                count: 1,
            },
            SimCommand::Player {
                player: PlayerId(1),
                command: PlayerCommand::AttackTarget {
                    units: vec![enemy_arty_for_both],
                    target: own_spider_both,
                    queued: false,
                },
            },
            SimCommand::Player {
                player: PlayerId(1),
                command: PlayerCommand::AttackTarget {
                    units: vec![enemy_arty_for_ld],
                    target: own_spider_ld_only,
                    queued: false,
                },
            },
            SimCommand::Player {
                player: PlayerId(0),
                command: PlayerCommand::AttackTarget {
                    units: vec![own_arty_for_enemy],
                    target: enemy_spider_both,
                    queued: false,
                },
            },
        ]);

        let spider_ld_max = rw_sim::MODULAR_SPIDER_LASER_SPEC.max_energy_micros;
        let mut all_drained = false;
        for _ in 0..240 {
            let _ = world.step(&[]);
            let e1 = world
                .unit(own_spider_both)
                .map_or(spider_ld_max, |u| u.laser_energy_micros);
            let e2 = world
                .unit(own_spider_ld_only)
                .map_or(spider_ld_max, |u| u.laser_energy_micros);
            let e3 = world
                .unit(enemy_spider_both)
                .map_or(spider_ld_max, |u| u.laser_energy_micros);
            if e1 < spider_ld_max && e2 < spider_ld_max && e3 < spider_ld_max {
                all_drained = true;
                break;
            }
        }
        assert!(
            all_drained,
            "all three ModularSpiders must intercept artillery shells to drain LaserDefense capacitors"
        );

        // Now queue 1st nuke on `own_silo_early` and step 5 ticks so progress is in early 1..66
        // where integer `nuke_charge_pct` still rounds to 0!
        let _ = world.step(&[SimCommand::QueueNukeMissile {
            team: TeamId(0),
            silo: own_silo_early,
            count: 1,
        }]);
        for _ in 0..5 {
            let _ = world.step(&[]);
        }

        let sim_snap = world.snapshot();
        let camera = Camera2D::new([30.0, 34.0], 8.0);
        let rsnap_fog =
            build_headless_render_snapshot(&world, &sim_snap, &reg, TeamId(0), true, camera, 1.0);
        let rsnap_omni =
            build_headless_render_snapshot(&world, &sim_snap, &reg, TeamId(0), false, camera, 1.0);

        // Verify `own_silo_second`: stored_nukes == 1 (so snapshot nuke_charge_pct == 100),
        // yet live render reports active 2nd-nuke `nuke_build_frac` (NOT snapped to 1.0!).
        let st_second = world.unit(own_silo_second).expect("own_silo_second state");
        let snap_second = sim_snap
            .units
            .iter()
            .find(|u| u.id == own_silo_second)
            .expect("own_silo_second snap");
        assert_eq!(snap_second.stored_nukes, 1);
        assert_eq!(snap_second.nuke_charge_pct, 100);
        assert!(st_second.nuke_build_queue >= 1 && st_second.nuke_build_progress > 0);
        let nuke_build_ticks = world
            .unit_profile(st_second.unit_type)
            .nuke_spec
            .expect("nuke_spec")
            .build_ticks
            .max(1);
        let expected_second =
            (st_second.nuke_build_progress as f32 / nuke_build_ticks as f32).clamp(0.02, 1.0);
        assert!(
            expected_second < 0.5,
            "2nd nuke progress should be well below 1.0, got {expected_second}"
        );
        let r_second = find_u(&rsnap_fog, own_silo_second, "own_silo_second");
        assert!(
            (r_second.special_charge_frac - expected_second).abs() < 1e-4,
            "silo with stored_nukes >= 1 building 2nd nuke must show live nuke_build_frac ({expected_second}), not 1.0; got {}",
            r_second.special_charge_frac
        );

        // Verify `own_silo_early`: ticks 1..66 of 1st nuke where integer `nuke_charge_pct == 0`
        // MUST show `>= 0.02` (clamped live `nuke_build_frac`), NOT `0.0`!
        let st_early = world.unit(own_silo_early).expect("own_silo_early state");
        let snap_early = sim_snap
            .units
            .iter()
            .find(|u| u.id == own_silo_early)
            .expect("own_silo_early snap");
        assert_eq!(snap_early.stored_nukes, 0);
        assert_eq!(
            snap_early.nuke_charge_pct, 0,
            "early ticks of 1st nuke must round nuke_charge_pct to 0"
        );
        assert!(st_early.nuke_build_queue >= 1 && st_early.nuke_build_progress > 0);
        let r_early = find_u(&rsnap_fog, own_silo_early, "own_silo_early");
        assert!(
            (r_early.special_charge_frac - 0.02).abs() < 1e-4,
            "early tick 1..66 of 1st nuke must show 0.02 live build progress, not 0.0; got {}",
            r_early.special_charge_frac
        );

        // Verify `own_spider_both`: BOTH AntiNuke building AND LaserDefense drained ->
        // AntiNuke takes precedence over LaserDefense (matching snapshot_bridge.rs:885)!
        let st_spider_both = world.unit(own_spider_both).expect("own_spider_both state");
        assert!(
            st_spider_both.anti_nuke_build_queue > 0 && st_spider_both.anti_nuke_build_progress > 0
        );
        assert!(st_spider_both.laser_energy_micros < spider_ld_max);
        let expected_an = (st_spider_both.anti_nuke_build_progress as f32
            / rw_sim::MODULAR_SPIDER_ANTI_NUKE_SPEC.build_ticks as f32)
            .clamp(0.02, 1.0);
        let expected_ld = (st_spider_both.laser_energy_micros.max(0) as f32 / spider_ld_max as f32)
            .clamp(0.02, 0.98);
        assert!(
            (expected_an - expected_ld).abs() > 0.1,
            "test precondition: anti_nuke ({expected_an}) and laser ({expected_ld}) fractions must differ distinctly"
        );
        let r_spider_both = find_u(&rsnap_fog, own_spider_both, "own_spider_both");
        assert!(
            (r_spider_both.special_charge_frac - expected_an).abs() < 1e-4,
            "ModularSpider with both AntiNuke and LaserDefense must prioritize AntiNuke ({expected_an}) over LaserDefense ({expected_ld}), got {}",
            r_spider_both.special_charge_frac
        );

        // Verify `own_spider_ld_only`: when NOT building AntiNuke, LaserDefense fallback still renders!
        let st_spider_ld = world
            .unit(own_spider_ld_only)
            .expect("own_spider_ld_only state");
        assert_eq!(st_spider_ld.anti_nuke_build_queue, 0);
        assert!(st_spider_ld.laser_energy_micros < spider_ld_max);
        let expected_ld_only = (st_spider_ld.laser_energy_micros.max(0) as f32
            / spider_ld_max as f32)
            .clamp(0.02, 0.98);
        let r_spider_ld = find_u(&rsnap_fog, own_spider_ld_only, "own_spider_ld_only");
        assert!(
            (r_spider_ld.special_charge_frac - expected_ld_only).abs() < 1e-4,
            "ModularSpider not building AntiNuke must fall back to LaserDefense ({expected_ld_only}), got {}",
            r_spider_ld.special_charge_frac
        );

        // Verify strict enemy FoW redaction: BOTH visible enemy silo (building 2nd nuke) and
        // visible enemy ModularSpider (AntiNuke building + LaserDefense drained) MUST be 0.0 under fog,
        // while omniscient view exposes their exact unified fractions!
        assert_eq!(
            find_u(&rsnap_fog, enemy_silo_second, "enemy_silo_second_fog").special_charge_frac,
            0.0,
            "visible enemy silo building 2nd nuke must be redacted to 0.0 under respect_fog"
        );
        assert_eq!(
            find_u(&rsnap_fog, enemy_spider_both, "enemy_spider_both_fog").special_charge_frac,
            0.0,
            "visible enemy ModularSpider indicators must be redacted to 0.0 under respect_fog"
        );
        let r_enemy_silo_omni = find_u(&rsnap_omni, enemy_silo_second, "enemy_silo_second_omni");
        assert!(
            r_enemy_silo_omni.special_charge_frac >= 0.02
                && r_enemy_silo_omni.special_charge_frac < 0.5,
            "omniscient render must show enemy silo's live 2nd-nuke build progress, got {}",
            r_enemy_silo_omni.special_charge_frac
        );
        let st_enemy_spider = world
            .unit(enemy_spider_both)
            .expect("enemy_spider_both state");
        let expected_enemy_an = (st_enemy_spider.anti_nuke_build_progress as f32
            / rw_sim::MODULAR_SPIDER_ANTI_NUKE_SPEC.build_ticks as f32)
            .clamp(0.02, 1.0);
        let r_enemy_spider_omni = find_u(&rsnap_omni, enemy_spider_both, "enemy_spider_both_omni");
        assert!(
            (r_enemy_spider_omni.special_charge_frac - expected_enemy_an).abs() < 1e-4,
            "omniscient render must show enemy ModularSpider AntiNuke priority ({expected_enemy_an}), got {}",
            r_enemy_spider_omni.special_charge_frac
        );
    }

    #[test]
    fn hcli002_hcli004_enemy_work_beam_fog_gating_reveal_all_and_hover_in_water() {
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .unwrap()
            .join("mods");
        let pack = rw_modding::ModLoader::new().load_directory(&root).unwrap();
        let reg = Arc::new(pack.registry);

        let mut map = MapData::flat_industrial(48, 48);
        for y in 20..30 {
            for x in 20..30 {
                map.set_tile(rw_types::TilePos::new(x, y), TerrainKind::DeepWater);
            }
        }
        let mut cfg = MatchConfig::default_skirmish(3141, "render_hcli002_hcli004");
        cfg.set_fog_mode(rw_types::FogMode::Los);
        let mut world = SimWorld::with_world(map, Arc::clone(&reg), 3141, 2, cfg);

        let spotter_ty = reg.unit_by_code_name("core:tank").unwrap().id;
        let repair_bay_ty = reg.unit_by_code_name("core:repair_bay").unwrap().id;
        let hover_ty = reg.unit_by_code_name("core:hovertank").unwrap().id;
        let silo_ty = reg.unit_by_code_name("core:nuke_launcher").unwrap().id;

        // Place Team 0 tank at (6, 10) (sight 14t -> sees up to x=20).
        // Place Team 1 repair_bay at (18, 10) (dist 12t -> VISIBLE!) repairing a damaged enemy
        // tank at (23, 10) (dist 17t -> HIDDEN in fog!).
        let _spotter = world
            .spawn_unit(TeamId(0), spotter_ty, Vec2Fx::from_ints(6, 10))
            .unwrap();
        let enemy_bay = world
            .spawn_unit(TeamId(1), repair_bay_ty, Vec2Fx::from_ints(18, 10))
            .unwrap();
        let enemy_damaged = world
            .spawn_unit(TeamId(1), spotter_ty, Vec2Fx::from_ints(23, 10))
            .unwrap();
        let own_hover = world
            .spawn_unit(TeamId(0), hover_ty, Vec2Fx::from_ints(24, 24))
            .unwrap();
        let enemy_silo = world
            .spawn_unit(TeamId(1), silo_ty, Vec2Fx::from_ints(14, 10))
            .unwrap();

        let _ = world.step(&[
            rw_sim::SimCommand::SandboxSetHealth {
                unit: enemy_damaged,
                hp: 50,
                shield: None,
            },
            rw_sim::SimCommand::SandboxStockpileOrdnance {
                unit: enemy_silo,
                count: 1,
            },
        ]);
        for _ in 0..10 {
            let _ = world.step(&[]);
        }

        // HCLI-002: Enemy repair_bay is visible, target at (23, 10) is NOT visible -> work beam MUST be suppressed under fog!
        let mut snap = world.snapshot();
        // Force work_beam_target onto enemy_bay in snapshot to verify fog gating deterministically.
        if let Some(bay_snap) = snap.units.iter_mut().find(|u| u.id == enemy_bay) {
            bay_snap.work_beam_target = Some(Vec2Fx::from_ints(23, 10));
            bay_snap.work_beam_kind = work_beam_kind::REPAIR;
        }
        let cam = Camera2D::new([24.0, 24.0], 8.0);
        let rsnap_fog =
            build_headless_render_snapshot(&world, &snap, &reg, TeamId(0), true, cam, 0.2);
        assert!(
            rsnap_fog.work_beams.is_empty(),
            "enemy work_beam targeting hidden fog tile MUST be suppressed: {:?}",
            rsnap_fog.work_beams
        );

        // HCLI-004: Hover unit over DeepWater MUST have `in_water == true`!
        let hover_render = rsnap_fog
            .units
            .iter()
            .find(|u| u.id == own_hover)
            .expect("own hovertank visible");
        assert!(
            hover_render.in_water,
            "Hover unit on DeepWater must set RenderUnit.in_water = true"
        );

        // HCLI-004: Under `SandboxRevealFog(true)` (`is_reveal_all`), `is_own_or_omni` becomes true
        // so enemy nuke silo exposes its stockpiled `special_charge_frac == 1.0` matching `build_headless_presentation`!
        let _ = world.step(&[rw_sim::SimCommand::SandboxRevealFog {
            team: TeamId(0),
            enabled: true,
        }]);
        let snap_rev = world.snapshot();
        let rsnap_rev =
            build_headless_render_snapshot(&world, &snap_rev, &reg, TeamId(0), true, cam, 0.3);
        let silo_render = rsnap_rev
            .units
            .iter()
            .find(|u| u.id == enemy_silo)
            .expect("enemy silo visible under reveal_all");
        assert!(
            (silo_render.special_charge_frac - 1.0).abs() < 1e-4,
            "is_reveal_all must align is_own_or_omni so enemy silo charge shows 1.0, got {}",
            silo_render.special_charge_frac
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies FogMode::None + respect_fog redaction across stealth repair beams, silos, capacitors, and cargo"
    )]
    fn p2ah010_fog_mode_none_respect_fog_redacts_stealth_beams_silos_capacitors_and_cargo() {
        let map = rw_sim::MapData::flat_industrial(48, 48);
        let reg = Arc::new(
            rw_modding::ModLoader::new()
                .load_directory(std::path::Path::new("../../mods"))
                .expect("load core mods")
                .registry,
        );
        let mut cfg = rw_types::MatchConfig::default_skirmish(2010, "flat");
        cfg.set_fog_mode(rw_types::FogMode::None);
        let mut world = rw_sim::SimWorld::with_world(map, Arc::clone(&reg), 2010, 2, cfg);

        let uid = |code: &str| {
            reg.units
                .iter()
                .find(|u| u.code_name == code || u.code_name.ends_with(&format!(":{code}")))
                .expect(code)
                .id
        };
        let _own_tank = world
            .spawn_unit(TeamId(0), uid("tank"), Vec2Fx::from_ints(10, 10))
            .expect("own tank");
        let enemy_bay = world
            .spawn_unit(TeamId(1), uid("repair_bay"), Vec2Fx::from_ints(20, 10))
            .expect("enemy repair bay");
        let enemy_stealth = world
            .spawn_unit(TeamId(1), uid("tank"), Vec2Fx::from_ints(22, 10))
            .expect("enemy stealth");
        if let Some(st) = world.unit_mut(enemy_stealth) {
            st.is_stealth = true;
        }
        let enemy_silo = world
            .spawn_unit(TeamId(1), uid("nuke_launcher"), Vec2Fx::from_ints(26, 10))
            .expect("enemy silo");
        let enemy_ld = world
            .spawn_unit(
                TeamId(1),
                uid("laser_defense_t1"),
                Vec2Fx::from_ints(30, 10),
            )
            .expect("enemy laser defense");
        let enemy_drop = world
            .spawn_unit(TeamId(1), uid("dropship"), Vec2Fx::from_ints(34, 10))
            .expect("enemy dropship");
        let enemy_pass = world
            .spawn_unit(TeamId(1), uid("tank"), Vec2Fx::from_ints(34, 10))
            .expect("enemy passenger");

        let _ = world.step(&[
            rw_sim::SimCommand::SandboxStockpileOrdnance {
                unit: enemy_silo,
                count: 1,
            },
            rw_sim::SimCommand::SandboxSetHealth {
                unit: enemy_stealth,
                hp: 40,
                shield: None,
            },
        ]);
        if let Some(ld) = world.unit_mut(enemy_ld) {
            ld.laser_energy_micros = 100_000;
        }
        if let Some(dr) = world.unit_mut(enemy_drop) {
            dr.passengers.push(enemy_pass);
        }
        if let Some(ps) = world.unit_mut(enemy_pass) {
            ps.transported_by = Some(enemy_drop);
        }
        let _ = world.step(&[]);

        assert_ne!(
            world.unit_visibility(TeamId(0), enemy_stealth),
            UnitVisibility::Visible,
            "cloaked stealth unit must stay undetected under FogMode::None without stealth detection"
        );

        let mut snap = world.snapshot();
        if let Some(bay_snap) = snap.units.iter_mut().find(|u| u.id == enemy_bay) {
            bay_snap.work_beam_target = Some(Vec2Fx::from_ints(22, 10));
            bay_snap.work_beam_kind = work_beam_kind::REPAIR;
        }
        let cam = Camera2D::new([24.0, 16.0], 8.0);
        let rsnap = build_headless_render_snapshot(&world, &snap, &reg, TeamId(0), true, cam, 0.2);

        assert!(
            rsnap.work_beams.is_empty(),
            "FogMode::None + respect_fog: true MUST suppress enemy repair beam onto undetected cloaked unit"
        );
        let silo_ru = rsnap
            .units
            .iter()
            .find(|u| u.id == enemy_silo)
            .expect("enemy silo visible");
        assert!(
            silo_ru.special_charge_frac == 0.0,
            "FogMode::None + respect_fog: true MUST NOT leak enemy silo stockpile, got {}",
            silo_ru.special_charge_frac
        );
        let ld_ru = rsnap
            .units
            .iter()
            .find(|u| u.id == enemy_ld)
            .expect("enemy laser defense visible");
        assert!(
            ld_ru.special_charge_frac == 0.0,
            "FogMode::None + respect_fog: true MUST NOT leak enemy laser capacitor, got {}",
            ld_ru.special_charge_frac
        );
        let pres = build_headless_presentation(
            &world,
            &rsnap,
            RenderFrameRequest {
                viewer_team: TeamId(0),
                viewer_player: None,
                respect_fog: true,
                width: 128,
                height: 128,
                center: None,
                zoom: None,
            },
        );
        assert!(
            !pres.transports.contains_key(&enemy_drop),
            "FogMode::None + respect_fog: true MUST NOT emit enemy transport occupancy badge"
        );

        // Under explicit `SandboxRevealFog(true)`, omni inspection IS permitted.
        let _ = world.step(&[rw_sim::SimCommand::SandboxRevealFog {
            team: TeamId(0),
            enabled: true,
        }]);
        let snap_omni = world.snapshot();
        let rsnap_omni =
            build_headless_render_snapshot(&world, &snap_omni, &reg, TeamId(0), true, cam, 0.3);
        let silo_omni = rsnap_omni
            .units
            .iter()
            .find(|u| u.id == enemy_silo)
            .expect("enemy silo");
        assert!((silo_omni.special_charge_frac - 1.0).abs() < 1e-4);
        let pres_omni = build_headless_presentation(
            &world,
            &rsnap_omni,
            RenderFrameRequest {
                viewer_team: TeamId(0),
                viewer_player: None,
                respect_fog: true,
                width: 128,
                height: 128,
                center: None,
                zoom: None,
            },
        );
        assert!(pres_omni.transports.contains_key(&enemy_drop));
    }

    #[test]
    fn p2ah011_p2ah037_render_tree_pos_tech_tier_fail_closed_fog_and_tick0_projectile_angle() {
        let mut map = rw_sim::MapData::flat_industrial(32, 32);
        map.tile_size = Fixed::from_int(2);
        let reg = Arc::new(rw_sim::default_cyberpunk_registry());
        let mut cfg = rw_types::MatchConfig::default_skirmish(2011, "flat");
        cfg.set_fog_mode(rw_types::FogMode::Los);
        let mut world = rw_sim::SimWorld::with_world(map, Arc::clone(&reg), 2011, 2, cfg);
        let tank_id = world
            .spawn_unit(TeamId(0), rw_sim::unit_ids::TANK, Vec2Fx::from_ints(10, 10))
            .expect("tank");
        let _ = world.step(&[]);

        let mut snap = world.snapshot();
        snap.trees.push(rw_sim::TreeSnapshot {
            id: 1,
            pos: Vec2Fx::from_ints(12, 14),
            hp: 100,
            max_hp: 100,
            tree_type: 1,
            sub_type: Some(0),
            felled: false,
            fall_angle_deg: 0,
        });
        snap.projectiles.push(rw_sim::ProjectileSnapshot {
            creation_seq: 1,
            apex_reached: false,
            id: rw_types::ProjectileId::new(0, 1),
            weapon_id: rw_types::WeaponId(0),
            kind: ProjectileKind::Ballistic,
            team: TeamId(0),
            source: tank_id,
            source_stealth: false,
            source_submerged: false,
            source_pos: Vec2Fx::from_ints(10, 10),
            pos: Vec2Fx::from_ints(10, 10),
            prev_pos: Vec2Fx::from_ints(10, 10),
            vel: Vec2Fx::from_ints(0, 10),
            target_pos: Vec2Fx::from_ints(10, 20),
            splash_radius: Fixed::ZERO,
        });

        let cam = Camera2D::new([12.0, 12.0], 8.0);
        let rsnap = build_headless_render_snapshot(&world, &snap, &reg, TeamId(0), false, cam, 0.1);
        assert_eq!(rsnap.trees.len(), 1);
        assert!(
            (rsnap.trees[0].pos[0] - 12.0).abs() < 1e-4
                && (rsnap.trees[0].pos[1] - 14.0).abs() < 1e-4,
            "P2AH-011: RenderTree.pos must stay in world coordinates without double tile_size scaling, got {:?}",
            rsnap.trees[0].pos
        );

        let proj = rsnap.projectiles.first().expect("projectile");
        assert!(
            (proj.angle - std::f32::consts::FRAC_PI_2).abs() < 1e-3,
            "P2AH-037: tick-0 projectile with pos == prev_pos must derive angle from vel, got {}",
            proj.angle
        );

        let tank_ru = rsnap.units.iter().find(|u| u.id == tank_id).expect("tank");
        assert_eq!(
            tank_ru.tier,
            world
                .unit_profile(rw_sim::unit_ids::TANK)
                .tech_tier
                .clamp(1, 4),
            "P2AH-037: RenderUnit.tier must match profile.tech_tier"
        );

        let out_of_range_fog = decode_team_fog(&snap, TeamId(99), 2.0, false);
        assert!(
            !out_of_range_fog.cells.is_empty()
                && out_of_range_fog
                    .cells
                    .iter()
                    .all(|&c| c == FogVisibility::Unexplored as u8),
            "P2AH-037: out-of-range viewer_team fog must fail closed as all-Unexplored"
        );
    }

    #[test]
    fn p3ah015_enemy_build_and_reclaim_work_beams_onto_hidden_stealth_are_suppressed() {
        let map = rw_sim::MapData::flat_industrial(48, 48);
        let reg = Arc::new(
            rw_modding::ModLoader::new()
                .load_directory(std::path::Path::new("../../mods"))
                .expect("load core mods")
                .registry,
        );
        let mut cfg = rw_types::MatchConfig::default_skirmish(3015, "flat");
        cfg.set_fog_mode(rw_types::FogMode::None);
        let mut world = rw_sim::SimWorld::with_world(map, Arc::clone(&reg), 3015, 2, cfg);

        let uid = |code: &str| {
            reg.units
                .iter()
                .find(|u| u.code_name == code || u.code_name.ends_with(&format!(":{code}")))
                .expect(code)
                .id
        };
        let _own_tank = world
            .spawn_unit(TeamId(0), uid("tank"), Vec2Fx::from_ints(10, 10))
            .expect("own tank");
        let enemy_builder = world
            .spawn_unit(TeamId(1), uid("builder"), Vec2Fx::from_ints(20, 10))
            .expect("enemy builder");
        let enemy_stealth = world
            .spawn_unit(TeamId(1), uid("tank"), Vec2Fx::from_ints(22, 10))
            .expect("enemy stealth");
        if let Some(st) = world.unit_mut(enemy_stealth) {
            st.is_stealth = true;
        }
        let _ = world.step(&[]);
        assert_ne!(
            world.unit_visibility(TeamId(0), enemy_stealth),
            UnitVisibility::Visible
        );

        let cam = Camera2D::new([24.0, 16.0], 8.0);
        for beam_kind in [
            work_beam_kind::BUILD,
            work_beam_kind::RECLAIM,
            work_beam_kind::REPAIR,
        ] {
            let mut snap = world.snapshot();
            if let Some(b_snap) = snap.units.iter_mut().find(|u| u.id == enemy_builder) {
                b_snap.work_beam_target = Some(Vec2Fx::from_ints(22, 10));
                b_snap.work_beam_kind = beam_kind;
            }
            let rsnap =
                build_headless_render_snapshot(&world, &snap, &reg, TeamId(0), true, cam, 0.2);
            assert!(
                rsnap.work_beams.is_empty(),
                "P3AH-015: enemy work beam kind {beam_kind} targeting hidden stealth unit MUST be suppressed under respect_fog: {:?}",
                rsnap.work_beams
            );
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn p4ah001_and_p4ah005_isolated_fog_felled_trees_antinuke_stealth_and_order_ripple_parity() {
        let mut map = rw_sim::MapData::flat_industrial(48, 48);
        map.scenario = Some(rw_sim::MapScenario {
            map_type: Some(String::from("challenge")),
            share_fog_with_allies: false,
            win_condition: Some(String::from("none")),
            lose_condition: Some(String::from("none")),
            ..rw_sim::MapScenario::default()
        });
        let reg = Arc::new(
            rw_modding::ModLoader::new()
                .load_directory(std::path::Path::new("../../mods"))
                .expect("load core mods")
                .registry,
        );
        let mut cfg = rw_types::MatchConfig::default_skirmish(42_005, "p4ah005");
        cfg.set_fog_mode(rw_types::FogMode::Los);
        cfg.elevation_tactics = true;
        cfg.players = vec![
            rw_types::PlayerSlot {
                id: PlayerId(0),
                team: TeamId(0),
                name: String::from("P0"),
                control: PlayerControl::Human,
                color_index: 0,
            },
            rw_types::PlayerSlot {
                id: PlayerId(1),
                team: TeamId(0),
                name: String::from("P1"),
                control: PlayerControl::Human,
                color_index: 1,
            },
            rw_types::PlayerSlot {
                id: PlayerId(2),
                team: TeamId(1),
                name: String::from("P2"),
                control: PlayerControl::Ai,
                color_index: 2,
            },
        ];
        let mut world = rw_sim::SimWorld::with_world(map, Arc::clone(&reg), 42_005, 2, cfg);
        assert!(
            !world.shares_fog_with_allies(),
            "non-skirmish challenge scenario must isolate ally fog"
        );

        let uid = |code: &str| {
            reg.units
                .iter()
                .find(|u| u.code_name == code || u.code_name.ends_with(&format!(":{code}")))
                .expect(code)
                .id
        };
        let p0_tank = world
            .spawn_unit_for_player(PlayerId(0), uid("tank"), Vec2Fx::from_ints(6, 6))
            .expect("p0 tank");
        let p1_tank = world
            .spawn_unit_for_player(PlayerId(1), uid("tank"), Vec2Fx::from_ints(38, 38))
            .expect("p1 tank");
        let p2_enemy = world
            .spawn_unit_for_player(PlayerId(2), uid("tank"), Vec2Fx::from_ints(40, 38))
            .expect("p2 enemy");
        let _ = world.step(&[]);

        let snap = world.snapshot();
        let cam = Camera2D::new([24.0, 24.0], 8.0);
        // P4AH-001: Isolated per-player fog hides allied Player 1 and enemies lit only by Player 1.
        let rsnap_p0 = build_headless_render_snapshot_for_player(
            &world,
            &snap,
            &reg,
            TeamId(0),
            Some(PlayerId(0)),
            true,
            cam,
            1.0,
        );
        let p0_unit_ids: Vec<_> = rsnap_p0.units.iter().map(|u| u.id).collect();
        assert!(p0_unit_ids.contains(&p0_tank));
        assert!(
            !p0_unit_ids.contains(&p1_tank),
            "P4AH-001: isolated fog must hide fogged ally unit from Player 0: {p0_unit_ids:?}"
        );
        assert!(
            !p0_unit_ids.contains(&p2_enemy),
            "P4AH-001: isolated fog must hide enemy visible only to ally Player 1: {p0_unit_ids:?}"
        );
        let fog_p0 = rsnap_p0.fog.as_ref().expect("isolated fog grid");
        let ally_idx = 38_usize * 48 + 38_usize;
        assert_eq!(
            fog_p0.cells[ally_idx],
            FogVisibility::Unexplored as u8,
            "P4AH-001: decode_isolated_player_fog must mark ally-only tile Unexplored for P0"
        );

        // P4AH-005: Check felled trees under LoS Explored shroud, AntiNukeIntercept visibility,
        // stealth actor_pos anchor on Explosion/WaterWake, shroud_active on stealth MuzzleFlash/
        // BeamFlash, and OrderRipple under SandboxRevealFog.
        let _temp_scout = world
            .spawn_unit_for_player(PlayerId(0), uid("scout"), Vec2Fx::from_ints(24, 24))
            .expect("temp scout");
        world.step_ticks(15);
        let _ = world.step(&[rw_sim::SimCommand::SandboxDeleteAt {
            pos: Vec2Fx::from_ints(24, 24),
            radius: Fixed::from_int(2),
        }]);
        world.step_ticks(180);
        assert_eq!(
            world.player_fog_tile_state(PlayerId(0), rw_types::TilePos::new(24, 24)),
            FogState::Explored
        );

        let mut snap_fx = world.snapshot();
        snap_fx.trees.push(rw_sim::TreeSnapshot {
            id: 100,
            pos: Vec2Fx::from_ints(24, 24),
            hp: 0,
            max_hp: 100,
            tree_type: 0,
            sub_type: Some(0),
            felled: true,
            fall_angle_deg: 45,
        });
        snap_fx.trees.push(rw_sim::TreeSnapshot {
            id: 101,
            pos: Vec2Fx::from_ints(6, 6),
            hp: 0,
            max_hp: 100,
            tree_type: 0,
            sub_type: Some(0),
            felled: true,
            fall_angle_deg: 45,
        });
        // 1. AntiNukeIntercept on unexplored tile (42, 6) must remain visible under shroud.
        snap_fx.active_effects.push(rw_sim::VisualEffectSnapshot {
            kind: VisualEffectKind::Explosion {
                pos: Vec2Fx::from_ints(42, 6),
                radius: Fixed::from_int(3),
                tier: ExplosionTier::AntiNukeIntercept,
            },
            age_ticks: 1,
            max_ticks: 10,
            actor_team: Some(TeamId(1)),
            actor_stealth: false,
            actor_pos: None,
        });
        // 2. Stealth Explosion & WaterWake at visible pos (6, 6) whose stealth `actor_pos` is
        //    undetected at (30, 30) MUST be hidden using `fx.actor_pos.unwrap_or(*pos)`.
        snap_fx.active_effects.push(rw_sim::VisualEffectSnapshot {
            kind: VisualEffectKind::Explosion {
                pos: Vec2Fx::from_ints(6, 6),
                radius: Fixed::from_int(2),
                tier: ExplosionTier::Small,
            },
            age_ticks: 1,
            max_ticks: 10,
            actor_team: Some(TeamId(1)),
            actor_stealth: true,
            actor_pos: Some(Vec2Fx::from_ints(30, 30)),
        });
        snap_fx.active_effects.push(rw_sim::VisualEffectSnapshot {
            kind: VisualEffectKind::WaterWake {
                pos: Vec2Fx::from_ints(6, 6),
                angle: AngleFx::ZERO,
                is_dive: false,
            },
            age_ticks: 1,
            max_ticks: 10,
            actor_team: Some(TeamId(1)),
            actor_stealth: true,
            actor_pos: Some(Vec2Fx::from_ints(30, 30)),
        });
        // 3. Stealth MuzzleFlash & BeamFlash at shrouded pos (24, 24) whose `actor_pos` is on
        //    P0's visible tile (6, 6) MUST still be gated by `shroud_active` (not skipped by
        //    `else if`).
        snap_fx.active_effects.push(rw_sim::VisualEffectSnapshot {
            kind: VisualEffectKind::MuzzleFlash {
                pos: Vec2Fx::from_ints(24, 24),
                angle: AngleFx::ZERO,
                style: WeaponVisualStyle::KineticTracer,
            },
            age_ticks: 1,
            max_ticks: 10,
            actor_team: Some(TeamId(0)),
            actor_stealth: true,
            actor_pos: Some(Vec2Fx::from_ints(6, 6)),
        });
        snap_fx.active_effects.push(rw_sim::VisualEffectSnapshot {
            kind: VisualEffectKind::BeamFlash {
                from: Vec2Fx::from_ints(24, 24),
                to: Vec2Fx::from_ints(25, 24),
                color: CYBERPUNK_HUD.accent_cyan,
                width: Fixed::from_ratio(1, 5),
            },
            age_ticks: 1,
            max_ticks: 10,
            actor_team: Some(TeamId(0)),
            actor_stealth: true,
            actor_pos: Some(Vec2Fx::from_ints(6, 6)),
        });
        // 4. Enemy OrderRipple hidden when `!is_explicit_omni`.
        snap_fx.active_effects.push(rw_sim::VisualEffectSnapshot {
            kind: VisualEffectKind::OrderRipple {
                team: TeamId(1),
                pos: Vec2Fx::from_ints(6, 6),
                kind: OrderRippleKind::Move,
            },
            age_ticks: 1,
            max_ticks: 10,
            actor_team: Some(TeamId(1)),
            actor_stealth: false,
            actor_pos: None,
        });

        let rsnap_fx = build_headless_render_snapshot_for_player(
            &world,
            &snap_fx,
            &reg,
            TeamId(0),
            Some(PlayerId(0)),
            true,
            cam,
            1.0,
        );
        let explored_tree = rsnap_fx
            .trees
            .iter()
            .find(|t| (t.pos[0] - 24.0).abs() < 0.5 && (t.pos[1] - 24.0).abs() < 0.5)
            .expect("explored tree rendered");
        assert!(
            !explored_tree.felled && explored_tree.fall_angle_rad.abs() < 1e-6,
            "P4AH-005: felled tree on LoS Explored tile must render standing until Visible again: {explored_tree:?}"
        );
        let visible_tree = rsnap_fx
            .trees
            .iter()
            .find(|t| (t.pos[0] - 6.0).abs() < 0.5 && (t.pos[1] - 6.0).abs() < 0.5)
            .expect("visible tree rendered");
        assert!(
            visible_tree.felled,
            "P4AH-005: felled tree on actively Visible tile must render felled"
        );
        assert_eq!(
            rsnap_fx.explosions.len(),
            1,
            "P4AH-005: AntiNukeIntercept must be visible while stealth-anchored Small explosion is hidden: {:?}",
            rsnap_fx.explosions
        );
        assert_eq!(
            rsnap_fx.explosions[0].kind,
            ExplosionKind::AntiNukeIntercept
        );
        assert!(
            rsnap_fx.water_wakes.is_empty(),
            "P4AH-005: stealth-anchored WaterWake must be hidden via actor_pos"
        );
        assert!(
            rsnap_fx.muzzle_flashes.is_empty() && rsnap_fx.beams.is_empty(),
            "P4AH-005: stealth MuzzleFlash/BeamFlash on shrouded tile must still respect shroud_active"
        );
        assert!(
            rsnap_fx.order_ripples.is_empty(),
            "P4AH-005: enemy OrderRipple must stay hidden when !is_explicit_omni"
        );

        // Under explicit `SandboxRevealFog(true)`, enemy OrderRipple MUST render (`!is_explicit_omni`).
        let _ = world.step(&[rw_sim::SimCommand::SandboxRevealFog {
            team: TeamId(0),
            enabled: true,
        }]);
        let rsnap_omni = build_headless_render_snapshot_for_player(
            &world,
            &snap_fx,
            &reg,
            TeamId(0),
            Some(PlayerId(0)),
            true,
            cam,
            1.0,
        );
        assert_eq!(
            rsnap_omni.order_ripples.len(),
            1,
            "P4AH-005: enemy OrderRipple must render under explicit SandboxRevealFog"
        );
    }
}
